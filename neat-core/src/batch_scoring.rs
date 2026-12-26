//! Batched record scoring through the 8-record SIMD path (Issue #230).
//!
//! The production topology is *wide, shallow, sparse, varied fan-in* —
//! gather-bound (see `benches/README.md`). The single-record forward pass
//! ([`CompiledNetwork::activate_into`]) re-reads each synapse's weight and
//! metadata once **per record**. This module drives the forward pass through
//! the record-interleaved gather ([`weighted_sum_interleaved_unchecked`]), loading
//! each synapse weight once and applying it across 8 records. That
//! amortises the weight load and synapse-index read across the batch, cutting
//! gather traffic on the dominant standard-squash neurons.
//!
//! # Numerics
//!
//! Standard-squash neurons accumulate their weighted sum across records rather
//! than across synapses, so the summation is re-associated relative to the
//! single-record [`weighted_sum_simd_unchecked`] kernel. In `f32` that yields
//! results
//! that match the per-record reference **within a small tolerance**, not
//! bit-for-bit (Issue #230 acceptance criteria explicitly allow SIMD
//! reordering / `f32` accumulation differences). Every other numeric step is
//! identical to [`CompiledNetwork::activate_into`]:
//!
//! - The **squash** for the covered types is evaluated across all 8
//!   batch lanes at once through the vectorised `squash_xn`
//!   approximations (Issue #243, mirroring `mse_sum_batch_packed`). Those
//!   approximations stay within `SQUASH_SIMD_MAX_ABS_ERR` of scalar
//!   `apply_squash`, so results match the per-record reference within the same
//!   SIMD tolerance the batched weighted sums already introduce (Issue #230).
//!   Every other type keeps the scalar inline branch (Identity / ReLU /
//!   Logistic / Tanh, else `apply_squash`), so its squash stays bit-identical.
//! - **Aggregate** squashes ([`SquashType::is_aggregate`]) reduce every lane in
//!   synapse order through `aggregate_lanes`, and the **scalar tail**
//!   (`records.len() % 8`) runs the exact single-record path via
//!   `neuron_activation_scalar`, so those neurons and those records are
//!   bit-identical to the reference.
//!
//! # Determinism
//!
//! Weights are read through `&self`; all mutable state lives in a caller-owned
//! [`BatchScratch`]. Record `i`'s outputs are always written to
//! `out[i * num_outputs .. (i + 1) * num_outputs]`, so output order matches
//! input order regardless of batching or thread count.

use crate::network::{CompiledNetwork, NeuronData, SynapseData};
use crate::range::{apply_get_range, apply_limit_range, apply_limit_range_bounds};
use crate::simd::{weighted_sum_interleaved_unchecked, weighted_sum_simd_unchecked};
use crate::squash::{SquashType, apply_squash};
use crate::squash_simd::squash_xn;
use crate::synapse_type::SynapseType;

/// Number of records processed per SIMD batch (one lane each).
pub(crate) const SCORING_LANES: usize = 8;

/// Input records for one scoring batch in the flat-slice layout (Issue #386).
///
/// A single contiguous buffer where record `i` occupies
/// `inputs[i * stride .. i * stride + stride]`, mirroring the flat *output*
/// contract from Issue #229 and the packed input layout the fused loss lane
/// already takes ([`crate::loss::mse_sum_batch_packed`]). Callers that already
/// hold a contiguous buffer pass it straight through with no per-record
/// allocation and no re-marshalling. The kernels below only ever need `&[f32]`
/// per record.
///
/// The per-record `&[Vec<f32>]` layout (`RecordBatch::PerRecord`) was removed in
/// Issue #409 once every caller had moved to this flat layout.
#[derive(Clone, Copy)]
pub(crate) struct RecordBatch<'a> {
    /// Packed inputs — exactly `record_count * stride` values.
    inputs: &'a [f32],
    /// Values per record. Non-zero, and a divisor of `inputs.len()`.
    stride: usize,
}

impl<'a> RecordBatch<'a> {
    /// Build a flat-layout batch, failing loud (Issue #3234) on a stride that
    /// cannot describe records at all or a buffer that is not a whole number of
    /// records — either would silently mis-slice every record downstream.
    ///
    /// # Panics
    ///
    /// Panics if `stride` is zero or `inputs.len()` is not a multiple of it.
    #[inline]
    pub(crate) fn flat(inputs: &'a [f32], stride: usize) -> Self {
        assert!(stride > 0, "flat record stride must be greater than zero");
        assert!(
            inputs.len().is_multiple_of(stride),
            "flat record buffer of {} values is not a whole number of records at stride {stride}",
            inputs.len()
        );
        Self { inputs, stride }
    }

    /// Number of records in the batch.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.inputs.len() / self.stride
    }

    /// Inputs for record `index`.
    #[inline]
    pub(crate) fn record(&self, index: usize) -> &'a [f32] {
        &self.inputs[index * self.stride..(index + 1) * self.stride]
    }
}

/// Reusable per-worker scratch for the batched scoring forward pass.
///
/// Owning the buffers here lets the sequential path allocate once for a whole
/// batch and the parallel path allocate once per rayon worker (via
/// `for_each_init`), instead of once per chunk.
///
/// - `inter` is the **record-interleaved** buffer (Issue #287): lane `l` of
///   neuron `n` lives at `inter[n * SCORING_LANES + l]`, so a synapse's eight
///   records are contiguous and each gather reads one cache line.
/// - `tail` is one record's activations, for the `records.len() % 8` records
///   scored one at a time.
pub struct BatchScratch {
    inter: Vec<f32>,
    tail: Vec<f32>,
}

impl BatchScratch {
    /// Allocate the zeroed activation buffers sized to the network.
    pub fn new(num_neurons: usize) -> Self {
        Self {
            inter: vec![0.0f32; num_neurons * SCORING_LANES],
            tail: vec![0.0f32; num_neurons],
        }
    }
}

/// Free-function form of [`CompiledNetwork::interleaved_forward_8`] so the fused
/// MSE path can borrow `mse_inter` mutably alongside immutable neuron/synapse
/// slices (NEAT-AI-scorer#531 scratch reuse), generic over the record tile width
/// `R` (Issue #530).
///
/// `inter` must hold exactly `num_neurons * R` values — lane `l` of neuron `n`
/// at `inter[n * R + l]` — with the `num_inputs * R` input lanes already
/// transposed in. `R` must be a non-zero multiple of 8 and at most
/// [`crate::simd::MAX_INTERLEAVED_LANES`], enforced at compile time by the
/// gather kernel.
///
/// Each lane is an independent `bias + Σ w·a` in synapse order and is squashed
/// and clamped by the same per-lane rule, so a record's activation is
/// **bit-identical** at every tile width.
///
/// The synapse stream comes in as the struct-of-arrays hot view (`hot_weights` /
/// `hot_from`, Issue #533): the gather reads only weight and source index, so
/// leaving `synapse_type` behind on [`SynapseData`] narrows the hot stream from
/// 8 B to 6 B per synapse.
///
/// # Preconditions (Issue #613)
///
/// Crate-internal: this helper reaches the `*_unchecked` kernels, so the caller
/// must hold a loaded `CompiledNetwork` — every `hot_from` entry `< num_neurons`
/// (`CompiledNetwork::new`), `inter` sized `num_neurons * R`, and every
/// neuron's `start_synapse..start_synapse + num_synapses` inside both hot
/// arrays. The public, bounds-validating form is
/// [`crate::simd::weighted_sum_interleaved`].
pub(crate) fn run_interleaved_forward<const R: usize>(
    neurons: &[NeuronData],
    synapses: &[SynapseData],
    hot_weights: &[f32],
    hot_from: &[u16],
    num_inputs: usize,
    inter: &mut [f32],
) {
    for (neuron_idx, neuron) in neurons.iter().enumerate() {
        let out_base = (num_inputs + neuron_idx) * R;

        if neuron.is_constant {
            let v = apply_limit_range(SquashType::Identity, neuron.bias);
            for slot in inter[out_base..out_base + R].iter_mut() {
                *slot = v;
            }
            continue;
        }

        let squash = SquashType::from(neuron.squash_type);
        let start = neuron.start_synapse as usize;
        let end = start + neuron.num_synapses as usize;

        if squash.is_aggregate() {
            let values = aggregate_lanes::<R>(squash, &synapses[start..end], inter, neuron.bias);
            for (slot, value) in inter[out_base..out_base + R].iter_mut().zip(values) {
                *slot = apply_limit_range(squash, value);
            }
            continue;
        }

        // SAFETY: the caller's precondition (documented on this function) is the
        // load-time `CompiledNetwork::new` invariant — every `hot_from` entry is
        // `< num_neurons` and `inter` is sized `num_neurons * R`.
        let sums = unsafe {
            weighted_sum_interleaved_unchecked::<R>(
                hot_weights,
                hot_from,
                inter,
                start,
                end,
                neuron.bias,
            )
        };

        let squashed = squash_xn(squash, sums).unwrap_or_else(|| {
            let st = neuron.squash_type;
            sums.map(|s| inline_squash(st, squash, s))
        });

        let (low, high) = apply_get_range(squash);
        for (slot, value) in inter[out_base..out_base + R].iter_mut().zip(squashed) {
            *slot = apply_limit_range_bounds(low, high, value);
        }
    }
}

/// The single home of the hot-squash dispatch rule (Issue #443): which squash
/// types are hot enough to branch inline, and the exact scalar formula each of
/// them uses. The four hot types are branched directly; everything else defers
/// to [`apply_squash`].
///
/// **Every** site that squashes a standard weighted sum calls this — the
/// single-record forward passes ([`CompiledNetwork::activate`] /
/// `activate_into` / `activate_and_trace`), the 4-way traced batch, and the
/// scalar `None`-fallback branch of every batched loss and scoring kernel — so
/// the SIMD-batched and scalar-tail paths agree bit-for-bit. Promoting a fifth
/// type to the inline set, or reformulating one of the four, is an edit here
/// and nowhere else.
#[inline]
pub(crate) fn inline_squash(squash_type: u8, squash: SquashType, sum: f32) -> f32 {
    match squash_type {
        0 => sum,                        // IDENTITY
        1 => sum.max(0.0),               // ReLU
        6 => 1.0 / (1.0 + (-sum).exp()), // LOGISTIC
        7 => sum.tanh(),                 // TANH
        _ => apply_squash(squash, sum),  // Other (fallback)
    }
}

/// The three aggregate reductions (Minimum/Maximum/If) for `R` records at once,
/// before the range clamp: their single home for every batched kernel.
///
/// `act` is record-interleaved: lane `l` of neuron `n` is `act[n * R + l]`, so
/// `R = 1` reads an ordinary single-record activation buffer. Each lane is
/// reduced on its own in synapse order with the same multiply-then-add, so a
/// record's value is **bit-identical** at every `R`; the lanes of one synapse
/// are contiguous, which is what lets the compiler vectorise across records.
#[inline]
fn aggregate_lanes<const R: usize>(
    squash: SquashType,
    synapses: &[SynapseData],
    act: &[f32],
    bias: f32,
) -> [f32; R] {
    let lanes = |s: &SynapseData| {
        let base = s.from_index as usize * R;
        &act[base..base + R]
    };
    match squash {
        SquashType::Minimum => {
            let mut min_val = [f32::INFINITY; R];
            for s in synapses {
                for (min, a) in min_val.iter_mut().zip(lanes(s)) {
                    let val = a * s.weight;
                    *min = if val < *min { val } else { *min };
                }
            }
            min_val.map(|v| if v == f32::INFINITY { bias } else { v + bias })
        }
        SquashType::Maximum => {
            let mut max_val = [f32::NEG_INFINITY; R];
            for s in synapses {
                for (max, a) in max_val.iter_mut().zip(lanes(s)) {
                    let val = a * s.weight;
                    *max = if val > *max { val } else { *max };
                }
            }
            max_val.map(|v| {
                if v == f32::NEG_INFINITY {
                    bias
                } else {
                    v + bias
                }
            })
        }
        SquashType::If => {
            let mut condition = [0.0f32; R];
            let mut positive = [0.0f32; R];
            let mut negative = [0.0f32; R];
            for s in synapses {
                let sums = match SynapseType::from(s.synapse_type) {
                    SynapseType::Condition => &mut condition,
                    SynapseType::Negative => &mut negative,
                    SynapseType::Positive | SynapseType::Standard => &mut positive,
                };
                for (sum, a) in sums.iter_mut().zip(lanes(s)) {
                    *sum += a * s.weight;
                }
            }
            std::array::from_fn(|l| {
                let branch = if condition[l] > 0.0 {
                    positive[l]
                } else {
                    negative[l]
                };
                branch + bias
            })
        }
        other => unreachable!("{other:?} is not an aggregate squash"),
    }
}

/// Single-record activation for one neuron — the shared home of the rule that
/// turns a neuron's inbound synapse range into an activation (Issue #441).
/// Covers constant neurons, the three aggregate squashes
/// (Minimum/Maximum/If), the standard weighted-sum
/// fall-through and the closing range clamp, byte-for-byte as
/// [`CompiledNetwork::activate_into`] computes them.
///
/// Every batched scoring kernel that has to drop to one record at a time — the
/// per-lane aggregate loops and the scalar tails here and in [`crate::loss`] —
/// calls this, so a record's activation does not depend on whether it landed in
/// a full SIMD group or in the remainder.
///
/// `activate` / `activate_into` keep their own inlined copy: routing them
/// through this helper measured ~30–46% slower on the `forward_pass` benchmark
/// (Issue #441), and neither had diverged.
///
/// # Preconditions (Issue #613)
///
/// Crate-internal: this helper reaches the `*_unchecked` kernels, so the caller
/// must hold a loaded `CompiledNetwork` — every `from_index` in `synapses`
/// `< num_neurons` (`CompiledNetwork::new`) and `act` sized to `num_neurons`.
/// The public, bounds-validating kernels are re-exported from [`crate::simd`].
#[inline]
pub(crate) fn neuron_activation_scalar(
    synapses: &[SynapseData],
    act: &[f32],
    neuron: &NeuronData,
) -> f32 {
    if neuron.is_constant {
        return apply_limit_range(SquashType::Identity, neuron.bias);
    }

    let squash = SquashType::from(neuron.squash_type);
    let start = neuron.start_synapse as usize;
    let end = start + neuron.num_synapses as usize;

    let activation = match squash {
        s if s.is_aggregate() => {
            aggregate_lanes::<1>(s, &synapses[start..end], act, neuron.bias)[0]
        }
        _ => {
            // SAFETY: this function's documented precondition is the load-time
            // `CompiledNetwork::new` invariant — see the `# Preconditions` note above.
            let sum =
                unsafe { weighted_sum_simd_unchecked(synapses, act, start, end, neuron.bias) };
            inline_squash(neuron.squash_type, squash, sum)
        }
    };

    apply_limit_range(squash, activation)
}

/// Copy record inputs into an activation buffer: `min(len, num_inputs)` values,
/// with any input slot the record does not cover zeroed so each record is scored
/// statelessly — buffers are reused across batches, and every non-input neuron is
/// overwritten during the forward pass, so no further reset is required.
///
/// The single home of the clamp-and-zero loading rule (Issue #445): every
/// per-lane loader in the batched scoring and fused loss kernels calls this, so
/// a record's inputs land the same way whether it was scored in a SIMD group or
/// in the scalar tail. The three single-record entry points
/// ([`CompiledNetwork::activate`], [`CompiledNetwork::activate_into`],
/// [`CompiledNetwork::activate_and_trace`]) call it too, so a record narrower
/// than `num_inputs` scores the same through either path — before Issue #519
/// they kept the previous call's values in the slots the record did not cover.
#[inline]
pub(crate) fn load_record(act: &mut [f32], record: &[f32], num_inputs: usize) {
    let in_len = record.len().min(num_inputs);
    act[..in_len].copy_from_slice(&record[..in_len]);
    act[in_len..num_inputs].fill(0.0);
}

impl CompiledNetwork {
    /// Score a batch of records through the batched SIMD path.
    ///
    /// `records` is a flat-slice [`RecordBatch`] — one contiguous buffer at a
    /// fixed stride. The kernels read each record as `&[f32]`.
    ///
    /// Record `i` (0-based within `records`) writes its outputs to
    /// `out[i * num_outputs .. (i + 1) * num_outputs]`; `out` must be exactly
    /// `records.len() * num_outputs` long.
    ///
    /// Transposes each group of eight records into `scratch.inter`
    /// (`inter[n * 8 + l]` = lane `l` of neuron `n`, Issue #287) so every synapse
    /// reads one contiguous cache line and each neuron's eight outputs are a
    /// contiguous store. The trailing `records.len() % 8` records run the exact
    /// single-record kernel ([`neuron_activation_scalar`]), so they stay
    /// bit-for-bit identical to `activate`.
    pub(crate) fn score_batch_into(
        &self,
        scratch: &mut BatchScratch,
        records: RecordBatch<'_>,
        num_outputs: usize,
        out: &mut [f32],
    ) {
        const L: usize = SCORING_LANES;
        let num_inputs = self.num_inputs;
        let num_neurons = self.num_neurons;
        let output_start = num_neurons - num_outputs;
        let n = records.len();

        let BatchScratch {
            inter,
            tail: tail_act,
        } = scratch;

        let mut base = 0usize;

        // ---- full 8-record groups -------------------------------------------
        while base + L <= n {
            // Transpose L records into the interleaved buffer.
            for l in 0..L {
                let rec = records.record(base + l);
                let in_len = rec.len().min(num_inputs);
                for i in 0..in_len {
                    inter[i * L + l] = rec[i];
                }
                for i in in_len..num_inputs {
                    inter[i * L + l] = 0.0;
                }
            }

            // Forward pass, all L lanes at once, through the shared kernel.
            self.interleaved_forward_8(inter);

            // Scatter each lane's outputs to the flat buffer.
            for l in 0..L {
                let dst = (base + l) * num_outputs;
                for o in 0..num_outputs {
                    out[dst + o] = inter[(output_start + o) * L + l];
                }
            }

            base += L;
        }

        // ---- exact single-record tail (records.len() % 8) -------------------
        // Bit-identical to `activate`, so a lone or partial trailing group keeps
        // the strict single-record parity guarantee.
        while base < n {
            load_record(tail_act, records.record(base), num_inputs);
            for (neuron_idx, neuron) in self.neurons.iter().enumerate() {
                let actual_idx = num_inputs + neuron_idx;
                tail_act[actual_idx] = neuron_activation_scalar(&self.synapses, tail_act, neuron);
            }
            let dst = base * num_outputs;
            out[dst..dst + num_outputs]
                .copy_from_slice(&tail_act[output_start..output_start + num_outputs]);
            base += 1;
        }
    }

    /// Shared record-interleaved forward pass over a loaded `inter` buffer
    /// (Issue #287 kernel, factored out for reuse by the fused MSE loss lane in
    /// Issue #384).
    ///
    /// The caller must have transposed the eight records' inputs into
    /// `inter[i * 8 + l]` for every input neuron `i` and lane `l`. This fills
    /// each non-input neuron's eight output lanes at
    /// `inter[(num_inputs + neuron_idx) * 8 + l]`, gathering through
    /// [`weighted_sum_interleaved`] so each synapse reads one cache line.
    ///
    /// Standard squashes are bit-identical to the per-lane 8-record kernel
    /// ([`crate::simd::weighted_sum_simd_8records_unchecked`]) and aggregate squashes to
    /// `activate`.
    pub(crate) fn interleaved_forward_8(&self, inter: &mut [f32]) {
        // Issue #533 - fail loud in debug if the SoA hot view has drifted.
        self.debug_assert_hot_soa();
        run_interleaved_forward::<SCORING_LANES>(
            &self.neurons,
            &self.synapses,
            &self.hot_weights,
            &self.hot_from,
            self.num_inputs,
            inter,
        );
    }
}
