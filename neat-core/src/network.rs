//! Compiled neural network data structures and activation.
//!
//! This module provides the CompiledNetwork struct which represents a neural network
//! compiled for efficient activation in WASM. Issue #1116, #1121, #1125, #1173, #1175, #1177.
//!
//! Issue #36 — `CompiledNetwork` is annotated with `#[wasm_bindgen]` on
//! `wasm32` targets so `wasm-pack build` reproduces the JS class surface that
//! NEAT-AI consumes. Public fields are skipped from the bindgen surface (they
//! remain accessible to native Rust callers); the JS API is the public methods.

use crate::batch_scoring::{inline_squash, load_record};
use crate::loss::MSE_TILE_LANES;
use crate::range::apply_limit_range;
use crate::simd::{
    weighted_sum_no_bias_simd_unchecked, weighted_sum_of_squares_simd_unchecked,
    weighted_sum_of_squares_v2_simd_unchecked, weighted_sum_simd_4records_unchecked,
    weighted_sum_simd_unchecked,
};
use crate::squash::SquashType;
use crate::squash_simd::squash_x4;
use crate::synapse_type::SynapseType;

#[cfg(target_family = "wasm")]
use wasm_bindgen::prelude::*;

/// Squash codes a compiled network may no longer declare (`HYPOT`, `HYPOTv2`; Issue #831).
const RETIRED_SQUASH_CODES: [u8; 2] = [35, 36];

/// Errors that can occur when constructing a [`CompiledNetwork`] from serialised bytes.
///
/// Replaces the previous `Result<_, String>` return on [`CompiledNetwork::new`]
/// (Issue #115). Implements [`std::error::Error`] so callers can `?`-propagate
/// and match on the failure by variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetworkError {
    /// The serialised buffer was truncated before a required section could be read.
    TruncatedData {
        /// The section that could not be read in full ("header", "neuron", or "synapse").
        section: &'static str,
    },
    /// The network declares more nodes than the `u16` source-index field can address.
    ///
    /// Issue #177 - `SynapseData::from_index` is a `u16`, so every node index must
    /// fit in `0..=u16::MAX`. A network may therefore contain at most
    /// [`MAX_NODE_COUNT`] nodes; loading a larger one is rejected here rather than
    /// silently truncating source indices.
    TooManyNodes {
        /// The declared node count that exceeded [`MAX_NODE_COUNT`].
        count: usize,
    },
    /// The header declares more input nodes than the network has nodes in total.
    ///
    /// Issue #601 - `num_neurons - num_inputs` is a `usize` subtraction, so a
    /// header with `num_inputs > num_neurons` underflowed to a value near
    /// `usize::MAX` under the release profile's `overflow-checks = false` and
    /// aborted the module in `Vec::with_capacity`. A malformed buffer is
    /// rejected here instead.
    InvalidInputCount {
        /// The declared input count read from the buffer.
        num_inputs: usize,
        /// The declared node count; `num_inputs` must not exceed it.
        num_neurons: usize,
    },
    /// A synapse references a source neuron index that is not a valid index into
    /// the activation buffer (`from_index >= num_neurons`).
    ///
    /// Issue #207 - the forward pass reads activations with unchecked indexing
    /// (`get_unchecked`) keyed on the deserialised `from_index`. Validating every
    /// index at load time upholds the kernels' safety precondition, so a malformed
    /// or corrupted buffer is rejected here rather than triggering an out-of-bounds
    /// read (undefined behaviour) during activation.
    InvalidSynapseIndex {
        /// The out-of-range source index read from the buffer.
        from_index: u16,
        /// The network's node count; valid indices are `0..num_neurons`.
        num_neurons: usize,
    },
    /// A neuron declares a synapse span that runs past the end of the synapse
    /// table (`start_synapse + num_synapses > synapses.len()`).
    ///
    /// Issue #625 - the forward pass hands `start..end` to the
    /// `simd::*_unchecked` kernels, which walk that range with `get_unchecked`.
    /// [`CompiledNetwork::new`] cannot produce an overrunning span (it grows the
    /// table as it reads), but [`CompiledNetwork::from_parts`] takes both halves
    /// from the caller, so it rejects one here rather than reading past the
    /// slice during activation.
    InvalidSynapseSpan {
        /// Index of the offending neuron within the non-input neuron list.
        neuron: usize,
        /// The one-past-the-end synapse index the neuron declared.
        end: usize,
        /// Number of synapses actually present.
        len: usize,
    },
    /// A neuron declares a retired squash code: 35 (`HYPOT`) or 36 (`HYPOTv2`).
    ///
    /// Issue #831 - `From<u8> for SquashType` maps an unknown code to `Identity`,
    /// so once the deprecated variants go (Issue #832) a stored network carrying
    /// either code would silently compute `IDENTITY`. [`CompiledNetwork::from_parts`]
    /// — and therefore [`CompiledNetwork::new`] — refuses it on load instead.
    RetiredSquash {
        /// Index of the offending neuron within the non-input neuron list.
        neuron: usize,
        /// The retired squash code the neuron declared (35 or 36).
        code: u8,
    },
}

impl std::fmt::Display for NetworkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetworkError::TruncatedData { section } => {
                write!(f, "Data too short for {section}")
            }
            NetworkError::TooManyNodes { count } => {
                write!(
                    f,
                    "Network has {count} nodes, exceeding the maximum of {MAX_NODE_COUNT} \
                     addressable by a u16 source index"
                )
            }
            NetworkError::InvalidInputCount {
                num_inputs,
                num_neurons,
            } => {
                write!(
                    f,
                    "Network declares {num_inputs} inputs but only {num_neurons} nodes; \
                     the input count must not exceed the node count"
                )
            }
            NetworkError::InvalidSynapseIndex {
                from_index,
                num_neurons,
            } => {
                write!(
                    f,
                    "Synapse source index {from_index} is out of bounds for a network \
                     with {num_neurons} nodes (valid indices are 0..{num_neurons})"
                )
            }
            NetworkError::InvalidSynapseSpan { neuron, end, len } => {
                write!(
                    f,
                    "Neuron {neuron} declares synapses up to index {end}, past the \
                     {len} synapses present"
                )
            }
            NetworkError::RetiredSquash { neuron, code } => {
                let name = match code {
                    35 => "HYPOT",
                    36 => "HYPOTv2",
                    _ => "unknown",
                };
                write!(
                    f,
                    "Neuron {neuron} declares retired squash code {code} ({name}); \
                     core no longer loads HYPOT or HYPOTv2 networks"
                )
            }
        }
    }
}

impl std::error::Error for NetworkError {}

// On `wasm32`, `CompiledNetwork::new` is a `#[wasm_bindgen(constructor)]`, which
// requires the error type to convert into a `JsValue`.
#[cfg(target_family = "wasm")]
impl From<NetworkError> for wasm_bindgen::JsValue {
    fn from(err: NetworkError) -> Self {
        wasm_bindgen::JsValue::from_str(&err.to_string())
    }
}

/// Neuron data structure for cache-efficient access
/// Issue #1175 - Use typed structs instead of tuples for neuron/synapse data
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeuronData {
    /// Bias value for the neuron
    pub bias: f32,
    /// Starting index in the synapses array
    pub start_synapse: u32,
    /// Number of synapses for this neuron
    pub num_synapses: u16,
    /// Squash function type
    pub squash_type: u8,
    /// Whether this is a constant neuron
    pub is_constant: bool,
}

/// Maximum number of nodes a [`CompiledNetwork`] may contain.
///
/// Issue #177 - [`SynapseData::from_index`] is a `u16`, so the largest source-node
/// index is `u16::MAX` (65535) and a network may hold at most `u16::MAX + 1`
/// (65536) nodes. Networks exceeding this are rejected at load time with
/// [`NetworkError::TooManyNodes`] rather than silently truncating indices.
pub const MAX_NODE_COUNT: usize = u16::MAX as usize + 1;

/// Synapse data structure for cache-efficient access
/// Issue #1175 - Use typed structs instead of tuples for neuron/synapse data
///
/// Issue #177 - Narrowed `from_index` from `u32` to `u16` and dropped the explicit
/// padding so the struct is **8 bytes** instead of 12 (33% less memory streamed
/// per forward pass). `repr(C)` lays this out as `weight` (4) + `from_index` (2) +
/// `synapse_type` (1) + 1 trailing pad byte = 8, keeping 4-byte alignment for the
/// SIMD weight loads. The on-wire format already stores `from_index` as a `u16`,
/// so no precision is lost; see [`MAX_NODE_COUNT`] for the enforced node ceiling.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct SynapseData {
    /// Weight of the synapse
    pub weight: f32,
    /// Index of the source neuron (≤ `u16::MAX`; see [`MAX_NODE_COUNT`])
    pub from_index: u16,
    /// Synapse type (for IF activation)
    pub synapse_type: u8,
}

/// Build the struct-of-arrays view of the hot synapse fields (Issue #533).
///
/// The single home of the rule that says what
/// [`CompiledNetwork::hot_weights`] / [`CompiledNetwork::hot_from`] contain:
/// `synapses[i].weight` and `synapses[i].from_index` in **exactly** the order
/// `synapses` holds them, one entry per synapse. Every construction path calls
/// this — the binary deserialiser [`CompiledNetwork::new`] and
/// [`crate::creature::compile_creature`] — so the two views cannot drift.
///
/// The interleaved gather reads only these two fields; splitting them out drops
/// the hot loop's synapse stream from 8 B to 6 B per synapse and gives the
/// prefetcher two clean sequential streams over `start..end`.
/// `synapse_type` stays on [`SynapseData`] for the aggregate/IF paths.
pub fn hot_synapse_soa(synapses: &[SynapseData]) -> (Vec<f32>, Vec<u16>) {
    let mut weights = Vec::with_capacity(synapses.len());
    let mut from = Vec::with_capacity(synapses.len());
    for s in synapses {
        weights.push(s.weight);
        from.push(s.from_index);
    }
    (weights, from)
}

/// Serialise the smallest network that loads and activates: 1 input, 1 identity
/// output, weight 1.0, bias 0.5.
///
/// Issue #625 - shared by the [`CompiledNetwork`] doctests that pin the field
/// encapsulation, so the refusing and the compiling halves of that pair are
/// driven by **one** fixture. A second copy could drift and let the
/// `compile_fail` half start failing for the wrong reason.
pub fn doc_fixture_bytes() -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&2u32.to_le_bytes()); // num_neurons
    data.extend_from_slice(&1u32.to_le_bytes()); // num_inputs
    data.extend_from_slice(&0.5_f64.to_le_bytes()); // bias
    data.push(SquashType::Identity as u8);
    data.push(0); // is_constant
    data.extend_from_slice(&1u16.to_le_bytes()); // num_synapses
    data.extend_from_slice(&0u16.to_le_bytes()); // from_index
    data.push(0); // synapse_type
    data.push(0); // padding
    data.extend_from_slice(&1.0_f64.to_le_bytes()); // weight
    data
}

/// Compiled network data structure
///
/// `Clone` is supported so native tools (for example the NEAT-AI scorer) can run
/// forward-only batch scoring on multiple threads, each with its own activation buffers.
///
/// Format (Issue #1125 - updated to support aggregate functions):
/// - Header: [num_neurons: u32, num_inputs: u32]
/// - Neuron data: For each neuron after inputs:
///   - [bias: f64, squash_type: u8, is_constant: u8, num_synapses: u16]
///   - Connections: [from_index: u16, synapse_type: u8, padding: u8, weight: f64] * num_connections
///
/// Synapse types (for IF activation):
///   - 0: Standard/Positive (used in weighted sum or as positive branch for IF)
///   - 1: Condition (for IF: summed to determine branch)
///   - 2: Negative (for IF: used when condition <= 0)
///   - 3: Positive (explicit, same as Standard for IF)
///
/// This compact format minimises memory access and enables efficient iteration.
/// Issue #1175 - Uses typed structs for better cache locality and compiler optimisation.
///
/// # Field invariant the forward pass relies on
///
/// [`Self::new`] rejects any `from_index` outside `0..num_neurons`
/// ([`NetworkError::InvalidSynapseIndex`]), and every activation buffer is sized
/// to `num_neurons`. The forward and batched-scoring paths discharge the
/// `simd::*_unchecked` index contract (Issue #613) from exactly that check, so
/// the invariant has to survive for as long as the value does.
///
/// Issue #625 makes it survive **by construction**: every field is private, so
/// the crate's own construction paths ([`Self::new`] and
/// [`crate::creature::compile_creature`]) are the only way to set one and safe
/// code outside the crate cannot write `synapses`, `hot_from`, `neurons`,
/// `activations` or `num_neurons` after validation, nor assemble the struct as
/// a literal that skips it. Consumers read the same data through the
/// borrow-only accessors — [`Self::neurons`], [`Self::synapses`],
/// [`Self::hot_weights`], [`Self::hot_from`], [`Self::activations`],
/// [`Self::hint_values`], [`Self::trace_data`], [`Self::num_neurons`],
/// [`Self::num_inputs`] — which hand out `&[T]`, never `&mut`. To change a
/// network, rebuild it through `new` rather than editing one in place.
///
/// The gate is the pair of doctests below. A doctest is compiled as its own
/// crate linking `neat_core`, so it *is* an out-of-crate safe caller — the exact
/// threat model. The first must not compile; the second is identical except that
/// it reads through the accessors, and it compiles **and runs**, so a refusal
/// can never come from a broken fixture rather than from the privacy rule
/// (AGENTS.md oracle rule 5). They run under `cargo test --doc`, which
/// `quality.sh` and the CI Rust job both execute.
///
/// The Issue #625 write is refused:
///
/// ```compile_fail
/// use neat_core::network::CompiledNetwork;
/// # fn main() {
/// let mut net = CompiledNetwork::new(&neat_core::network::doc_fixture_bytes()).unwrap();
/// net.synapses[0].from_index = 60_000;
/// net.hot_from[0] = 60_000;
/// let _ = net.activate(&[1.0], 1);
/// # }
/// ```
///
/// So is assembling the struct as a literal, which would skip validation
/// altogether:
///
/// ```compile_fail
/// use neat_core::network::CompiledNetwork;
/// # fn main() {
/// let net = CompiledNetwork { num_neurons: 2, num_inputs: 1, ..todo!() };
/// # let _ = net;
/// # }
/// ```
///
/// The same fixture read through the accessors compiles and activates:
///
/// ```
/// use neat_core::network::CompiledNetwork;
/// let mut net = CompiledNetwork::new(&neat_core::network::doc_fixture_bytes()).unwrap();
/// assert_eq!(net.synapses()[0].from_index, 0);
/// assert_eq!(net.hot_from()[0], 0);
/// assert_eq!(net.activations().len(), net.num_neurons());
/// // identity(2.0 * 1.0 + 0.5)
/// let out = net.activate(&[2.0], 1);
/// assert!((out[0] - 2.5).abs() < 1e-5, "{out:?}");
/// ```
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Clone)]
pub struct CompiledNetwork {
    /// Total number of neurons (including input)
    pub(crate) num_neurons: usize,
    /// Number of input neurons
    pub(crate) num_inputs: usize,
    /// Neuron metadata using typed struct for cache efficiency
    pub(crate) neurons: Vec<NeuronData>,
    /// Synapse data using typed struct for cache efficiency
    pub(crate) synapses: Vec<SynapseData>,
    /// Hot-path weights, struct-of-arrays view of `synapses[i].weight`
    /// (Issue #533). Built by [`hot_synapse_soa`] at every construction path;
    /// read only by the record-interleaved gather.
    pub(crate) hot_weights: Vec<f32>,
    /// Hot-path source indices, struct-of-arrays view of
    /// `synapses[i].from_index` (Issue #533). Same order and length as
    /// [`Self::synapses`] and [`Self::hot_weights`].
    pub(crate) hot_from: Vec<u16>,
    /// Activation buffer - reused across calls
    pub(crate) activations: Vec<f32>,
    /// Pre-allocated buffer for hint values in activate_and_trace
    /// Issue #1173 - Pre-allocate `Vec<f32>` buffers in CompiledNetwork struct
    pub(crate) hint_values_buffer: Vec<f32>,
    /// Pre-allocated buffer for trace data in activate_and_trace
    /// Issue #1173 - Eliminates heap allocation per call
    pub(crate) trace_data_buffer: Vec<f32>,
    /// Pre-allocated per-record activation buffers for the 4-way batch path.
    /// Issue #155 - Extends the #1173 buffer-reuse precedent to
    /// `activate_and_trace_batch_4way` so the 4 activation buffers are reused
    /// across calls instead of re-allocated each invocation.
    pub(crate) batch_activations: [Vec<f32>; 4],
    /// Pre-allocated per-record hint-value buffers for the 4-way batch path.
    /// Issue #155 - Reused across calls (zeroed per call), mirroring
    /// `hint_values_buffer`.
    pub(crate) batch_hints: [Vec<f32>; 4],
    /// Pre-allocated per-record trace-data buffers for the 4-way batch path.
    /// Issue #155 - Reused across calls (cleared per call), mirroring
    /// `trace_data_buffer`.
    pub(crate) batch_traces: [Vec<f32>; 4],
    /// Record-interleaved scratch for the fused MSE path
    /// (`inter[n * MSE_TILE_LANES + l]`). Sized
    /// `num_neurons * `[`crate::loss::MSE_TILE_LANES`] and reused across
    /// `mse_sum_batch_packed` calls instead of allocating per chunk
    /// (NEAT-AI-scorer#531). The 4-way remainder of that path reuses
    /// [`Self::batch_activations`].
    pub(crate) mse_inter: Vec<f32>,
}

impl CompiledNetwork {
    /// Assemble a network from typed parts, deriving every hot view and scratch
    /// buffer, and validating the index invariant the SIMD kernels rest on.
    ///
    /// Issue #625 - [`Self::new`] deserialises bytes; this is the one way to
    /// build a `CompiledNetwork` from parts already in memory, now that the
    /// fields are private and a struct literal is no longer expressible outside
    /// the crate. `neurons` holds one entry per **non-input** neuron in
    /// evaluation order, so the node count is `num_inputs + neurons.len()`.
    ///
    /// Both halves of the `simd::*_unchecked` contract are checked here, and a
    /// value that fails either is not produced:
    ///
    /// - every `from_index` is in `0..num_neurons`
    ///   ([`NetworkError::InvalidSynapseIndex`]), so the activation gather is in
    ///   bounds; and
    /// - every neuron's `start_synapse + num_synapses` is within the synapse
    ///   table ([`NetworkError::InvalidSynapseSpan`]), so the span walk is.
    ///
    /// A neuron declaring retired squash code 35 (`HYPOT`) or 36 (`HYPOTv2`) is
    /// refused with [`NetworkError::RetiredSquash`] (Issue #831), so it can never
    /// silently fall back to `IDENTITY`; that check is separate from the kernels'
    /// contract.
    ///
    /// A node count past [`MAX_NODE_COUNT`] is rejected with
    /// [`NetworkError::TooManyNodes`], as in [`Self::new`].
    pub fn from_parts(
        num_inputs: usize,
        neurons: Vec<NeuronData>,
        synapses: Vec<SynapseData>,
    ) -> Result<Self, NetworkError> {
        let num_neurons = num_inputs + neurons.len();
        if num_neurons > MAX_NODE_COUNT {
            return Err(NetworkError::TooManyNodes { count: num_neurons });
        }
        if let Some(bad) = synapses
            .iter()
            .find(|s| s.from_index as usize >= num_neurons)
        {
            return Err(NetworkError::InvalidSynapseIndex {
                from_index: bad.from_index,
                num_neurons,
            });
        }
        for (neuron, data) in neurons.iter().enumerate() {
            let end = data.start_synapse as usize + data.num_synapses as usize;
            if end > synapses.len() {
                return Err(NetworkError::InvalidSynapseSpan {
                    neuron,
                    end,
                    len: synapses.len(),
                });
            }
            if RETIRED_SQUASH_CODES.contains(&data.squash_type) {
                return Err(NetworkError::RetiredSquash {
                    neuron,
                    code: data.squash_type,
                });
            }
        }
        Ok(Self::assemble(num_inputs, neurons, synapses))
    }

    /// Derive the hot views and reusable scratch buffers around already-valid
    /// parts.
    ///
    /// Crate-internal and infallible: the single home of the buffer-sizing rule
    /// shared by [`Self::new`], [`Self::from_parts`] and
    /// [`crate::creature::compile_creature`]. Callers must have established the
    /// index invariant already — [`Self::from_parts`] validates it, while `new`
    /// and `compile_creature` build in-range indices as they read.
    pub(crate) fn assemble(
        num_inputs: usize,
        neurons: Vec<NeuronData>,
        synapses: Vec<SynapseData>,
    ) -> Self {
        let num_non_inputs = neurons.len();
        let num_neurons = num_inputs + num_non_inputs;

        // Issue #1173 - Pre-allocate trace data buffer with estimated capacity.
        // Estimate ~10% of neurons have aggregate functions (MINIMUM, MAXIMUM, IF);
        // each records 2 floats (neuron_idx, trace_info), plus a -1.0 terminator.
        let estimated_trace_size = (num_non_inputs / 10).max(1) * 2 + 1;

        // Issue #533 - struct-of-arrays view of the two fields the interleaved
        // gather reads, built from the same vector so it cannot drift.
        let (hot_weights, hot_from) = hot_synapse_soa(&synapses);

        CompiledNetwork {
            num_neurons,
            num_inputs,
            neurons,
            synapses,
            hot_weights,
            hot_from,
            activations: vec![0.0; num_neurons],
            hint_values_buffer: vec![0.0; num_non_inputs],
            trace_data_buffer: Vec::with_capacity(estimated_trace_size),
            // Issue #155 - Pre-allocate the 4-way batch scratch buffers
            batch_activations: [
                vec![0.0; num_neurons],
                vec![0.0; num_neurons],
                vec![0.0; num_neurons],
                vec![0.0; num_neurons],
            ],
            batch_hints: [
                vec![0.0; num_non_inputs],
                vec![0.0; num_non_inputs],
                vec![0.0; num_non_inputs],
                vec![0.0; num_non_inputs],
            ],
            batch_traces: [
                Vec::with_capacity(estimated_trace_size),
                Vec::with_capacity(estimated_trace_size),
                Vec::with_capacity(estimated_trace_size),
                Vec::with_capacity(estimated_trace_size),
            ],
            // NEAT-AI-scorer#531 — fused MSE interleaved scratch (reused).
            mse_inter: vec![0.0; num_neurons * MSE_TILE_LANES],
        }
    }

    /// Borrow the neuron metadata in evaluation order (non-input neurons only).
    ///
    /// Issue #625 - the fields carrying the `simd::*_unchecked` index invariant
    /// are private, so consumers read them through these borrow-only accessors.
    /// Each hands out a shared slice, never `&mut`, so a validated network
    /// cannot be edited into an out-of-bounds state after [`Self::new`].
    #[inline]
    pub fn neurons(&self) -> &[NeuronData] {
        &self.neurons
    }

    /// Borrow the synapse table, indexed by
    /// [`NeuronData::start_synapse`]`..start_synapse + `[`NeuronData::num_synapses`].
    #[inline]
    pub fn synapses(&self) -> &[SynapseData] {
        &self.synapses
    }

    /// Borrow the struct-of-arrays weight view of [`Self::synapses`] (Issue #533).
    #[inline]
    pub fn hot_weights(&self) -> &[f32] {
        &self.hot_weights
    }

    /// Borrow the struct-of-arrays source-index view of [`Self::synapses`] (Issue #533).
    #[inline]
    pub fn hot_from(&self) -> &[u16] {
        &self.hot_from
    }

    /// Borrow the activation buffer, which is always `num_neurons` long.
    #[inline]
    pub fn activations(&self) -> &[f32] {
        &self.activations
    }

    /// Borrow the pre-squash hint values recorded by the last
    /// `activate_and_trace*` call (one per non-input neuron).
    #[inline]
    pub fn hint_values(&self) -> &[f32] {
        &self.hint_values_buffer
    }

    /// Borrow the aggregate-function trace recorded by the last
    /// `activate_and_trace*` call.
    #[inline]
    pub fn trace_data(&self) -> &[f32] {
        &self.trace_data_buffer
    }

    /// Debug-only guard that the Issue #533 struct-of-arrays hot view still
    /// mirrors [`Self::synapses`] element-for-element.
    ///
    /// The two views are redundant by construction — [`hot_synapse_soa`] builds
    /// them from the same vector at every construction path — but they are two
    /// vectors, so an in-crate edit that touches one and not the other could let
    /// them drift (Issue #625 closed the out-of-crate half by making the fields
    /// private). Every entry point into the record-interleaved gather calls this
    /// first, so a drifted network fails loudly in debug and test builds rather
    /// than silently scoring wrong numbers. Compiles away entirely in release.
    #[inline]
    pub(crate) fn debug_assert_hot_soa(&self) {
        debug_assert_eq!(
            self.hot_weights.len(),
            self.synapses.len(),
            "Issue #533 - hot_weights must hold one entry per synapse"
        );
        debug_assert_eq!(
            self.hot_from.len(),
            self.synapses.len(),
            "Issue #533 - hot_from must hold one entry per synapse"
        );
        #[cfg(debug_assertions)]
        for (i, s) in self.synapses.iter().enumerate() {
            debug_assert_eq!(
                self.hot_weights[i].to_bits(),
                s.weight.to_bits(),
                "Issue #533 - hot_weights[{i}] drifted from synapses[{i}].weight"
            );
            debug_assert_eq!(
                self.hot_from[i], s.from_index,
                "Issue #533 - hot_from[{i}] drifted from synapses[{i}].from_index"
            );
        }
    }
}

#[cfg_attr(target_family = "wasm", wasm_bindgen)]
impl CompiledNetwork {
    /// Reset non-input activations to 0.0.
    ///
    /// This is important for parity with the JS implementation when
    /// `feedbackLoop=false` (stateless activation). Without this, the reused
    /// activation buffer can leak state between calls, effectively behaving
    /// like a feedback loop.
    pub fn reset_state(&mut self) {
        for i in self.num_inputs..self.num_neurons {
            self.activations[i] = 0.0;
        }
    }

    /// Create a new compiled network from serialised data
    ///
    /// Data format (all values little-endian):
    /// - u32: num_neurons
    /// - u32: num_inputs
    /// - For each non-input neuron:
    ///   - f32: bias
    ///   - u8: squash_type
    ///   - u8: is_constant (0 or 1)
    ///   - u16: num_synapses
    ///   - For each synapse:
    ///     - u16: from_index
    ///     - u8: synapse_type
    ///     - u8: padding
    ///     - f64: weight
    ///
    /// Refuses squash codes 35 and 36 (retired `HYPOT` / `HYPOTv2`, Issue #831)
    /// with [`NetworkError::RetiredSquash`], via [`Self::from_parts`].
    #[cfg_attr(target_family = "wasm", wasm_bindgen(constructor))]
    pub fn new(data: &[u8]) -> Result<CompiledNetwork, NetworkError> {
        if data.len() < 8 {
            return Err(NetworkError::TruncatedData { section: "header" });
        }

        let num_neurons = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
        let num_inputs = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;

        // Issue #177 - source indices are u16, so reject networks whose node count
        // would overflow the index space before reading any synapses.
        if num_neurons > MAX_NODE_COUNT {
            return Err(NetworkError::TooManyNodes { count: num_neurons });
        }

        // Issue #601 - `num_neurons - num_inputs` is a usize subtraction, so a header
        // claiming more inputs than nodes would wrap to a huge capacity (release
        // builds carry the Cargo default `overflow-checks = false`) and abort the
        // WASM module inside `Vec::with_capacity`. Reject the malformed header first.
        if num_inputs > num_neurons {
            return Err(NetworkError::InvalidInputCount {
                num_inputs,
                num_neurons,
            });
        }

        let num_non_inputs = num_neurons - num_inputs;

        let mut neurons = Vec::with_capacity(num_non_inputs);
        let mut synapses = Vec::new();
        let mut offset = 8;

        for _ in num_inputs..num_neurons {
            // Neuron header is 12 bytes with f64 bias.
            if offset + 12 > data.len() {
                return Err(NetworkError::TruncatedData { section: "neuron" });
            }

            let bias = f64::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
                data[offset + 4],
                data[offset + 5],
                data[offset + 6],
                data[offset + 7],
            ]);
            let squash_type = data[offset + 8];
            let is_constant = data[offset + 9] != 0;
            let num_synapse = u16::from_le_bytes([data[offset + 10], data[offset + 11]]);
            offset += 12;

            let start_synapse_idx = synapses.len() as u32;

            for _ in 0..num_synapse {
                // Synapse record is 12 bytes with f64 weight.
                if offset + 12 > data.len() {
                    return Err(NetworkError::TruncatedData { section: "synapse" });
                }

                let from_index = u16::from_le_bytes([data[offset], data[offset + 1]]);
                let synapse_type = data[offset + 2];
                // offset + 3 is padding
                let weight = f64::from_le_bytes([
                    data[offset + 4],
                    data[offset + 5],
                    data[offset + 6],
                    data[offset + 7],
                    data[offset + 8],
                    data[offset + 9],
                    data[offset + 10],
                    data[offset + 11],
                ]);
                offset += 12;

                synapses.push(SynapseData {
                    weight: weight as f32,
                    from_index,
                    synapse_type,
                });
            }

            neurons.push(NeuronData {
                bias: bias as f32,
                start_synapse: start_synapse_idx,
                num_synapses: num_synapse,
                squash_type,
                is_constant,
            });
        }

        // Issue #207 - every source index must be validated against the node count
        // before the network can be activated: the forward pass reads the activation
        // buffer (sized to num_neurons) with unchecked indexing keyed on from_index,
        // so an out-of-range index would be an out-of-bounds read (undefined
        // behaviour). Issue #625 - `from_parts` is the one home of that check and of
        // the span and retired-squash (Issue #831) checks beside it; delegating
        // keeps a single copy rather than re-inlining the scan here.
        // `neurons.len()` is exactly `num_non_inputs`, so it re-derives the same
        // `num_neurons` this loop read from the header.
        Self::from_parts(num_inputs, neurons, synapses)
    }

    /// Activate the network with the given input values
    /// Returns the output values
    /// Issue #1175 - Uses typed structs for better cache locality
    /// Issue #1177 - Inlines common squash functions to avoid function call overhead
    pub fn activate(&mut self, input: &[f32], num_outputs: usize) -> Vec<f32> {
        // Copy input values to activation buffer, zeroing any slot the record
        // does not cover (Issue #519 - see `load_record`).
        self.load_inputs(input);

        // Process each neuron in order
        for (neuron_idx, neuron) in self.neurons.iter().enumerate() {
            let actual_idx = self.num_inputs + neuron_idx;

            if neuron.is_constant {
                // Constant neuron - just set the bias value
                self.activations[actual_idx] = apply_limit_range(SquashType::Identity, neuron.bias);
            } else {
                let squash = SquashType::from(neuron.squash_type);
                let start_synapse = neuron.start_synapse as usize;
                let end_synapse = start_synapse + neuron.num_synapses as usize;

                // Handle aggregate functions differently (Issue #1125)
                let activation = match squash {
                    SquashType::Minimum => {
                        // MINIMUM: take the minimum of all weighted inputs + bias
                        let mut min_val = f32::INFINITY;
                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val < min_val {
                                min_val = val;
                            }
                        }
                        if min_val == f32::INFINITY {
                            neuron.bias
                        } else {
                            min_val + neuron.bias
                        }
                    }
                    SquashType::Maximum => {
                        // MAXIMUM: take the maximum of all weighted inputs + bias
                        let mut max_val = f32::NEG_INFINITY;
                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val > max_val {
                                max_val = val;
                            }
                        }
                        if max_val == f32::NEG_INFINITY {
                            neuron.bias
                        } else {
                            max_val + neuron.bias
                        }
                    }
                    SquashType::If => {
                        // IF: sum condition inputs, then use positive or negative branch
                        let mut condition_sum = 0.0f32;
                        let mut positive_sum = 0.0f32;
                        let mut negative_sum = 0.0f32;

                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;

                            match SynapseType::from(synapse.synapse_type) {
                                SynapseType::Condition => condition_sum += val,
                                SynapseType::Negative => negative_sum += val,
                                SynapseType::Positive | SynapseType::Standard => {
                                    positive_sum += val
                                }
                            }
                        }

                        if condition_sum > 0.0 {
                            positive_sum + neuron.bias
                        } else {
                            negative_sum + neuron.bias
                        }
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated Hypotenuse variant
                    SquashType::Hypotenuse => {
                        // Issue #1178 - Use SIMD-optimised sum of squares
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                            )
                        };
                        sum_sq.sqrt() + neuron.bias
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated HypotenuseV2 variant
                    SquashType::HypotenuseV2 => {
                        // Issue #1178 - Use SIMD-optimised sum of squares V2
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_v2_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        sum_sq.sqrt()
                    }
                    SquashType::Mean => {
                        let n = (end_synapse - start_synapse) as f32;
                        if n <= 0.0 {
                            neuron.bias
                        } else {
                            // Issue #1178 - Use SIMD-optimised weighted sum for Mean
                            // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                            // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                            let sum = unsafe {
                                weighted_sum_no_bias_simd_unchecked(
                                    &self.synapses,
                                    &self.activations,
                                    start_synapse,
                                    end_synapse,
                                )
                            };
                            sum / n + neuron.bias
                        }
                    }
                    _ => {
                        // Standard activation: weighted sum + bias, then apply squash
                        // Issue #1178 - Use SIMD-optimised weighted sum
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum = unsafe {
                            weighted_sum_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        // Issue #1177 - Inline common squash functions for performance
                        // These 4 functions cover ~80% of typical networks
                        inline_squash(neuron.squash_type, squash, sum)
                    }
                };

                // Clamp to the activation's expected output range to avoid NaN/Inf
                // propagation and to match the JS implementation's range limiting.
                self.activations[actual_idx] = apply_limit_range(squash, activation);
            }
        }

        // Extract outputs from the end of the activation buffer
        let output_start = self.num_neurons - num_outputs;
        let output_slice = &self.activations[output_start..];

        output_slice.to_vec()
    }

    /// Activate the network with the given input values, writing to a pre-allocated output buffer
    /// Issue #1171 - Avoids per-call Float32Array allocation overhead
    ///
    /// This method writes directly to the caller's output buffer instead of allocating
    /// a new Float32Array on each call. For repeated activations (e.g., scoring millions
    /// of records), this eliminates allocation overhead and GC pressure.
    ///
    /// # Arguments
    /// * `input` - Input values slice
    /// * `output` - Pre-allocated output buffer to write results into
    ///
    /// # Panics
    /// Panics if the output buffer length doesn't match num_outputs
    pub fn activate_into(&mut self, input: &[f32], output: &mut [f32]) {
        let num_outputs = output.len();

        // Copy input values to activation buffer, zeroing any slot the record
        // does not cover (Issue #519 - see `load_record`).
        self.load_inputs(input);

        // Process each neuron in order
        for (neuron_idx, neuron) in self.neurons.iter().enumerate() {
            let actual_idx = self.num_inputs + neuron_idx;

            if neuron.is_constant {
                // Constant neuron - just set the bias value
                self.activations[actual_idx] = apply_limit_range(SquashType::Identity, neuron.bias);
            } else {
                let squash = SquashType::from(neuron.squash_type);
                let start_synapse = neuron.start_synapse as usize;
                let end_synapse = start_synapse + neuron.num_synapses as usize;

                // Handle aggregate functions differently (Issue #1125)
                let activation = match squash {
                    SquashType::Minimum => {
                        // MINIMUM: take the minimum of all weighted inputs + bias
                        let mut min_val = f32::INFINITY;
                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val < min_val {
                                min_val = val;
                            }
                        }
                        if min_val == f32::INFINITY {
                            neuron.bias
                        } else {
                            min_val + neuron.bias
                        }
                    }
                    SquashType::Maximum => {
                        // MAXIMUM: take the maximum of all weighted inputs + bias
                        let mut max_val = f32::NEG_INFINITY;
                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val > max_val {
                                max_val = val;
                            }
                        }
                        if max_val == f32::NEG_INFINITY {
                            neuron.bias
                        } else {
                            max_val + neuron.bias
                        }
                    }
                    SquashType::If => {
                        // IF: sum condition inputs, then use positive or negative branch
                        let mut condition_sum = 0.0f32;
                        let mut positive_sum = 0.0f32;
                        let mut negative_sum = 0.0f32;

                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;

                            match SynapseType::from(synapse.synapse_type) {
                                SynapseType::Condition => condition_sum += val,
                                SynapseType::Negative => negative_sum += val,
                                SynapseType::Positive | SynapseType::Standard => {
                                    positive_sum += val
                                }
                            }
                        }

                        if condition_sum > 0.0 {
                            positive_sum + neuron.bias
                        } else {
                            negative_sum + neuron.bias
                        }
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated Hypotenuse variant
                    SquashType::Hypotenuse => {
                        // Issue #1178 - Use SIMD-optimised sum of squares
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                            )
                        };
                        sum_sq.sqrt() + neuron.bias
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated HypotenuseV2 variant
                    SquashType::HypotenuseV2 => {
                        // Issue #1178 - Use SIMD-optimised sum of squares V2
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_v2_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        sum_sq.sqrt()
                    }
                    SquashType::Mean => {
                        let n = (end_synapse - start_synapse) as f32;
                        if n <= 0.0 {
                            neuron.bias
                        } else {
                            // Issue #1178 - Use SIMD-optimised weighted sum for Mean
                            // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                            // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                            let sum = unsafe {
                                weighted_sum_no_bias_simd_unchecked(
                                    &self.synapses,
                                    &self.activations,
                                    start_synapse,
                                    end_synapse,
                                )
                            };
                            sum / n + neuron.bias
                        }
                    }
                    _ => {
                        // Standard activation: weighted sum + bias, then apply squash
                        // Issue #1178 - Use SIMD-optimised weighted sum
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum = unsafe {
                            weighted_sum_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        // Issue #1177 - Inline common squash functions for performance
                        // These 4 functions cover ~80% of typical networks
                        inline_squash(neuron.squash_type, squash, sum)
                    }
                };

                // Clamp to the activation's expected output range to avoid NaN/Inf
                // propagation and to match the JS implementation's range limiting.
                self.activations[actual_idx] = apply_limit_range(squash, activation);
            }
        }

        // Extract outputs from the end of the activation buffer
        // and copy directly to the caller's output buffer
        let output_start = self.num_neurons - num_outputs;
        output.copy_from_slice(&self.activations[output_start..output_start + num_outputs]);
    }

    /// Get the number of neurons in the network
    #[cfg_attr(target_family = "wasm", wasm_bindgen(getter))]
    pub fn num_neurons(&self) -> usize {
        self.num_neurons
    }

    /// Get the number of input neurons
    #[cfg_attr(target_family = "wasm", wasm_bindgen(getter))]
    pub fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Get the number of synapses in the network
    #[cfg_attr(target_family = "wasm", wasm_bindgen(getter))]
    pub fn num_synapses(&self) -> usize {
        self.synapses.len()
    }

    /// Activate the network and return a freshly allocated `Vec<f32>` of outputs.
    ///
    /// On WASM this surfaces as `activate_view`. The original wrapper crate
    /// returned a zero-copy view over the activations buffer; this safe variant
    /// returns a copy to keep the surface safe (no `unsafe` blocks). The JS
    /// signature is preserved so existing TS wrappers continue to compile.
    pub fn activate_view(&mut self, input: &[f32], num_outputs: usize) -> Vec<f32> {
        self.activate(input, num_outputs)
    }

    /// Activate the network with tracing for backpropagation support
    /// Issue #1121 - WASM Migration Phase 4: activateAndTrace
    /// Issue #1173 - Pre-allocate `Vec<f32>` buffers in CompiledNetwork struct
    /// Issue #1175 - Uses typed structs for better cache locality
    /// Issue #1177 - Inlines common squash functions to avoid function call overhead
    ///
    /// Returns a combined result containing:
    /// - Output activation values (num_outputs floats)
    /// - All non-input neuron activations (for state.activations)
    /// - Pre-squash values (hintValues) for all non-input neurons
    /// - Trace data for aggregate functions
    ///
    /// The result format is a Float32Array:
    /// - [0..num_outputs): output activation values
    /// - [num_outputs..num_outputs+num_non_inputs): post-squash activations
    /// - [num_outputs+num_non_inputs..num_outputs+2*num_non_inputs): pre-squash values (hintValues)
    /// - [num_outputs+2*num_non_inputs..]: trace data encoded as:
    ///   - For each non-input neuron with aggregate squash:
    ///     - neuron_index (as f32, relative to input count)
    ///     - For MINIMUM/MAXIMUM: winning_local_synapse_index (as f32)
    ///     - For IF: branch_taken (1.0 = positive, 0.0 = negative)
    ///   - Terminated by -1.0
    pub fn activate_and_trace(&mut self, input: &[f32], num_outputs: usize) -> Vec<f32> {
        // Copy input values to activation buffer, zeroing any slot the record
        // does not cover (Issue #519 - see `load_record`).
        self.load_inputs(input);

        // Issue #1173 - Reuse pre-allocated trace data buffer instead of allocating
        // Track trace data for aggregate functions
        // Format: pairs of (neuron_relative_index, trace_info), terminated by -1.0
        self.trace_data_buffer.clear();

        // Use pre-allocated hint values buffer (Issue #1173)
        let num_non_inputs = self.num_neurons - self.num_inputs;
        // Issue #1173 - Use fill(0.0) instead of loop for better performance
        self.hint_values_buffer.fill(0.0);

        // Process each neuron in order
        for (neuron_idx, neuron) in self.neurons.iter().enumerate() {
            let actual_idx = self.num_inputs + neuron_idx;

            if neuron.is_constant {
                // Constant neuron - just set the bias value
                let b = neuron.bias;
                self.activations[actual_idx] = b;
                self.hint_values_buffer[neuron_idx] = b;
            } else {
                let squash = SquashType::from(neuron.squash_type);
                let start_synapse = neuron.start_synapse as usize;
                let num_synapse = neuron.num_synapses as usize;
                let end_synapse = start_synapse + num_synapse;

                // Handle aggregate functions differently (Issue #1125)
                let (activation, hint_value) = match squash {
                    SquashType::Minimum => {
                        // MINIMUM: take the minimum of all weighted inputs + bias
                        // Track which synapse provided the minimum value
                        let mut min_val = f32::INFINITY;
                        let mut min_local_idx: usize = 0;
                        for local_idx in 0..num_synapse {
                            let synapse_idx = start_synapse + local_idx;
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val < min_val {
                                min_val = val;
                                min_local_idx = local_idx;
                            }
                        }
                        // Record trace: neuron index and winning synapse local index
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(min_local_idx as f32);

                        let result = if min_val == f32::INFINITY {
                            neuron.bias
                        } else {
                            min_val + neuron.bias
                        };
                        // For aggregate functions, hintValue is the same as activation
                        (result, result)
                    }
                    SquashType::Maximum => {
                        // MAXIMUM: take the maximum of all weighted inputs + bias
                        // Track which synapse provided the maximum value
                        let mut max_val = f32::NEG_INFINITY;
                        let mut max_local_idx: usize = 0;
                        for local_idx in 0..num_synapse {
                            let synapse_idx = start_synapse + local_idx;
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;
                            if val > max_val {
                                max_val = val;
                                max_local_idx = local_idx;
                            }
                        }
                        // Record trace: neuron index and winning synapse local index
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(max_local_idx as f32);

                        let result = if max_val == f32::NEG_INFINITY {
                            neuron.bias
                        } else {
                            max_val + neuron.bias
                        };
                        // For aggregate functions, hintValue is the same as activation
                        (result, result)
                    }
                    SquashType::If => {
                        // IF: sum condition inputs, then use positive or negative branch
                        let mut condition_sum = 0.0f32;
                        let mut positive_sum = 0.0f32;
                        let mut negative_sum = 0.0f32;

                        for synapse_idx in start_synapse..end_synapse {
                            let synapse = &self.synapses[synapse_idx];
                            let val =
                                self.activations[synapse.from_index as usize] * synapse.weight;

                            match SynapseType::from(synapse.synapse_type) {
                                SynapseType::Condition => condition_sum += val,
                                SynapseType::Negative => negative_sum += val,
                                SynapseType::Positive | SynapseType::Standard => {
                                    positive_sum += val
                                }
                            }
                        }

                        // Record trace: neuron index and branch taken (1.0 = positive, 0.0 = negative)
                        let branch_taken = if condition_sum > 0.0 { 1.0f32 } else { 0.0f32 };
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(branch_taken);

                        let result = if condition_sum > 0.0 {
                            positive_sum + neuron.bias
                        } else {
                            negative_sum + neuron.bias
                        };
                        // For aggregate functions, hintValue is the same as activation
                        (result, result)
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated Hypotenuse variant
                    SquashType::Hypotenuse => {
                        // Issue #1178 - Use SIMD-optimised sum of squares
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                            )
                        };
                        let result = sum_sq.sqrt() + neuron.bias;
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(0.0f32);
                        (result, result)
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated HypotenuseV2 variant
                    SquashType::HypotenuseV2 => {
                        // Issue #1178 - Use SIMD-optimised sum of squares V2
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum_sq = unsafe {
                            weighted_sum_of_squares_v2_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        let result = sum_sq.sqrt();
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(0.0f32);
                        (result, result)
                    }
                    SquashType::Mean => {
                        let n = num_synapse as f32;
                        let result = if n <= 0.0 {
                            neuron.bias
                        } else {
                            // Issue #1178 - Use SIMD-optimised weighted sum for Mean
                            // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                            // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                            let sum = unsafe {
                                weighted_sum_no_bias_simd_unchecked(
                                    &self.synapses,
                                    &self.activations,
                                    start_synapse,
                                    end_synapse,
                                )
                            };
                            sum / n + neuron.bias
                        };
                        self.trace_data_buffer.push(neuron_idx as f32);
                        self.trace_data_buffer.push(0.0f32);
                        (result, result)
                    }
                    _ => {
                        // Standard activation: weighted sum + bias, then apply squash
                        // Issue #1178 - Use SIMD-optimised weighted sum
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let sum = unsafe {
                            weighted_sum_simd_unchecked(
                                &self.synapses,
                                &self.activations,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };
                        // Issue #1177 - Inline common squash functions for performance
                        let squashed = inline_squash(neuron.squash_type, squash, sum);
                        // For standard squash, hintValue is the pre-squash value (sum)
                        (squashed, sum)
                    }
                };

                // Clamp activation output to match JS range limiting and prevent
                // NaN/Inf propagation through the network.
                let activation_limited = apply_limit_range(squash, activation);

                self.activations[actual_idx] = activation_limited;

                // hintValues: for aggregate functions we expect hint==activation.
                // For standard squashes keep the pre-squash value.
                self.hint_values_buffer[neuron_idx] = if squash.is_aggregate() {
                    activation_limited
                } else {
                    hint_value
                };
            }
        }

        // Terminate trace data
        self.trace_data_buffer.push(-1.0);

        // Build result array:
        // - Output values (num_outputs)
        // - All non-input neuron activations (num_non_inputs)
        // - Pre-squash values / hintValues (num_non_inputs)
        // - Trace data
        let output_start = self.num_neurons - num_outputs;
        let result_len = num_outputs + (num_non_inputs * 2) + self.trace_data_buffer.len();
        let mut result: Vec<f32> = Vec::with_capacity(result_len);
        result.extend_from_slice(&self.activations[output_start..output_start + num_outputs]);
        result.extend_from_slice(&self.activations[self.num_inputs..]);
        result.extend_from_slice(&self.hint_values_buffer[..num_non_inputs]);
        result.extend_from_slice(&self.trace_data_buffer);
        result
    }

    /// Issue #1212 - Batch activate and trace for 4 records simultaneously.
    ///
    /// Processes 4 input records through the network in parallel, capturing trace
    /// data for backpropagation. Uses SIMD via
    /// [`weighted_sum_simd_4records_unchecked`] for standard squash functions.
    ///
    /// # Arguments
    /// * `inputs` - Packed input array: [input0..., input1..., input2..., input3...]
    /// * `input_size` - Number of input values per record
    /// * `num_outputs` - Number of output neurons
    ///
    /// # Returns
    /// Four `Vec<f32>` values, one per record. Each has the same format as `activate_and_trace`:
    /// [outputs..., activations..., hints..., trace_data...]
    pub fn activate_and_trace_batch_4way(
        &mut self,
        inputs: &[f32],
        input_size: usize,
        num_outputs: usize,
    ) -> Vec<f32> {
        let num_neurons = self.num_neurons;
        let num_inputs = self.num_inputs;
        let num_non_inputs = num_neurons - num_inputs;
        let effective_input_len = input_size.min(num_inputs);

        // Issue #155 - Reuse the preallocated 4-way scratch buffers instead of
        // allocating 12 fresh vectors per call. Reset each buffer to the same
        // initial state a fresh allocation would have: activations zeroed then
        // inputs re-copied, hints zeroed, traces cleared.
        for r in 0..4 {
            self.batch_activations[r].fill(0.0);
            self.batch_hints[r].fill(0.0);
            self.batch_traces[r].clear();
            let src = &inputs[r * input_size..r * input_size + effective_input_len];
            self.batch_activations[r][..effective_input_len].copy_from_slice(src);
        }

        // Destructure into per-record references for disjoint mutable access
        // within the processing loop (each field is a distinct borrow of self).
        let [act0, act1, act2, act3] = &mut self.batch_activations;
        let [hints0, hints1, hints2, hints3] = &mut self.batch_hints;
        let [trace0, trace1, trace2, trace3] = &mut self.batch_traces;

        // Process each neuron for all 4 records
        for (neuron_idx, neuron) in self.neurons.iter().enumerate() {
            let actual_idx = self.num_inputs + neuron_idx;

            if neuron.is_constant {
                let b = neuron.bias;
                act0[actual_idx] = b;
                act1[actual_idx] = b;
                act2[actual_idx] = b;
                act3[actual_idx] = b;
                hints0[neuron_idx] = b;
                hints1[neuron_idx] = b;
                hints2[neuron_idx] = b;
                hints3[neuron_idx] = b;
            } else {
                let squash = SquashType::from(neuron.squash_type);
                let start_synapse = neuron.start_synapse as usize;
                let num_synapse = neuron.num_synapses as usize;
                let end_synapse = start_synapse + num_synapse;

                match squash {
                    SquashType::Minimum => {
                        // Process each record independently for MINIMUM aggregate
                        Self::process_minimum_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            num_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    SquashType::Maximum => {
                        // Process each record independently for MAXIMUM aggregate
                        Self::process_maximum_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            num_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    SquashType::If => {
                        // Process each record independently for IF aggregate
                        Self::process_if_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            end_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated Hypotenuse variant
                    SquashType::Hypotenuse => {
                        // Hypotenuse needs per-record processing (sum of squares)
                        Self::process_hypotenuse_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            end_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    #[allow(deprecated)]
                    // #832: forward-pass arm for the deprecated HypotenuseV2 variant
                    SquashType::HypotenuseV2 => {
                        Self::process_hypotenuse_v2_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            end_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    SquashType::Mean => {
                        Self::process_mean_4way(
                            &self.synapses,
                            act0,
                            act1,
                            act2,
                            act3,
                            actual_idx,
                            neuron_idx,
                            neuron.bias,
                            start_synapse,
                            end_synapse,
                            num_synapse,
                            hints0,
                            hints1,
                            hints2,
                            hints3,
                            trace0,
                            trace1,
                            trace2,
                            trace3,
                        );
                    }
                    _ => {
                        // Standard squash: use SIMD 4-record weighted sum
                        // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                        // `from_index`, and `activations` is sized to `num_neurons` (Issue #207).
                        let (s0, s1, s2, s3) = unsafe {
                            weighted_sum_simd_4records_unchecked(
                                &self.synapses,
                                act0,
                                act1,
                                act2,
                                act3,
                                start_synapse,
                                end_synapse,
                                neuron.bias,
                            )
                        };

                        // Apply squash to all 4 records. The hot transcendental
                        // squashes (Tanh/Logistic/Gelu/Mish) evaluate every batch
                        // lane at once via the vectorised approximation (Issue
                        // #180); all other types keep the scalar inline squash so
                        // their numerics are unchanged.
                        let [sq0, sq1, sq2, sq3] = match squash_x4(squash, [s0, s1, s2, s3]) {
                            Some(vec) => vec,
                            None => [
                                inline_squash(neuron.squash_type, squash, s0),
                                inline_squash(neuron.squash_type, squash, s1),
                                inline_squash(neuron.squash_type, squash, s2),
                                inline_squash(neuron.squash_type, squash, s3),
                            ],
                        };

                        let a0 = apply_limit_range(squash, sq0);
                        let a1 = apply_limit_range(squash, sq1);
                        let a2 = apply_limit_range(squash, sq2);
                        let a3 = apply_limit_range(squash, sq3);

                        act0[actual_idx] = a0;
                        act1[actual_idx] = a1;
                        act2[actual_idx] = a2;
                        act3[actual_idx] = a3;

                        // Pre-squash values as hints for standard squash
                        hints0[neuron_idx] = s0;
                        hints1[neuron_idx] = s1;
                        hints2[neuron_idx] = s2;
                        hints3[neuron_idx] = s3;
                    }
                }
            }
        }

        // Terminate trace data for all 4 records
        trace0.push(-1.0);
        trace1.push(-1.0);
        trace2.push(-1.0);
        trace3.push(-1.0);

        // Build packed result: 4 records concatenated
        // Each record: [outputs..., activations..., hints..., trace_data...]
        // Prefix with per-record length so TypeScript can unpack
        let output_start = self.num_neurons - num_outputs;
        let record0_len = num_outputs + (num_non_inputs * 2) + trace0.len();
        let record1_len = num_outputs + (num_non_inputs * 2) + trace1.len();
        let record2_len = num_outputs + (num_non_inputs * 2) + trace2.len();
        let record3_len = num_outputs + (num_non_inputs * 2) + trace3.len();
        let total_len = 4 + record0_len + record1_len + record2_len + record3_len;

        let mut result: Vec<f32> = Vec::with_capacity(total_len);

        // Write 4 record lengths as header
        result.push(record0_len as f32);
        result.push(record1_len as f32);
        result.push(record2_len as f32);
        result.push(record3_len as f32);

        // Record 0
        result.extend_from_slice(&act0[output_start..output_start + num_outputs]);
        result.extend_from_slice(&act0[self.num_inputs..]);
        result.extend_from_slice(&hints0[..num_non_inputs]);
        result.extend_from_slice(trace0);

        // Record 1
        result.extend_from_slice(&act1[output_start..output_start + num_outputs]);
        result.extend_from_slice(&act1[self.num_inputs..]);
        result.extend_from_slice(&hints1[..num_non_inputs]);
        result.extend_from_slice(trace1);

        // Record 2
        result.extend_from_slice(&act2[output_start..output_start + num_outputs]);
        result.extend_from_slice(&act2[self.num_inputs..]);
        result.extend_from_slice(&hints2[..num_non_inputs]);
        result.extend_from_slice(trace2);

        // Record 3
        result.extend_from_slice(&act3[output_start..output_start + num_outputs]);
        result.extend_from_slice(&act3[self.num_inputs..]);
        result.extend_from_slice(&hints3[..num_non_inputs]);
        result.extend_from_slice(trace3);

        result
    }
}

/// Issue #1212 - Helper methods for batch activate_and_trace processing
impl CompiledNetwork {
    /// Load one record's inputs into the reused activation buffer.
    ///
    /// Delegates to [`load_record`] — the single home of the clamp-and-zero
    /// loading rule (Issue #445): copy `min(input.len(), num_inputs)` values
    /// and **zero** every input slot the record does not cover. The buffer is
    /// reused across calls, so without the zero-fill a record narrower than
    /// `num_inputs` would score against the previous call's values and disagree
    /// with the batched loaders (Issue #519).
    #[inline]
    fn load_inputs(&mut self, input: &[f32]) {
        load_record(&mut self.activations, input, self.num_inputs);
    }

    /// Process MINIMUM aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_minimum_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        num_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let mut min0 = f32::INFINITY;
        let mut min1 = f32::INFINITY;
        let mut min2 = f32::INFINITY;
        let mut min3 = f32::INFINITY;
        let mut idx0: usize = 0;
        let mut idx1: usize = 0;
        let mut idx2: usize = 0;
        let mut idx3: usize = 0;

        for local_idx in 0..num_synapse {
            let synapse = &synapses[start_synapse + local_idx];
            let from = synapse.from_index as usize;
            let w = synapse.weight;

            let v0 = act0[from] * w;
            let v1 = act1[from] * w;
            let v2 = act2[from] * w;
            let v3 = act3[from] * w;

            if v0 < min0 {
                min0 = v0;
                idx0 = local_idx;
            }
            if v1 < min1 {
                min1 = v1;
                idx1 = local_idx;
            }
            if v2 < min2 {
                min2 = v2;
                idx2 = local_idx;
            }
            if v3 < min3 {
                min3 = v3;
                idx3 = local_idx;
            }
        }

        let results = [
            if min0 == f32::INFINITY {
                bias
            } else {
                min0 + bias
            },
            if min1 == f32::INFINITY {
                bias
            } else {
                min1 + bias
            },
            if min2 == f32::INFINITY {
                bias
            } else {
                min2 + bias
            },
            if min3 == f32::INFINITY {
                bias
            } else {
                min3 + bias
            },
        ];

        let squash = SquashType::Minimum;
        act0[actual_idx] = apply_limit_range(squash, results[0]);
        act1[actual_idx] = apply_limit_range(squash, results[1]);
        act2[actual_idx] = apply_limit_range(squash, results[2]);
        act3[actual_idx] = apply_limit_range(squash, results[3]);

        hints0[neuron_idx] = act0[actual_idx];
        hints1[neuron_idx] = act1[actual_idx];
        hints2[neuron_idx] = act2[actual_idx];
        hints3[neuron_idx] = act3[actual_idx];

        trace0.push(neuron_idx as f32);
        trace0.push(idx0 as f32);
        trace1.push(neuron_idx as f32);
        trace1.push(idx1 as f32);
        trace2.push(neuron_idx as f32);
        trace2.push(idx2 as f32);
        trace3.push(neuron_idx as f32);
        trace3.push(idx3 as f32);
    }

    /// Process MAXIMUM aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_maximum_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        num_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let mut max0 = f32::NEG_INFINITY;
        let mut max1 = f32::NEG_INFINITY;
        let mut max2 = f32::NEG_INFINITY;
        let mut max3 = f32::NEG_INFINITY;
        let mut idx0: usize = 0;
        let mut idx1: usize = 0;
        let mut idx2: usize = 0;
        let mut idx3: usize = 0;

        for local_idx in 0..num_synapse {
            let synapse = &synapses[start_synapse + local_idx];
            let from = synapse.from_index as usize;
            let w = synapse.weight;

            let v0 = act0[from] * w;
            let v1 = act1[from] * w;
            let v2 = act2[from] * w;
            let v3 = act3[from] * w;

            if v0 > max0 {
                max0 = v0;
                idx0 = local_idx;
            }
            if v1 > max1 {
                max1 = v1;
                idx1 = local_idx;
            }
            if v2 > max2 {
                max2 = v2;
                idx2 = local_idx;
            }
            if v3 > max3 {
                max3 = v3;
                idx3 = local_idx;
            }
        }

        let results = [
            if max0 == f32::NEG_INFINITY {
                bias
            } else {
                max0 + bias
            },
            if max1 == f32::NEG_INFINITY {
                bias
            } else {
                max1 + bias
            },
            if max2 == f32::NEG_INFINITY {
                bias
            } else {
                max2 + bias
            },
            if max3 == f32::NEG_INFINITY {
                bias
            } else {
                max3 + bias
            },
        ];

        let squash = SquashType::Maximum;
        act0[actual_idx] = apply_limit_range(squash, results[0]);
        act1[actual_idx] = apply_limit_range(squash, results[1]);
        act2[actual_idx] = apply_limit_range(squash, results[2]);
        act3[actual_idx] = apply_limit_range(squash, results[3]);

        hints0[neuron_idx] = act0[actual_idx];
        hints1[neuron_idx] = act1[actual_idx];
        hints2[neuron_idx] = act2[actual_idx];
        hints3[neuron_idx] = act3[actual_idx];

        trace0.push(neuron_idx as f32);
        trace0.push(idx0 as f32);
        trace1.push(neuron_idx as f32);
        trace1.push(idx1 as f32);
        trace2.push(neuron_idx as f32);
        trace2.push(idx2 as f32);
        trace3.push(neuron_idx as f32);
        trace3.push(idx3 as f32);
    }

    /// Process IF aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_if_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        end_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let mut cond = [0.0f32; 4];
        let mut pos = [0.0f32; 4];
        let mut neg = [0.0f32; 4];

        for synapse_idx in start_synapse..end_synapse {
            let synapse = &synapses[synapse_idx];
            let from = synapse.from_index as usize;
            let w = synapse.weight;

            let v0 = act0[from] * w;
            let v1 = act1[from] * w;
            let v2 = act2[from] * w;
            let v3 = act3[from] * w;

            match SynapseType::from(synapse.synapse_type) {
                SynapseType::Condition => {
                    cond[0] += v0;
                    cond[1] += v1;
                    cond[2] += v2;
                    cond[3] += v3;
                }
                SynapseType::Negative => {
                    neg[0] += v0;
                    neg[1] += v1;
                    neg[2] += v2;
                    neg[3] += v3;
                }
                SynapseType::Positive | SynapseType::Standard => {
                    pos[0] += v0;
                    pos[1] += v1;
                    pos[2] += v2;
                    pos[3] += v3;
                }
            }
        }

        let squash = SquashType::If;
        let acts = [act0, act1, act2, act3];
        let hints = [hints0, hints1, hints2, hints3];
        let traces = [trace0, trace1, trace2, trace3];

        for (i, ((act, hint), trace)) in acts.into_iter().zip(hints).zip(traces).enumerate() {
            let branch = if cond[i] > 0.0 { 1.0f32 } else { 0.0f32 };
            let result = if cond[i] > 0.0 {
                pos[i] + bias
            } else {
                neg[i] + bias
            };
            let limited = apply_limit_range(squash, result);
            act[actual_idx] = limited;
            hint[neuron_idx] = limited;
            trace.push(neuron_idx as f32);
            trace.push(branch);
        }
    }

    /// Process Hypotenuse aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_hypotenuse_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        end_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let mut sq0 = 0.0f32;
        let mut sq1 = 0.0f32;
        let mut sq2 = 0.0f32;
        let mut sq3 = 0.0f32;

        for synapse_idx in start_synapse..end_synapse {
            let synapse = &synapses[synapse_idx];
            let from = synapse.from_index as usize;
            let w = synapse.weight;

            let v0 = act0[from] * w;
            let v1 = act1[from] * w;
            let v2 = act2[from] * w;
            let v3 = act3[from] * w;

            sq0 += v0 * v0;
            sq1 += v1 * v1;
            sq2 += v2 * v2;
            sq3 += v3 * v3;
        }

        #[allow(deprecated)] // #832: test fixture for the deprecated Hypotenuse variant
        let squash = SquashType::Hypotenuse;
        let results = [
            sq0.sqrt() + bias,
            sq1.sqrt() + bias,
            sq2.sqrt() + bias,
            sq3.sqrt() + bias,
        ];

        act0[actual_idx] = apply_limit_range(squash, results[0]);
        act1[actual_idx] = apply_limit_range(squash, results[1]);
        act2[actual_idx] = apply_limit_range(squash, results[2]);
        act3[actual_idx] = apply_limit_range(squash, results[3]);

        hints0[neuron_idx] = act0[actual_idx];
        hints1[neuron_idx] = act1[actual_idx];
        hints2[neuron_idx] = act2[actual_idx];
        hints3[neuron_idx] = act3[actual_idx];

        for trace in [trace0, trace1, trace2, trace3] {
            trace.push(neuron_idx as f32);
            trace.push(0.0f32);
        }
    }

    /// Process HypotenuseV2 aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_hypotenuse_v2_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        end_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let mut sq0 = 0.0f32;
        let mut sq1 = 0.0f32;
        let mut sq2 = 0.0f32;
        let mut sq3 = 0.0f32;

        for synapse_idx in start_synapse..end_synapse {
            let synapse = &synapses[synapse_idx];
            let from = synapse.from_index as usize;
            let w = synapse.weight;

            let v0 = bias + act0[from] * w;
            let v1 = bias + act1[from] * w;
            let v2 = bias + act2[from] * w;
            let v3 = bias + act3[from] * w;

            sq0 += v0 * v0;
            sq1 += v1 * v1;
            sq2 += v2 * v2;
            sq3 += v3 * v3;
        }

        #[allow(deprecated)] // #832: test fixture for the deprecated HypotenuseV2 variant
        let squash = SquashType::HypotenuseV2;
        let results = [sq0.sqrt(), sq1.sqrt(), sq2.sqrt(), sq3.sqrt()];

        act0[actual_idx] = apply_limit_range(squash, results[0]);
        act1[actual_idx] = apply_limit_range(squash, results[1]);
        act2[actual_idx] = apply_limit_range(squash, results[2]);
        act3[actual_idx] = apply_limit_range(squash, results[3]);

        hints0[neuron_idx] = act0[actual_idx];
        hints1[neuron_idx] = act1[actual_idx];
        hints2[neuron_idx] = act2[actual_idx];
        hints3[neuron_idx] = act3[actual_idx];

        for trace in [trace0, trace1, trace2, trace3] {
            trace.push(neuron_idx as f32);
            trace.push(0.0f32);
        }
    }

    /// Process Mean aggregate for 4 records
    #[allow(clippy::too_many_arguments)]
    fn process_mean_4way(
        synapses: &[SynapseData],
        act0: &mut [f32],
        act1: &mut [f32],
        act2: &mut [f32],
        act3: &mut [f32],
        actual_idx: usize,
        neuron_idx: usize,
        bias: f32,
        start_synapse: usize,
        end_synapse: usize,
        num_synapse: usize,
        hints0: &mut [f32],
        hints1: &mut [f32],
        hints2: &mut [f32],
        hints3: &mut [f32],
        trace0: &mut Vec<f32>,
        trace1: &mut Vec<f32>,
        trace2: &mut Vec<f32>,
        trace3: &mut Vec<f32>,
    ) {
        let n = num_synapse as f32;
        let squash = SquashType::Mean;

        if n <= 0.0 {
            let limited = apply_limit_range(squash, bias);
            act0[actual_idx] = limited;
            act1[actual_idx] = limited;
            act2[actual_idx] = limited;
            act3[actual_idx] = limited;
            hints0[neuron_idx] = limited;
            hints1[neuron_idx] = limited;
            hints2[neuron_idx] = limited;
            hints3[neuron_idx] = limited;
        } else {
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;

            for synapse_idx in start_synapse..end_synapse {
                let synapse = &synapses[synapse_idx];
                let from = synapse.from_index as usize;
                let w = synapse.weight;

                sum0 += act0[from] * w;
                sum1 += act1[from] * w;
                sum2 += act2[from] * w;
                sum3 += act3[from] * w;
            }

            let results = [
                sum0 / n + bias,
                sum1 / n + bias,
                sum2 / n + bias,
                sum3 / n + bias,
            ];

            act0[actual_idx] = apply_limit_range(squash, results[0]);
            act1[actual_idx] = apply_limit_range(squash, results[1]);
            act2[actual_idx] = apply_limit_range(squash, results[2]);
            act3[actual_idx] = apply_limit_range(squash, results[3]);

            hints0[neuron_idx] = act0[actual_idx];
            hints1[neuron_idx] = act1[actual_idx];
            hints2[neuron_idx] = act2[actual_idx];
            hints3[neuron_idx] = act3[actual_idx];
        }

        for trace in [trace0, trace1, trace2, trace3] {
            trace.push(neuron_idx as f32);
            trace.push(0.0f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Issue #177: SynapseData footprint + node-count invariant ----

    /// Serialise a minimal one-non-input-neuron, one-synapse network into the
    /// on-wire format understood by [`CompiledNetwork::new`]. `from_index` is
    /// written as the `u16` the format already uses, so the round-trip exercises
    /// the loader directly.
    fn serialise_single_synapse_network(
        num_neurons: u32,
        num_inputs: u32,
        from_index: u16,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&num_neurons.to_le_bytes());
        bytes.extend_from_slice(&num_inputs.to_le_bytes());
        // Exactly one non-input neuron (callers pass num_neurons - num_inputs == 1).
        bytes.extend_from_slice(&0.0f64.to_le_bytes()); // bias
        bytes.push(SquashType::Identity as u8); // squash_type
        bytes.push(0); // is_constant
        bytes.extend_from_slice(&1u16.to_le_bytes()); // num_synapses
        // One synapse referencing `from_index`.
        bytes.extend_from_slice(&from_index.to_le_bytes()); // from_index (u16)
        bytes.push(0); // synapse_type
        bytes.push(0); // padding byte
        bytes.extend_from_slice(&1.0f64.to_le_bytes()); // weight
        bytes
    }

    #[test]
    fn synapse_data_is_eight_bytes() {
        // Issue #177 - narrowing from_index to u16 + dropping padding must land the
        // struct at 8 bytes so the forward pass streams 33% less per synapse.
        assert_eq!(std::mem::size_of::<SynapseData>(), 8);
        // Alignment stays 4 so SIMD weight loads remain aligned.
        assert_eq!(std::mem::align_of::<SynapseData>(), 4);
    }

    #[test]
    fn new_rejects_networks_exceeding_max_node_count() {
        // A header declaring more than MAX_NODE_COUNT nodes must fail fast with a
        // clear TooManyNodes error rather than silently truncating source indices.
        let too_many = (MAX_NODE_COUNT + 1) as u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&too_many.to_le_bytes()); // num_neurons
        bytes.extend_from_slice(&0u32.to_le_bytes()); // num_inputs

        match CompiledNetwork::new(&bytes) {
            Err(NetworkError::TooManyNodes { count }) => assert_eq!(count, MAX_NODE_COUNT + 1),
            Err(other) => panic!("expected TooManyNodes, got {other:?}"),
            Ok(_) => panic!("expected TooManyNodes error, network loaded"),
        }
    }

    #[test]
    fn new_accepts_max_node_count_boundary() {
        // Exactly MAX_NODE_COUNT nodes is the largest network the u16 index allows.
        let bytes =
            serialise_single_synapse_network(MAX_NODE_COUNT as u32, (MAX_NODE_COUNT - 1) as u32, 0);
        let net = CompiledNetwork::new(&bytes).expect("boundary node count must load");
        assert_eq!(net.num_neurons, MAX_NODE_COUNT);
    }

    #[test]
    fn new_preserves_high_source_index() {
        // A high source index (close to u16::MAX) must round-trip without truncation,
        // proving the narrowed u16 field still addresses the full node range.
        let high = 64_000u16;
        let bytes = serialise_single_synapse_network(65_000, 64_999, high);
        let net = CompiledNetwork::new(&bytes).expect("network must load");
        assert_eq!(net.synapses.len(), 1);
        assert_eq!(net.synapses[0].from_index, high);
    }

    // ---- Issue #207: synapse from_index bounds validated at load ----

    #[test]
    fn new_rejects_out_of_range_from_index() {
        // Issue #207 - a synapse whose from_index is >= num_neurons would drive an
        // out-of-bounds read in the unchecked SIMD forward pass. The loader must
        // reject it up front rather than deserialise an unsound network.
        let num_neurons = 4u32;
        let num_inputs = 3u32;
        // Only indices 0..=3 are valid; 4 is one past the end of the buffer.
        let bytes = serialise_single_synapse_network(num_neurons, num_inputs, num_neurons as u16);

        match CompiledNetwork::new(&bytes) {
            Err(NetworkError::InvalidSynapseIndex {
                from_index,
                num_neurons: n,
            }) => {
                assert_eq!(from_index, num_neurons as u16);
                assert_eq!(n, num_neurons as usize);
            }
            Err(other) => panic!("expected InvalidSynapseIndex, got {other:?}"),
            Ok(_) => panic!("expected InvalidSynapseIndex error, network loaded"),
        }
    }

    #[test]
    fn new_rejects_far_out_of_range_from_index() {
        // Issue #207 - the maximum u16 index must also be rejected when it exceeds
        // the node count, covering the top of the attacker-controllable range.
        let bytes = serialise_single_synapse_network(4, 3, u16::MAX);
        assert!(matches!(
            CompiledNetwork::new(&bytes),
            Err(NetworkError::InvalidSynapseIndex { .. })
        ));
    }

    #[test]
    fn new_accepts_max_valid_from_index() {
        // Issue #207 - the largest in-range index (num_neurons - 1) must still load,
        // proving the guard rejects only genuinely out-of-bounds indices.
        let bytes = serialise_single_synapse_network(4, 3, 3);
        let net = CompiledNetwork::new(&bytes).expect("in-range index must load");
        assert_eq!(net.synapses[0].from_index, 3);
    }

    // ---- Issue #601: input count validated against node count at load ----

    #[test]
    fn new_rejects_more_inputs_than_neurons() {
        // Issue #601 - the minimal malicious header (num_neurons = 0, num_inputs = 1)
        // underflowed `num_neurons - num_inputs` and aborted the module inside
        // `Vec::with_capacity`. It must now return a typed error.
        let mut header = Vec::new();
        header.extend_from_slice(&0u32.to_le_bytes()); // num_neurons
        header.extend_from_slice(&1u32.to_le_bytes()); // num_inputs

        match CompiledNetwork::new(&header) {
            Err(NetworkError::InvalidInputCount {
                num_inputs,
                num_neurons,
            }) => {
                assert_eq!(num_inputs, 1);
                assert_eq!(num_neurons, 0);
            }
            Err(other) => panic!("expected InvalidInputCount, got {other:?}"),
            Ok(_) => panic!("expected InvalidInputCount error, network loaded"),
        }
    }

    #[test]
    fn new_rejects_input_count_above_node_ceiling() {
        // Issue #601 - a header whose input count sits near the top of the u32 range
        // is refused for the same reason, so no attacker-chosen width slips past the
        // guard into the subtraction.
        let mut header = Vec::new();
        header.extend_from_slice(&(MAX_NODE_COUNT as u32).to_le_bytes()); // num_neurons
        header.extend_from_slice(&u32::MAX.to_le_bytes()); // num_inputs

        match CompiledNetwork::new(&header) {
            Err(NetworkError::InvalidInputCount {
                num_inputs,
                num_neurons,
            }) => {
                assert_eq!(num_inputs, u32::MAX as usize);
                assert_eq!(num_neurons, MAX_NODE_COUNT);
            }
            Err(other) => panic!("expected InvalidInputCount, got {other:?}"),
            Ok(_) => panic!("expected InvalidInputCount error, network loaded"),
        }
    }

    #[test]
    fn new_accepts_input_count_equal_to_node_count() {
        // Issue #601 - equality is the boundary the guard must not reject: an
        // all-input network has zero non-input neurons and loads from the header
        // alone, proving the check refuses only num_inputs > num_neurons.
        let mut header = Vec::new();
        header.extend_from_slice(&3u32.to_le_bytes()); // num_neurons
        header.extend_from_slice(&3u32.to_le_bytes()); // num_inputs

        let net = CompiledNetwork::new(&header).expect("all-input network must load");
        assert_eq!(net.num_neurons, 3);
        assert_eq!(net.num_inputs, 3);
        assert_eq!(net.neurons.len(), 0);
    }

    #[test]
    fn activate_is_bounded_for_loaded_network() {
        // Issue #207 - a network that loads successfully must never index past its
        // activation buffer during a forward pass. Every valid from_index is < the
        // buffer length (num_neurons), so activate() cannot read out of bounds.
        let bytes = serialise_single_synapse_network(4, 3, 2);
        let mut net = CompiledNetwork::new(&bytes).expect("network must load");
        let out = net.activate(&[1.0, 2.0, 3.0], 1);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_finite());
    }
}
