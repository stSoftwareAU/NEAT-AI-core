//! Issue #9 — Reverse-topological backpropagation loop lifted from
//! NEAT-AI `wasm_activation/src/topological_backprop.rs`.
//!
//! The WASM-facing `#[wasm_bindgen] propagate_topological(data: &[u8])` entry
//! over in `wasm_activation` is ABI plumbing — it packs a binary buffer to
//! avoid per-neuron JS↔WASM boundary crossings. The inner algorithm is
//! generic neural-network backprop, and every helper it calls
//! (`apply_fused_error_distribution`, `apply_distribute_elastic_error`,
//! `apply_unsquash`, `accumulate_weight_single`, `accumulate_bias_single`)
//! already lives in this crate. Only the assembly was stranded there.
//!
//! This module extracts the loop as [`propagate_topological_loop`], a plain
//! `pub fn` over decoded Rust structs. Native consumers (CLI, scorer,
//! discovery) can call it directly without going through a byte-packed ABI;
//! the WASM crate keeps its `#[wasm_bindgen]` shim that decodes the byte
//! buffer, calls this function, then re-encodes results with the TS↔WASM
//! sentinel contract (`-Infinity` = fall back to TS noChange path,
//! `+Infinity` = IF/MAX/MIN needs TS custom propagate).
//!
//! Upstream context:
//! - NEAT-AI #1954 — original WASM migration of the backprop loop.
//! - NEAT-AI #2341 — architecture decision to keep `wasm_activation` in NEAT-AI.
//! - NEAT-AI #2366 / #2369 — parent epic and source audit.

use crate::accumulate::{
    AccumulateField, accumulate_bias_single_checked, accumulate_weight_single_checked,
};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;
use crate::unsquash::apply_unsquash;
use std::fmt;

// ---------------------------------------------------------------------------
// Shared neuron-type codes.
//
// These values are part of the TS↔WASM contract (`WasmTopologicalBackprop.ts`
// mirrors the same constants). Kept as `pub const` for byte-packed ABI
// callers and as [`NeuronType`] for typed Rust callers.
// ---------------------------------------------------------------------------

/// Input neuron — receives external data, has no inward connections.
pub const NEURON_TYPE_INPUT: u8 = 0;
/// Hidden neuron — internal computation node.
pub const NEURON_TYPE_HIDDEN: u8 = 1;
/// Output neuron — produces network output.
pub const NEURON_TYPE_OUTPUT: u8 = 2;
/// Constant neuron — fixed activation, no inward connections.
pub const NEURON_TYPE_CONSTANT: u8 = 3;

/// Typed neuron category for the reverse-topological backprop loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NeuronType {
    /// Receives external data; never back-propagated through.
    Input = NEURON_TYPE_INPUT,
    /// Internal computation node.
    Hidden = NEURON_TYPE_HIDDEN,
    /// Produces network output.
    Output = NEURON_TYPE_OUTPUT,
    /// Fixed activation; never back-propagated through.
    Constant = NEURON_TYPE_CONSTANT,
}

impl From<u8> for NeuronType {
    fn from(v: u8) -> Self {
        match v {
            NEURON_TYPE_INPUT => NeuronType::Input,
            NEURON_TYPE_HIDDEN => NeuronType::Hidden,
            NEURON_TYPE_OUTPUT => NeuronType::Output,
            NEURON_TYPE_CONSTANT => NeuronType::Constant,
            // Unknown codes default to `Hidden` — the most permissive classification
            // (i.e. participates in backprop). The WASM-side decoder is expected to
            // validate incoming bytes before this point.
            _ => NeuronType::Hidden,
        }
    }
}

impl NeuronType {
    /// Returns true if this neuron never acts as a backprop *source*
    /// (i.e. we do not write back into its upstream accumulators).
    #[inline]
    pub fn is_terminal_upstream(self) -> bool {
        matches!(self, NeuronType::Input | NeuronType::Constant)
    }
}

// ---------------------------------------------------------------------------
// Decoded input structs
// ---------------------------------------------------------------------------

/// Per-neuron decoded input.
#[derive(Debug, Clone)]
pub struct NeuronInput {
    /// Activation squash code — matches [`SquashType`] discriminants.
    pub squash_type: u8,
    /// Neuron category — matches the `NEURON_TYPE_*` constants
    /// (`NEURON_TYPE_INPUT`, `NEURON_TYPE_HIDDEN`, `NEURON_TYPE_OUTPUT`,
    /// `NEURON_TYPE_CONSTANT`).
    pub neuron_type: u8,
    /// Whether this neuron participates in error distribution (sparseConfig).
    pub propagate_needed: bool,
    /// Whether this neuron should accumulate weight/bias updates (sparseConfig).
    pub update_needed: bool,
    /// Cached value-space hint for non-invertible unsquash.
    pub hint_value: f32,
    /// Range lower bound for target-activation clamping.
    pub range_low: f32,
    /// Range upper bound for target-activation clamping.
    pub range_high: f32,
    /// Adjusted activation snapshot (pre-computed at loop start).
    pub adjusted_activation: f32,
    /// Adjusted bias snapshot (pre-computed at loop start).
    pub adjusted_bias: f32,
}

/// Per-synapse decoded input.
#[derive(Debug, Clone, Copy)]
pub struct SynapseInput {
    /// Source neuron index.
    pub from: u32,
    /// Destination neuron index.
    pub to: u32,
    /// Original synapse weight (un-adjusted), passed to accumulate_weight.
    pub original_weight: f32,
    /// Adjusted weight snapshot (pre-computed at loop start).
    pub adjusted_weight: f32,
    /// Whether this synapse is a self-loop (from == to).
    pub is_self_loop: bool,
}

/// Full decoded input for [`propagate_topological_loop`].
///
/// Mirrors the byte-packed buffer the WASM ABI decodes: all fields are
/// snapshots pre-computed at loop start (no mid-loop state mutation needed).
#[derive(Debug, Clone)]
pub struct PropagateInput<'a> {
    /// Per-neuron data indexed by neuron id.
    pub neurons: &'a [NeuronInput],
    /// Per-synapse data indexed by synapse id.
    pub synapses: &'a [SynapseInput],
    /// Per-neuron: offset into `inward_synapse_indices` for this neuron's inward list.
    pub inward_starts: &'a [u32],
    /// Per-neuron: number of inward connections.
    pub inward_counts: &'a [u32],
    /// Flat array of global synapse indices forming each neuron's inward list.
    pub inward_synapse_indices: &'a [u32],
    /// Reverse topological order — output neurons first, hidden after
    /// downstream consumers. Input neurons excluded.
    pub reverse_topo_order: &'a [u32],
    /// Expected output values — length equals output-neuron count.
    pub expected: &'a [f32],
    /// Number of input neurons (also the lower bound below which we do not
    /// accumulate upstream target deltas).
    pub input_count: u32,
    /// Number of output neurons.
    pub output_count: u32,
    /// Plank constant — floating-point noise threshold.
    pub plank_constant: f32,
    /// Whether to apply sqrt-scaling to multi-path gradients (Issue #1872).
    pub normalise_gradients: bool,
}

// ---------------------------------------------------------------------------
// Decoded output structs
// ---------------------------------------------------------------------------

/// Per-neuron outcome — typed replacement for the WASM sentinel encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropagateOutcome {
    /// Neuron had no accumulated error signal or was sparse-skipped.
    /// The WASM shim should not touch this neuron's state.
    Skipped,
    /// Error below `plank_constant` — TS callers fall into the `noChange`
    /// recursive path. The WASM shim encodes this slot as `-Infinity` in the
    /// cached-activation field to trigger the TS-side bailout contract.
    NoChange {
        /// Cached adjusted activation that the noChange path should observe.
        cached_activation: f32,
    },
    /// IF/MAXIMUM/MINIMUM neuron — standard fused distribution is skipped;
    /// native callers invoke the custom propagate method themselves. The
    /// WASM shim encodes this as `+Infinity` in the cached-activation slot
    /// and stashes `target_activation` in the trace-activation slot.
    Special {
        /// Target activation passed to the TS custom propagate method.
        target_activation: f32,
    },
    /// Standard neuron — deltas accumulated into the NeuronState fields.
    Standard(StandardOutcome),
}

/// Per-neuron standard-path deltas.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StandardOutcome {
    /// Delta to add to `NeuronState.totalErrorAbsolute`.
    pub total_error_absolute_delta: f32,
    /// Cached adjusted activation — the new squashed output.
    pub cached_activation: f32,
    /// Whether this neuron is flagged `noChange` (because `!update_needed`).
    pub no_change: bool,
    /// Bias accumulation count delta (0 or 1).
    pub bias_count_delta: u32,
    /// Bias accumulation `totalBias` delta.
    pub total_bias_delta: f32,
    /// Bias accumulation `totalAdjustedBias` delta.
    pub total_adjusted_bias_delta: f32,
    /// Trace activation — `Some` when `update_needed`, `None` otherwise.
    pub trace_activation: Option<f32>,
}

/// Per-synapse accumulator delta (matches `accumulate_weight_single` output).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SynapseDelta {
    /// Count delta to add to `SynapseState.count`.
    pub count: f32,
    /// `totalPositiveActivation` delta.
    pub total_positive_activation: f32,
    /// `totalNegativeActivation` delta.
    pub total_negative_activation: f32,
    /// `countPositiveActivations` delta.
    pub count_positive: f32,
    /// `countNegativeActivations` delta.
    pub count_negative: f32,
    /// `totalPositiveAdjustedValue` delta.
    pub total_positive_adjusted_value: f32,
    /// `totalNegativeAdjustedValue` delta.
    pub total_negative_adjusted_value: f32,
}

/// Result of [`propagate_topological_loop`].
///
/// `Default` exists so a caller building the struct as a literal can spread
/// the rest — the Issue #930 phase-3 field addition relies on it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PropagateOutput {
    /// Per-neuron outcome — indexed by neuron id.
    pub neurons: Vec<PropagateOutcome>,
    /// Per-synapse accumulator deltas — indexed by synapse id.
    pub synapses: Vec<SynapseDelta>,
}

/// Counts of the Issue #930 numerical fallbacks, per loop run.
///
/// These are intended maths, not faults — the safe-zone collapse, the
/// weight² and equal sharing rules, and the plank-floor effective weight —
/// kept and counted so a training run can report how often each fired
/// instead of keeping it hidden.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PropagateFallbackCounts {
    /// No inward link had a usable safe zone, so the error was shared over
    /// weights (safeZoneFactor := 1 per link).
    pub safe_zone_collapses: u32,
    /// Shares fell back to weight² because the score denominator collapsed.
    pub weight_square_splits: u32,
    /// Shares were split equally — the last resort when weight² has no mass.
    pub equal_splits: u32,
    /// A below-plank weight was raised to the plank-floor effective weight
    /// so a dead path stays recoverable.
    pub plank_floors: u32,
}

/// Why [`propagate_topological_loop_checked`] refused the run (Issue #930).
///
/// Every variant names the neuron (and the synapse, where there is one) at
/// fault, so a training run can report it beside the record it was on. The
/// enum is `#[non_exhaustive]` so a later fault can be named without another
/// break.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PropagateError {
    /// A neuron's inward list references a synapse index past the synapse
    /// table. The legacy entry point answers this as a zeroed self-loop;
    /// the checked entry point refuses it, naming both halves.
    UnknownSynapseReference {
        /// The neuron whose inward list holds the bad reference.
        neuron: usize,
        /// The out-of-range synapse index.
        synapse_ref: u32,
    },
    /// An entry of `reverse_topo_order` is past the neuron table. The legacy
    /// entry point skips it.
    NeuronIndexOutOfRange {
        /// The entry's position in `reverse_topo_order`.
        position: usize,
        /// The out-of-range neuron index.
        neuron_ref: u32,
    },
    /// `output_count` is larger than the neuron table. The legacy entry point
    /// seeds the outputs that fit and stops.
    OutputCountExceedsNeurons {
        /// The declared output count.
        output_count: usize,
        /// The length of the neuron table.
        neuron_count: usize,
    },
    /// An output has no expected value. The legacy entry point seeds it with
    /// `0.0`.
    MissingExpected {
        /// The output's position (0-based) among the outputs.
        output: usize,
        /// The length of `expected`.
        expected_len: usize,
    },
    /// A neuron's inward list is missing from, or runs past, the inward
    /// tables. The legacy entry point panics on a missing offset and treats
    /// a short index table as unknown synapses.
    InwardListOutOfRange {
        /// The neuron whose inward list is out of range.
        neuron: usize,
    },
    /// A synapse's source neuron is past the neuron table. The legacy entry
    /// point panics without naming it.
    SynapseSourceOutOfRange {
        /// The neuron whose inward list holds the synapse.
        neuron: usize,
        /// The synapse index.
        synapse: usize,
        /// The out-of-range source neuron index.
        from: u32,
    },
    /// A neuron's target activation is not finite, which comes from a
    /// non-finite expected value, activation or accumulated delta.
    NonFiniteTarget {
        /// The neuron whose target is not finite.
        neuron: usize,
    },
    /// A value the loop reads or accumulates is not finite. The legacy entry
    /// point lets the update silently contribute nothing.
    NonFiniteValue {
        /// The neuron being processed.
        neuron: usize,
        /// The inward synapse the value belongs to; `None` for the neuron's
        /// own bias.
        synapse: Option<usize>,
        /// Which value is not finite.
        field: AccumulateField,
    },
    /// The target pushed upstream through a synapse is not finite, usually an
    /// f32 overflow from dividing by a small weight. The legacy entry point
    /// drops it.
    NonFiniteUpstreamTarget {
        /// The neuron being processed.
        neuron: usize,
        /// The inward synapse the target would cross.
        synapse: usize,
    },
    /// The synapse-role table handed to
    /// [`propagate_topological_loop_with_roles`] is not one role per synapse
    /// (Issue #929).
    SynapseRolesLengthMismatch {
        /// The length of the role table.
        roles: usize,
        /// The length of the synapse table.
        synapses: usize,
    },
}

impl fmt::Display for PropagateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSynapseReference {
                neuron,
                synapse_ref,
            } => write!(
                f,
                "neuron {neuron} references synapse {synapse_ref}, past the synapse table"
            ),
            Self::NeuronIndexOutOfRange {
                position,
                neuron_ref,
            } => write!(
                f,
                "reverse_topo_order[{position}] is neuron {neuron_ref}, past the neuron table"
            ),
            Self::OutputCountExceedsNeurons {
                output_count,
                neuron_count,
            } => write!(
                f,
                "{output_count} outputs declared over only {neuron_count} neurons"
            ),
            Self::MissingExpected {
                output,
                expected_len,
            } => write!(
                f,
                "output {output} has no expected value (expected holds {expected_len})"
            ),
            Self::InwardListOutOfRange { neuron } => write!(
                f,
                "neuron {neuron}'s inward list is missing from or runs past the inward tables"
            ),
            Self::SynapseSourceOutOfRange {
                neuron,
                synapse,
                from,
            } => write!(
                f,
                "synapse {synapse} into neuron {neuron} comes from neuron {from}, past the neuron table"
            ),
            Self::NonFiniteTarget { neuron } => {
                write!(f, "neuron {neuron} has a non-finite target activation")
            }
            Self::NonFiniteValue {
                neuron,
                synapse: Some(synapse),
                field,
            } => write!(
                f,
                "synapse {synapse} into neuron {neuron} has a non-finite {field}",
                field = field.name()
            ),
            Self::NonFiniteValue {
                neuron,
                synapse: None,
                field,
            } => write!(
                f,
                "neuron {neuron} has a non-finite {field}",
                field = field.name()
            ),
            Self::NonFiniteUpstreamTarget { neuron, synapse } => write!(
                f,
                "the upstream target through synapse {synapse} into neuron {neuron} is not finite"
            ),
            Self::SynapseRolesLengthMismatch { roles, synapses } => write!(
                f,
                "{roles} synapse roles were given for {synapses} synapses"
            ),
        }
    }
}

impl std::error::Error for PropagateError {}

/// How the loop answers a fault in its input or arithmetic.
///
/// The legacy entry point keeps the pre-Issue #930 shape (an unknown synapse
/// is a zeroed self-loop, everything else is skipped or contributes nothing)
/// until the registered consumers have migrated; the checked entry point
/// refuses the fault with a [`PropagateError`]. One loop body, two
/// behaviours — this enum is the phase-1 dual and goes when the legacy entry
/// point does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultHandling {
    /// Skip the fault as the legacy entry point always has.
    Legacy,
    /// Return the [`PropagateError`] naming the fault.
    FailLoud,
}

impl FaultHandling {
    /// `Err(fault)` under [`FaultHandling::FailLoud`]; `Ok(())` under
    /// [`FaultHandling::Legacy`], whose caller then skips as it always has.
    #[inline]
    fn refuse(self, fault: PropagateError) -> Result<(), PropagateError> {
        match self {
            Self::Legacy => Ok(()),
            Self::FailLoud => Err(fault),
        }
    }
}

// ---------------------------------------------------------------------------
// Main algorithm
// ---------------------------------------------------------------------------

/// Reverse-topological backpropagation loop.
///
/// Seeds output neurons with `(expected − activation)` error, then iterates
/// neurons in reverse topological order. Each neuron's accumulated target
/// delta is clamped to its activation range and converted to per-link error
/// via the fused error-distribution helper (with elastic-distribution
/// fallback when the safe zone collapses). Per-synapse weight statistics
/// and per-neuron bias statistics are accumulated as deltas rather than
/// in-place state mutation — callers apply them to their SynapseState /
/// NeuronState objects after the loop returns.
///
/// The pre-computed `adjusted_activation` / `adjusted_bias` / `adjusted_weight`
/// snapshots are used throughout; the loop does **not** recompute them as
/// state changes mid-iteration. This matches the WASM-path invariant (the
/// caller must use `batchSize > 1` — the TS fallback handles the in-loop
/// recomputation case).
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: an unknown synapse reference is answered as a zeroed self-loop, and a bad index or non-finite value is skipped or contributes nothing. Use `propagate_topological_loop_checked` for a typed refusal naming the neuron and the synapse."
)]
pub fn propagate_topological_loop(input: &PropagateInput<'_>) -> PropagateOutput {
    propagate_loop(input, FaultHandling::Legacy, None)
        .expect("the legacy fault handling never returns an error")
        .0
}

/// The Issue #930 checked form of [`propagate_topological_loop`].
///
/// Same loop, same numbers on a clean input, but every fault the legacy
/// loop hides is a typed [`PropagateError`] naming the neuron (and the
/// synapse, where there is one):
///
/// - an inward-synapse reference past the synapse table, instead of a zeroed
///   self-loop;
/// - a `reverse_topo_order` entry past the neuron table, too many outputs, a
///   missing expected value, an inward list outside the inward tables, or a
///   synapse whose source is past the neuron table, instead of a skip, a
///   `0.0` seed or an unnamed panic;
/// - a non-finite target, activation, weight or bias, or a weight or bias
///   update that comes out non-finite, instead of a silent zero contribution;
/// - an upstream target that is not finite (an f32 overflow through a small
///   weight), instead of a silent drop.
///
/// IF / MAXIMUM / MINIMUM neurons still come back as
/// [`PropagateOutcome::Special`]; [`propagate_topological_loop_with_roles`]
/// trains them in the loop instead (Issue #929).
///
/// The returned [`PropagateFallbackCounts`] report how often each numerical
/// fallback fired, for the training journal.
pub fn propagate_topological_loop_checked(
    input: &PropagateInput<'_>,
) -> Result<(PropagateOutput, PropagateFallbackCounts), PropagateError> {
    propagate_loop(input, FaultHandling::FailLoud, None)
}

/// The Issue #929 form of [`propagate_topological_loop_checked`]: aggregate
/// neurons are trained in the loop and never come back as
/// [`PropagateOutcome::Special`].
///
/// `synapse_roles` holds one [`SynapseType`] per entry of `input.synapses`.
/// For every aggregate neuron ([`SquashType::is_aggregate`]) the loop keeps
/// only the inward links that carried this record's activation, then
/// backpropagates through them as an `IDENTITY` sum — the presentation
/// NEAT-AI-Backpropagation's `PropagateLayout::linearise_aggregates` used to
/// build outside the core, which is the reference behaviour:
///
/// - `MINIMUM` / `MAXIMUM` keep the single winning link, judged by
///   `adjusted_weight × adjusted_activation`; the first link in the inward
///   list wins a tie.
/// - `IF` keeps the taken branch: positive and standard links when the
///   condition links sum above zero, negative links otherwise. Condition links
///   gate the branch and never carry its error.
/// - `MEAN` keeps every inward link.
///
/// Self-loops never carry an aggregate's error. An aggregate left with no
/// carrying link still accumulates its bias; nothing propagates upstream from
/// it. An aggregate upstream of another neuron is presented to the fused
/// error distribution as `IDENTITY` too.
///
/// Faults are refused exactly as [`propagate_topological_loop_checked`]
/// refuses them, and a non-finite link value an aggregate would compare is
/// refused too, as is a role table that is not one role per synapse
/// ([`PropagateError::SynapseRolesLengthMismatch`]).
///
/// A neuron whose error is below `plank_constant` is
/// [`PropagateOutcome::NoChange`] and propagates nothing upstream; the loop
/// does no further no-change recursion.
pub fn propagate_topological_loop_with_roles(
    input: &PropagateInput<'_>,
    synapse_roles: &[SynapseType],
) -> Result<(PropagateOutput, PropagateFallbackCounts), PropagateError> {
    if synapse_roles.len() != input.synapses.len() {
        return Err(PropagateError::SynapseRolesLengthMismatch {
            roles: synapse_roles.len(),
            synapses: input.synapses.len(),
        });
    }
    propagate_loop(input, FaultHandling::FailLoud, Some(synapse_roles))
}

/// `adjusted_weight × adjusted_activation` for one inward link of an
/// aggregate, refused when it is not finite.
fn aggregate_link_value(
    input: &PropagateInput<'_>,
    neuron: usize,
    syn_idx: usize,
) -> Result<f64, PropagateError> {
    let syn = &input.synapses[syn_idx];
    let activation = input.neurons[syn.from as usize].adjusted_activation;
    let field = if !activation.is_finite() {
        Some(AccumulateField::Activation)
    } else if !syn.adjusted_weight.is_finite() {
        Some(AccumulateField::CurrentWeight)
    } else {
        None
    };
    match field {
        Some(field) => Err(PropagateError::NonFiniteValue {
            neuron,
            synapse: Some(syn_idx),
            field,
        }),
        None => Ok(f64::from(syn.adjusted_weight) * f64::from(activation)),
    }
}

/// Narrow an aggregate's inward references to the links that carried this
/// record's activation (Issue #929). See
/// [`propagate_topological_loop_with_roles`] for the rules.
fn select_carrying_links(
    input: &PropagateInput<'_>,
    roles: &[SynapseType],
    squash: SquashType,
    neuron: usize,
    refs: &mut Vec<u32>,
) -> Result<(), PropagateError> {
    for &raw in refs.iter() {
        let syn_idx = raw as usize;
        let Some(syn) = input.synapses.get(syn_idx) else {
            return Err(PropagateError::UnknownSynapseReference {
                neuron,
                synapse_ref: raw,
            });
        };
        if syn.from as usize >= input.neurons.len() {
            return Err(PropagateError::SynapseSourceOutOfRange {
                neuron,
                synapse: syn_idx,
                from: syn.from,
            });
        }
    }
    refs.retain(|&raw| !input.synapses[raw as usize].is_self_loop);

    match squash {
        SquashType::Minimum | SquashType::Maximum => {
            let mut best: Option<(u32, f64)> = None;
            for &raw in refs.iter() {
                let value = aggregate_link_value(input, neuron, raw as usize)?;
                let better = match best {
                    None => true,
                    Some((_, b)) if squash == SquashType::Minimum => value < b,
                    Some((_, b)) => value > b,
                };
                if better {
                    best = Some((raw, value));
                }
            }
            refs.clear();
            refs.extend(best.map(|(raw, _)| raw));
        }
        SquashType::If => {
            let mut condition = 0.0f64;
            for &raw in refs.iter() {
                if roles[raw as usize] == SynapseType::Condition {
                    condition += aggregate_link_value(input, neuron, raw as usize)?;
                }
            }
            let take_positive = condition > 0.0;
            refs.retain(|&raw| match roles[raw as usize] {
                SynapseType::Condition => false,
                SynapseType::Negative => !take_positive,
                SynapseType::Positive | SynapseType::Standard => take_positive,
            });
        }
        // MEAN reduces the whole set, so every link carries.
        _ => {}
    }
    Ok(())
}

/// The squash an aggregate is presented as once its carrying links are
/// selected (Issue #929); every other squash is itself.
#[inline]
fn presented_squash(squash: SquashType, roles: Option<&[SynapseType]>) -> SquashType {
    if roles.is_some() && squash.is_aggregate() {
        SquashType::Identity
    } else {
        squash
    }
}

fn propagate_loop(
    input: &PropagateInput<'_>,
    handling: FaultHandling,
    roles: Option<&[SynapseType]>,
) -> Result<(PropagateOutput, PropagateFallbackCounts), PropagateError> {
    let neuron_count = input.neurons.len();
    let synapse_count = input.synapses.len();
    let input_count = input.input_count as usize;
    let mut fallback_counts = PropagateFallbackCounts::default();

    let mut neurons_out: Vec<PropagateOutcome> = vec![PropagateOutcome::Skipped; neuron_count];
    let mut synapses_out: Vec<SynapseDelta> = vec![SynapseDelta::default(); synapse_count];

    // Per-neuron accumulated target delta (signed sum) and path count.
    let mut target_delta_sum = vec![0.0f64; neuron_count];
    let mut target_delta_count = vec![0u32; neuron_count];

    // Seed output neurons with (expected − adjustedActivation).
    let output_count = input.output_count as usize;
    if output_count > neuron_count {
        handling.refuse(PropagateError::OutputCountExceedsNeurons {
            output_count,
            neuron_count,
        })?;
    }
    if output_count > 0 {
        let last_output_idx = neuron_count.saturating_sub(output_count);
        for i in 0..output_count {
            let idx = last_output_idx + i;
            if idx >= neuron_count {
                break;
            }
            let n = &input.neurons[idx];
            if !n.propagate_needed {
                continue;
            }
            let activation = n.adjusted_activation;
            let expected = match input.expected.get(i) {
                Some(&value) => value,
                None => {
                    handling.refuse(PropagateError::MissingExpected {
                        output: i,
                        expected_len: input.expected.len(),
                    })?;
                    0.0
                }
            };
            target_delta_sum[idx] = (expected - activation) as f64;
            target_delta_count[idx] = 1;
        }
    }

    let plank = input.plank_constant;
    let plank_f64 = plank as f64;

    // Issue #154 — reusable per-neuron scratch buffers, hoisted outside the
    // reverse-topo loop. Cleared and refilled per neuron so capacity is
    // retained across neurons instead of allocating nine fresh Vecs each time.
    // Fused error-distribution arguments over the neuron's inward list.
    let mut fused_squash_types: Vec<u8> = Vec::new();
    let mut fused_hint_values: Vec<f32> = Vec::new();
    let mut fused_activations: Vec<f32> = Vec::new();
    let mut fused_weights: Vec<f32> = Vec::new();
    // Per-link caches — indexed by position within the inward list.
    let mut from_activation_cache: Vec<f32> = Vec::new();
    let mut from_weight_cache: Vec<f32> = Vec::new();
    let mut from_value_cache: Vec<f32> = Vec::new();
    let mut synapse_idx_cache: Vec<usize> = Vec::new();
    let mut is_self_loop_cache: Vec<bool> = Vec::new();
    // The neuron's inward references, narrowed for an aggregate (Issue #929).
    let mut inward_refs: Vec<u32> = Vec::new();

    // Process each neuron exactly once in reverse topological order.
    for (position, &neuron_index_u32) in input.reverse_topo_order.iter().enumerate() {
        let neuron_index = neuron_index_u32 as usize;
        if neuron_index >= neuron_count {
            handling.refuse(PropagateError::NeuronIndexOutOfRange {
                position,
                neuron_ref: neuron_index_u32,
            })?;
            continue;
        }

        let count = target_delta_count[neuron_index];
        if count == 0 {
            continue;
        }

        let n = &input.neurons[neuron_index];
        if !n.propagate_needed {
            continue;
        }

        let activation = n.adjusted_activation;

        // Issue #1872 — sqrt-scaled gradient for multi-path neurons.
        let total_delta = if input.normalise_gradients && count > 1 {
            target_delta_sum[neuron_index] / (count as f64).sqrt()
        } else {
            target_delta_sum[neuron_index]
        };
        let requested_activation = activation as f64 + total_delta;
        let target_activation =
            requested_activation.clamp(n.range_low as f64, n.range_high as f64) as f32;
        if !target_activation.is_finite() {
            handling.refuse(PropagateError::NonFiniteTarget {
                neuron: neuron_index,
            })?;
        }

        let raw_error_abs = (target_activation - activation).abs();
        if raw_error_abs < plank {
            neurons_out[neuron_index] = PropagateOutcome::NoChange {
                cached_activation: activation,
            };
            continue;
        }

        let update_needed = n.update_needed;
        let no_change_flag = !update_needed;

        let neuron_squash = SquashType::from(n.squash_type);
        // Without synapse roles, IF / MAXIMUM / MINIMUM neurons are handed
        // back to the caller (Issue #929 removes this with the legacy entry
        // points).
        if roles.is_none()
            && matches!(
                neuron_squash,
                SquashType::If | SquashType::Maximum | SquashType::Minimum
            )
        {
            neurons_out[neuron_index] = PropagateOutcome::Special { target_activation };
            continue;
        }
        let squash = presented_squash(neuron_squash, roles);

        let current_bias = n.adjusted_bias;
        if !current_bias.is_finite() {
            handling.refuse(PropagateError::NonFiniteValue {
                neuron: neuron_index,
                synapse: None,
                field: AccumulateField::CurrentBias,
            })?;
        }
        let mut improved_value: f64 = current_bias as f64;

        let (start, list_length) = match (
            input.inward_starts.get(neuron_index),
            input.inward_counts.get(neuron_index),
        ) {
            (Some(&start), Some(&count)) => (start as usize, count as usize),
            // The legacy loop indexes the tables directly and panics here.
            _ if handling == FaultHandling::Legacy => (
                input.inward_starts[neuron_index] as usize,
                input.inward_counts[neuron_index] as usize,
            ),
            _ => {
                return Err(PropagateError::InwardListOutOfRange {
                    neuron: neuron_index,
                });
            }
        };

        // Reuse the hoisted scratch buffers: clear retains capacity, so the
        // push-based fill below reallocates only when this neuron's inward
        // list is longer than any seen so far.
        fused_squash_types.clear();
        fused_hint_values.clear();
        fused_activations.clear();
        fused_weights.clear();
        from_activation_cache.clear();
        from_weight_cache.clear();
        from_value_cache.clear();
        synapse_idx_cache.clear();
        is_self_loop_cache.clear();

        inward_refs.clear();
        for index in 0..list_length {
            let raw_syn_idx = match input.inward_synapse_indices.get(start + index) {
                Some(&raw) => raw,
                None => {
                    handling.refuse(PropagateError::InwardListOutOfRange {
                        neuron: neuron_index,
                    })?;
                    // The legacy shape: answered below as an unknown synapse.
                    u32::MAX
                }
            };
            // Refused here so faults are named in inward-list order; the
            // legacy shape is answered in the loop below.
            if raw_syn_idx as usize >= synapse_count {
                handling.refuse(PropagateError::UnknownSynapseReference {
                    neuron: neuron_index,
                    synapse_ref: raw_syn_idx,
                })?;
            }
            inward_refs.push(raw_syn_idx);
        }
        if let Some(roles) = roles
            && neuron_squash.is_aggregate()
        {
            select_carrying_links(input, roles, neuron_squash, neuron_index, &mut inward_refs)?;
        }
        let list_length = inward_refs.len();

        for &raw_syn_idx in &inward_refs {
            let syn_idx = raw_syn_idx as usize;
            synapse_idx_cache.push(syn_idx);

            if syn_idx >= synapse_count {
                handling.refuse(PropagateError::UnknownSynapseReference {
                    neuron: neuron_index,
                    synapse_ref: raw_syn_idx,
                })?;
                // Issue #930: the legacy shape until the consumers have
                // migrated — a zeroed self-loop.
                from_activation_cache.push(0.0f32);
                from_weight_cache.push(0.0f32);
                from_value_cache.push(0.0f32);
                fused_squash_types.push(SquashType::Identity as u8);
                fused_hint_values.push(0.0f32);
                fused_activations.push(0.0f32);
                fused_weights.push(0.0f32);
                is_self_loop_cache.push(true);
                continue;
            }

            let syn = input.synapses[syn_idx];
            if syn.is_self_loop {
                from_activation_cache.push(0.0f32);
                from_weight_cache.push(0.0f32);
                from_value_cache.push(0.0f32);
                fused_squash_types.push(SquashType::Identity as u8);
                fused_hint_values.push(0.0f32);
                fused_activations.push(0.0f32);
                fused_weights.push(0.0f32);
                is_self_loop_cache.push(true);
                continue;
            }

            let from = syn.from as usize;
            if from >= neuron_count && handling == FaultHandling::FailLoud {
                return Err(PropagateError::SynapseSourceOutOfRange {
                    neuron: neuron_index,
                    synapse: syn_idx,
                    from: syn.from,
                });
            }
            let from_neuron = &input.neurons[from];
            let from_activation = from_neuron.adjusted_activation;
            let from_weight = syn.adjusted_weight;
            let non_finite = if !from_activation.is_finite() {
                Some(AccumulateField::Activation)
            } else if !from_weight.is_finite() || !syn.original_weight.is_finite() {
                Some(AccumulateField::CurrentWeight)
            } else {
                None
            };
            if let Some(field) = non_finite {
                handling.refuse(PropagateError::NonFiniteValue {
                    neuron: neuron_index,
                    synapse: Some(syn_idx),
                    field,
                })?;
            }

            from_activation_cache.push(from_activation);
            from_weight_cache.push(from_weight);
            from_value_cache.push(from_weight * from_activation);
            fused_activations.push(from_activation);
            fused_weights.push(from_weight);
            is_self_loop_cache.push(false);

            let upstream_is_terminal =
                NeuronType::from(from_neuron.neuron_type).is_terminal_upstream();
            if upstream_is_terminal || !from_neuron.propagate_needed {
                fused_squash_types.push(SquashType::Identity as u8);
                fused_hint_values.push(0.0);
            } else {
                // An aggregate upstream is presented as IDENTITY (Issue #929);
                // every other code passes through as the caller sent it.
                let from_code = if roles.is_some()
                    && SquashType::from(from_neuron.squash_type).is_aggregate()
                {
                    SquashType::Identity as u8
                } else {
                    from_neuron.squash_type
                };
                fused_squash_types.push(from_code);
                fused_hint_values.push(from_neuron.hint_value);
            }
        }

        let (error, safe_zone_factors, per_link_error) = if list_length > 0 {
            let (fused, fused_fallback) =
                crate::fused_error::apply_fused_error_distribution_counted(
                    squash,
                    activation,
                    target_activation,
                    n.hint_value,
                    &fused_squash_types,
                    &fused_hint_values,
                    &fused_activations,
                    &fused_weights,
                )
                .expect("the loop's own slices are all list_length");
            // Issue #930: the fused pass's own secondary sharing rule, when
            // one fired, is part of the run's numerical-fallback report.
            match fused_fallback {
                Some(crate::elastic_distribution::ElasticFallback::WeightSquare) => {
                    fallback_counts.weight_square_splits += 1;
                }
                Some(crate::elastic_distribution::ElasticFallback::EqualSplit) => {
                    fallback_counts.equal_splits += 1;
                }
                None => {}
            }
            // Layout: [error, safeZone_0..safeZone_N, perLinkError_0..perLinkError_N]
            let err = fused[0];
            let mut safe_zones: Vec<f32> = fused[1..1 + list_length].to_vec();
            let per_link: Vec<f32> = fused[1 + list_length..1 + 2 * list_length].to_vec();

            // Block self-loops in the safe-zone vector so they are never chosen
            // as upstream error sinks.
            for i in 0..list_length {
                if is_self_loop_cache[i] {
                    safe_zones[i] = 0.0;
                }
            }

            // If no link has a usable safe zone, fall back to elastic
            // distribution over weights (safeZoneFactor := 1 per link).
            let mut has_usable = false;
            for &sz in &safe_zones {
                if sz.is_finite() && sz > plank {
                    has_usable = true;
                    break;
                }
            }

            let final_per_link = if has_usable {
                per_link
            } else {
                fallback_counts.safe_zone_collapses += 1;
                let fallback_safe = vec![1.0f32; list_length];
                let (shares, fallback) =
                    crate::elastic_distribution::apply_distribute_elastic_error_counted(
                        err,
                        &fused_activations,
                        &fallback_safe,
                        &from_weight_cache,
                        plank,
                    )
                    .expect("the loop's own slices are all list_length");
                match fallback {
                    Some(crate::elastic_distribution::ElasticFallback::WeightSquare) => {
                        fallback_counts.weight_square_splits += 1;
                    }
                    Some(crate::elastic_distribution::ElasticFallback::EqualSplit) => {
                        fallback_counts.equal_splits += 1;
                    }
                    None => {}
                }
                shares
            };

            (err, safe_zones, final_per_link)
        } else {
            (0.0f32, Vec::new(), Vec::new())
        };
        let _ = error; // `error` sum not directly needed below; retained for clarity.

        // Distribute error upstream and accumulate per-synapse weight deltas.
        for index in 0..list_length {
            if is_self_loop_cache[index] {
                continue;
            }
            let syn_idx = synapse_idx_cache[index];
            if syn_idx >= synapse_count {
                continue;
            }
            let syn = input.synapses[syn_idx];
            let from = syn.from as usize;
            let to = syn.to as usize;
            let _ = to; // not used beyond the self-loop guard above.

            let from_neuron = &input.neurons[from];
            let from_activation = from_activation_cache[index];
            let from_weight = from_weight_cache[index];

            let from_value = from_value_cache[index];
            let this_link_error = per_link_error.get(index).copied().unwrap_or(0.0);
            let target_from_value = from_value + this_link_error;

            let upstream_is_terminal =
                NeuronType::from(from_neuron.neuron_type).is_terminal_upstream();

            if !upstream_is_terminal
                && from_neuron.propagate_needed
                && (target_from_value - from_value).abs() > plank
            {
                // Issue #1654: minimum effective weight to keep dead-zero-weight
                // paths recoverable. Issue #930: counted, not hidden.
                let effective_weight = if from_weight.abs() > plank {
                    from_weight
                } else {
                    fallback_counts.plank_floors += 1;
                    let sign = if from_weight > 0.0 {
                        1.0
                    } else if from_weight < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    plank * sign
                };
                let target_from_activation = target_from_value / effective_weight;
                let safe_zone_factor = safe_zone_factors.get(index).copied().unwrap_or(1.0);
                if safe_zone_factor.is_finite() && safe_zone_factor > 0.0 {
                    // Issue #1873: clamp out-of-range upstream targets rather
                    // than dropping them.
                    let clamped_target =
                        target_from_activation.clamp(from_neuron.range_low, from_neuron.range_high);
                    if !clamped_target.is_finite() {
                        handling.refuse(PropagateError::NonFiniteUpstreamTarget {
                            neuron: neuron_index,
                            synapse: syn_idx,
                        })?;
                    }
                    if clamped_target.is_finite() && from >= input_count {
                        target_delta_sum[from] += (clamped_target - from_activation) as f64;
                        target_delta_count[from] = target_delta_count[from].saturating_add(1);
                    }
                }
            }

            // Accumulate per-synapse weight statistics.
            if update_needed && from_activation.abs() > plank {
                let (d_count, d_pos_act, d_neg_act, d_cnt_pos, d_cnt_neg, d_pos_adj, d_neg_adj) =
                    match accumulate_weight_single_checked(
                        syn.original_weight as f64,
                        target_from_value as f64,
                        from_activation as f64,
                        plank_f64,
                        0.0,
                        0.0,
                        0.0,
                    ) {
                        Ok(deltas) => deltas,
                        Err(field) => {
                            handling.refuse(PropagateError::NonFiniteValue {
                                neuron: neuron_index,
                                synapse: Some(syn_idx),
                                field,
                            })?;
                            // The legacy shape: the update contributes nothing.
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                        }
                    };
                let s = &mut synapses_out[syn_idx];
                s.count += d_count as f32;
                s.total_positive_activation += d_pos_act as f32;
                s.total_negative_activation += d_neg_act as f32;
                s.count_positive += d_cnt_pos as f32;
                s.count_negative += d_cnt_neg as f32;
                s.total_positive_adjusted_value += d_pos_adj as f32;
                s.total_negative_adjusted_value += d_neg_adj as f32;

                // `improvedValue` uses the *pre-computed* adjusted weight
                // snapshot — mid-loop recomputation is deliberately skipped
                // (matches the WASM-path invariant, caller guards with
                // batchSize > 1).
                improved_value += (from_activation * from_weight) as f64;
            }
        }

        // Bias accumulation + cached activation.
        let mut outcome = StandardOutcome {
            total_error_absolute_delta: raw_error_abs,
            cached_activation: 0.0,
            no_change: no_change_flag,
            bias_count_delta: 0,
            total_bias_delta: 0.0,
            total_adjusted_bias_delta: 0.0,
            trace_activation: None,
        };

        let limited_activation = if update_needed {
            let target_value = apply_unsquash(squash, target_activation, n.hint_value);
            let (d_count, d_total_bias, d_adj_bias) = match accumulate_bias_single_checked(
                target_value as f64,
                improved_value,
                current_bias as f64,
                plank_f64,
                0.0,
                0.0,
                0.0,
            ) {
                Ok(deltas) => deltas,
                Err(field) => {
                    handling.refuse(PropagateError::NonFiniteValue {
                        neuron: neuron_index,
                        synapse: None,
                        field,
                    })?;
                    // The legacy shape: the update contributes nothing.
                    (0.0, 0.0, 0.0)
                }
            };
            outcome.bias_count_delta = d_count as u32;
            outcome.total_bias_delta = d_total_bias as f32;
            outcome.total_adjusted_bias_delta = d_adj_bias as f32;

            // aBias is the snapshot (we do not recompute mid-loop).
            let a_bias = n.adjusted_bias;
            let pre_squash = improved_value as f32 + a_bias - current_bias;
            crate::squash::apply_squash(squash, pre_squash)
        } else {
            crate::squash::apply_squash(squash, improved_value as f32)
        };

        outcome.cached_activation = limited_activation;
        if update_needed {
            outcome.trace_activation = Some(limited_activation);
        }
        neurons_out[neuron_index] = PropagateOutcome::Standard(outcome);
    }

    Ok((
        PropagateOutput {
            neurons: neurons_out,
            synapses: synapses_out,
        },
        fallback_counts,
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(deprecated)] // Issue #930: these tests pin the legacy entry points until the consumers migrate
mod tests {
    use super::*;

    fn make_neuron(
        squash: SquashType,
        neuron_type: u8,
        adjusted_activation: f32,
        adjusted_bias: f32,
    ) -> NeuronInput {
        NeuronInput {
            squash_type: squash as u8,
            neuron_type,
            propagate_needed: true,
            update_needed: true,
            hint_value: 0.0,
            range_low: -1.0e6,
            range_high: 1.0e6,
            adjusted_activation,
            adjusted_bias,
        }
    }

    #[test]
    fn neuron_type_round_trips_constants() {
        assert_eq!(NeuronType::from(NEURON_TYPE_INPUT), NeuronType::Input);
        assert_eq!(NeuronType::from(NEURON_TYPE_HIDDEN), NeuronType::Hidden);
        assert_eq!(NeuronType::from(NEURON_TYPE_OUTPUT), NeuronType::Output);
        assert_eq!(NeuronType::from(NEURON_TYPE_CONSTANT), NeuronType::Constant);
        assert_eq!(NeuronType::Input as u8, 0);
        assert_eq!(NeuronType::Hidden as u8, 1);
        assert_eq!(NeuronType::Output as u8, 2);
        assert_eq!(NeuronType::Constant as u8, 3);
    }

    #[test]
    fn neuron_type_is_terminal_upstream_matches_semantics() {
        assert!(NeuronType::Input.is_terminal_upstream());
        assert!(NeuronType::Constant.is_terminal_upstream());
        assert!(!NeuronType::Hidden.is_terminal_upstream());
        assert!(!NeuronType::Output.is_terminal_upstream());
    }

    #[test]
    fn no_expected_error_yields_no_change_for_output() {
        // 2 inputs (0,1) → 1 output (2) with expected == activation ⇒ noChange.
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 1.0, 0.0),
        ];
        let synapses = vec![
            SynapseInput {
                from: 0,
                to: 2,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 2,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        let inward_starts = vec![0u32, 0, 0];
        let inward_counts = vec![0u32, 0, 2];
        let inward_indices = vec![0u32, 1];
        let order = vec![2u32];
        let expected = vec![1.0f32]; // exact match ⇒ zero error

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 2,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);
        // Neurons 0 and 1 (inputs) are never in the order and stay Skipped.
        assert_eq!(out.neurons[0], PropagateOutcome::Skipped);
        assert_eq!(out.neurons[1], PropagateOutcome::Skipped);
        // Neuron 2 is the seeded output; expected == activation ⇒ NoChange.
        match out.neurons[2] {
            PropagateOutcome::NoChange { cached_activation } => {
                assert!((cached_activation - 1.0).abs() < 1e-6);
            }
            other => panic!("expected NoChange, got {:?}", other),
        }
    }

    #[test]
    fn non_zero_error_produces_standard_outcome_and_upstream_delta() {
        // 2 inputs (0,1) → 1 hidden (2) → 1 output (3). Error at output
        // should propagate to hidden and also accumulate weight deltas.
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.6, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.4, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.5, 0.0),
        ];
        let synapses = vec![
            SynapseInput {
                from: 0,
                to: 2,
                original_weight: 0.5,
                adjusted_weight: 0.5,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 2,
                original_weight: 0.5,
                adjusted_weight: 0.5,
                is_self_loop: false,
            },
            SynapseInput {
                from: 2,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        let inward_starts = vec![0u32, 0, 0, 2];
        let inward_counts = vec![0u32, 0, 2, 1];
        let inward_indices = vec![0u32, 1, 2];
        let order = vec![3u32, 2u32];
        let expected = vec![1.0f32]; // target 1.0 vs activation 0.5 ⇒ error 0.5

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 2,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);

        // Output neuron must be Standard.
        match out.neurons[3] {
            PropagateOutcome::Standard(s) => {
                assert!(s.total_error_absolute_delta > 0.0);
                assert_eq!(s.bias_count_delta, 1);
                assert!(s.trace_activation.is_some());
            }
            other => panic!("neuron 3: expected Standard, got {:?}", other),
        }

        // Hidden neuron should have received accumulated error and produced
        // Standard output (not NoChange — error is substantial).
        match out.neurons[2] {
            PropagateOutcome::Standard(s) => {
                assert!(s.total_error_absolute_delta > 0.0);
            }
            PropagateOutcome::NoChange { .. } => {
                // Acceptable if the per-link error collapses to below plank,
                // but with these values it should not.
                panic!("hidden neuron unexpectedly NoChange");
            }
            other => panic!("neuron 2: expected Standard, got {:?}", other),
        }

        // Synapse 2 (hidden→output) should have accumulated a count delta.
        assert!(out.synapses[2].count > 0.0);
    }

    #[test]
    fn special_squash_yields_special_outcome() {
        // 3 inputs → 1 IF neuron output.
        let mut if_neuron = make_neuron(SquashType::If, NEURON_TYPE_OUTPUT, 0.2, 0.0);
        if_neuron.range_low = -1.0e6;
        if_neuron.range_high = 1.0e6;
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 1.0, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.0, 0.0),
            if_neuron,
        ];
        let synapses = vec![
            SynapseInput {
                from: 0,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 2,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        let inward_starts = vec![0u32, 0, 0, 0];
        let inward_counts = vec![0u32, 0, 0, 3];
        let inward_indices = vec![0u32, 1, 2];
        let order = vec![3u32];
        let expected = vec![0.9f32];

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 3,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);
        match out.neurons[3] {
            PropagateOutcome::Special { target_activation } => {
                assert!(target_activation.is_finite());
                assert!((target_activation - 0.9).abs() < 1e-4);
            }
            other => panic!("expected Special (IF), got {:?}", other),
        }
    }

    #[test]
    fn self_loop_synapse_is_blocked_from_upstream_feedback() {
        // 1 input (0) → 1 output (1) + self-loop on (1).
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.2, 0.0),
        ];
        let synapses = vec![
            SynapseInput {
                from: 0,
                to: 1,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 1,
                original_weight: 0.5,
                adjusted_weight: 0.5,
                is_self_loop: true,
            },
        ];
        let inward_starts = vec![0u32, 0];
        let inward_counts = vec![0u32, 2];
        let inward_indices = vec![0u32, 1];
        let order = vec![1u32];
        let expected = vec![0.9f32];

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 1,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);
        // Self-loop synapse (index 1) must have zero deltas.
        assert_eq!(out.synapses[1], SynapseDelta::default());
    }

    #[test]
    fn skipped_neurons_when_no_error_seeded() {
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.0, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.0, 0.0),
        ];
        let synapses = vec![SynapseInput {
            from: 0,
            to: 1,
            original_weight: 1.0,
            adjusted_weight: 1.0,
            is_self_loop: false,
        }];
        let inward_starts = vec![0u32, 0];
        let inward_counts = vec![0u32, 1];
        let inward_indices = vec![0u32];
        let order = vec![1u32];
        let expected: Vec<f32> = vec![0.0]; // matches ⇒ zero seeded error ⇒ NoChange.

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 1,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);
        // Error is exactly zero ⇒ raw_error_abs < plank ⇒ NoChange branch.
        assert!(matches!(out.neurons[1], PropagateOutcome::NoChange { .. }));
    }

    #[test]
    fn propagate_needed_false_on_output_skips_neuron() {
        // Output neuron with propagate_needed = false ⇒ not seeded, Skipped.
        let mut output = make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.0, 0.0);
        output.propagate_needed = false;
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 1.0, 0.0),
            output,
        ];
        let synapses = vec![SynapseInput {
            from: 0,
            to: 1,
            original_weight: 1.0,
            adjusted_weight: 1.0,
            is_self_loop: false,
        }];
        let inward_starts = vec![0u32, 0];
        let inward_counts = vec![0u32, 1];
        let inward_indices = vec![0u32];
        let order = vec![1u32];
        let expected = vec![0.9f32]; // would otherwise be Standard.

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 1,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };

        let out = propagate_topological_loop(&input);
        assert_eq!(out.neurons[1], PropagateOutcome::Skipped);
    }

    /// Multi-path fixture: one input → one hidden → **two** outputs, so the
    /// hidden neuron accumulates a target delta from each output and reaches
    /// `count == 2` — the condition that arms the sqrt-scaling branch.
    ///
    /// Returns the hidden neuron's `total_error_absolute_delta`, which is
    /// `|clamp(activation + total_delta) − activation|`; with the neuron range
    /// left wide open that is exactly `|total_delta|`, so normalisation is
    /// observable as a factor of `1/sqrt(2)` on the returned value.
    fn run_two_path_hidden(normalise: bool) -> f32 {
        let neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.0, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.0, 0.0),
        ];
        // 0 → 1, then 1 → 2 and 1 → 3: two downstream sinks feeding neuron 1.
        let synapses = vec![
            SynapseInput {
                from: 0,
                to: 1,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 2,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        // Inward lists: n0 none, n1 ← [s0], n2 ← [s1], n3 ← [s2].
        let inward_starts = vec![0u32, 0, 1, 2];
        let inward_counts = vec![0u32, 1, 1, 1];
        let inward_indices = vec![0u32, 1, 2];
        // Both outputs first, so neuron 1 is processed once both have
        // contributed their delta.
        let order = vec![2u32, 3, 1];
        let expected = vec![1.0f32, 1.0f32];

        let input = PropagateInput {
            neurons: &neurons,
            synapses: &synapses,
            inward_starts: &inward_starts,
            inward_counts: &inward_counts,
            inward_synapse_indices: &inward_indices,
            reverse_topo_order: &order,
            expected: &expected,
            input_count: 1,
            output_count: 2,
            plank_constant: 1e-7,
            normalise_gradients: normalise,
        };
        let out = propagate_topological_loop(&input);
        match out.neurons[1] {
            PropagateOutcome::Standard(s) => s.total_error_absolute_delta,
            other => panic!("expected Standard for the two-path hidden, got {:?}", other),
        }
    }

    #[test]
    fn normalise_gradients_scales_two_path_delta_by_inverse_sqrt_count() {
        let unnormalised = run_two_path_hidden(false);
        let normalised = run_two_path_hidden(true);

        // Guard against a vacuous 0 == 0 pass: the fixture must actually
        // propagate a delta to the hidden neuron.
        assert!(
            unnormalised > 1e-3,
            "fixture produced no delta to normalise: {unnormalised}"
        );

        // Both outputs contribute the same signed delta, so the raw sum is
        // identical in both runs and only the count == 2 sqrt-scaling differs:
        // normalised == unnormalised / sqrt(2).
        let want = unnormalised / 2.0f32.sqrt();
        assert!(
            (normalised - want).abs() <= 1e-4 * want,
            "expected {want} (unnormalised {unnormalised} / sqrt(2)), got {normalised}"
        );
    }

    #[test]
    fn normalise_gradients_is_a_no_op_for_single_path_neurons() {
        // Every neuron here has exactly one inbound path (count == 1), so the
        // sqrt-scaling branch is skipped and normalisation must be bit-for-bit
        // invisible.
        fn run(normalise: bool) -> f32 {
            let neurons = vec![
                make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_HIDDEN, 0.5, 0.0),
                make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.0, 0.0),
            ];
            // 2 inputs → 4 hiddens, each hidden → output.
            let mut synapses = Vec::new();
            for h in 2..6 {
                for i in 0..2 {
                    synapses.push(SynapseInput {
                        from: i,
                        to: h,
                        original_weight: 0.25,
                        adjusted_weight: 0.25,
                        is_self_loop: false,
                    });
                }
            }
            for h in 2..6 {
                synapses.push(SynapseInput {
                    from: h,
                    to: 6,
                    original_weight: 0.25,
                    adjusted_weight: 0.25,
                    is_self_loop: false,
                });
            }

            // Build inward mapping.
            let mut inward_starts = vec![0u32; 7];
            let mut inward_counts = vec![0u32; 7];
            let mut inward_indices: Vec<u32> = Vec::new();
            for nidx in 0..7usize {
                inward_starts[nidx] = inward_indices.len() as u32;
                let mut c = 0u32;
                for (si, s) in synapses.iter().enumerate() {
                    if s.to as usize == nidx {
                        inward_indices.push(si as u32);
                        c += 1;
                    }
                }
                inward_counts[nidx] = c;
            }

            let order = vec![6u32, 2, 3, 4, 5];
            let expected = vec![1.0f32];

            let input = PropagateInput {
                neurons: &neurons,
                synapses: &synapses,
                inward_starts: &inward_starts,
                inward_counts: &inward_counts,
                inward_synapse_indices: &inward_indices,
                reverse_topo_order: &order,
                expected: &expected,
                input_count: 2,
                output_count: 1,
                plank_constant: 1e-7,
                normalise_gradients: normalise,
            };
            let out = propagate_topological_loop(&input);
            // Measure the error delta on hidden neuron 2 — reflects the
            // propagated delta that arrived at this neuron via the output.
            match out.neurons[2] {
                PropagateOutcome::Standard(s) => s.total_error_absolute_delta,
                other => panic!("expected Standard for hidden, got {:?}", other),
            }
        }

        let unnormalised = run(false);
        let normalised = run(true);
        assert!(
            unnormalised > 1e-3,
            "fixture produced no delta at all: {unnormalised}"
        );
        assert_eq!(normalised, unnormalised);
    }

    #[test]
    fn scratch_buffer_reuse_does_not_leak_across_neurons() {
        // Regression for #154: the per-neuron error-distribution scratch
        // buffers are reused (cleared + refilled) across neurons within one
        // backward pass. A larger neuron processed earlier must not leak
        // stale entries into a smaller neuron processed later. We compute a
        // small 2-inward output neuron in two contexts and assert its outcome
        // and synapse deltas are bit-for-bit identical:
        //   (a) alone, and
        //   (b) immediately after a 3-inward neuron in the same pass.

        // Context (a): the small neuron on its own.
        let small_neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.6, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.3, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.4, 0.0),
        ];
        let small_synapses = vec![
            SynapseInput {
                from: 0,
                to: 2,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 2,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        let small_starts = vec![0u32, 0, 0];
        let small_counts = vec![0u32, 0, 2];
        let small_indices = vec![0u32, 1];
        let small_order = vec![2u32];
        let small_expected = vec![1.0f32];
        let small_input = PropagateInput {
            neurons: &small_neurons,
            synapses: &small_synapses,
            inward_starts: &small_starts,
            inward_counts: &small_counts,
            inward_synapse_indices: &small_indices,
            reverse_topo_order: &small_order,
            expected: &small_expected,
            input_count: 2,
            output_count: 1,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };
        let small_out = propagate_topological_loop(&small_input);

        // Context (b): a 3-inward neuron (index 3) processed BEFORE the
        // identical 2-inward small neuron (index 4) in the same pass.
        let big_neurons = vec![
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.6, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.3, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_INPUT, 0.7, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.2, 0.0),
            make_neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.4, 0.0),
        ];
        let big_synapses = vec![
            // Big neuron 3 inward: synapses 0,1,2.
            SynapseInput {
                from: 0,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 2,
                to: 3,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            // Small neuron 4 inward: synapses 3,4 — identical wiring to (a).
            SynapseInput {
                from: 0,
                to: 4,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
            SynapseInput {
                from: 1,
                to: 4,
                original_weight: 1.0,
                adjusted_weight: 1.0,
                is_self_loop: false,
            },
        ];
        let big_starts = vec![0u32, 0, 0, 0, 3];
        let big_counts = vec![0u32, 0, 0, 3, 2];
        let big_indices = vec![0u32, 1, 2, 3, 4];
        // Process the big neuron first, then the small one.
        let big_order = vec![3u32, 4u32];
        let big_expected = vec![0.9f32, 1.0f32];
        let big_input = PropagateInput {
            neurons: &big_neurons,
            synapses: &big_synapses,
            inward_starts: &big_starts,
            inward_counts: &big_counts,
            inward_synapse_indices: &big_indices,
            reverse_topo_order: &big_order,
            expected: &big_expected,
            input_count: 3,
            output_count: 2,
            plank_constant: 1e-7,
            normalise_gradients: false,
        };
        let big_out = propagate_topological_loop(&big_input);

        // The small neuron's outcome must be identical in both contexts.
        assert_eq!(
            big_out.neurons[4], small_out.neurons[2],
            "small neuron outcome changed when preceded by a larger neuron — scratch buffer leaked"
        );
        // And its two synapse deltas must be bit-for-bit identical.
        assert_eq!(
            big_out.synapses[3], small_out.synapses[0],
            "small neuron synapse[0] delta leaked from preceding neuron"
        );
        assert_eq!(
            big_out.synapses[4], small_out.synapses[1],
            "small neuron synapse[1] delta leaked from preceding neuron"
        );
    }
}
