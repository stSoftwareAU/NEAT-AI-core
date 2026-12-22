//! The JSON ABI over [`crate::compact_creature()`] (Issue #779).
//!
//! This module is a **translation layer and nothing else**, the same shape as
//! [`crate::prune_json`]: it parses a request, calls the native function, and
//! writes the result down. No rule and no threshold is decided here.
//!
//! # Requests
//!
//! ```json
//! { "creature": <CreatureExport>,
//!   "mode": "safe" | "aggressive" | "postPrune" | "traceDependent",
//!   "feedbackLoop": false,
//!   "omitNoOpCreature": false,
//!   "weightThreshold": 0.001,
//!   "frozenSynapses": [{ "fromUUID": "a", "toUUID": "b", "type": "standard" }],
//!   "traceDependent": {
//!     "candidates": [{ "trace": { "count": 4, "maximumActivation": 1.0,
//!                                 "minimumActivation": 0.0, "totalActivation": 2.0 },
//!                      "newbornGraceRemaining": 0 }],
//!     "shuffled": [0], "plankConstant": 0.25,
//!     "unitySlots": [{ "uuid": "c", "slot": 0 }], "unityUuid": "new-unity",
//!     "reconnectDraws": [0.5] } }
//! ```
//!
//! `traceDependent` is required in `"traceDependent"` mode and refused in every
//! other mode. Its `candidates[i].trace` may be `null`, its `totalActivation`
//! may be omitted, and `unitySlots` and `reconnectDraws` default to empty.
//!
//! `mode` defaults to `"safe"` and `feedbackLoop` to `false`. `weightThreshold`
//! defaults to [`AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`] and `frozenSynapses` to
//! none. Both are read only in `"aggressive"` mode, and a request that names
//! them in another mode is malformed rather than silently ignored. Every key is
//! `deny_unknown_fields`.
//!
//! `mcmc: { "temperature": number, "draws": [number] }` optionally enables the
//! existing probabilistic large-weight rescale in safe/aggressive modes. Draws
//! must be in `[0, 1)` and are consumed only for non-improving proposals when
//! temperature is positive, and only by the first pass of the fixed point
//! (Issue #894): a call makes one proposal round, so a worsening rescale
//! rejected there is not re-proposed or re-drawn by a later pass, which
//! accepts strictly improving rescales only. Non-positive temperature is
//! greedy. An exhausted
//! stream returns `MCMC_DRAWS_EXHAUSTED` with no candidate; surplus draws are
//! permitted. Other modes reject this option. No random generator runs in core.
//!
//! `"variants"` accepts the same options as aggressive mode and returns nested
//! `safe` and `aggressive` ordinary responses after one shared safe pass.
//! A safe refusal or RNG exhaustion fails the whole response; aggressive-only
//! failure preserves the safe response. Each nested success has its own provenance.
//!
//! Standalone `"simplify"` accepts `selectionDraw` in `[0, 1)` (default 0),
//! and `"tracedConstants"` requires `constants: [{ "uuid", "constantOutput" }]`.
//! `"mergeDuplicates"` reports `merged`; `"cleanupOrphans"` reports `removed`
//! and `converted`; `"removeHidden"` requires `neuronUUID`. These narrow
//! operations accept intermediate topology without running the safe pass, but
//! each refuses a rewrite that breaks the frozen-topology rule with
//! `FROZEN_TOPOLOGY` (Issue #964), judged against the request's creature with
//! its frozen marks applied.
//! `"repairInward"` requires `neuronUUID`, accepts `clearRoles` (default false),
//! and returns `merged`, `cleared`, `clearedRows` (indices of stripped rows),
//! and `sourceRows` (original row indices for
//! each retained row). It changes only that target, preserves first-row metadata
//! and memetic, and keeps encounter order; callers own their array/cache ordering.
//! `"exactZero"` accepts `probeSynapses: [{ "fromUUID", "toUUID", "type" }]`
//! (default none) — caller-marked temporary probe edges, matched by their
//! `(from, to, role)` triple; a role-less key matches only untyped edges and a
//! key matching no edge is ignored. The mode runs only the narrow exact-zero
//! prune ([`crate::compact_zero_weight::prune_zero_weight_synapses_with`], with
//! f32-underflow weights counted as exact zero) followed by the Issue #894
//! fixed-point orphan cleanup; it fabricates no edge (Issue #908), keeps the
//! `memetic` record, and answers `noOp` on a clean creature. It is the
//! replacement for NEAT-AI `fix()`'s TypeScript zero filter (Issue #967).
//! The simplify and traced-constant native owners are [`crate::compact_simplify`] and
//! [`crate::compact_traced_constants`]; no compaction rule lives in this layer.
//! Standard neuron/synapse `tags` survive canonical rewrites via
//! [`crate::compact_tags::CompactionTags`].
//!
//! # Responses
//!
//! ```json
//! { "ok": true, "outcome": "changed" | "noOp", "creature": <CreatureExport>,
//!   "steps": [{ "rule": "complementBypass", "removedNeurons": ["h"],
//!               "synapsesBefore": 4, "synapsesAfter": 2, "rescaledNeurons": 0 }],
//!   "oldNeurons": 1,
//!   "passes": 1,
//!   "provenance": { "crateVersion": "…", "sourceRevision": "…", "mode": "safe" } }
//! ```
//!
//! `omitNoOpCreature: true` omits `creature` only from successful `noOp`
//! reports, including nested variants. It defaults to `false`; changed reports
//! always include a creature. A caller opting in keeps its original on `noOp`.
//!
//! `passes` is the number of pipeline passes the fixed point took (Issue #894).
//!
//! ```json
//! { "ok": false, "failure": { "reason": "INVALID_CREATURE",
//!                             "message": "…", "malformed": false } }
//! ```
//!
//! `malformed: true` means the payload never reached the compaction. Its
//! reason is `MALFORMED_REQUEST`. Any other failure is a verdict on the
//! creature: `INVALID_CREATURE`, `NON_FINITE_MERGE`, `INVALID_THRESHOLD` or
//! `CLEANUP_REFUSED`, and in `"traceDependent"` mode `UNUSED_CHOICE_REFUSED`,
//! `NEURON_REMOVAL_REFUSED` or `RECONNECT_DRAWS_EXHAUSTED`. A successful
//! `"traceDependent"` answer carries `"unityConstant": { "uuid", "slot" }` when
//! the removal added a unity constant. The native `NaN` refusal maps to `INVALID_THRESHOLD`,
//! but a JSON number cannot be `NaN`, so that code is unreachable over the wire.
//!
//! A payload that is not a request, or that declares more neurons than the
//! boundary walks, is refused before any work. The function never panics.

use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::compact_aggressive_prune::AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD;
use crate::compact_creature::{
    CompactError, CompactMode, CompactOptions, CompactOutcome, CompactReport, CompactStep,
    TraceDependentPass, compact_creature_variants_until, compact_creature_with_tags_until,
};
use crate::compact_memetic_json::CreatureInput;
use crate::compact_simplify::simplify_creature;
use crate::compact_simplify_large_weights::McmcAcceptance;
use crate::compact_tags::{CompactionTags, parse_request_tags};
use crate::compact_traced_constants::{
    TracedConstant, TracedConstantRecord, fold_traced_constants,
};
use crate::compact_unity_constant::UnitySlot;
use crate::compact_unused_choice::{NeuronTraceStats, UnusedNeuronCandidate};
use crate::creature::declared_node_count;
use crate::creature_validate_json::{MALFORMED_REQUEST, oversized_detail};
use crate::frozen_topology::check_frozen_topology;
use crate::prune_cleanup::SynapseKey;
use crate::prune_json::{SynapseKeyJson, parse_role};
use serde_json::value::{RawValue, to_raw_value};

/// Reason: the payload is not a compaction request.
const REASON_MALFORMED: &str = "MALFORMED_REQUEST";
/// Reason: the creature broke the observation-width contract.
const REASON_INVALID_CREATURE: &str = "INVALID_CREATURE";
/// Reason: a parallel-bridge merge would have produced a non-finite number.
const REASON_NON_FINITE_MERGE: &str = "NON_FINITE_MERGE";
/// Reason: the aggressive pass refused its threshold.
const REASON_INVALID_THRESHOLD: &str = "INVALID_THRESHOLD";
/// Reason: cleanup refused the creature.
const REASON_CLEANUP_REFUSED: &str = "CLEANUP_REFUSED";
/// Reason: a rewrite broke the frozen-topology contract (Issue #964).
const REASON_FROZEN_TOPOLOGY: &str = "FROZEN_TOPOLOGY";
/// Reason: the trace-dependent choice refused its candidates or visit order.
const REASON_UNUSED_CHOICE_REFUSED: &str = "UNUSED_CHOICE_REFUSED";
/// Reason: the trace-dependent removal refused the chosen neuron or its slots.
const REASON_NEURON_REMOVAL_REFUSED: &str = "NEURON_REMOVAL_REFUSED";
/// Reason: the removal needed more reconnect draws than were supplied.
/// Reason: a deadline expired. The JSON ABI carries no deadline, so this is
/// unreachable over the wire.
const REASON_DEADLINE_EXCEEDED: &str = "DEADLINE_EXCEEDED";

/// A compaction request as it arrives on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CompactRequest<'a> {
    #[serde(borrow)]
    creature: CreatureInput<'a>,
    #[serde(default)]
    omit_no_op_creature: bool,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    feedback_loop: bool,
    #[serde(default)]
    weight_threshold: Option<f64>,
    #[serde(default)]
    frozen_synapses: Option<Vec<SynapseKeyJson>>,
    #[serde(default)]
    trace_dependent: Option<TraceDependentJson>,
    #[serde(default)]
    mcmc: Option<McmcJson>,
    #[serde(default)]
    selection_draw: Option<f64>,
    #[serde(default)]
    constants: Option<Vec<TracedConstant>>,
    #[serde(default, rename = "neuronUUID")]
    neuron_uuid: Option<String>,
    #[serde(default)]
    clear_roles: Option<bool>,
    #[serde(default)]
    probe_synapses: Option<Vec<SynapseKeyJson>>,
}

/// Caller-owned random stream for the existing probabilistic rescale rule.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McmcJson {
    temperature: f64,
    draws: Vec<f64>,
}

/// The `traceDependent` block on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TraceDependentJson {
    candidates: Vec<CandidateJson>,
    shuffled: Vec<usize>,
    plank_constant: f64,
    #[serde(default)]
    unity_slots: Vec<UnitySlotJson>,
    unity_uuid: String,
    #[serde(default)]
    reconnect_draws: Vec<f64>,
}

/// One `candidates` entry on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CandidateJson {
    trace: Option<TraceJson>,
    newborn_grace_remaining: u32,
}

/// One trace on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TraceJson {
    count: u64,
    maximum_activation: f64,
    minimum_activation: f64,
    #[serde(default)]
    total_activation: Option<f64>,
}

/// One unity slot on the wire, in both directions.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct UnitySlotJson {
    uuid: String,
    slot: u8,
}

impl From<&TraceDependentJson> for TraceDependentPass {
    fn from(json: &TraceDependentJson) -> Self {
        Self {
            candidates: json
                .candidates
                .iter()
                .map(|candidate| UnusedNeuronCandidate {
                    trace: candidate.trace.as_ref().map(|trace| NeuronTraceStats {
                        count: trace.count,
                        maximum_activation: trace.maximum_activation,
                        minimum_activation: trace.minimum_activation,
                        total_activation: trace.total_activation,
                    }),
                    newborn_grace_remaining: candidate.newborn_grace_remaining,
                })
                .collect(),
            shuffled: json.shuffled.clone(),
            plank_constant: json.plank_constant,
            unity_slots: json
                .unity_slots
                .iter()
                .map(|slot| UnitySlot {
                    uuid: slot.uuid.clone(),
                    slot: slot.slot,
                })
                .collect(),
            unity_uuid: json.unity_uuid.clone(),
            reconnect_draws: json.reconnect_draws.clone(),
        }
    }
}

/// Translate a request's mode and aggressive-only keys into native options.
///
/// Returns the malformed detail when the request names a mode this crate does
/// not carry, a key outside its mode, or a role it does not recognise.
fn options_from(request: &CompactRequest) -> Result<CompactOptions, String> {
    if request.selection_draw.is_some()
        || request.constants.is_some()
        || request.neuron_uuid.is_some()
        || request.clear_roles.is_some()
    {
        return Err(
            "selectionDraw and constants require their respective simplify or tracedConstants mode"
                .to_string(),
        );
    }
    if request.probe_synapses.is_some() && request.mode.as_deref() != Some("exactZero") {
        return Err("probeSynapses is read only in exactZero mode".to_string());
    }
    if request.trace_dependent.is_some() && request.mode.as_deref() != Some("traceDependent") {
        return Err("traceDependent is read only in traceDependent mode".to_string());
    }
    if let Some(mcmc) = &request.mcmc {
        if !matches!(
            request.mode.as_deref(),
            None | Some("safe" | "aggressive" | "variants")
        ) {
            return Err("mcmc is read only in safe, aggressive and variants modes".to_string());
        }
        if mcmc.draws.iter().any(|draw| !(0.0..1.0).contains(draw)) {
            return Err("mcmc draws must be in [0, 1)".to_string());
        }
    }
    let mode = match request.mode.as_deref() {
        Some("aggressive" | "variants") => CompactMode::Aggressive {
            weight_threshold: request
                .weight_threshold
                .unwrap_or(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD),
            frozen_synapses: frozen_keys(request.frozen_synapses.as_deref().unwrap_or(&[]))?,
        },
        named => {
            if request.weight_threshold.is_some() || request.frozen_synapses.is_some() {
                return Err(
                    "weightThreshold and frozenSynapses are read only in aggressive or variants mode"
                        .to_string(),
                );
            }
            match named {
                None | Some("safe") => CompactMode::Safe,
                Some("postPrune") => CompactMode::PostPrune,
                Some("traceDependent") => CompactMode::TraceDependent(
                    request
                        .trace_dependent
                        .as_ref()
                        .map(TraceDependentPass::from)
                        .ok_or("traceDependent mode needs a traceDependent block")?,
                ),
                Some(other) => {
                    return Err(format!(
                        "mode '{other}' is not one of safe, aggressive, postPrune, traceDependent"
                    ));
                }
            }
        }
    };

    Ok(CompactOptions {
        mode,
        feedback_loop: request.feedback_loop,
    })
}

/// Read each frozen key's role, refusing a spelling this crate does not carry.
pub(crate) fn frozen_keys(keys: &[SynapseKeyJson]) -> Result<Vec<SynapseKey>, String> {
    keys.iter()
        .map(|key| -> Result<SynapseKey, String> {
            Ok(SynapseKey {
                from_uuid: key.from_uuid.clone(),
                to_uuid: key.to_uuid.clone(),
                role: parse_role(key.synapse_type.as_deref())?,
            })
        })
        .collect()
}

/// The wire reason for a refused compaction: the one owner of the mapping, so
/// every JSON ABI over a compaction reports the same code for the same refusal.
pub(crate) fn compact_error_reason(error: &CompactError) -> &'static str {
    match error {
        CompactError::Creature(_) => REASON_INVALID_CREATURE,
        CompactError::ParallelBridge(_) => REASON_NON_FINITE_MERGE,
        CompactError::Aggressive(_) => REASON_INVALID_THRESHOLD,
        CompactError::Cleanup(_) => REASON_CLEANUP_REFUSED,
        CompactError::FrozenTopology(_) => REASON_FROZEN_TOPOLOGY,
        CompactError::UnusedChoice(_) => REASON_UNUSED_CHOICE_REFUSED,
        CompactError::NeuronRemoval(_) => REASON_NEURON_REMOVAL_REFUSED,
        CompactError::DeadlineExceeded { .. } => REASON_DEADLINE_EXCEEDED,
    }
}

/// The wire reason for a refused narrow mode: the frozen-topology code when the
/// operation's own error is its frozen-topology variant, else the mode's code
/// (Issue #964).
fn refusal_reason(mode_reason: &'static str, frozen: bool) -> &'static str {
    if frozen {
        REASON_FROZEN_TOPOLOGY
    } else {
        mode_reason
    }
}

/// A step on the wire.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StepJson {
    rule: &'static str,
    removed_neurons: Vec<String>,
    synapses_before: usize,
    synapses_after: usize,
    rescaled_neurons: usize,
}

impl From<&CompactStep> for StepJson {
    fn from(step: &CompactStep) -> Self {
        Self {
            rule: step.rule.name(),
            removed_neurons: step.removed_neurons.clone(),
            synapses_before: step.synapses_before,
            synapses_after: step.synapses_after,
            rescaled_neurons: step.rescaled_neurons,
        }
    }
}

/// The provenance block on the wire.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProvenanceJson {
    crate_version: &'static str,
    source_revision: &'static str,
    mode: &'static str,
}

/// The failure block on the wire.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FailureJson {
    reason: &'static str,
    message: String,
    malformed: bool,
}

/// One response. Success fills the report fields; failure fills `failure`.
#[derive(Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct CompactResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    outcome: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    steps: Option<Vec<StepJson>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    old_neurons: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    passes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<ProvenanceJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unity_constant: Option<UnitySlotJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<FailureJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    records: Option<Vec<TracedConstantRecord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    merged: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleared: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleared_rows: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_rows: Option<Vec<Vec<usize>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    removed: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    converted: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    safe: Option<Box<CompactResponse>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aggressive: Option<Box<CompactResponse>>,
}

impl CompactResponse {
    /// The answer for a payload that never reached the compaction.
    fn malformed(detail: impl Display) -> Self {
        Self::failed(
            REASON_MALFORMED,
            format!("{MALFORMED_REQUEST} {detail}"),
            true,
        )
    }

    fn failed(reason: &'static str, message: String, malformed: bool) -> Self {
        Self {
            ok: false,
            failure: Some(FailureJson {
                reason,
                message,
                malformed,
            }),
            ..Self::default()
        }
    }

    /// The answer for a request the compaction refused.
    fn from_error(error: &CompactError) -> Self {
        let reason = compact_error_reason(error);
        Self::failed(reason, error.to_string(), false)
    }
}

impl CompactResponse {
    fn from_report(
        report: &mut CompactReport,
        tags: &CompactionTags,
        request: &CompactRequest<'_>,
    ) -> Self {
        let creature = match (report.outcome, request.omit_no_op_creature) {
            (CompactOutcome::NoOp, true) => None,
            _ => match request.creature.response_value(&mut report.creature, tags) {
                Ok(value) => Some(value),
                Err(error) => return Self::malformed(error),
            },
        };
        Self {
            ok: true,
            outcome: Some(match report.outcome {
                CompactOutcome::Changed => "changed",
                CompactOutcome::NoOp => "noOp",
            }),
            creature,
            steps: Some(report.steps.iter().map(StepJson::from).collect()),
            old_neurons: Some(report.old_neurons),
            passes: Some(report.passes),
            provenance: Some(ProvenanceJson {
                crate_version: report.provenance.crate_version,
                source_revision: report.provenance.source_revision,
                mode: report.provenance.mode,
            }),
            unity_constant: report.unity_constant.as_ref().map(|slot| UnitySlotJson {
                uuid: slot.uuid.clone(),
                slot: slot.slot,
            }),
            failure: None,
            records: None,
            merged: None,
            cleared: None,
            cleared_rows: None,
            source_rows: None,
            removed: None,
            converted: None,
            safe: None,
            aggressive: None,
        }
    }
}

/// Serialise an answer, never panicking on the way out.
pub(crate) fn write<T: Serialize>(response: &T) -> String {
    // The response is derived `Serialize` over owned strings, options and plain
    // numbers, so this cannot fail. The fallback says so rather than `unwrap`ping
    // into a module abort if it ever did.
    serde_json::to_string(response).unwrap_or_else(|error| {
        format!(
            r#"{{"ok":false,"failure":{{"reason":"MALFORMED_REQUEST","message":"{MALFORMED_REQUEST} response could not be serialised: {error}","malformed":true}}}}"#
        )
    })
}

/// Translate legacy standalone operations without adding variants to
/// the public, exhaustively matched `CompactMode` enum.
fn standalone_response(
    request: &mut CompactRequest,
    tags: &mut CompactionTags,
    request_text: &str,
) -> Option<CompactResponse> {
    let mode = match request.mode.as_deref()? {
        "simplify" => "simplify",
        "tracedConstants" => "tracedConstants",
        "mergeDuplicates" => "mergeDuplicates",
        "repairInward" => "repairInward",
        "cleanupOrphans" => "cleanupOrphans",
        "removeHidden" => "removeHidden",
        "exactZero" => "exactZero",
        _ => return None,
    };
    if request.feedback_loop
        || request.mcmc.is_some()
        || request.trace_dependent.is_some()
        || request.weight_threshold.is_some()
        || request.frozen_synapses.is_some()
        || (mode != "tracedConstants" && request.constants.is_some())
        || (mode != "simplify" && request.selection_draw.is_some())
        || (!matches!(mode, "removeHidden" | "repairInward") && request.neuron_uuid.is_some())
        || (mode != "repairInward" && request.clear_roles.is_some())
        || (mode != "exactZero" && request.probe_synapses.is_some())
    {
        return Some(CompactResponse::malformed(
            "options do not apply to this standalone mode",
        ));
    }
    // Issue #964: the reference for the frozen check is the request's creature
    // with the request's frozen marks applied, taken before the mode runs
    // (`mergeDuplicates` re-keys the tags).
    let mut frozen_reference = request.creature.clone_structure();
    tags.apply_frozen_marks(&mut frozen_reference);
    let (mut merged, mut removed, mut converted) = (None, None, None);
    let (mut cleared, mut source_rows, mut exact_creature) = (None, None, None);
    let mut cleared_rows = None;
    let mut step_records: Option<Vec<StepJson>> = None;
    let (mut creature, changed, records) = if mode == "simplify" {
        match simplify_creature(&request.creature, request.selection_draw.unwrap_or(0.0)) {
            Ok(candidate) => {
                let changed = candidate.is_some();
                (
                    candidate.unwrap_or_else(|| request.creature.clone()),
                    changed,
                    None,
                )
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        "SIMPLIFY_REFUSED",
                        matches!(
                            error,
                            crate::compact_simplify::SimplifyError::FrozenTopology(_)
                        ),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    } else if mode == "tracedConstants" {
        let Some(constants) = &request.constants else {
            return Some(CompactResponse::malformed(
                "tracedConstants mode needs constants",
            ));
        };
        match fold_traced_constants(&request.creature, constants) {
            Ok(result) => {
                let changed = !result.records.is_empty();
                (result.creature, changed, Some(result.records))
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        "TRACED_CONSTANTS_REFUSED",
                        matches!(
                            error,
                            crate::compact_traced_constants::TracedConstantError::FrozenTopology(_)
                        ),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    } else if mode == "repairInward" {
        let Some(target) = request.neuron_uuid.as_deref() else {
            return Some(CompactResponse::malformed(
                "repairInward mode needs neuronUUID",
            ));
        };
        match crate::compact_duplicate_synapses::repair_inward_synapses(
            &request.creature,
            target,
            request.clear_roles.unwrap_or(false),
        ) {
            Ok(result) => {
                exact_creature = match crate::compact_duplicate_synapses::inward_repair_value(
                    request_text,
                    &result.rows,
                    target,
                ) {
                    Ok(value) => Some(value),
                    Err(error) => return Some(CompactResponse::malformed(error)),
                };
                merged = Some(result.rows.merged);
                cleared = Some(result.cleared);
                cleared_rows = Some(result.cleared_rows);
                source_rows = Some(result.rows.source_rows);
                let changed = result.rows.merged > 0 || result.cleared > 0;
                (result.rows.creature, changed, None)
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        REASON_CLEANUP_REFUSED,
                        matches!(error, crate::prune_cleanup::CleanupError::FrozenTopology(_)),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    } else if mode == "mergeDuplicates" {
        match crate::compact_duplicate_synapses::merge_duplicate_synapses(&request.creature) {
            Ok(result) => {
                if let Err(error) = crate::compact_duplicate_synapses::merge_duplicate_synapse_tags(
                    request_text,
                    &result,
                    tags,
                ) {
                    return Some(CompactResponse::malformed(error));
                }
                merged = Some(result.merged);
                let changed = result.merged > 0;
                (result.creature, changed, None)
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        REASON_CLEANUP_REFUSED,
                        matches!(error, crate::prune_cleanup::CleanupError::FrozenTopology(_)),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    } else if mode == "cleanupOrphans" {
        match crate::prune_cleanup::cleanup_orphaned_neurons(&request.creature) {
            Ok(result) => {
                removed = Some(result.removed);
                converted = Some(result.converted);
                let changed = result.creature != request.creature.creature;
                (result.creature, changed, None)
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        REASON_CLEANUP_REFUSED,
                        matches!(error, crate::prune_cleanup::CleanupError::FrozenTopology(_)),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    } else if mode == "exactZero" {
        let probes = match frozen_keys(request.probe_synapses.as_deref().unwrap_or(&[])) {
            Ok(keys) => keys,
            Err(detail) => return Some(CompactResponse::malformed(detail)),
        };
        let mut working = request.creature.clone_structure();
        working.memetic = request.creature.creature.memetic.take();
        match crate::compact_exact_zero::finalise_exact_zero_owned(working, &probes, tags) {
            Ok(result) => {
                step_records = Some(result.steps.iter().map(StepJson::from).collect());
                (result.creature, result.changed, None)
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    REASON_CLEANUP_REFUSED,
                    error.to_string(),
                    false,
                ));
            }
        }
    } else {
        let Some(uuid) = request.neuron_uuid.as_deref() else {
            return Some(CompactResponse::malformed(
                "removeHidden mode needs neuronUUID",
            ));
        };
        match crate::compact_remove_neuron::remove_hidden_neuron(&request.creature, uuid) {
            Ok(creature) => {
                let changed = creature != request.creature.creature;
                (creature, changed, None)
            }
            Err(error) => {
                return Some(CompactResponse::failed(
                    refusal_reason(
                        REASON_NEURON_REMOVAL_REFUSED,
                        matches!(
                            error,
                            crate::compact_remove_neuron::RemoveNeuronError::FrozenTopology(_)
                        ),
                    ),
                    error.to_string(),
                    false,
                ));
            }
        }
    };
    let mut frozen_result = creature.clone_structure();
    tags.apply_frozen_marks(&mut frozen_result);
    if let Err(error) = check_frozen_topology(&frozen_reference, &frozen_result) {
        return Some(CompactResponse::failed(
            REASON_FROZEN_TOPOLOGY,
            error.to_string(),
            false,
        ));
    }
    tags.retain_for(&creature);
    let creature = if !changed && request.omit_no_op_creature {
        None
    } else {
        let value = match exact_creature {
            Some(value) => to_raw_value(&value),
            None => request.creature.response_value(&mut creature, tags),
        };
        match value {
            Ok(value) => Some(value),
            Err(error) => return Some(CompactResponse::malformed(error)),
        }
    };
    Some(CompactResponse {
        ok: true,
        outcome: Some(if changed { "changed" } else { "noOp" }),
        creature,
        steps: Some(step_records.unwrap_or_default()),
        old_neurons: Some(
            request
                .creature
                .neurons
                .iter()
                .filter(|n| n.neuron_type != "output")
                .count(),
        ),
        provenance: Some(ProvenanceJson {
            crate_version: env!("CARGO_PKG_VERSION"),
            source_revision: if mode == "tracedConstants" {
                crate::compact_traced_constants::TRACED_CONSTANT_SOURCE_REVISION
            } else {
                crate::compact_creature::COMPACT_SOURCE_REVISION
            },
            mode,
        }),
        records,
        merged,
        cleared,
        cleared_rows,
        source_rows,
        removed,
        converted,
        ..CompactResponse::default()
    })
}

/// The typed half of [`compact_creature_json`].
fn respond(request_text: &str) -> CompactResponse {
    let mut request: CompactRequest = match serde_json::from_str(request_text) {
        Ok(request) => request,
        Err(error) => return CompactResponse::malformed(error),
    };
    if let Some(detail) = oversized_detail(declared_node_count(&request.creature)) {
        return CompactResponse::malformed(detail);
    }
    // The numerical request has already been parsed successfully. Most native
    // requests carry no tags, so avoid allocating another endpoint inventory.
    // Any escape forces the typed metadata parse, including escaped key names.
    let mut tags = if !request_text.contains("\"tags\"")
        && !request_text.contains("\"frozen\"")
        && !request_text.contains('\\')
    {
        CompactionTags::default()
    } else {
        match parse_request_tags(request_text) {
            Ok(tags) => tags,
            Err(error) => return CompactResponse::malformed(error),
        }
    };
    if let Some(response) = standalone_response(&mut request, &mut tags, request_text) {
        return response;
    }
    let options = match options_from(&request) {
        Ok(options) => options,
        Err(detail) => return CompactResponse::malformed(detail),
    };

    let mut draws = request.mcmc.as_ref().map(|m| m.draws.iter());
    let mut exhausted = false;
    let mut uniform = || match draws.as_mut().and_then(Iterator::next) {
        Some(draw) => *draw,
        None => {
            exhausted = true;
            // No candidate produced from this sentinel is ever returned.
            1.0
        }
    };
    let mcmc = request.mcmc.as_ref().map(|m| McmcAcceptance {
        temperature: m.temperature,
        uniform: &mut uniform,
    });
    let response = if request.mode.as_deref() == Some("variants") {
        let CompactMode::Aggressive {
            weight_threshold,
            frozen_synapses,
        } = &options.mode
        else {
            return CompactResponse::malformed("variants requires aggressive options");
        };
        match compact_creature_variants_until(
            &request.creature,
            options.feedback_loop,
            *weight_threshold,
            frozen_synapses,
            mcmc,
            &tags,
            || false,
        ) {
            Ok(mut result) => {
                let safe =
                    CompactResponse::from_report(&mut result.safe, &result.safe_tags, &request);
                let aggressive = match result.aggressive {
                    Ok(mut report) => {
                        CompactResponse::from_report(&mut report, &result.aggressive_tags, &request)
                    }
                    Err(error) => CompactResponse::from_error(&error),
                };
                CompactResponse {
                    ok: true,
                    safe: Some(Box::new(safe)),
                    aggressive: Some(Box::new(aggressive)),
                    ..CompactResponse::default()
                }
            }
            Err(error) => CompactResponse::from_error(&error),
        }
    } else {
        match compact_creature_with_tags_until(&request.creature, &options, mcmc, &mut tags, || {
            false
        }) {
            Ok(mut report) => CompactResponse::from_report(&mut report, &tags, &request),
            Err(error) => CompactResponse::from_error(&error),
        }
    };
    if exhausted {
        return CompactResponse::failed(
            "MCMC_DRAWS_EXHAUSTED",
            "The rescale needed more MCMC draws than supplied".to_string(),
            false,
        );
    }
    response
}

/// Run the canonical compaction described by a JSON request, answering with JSON.
///
/// The whole of the WASM export: `wasm_exports::wasm_compact_creature` is a
/// `#[wasm_bindgen]` rename over this, so the ABI is testable natively. The
/// request and response shapes, and the malformed-input contract, are in the
/// module documentation.
///
/// Never panics and never returns an error: a payload that is not a request
/// comes back as a structured failure carrying `"malformed": true`.
///
/// ```
/// use neat_core::compact_creature_json;
///
/// let answer = compact_creature_json(r#"{ "creature": "not a creature" }"#);
/// assert!(answer.contains("MALFORMED_REQUEST"));
/// ```
#[must_use]
pub fn compact_creature_json(request: &str) -> String {
    write(&respond(request))
}
