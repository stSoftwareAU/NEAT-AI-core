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
//!   "mode": "safe" | "aggressive" | "postPrune",
//!   "feedbackLoop": false,
//!   "weightThreshold": 0.001,
//!   "frozenSynapses": [{ "fromUUID": "a", "toUUID": "b", "type": "standard" }] }
//! ```
//!
//! `mode` defaults to `"safe"` and `feedbackLoop` to `false`. `weightThreshold`
//! defaults to [`AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`] and `frozenSynapses` to
//! none. Both are read only in `"aggressive"` mode, and a request that names
//! them in another mode is malformed rather than silently ignored. Every key is
//! `deny_unknown_fields`.
//!
//! # Responses
//!
//! ```json
//! { "ok": true, "outcome": "changed" | "noOp", "creature": <CreatureExport>,
//!   "steps": [{ "rule": "complementBypass", "removedNeurons": ["h"],
//!               "synapsesBefore": 4, "synapsesAfter": 2, "rescaledNeurons": 0 }],
//!   "oldNeurons": 1,
//!   "provenance": { "crateVersion": "…", "sourceRevision": "…", "mode": "safe" } }
//! ```
//!
//! ```json
//! { "ok": false, "failure": { "reason": "INVALID_CREATURE",
//!                             "message": "…", "malformed": false } }
//! ```
//!
//! `malformed: true` means the payload never reached the compaction. Its
//! reason is `MALFORMED_REQUEST`. Any other failure is a verdict on the
//! creature: `INVALID_CREATURE`, `NON_FINITE_MERGE`, `INVALID_THRESHOLD` or
//! `CLEANUP_REFUSED`. The native `NaN` refusal maps to `INVALID_THRESHOLD`,
//! but a JSON number cannot be `NaN`, so that code is unreachable over the wire.
//!
//! A payload that is not a request, or that declares more neurons than the
//! boundary walks, is refused before any work. The function never panics.

use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::compact_aggressive_prune::AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD;
use crate::compact_creature::{
    CompactError, CompactMode, CompactOptions, CompactOutcome, CompactReport, CompactStep,
    compact_creature,
};
use crate::creature::{CreatureExport, declared_node_count};
use crate::creature_validate_json::{MALFORMED_REQUEST, oversized_detail};
use crate::prune_cleanup::SynapseKey;
use crate::prune_json::{SynapseKeyJson, parse_role};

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

/// A compaction request as it arrives on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CompactRequest {
    creature: CreatureExport,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    feedback_loop: bool,
    #[serde(default)]
    weight_threshold: Option<f64>,
    #[serde(default)]
    frozen_synapses: Option<Vec<SynapseKeyJson>>,
}

/// Translate a request's mode and aggressive-only keys into native options.
///
/// Returns the malformed detail when the request names a mode this crate does
/// not carry, a key outside its mode, or a role it does not recognise.
fn options_from(request: &CompactRequest) -> Result<CompactOptions, String> {
    let mode = match request.mode.as_deref() {
        Some("aggressive") => CompactMode::Aggressive {
            weight_threshold: request
                .weight_threshold
                .unwrap_or(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD),
            frozen_synapses: frozen_keys(request.frozen_synapses.as_deref().unwrap_or(&[]))?,
        },
        named => {
            if request.weight_threshold.is_some() || request.frozen_synapses.is_some() {
                return Err(
                    "weightThreshold and frozenSynapses are read only in aggressive mode"
                        .to_string(),
                );
            }
            match named {
                None | Some("safe") => CompactMode::Safe,
                Some("postPrune") => CompactMode::PostPrune,
                Some(other) => {
                    return Err(format!(
                        "mode '{other}' is not one of safe, aggressive, postPrune"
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
fn frozen_keys(keys: &[SynapseKeyJson]) -> Result<Vec<SynapseKey>, String> {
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
    creature: Option<CreatureExport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    steps: Option<Vec<StepJson>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    old_neurons: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<ProvenanceJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<FailureJson>,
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
        let reason = match error {
            CompactError::Creature(_) => REASON_INVALID_CREATURE,
            CompactError::ParallelBridge(_) => REASON_NON_FINITE_MERGE,
            CompactError::Aggressive(_) => REASON_INVALID_THRESHOLD,
            CompactError::Cleanup(_) => REASON_CLEANUP_REFUSED,
        };
        Self::failed(reason, error.to_string(), false)
    }
}

impl From<&CompactReport> for CompactResponse {
    fn from(report: &CompactReport) -> Self {
        Self {
            ok: true,
            outcome: Some(match report.outcome {
                CompactOutcome::Changed => "changed",
                CompactOutcome::NoOp => "noOp",
            }),
            creature: Some(report.creature.clone()),
            steps: Some(report.steps.iter().map(StepJson::from).collect()),
            old_neurons: Some(report.old_neurons),
            provenance: Some(ProvenanceJson {
                crate_version: report.provenance.crate_version,
                source_revision: report.provenance.source_revision,
                mode: report.provenance.mode,
            }),
            failure: None,
        }
    }
}

/// Serialise an answer, never panicking on the way out.
fn write(response: &CompactResponse) -> String {
    // The response is derived `Serialize` over owned strings, options and plain
    // numbers, so this cannot fail. The fallback says so rather than `unwrap`ping
    // into a module abort if it ever did.
    serde_json::to_string(response).unwrap_or_else(|error| {
        format!(
            r#"{{"ok":false,"failure":{{"reason":"MALFORMED_REQUEST","message":"{MALFORMED_REQUEST} response could not be serialised: {error}","malformed":true}}}}"#
        )
    })
}

/// The typed half of [`compact_creature_json`].
fn respond(request: &str) -> CompactResponse {
    let request: CompactRequest = match serde_json::from_str(request) {
        Ok(request) => request,
        Err(error) => return CompactResponse::malformed(error),
    };
    if let Some(detail) = oversized_detail(declared_node_count(&request.creature)) {
        return CompactResponse::malformed(detail);
    }
    let options = match options_from(&request) {
        Ok(options) => options,
        Err(detail) => return CompactResponse::malformed(detail),
    };

    match compact_creature(&request.creature, &options) {
        Ok(report) => CompactResponse::from(&report),
        Err(error) => CompactResponse::from_error(&error),
    }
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
