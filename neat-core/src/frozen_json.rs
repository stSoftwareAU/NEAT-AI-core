//! The JSON ABI the frozen structure rule crosses the WASM boundary on
//! (NEAT-AI#4338).
//!
//! NEAT-AI asks core whether an edit kept a creature's frozen parts in place,
//! and asks core to refit one frozen bias or weight, instead of carrying its own
//! copy of either rule. This module is a **translation layer and nothing
//! else**: it parses a request, calls [`check_frozen_structure`] or
//! [`refit_frozen`], and writes the answer down.
//!
//! # Check
//!
//! ```json
//! { "before": <CreatureExport>, "after": <CreatureExport>, "requirePresent": false }
//! ```
//!
//! `requirePresent` is optional and defaults to `true`. The answer is
//! `{ "ok": true }`, or `{ "ok": false, "violation": { "kind": "BIAS_CHANGED",
//! "message": "…" } }` naming the first broken frozen part.
//!
//! # Refit
//!
//! ```json
//! { "creature": <CreatureExport>, "target": { "kind": "bias", "neuron": "h-1" }, "value": 0.5 }
//! { "creature": <CreatureExport>,
//!   "target": { "kind": "weight", "from": "h-1", "to": "output-0", "type": "negative" },
//!   "value": 0.5 }
//! ```
//!
//! A weight target's `type` is optional: without it the pair must carry exactly
//! one synapse, whatever its role. The answer is `{ "ok": true, "creature":
//! <CreatureExport> }` with only that value replaced, or `{ "ok": false,
//! "failure": { "reason": "NOT_FROZEN", "message": "…", "malformed": false } }`.
//!
//! In both, a payload that never reached the rule answers `ok: false` with
//! `"malformed": true` and a [`MALFORMED_REQUEST`] message rather than
//! panicking, because a panic aborts the WASM module. Every key is
//! `deny_unknown_fields`, so a misspelt `"requirePresnt"` is a fault, not a
//! silent default.
use crate::creature::CreatureExport;
use crate::creature_validate_json::MALFORMED_REQUEST;
use crate::frozen_topology::{
    FrozenCheck, FrozenRefitError, FrozenRefitTarget, FrozenTopologyError, check_frozen_structure,
    refit_frozen,
};
use crate::prune_json::parse_role;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CheckRequest {
    before: CreatureExport,
    after: CreatureExport,
    #[serde(default)]
    require_present: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
enum TargetJson {
    Bias {
        neuron: String,
    },
    Weight {
        from: String,
        to: String,
        #[serde(default, rename = "type")]
        role: Option<String>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RefitRequest {
    creature: CreatureExport,
    target: TargetJson,
    value: f64,
}

#[derive(Serialize)]
struct Violation {
    kind: &'static str,
    message: String,
}

#[derive(Serialize)]
struct Failure {
    reason: &'static str,
    message: String,
    malformed: bool,
}

#[derive(Serialize, Default)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    violation: Option<Violation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature: Option<CreatureExport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<Failure>,
}

impl Response {
    fn malformed(detail: impl std::fmt::Display) -> Self {
        Self {
            failure: Some(Failure {
                reason: "MALFORMED_REQUEST",
                message: format!("{MALFORMED_REQUEST} {detail}"),
                malformed: true,
            }),
            ..Self::default()
        }
    }
}

fn violation_kind(error: &FrozenTopologyError) -> &'static str {
    match error {
        FrozenTopologyError::NeuronRemoved { .. } => "NEURON_REMOVED",
        FrozenTopologyError::NeuronChanged { .. } => "NEURON_CHANGED",
        FrozenTopologyError::BiasChanged { .. } => "BIAS_CHANGED",
        FrozenTopologyError::MarkDropped { .. } => "MARK_DROPPED",
        FrozenTopologyError::SynapseAdded { .. } => "SYNAPSE_ADDED",
        FrozenTopologyError::SynapseRemoved { .. } => "SYNAPSE_REMOVED",
        FrozenTopologyError::WeightChanged { .. } => "WEIGHT_CHANGED",
        FrozenTopologyError::SynapseMarkDropped { .. } => "SYNAPSE_MARK_DROPPED",
    }
}

fn refit_reason(error: &FrozenRefitError) -> &'static str {
    match error {
        FrozenRefitError::NotFound => "NOT_FOUND",
        FrozenRefitError::NoSuchNeuron => "NO_SUCH_NEURON",
        FrozenRefitError::Ambiguous { .. } => "AMBIGUOUS",
        FrozenRefitError::NotFrozen => "NOT_FROZEN",
        FrozenRefitError::NonFinite { .. } => "NON_FINITE",
    }
}

fn write(response: &Response) -> String {
    serde_json::to_string(response).unwrap_or_else(|error| {
        format!(
            r#"{{"ok":false,"failure":{{"reason":"MALFORMED_REQUEST","message":"{MALFORMED_REQUEST} response could not be serialised: {error}","malformed":true}}}}"#
        )
    })
}

/// Check a JSON `{ before, after, requirePresent? }` request against
/// [`check_frozen_structure`], answering with JSON. Never panics.
///
/// ```
/// use neat_core::check_frozen_structure_json;
///
/// let answer = check_frozen_structure_json(r#"{ "before": {} }"#);
/// assert!(answer.contains("MALFORMED_REQUEST"));
/// ```
#[must_use]
pub fn check_frozen_structure_json(request: &str) -> String {
    let request: CheckRequest = match serde_json::from_str(request) {
        Ok(request) => request,
        Err(error) => return write(&Response::malformed(error)),
    };
    let options = FrozenCheck {
        require_present: request.require_present.unwrap_or(true),
    };
    let response = match check_frozen_structure(&request.before, &request.after, options) {
        Ok(()) => Response {
            ok: true,
            ..Response::default()
        },
        Err(error) => Response {
            violation: Some(Violation {
                kind: violation_kind(&error),
                message: error.to_string(),
            }),
            ..Response::default()
        },
    };
    write(&response)
}

/// Refit one frozen bias or weight from a JSON `{ creature, target, value }`
/// request with [`refit_frozen`], answering with JSON. Never panics.
///
/// ```
/// use neat_core::refit_frozen_json;
///
/// let answer = refit_frozen_json(r#"{ "creature": {}, "value": 1 }"#);
/// assert!(answer.contains("MALFORMED_REQUEST"));
/// ```
#[must_use]
pub fn refit_frozen_json(request: &str) -> String {
    let RefitRequest {
        mut creature,
        target,
        value,
    } = match serde_json::from_str(request) {
        Ok(request) => request,
        Err(error) => return write(&Response::malformed(error)),
    };
    let result = match &target {
        TargetJson::Bias { neuron } => {
            refit_frozen(&mut creature, FrozenRefitTarget::Bias { neuron }, value)
        }
        TargetJson::Weight { from, to, role } => {
            let role = match role.as_deref().map(|r| parse_role(Some(r))).transpose() {
                Ok(role) => role,
                Err(detail) => return write(&Response::malformed(detail)),
            };
            refit_frozen(
                &mut creature,
                FrozenRefitTarget::Weight { from, to, role },
                value,
            )
        }
    };
    let response = match result {
        Ok(()) => Response {
            ok: true,
            creature: Some(creature),
            ..Response::default()
        },
        Err(error) => Response {
            failure: Some(Failure {
                reason: refit_reason(&error),
                message: error.to_string(),
                malformed: false,
            }),
            ..Response::default()
        },
    };
    write(&response)
}
