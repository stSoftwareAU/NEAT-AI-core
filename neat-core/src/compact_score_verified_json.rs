//! The JSON ABI over [`crate::score_verified_prune()`] (Issue #895).
//!
//! This module is a **translation layer and nothing else**, the same shape as
//! [`mod@crate::compact_creature_json`]: it parses a request, calls the native
//! driver, and writes the result down. No pruning rule, threshold or search
//! decision lives here.
//!
//! The **scorer is caller-owned** (the ownership fence): core carries no
//! dataset and no cost function. The caller hands in a function from a
//! creature's JSON to a score's JSON, and core calls it once for the baseline
//! and once per trial.
//!
//! # Requests
//!
//! ```json
//! { "creature": <CreatureExport>,
//!   "feedbackLoop": false,
//!   "weightThreshold": 0.001,
//!   "frozenSynapses": [{ "fromUUID": "a", "toUUID": "b", "type": "standard" }],
//!   "contributions": [{ "fromUUID": "a", "toUUID": "c", "contribution": 0.4 }] }
//! ```
//!
//! Only `creature` is required. `feedbackLoop` defaults to `false`,
//! `weightThreshold` to [`AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`] and
//! `frozenSynapses` to none. Every key is `deny_unknown_fields`. Synapse and
//! neuron `tags` survive as they do through [`mod@crate::compact_creature_json`].
//! `contributions` (default none) carries caller-measured per-synapse
//! contributions to [`crate::score_verified_prune_ranked`]; the JSON numbers
//! must be finite, so a contribution here cannot be `NaN`.
//!
//! The deadline is not a wire field: a clock is the caller's, so
//! [`score_verified_prune_json_until`] takes it as an `expired` callback, polled
//! exactly as the native driver polls it. An expired deadline answers
//! `DEADLINE_EXCEEDED` and returns no creature, so the caller keeps the one it
//! sent (the rollback contract). [`score_verified_prune_json`] never expires.
//!
//! # The scorer's answer
//!
//! The scorer receives each trial creature as a JSON string and returns
//! `{"score": number, "outOfSample": number | null}` (higher is better;
//! `outOfSample` may be absent or `null`, and must then be so on every call).
//! Unknown keys are refused.
//!
//! # Responses
//!
//! ```json
//! { "ok": true, "outcome": "changed" | "noOp", "creature": <CreatureExport>,
//!   "baseline": { "score": -3, "outOfSample": 0.5 },
//!   "best": { "score": -1, "outOfSample": 0.5 },
//!   "accepted": [{ "fromUUID": "a", "toUUID": "b", "type": "standard" }],
//!   "candidates": 2, "candidateScores": 1 }
//! ```
//!
//! `outOfSample` is omitted when the scorer gave none.
//!
//! ```json
//! { "ok": false, "failure": { "reason": "SCORER_FAILED",
//!                             "message": "…", "malformed": false } }
//! ```
//!
//! `malformed: true` means the payload never reached the driver; its reason is
//! `MALFORMED_REQUEST`. Every other failure is a verdict on the creature or the
//! scorer:
//!
//! - `INVALID_CREATURE`, `NON_FINITE_MERGE`, `INVALID_THRESHOLD`,
//!   `CLEANUP_REFUSED` and the other compaction reasons of
//!   [`mod@crate::compact_creature_json`], with the same meaning.
//! - `SCORER_FAILED`: the caller's scorer returned an error; the message
//!   carries its text.
//! - `MALFORMED_SCORE`: the scorer's answer did not parse as a score. It is a
//!   verdict on the scorer, so `malformed` is `false`.
//! - `NON_FINITE_SCORE`: unreachable over the wire, because a JSON number
//!   cannot be `NaN` or infinite; kept so the native error maps totally.
//! - `OUT_OF_SAMPLE_MISMATCH`: `outOfSample` was present for some creatures
//!   and absent for others.
//!
//! The result is **approximate**: it is the creature the caller's score
//! preferred and nothing more is claimed.
//!
//! WASM callers reach this module through the `wasm_exports` export
//! `score_verified_prune(request, scorer, expired) -> string`, a shim over
//! [`score_verified_prune_json_until`]. (`wasm_exports` is compiled only for
//! `target_family = "wasm"`, so it is not linked from here.)

use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::compact_aggressive_prune::AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD;
use crate::compact_creature::CompactOutcome;
use crate::compact_creature_json::{compact_error_reason, frozen_keys, write};
use crate::compact_score_verified::{
    CandidateScore, ScoreVerifiedError, ScoreVerifiedOptions, ScoreVerifiedReport,
    SynapseContribution, score_verified_prune_ranked,
};
use crate::compact_tags::{CompactionTags, creature_value, parse_request_tags};
use crate::creature::{CreatureExport, declared_node_count};
use crate::creature_validate_json::{MALFORMED_REQUEST, oversized_detail};
use crate::prune_json::SynapseKeyJson;

const REASON_MALFORMED: &str = "MALFORMED_REQUEST";
const REASON_SCORER_FAILED: &str = "SCORER_FAILED";
const REASON_MALFORMED_SCORE: &str = "MALFORMED_SCORE";
const REASON_NON_FINITE_SCORE: &str = "NON_FINITE_SCORE";
const REASON_OUT_OF_SAMPLE_MISMATCH: &str = "OUT_OF_SAMPLE_MISMATCH";

/// A request as it arrives on the wire.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    creature: CreatureExport,
    #[serde(default)]
    feedback_loop: bool,
    #[serde(default)]
    weight_threshold: Option<f64>,
    #[serde(default)]
    frozen_synapses: Option<Vec<SynapseKeyJson>>,
    #[serde(default)]
    contributions: Option<Vec<ContributionJson>>,
}

/// One caller-measured contribution on the wire.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContributionJson {
    #[serde(rename = "fromUUID")]
    from_uuid: String,
    #[serde(rename = "toUUID")]
    to_uuid: String,
    #[serde(rename = "type", default)]
    synapse_type: Option<String>,
    contribution: f64,
}

/// A score on the wire, in both directions.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ScoreJson {
    score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    out_of_sample: Option<f64>,
}

impl From<CandidateScore> for ScoreJson {
    fn from(score: CandidateScore) -> Self {
        Self {
            score: score.score,
            out_of_sample: score.out_of_sample,
        }
    }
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
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    outcome: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    baseline: Option<ScoreJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    best: Option<ScoreJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accepted: Option<Vec<SynapseKeyJson>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidates: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_scores: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<FailureJson>,
}

impl Response {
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

    /// The answer for a payload that never reached the driver.
    fn malformed(detail: impl Display) -> Self {
        Self::failed(
            REASON_MALFORMED,
            format!("{MALFORMED_REQUEST} {detail}"),
            true,
        )
    }

    fn from_report(report: &ScoreVerifiedReport, tags: &CompactionTags) -> Self {
        let creature = match creature_value(&report.creature, tags) {
            Ok(value) => value,
            Err(error) => return Self::malformed(error),
        };
        Self {
            ok: true,
            outcome: Some(match report.outcome {
                CompactOutcome::Changed => "changed",
                CompactOutcome::NoOp => "noOp",
            }),
            creature: Some(creature),
            baseline: Some(report.baseline.into()),
            best: Some(report.best.into()),
            accepted: Some(report.accepted.iter().map(SynapseKeyJson::from).collect()),
            candidates: Some(report.candidates),
            candidate_scores: Some(report.candidate_scores),
            ..Self::default()
        }
    }

    fn from_error(error: &ScoreVerifiedError<ClosureError>) -> Self {
        let message = error.to_string();
        match error {
            ScoreVerifiedError::Compact(inner) => {
                Self::failed(compact_error_reason(inner), message, false)
            }
            ScoreVerifiedError::Scorer(ClosureError::Scorer(_)) => {
                Self::failed(REASON_SCORER_FAILED, message, false)
            }
            ScoreVerifiedError::Scorer(ClosureError::MalformedScore(_)) => {
                Self::failed(REASON_MALFORMED_SCORE, message, false)
            }
            ScoreVerifiedError::NonFiniteScore { .. } => {
                Self::failed(REASON_NON_FINITE_SCORE, message, false)
            }
            ScoreVerifiedError::OutOfSampleMismatch => {
                Self::failed(REASON_OUT_OF_SAMPLE_MISMATCH, message, false)
            }
        }
    }
}

/// Why the closure handed to the native driver failed.
#[derive(Debug)]
enum ClosureError {
    /// The caller's scorer returned an error (its text).
    Scorer(String),
    /// The scorer's answer, or the trial's own serialisation, was not a score
    /// (the serde error text).
    MalformedScore(String),
}

impl Display for ClosureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scorer(text) | Self::MalformedScore(text) => f.write_str(text),
        }
    }
}

/// The typed half of [`score_verified_prune_json`].
fn respond<E: Display>(
    request_text: &str,
    mut scorer: impl FnMut(&str) -> Result<String, E>,
    expired: impl FnMut() -> bool,
) -> Response {
    let request: Request = match serde_json::from_str(request_text) {
        Ok(request) => request,
        Err(error) => return Response::malformed(error),
    };
    if let Some(detail) = oversized_detail(declared_node_count(&request.creature)) {
        return Response::malformed(detail);
    }
    let mut tags = match parse_request_tags(request_text) {
        Ok(tags) => tags,
        Err(error) => return Response::malformed(error),
    };
    let frozen_synapses = match frozen_keys(request.frozen_synapses.as_deref().unwrap_or(&[])) {
        Ok(keys) => keys,
        Err(detail) => return Response::malformed(detail),
    };
    let contribution_list = request.contributions.as_deref().unwrap_or(&[]);
    let contribution_keys: Vec<SynapseKeyJson> = contribution_list
        .iter()
        .map(|c| SynapseKeyJson {
            from_uuid: c.from_uuid.clone(),
            to_uuid: c.to_uuid.clone(),
            synapse_type: c.synapse_type.clone(),
        })
        .collect();
    let contributions: Vec<SynapseContribution> = match frozen_keys(&contribution_keys) {
        Ok(keys) => keys
            .into_iter()
            .zip(contribution_list)
            .map(|(key, c)| SynapseContribution {
                key,
                contribution: c.contribution,
            })
            .collect(),
        Err(detail) => return Response::malformed(detail),
    };
    let options = ScoreVerifiedOptions {
        weight_threshold: request
            .weight_threshold
            .unwrap_or(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD),
        frozen_synapses,
        feedback_loop: request.feedback_loop,
    };

    let closure = |trial: &CreatureExport| -> Result<CandidateScore, ClosureError> {
        let text = serde_json::to_string(trial)
            .map_err(|error| ClosureError::MalformedScore(error.to_string()))?;
        let answer = scorer(&text).map_err(|error| ClosureError::Scorer(error.to_string()))?;
        let parsed: ScoreJson = serde_json::from_str(&answer)
            .map_err(|error| ClosureError::MalformedScore(error.to_string()))?;
        Ok(CandidateScore {
            score: parsed.score,
            out_of_sample: parsed.out_of_sample,
        })
    };
    match score_verified_prune_ranked(
        &request.creature,
        &options,
        &contributions,
        &mut tags,
        closure,
        expired,
    ) {
        Ok(report) => Response::from_report(&report, &tags),
        Err(error) => Response::from_error(&error),
    }
}

/// Run the score-verified prune described by a JSON request, answering with JSON.
///
/// `scorer` maps a trial creature's JSON to a score's JSON
/// (`{"score": number, "outOfSample": number | null}`; higher is better); it is
/// caller-owned, called once for the baseline and once per trial. The request
/// and response shapes and the failure reasons are in the module documentation.
///
/// Never panics and never returns an error: a payload that is not a request
/// comes back as a structured failure carrying `"malformed": true`.
///
/// ```
/// use neat_core::score_verified_prune_json;
///
/// let request = r#"{ "creature": {
///     "input": 2, "output": 1, "forwardOnly": true,
///     "neurons": [{ "type": "output", "uuid": "output-0", "bias": 0.0,
///                   "squash": "IDENTITY" }],
///     "synapses": [
///         { "fromUUID": "input-0", "toUUID": "output-0", "weight": 1.0 },
///         { "fromUUID": "input-1", "toUUID": "output-0", "weight": 1e-6 }
///     ] } }"#;
/// // Prefer creatures with fewer synapses.
/// let answer = score_verified_prune_json(request, |creature: &str| {
///     let value: serde_json::Value = serde_json::from_str(creature)
///         .map_err(|error| error.to_string())?;
///     let count = value["synapses"].as_array().map_or(0, Vec::len);
///     Ok::<_, String>(format!(r#"{{"score": -{count}}}"#))
/// });
/// assert!(answer.contains(r#""outcome":"changed""#));
/// ```
#[must_use]
pub fn score_verified_prune_json<E: Display>(
    request: &str,
    scorer: impl FnMut(&str) -> Result<String, E>,
) -> String {
    write(&respond(request, scorer, || false))
}

/// [`score_verified_prune_json`] under the caller's deadline.
///
/// `expired` is the native driver's deadline poll: it is asked before every
/// scorer call and inside each trial's compaction, and once it answers `true`
/// the response is `DEADLINE_EXCEEDED` with no creature, so the caller keeps
/// the creature it sent. Everything else is [`score_verified_prune_json`].
///
/// ```
/// use neat_core::score_verified_prune_json_until;
///
/// let request = r#"{ "creature": {
///     "input": 1, "output": 1, "forwardOnly": true,
///     "neurons": [{ "type": "output", "uuid": "output-0", "bias": 0.0,
///                   "squash": "IDENTITY" }],
///     "synapses": [{ "fromUUID": "input-0", "toUUID": "output-0", "weight": 1.0 }] } }"#;
/// let answer = score_verified_prune_json_until(
///     request,
///     |_: &str| Ok::<_, String>(r#"{"score": 0}"#.to_string()),
///     || true,
/// );
/// assert!(answer.contains(r#""reason":"DEADLINE_EXCEEDED""#));
/// ```
#[must_use]
pub fn score_verified_prune_json_until<E: Display>(
    request: &str,
    scorer: impl FnMut(&str) -> Result<String, E>,
    expired: impl FnMut() -> bool,
) -> String {
    write(&respond(request, scorer, expired))
}
