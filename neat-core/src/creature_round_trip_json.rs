//! A whole creature in, the same creature out, across the WASM boundary
//! (NEAT-AI#4452).
//!
//! What [`Creature`] reads and writes, as JSON in and JSON out, so that
//! NEAT-AI's parity gate can hold both languages to the same bytes and the same
//! refusals, and its callers can hand over a file they would otherwise read
//! themselves.
//!
//! # Request
//!
//! ```json
//! { "creature": { "input": 1, "output": 1, "neurons": [], "synapses": [] },
//!   "options": { "source": "breed", "stripRecurrent": false, "validate": true, "trace": false } }
//! ```
//!
//! `options` and each of its keys may be absent; one it does not know is
//! refused. `trace` writes the training trace too, as `traceJSON()` does. The
//! rest are [`LoadOptions`].
//!
//! # Response
//!
//! ```json
//! { "ok": true, "creature": { "semanticVersion": "4.0.0" }, "report": { "clampedBiases": 0 } }
//! { "ok": false, "failure": { "class": "TopologyError", "reason": "INVALID_NEURON_BIAS",
//!     "message": "…", "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```
//!
//! `creature` holds exactly the bytes [`Creature::to_json`] writes. The failure
//! is the one [`crate::creature_validate_json()`] answers with, and carries two
//! more kinds: a synapse naming a neuron that is not there is NEAT-AI's
//! `AssertionError`, with no reason, and a creature that is no creature is
//! `malformed`. Like that boundary, this one never panics.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::creature_load::{CreatureLoadError, LoadOptions, LoadReport};
use crate::creature_type::Creature;
use crate::creature_validate::reason;
use crate::creature_validate_json::{MALFORMED_REQUEST, ValidationFailureJson};

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct Options {
    source: Option<String>,
    strip_recurrent: bool,
    validate: bool,
    trace: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<'a> {
    #[serde(borrow)]
    creature: &'a RawValue,
    #[serde(default)]
    options: Options,
}

#[derive(Default, Serialize)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    report: Option<LoadReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<ValidationFailureJson>,
}

/// Read the request's creature and write it back.
#[must_use]
pub fn creature_round_trip_json(request: &str) -> String {
    let response = round_trip(request).unwrap_or_else(|error| Response {
        failure: Some(failure(error)),
        ..Response::default()
    });
    serde_json::to_string(&response).expect("a response holds nothing JSON cannot")
}

fn round_trip(request: &str) -> Result<Response, CreatureLoadError> {
    let malformed = |error: serde_json::Error| CreatureLoadError::Malformed(error.to_string());
    let request: Request<'_> = serde_json::from_str(request).map_err(malformed)?;
    let defaults = LoadOptions::default();
    let options = LoadOptions {
        source: request.options.source.as_deref().unwrap_or(defaults.source),
        strip_recurrent: request.options.strip_recurrent,
        validate: request.options.validate,
    };
    let (creature, report) = Creature::load(request.creature.get(), &options)?;
    let text = if request.options.trace {
        creature.to_trace_json()?
    } else {
        creature.to_json()?
    };
    Ok(Response {
        ok: true,
        creature: Some(RawValue::from_string(text).map_err(malformed)?),
        report: Some(report),
        failure: None,
    })
}

/// A creature that could not be read, as a response says it.
pub(crate) fn failure(error: CreatureLoadError) -> ValidationFailureJson {
    match error {
        CreatureLoadError::Invalid(failure) => failure.into(),
        CreatureLoadError::UnresolvedEndpoint(message) => assertion(message),
        CreatureLoadError::Malformed(message) => ValidationFailureJson {
            class: "ValidationError".to_owned(),
            reason: reason::OTHER.to_owned(),
            malformed: true,
            ..assertion(format!("{MALFORMED_REQUEST} {message}"))
        },
    }
}

/// A failure NEAT-AI throws as a plain `AssertionError`, with no reason of its own.
pub(crate) fn assertion(message: String) -> ValidationFailureJson {
    ValidationFailureJson {
        class: "AssertionError".to_owned(),
        reason: String::new(),
        message,
        neuron_index: None,
        synapse_index: None,
        malformed: false,
    }
}
