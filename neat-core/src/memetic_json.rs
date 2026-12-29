//! What a creature remembers, across the WASM boundary (NEAT-AI#4490).
//!
//! # Putting a creature back
//!
//! [`restore_memetic_json`] is [`Creature::restored`]:
//!
//! ```json
//! { "creature": { "input": 1 }, "score": 0.5,
//!     "record": { "generation": 1, "score": 0.4, "biases": {}, "weights": [] } }
//! ```
//!
//! ```json
//! { "ok": true, "creature": { "input": 1 } }
//! { "ok": true }
//! ```
//!
//! `creature` is what [`Creature`] reads, and `score` its own, which may be absent.
//! The record stands beside it, in the wire shape, because reading a creature drops
//! what its record says of neurons it does not have, and here that is a reason to
//! put nothing back. Then the response has no `creature`.
//!
//! # Where a record has been heading
//!
//! [`memetic_history_json`] takes a record alone, and gives [`memetic_momentum`] and
//! [`next_ancestry`] of it:
//!
//! ```json
//! { "ok": true, "biases": { "h-0": { "factor": 2, "suggestedDirection": 1 } },
//!     "weights": [{ "fromUUID": "input-0", "toUUID": "h-0", "factor": 0.5,
//!         "suggestedDirection": -1 }],
//!     "ancestry": [{ "generation": 1, "score": 0.4, "biases": {}, "weights": [] }] }
//! ```
//!
//! # Failure
//!
//! A creature that cannot be read fails as in [`crate::creature_round_trip_json()`].
//! A record that cannot be is an `AssertionError`. Neither panics.

use serde::{Deserialize, Serialize};

use crate::creature_load::{CreatureLoadError, LoadOptions};
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::js_json::{JsonObject, JsonValue};
use crate::memetic::{Momentum, RestoreError, memetic_momentum, next_ancestry};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RestoreRequest {
    creature: JsonValue,
    record: JsonValue,
    #[serde(default)]
    score: Option<f64>,
}

/// Put the request's creature back to what the record beside it describes.
#[must_use]
pub fn restore_memetic_json(request: &str) -> String {
    match restore(request) {
        Ok(Some(creature)) => format!(r#"{{"ok":true,"creature":{creature}}}"#),
        Ok(None) => r#"{"ok":true}"#.to_owned(),
        Err(failure) => failed(&failure),
    }
}

fn restore(request: &str) -> Result<Option<String>, ValidationFailureJson> {
    let malformed =
        |error: serde_json::Error| failure(CreatureLoadError::Malformed(error.to_string()));
    let request: RestoreRequest = serde_json::from_str(request).map_err(malformed)?;
    let (creature, _) =
        Creature::load_value(&request.creature, &LoadOptions::default()).map_err(failure)?;
    let restored = creature
        .restored(object(&request.record)?, request.score)
        .map_err(|error| match error {
            RestoreError::Invalid(invalid) => failure(CreatureLoadError::Invalid(invalid)),
            error @ RestoreError::Unreadable(_) => assertion(error.to_string()),
        })?;
    Ok(restored.map(|creature| creature.to_json()).transpose()?)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WeightMomentum<'a> {
    #[serde(rename = "fromUUID")]
    from_uuid: &'a str,
    #[serde(rename = "toUUID")]
    to_uuid: &'a str,
    #[serde(flatten)]
    momentum: Momentum,
}

/// Where the biases and weights of a memetic record have been heading, and the
/// ancestry of the generation after it.
#[must_use]
pub fn memetic_history_json(record: &str) -> String {
    history(record).unwrap_or_else(|failure| failed(&failure))
}

fn history(record: &str) -> Result<String, ValidationFailureJson> {
    let record = JsonValue::parse(record).map_err(|error| assertion(error.to_string()))?;
    let record = object(&record)?;
    let momentum = memetic_momentum(record);
    let biases = momentum.biases.iter().map(|(uuid, momentum)| {
        let momentum = serde_json::to_value(momentum).expect("two finite numbers");
        ((*uuid).to_owned(), momentum)
    });
    let weights = momentum.weights.iter();
    let weights: Vec<_> = weights
        .map(|&((from_uuid, to_uuid), momentum)| WeightMomentum {
            from_uuid,
            to_uuid,
            momentum,
        })
        .collect();
    let response = serde_json::json!({
        "ok": true,
        "biases": biases.collect::<serde_json::Map<_, _>>(),
        "weights": weights,
        "ancestry": next_ancestry(record).iter().map(JsonValue::to_serde).collect::<Vec<_>>(),
    });
    Ok(response.to_string())
}

fn object(record: &JsonValue) -> Result<&JsonObject, ValidationFailureJson> {
    record
        .as_object()
        .ok_or_else(|| assertion("A memetic record must be an object".to_owned()))
}

fn failed(failure: &ValidationFailureJson) -> String {
    serde_json::json!({ "ok": false, "failure": failure }).to_string()
}
