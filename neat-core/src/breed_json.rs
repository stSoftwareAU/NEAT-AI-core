//! A child of two creatures, across the WASM boundary (NEAT-AI#4479).
//!
//! # Request
//!
//! ```json
//! { "mother": { "input": 1 }, "father": { "input": 1 },
//!     "options": { "geneticCompatibilityThreshold": 0.2, "forwardOnly": true } }
//! ```
//!
//! Each parent is what [`Creature`] reads. `options`, a [`BreedOptions`], may be
//! absent, for the defaults. The random numbers and the UUIDs for new neurons come
//! from two callbacks: how many a child takes depends on what its parents hold.
//!
//! # Response
//!
//! ```json
//! { "ok": true, "creature": { "input": 1 } }
//! { "ok": true }
//! { "ok": false, "failure": { "class": "AssertionError", "reason": "", "message": "…",
//!     "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```
//!
//! `creature` is left out when the parents have no child this time. A parent that
//! cannot be read, or a child that came out invalid, fails as in
//! [`crate::creature_round_trip_json()`]. Any other [`CrossoverError`], or what a
//! callback threw, is an `AssertionError` with its text. This never panics.

use std::cell::RefCell;

use serde::Deserialize;

use crate::creature_load::{CreatureLoadError, LoadOptions};
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::crossover::{BreedOptions, CrossoverError};
use crate::js_json::JsonValue;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    mother: JsonValue,
    father: JsonValue,
    #[serde(default)]
    options: BreedOptions,
}

/// Breed the request's parents.
///
/// `random` answers a number in `[0, 1)`, and `fresh_uuid` a UUID, or why they
/// could not.
#[must_use]
pub fn breed_json(
    request: &str,
    random: impl FnMut() -> Result<f64, String>,
    fresh_uuid: impl FnMut() -> Result<String, String>,
) -> String {
    match breed(request, random, fresh_uuid) {
        Ok(Some(creature)) => format!(r#"{{"ok":true,"creature":{creature}}}"#),
        Ok(None) => r#"{"ok":true}"#.to_owned(),
        Err(failure) => serde_json::json!({ "ok": false, "failure": failure }).to_string(),
    }
}

fn breed(
    request: &str,
    mut random: impl FnMut() -> Result<f64, String>,
    mut fresh_uuid: impl FnMut() -> Result<String, String>,
) -> Result<Option<String>, ValidationFailureJson> {
    let malformed =
        |error: serde_json::Error| failure(CreatureLoadError::Malformed(error.to_string()));
    let request: Request = serde_json::from_str(request).map_err(malformed)?;
    let parent = |json: &JsonValue| {
        let loaded = Creature::load_value(json, &LoadOptions::default());
        loaded.map(|(parent, _)| parent).map_err(failure)
    };
    let (mother, father) = (parent(&request.mother)?, parent(&request.father)?);

    // Breeding stops at the answer that stands for a throw.
    let thrown = RefCell::new(None);
    let child = mother.breed(
        &father,
        &request.options,
        &mut || {
            random().unwrap_or_else(|message| {
                thrown.replace(Some(message));
                f64::NAN
            })
        },
        &mut || {
            fresh_uuid().unwrap_or_else(|message| {
                thrown.replace(Some(message));
                String::new()
            })
        },
    );
    let child = child.map_err(|error| match error {
        CrossoverError::Invalid(invalid) => failure(CreatureLoadError::Invalid(invalid)),
        error => assertion(thrown.take().unwrap_or_else(|| error.to_string())),
    })?;
    Ok(child.map(|child| child.to_json()).transpose()?)
}
