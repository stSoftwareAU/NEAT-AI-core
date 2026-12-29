//! A child of two creatures, across the WASM boundary (NEAT-AI#4479).
//!
//! # Request
//!
//! ```json
//! { "mother": { "input": 1 }, "father": { "input": 1 }, "motherScore": 0.5,
//!     "options": { "geneticCompatibilityThreshold": 0.2, "forwardOnly": true } }
//! ```
//!
//! Each parent is what [`Creature`] reads. Beside it go more of its synapses, as
//! four numbers each: the positions of the neurons it is from and to, the inputs
//! first; its weight; and its [`SynapseType`](crate::SynapseType). A synapse with
//! tags or a frozen one has to be in the JSON. For any other either place will do,
//! and numbers are several times as fast. `options`, a [`BreedOptions`], may be
//! absent, for the defaults. The random numbers and the UUIDs for new neurons come
//! from two callbacks: how many a child takes depends on what its parents hold.
//!
//! The child inherits the memetic record of its mother, or of its father when she
//! has none ([`Creature::inherit_memetic`]). When there is none that it can inherit,
//! and there is a `motherScore`, one is started from her
//! ([`Creature::start_memetic`]).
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
//! The child's synapses are divided between the JSON and numbers in the same way,
//! by [`BredChild`]. `creature` is left out when the parents have no child this time. A parent that
//! cannot be read, or a child that came out invalid, fails as in
//! [`crate::creature_round_trip_json()`]. Any other [`CrossoverError`], or what a
//! callback threw, is an `AssertionError` with its text. This never panics.

use std::cell::RefCell;

use serde::Deserialize;

use crate::creature_load::CreatureLoadError;
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::crossover::{BreedOptions, CrossoverError};
use crate::js_json::JsonValue;

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Request {
    mother: JsonValue,
    father: JsonValue,
    #[serde(default)]
    mother_score: Option<f64>,
    #[serde(default)]
    options: BreedOptions,
}

/// What [`breed_json`] answers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BredChild {
    /// The response.
    pub json: String,
    /// The child's synapses that are neither tagged nor frozen.
    pub synapses: Vec<f64>,
}

/// Breed the request's parents, who also have the synapses numbered in
/// `mother_synapses` and `father_synapses`.
///
/// `random` answers a number in `[0, 1)`, and `fresh_uuid` a UUID, or why they
/// could not.
#[must_use]
pub fn breed_json(
    request: &str,
    mother_synapses: &[f64],
    father_synapses: &[f64],
    random: impl FnMut() -> Result<f64, String>,
    fresh_uuid: impl FnMut() -> Result<String, String>,
) -> BredChild {
    let (json, synapses) = match breed(
        request,
        [mother_synapses, father_synapses],
        random,
        fresh_uuid,
    ) {
        Ok(Some((creature, synapses))) => {
            (format!(r#"{{"ok":true,"creature":{creature}}}"#), synapses)
        }
        Ok(None) => (r#"{"ok":true}"#.to_owned(), Vec::new()),
        Err(failure) => {
            let response = serde_json::json!({ "ok": false, "failure": failure });
            (response.to_string(), Vec::new())
        }
    };
    BredChild { json, synapses }
}

fn breed(
    request: &str,
    [mother, father]: [&[f64]; 2],
    mut random: impl FnMut() -> Result<f64, String>,
    mut fresh_uuid: impl FnMut() -> Result<String, String>,
) -> Result<Option<(String, Vec<f64>)>, ValidationFailureJson> {
    let malformed =
        |error: serde_json::Error| failure(CreatureLoadError::Malformed(error.to_string()));
    let request: Request = serde_json::from_str(request).map_err(malformed)?;
    let parent = |json: &JsonValue, synapses: &[f64]| {
        Creature::load_numbered(json, synapses).map_err(failure)
    };
    let mother = parent(&request.mother, mother)?;
    let father = parent(&request.father, father)?;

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
    let Some(mut child) = child else {
        return Ok(None);
    };
    let remembers = if mother.memetic().is_some() {
        &mother
    } else {
        &father
    };
    if !child.inherit_memetic(remembers)
        && let Some(score) = request.mother_score
    {
        child.start_memetic(&mother, score);
    }
    Ok(Some(child.into_numbered_json()?))
}
