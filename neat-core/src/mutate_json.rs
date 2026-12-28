//! One mutation of a whole creature, across the WASM boundary (NEAT-AI#4453).
//!
//! [`crate::mutate_turn_json()`] replaces this. It goes once NEAT-AI calls that.
//!
//! # Request
//!
//! ```json
//! { "operator": "SUB_SELF_CONN", "creature": { "input": 1 }, "focus": ["output-0"] }
//! ```
//!
//! `operator` is a [`MutationOperator`] by its wire name, and `creature` what
//! [`Creature`] reads. `focus` may be absent, for the whole creature, and
//! `options`, a [`MutationOptions`], for the defaults. The random numbers come from
//! a callback: how many an operator takes depends on what it finds.
//!
//! # Response
//!
//! ```json
//! { "ok": true, "changed": true, "site": "output-0", "creature": { "input": 1 } }
//! { "ok": true, "changed": false }
//! { "ok": false, "failure": { "class": "AssertionError", "reason": "", "message": "…",
//!     "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```
//!
//! `site` is left out when the change removed the neuron it was made at, and
//! `creature` when nothing changed. A `resquash` such as
//! `{ "role": { "layer": "mid", "fanIn": "low" }, "squash": "TANH" }` is there when
//! the options hold a `squashEffect` and `MOD_SQUASH` made a change.
//!
//! A creature that cannot be read fails as in
//! [`crate::creature_round_trip_json()`]. A mutation that cannot be tried is an
//! `AssertionError` with the text of its [`crate::MutationError`], or of what the
//! callback threw. This never panics.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::creature_load::CreatureLoadError;
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::mutate::{MutationOperator, MutationOptions, Resquash};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<'a> {
    operator: MutationOperator,
    #[serde(borrow)]
    creature: &'a RawValue,
    #[serde(default)]
    focus: Option<Vec<String>>,
    #[serde(default)]
    options: MutationOptions,
}

#[derive(Default, Serialize)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    site: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resquash: Option<Resquash>,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<ValidationFailureJson>,
}

/// Mutate the request's creature.
///
/// `random` answers a number in `[0, 1)`, or why it could not.
#[deprecated(note = "use `mutate_turn_json`; to be deleted for NEAT-AI#4453")]
#[must_use]
pub fn mutate_creature_json(request: &str, random: impl FnMut() -> Result<f64, String>) -> String {
    let response = mutate(request, random).unwrap_or_else(|error| Response {
        failure: Some(error),
        ..Response::default()
    });
    serde_json::to_string(&response).expect("a response holds nothing JSON cannot")
}

fn mutate(
    request: &str,
    mut random: impl FnMut() -> Result<f64, String>,
) -> Result<Response, ValidationFailureJson> {
    let malformed =
        |error: serde_json::Error| failure(CreatureLoadError::Malformed(error.to_string()));
    let request: Request<'_> = serde_json::from_str(request).map_err(malformed)?;
    let mut creature = Creature::from_json(request.creature.get()).map_err(failure)?;

    let mut thrown = None;
    let mut draw = || {
        random().unwrap_or_else(|message| {
            thrown = Some(message);
            f64::NAN
        })
    };
    let mutation = creature.mutate_with(
        request.operator,
        request.focus.as_deref(),
        &request.options,
        &mut draw,
    );
    let mutation =
        mutation.map_err(|error| assertion(thrown.unwrap_or_else(|| error.to_string())))?;
    let Some(mutation) = mutation else {
        return Ok(Response {
            ok: true,
            changed: Some(false),
            ..Response::default()
        });
    };
    let text = creature.to_json()?;
    Ok(Response {
        ok: true,
        changed: Some(true),
        site: mutation.site,
        resquash: mutation.resquash,
        creature: Some(RawValue::from_string(text).map_err(malformed)?),
        failure: None,
    })
}
