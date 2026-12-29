//! One creature's turn to mutate, across the WASM boundary (NEAT-AI#4453).
//!
//! Copying a large creature costs far more than changing it, so a request holds
//! the whole turn: every mutation, and the repair after them.
//!
//! # Request
//!
//! ```json
//! { "creature": { "input": 1 }, "repair": { "forwardOnly": true },
//!     "mutations": [{ "operator": "SUB_SELF_CONN", "focus": ["output-0"] }] }
//! ```
//!
//! `creature` is what [`Creature`] reads. `mutations` are made in turn: `operator`
//! is a [`MutationOperator`] by its wire name, and `focus` may be absent, for the
//! whole creature. `options`, a [`MutationOptions`], may be absent, for the
//! defaults. `repair`, for [`Creature::repair`], may be absent, for none; it is
//! left out when there were mutations to make and none was made. The random numbers
//! come from a callback: how many an operator takes depends on what it finds.
//!
//! A forward-only creature with a backward connection is refused, unless a
//! forward-only repair is asked for: then the connection goes before the first
//! mutation. That is a change of its own, as is anything else that reading the
//! creature put right, such as a weight out of range.
//!
//! `remember` may be absent, and then the changed creature has no memetic record.
//! With it, `{ "score": 0.5 }`, the creature inherits the record it had
//! ([`Creature::inherit_memetic`]). When there is none that it can inherit, and there
//! is a `score`, its own before the turn, a record is started from it
//! ([`Creature::start_memetic`]). A creature that reading put right is not the one
//! that had that score, so it remembers nothing.
//!
//! A neuron that an earlier mutation removed leaves the focus of the later ones,
//! and a focus left empty is the whole creature, as one sent empty is.
//!
//! # Response
//!
//! ```json
//! { "ok": true, "creature": { "input": 1 },
//!     "mutations": [{ "changed": true, "site": "output-0" }, { "changed": false }] }
//! { "ok": true, "mutations": [{ "changed": false }] }
//! { "ok": false, "failure": { "class": "AssertionError", "reason": "", "message": "…",
//!     "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```
//!
//! `creature` is left out when nothing changed, and `site` when the neuron the
//! change was made at is gone. A `resquash` such as
//! `{ "role": { "layer": "mid", "fanIn": "low" }, "squash": "TANH" }` is there when
//! the options hold a `squashEffect` and `MOD_SQUASH` made a change.
//!
//! A creature that cannot be read fails as in
//! [`crate::creature_round_trip_json()`]. A mutation or repair that cannot be tried
//! is an `AssertionError` with the text of its [`crate::MutationError`], or of what
//! the callback threw. This never panics.

use serde::{Deserialize, Serialize};

use crate::creature_load::{CreatureLoadError, LoadOptions, LoadReport};
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::js_json::JsonValue;
use crate::mutate::{MutationError, MutationOperator, MutationOptions, Resquash};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    creature: JsonValue,
    mutations: Vec<Requested>,
    #[serde(default)]
    options: MutationOptions,
    #[serde(default)]
    repair: Option<Repair>,
    #[serde(default)]
    remember: Option<Remember>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requested {
    operator: MutationOperator,
    #[serde(default)]
    focus: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Repair {
    forward_only: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Remember {
    #[serde(default)]
    score: Option<f64>,
}

#[derive(Default, Serialize)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    mutations: Option<Vec<Made>>,
    #[serde(skip)]
    creature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<ValidationFailureJson>,
}

#[derive(Default, Serialize)]
struct Made {
    changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    site: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resquash: Option<Resquash>,
}

/// Give the request's creature its turn to mutate.
///
/// `random` answers a number in `[0, 1)`, or why it could not.
#[must_use]
pub fn mutate_turn_json(request: &str, random: impl FnMut() -> Result<f64, String>) -> String {
    let response = mutate(request, random).unwrap_or_else(|error| Response {
        failure: Some(error),
        ..Response::default()
    });
    let mut text = serde_json::to_string(&response).expect("a response holds nothing JSON cannot");
    if let Some(creature) = &response.creature {
        // Already JSON; a `RawValue` would read all of it again.
        text.pop();
        text.push_str(",\"creature\":");
        text.push_str(creature);
        text.push('}');
    }
    text
}

fn mutate(
    request: &str,
    mut random: impl FnMut() -> Result<f64, String>,
) -> Result<Response, ValidationFailureJson> {
    let malformed =
        |error: serde_json::Error| failure(CreatureLoadError::Malformed(error.to_string()));
    let request: Request = serde_json::from_str(request).map_err(malformed)?;
    let options = LoadOptions {
        strip_recurrent: request.repair.as_ref().is_some_and(|r| r.forward_only),
        ..LoadOptions::default()
    };
    let (mut creature, report) =
        Creature::load_value(&request.creature, &options).map_err(failure)?;

    let sound = LoadReport {
        pruned_memetic: 0,
        ..report
    } == LoadReport::default();
    let remember = request.remember.as_ref().filter(|_| sound);
    let before = remember.map(|remember| (creature.clone(), remember.score));

    let mut thrown = None;
    let mut draw = || {
        random().unwrap_or_else(|message| {
            thrown = Some(message);
            f64::NAN
        })
    };
    let turn = take_turn(
        &mut creature,
        &request,
        report != LoadReport::default(),
        &mut draw,
    );
    let (changed, mutations) =
        turn.map_err(|error| assertion(thrown.unwrap_or_else(|| error.to_string())))?;
    if changed {
        creature.clear_memetic();
        if let Some((before, score)) = &before
            && !creature.inherit_memetic(before)
            && let Some(score) = score
        {
            creature.start_memetic(before, *score);
        }
    }
    let creature = changed.then(|| creature.to_json()).transpose()?;
    Ok(Response {
        ok: true,
        mutations: Some(mutations),
        creature,
        failure: None,
    })
}

/// Make the request's mutations and repair, answering whether anything changed.
/// `changed` says whether reading the creature already did.
fn take_turn(
    creature: &mut Creature,
    request: &Request,
    mut changed: bool,
    random: &mut dyn FnMut() -> f64,
) -> Result<(bool, Vec<Made>), MutationError> {
    let mut named = request.mutations.iter().flat_map(|one| &one.focus);
    if let Some(unknown) = named.find(|name| !creature.has_neuron(name)) {
        return Err(MutationError::UnknownFocus(unknown.clone()));
    }
    let mut made = Vec::with_capacity(request.mutations.len());
    for Requested { operator, focus } in &request.mutations {
        let still_here = focus.iter().filter(|name| creature.has_neuron(name));
        let focus: Vec<String> = still_here.cloned().collect();
        let focus = (!focus.is_empty()).then_some(&focus[..]);
        let mutation = creature.mutate_with(*operator, focus, &request.options, random)?;
        made.push(mutation.map_or_else(Made::default, |mutation| Made {
            changed: true,
            site: mutation.site,
            resquash: mutation.resquash,
        }));
    }
    changed |= made.iter().any(|mutation: &Made| mutation.changed);
    if let Some(repair) = &request.repair
        && (changed || made.is_empty())
    {
        changed |= creature.repair(repair.forward_only, random)?;
    }
    for mutation in &mut made {
        let site = mutation.site.take();
        mutation.site = site.filter(|name| creature.has_neuron(name));
    }
    Ok((changed, made))
}
