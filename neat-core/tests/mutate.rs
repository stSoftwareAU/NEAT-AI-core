//! `Creature::mutate` makes the change NEAT-AI's TypeScript made with the same
//! random draws, apart from the differences its docs list (NEAT-AI#4453).

use neat_core::MutationOperator::{
    AddBackConnection, AddConnection, AddNeuron, AddSelfConnection, AddSkipConnection, ModifyBias,
    ModifySquash, ModifyWeight, SubBackConnection, SubConnection, SubNeuron, SubSelfConnection,
    SwapNeurons,
};
use neat_core::{
    CompactOptions, Creature, MutationError, MutationOperator, MutationOptions, NeuronRole,
    SquashEffect, compact_creature, mutate_turn_json,
};
use serde_json::{Value, json};

const REMOVALS: &str = include_str!("fixtures/mutate/removals.json");
const ADDITIONS: &str = include_str!("fixtures/mutate/additions.json");
const VALUES: &str = include_str!("fixtures/mutate/values.json");
const NEURONS: &str = include_str!("fixtures/mutate/neurons.json");
const REPAIRS: &str = include_str!("fixtures/mutate/repairs.json");

fn recorded() -> Vec<Value> {
    serde_json::from_str(REMOVALS).unwrap()
}

fn additions() -> Vec<Value> {
    serde_json::from_str(ADDITIONS).unwrap()
}

/// What a turn of one mutation answers, with what became of it beside the rest.
/// `request` holds the mutation, its creature and its options in one object.
fn take(mut request: Value, random: impl FnMut() -> Result<f64, String>) -> Value {
    let one = request.as_object_mut().unwrap();
    let creature = one.remove("creature");
    let options = one.remove("options").unwrap_or_else(|| json!({}));
    let turn = json!({ "creature": creature, "options": options, "mutations": [request] });
    let response = mutate_turn_json(&turn.to_string(), random);
    let mut response: Value = serde_json::from_str(&response).unwrap();
    let fields = response.as_object_mut().unwrap();
    if let Some(made) = fields.remove("mutations") {
        fields.extend(made[0].as_object().unwrap().clone());
    }
    response
}

/// What [`take`] answers, and how many draws it took.
fn mutate(operator: &str, creature: &Value, focus: &Value, draw: f64) -> (Value, u64) {
    let mut request = json!({ "operator": operator, "creature": creature });
    if !focus.is_null() {
        request["focus"] = focus.clone();
    }
    let mut used = 0;
    let response = take(request, || {
        used += 1;
        Ok(draw)
    });
    (response, used)
}

/// A random source that answers `draws` in turn, and panics when asked for more.
fn answers(draws: &[f64]) -> impl FnMut() -> f64 + '_ {
    let mut draws = draws.iter();
    move || *draws.next().expect("no more draws than were recorded")
}

/// Compare two creatures, allowing a constant's bias the last few digits of an
/// `f32`: a squash is only that repeatable between platforms.
fn assert_same_creature(got: &Value, want: &Value, label: &str) {
    let (mut got, mut want) = (got.clone(), want.clone());
    let pairs = got["neurons"].as_array_mut().unwrap().iter_mut();
    for (got, want) in pairs.zip(want["neurons"].as_array_mut().unwrap()) {
        let (a, b) = (got["bias"].take(), want["bias"].take());
        let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
        assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} is not {b}: {label}");
    }
    assert_eq!(got, want, "{label}");
}

#[test]
fn every_recorded_removal_comes_out_as_in_typescript() {
    for (index, case) in recorded().iter().enumerate() {
        let label = format!("case {index}\n{case}");
        let operator = case["operator"].as_str().unwrap();
        let draw = case["draw"].as_f64().unwrap();
        let (got, used) = mutate(operator, &case["input"], &case["focus"], draw);
        assert_eq!(got["ok"], true, "{got} {label}");
        assert_eq!(json!(used), case["used"], "{label}");
        let Some(want) = case.get("saved") else {
            assert_eq!(got, json!({ "ok": true, "changed": false }), "{label}");
            continue;
        };
        assert_eq!(got["changed"], true, "{label}");
        assert_same_creature(&got["creature"], want, &label);
        let survives = want["neurons"].as_array().unwrap().iter();
        let survives = survives.map(|n| &n["uuid"]).any(|u| *u == case["site"]);
        let site = if survives {
            &case["site"]
        } else {
            &Value::Null
        };
        assert_eq!(&got["site"], site, "{label}");
    }
}

/// Hold a mutation to what each of `cases` records.
fn replay(cases: &str) {
    let cases: Vec<Value> = serde_json::from_str(cases).unwrap();
    for (index, case) in cases.iter().enumerate() {
        let label = format!("case {index}\n{case}");
        let draws = case["draws"].as_array().unwrap().iter();
        let draws: Vec<f64> = draws.map(|draw| draw.as_f64().unwrap()).collect();
        let mut request = json!({ "operator": case["operator"], "creature": case["input"] });
        for key in ["focus", "options"] {
            if let Some(value) = case.get(key) {
                request[key] = value.clone();
            }
        }
        let mut used = 0;
        let mut next = answers(&draws);
        let mut got = take(request, || {
            used += 1;
            Ok(next())
        });
        assert_eq!(used, draws.len(), "{label}");
        let Some(saved) = case.get("saved") else {
            assert_eq!(got, json!({ "ok": true, "changed": false }), "{label}");
            continue;
        };
        let fields = got.as_object_mut().unwrap();
        let site = fields.remove("site");
        if ["MOD_WEIGHT", "MOD_BIAS"].contains(&case["operator"].as_str().unwrap()) {
            assert!(site.is_some(), "TypeScript kept none: {label}");
        } else {
            assert_eq!(site.as_ref(), case.get("site"), "{label}");
        }
        let resquash = fields.remove("resquash");
        let recorded =
            case["operator"] == "MOD_SQUASH" && !case["options"]["squashEffect"].is_null();
        assert_eq!(resquash.is_some(), recorded, "{label}");
        if let Some(resquash) = resquash {
            let neurons = saved["neurons"].as_array().unwrap();
            let changed = neurons.iter().find(|n| Some(&n["uuid"]) == site.as_ref());
            let changed = changed.expect(&label);
            assert_eq!(resquash["squash"], changed["squash"], "{label}");
        }
        assert_same_creature(&got["creature"], saved, &label);
        assert_eq!(got["changed"], true, "{label}");
    }
}

#[test]
fn every_recorded_addition_comes_out_as_in_typescript() {
    replay(ADDITIONS);
}

#[test]
fn every_recorded_change_of_value_comes_out_as_in_typescript() {
    replay(VALUES);
}

#[test]
fn every_recorded_neuron_added_or_removed_comes_out_as_in_typescript() {
    replay(NEURONS);
}

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_neurons_added_or_removed_cover_every_outcome() {
    let cases: Vec<Value> = serde_json::from_str(NEURONS).unwrap();
    let count = |operator: &str, matches: &dyn Fn(&Value) -> bool| {
        let of = cases.iter().filter(|case| case["operator"] == operator);
        of.filter(|case| matches(case)).count()
    };
    let changed = |c: &Value| c.get("saved").is_some();
    let size = |creature: &Value| creature["neurons"].as_array().unwrap().len();
    for operator in ["ADD_NODE", "SUB_NODE", "SUB_CONN"] {
        assert!(count(operator, &changed) > 10, "{operator}");
        let focused = |c: &Value| changed(c) && c.get("focus").is_some();
        assert!(count(operator, &focused) > 3, "{operator}");
        let cascade = |c: &Value| changed(c) && size(&c["saved"]) + 1 < size(&c["input"]);
        assert!(operator == "ADD_NODE" || count(operator, &cascade) > 3);
    }
    let graced = |c: &Value| c["saved"].to_string().contains("newborn-grace");
    assert!(count("ADD_NODE", &graced) > 3);
    for operator in ["SUB_NODE", "SUB_CONN"] {
        assert!(count(operator, &|c| !changed(c)) > 3, "{operator}");
        let constants = |creature: &Value| {
            let neurons = creature["neurons"].as_array().unwrap().iter();
            neurons.filter(|n| n["type"] == "constant").count()
        };
        let settled = |c: &Value| changed(c) && constants(&c["saved"]) > constants(&c["input"]);
        assert!(count(operator, &settled) > 1, "{operator}");
    }
}

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_changes_of_value_cover_every_outcome() {
    let cases: Vec<Value> = serde_json::from_str(VALUES).unwrap();
    let count = |operator: &str, matches: &dyn Fn(&Value) -> bool| {
        let of = cases.iter().filter(|case| case["operator"] == operator);
        of.filter(|case| matches(case)).count()
    };
    let changed = |c: &Value| c.get("saved").is_some();
    for operator in ["MOD_WEIGHT", "MOD_BIAS", "MOD_SQUASH", "SWAP_NODES"] {
        assert!(count(operator, &changed) > 10, "{operator}");
        let focused = |c: &Value| changed(c) && c.get("focus").is_some();
        assert!(count(operator, &focused) > 3, "{operator}");
        let tuned = |c: &Value| changed(c) && c.get("options").is_some();
        assert!(operator == "SWAP_NODES" || count(operator, &tuned) > 3);
    }
    for operator in ["MOD_WEIGHT", "MOD_SQUASH", "SWAP_NODES"] {
        assert!(count(operator, &|c| !changed(c)) > 3, "{operator}");
    }

    // A value beyond its limit that comes a decade nearer.
    let largest = |list: &Value, field: &str| {
        let values = list.as_array().unwrap().iter();
        values.fold(0.0_f64, |most, v| {
            most.max(v[field].as_f64().unwrap().abs())
        })
    };
    for (operator, list, field) in [
        ("MOD_WEIGHT", "synapses", "weight"),
        ("MOD_BIAS", "neurons", "bias"),
    ] {
        let walked = |c: &Value| {
            changed(c)
                && largest(&c["saved"][list], field) < largest(&c["input"][list], field) / 2.0
        };
        assert!(count(operator, &walked) > 1, "{operator}");
    }

    let ifs = |creature: &Value| {
        let neurons = creature["neurons"].as_array().unwrap().iter();
        neurons.filter(|n| n["squash"] == "IF").count()
    };
    let changes = |c: &Value| changed(c).then(|| (ifs(&c["input"]), ifs(&c["saved"])));
    let becomes = |c: &Value| changes(c).is_some_and(|(before, after)| before < after);
    let leaves = |c: &Value| changes(c).is_some_and(|(before, after)| before > after);
    let swaps = |c: &Value| changes(c).is_some_and(|(b, a)| b == a && b > 0);
    assert!(count("MOD_SQUASH", &becomes) > 0, "a neuron made an IF");
    assert!(
        count("MOD_SQUASH", &leaves) > 1,
        "an IF made something else"
    );
    assert!(count("SWAP_NODES", &swaps) > 3, "an IF swapped");
}

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_additions_cover_every_outcome() {
    let cases = additions();
    let count = |operator: &str, matches: &dyn Fn(&Value) -> bool| {
        let of = cases.iter().filter(|case| case["operator"] == operator);
        of.filter(|case| matches(case)).count()
    };
    let changed = |c: &Value| c.get("saved").is_some();
    let draws = |c: &Value| c["draws"].as_array().unwrap().len();
    for operator in ["ADD_SELF_CONN", "ADD_CONN", "ADD_SKIP_CONN"] {
        assert!(count(operator, &changed) > 5, "{operator}");
        assert!(count(operator, &|c| !changed(c)) > 5, "{operator}");
        let focused = |c: &Value| changed(c) && c.get("focus").is_some();
        assert!(count(operator, &focused) > 1, "{operator}");
        let tuned = |c: &Value| changed(c) && c.get("options").is_some();
        assert!(count(operator, &tuned) > 1, "{operator}");
    }
    let guesses = 40;
    let listed = |c: &Value| draws(c) == guesses + 2;
    assert!(count("ADD_CONN", &listed) > 0, "every guess was taken");
    let guessed_again = |c: &Value| changed(c) && (5..guesses).contains(&draws(c));
    assert!(count("ADD_CONN", &guessed_again) > 1);
}

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_removals_cover_every_outcome() {
    let cases = recorded();
    let kind = |creature: &Value, uuid: &Value| {
        let neurons = creature["neurons"].as_array().unwrap();
        let found = neurons.iter().find(|n| n["uuid"] == *uuid);
        found.map(|n| n["type"].as_str().unwrap().to_owned())
    };
    let count = |matches: &dyn Fn(&Value) -> bool| cases.iter().filter(|c| matches(c)).count();
    assert!(count(&|c| c.get("saved").is_some()) > 20);
    assert!(count(&|c| c["used"] == 0) > 0, "nothing to remove");
    let refused = |c: &Value| c["used"] == 1 && c.get("saved").is_none();
    assert!(count(&refused) > 0, "a frozen structure left alone");
    assert!(count(&|c| c.get("focus").is_some()) > 0);
    let converted = |c: &Value| {
        c.get("saved").is_some_and(|saved| {
            kind(&c["input"], &c["site"]).as_deref() == Some("hidden")
                && kind(saved, &c["site"]).as_deref() == Some("constant")
        })
    };
    assert!(count(&converted) > 5, "a neuron made constant");
}

/// A creature from `(uuid, type, squash)` neurons with bias 0.5, each entry of
/// `edges` a `from>to`, with `:role` after it on an `IF`.
fn creature(neurons: &[(&str, &str, &str)], edges: &[&str]) -> Value {
    let neurons = neurons.iter().map(|&(uuid, kind, squash)| match kind {
        "constant" => json!({ "type": kind, "uuid": uuid, "bias": 0.5 }),
        _ => json!({ "type": kind, "uuid": uuid, "bias": 0.5, "squash": squash }),
    });
    let synapses = edges.iter().map(|edge| {
        let (edge, role) = edge.split_once(':').unwrap_or((edge, ""));
        let (from, to) = edge.split_once('>').unwrap();
        let mut synapse = json!({ "weight": 0.25, "fromUUID": from, "toUUID": to });
        if !role.is_empty() {
            synapse["type"] = json!(role);
        }
        synapse
    });
    json!({
        "input": 1,
        "output": 1,
        "neurons": neurons.collect::<Vec<_>>(),
        "synapses": synapses.collect::<Vec<_>>(),
    })
}

fn load(creature: &Value) -> Creature {
    Creature::from_json(&creature.to_string()).unwrap()
}

fn edges(creature: &Creature) -> Vec<String> {
    let synapses = creature.structure().synapses.iter();
    synapses
        .map(|s| format!("{}>{}", s.from_uuid, s.to_uuid))
        .collect()
}

/// `input-0 > a > b > output-0`, and `input-0 > output-0`.
fn chain() -> Value {
    creature(
        &[
            ("a", "hidden", "TANH"),
            ("b", "hidden", "IDENTITY"),
            ("output-0", "output", "IDENTITY"),
        ],
        &["input-0>a", "input-0>output-0", "a>b", "b>output-0"],
    )
}

/// Of the hidden neurons `a` and `b`, a draw that picks `a`.
const FIRST: f64 = 0.3;

#[test]
fn a_frozen_creature_is_left_alone_when_the_change_would_strand_a_frozen_part() {
    let mut frozen = chain();
    frozen["neurons"][0]["frozen"] = json!(true);
    let mut creature = load(&frozen);
    let before = creature.to_json().unwrap();
    let mutation = creature.mutate(SubNeuron, None, &mut || FIRST);
    assert_eq!(mutation.unwrap(), None);
    assert_eq!(creature.to_json().unwrap(), before);
}

#[test]
fn a_neuron_that_feeds_only_itself_keeps_its_self_connections() {
    let creature = creature(
        &[("a", "hidden", "IF"), ("output-0", "output", "IDENTITY")],
        &[
            "input-0>a:condition",
            "input-0>a:negative",
            "input-0>a:positive",
            "input-0>output-0",
            "a>a:negative",
            "a>a:positive",
        ],
    );
    let mut never = || panic!("nothing to choose from, so nothing to draw for");
    let mutation = load(&creature).mutate(SubSelfConnection, None, &mut never);
    assert_eq!(mutation.unwrap(), None);
}

#[test]
fn a_neuron_made_constant_emits_what_the_network_computed() {
    let mut creature = chain();
    creature["neurons"][1]["squash"] = json!("StdInverse");
    creature["neurons"][1]["bias"] = json!(1.2006);
    let mut creature = load(&creature);
    let mutation = creature.mutate(SubNeuron, None, &mut || FIRST);
    assert!(mutation.unwrap().is_some());
    let bias = creature.structure().neurons[0].bias;
    assert_eq!(bias, f64::from(1.0_f32 / 1.2006_f32));
}

#[test]
fn a_change_drops_the_memetic_record_and_keeps_every_tag() {
    let mut tagged = chain();
    tagged["tags"] = json!([{ "name": "score", "value": "1" }]);
    tagged["neurons"][1]["tags"] = json!([{ "name": "origin", "value": "b" }]);
    tagged["synapses"][3]["tags"] = json!([{ "name": "why", "value": "kept" }]);
    tagged["memetic"] = json!({ "generation": 1, "score": 1, "weights": {}, "biases": {} });
    let (got, _) = mutate("SUB_NODE", &tagged, &Value::Null, FIRST);
    let got = &got["creature"];
    assert_eq!(got.get("memetic"), None);
    assert_eq!(got["tags"], tagged["tags"]);
    assert_eq!(got["neurons"][0]["tags"], tagged["neurons"][1]["tags"]);
    assert_eq!(got["synapses"][1]["tags"], tagged["synapses"][3]["tags"]);
}

#[test]
fn a_focus_reaches_what_it_feeds_and_what_feeds_itself() {
    let mut chain_with_loop = chain();
    let sites = |creature: &Value, focus: &str| {
        let focus = [focus.to_owned()];
        // The first and the last hidden neuron in focus.
        [0.0, 0.99].map(|draw| {
            let mutation = load(creature).mutate(AddSelfConnection, Some(&focus), &mut || draw);
            mutation.unwrap().map(|m| m.site.unwrap())
        })
    };
    let found = |sites: [&str; 2]| sites.map(|site| Some(site.to_owned()));
    assert_eq!(sites(&chain(), "a"), found(["a", "b"]));
    assert_eq!(sites(&chain(), "b"), found(["b", "b"]));
    assert_eq!(sites(&chain(), "output-0"), [None, None]);
    chain_with_loop["synapses"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "weight": 1, "fromUUID": "a", "toUUID": "a" }));
    // `a` is in focus now, but has a self-connection already.
    assert_eq!(sites(&chain_with_loop, "output-0"), found(["b", "b"]));
}

/// `input-0 > a > b > c > output-0`, with `b > a` and `c > b` running back.
fn looped() -> Value {
    creature(
        &[
            ("a", "hidden", "TANH"),
            ("b", "hidden", "IDENTITY"),
            ("c", "hidden", "TANH"),
            ("output-0", "output", "IDENTITY"),
        ],
        &["input-0>a", "a>b", "b>a", "b>c", "c>b", "c>output-0"],
    )
}

/// The edges of `before` that are not in `after`.
fn lost(before: &Value, after: &Creature) -> Vec<String> {
    let after = edges(after);
    let before = edges(&load(before)).into_iter();
    before.filter(|edge| !after.contains(edge)).collect()
}

#[test]
fn only_a_connection_that_runs_back_is_removed_as_one() {
    let mut never = || panic!("nothing to choose from, so nothing to draw for");
    let forward = load(&chain()).mutate(SubBackConnection, None, &mut never);
    assert_eq!(forward.unwrap(), None);

    let remove = |creature: &Value, focus: Option<&[String]>, draw: f64| {
        let mut changed = load(creature);
        let mutation = changed.mutate(SubBackConnection, focus, &mut || draw);
        (mutation.unwrap().map(|m| m.site.unwrap()), changed)
    };
    for (draw, site, edge) in [(0.0, "a", "b>a"), (0.99, "b", "c>b")] {
        let (changed_at, changed) = remove(&looped(), None, draw);
        assert_eq!(changed_at.as_deref(), Some(site));
        assert_eq!(lost(&looped(), &changed), [edge]);
    }

    let mut frozen = looped();
    frozen["neurons"][0]["frozen"] = json!(true);
    let (changed_at, changed) = remove(&frozen, None, 0.0);
    assert_eq!(changed_at, None);
    assert_eq!(lost(&frozen, &changed), [""; 0]);
}

#[test]
fn an_ifs_connections_that_run_back_go_one_role_at_a_time() {
    let mut creature = looped();
    creature["neurons"][0]["squash"] = json!("IF");
    creature["synapses"] = json!([
        { "weight": 1, "fromUUID": "input-0", "toUUID": "a", "type": "condition" },
        { "weight": 1, "fromUUID": "input-0", "toUUID": "a", "type": "negative" },
        { "weight": 1, "fromUUID": "input-0", "toUUID": "a", "type": "positive" },
        { "weight": 1, "fromUUID": "b", "toUUID": "a", "type": "negative" },
        { "weight": 1, "fromUUID": "b", "toUUID": "a", "type": "positive" },
        { "weight": 1, "fromUUID": "a", "toUUID": "b" },
        { "weight": 1, "fromUUID": "b", "toUUID": "c" },
        { "weight": 1, "fromUUID": "c", "toUUID": "output-0" },
    ]);
    let mut changed = load(&creature);
    changed
        .mutate(SubBackConnection, None, &mut || 0.0)
        .unwrap();
    let left = changed.structure().synapses.iter();
    let left: Vec<_> = left
        .filter(|s| s.from_uuid == "b" && s.to_uuid == "a")
        .map(|s| s.synapse_type.as_deref())
        .collect();
    assert_eq!(left, [Some("positive")]);
}

#[test]
fn a_back_connection_is_added_from_a_later_neuron_to_an_earlier_one() {
    // `b > a` is the only pair: an output is no source, and an input no target.
    let mut changed = load(&chain());
    let mutation = changed.mutate(AddBackConnection, None, &mut answers(&[0.99, 0.7]));
    assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("a"));
    assert_eq!(added(&chain(), &changed), ["b>a"]);

    // With it there, only forward pairs are left.
    let mut never = || panic!("nothing to choose from, so nothing to draw for");
    let again = changed.mutate(AddBackConnection, None, &mut never);
    assert_eq!(again.unwrap(), None);

    let mut forward_only = chain();
    forward_only["forwardOnly"] = json!(true);
    let refused = load(&forward_only).mutate(AddBackConnection, None, &mut never);
    assert_eq!(refused.unwrap(), None);

    let focus = |name: &str| {
        let focus = [name.to_owned()];
        let mutation = load(&chain()).mutate(AddBackConnection, Some(&focus), &mut || 0.7);
        mutation.unwrap().is_some()
    };
    assert!(focus("a"), "it feeds b, so both are in focus");
    assert!(!focus("b"), "a is not");
}

#[test]
fn what_cannot_be_tried_is_an_error_and_changes_nothing() {
    let mut unknown_squash = chain();
    unknown_squash["neurons"][1]["squash"] = json!("NOPE");
    let refuses = |creature: &Value, focus: Option<&[String]>, draw: f64| {
        let mut creature = load(creature);
        let before = creature.to_json().unwrap();
        let error = creature.mutate(SubNeuron, focus, &mut || draw);
        assert_eq!(creature.to_json().unwrap(), before);
        error.unwrap_err()
    };
    for draw in [1.0, -0.1, f64::NAN, f64::INFINITY] {
        let error = refuses(&chain(), None, draw);
        assert!(matches!(error, MutationError::BadDraw(_)), "{error}");
    }
    let error = refuses(&chain(), Some(&["nobody".to_owned()]), 0.5);
    assert_eq!(
        error.to_string(),
        "The creature has no neuron 'nobody' to focus on"
    );
    let error = refuses(&unknown_squash, None, FIRST);
    assert!(matches!(error, MutationError::Creature(_)), "{error}");
}

#[test]
fn a_failure_crosses_the_boundary_with_its_reason() {
    let fails = |request: Value, draw: Result<f64, String>| {
        let response = take(request, || draw.clone());
        assert_eq!(response["ok"], false, "{response}");
        assert_eq!(response.get("creature"), None);
        response["failure"].clone()
    };
    let request = |operator: &str| json!({ "operator": operator, "creature": chain() });

    let thrown = fails(request("SUB_NODE"), Err("no numbers left".to_owned()));
    assert_eq!(thrown["class"], "AssertionError");
    assert_eq!(thrown["message"], "no numbers left");
    assert_eq!(thrown["malformed"], false);
    let outside = fails(request("SUB_NODE"), Ok(1.0));
    assert_eq!(outside["message"], "A random draw must be in [0, 1), got 1");

    let mut nobody = request("SUB_NODE");
    nobody["focus"] = json!(["nobody"]);
    let nobody = fails(nobody, Ok(0.5));
    assert_eq!(
        nobody["message"],
        "The creature has no neuron 'nobody' to focus on"
    );

    assert_eq!(fails(request("NOPE"), Ok(0.5))["malformed"], true);
    let mut extra = request("SUB_NODE");
    extra["extra"] = json!(1);
    assert_eq!(fails(extra, Ok(0.5))["malformed"], true);

    let mut broken = request("SUB_NODE");
    broken["creature"]["neurons"][0]["bias"] = json!("x");
    assert_eq!(fails(broken, Ok(0.5))["malformed"], false);
}

#[test]
fn an_operator_goes_by_neat_ais_name() {
    let named = |name: &str| serde_json::from_value::<MutationOperator>(json!(name)).unwrap();
    assert_eq!(named("SUB_SELF_CONN"), SubSelfConnection);
    assert_eq!(named("SUB_BACK_CONN"), SubBackConnection);
    assert_eq!(named("ADD_SELF_CONN"), AddSelfConnection);
    assert_eq!(named("ADD_BACK_CONN"), AddBackConnection);
    assert_eq!(named("ADD_CONN"), AddConnection);
    assert_eq!(named("ADD_SKIP_CONN"), AddSkipConnection);
    assert_eq!(named("MOD_WEIGHT"), ModifyWeight);
    assert_eq!(named("MOD_BIAS"), ModifyBias);
    assert_eq!(named("MOD_SQUASH"), ModifySquash);
    assert_eq!(named("SWAP_NODES"), SwapNeurons);
    assert_eq!(named("ADD_NODE"), AddNeuron);
    assert_eq!(named("SUB_NODE"), SubNeuron);
    assert_eq!(named("SUB_CONN"), SubConnection);
}

/// The edges of `creature` that `mutated` adds to it.
fn added(creature: &Value, mutated: &Creature) -> Vec<String> {
    let before = edges(&load(creature));
    let after = edges(mutated).into_iter();
    after.filter(|edge| !before.contains(edge)).collect()
}

#[test]
fn a_frozen_neuron_is_never_given_a_connection() {
    let mut frozen = chain();
    for place in [0, 2] {
        frozen["neurons"][place]["frozen"] = json!(true);
    }
    // Only `b` may take one, from `input-0`, or from itself.
    for (operator, draws, want) in [
        (AddSelfConnection, &[0.9, 0.7][..], &["b>b"][..]),
        (AddConnection, &[0.0, 0.0, 0.7], &["input-0>b"]),
        (AddBackConnection, &[], &[]),
        (AddSkipConnection, &[], &[]),
    ] {
        let mut creature = load(&frozen);
        let options = &mut MutationOptions::default();
        options.skip_min_run_length = 2;
        let mutation = creature.mutate_with(operator, None, options, &mut answers(draws));
        assert_eq!(mutation.unwrap().is_some(), !want.is_empty());
        assert_eq!(added(&frozen, &creature), want, "{operator:?}");
    }
}

#[test]
fn a_connection_into_an_if_takes_one_of_its_roles() {
    let choice = creature(
        &[("a", "hidden", "TANH"), ("output-0", "output", "IF")],
        &[
            "input-0>a",
            "a>output-0:condition",
            "a>output-0:negative",
            "a>output-0:positive",
        ],
    );
    for (draw, role) in [(0.0, "condition"), (0.5, "negative"), (0.99, "positive")] {
        let mut creature = load(&choice);
        // The target, the source, the weight and the role.
        let draws = [0.9, 0.0, 0.7, draw];
        let mutation = creature.mutate(AddConnection, None, &mut answers(&draws));
        assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("output-0"));
        let synapses = &creature.structure().synapses;
        let new = synapses
            .iter()
            .find(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0");
        assert_eq!(new.unwrap().synapse_type.as_deref(), Some(role));
    }
}

#[test]
fn a_neuron_that_takes_no_self_connection_is_not_given_one() {
    for squash in ["MINIMUM", "MAXIMUM", "IF"] {
        let mut chain = chain();
        chain["neurons"][0]["squash"] = json!(squash);
        if squash == "IF" {
            let synapses = chain["synapses"].as_array_mut().unwrap();
            synapses.remove(0);
            for role in ["condition", "negative", "positive"] {
                synapses.push(json!({
                    "weight": 1, "fromUUID": "input-0", "toUUID": "a", "type": role,
                }));
            }
        }
        let mut creature = load(&chain);
        let mutation = creature.mutate(AddSelfConnection, None, &mut answers(&[0.0, 0.7]));
        assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("b"));
    }
}

#[test]
fn a_new_weight_is_never_zero() {
    let weight = |draw: f64, scale: f64| {
        let mut creature = load(&chain());
        let mut options = MutationOptions::default();
        options.structural_weight_scale = scale;
        let draws = [0.5, 0.0, draw];
        let mut random = answers(&draws);
        let mutation = creature.mutate_with(AddConnection, None, &options, &mut random);
        assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("b"));
        let synapses = &creature.structure().synapses;
        let new = synapses
            .iter()
            .find(|s| s.from_uuid == "input-0" && s.to_uuid == "b");
        new.unwrap().weight
    };
    assert_eq!(weight(0.5, 1.0), 1e-7);
    assert_eq!(weight(0.0, 1.0), -0.5);
    assert_eq!(weight(0.75, 1e-12), 1e-7);
    assert_eq!(weight(0.25, 1e-12), -1e-7);
    assert_eq!(weight(0.75, 1e300), 9_007_199_254_740_991.0);
}

/// Two runs in single file: `a > b > c`, then two neurons side by side, then
/// `d > e > f` and the output.
fn two_runs() -> Value {
    let hidden = ["a", "b", "c", "x", "y", "d", "e", "f"].map(|uuid| (uuid, "hidden", "TANH"));
    let mut neurons = hidden.to_vec();
    neurons.push(("output-0", "output", "IDENTITY"));
    creature(
        &neurons,
        &[
            "input-0>a",
            "a>b",
            "b>c",
            "c>x",
            "c>y",
            "x>d",
            "y>d",
            "d>e",
            "e>f",
            "f>output-0",
        ],
    )
}

#[test]
fn a_bypass_goes_round_the_longest_run_then_the_deepest() {
    let bypass = |creature: &Value, focus: Option<&str>, least: usize| {
        let focus = focus.map(|uuid| [uuid.to_owned()]);
        let focus = focus.as_ref().map(|names| &names[..]);
        let mut mutated = load(creature);
        let mut options = MutationOptions::default();
        options.skip_min_run_length = least;
        let mutation = mutated.mutate_with(AddSkipConnection, focus, &options, &mut || 0.7);
        let added = added(creature, &mutated);
        assert_eq!(mutation.unwrap().is_some(), !added.is_empty());
        added
    };
    let alike = two_runs();
    assert_eq!(bypass(&alike, None, 3), ["d>output-0"], "the deeper");
    assert_eq!(bypass(&alike, None, 4), [""; 0], "neither is that long");
    // Everything `a` feeds is in focus, so the choice is as without one.
    assert_eq!(bypass(&alike, Some("a"), 3), ["d>output-0"]);
    assert_eq!(bypass(&alike, Some("output-0"), 3), ["d>output-0"]);

    let mut longer = two_runs();
    let synapses = longer["synapses"].as_array_mut().unwrap();
    synapses.retain(|s| s["toUUID"] != "f" && s["fromUUID"] != "f");
    synapses.push(json!({ "weight": 1, "fromUUID": "e", "toUUID": "output-0" }));
    longer["neurons"].as_array_mut().unwrap().remove(7);
    assert_eq!(bypass(&longer, None, 2), ["a>x"], "the longer");
    // `a` is out of focus, and `d` is in it.
    assert_eq!(bypass(&longer, Some("d"), 2), ["d>output-0"]);

    // `f` feeds the run it ends, which is not what the run feeds.
    let mut looped = two_runs();
    let synapses = looped["synapses"].as_array_mut().unwrap();
    synapses.push(json!({ "weight": 1, "fromUUID": "f", "toUUID": "e" }));
    assert_eq!(bypass(&looped, None, 3), ["d>output-0"]);
}

#[test]
fn a_bypass_costs_its_run_no_neuron_when_the_creature_is_compacted() {
    let mut relays = two_runs();
    for neuron in relays["neurons"].as_array_mut().unwrap() {
        neuron["squash"] = json!("IDENTITY");
    }
    let mut bypassed = load(&relays);
    let mutation = bypassed.mutate(AddSkipConnection, None, &mut || 0.7);
    assert!(mutation.unwrap().is_none(), "the least is four by default");
    let mut options = MutationOptions::default();
    options.skip_min_run_length = 3;
    let mutation = bypassed.mutate_with(AddSkipConnection, None, &options, &mut || 0.7);
    assert!(mutation.unwrap().is_some());

    let kept = |creature: &Creature| {
        let report = compact_creature(creature.structure(), &CompactOptions::default()).unwrap();
        let neurons = report.creature.neurons.into_iter();
        neurons.map(|n| n.uuid).collect::<Vec<_>>()
    };
    let without = kept(&load(&relays));
    let with = kept(&bypassed);
    assert!(without.len() < load(&relays).structure().neurons.len());
    assert!(
        without.iter().all(|uuid| with.contains(uuid)),
        "{without:?} {with:?}"
    );
}

#[test]
fn an_option_out_of_range_is_an_error() {
    let refuses = |options: Value| {
        let request = json!({
            "operator": "ADD_CONN", "creature": chain(), "options": options,
        });
        let response = take(request, || Ok(0.5));
        assert_eq!(response["ok"], false, "{response}");
        response["failure"].clone()
    };
    assert_eq!(
        refuses(json!({ "structuralWeightScale": 0 }))["message"],
        "structuralWeightScale must be a finite number greater than zero, was 0"
    );
    assert_eq!(
        refuses(json!({ "skipMinRunLength": 1 }))["message"],
        "skipMinRunLength must be at least 2, was 1"
    );
    assert_eq!(
        refuses(json!({ "skipMinRunLength": 2.5 }))["malformed"],
        true
    );
    assert_eq!(refuses(json!({ "other": 1 }))["malformed"], true);
    for (options, message) in [
        (
            json!({ "deepChainMinLength": 1 }),
            "deepChainMinLength must be at least 2, was 1",
        ),
        (
            json!({ "deepChainSquashBias": 1.5 }),
            "deepChainSquashBias must be between 0 and 1, was 1.5",
        ),
        (
            json!({ "weightRegularisation": { "l2Strength": -1 } }),
            "weightRegularisation.l2Strength must be between 0 and 1, was -1",
        ),
        (
            json!({ "biasRegularisation": { "maxAbsolute": 0 } }),
            "biasRegularisation.maxAbsolute must be a finite number greater than zero",
        ),
        (
            json!({ "weightRegularisation": { "maxChange": -1 } }),
            "weightRegularisation.maxChange must be a finite number of zero or more",
        ),
    ] {
        assert_eq!(refuses(options)["message"], message);
    }
}

#[test]
fn a_step_that_may_be_nothing_changes_nothing() {
    for still in [
        json!({ "maxChange": 0 }),
        json!({ "smallChangeScale": 0, "l2Strength": 0 }),
    ] {
        let options = json!({ "weightRegularisation": still, "biasRegularisation": still });
        let options: MutationOptions = serde_json::from_value(options).unwrap();
        for operator in [ModifyWeight, ModifyBias] {
            let mutation = load(&chain()).mutate_with(operator, None, &options, &mut || 0.7);
            assert!(mutation.unwrap().is_none(), "{operator:?} {still}");
        }
    }
}

#[test]
fn a_squash_that_cannot_be_drawn_is_an_error() {
    let refuses = |weights: Value| {
        let request = json!({
            "operator": "MOD_SQUASH", "creature": chain(), "options": { "squashWeights": weights },
        });
        let response = take(request, || Ok(0.5));
        assert_eq!(response["ok"], false, "{response}");
        response["failure"]["message"].clone()
    };
    assert_eq!(
        refuses(json!([["TANH", 0]])),
        "squashWeights: 'TANH' must weigh a finite number greater than zero, was 0"
    );
    let unknown = refuses(json!([["NOPE", 1]]));
    assert!(unknown.as_str().unwrap().contains("NOPE"), "{unknown}");
}

/// `creature` with its squash changed at the second neuron, `b`, to one of
/// `squashes`, and what became of `b`.
fn resquash_b(
    creature: &Value,
    squashes: &[&str],
    draws: &[f64],
) -> (Option<Option<String>>, Creature) {
    let mut creature = load(creature);
    let mut options = MutationOptions::default();
    let weights = squashes.iter().map(|name| ((*name).to_owned(), 1.0));
    options.squash_weights = Some(weights.collect());
    options.squash_effect = Some(SquashEffect::default());
    // The second of three neurons.
    let draws = [&[0.5], draws].concat();
    let mutation = creature.mutate_with(ModifySquash, None, &options, &mut answers(&draws));
    let mutation = mutation.unwrap();
    if let Some(mutation) = &mutation {
        assert_eq!(mutation.site.as_deref(), Some("b"));
    }
    (
        mutation.map(|m| m.resquash.map(|resquash| resquash.squash)),
        creature,
    )
}

fn squash(creature: &Creature, uuid: &str) -> Option<String> {
    let mut neurons = creature.structure().neurons.iter();
    neurons.find(|n| n.uuid == uuid).unwrap().squash.clone()
}

#[test]
fn an_aggregate_of_one_value_is_an_identity() {
    let mut curved = chain();
    curved["neurons"][1]["squash"] = json!("TANH");
    for aggregate in ["MINIMUM", "MAXIMUM"] {
        let (changed, creature) = resquash_b(&curved, &[aggregate], &[0.0]);
        assert_eq!(changed, Some(Some("IDENTITY".to_owned())), "{aggregate}");
        assert_eq!(squash(&creature, "b").as_deref(), Some("IDENTITY"));
        let (changed, creature) = resquash_b(&chain(), &[aggregate], &[0.0]);
        assert_eq!(changed, None, "it was one already");
        assert_eq!(
            creature.to_json().unwrap(),
            load(&chain()).to_json().unwrap()
        );
    }
}

#[test]
fn a_squash_the_connections_cannot_carry_is_not_given() {
    // `b` can hear `a` and `input-0`, and an `IF` needs three.
    let draws = [&[0.0, 0.0, 0.7][..], &[0.0; 12]].concat();
    let (changed, after) = resquash_b(&chain(), &["IF"], &draws);
    assert_eq!(changed, None);
    assert_eq!(after.to_json().unwrap(), load(&chain()).to_json().unwrap());

    // `b` hears nothing but itself.
    let deaf = creature(
        &[
            ("a", "hidden", "TANH"),
            ("b", "hidden", "TANH"),
            ("output-0", "output", "IDENTITY"),
        ],
        &["input-0>a", "a>output-0", "b>b", "b>output-0"],
    );
    let (changed, after) = resquash_b(&deaf, &["MAXIMUM"], &[0.0]);
    assert_eq!(changed, None);
    assert_eq!(after.to_json().unwrap(), load(&deaf).to_json().unwrap());
}

#[test]
fn a_frozen_neuron_or_connection_keeps_its_value() {
    let mut frozen = chain();
    for place in [0, 1] {
        frozen["neurons"][place]["frozen"] = json!(true);
    }
    // Any neuron but the output is frozen, so the guesses find that one or none.
    for (operator, draws) in [
        (ModifyBias, vec![0.0; 12]),
        (ModifySquash, vec![0.5; 12]),
        (SwapNeurons, vec![0.5; 12]),
    ] {
        let mut creature = load(&frozen);
        let mutation = creature.mutate(operator, None, &mut answers(&draws));
        assert_eq!(mutation.unwrap(), None, "{operator:?}");
    }
    let mut creature = load(&frozen);
    let mutation = creature.mutate(ModifyBias, None, &mut answers(&[0.0, 0.99, 0.9, 0.5]));
    assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("output-0"));

    let mut bound = chain();
    for synapse in bound["synapses"].as_array_mut().unwrap() {
        synapse["frozen"] = json!(synapse["toUUID"] != "b");
    }
    let mut creature = load(&bound);
    let mutation = creature.mutate(ModifyWeight, None, &mut answers(&[0.99, 0.9, 0.5]));
    assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("b"));
}

#[test]
fn a_draw_next_to_one_picks_the_last_neuron() {
    const LAST: f64 = 1.0 - f64::EPSILON / 2.0;
    let mut creature = load(&chain());
    let mutation = creature.mutate(ModifyBias, None, &mut answers(&[LAST, LAST, 0.5]));
    assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("output-0"));
}

#[test]
fn a_record_is_leant_on_once_it_is_full_and_only_for_what_may_be_given() {
    let role: NeuronRole =
        serde_json::from_value(json!({ "layer": "output-adjacent", "fanIn": "low" })).unwrap();
    // `SINE` has done best, and may not be given here.
    let effect = |samples: u32| -> SquashEffect {
        serde_json::from_value(json!({
            "minSamples": 5, "explorationWeight": 0.25,
            "roles": [{
                "role": role, "sampleCount": samples,
                "ema": { "SINE": 9.0, "Mish": 1.0, "TANH": -1.0 },
            }],
        }))
        .unwrap()
    };
    let given = |samples: u32, draws: &[f64]| {
        let mut creature = load(&chain());
        let mut options = MutationOptions::default();
        let weights = ["TANH", "Mish", "ELU"].map(|name| (name.to_owned(), 1.0));
        options.squash_weights = Some(weights.to_vec());
        options.squash_effect = Some(effect(samples));
        let mutation = creature.mutate_with(ModifySquash, None, &options, &mut answers(draws));
        let resquash = mutation.unwrap().unwrap().resquash.unwrap();
        assert_eq!(resquash.role, role);
        resquash.squash
    };
    // The neuron, whether to explore, and the squash.
    assert_eq!(given(5, &[0.5, 0.25, 0.001]), "Mish");
    assert_eq!(given(5, &[0.5, 0.25, 0.999]), "Mish");
    assert_eq!(given(5, &[0.5, 0.24, 0.999]), "ELU", "explored");
    assert_eq!(given(4, &[0.5, 0.999]), "ELU", "too few to lean on");
}

#[test]
fn a_new_squash_ends_a_graft_and_the_memetic_record() {
    let mut grafted = chain();
    grafted["memetic"] = json!({ "generation": 1, "score": 1, "weights": {}, "biases": {} });
    grafted["neurons"][1]["tags"] = json!([
        { "name": "CRISPR", "value": "x" }, { "name": "origin", "value": "b" },
    ]);
    let (changed, creature) = resquash_b(&grafted, &["TANH"], &[0.0]);
    assert!(changed.is_some());
    let saved: Value = serde_json::from_str(&creature.to_json().unwrap()).unwrap();
    assert_eq!(saved.get("memetic"), None);
    let kept = json!([{ "name": "origin", "value": "b" }]);
    assert_eq!(saved["neurons"][1]["tags"], kept);
}

/// `creature` with a neuron of `squash` added after its first hidden neuron and
/// fed by its input. `rest` picks the neuron it feeds, both weights, and what
/// the connections need.
fn add_neuron(
    creature: &Value,
    squash: &str,
    focus: Option<&[String]>,
    rest: &[f64],
) -> (Option<String>, Creature) {
    let mut creature = load(creature);
    let mut options = MutationOptions::default();
    options.squash_weights = Some(vec![(squash.to_owned(), 1.0)]);
    // Its bias, squash, four parts of its UUID, its place, and what feeds it.
    let draws = [&[0.5, 0.0, 0.0, 0.25, 0.5, 0.75, 0.5, 0.0], rest].concat();
    let mutation = creature.mutate_with(AddNeuron, focus, &options, &mut answers(&draws));
    (mutation.unwrap().map(|m| m.site.unwrap()), creature)
}

/// What [`add_neuron`] calls its neuron.
const NEW: &str = "00000000-4000-4000-8000-0000c0000000";

#[test]
fn a_new_neuron_is_named_by_the_draws_and_never_by_a_name_in_use() {
    let (site, once) = add_neuron(&chain(), "TANH", None, &[0.0, 0.9, 0.9]);
    assert_eq!(site.as_deref(), Some(NEW));

    let taken: Value = serde_json::from_str(&once.to_json().unwrap()).unwrap();
    let mut creature = load(&taken);
    let again = [
        &[0.5, 0.0, 0.0, 0.25, 0.5, 0.75][..],
        &[0.0; 4],
        &[0.0, 0.0, 0.0, 0.9, 0.9],
    ]
    .concat();
    let mutation = creature.mutate(AddNeuron, None, &mut answers(&again));
    let site = mutation.unwrap().unwrap().site;
    let expected = "00000000-0000-4000-8000-000000000000";
    assert_eq!(site.as_deref(), Some(expected));
}

#[test]
fn a_new_neuron_feeds_a_later_one_that_can_take_it() {
    // The first target is the new neuron itself, as in TypeScript.
    let fed = |creature: &Value, focus: Option<&[String]>, rest: &[f64]| {
        let (_, mutated) = add_neuron(creature, "TANH", focus, rest);
        let feeds = |edge: &String| edge.strip_prefix(&format!("{NEW}>")).map(str::to_owned);
        edges(&mutated).iter().find_map(feeds).unwrap()
    };
    assert_eq!(fed(&chain(), None, &[0.0, 0.9, 0.9]), "b");

    let mut frozen = chain();
    frozen["neurons"][1]["frozen"] = json!(true);
    assert_eq!(fed(&frozen, None, &[0.0, 0.9, 0.9]), "output-0");

    // The focus is `output-0`, wherever the new neuron moves it to.
    let focus = ["output-0".to_owned()];
    assert_eq!(fed(&chain(), Some(&focus), &[0.0, 0.9, 0.9]), "output-0");
}

#[test]
fn only_what_a_new_neuron_feeds_hears_it_at_a_reduced_scale() {
    let weights = |scale: f64| {
        let mut creature = load(&chain());
        let mut options = MutationOptions::default();
        options.squash_weights = Some(vec![("TANH".to_owned(), 1.0)]);
        options.structural_weight_scale = scale;
        let draws = [0.5, 0.0, 0.0, 0.25, 0.5, 0.75, 0.5, 0.0, 0.0, 0.75, 0.75];
        let mutation = creature.mutate_with(AddNeuron, None, &options, &mut answers(&draws));
        assert!(mutation.unwrap().is_some());
        let synapses = &creature.structure().synapses;
        let inward = synapses.iter().find(|s| s.to_uuid == NEW).unwrap();
        let outward = synapses.iter().find(|s| s.from_uuid == NEW).unwrap();
        (inward.weight, outward.weight)
    };
    assert_eq!(weights(1.0), (0.25, 0.25));
    assert_eq!(weights(0.5), (0.25, 0.125));
}

#[test]
fn a_new_neuron_gives_an_if_a_role() {
    let creature = creature(
        &[
            ("a", "hidden", "TANH"),
            ("b", "hidden", "IF"),
            ("output-0", "output", "IDENTITY"),
        ],
        &[
            "input-0>a",
            "input-0>b:condition",
            "a>b:negative",
            "a>b:positive",
            "b>output-0",
        ],
    );
    let (_, mutated) = add_neuron(&creature, "TANH", None, &[0.0, 0.9, 0.9, 0.0]);
    let mut synapses = mutated.structure().synapses.iter();
    let new = synapses.find(|s| s.from_uuid == NEW).unwrap();
    assert_eq!(new.to_uuid, "b");
    assert!(new.synapse_type.is_some());
}

#[test]
fn a_new_neuron_is_what_its_one_connection_can_carry() {
    for aggregate in ["MINIMUM", "MAXIMUM"] {
        let (site, mutated) = add_neuron(&chain(), aggregate, None, &[0.0, 0.9, 0.9]);
        assert_eq!(
            squash(&mutated, &site.unwrap()).as_deref(),
            Some("IDENTITY")
        );
    }
    // Only the input and `a` come before it, and an `IF` needs three.
    let rest = [&[0.0, 0.9, 0.9][..], &[0.0; 40]].concat();
    let (site, mutated) = add_neuron(&chain(), "IF", None, &rest);
    assert_eq!(
        squash(&mutated, &site.unwrap()).as_deref(),
        Some("IDENTITY")
    );
}

#[test]
fn an_if_that_loses_a_role_with_a_neuron_is_an_identity_wherever_it_stands() {
    // TypeScript passed over the first two after one input.
    let creature = creature(
        &[
            ("a", "hidden", "TANH"),
            ("b", "hidden", "IF"),
            ("output-0", "output", "IDENTITY"),
        ],
        &[
            "input-0>a",
            "input-0>b:condition",
            "input-0>b:positive",
            "a>b:negative",
            "b>output-0",
        ],
    );
    let mut mutated = load(&creature);
    let mutation = mutated.mutate(SubNeuron, None, &mut || 0.0);
    assert_eq!(mutation.unwrap().unwrap().site, None, "`a` is gone");
    assert_eq!(squash(&mutated, "b").as_deref(), Some("IDENTITY"));
    assert_eq!(edges(&mutated), ["input-0>b", "b>output-0"]);
}

#[test]
fn a_neuron_or_connection_a_frozen_part_needs_is_left() {
    let mut frozen = chain();
    frozen["neurons"][1]["frozen"] = json!(true);
    for (operator, draw) in [(SubNeuron, 0.0), (SubConnection, 0.6)] {
        let mut creature = load(&frozen);
        let before = creature.to_json().unwrap();
        let mutation = creature.mutate(operator, None, &mut || draw);
        assert_eq!(mutation.unwrap(), None, "{operator:?}");
        assert_eq!(creature.to_json().unwrap(), before);
    }
}

/// What `request` answers when the random source answers `draws` in turn.
fn turn(request: &Value, draws: &[f64]) -> Value {
    let mut used = 0;
    let mut next = answers(draws);
    let response = mutate_turn_json(&request.to_string(), || {
        used += 1;
        Ok(next())
    });
    assert_eq!(used, draws.len(), "{response}");
    serde_json::from_str(&response).unwrap()
}

#[test]
fn every_recorded_repair_comes_out_as_in_typescript() {
    let cases: Vec<Value> = serde_json::from_str(REPAIRS).unwrap();
    for (index, case) in cases.iter().enumerate() {
        let draws = case["draws"].as_array().unwrap().iter();
        let draws: Vec<f64> = draws.map(|draw| draw.as_f64().unwrap()).collect();
        let request = json!({
            "creature": case["input"], "mutations": [],
            "repair": { "forwardOnly": case["forwardOnly"] },
        });
        let got = turn(&request, &draws);
        let label = format!("case {index}\n{case}\n{got}");
        assert_eq!(got["ok"], true, "{label}");
        assert_eq!(
            got.get("creature").is_some(),
            case.get("saved").is_some(),
            "{label}"
        );
        if let Some(saved) = case.get("saved") {
            assert_same_creature(&got["creature"], saved, &label);
        }
    }
}

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_repairs_cover_every_outcome() {
    let cases: Vec<Value> = serde_json::from_str(REPAIRS).unwrap();
    let count = |matches: &dyn Fn(&Value) -> bool| cases.iter().filter(|c| matches(c)).count();
    let given = |case: &Value| case["draws"].as_array().unwrap().len() >= 2;
    let squashes = |creature: &Value, squash: &str| {
        let neurons = creature["neurons"].as_array().into_iter().flatten();
        neurons.filter(|n| n["squash"] == squash).count()
    };
    for forward_only in [true, false] {
        let of = |case: &Value| case["forwardOnly"] == forward_only;
        assert!(count(&|c| of(c) && c.get("saved").is_none()) > 3);
        assert!(count(&|c| of(c) && given(c)) > 10);
    }
    for squash in ["IF", "MINIMUM", "MAXIMUM"] {
        let lost = |c: &Value| squashes(&c["saved"], squash) < squashes(&c["input"], squash);
        assert!(
            count(&|c| c.get("saved").is_some() && lost(c)) > 1,
            "{squash}"
        );
    }
}

#[test]
fn a_repair_takes_away_what_feeds_nothing_and_what_runs_backward() {
    let neurons = [
        ("a", "hidden", "TANH"),
        ("spare", "hidden", "MAXIMUM"),
        ("b", "hidden", "TANH"),
        ("output-0", "output", "IDENTITY"),
    ];
    let wired = ["input-0>a", "a>a", "a>b", "b>a", "b>output-0"];
    let to_spare = ["a>spare", "input-0>spare", "spare>spare"];
    let creature = creature(&neurons, &[&wired[..], &to_spare[..]].concat());
    let repaired = |forward_only| {
        let mut creature = load(&creature);
        assert!(creature.repair(forward_only, &mut || 0.5).unwrap());
        assert_eq!(creature.structure().forward_only, forward_only);
        edges(&creature)
    };
    // Hearing only itself does not count as feeding something: an aggregate
    // may not, and `spare` then feeds nothing.
    assert_eq!(
        repaired(false),
        ["input-0>a", "a>a", "a>b", "b>a", "b>output-0"]
    );
    assert_eq!(repaired(true), ["input-0>a", "a>b", "b>output-0"]);
}

#[test]
fn an_if_is_given_the_roles_it_lacks_or_becomes_an_identity() {
    let neurons = [
        ("a", "hidden", "TANH"),
        ("b", "hidden", "TANH"),
        ("output-0", "output", "IF"),
    ];
    let wired = [
        "input-0>a",
        "input-0>b",
        "a>output-0:condition",
        "b>output-0",
    ];
    let mut whole = load(&creature(&neurons, &wired));
    // The connection without a role is already the positive one.
    assert!(whole.repair(true, &mut answers(&[0.1, 0.75])).unwrap());
    assert_eq!(squash(&whole, "output-0").as_deref(), Some("IF"));
    let given = &whole.structure().synapses[2];
    assert_eq!(
        (&*given.from_uuid, &*given.to_uuid),
        ("input-0", "output-0")
    );
    assert_eq!(given.synapse_type.as_deref(), Some("negative"));

    let mut short = load(&creature(
        &[neurons[0], neurons[2]],
        &["input-0>a", "a>output-0:condition"],
    ));
    assert!(short.repair(true, &mut || 0.25).unwrap());
    assert_eq!(squash(&short, "output-0").as_deref(), Some("IDENTITY"));
}

/// An `IF` adds up what it hears without a role and as `positive`, so one neuron
/// heard both ways is one connection.
#[test]
fn a_repair_makes_one_connection_of_two_that_an_if_adds_up() {
    let neurons = [("a", "hidden", "TANH"), ("output-0", "output", "IF")];
    let wired = [
        "input-0>a",
        "input-0>output-0:condition",
        "input-0>output-0:negative",
        "a>output-0",
        "a>output-0:positive",
    ];
    let mut creature = load(&creature(&neurons, &wired));
    assert!(creature.repair(true, &mut || unreachable!()).unwrap());
    let heard = &creature.structure().synapses[3..];
    assert_eq!(heard.len(), 1, "{heard:?}");
    assert_eq!((&*heard[0].from_uuid, heard[0].weight), ("a", 0.5));
    // Two roles that are not one stay two connections.
    assert!(!creature.repair(true, &mut || unreachable!()).unwrap());
}

#[test]
fn a_repair_that_would_lose_a_frozen_neuron_is_an_error() {
    let mut creature = chain();
    creature["synapses"].as_array_mut().unwrap().pop();
    creature["neurons"][1]["frozen"] = json!(true);
    let mut creature = load(&creature);
    let before = creature.to_json().unwrap();
    let error = creature.repair(true, &mut || 0.5).unwrap_err();
    assert!(matches!(error, MutationError::Repair(_)), "{error}");
    assert_eq!(creature.to_json().unwrap(), before);
}

#[test]
fn a_turn_makes_every_mutation_then_one_repair() {
    let request = json!({
        "creature": chain(),
        "mutations": [
            { "operator": "SUB_NODE", "focus": ["a"] },
            { "operator": "SUB_SELF_CONN" },
            { "operator": "MOD_BIAS", "focus": ["a", "output-0"] },
        ],
        "repair": { "forwardOnly": true },
    });
    let got = turn(&request, &[0.0, 0.9, 0.75, 0.5]);
    assert_eq!(got["ok"], true, "{got}");
    assert_eq!(
        got["mutations"],
        json!([
            { "changed": true },
            { "changed": false },
            { "changed": true, "site": "output-0" },
        ]),
        "`a` is gone, and so is out of the later focus"
    );
    assert_eq!(got["creature"]["forwardOnly"], true);
}

#[test]
fn a_turn_that_changed_nothing_repairs_nothing() {
    let mut damaged = chain();
    damaged["synapses"].as_array_mut().unwrap().pop();
    let mut request = json!({
        "creature": damaged,
        "mutations": [{ "operator": "SUB_SELF_CONN" }],
        "repair": { "forwardOnly": true },
    });
    let nothing = json!({ "ok": true, "mutations": [{ "changed": false }] });
    assert_eq!(turn(&request, &[]), nothing);

    request["mutations"] = json!([]);
    let repaired = turn(&request, &[]);
    assert_eq!(repaired["mutations"], json!([]));
    let neurons = repaired["creature"]["neurons"].as_array().unwrap();
    assert_eq!(neurons.len(), 1, "{repaired}");
}

#[test]
fn a_focus_the_creature_never_had_fails_the_turn_before_it_starts() {
    let request = json!({
        "creature": chain(),
        "mutations": [
            { "operator": "MOD_BIAS" },
            { "operator": "MOD_BIAS", "focus": ["nobody"] },
        ],
    });
    let got = turn(&request, &[]);
    assert_eq!(
        got["failure"]["message"],
        "The creature has no neuron 'nobody' to focus on"
    );
}

#[test]
fn a_forward_only_repair_takes_a_creature_that_holds_a_backward_connection() {
    let mut backward = chain();
    let synapses = backward["synapses"].as_array_mut().unwrap();
    synapses.push(json!({ "weight": 1, "fromUUID": "b", "toUUID": "b" }));
    backward["forwardOnly"] = json!(true);
    let mut request = json!({
        "creature": backward,
        "mutations": [{ "operator": "SUB_SELF_CONN" }],
    });
    assert_eq!(turn(&request, &[])["ok"], false, "no repair was asked for");

    request["repair"] = json!({ "forwardOnly": true });
    let got = turn(&request, &[]);
    assert_eq!(got["mutations"], json!([{ "changed": false }]));
    assert_eq!(got["creature"]["synapses"], chain()["synapses"], "{got}");
}

#[test]
fn a_value_brought_into_range_is_a_change_though_no_mutation_was() {
    let mut runaway = chain();
    runaway["neurons"][0]["bias"] = json!(9.9e15);
    let request = json!({
        "creature": runaway,
        "mutations": [{ "operator": "SUB_SELF_CONN" }],
    });
    let got = turn(&request, &[]);
    assert_eq!(got["mutations"], json!([{ "changed": false }]));
    let bias = &got["creature"]["neurons"][0]["bias"];
    assert_eq!(bias.as_f64(), Some(9_007_199_254_740_991.0), "{got}");
}

#[test]
fn a_connection_that_leads_to_an_input_is_an_error_and_changes_nothing() {
    for (from, to) in [("b", 0), ("input-0", 1), ("input-0", 0)] {
        let mut broken = chain();
        broken["input"] = json!(2);
        let synapses = broken["synapses"].as_array_mut().unwrap();
        synapses.push(json!({ "weight": 0.25, "fromUUID": from, "toUUID": format!("input-{to}") }));
        let refuses = |what: &mut dyn FnMut(&mut Creature) -> Option<MutationError>| {
            let mut creature = load(&broken);
            let before = creature.to_json().unwrap();
            let error = what(&mut creature).unwrap();
            assert_eq!(creature.to_json().unwrap(), before);
            assert_eq!(
                error.to_string(),
                format!(
                    "TopologyError(INVALID_CONNECTION): \
                     The connection from '{from}' leads to an input, 'input-{to}'"
                ),
            );
        };
        refuses(&mut |creature| creature.repair(false, &mut || 0.5).err());
        for operator in [SubSelfConnection, AddSkipConnection, SubNeuron] {
            refuses(&mut |creature| creature.mutate(operator, None, &mut || FIRST).err());
        }
        if to == 1 {
            refuses(&mut |creature| creature.repair(true, &mut || 0.5).err());
        } else {
            // It runs back, so a creature made forward-only loses it.
            let mut creature = load(&broken);
            assert!(creature.repair(true, &mut || 0.5).unwrap());
            assert_eq!(edges(&creature), edges(&load(&chain())));
        }
    }
}
