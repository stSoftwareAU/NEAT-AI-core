//! `Creature::mutate` makes the change NEAT-AI's TypeScript made with the same
//! random draws, apart from the differences its docs list (NEAT-AI#4453).

use neat_core::MutationOperator::{SubBackConnection, SubSelfConnection};
use neat_core::{Creature, MutationError, MutationOperator, mutate_creature_json};
use serde_json::{Value, json};

const REMOVALS: &str = include_str!("fixtures/mutate/removals.json");

fn recorded() -> Vec<Value> {
    serde_json::from_str(REMOVALS).unwrap()
}

/// What `mutate_creature_json` answers, and how many draws it took.
fn mutate(operator: &str, creature: &Value, focus: &Value, draw: f64) -> (Value, u64) {
    let request = json!({ "operator": operator, "creature": creature, "focus": focus });
    let mut used = 0;
    let response = mutate_creature_json(&request.to_string(), || {
        used += 1;
        Ok(draw)
    });
    (serde_json::from_str(&response).unwrap(), used)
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

/// Every outcome is in the recorded set, so a thinner one cannot pass unnoticed.
#[test]
fn the_recorded_removals_cover_every_outcome() {
    let cases = recorded();
    let kind = |creature: &Value, uuid: &Value| {
        let neurons = creature["neurons"].as_array().unwrap();
        let found = neurons.iter().find(|n| n["uuid"] == *uuid);
        found.map(|n| n["type"].as_str().unwrap().to_owned())
    };
    for operator in ["SUB_SELF_CONN", "SUB_BACK_CONN"] {
        let count = |matches: &dyn Fn(&Value) -> bool| {
            let of = cases.iter().filter(|case| case["operator"] == operator);
            of.filter(|case| matches(case)).count()
        };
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
    let cascades = cases.iter().filter(|c| {
        let size = |creature: &Value| creature["neurons"].as_array().unwrap().len();
        c.get("saved")
            .is_some_and(|saved| size(saved) + 1 < size(&c["input"]))
    });
    assert!(cascades.count() > 0, "a removal that strands what fed it");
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

/// The candidates are in order of target, then source, so `a>b` is the second.
const A_TO_B: f64 = 0.3;

#[test]
fn a_source_left_feeding_nothing_goes_even_when_its_target_became_a_constant() {
    let mut creature = load(&chain());
    let mutation = creature.mutate(SubBackConnection, None, &mut || A_TO_B);
    assert_eq!(mutation.unwrap().unwrap().site.as_deref(), Some("b"));
    assert_eq!(edges(&creature), ["input-0>output-0", "b>output-0"]);
    let neurons = &creature.structure().neurons;
    assert_eq!(neurons.len(), 2, "a is gone");
    assert_eq!(neurons[0].neuron_type, "constant");
}

#[test]
fn a_frozen_creature_is_left_alone_when_the_change_would_strand_a_frozen_part() {
    let mut frozen = chain();
    frozen["neurons"][0]["frozen"] = json!(true);
    let mut creature = load(&frozen);
    let before = creature.to_json().unwrap();
    let mutation = creature.mutate(SubBackConnection, None, &mut || A_TO_B);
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
    let mutation = creature.mutate(SubBackConnection, None, &mut || A_TO_B);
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
    let (got, _) = mutate("SUB_BACK_CONN", &tagged, &Value::Null, A_TO_B);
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
        // The first and the last candidate.
        [0.0, 0.99].map(|draw| {
            let mutation = load(creature).mutate(SubBackConnection, Some(&focus), &mut || draw);
            mutation.unwrap().map(|m| m.site.unwrap())
        })
    };
    let found = |sites: [&str; 2]| sites.map(|site| Some(site.to_owned()));
    assert_eq!(sites(&chain(), "a"), found(["b", "output-0"]));
    assert_eq!(sites(&chain(), "b"), found(["output-0", "output-0"]));
    assert_eq!(sites(&chain(), "output-0"), [None, None]);
    chain_with_loop["synapses"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "weight": 1, "fromUUID": "a", "toUUID": "a" }));
    assert_eq!(
        sites(&chain_with_loop, "output-0"),
        found(["b", "output-0"])
    );
}

#[test]
fn what_cannot_be_tried_is_an_error_and_changes_nothing() {
    let mut unknown_squash = chain();
    unknown_squash["neurons"][1]["squash"] = json!("NOPE");
    let refuses = |creature: &Value, focus: Option<&[String]>, draw: f64| {
        let mut creature = load(creature);
        let before = creature.to_json().unwrap();
        let error = creature.mutate(SubBackConnection, focus, &mut || draw);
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
    let error = refuses(&unknown_squash, None, A_TO_B);
    assert!(matches!(error, MutationError::Creature(_)), "{error}");
}

#[test]
fn a_failure_crosses_the_boundary_with_its_reason() {
    let fails = |request: Value, draw: Result<f64, String>| {
        let response = mutate_creature_json(&request.to_string(), || draw.clone());
        let response: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(response["ok"], false, "{response}");
        assert_eq!(response.get("creature"), None);
        response["failure"].clone()
    };
    let request = |operator: &str| json!({ "operator": operator, "creature": chain() });

    let thrown = fails(request("SUB_BACK_CONN"), Err("no numbers left".to_owned()));
    assert_eq!(thrown["class"], "AssertionError");
    assert_eq!(thrown["message"], "no numbers left");
    assert_eq!(thrown["malformed"], false);
    let outside = fails(request("SUB_BACK_CONN"), Ok(1.0));
    assert_eq!(outside["message"], "A random draw must be in [0, 1), got 1");

    let mut nobody = request("SUB_BACK_CONN");
    nobody["focus"] = json!(["nobody"]);
    let nobody = fails(nobody, Ok(0.5));
    assert_eq!(
        nobody["message"],
        "The creature has no neuron 'nobody' to focus on"
    );

    assert_eq!(fails(request("NOPE"), Ok(0.5))["malformed"], true);
    let mut extra = request("SUB_BACK_CONN");
    extra["extra"] = json!(1);
    assert_eq!(fails(extra, Ok(0.5))["malformed"], true);

    let mut broken = request("SUB_BACK_CONN");
    broken["creature"]["neurons"][0]["bias"] = json!("x");
    assert_eq!(fails(broken, Ok(0.5))["malformed"], false);
}

#[test]
fn an_operator_goes_by_neat_ais_name() {
    let named = |name: &str| serde_json::from_value::<MutationOperator>(json!(name)).unwrap();
    assert_eq!(named("SUB_SELF_CONN"), SubSelfConnection);
    assert_eq!(named("SUB_BACK_CONN"), SubBackConnection);
}
