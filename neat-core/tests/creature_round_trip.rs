//! `Creature` reads and writes what NEAT-AI's TypeScript does, to the byte, and
//! refuses what it refuses in the same words (NEAT-AI#4452).

use neat_core::creature_round_trip_json;
use serde_json::{Value, json};

const CASES: &str = include_str!("fixtures/creature_round_trip/mutated.json");

/// The creature exactly as the response spells it, or the failure.
fn round_trip(creature: &str, options: &Value) -> Result<String, Value> {
    let response = creature_round_trip_json(&format!(
        "{{\"creature\":{creature},\"options\":{options}}}"
    ));
    if let Some(rest) = response.strip_prefix("{\"ok\":true,\"creature\":") {
        let end = rest.rfind(",\"report\":").expect("a report follows");
        return Ok(rest[..end].to_owned());
    }
    let response: Value = serde_json::from_str(&response).expect("a response is JSON");
    assert_eq!(response["ok"], false);
    Err(response["failure"].clone())
}

fn plain(creature: &str) -> Result<String, Value> {
    round_trip(creature, &json!({}))
}

#[test]
fn every_recorded_creature_saves_or_fails_as_in_typescript() {
    let cases: Vec<Value> = serde_json::from_str(CASES).unwrap();
    assert_eq!(cases.len(), 127, "the corpus lost a case");
    for (index, case) in cases.iter().enumerate() {
        let input = case["input"].as_str().unwrap();
        let label = format!("case {index} {}\n{input}", case["mutations"]);
        let mut options = case["options"].clone();
        options["source"] = json!("fuzz");
        let saved = round_trip(input, &options);
        options["trace"] = json!(true);
        let traced = round_trip(input, &options);

        if let Some(want) = case.get("failure") {
            let got = saved.expect_err(&label);
            for key in ["class", "reason", "message"] {
                assert_eq!(got[key], want[key], "{label}");
            }
            assert_eq!(got["malformed"], false, "{label}");
            continue;
        }
        let want = case["saved"].as_str().unwrap();
        let want_traced = case.get("traced").map_or(want, |t| t.as_str().unwrap());
        assert_eq!(saved.expect(&label), want, "{label}");
        assert_eq!(traced.expect(&label), want_traced, "{label}");
        // A merge can add up to more than a load accepts, so that one save is
        // clamped when it is next read, in both languages.
        if !want.contains("9007199254740992") {
            assert_eq!(plain(want).expect(&label), want, "not stable: {label}");
        }
    }
}

/// Every kind of refusal and everything a creature can carry is in the corpus,
/// so a thinner one cannot pass unnoticed.
#[test]
fn the_corpus_covers_what_a_creature_holds() {
    let cases: Vec<Value> = serde_json::from_str(CASES).unwrap();
    let saves = |needle: &str| {
        cases.iter().any(|case| {
            ["traced", "saved"]
                .iter()
                .any(|key| case[key].as_str().is_some_and(|text| text.contains(needle)))
        })
    };
    for needle in [
        "\"tags\":[{",
        "\"frozen\":true",
        "\"memetic\":{",
        "\"ancestry\":[{",
        "\"trace\":{",
        "\"type\":\"condition\"",
        "\"forwardOnly\":true",
    ] {
        assert!(saves(needle), "no case saves {needle}");
    }
    let fails = |reason: &str| cases.iter().any(|case| case["failure"]["reason"] == reason);
    for reason in [
        "",
        "IF_CONDITIONS",
        "INVALID_CONNECTION",
        "INVALID_NEURON_BIAS",
        "INVALID_NEURON_TYPE",
        "INVALID_SQUASH",
        "INVALID_STATE",
        "INVALID_SYNAPSE_REFERENCE",
        "INVALID_SYNAPSE_WEIGHT",
        "MEMETIC",
        "NO_INWARD_CONNECTIONS",
        "NO_OUTWARD_CONNECTIONS",
        "OTHER",
    ] {
        assert!(fails(reason), "no case fails with '{reason}'");
    }
}

fn creature(neurons: &str, synapses: &str) -> String {
    format!("{{\"input\":2,\"output\":1,\"neurons\":[{neurons}],\"synapses\":[{synapses}]}}")
}

const OUTPUT: &str = r#"{"type":"output","uuid":"output-0","bias":0,"squash":"TANH"}"#;

// --- where this crate and TypeScript part on purpose ----------------------

#[test]
fn a_neuron_with_no_squash_is_refused_rather_than_given_a_random_one() {
    let failure = plain(&creature(
        r#"{"type":"output","uuid":"output-0","bias":0}"#,
        "",
    ))
    .unwrap_err();
    assert_eq!(failure["class"], "TopologyError");
    assert_eq!(failure["reason"], "MISSING_SQUASH");
}

#[test]
fn two_neurons_with_one_uuid_are_refused_without_being_asked_to_validate() {
    let hidden = r#"{"type":"hidden","uuid":"h","bias":0,"squash":"TANH"}"#;
    let failure = plain(&creature(&format!("{hidden},{hidden},{OUTPUT}"), "")).unwrap_err();
    assert_eq!(failure["class"], "TopologyError");
    assert_eq!(failure["reason"], "DUPLICATE_UUID");
    assert_eq!(failure["message"], "Duplicate neuron UUID h");
}

#[test]
fn a_neuron_older_than_uuids_gets_the_same_name_every_time() {
    let old = creature(
        &format!(
            r#"{{"type":"hidden","bias":1,"squash":"TANH"}},{{"type":"hidden","id":1000007,"bias":2,"squash":"TANH"}},{OUTPUT}"#
        ),
        r#"{"weight":1,"from":0,"to":2},{"weight":2,"from":2,"to":3},{"weight":3,"from":3,"to":4}"#,
    );
    let saved = plain(&old).unwrap();
    assert_eq!(saved, plain(&old).unwrap());
    assert!(saved.contains(r#""fromUUID":"legacy-neuron-at-0","toUUID":"legacy-neuron-1000007""#));
}

#[test]
fn a_merge_keeps_every_field_of_a_tag() {
    let saved = plain(&creature(
        OUTPUT,
        r#"{"weight":1,"fromUUID":"input-0","toUUID":"output-0","tags":[{"value":"1","name":"a","note":7}]},
           {"weight":2,"fromUUID":"input-0","toUUID":"output-0","tags":[{"name":"b","value":"2"}]}"#,
    ))
    .unwrap();
    assert!(
        saved.contains(
            r#""weight":3,"fromUUID":"input-0","toUUID":"output-0","tags":[{"value":"1","name":"a","note":7},{"name":"b","value":"2"}]"#
        ),
        "{saved}"
    );
}

#[test]
fn a_trace_stays_with_its_neuron_when_the_file_is_put_in_order() {
    let saved = round_trip(
        &creature(
            &format!(
                r#"{{"type":"hidden","uuid":"h","bias":0,"squash":"TANH","trace":{{"count":5}}}},{{"type":"constant","uuid":"c","bias":1}},{OUTPUT}"#
            ),
            "",
        ),
        &json!({ "trace": true }),
    )
    .unwrap();
    let saved: Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(saved["neurons"][0]["uuid"], "c");
    assert_eq!(saved["neurons"][1]["uuid"], "h");
    assert_eq!(saved["neurons"][1]["trace"]["count"], 5);
    assert!(saved["neurons"][2].get("trace").is_none());
}

// --- the boundary ---------------------------------------------------------

#[test]
fn what_the_load_changed_is_reported() {
    let response = creature_round_trip_json(&format!(
        "{{\"creature\":{},\"options\":{{\"stripRecurrent\":true}}}}",
        creature(
            r#"{"type":"output","uuid":"output-0","bias":1e300,"squash":"TANH"}"#,
            r#"{"weight":-1e300,"fromUUID":"input-0","toUUID":"output-0"},
               {"weight":1,"fromUUID":"input-1","toUUID":"output-0"},
               {"weight":1,"fromUUID":"input-1","toUUID":"output-0"},
               {"weight":1,"fromUUID":"output-0","toUUID":"output-0"}"#,
        )
        .replacen('{', "{\"forwardOnly\":true,", 1)
    ));
    let response: Value = serde_json::from_str(&response).unwrap();
    assert_eq!(
        response["report"],
        json!({
            "clampedBiases": 1, "clampedWeights": 1, "strippedSynapses": 1,
            "mergedSynapses": 1, "prunedMemetic": 0
        })
    );
}

/// WASM cannot catch a panic, so nothing a caller sends may raise one.
#[test]
fn what_is_no_creature_is_malformed_and_never_a_panic() {
    let requests = [
        "",
        "null",
        "{}",
        "{\"creature\":",
        "{\"creature\":1}",
        "{\"creature\":[]}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[]},\"option\":{}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[]},\"options\":{\"validated\":true}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":{},\"synapses\":[]}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[1],\"synapses\":[]}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[null]}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[],\"tags\":\"x\"}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[],\"memetic\":[]}}",
        "{\"creature\":{\"input\":1,\"output\":1,\"neurons\":[],\"synapses\":[],\"forwardOnly\":\"no\"}}",
    ];
    for request in requests {
        let response: Value = serde_json::from_str(&creature_round_trip_json(request)).unwrap();
        assert_eq!(response["ok"], false, "{request}");
        assert_eq!(response["failure"]["malformed"], true, "{request}");
        let message = response["failure"]["message"].as_str().unwrap();
        assert!(message.starts_with("MALFORMED_REQUEST:"), "{message}");
    }
}

/// Cut a real creature short, or damage it, at every place.
#[test]
fn a_damaged_file_never_panics() {
    let cases: Vec<Value> = serde_json::from_str(CASES).unwrap();
    let whole = cases
        .iter()
        .filter_map(|case| case["saved"].as_str())
        .filter(|text| text.is_ascii() && text.contains("memetic"))
        .min_by_key(|text| text.len())
        .unwrap();
    let answers = |request: &str| {
        let response: Value = serde_json::from_str(&creature_round_trip_json(request)).unwrap();
        response["ok"].as_bool().expect("a verdict")
    };
    for at in 0..whole.len() {
        assert!(!answers(&format!("{{\"creature\":{}", &whole[..at])));
        for swap in ["null", "-1", "\"\"", "{}", "[]"] {
            let damaged = format!("{}{swap}{}", &whole[..at], &whole[at + 1..]);
            for options in [
                "{}",
                r#"{"validate":true,"stripRecurrent":true,"trace":true}"#,
            ] {
                answers(&format!("{{\"creature\":{damaged},\"options\":{options}}}"));
            }
        }
    }
}
