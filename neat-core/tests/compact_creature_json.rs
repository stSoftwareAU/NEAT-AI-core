//! The JSON ABI over `compact_creature` (Issue #779).
//!
//! The JSON layer is a translation only, so its contract is that a response
//! carries the same creature the native call produces for the same request.
//! Malformed input answers `MALFORMED_REQUEST` with `malformed: true` and never
//! panics.
//!
//! `INVALID_THRESHOLD` is not reachable through JSON: a JSON number cannot be
//! `NaN`, so the native `NanThreshold` refusal has no wire spelling to arrive
//! by. It is covered natively in `compact_creature.rs`.

use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CompactMode, CompactOptions, CompactReport, CreatureExport,
    compact_creature, compact_creature_json,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Capture {
    name: String,
    before: CreatureExport,
}

fn capture(name: &str) -> Capture {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy.json"
    );
    let captures: Vec<Capture> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    captures
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("missing capture {name}"))
}

/// A request for `creature` with `extra` keys merged in at the top level.
fn request(creature: &CreatureExport, extra: Value) -> String {
    let mut body = json!({ "creature": serde_json::to_value(creature).unwrap() });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body.to_string()
}

fn answer(request: &str) -> Value {
    serde_json::from_str(&compact_creature_json(request)).expect("the ABI answers JSON")
}

fn failure_of(answer: &Value) -> (&str, &str, bool) {
    assert_eq!(answer["ok"], false, "{answer}");
    let failure = &answer["failure"];
    (
        failure["reason"].as_str().unwrap(),
        failure["message"].as_str().unwrap(),
        failure["malformed"].as_bool().unwrap(),
    )
}

#[test]
fn a_changing_creature_answers_changed_with_its_steps() {
    let case = capture("complement_bypass");
    let answer = answer(&request(&case.before, json!({ "feedbackLoop": true })));

    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed");
    let steps = answer["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0]["rule"], "complementBypass");
    assert_eq!(steps[0]["removedNeurons"], json!(["hidden-0"]));
    assert_eq!(steps[0]["synapsesBefore"], 4);
    assert_eq!(steps[0]["synapsesAfter"], 2);
    assert_eq!(steps[0]["rescaledNeurons"], 0);
    assert_eq!(answer["oldNeurons"], 1);
}

#[test]
fn a_creature_nothing_applies_to_answers_no_op_with_its_input() {
    let case = capture("nonlinear_noop");
    let answer = answer(&request(&case.before, json!({ "feedbackLoop": true })));

    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "noOp");
    assert_eq!(answer["steps"], json!([]));
    let creature: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_eq!(creature, case.before);
}

#[test]
fn each_mode_name_is_accepted_and_reported_in_provenance() {
    let case = capture("complement_bypass");
    let cases = [
        (json!({ "mode": "safe" }), "safe"),
        (json!({ "mode": "postPrune" }), "postPrune"),
        (
            json!({ "mode": "aggressive", "weightThreshold": AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD }),
            "aggressive",
        ),
    ];
    for (extra, mode) in cases {
        let answer = answer(&request(&case.before, extra));
        assert_eq!(answer["ok"], true, "{mode}: {answer}");
        assert_eq!(answer["provenance"]["mode"], mode);
        assert_eq!(
            answer["provenance"]["sourceRevision"],
            "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab"
        );
        assert_eq!(
            answer["provenance"]["crateVersion"],
            env!("CARGO_PKG_VERSION")
        );
    }
}

#[test]
fn the_default_mode_is_safe() {
    let case = capture("complement_bypass");
    let answer = answer(&request(&case.before, json!({})));
    assert_eq!(answer["provenance"]["mode"], "safe");
}

#[test]
fn malformed_json_answers_malformed_request() {
    let answer = answer("{ not json");
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn an_unknown_top_level_key_is_malformed() {
    let case = capture("complement_bypass");
    let answer = answer(&request(&case.before, json!({ "statz": 1 })));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn an_unknown_mode_is_malformed() {
    let case = capture("complement_bypass");
    let answer = answer(&request(&case.before, json!({ "mode": "fast" })));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn a_weight_threshold_outside_aggressive_mode_is_malformed() {
    let case = capture("complement_bypass");
    let answer = answer(&request(
        &case.before,
        json!({ "mode": "safe", "weightThreshold": 0.5 }),
    ));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn frozen_synapses_outside_aggressive_mode_are_malformed() {
    let case = capture("complement_bypass");
    let frozen = json!([{ "fromUUID": "input-0", "toUUID": "output-0" }]);
    let answer = answer(&request(
        &case.before,
        json!({ "mode": "postPrune", "frozenSynapses": frozen }),
    ));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn an_unknown_frozen_role_is_malformed() {
    let case = capture("complement_bypass");
    let frozen = json!([{ "fromUUID": "input-0", "toUUID": "output-0", "type": "POSITIVE" }]);
    let answer = answer(&request(
        &case.before,
        json!({ "mode": "aggressive", "frozenSynapses": frozen }),
    ));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn a_zero_input_width_answers_invalid_creature() {
    let mut creature = capture("complement_bypass").before;
    creature.input = 0;
    let answer = answer(&request(&creature, json!({})));
    let (reason, message, malformed) = failure_of(&answer);
    assert_eq!(reason, "INVALID_CREATURE");
    assert!(!malformed);
    assert!(message.contains("input"), "{message}");
}

#[test]
fn an_oversized_creature_is_refused_as_malformed_before_any_work() {
    let mut creature = capture("complement_bypass").before;
    creature.input = 1_000_000_000;
    let answer = answer(&request(&creature, json!({})));
    let (reason, _, malformed) = failure_of(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
}

#[test]
fn the_response_creature_equals_the_native_result_for_the_same_request() {
    let cases = [
        ("complement_bypass", true, CompactMode::Safe),
        ("nonlinear_noop", true, CompactMode::Safe),
        ("zero_weight_orphan", false, CompactMode::PostPrune),
    ];
    for (name, feedback_loop, mode) in cases {
        let case = capture(name);
        let mode_name = match mode {
            CompactMode::PostPrune => "postPrune",
            _ => "safe",
        };
        let answer = answer(&request(
            &case.before,
            json!({ "mode": mode_name, "feedbackLoop": feedback_loop }),
        ));
        let native: CompactReport = compact_creature(
            &case.before,
            &CompactOptions {
                mode,
                feedback_loop,
            },
        )
        .unwrap();

        let creature: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
        assert_eq!(creature, native.creature, "{name}");
        assert_eq!(
            answer["steps"].as_array().unwrap().len(),
            native.steps.len(),
            "{name}"
        );
        assert_eq!(answer["oldNeurons"], native.old_neurons, "{name}");
    }
}
