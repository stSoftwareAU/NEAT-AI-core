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
    NeuronExport, SynapseExport, SynapseKey, SynapseType, compact_creature, compact_creature_json,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[path = "common/compact_wasm_golden.rs"]
mod compact_wasm_golden;

use compact_wasm_golden::{GoldenCase, check_or_update};
#[path = "common/compact_mcmc_fixture.rs"]
mod compact_mcmc_fixture;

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

fn two_identity_bridges(weight: f64) -> CreatureExport {
    let neuron = |neuron_type: &str, uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some("IDENTITY".to_string()),
        tags: None,
        frozen: None,
    };
    let edge = |from: &str, to: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    };
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("hidden", "h0", 0.5),
            neuron("hidden", "h1", 0.25),
            neuron("output", "output-0", 0.0),
        ],
        synapses: vec![
            edge("input-0", "h0"),
            edge("h0", "output-0"),
            edge("input-1", "h1"),
            edge("h1", "output-0"),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

#[test]
fn an_overflowing_bridge_merge_answers_non_finite_merge() {
    let creature = two_identity_bridges(1e200);
    let answer = answer(&request(&creature, json!({ "feedbackLoop": false })));
    let (reason, message, malformed) = failure_of(&answer);
    assert_eq!(reason, "NON_FINITE_MERGE");
    assert!(!malformed);
    assert!(
        message.contains("h0") || message.contains("h1"),
        "{message}"
    );

    // Positive control: ordinary weights on the same shape compact.
    let ok = answer_ok(&two_identity_bridges(2.0));
    assert_eq!(ok["outcome"], "changed");
}

#[test]
fn a_synapse_to_an_unknown_neuron_answers_cleanup_refused_in_every_mode() {
    let mut creature = capture("nonlinear_noop").before;
    creature.synapses.push(SynapseExport {
        from_uuid: "input-0".to_string(),
        to_uuid: "ghost".to_string(),
        weight: 0.5,
        synapse_type: None,
        frozen: None,
    });
    for mode in ["safe", "postPrune", "aggressive"] {
        let answer = answer(&request(&creature, json!({ "mode": mode })));
        let (reason, message, malformed) = failure_of(&answer);
        assert_eq!(reason, "CLEANUP_REFUSED", "{mode}");
        assert!(!malformed, "{mode}");
        assert!(message.contains("ghost"), "{mode}: {message}");
    }

    // Positive control: without the stray edge the same request succeeds.
    let ok = answer_ok(&capture("nonlinear_noop").before);
    assert_eq!(ok["ok"], true);
}

fn answer_ok(creature: &CreatureExport) -> Value {
    let answer = answer(&request(creature, json!({ "feedbackLoop": false })));
    assert_eq!(answer["ok"], true, "{answer}");
    answer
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
        assert_eq!(answer["passes"], native.passes, "{name}");
    }
}

// ---------------------------------------------------------------------------
// Aggressive mode, end to end over the wire.
//
// The JSON layer turns `weightThreshold` (defaulting to
// `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`) and `frozenSynapses` (`fromUUID`,
// `toUUID`, `type`) into native options. Each test below drives a successful
// aggressive request and checks the visible effect of that mapping on the
// 1e-6 `input-0 -> output-0` edge, then that the response creature equals the
// native call built from the options the request names.
// ---------------------------------------------------------------------------

/// The tiny edge the aggressive pass prunes: below the default threshold
/// (`1e-6 < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`) and untyped.
const TINY_WEIGHT: f64 = 1e-6;

/// `nonlinear_noop` plus the tiny `input-0 -> output-0` edge and a hidden
/// neuron that feeds nothing. The safe pass removes the dead neuron, so the
/// safe result is `changed` and aggressive mode runs over it.
fn changed_with_tiny_edge() -> CreatureExport {
    let mut creature = capture("nonlinear_noop").before;
    creature.synapses.push(SynapseExport {
        from_uuid: "input-0".to_string(),
        to_uuid: "output-0".to_string(),
        weight: TINY_WEIGHT,
        synapse_type: None,
        frozen: None,
    });
    creature.neurons.push(NeuronExport {
        id: None,
        neuron_type: "hidden".to_string(),
        uuid: "hidden-dead".to_string(),
        bias: 0.0,
        squash: Some("TANH".to_string()),
        tags: None,
        frozen: None,
    });
    creature.synapses.push(SynapseExport {
        from_uuid: "input-0".to_string(),
        to_uuid: "hidden-dead".to_string(),
        weight: 0.5,
        synapse_type: None,
        frozen: None,
    });
    creature
}

fn has_tiny_edge(creature: &CreatureExport) -> bool {
    creature
        .synapses
        .iter()
        .any(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0" && s.weight == TINY_WEIGHT)
}

fn rules(answer: &Value) -> Vec<String> {
    answer["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| step["rule"].as_str().unwrap().to_string())
        .collect()
}

/// Run an aggressive request and its native twin; return the wire answer after
/// checking the two creatures and step lists agree.
fn aggressive_answer(
    extra: Value,
    weight_threshold: f64,
    frozen_synapses: Vec<SynapseKey>,
) -> (Value, CreatureExport) {
    let input = changed_with_tiny_edge();
    let mut body = json!({ "mode": "aggressive", "feedbackLoop": true });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    let answer = answer(&request(&input, body));
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed", "{answer}");
    assert_eq!(answer["provenance"]["mode"], "aggressive");

    let native = compact_creature(
        &input,
        &CompactOptions {
            mode: CompactMode::Aggressive {
                weight_threshold,
                frozen_synapses,
            },
            feedback_loop: true,
        },
    )
    .unwrap();
    let creature: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_eq!(creature, native.creature, "wire and native creatures agree");
    let native_rules: Vec<String> = native
        .steps
        .iter()
        .map(|step| step.rule.name().to_string())
        .collect();
    assert_eq!(rules(&answer), native_rules, "wire and native steps agree");
    (answer, creature)
}

#[test]
fn aggressive_without_a_threshold_prunes_the_tiny_edge_at_the_default() {
    // Precondition: the safe pass keeps the edge, so its removal below is the
    // aggressive pass and not the safe one.
    let safe = answer(&request(
        &changed_with_tiny_edge(),
        json!({ "feedbackLoop": true }),
    ));
    let safe_creature: CreatureExport = serde_json::from_value(safe["creature"].clone()).unwrap();
    assert!(has_tiny_edge(&safe_creature), "safe keeps the tiny edge");
    const _: () = assert!(TINY_WEIGHT < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD);

    let (answer, creature) =
        aggressive_answer(json!({}), AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]);
    assert!(
        rules(&answer).iter().any(|rule| rule == "aggressivePrune"),
        "{answer}"
    );
    assert!(!has_tiny_edge(&creature), "the default threshold prunes it");
}

#[test]
fn aggressive_keeps_a_frozen_edge_named_from_to_and_records_no_prune() {
    let frozen = json!([{ "fromUUID": "input-0", "toUUID": "output-0" }]);
    let (answer, creature) = aggressive_answer(
        json!({ "frozenSynapses": frozen }),
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        vec![SynapseKey {
            from_uuid: "input-0".to_string(),
            to_uuid: "output-0".to_string(),
            role: SynapseType::Standard,
        }],
    );
    assert!(has_tiny_edge(&creature), "the frozen edge survives");
    assert!(
        !rules(&answer).iter().any(|rule| rule == "aggressivePrune"),
        "{answer}"
    );
}

#[test]
fn an_explicit_standard_role_freezes_the_untyped_edge() {
    let frozen = json!([{ "fromUUID": "input-0", "toUUID": "output-0", "type": "standard" }]);
    let (_, creature) = aggressive_answer(
        json!({ "frozenSynapses": frozen }),
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        vec![SynapseKey {
            from_uuid: "input-0".to_string(),
            to_uuid: "output-0".to_string(),
            role: SynapseType::Standard,
        }],
    );
    assert!(has_tiny_edge(&creature));
}

#[test]
fn a_frozen_key_with_another_role_or_reversed_ends_does_not_freeze_the_edge() {
    // The key is matched on all three of from, to and role: a `condition` key
    // and a key with `fromUUID`/`toUUID` swapped name different synapses, so
    // the tiny edge is still pruned.
    let frozen = json!([
        { "fromUUID": "input-0", "toUUID": "output-0", "type": "condition" },
        { "fromUUID": "output-0", "toUUID": "input-0" }
    ]);
    let (answer, creature) = aggressive_answer(
        json!({ "frozenSynapses": frozen }),
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        vec![
            SynapseKey {
                from_uuid: "input-0".to_string(),
                to_uuid: "output-0".to_string(),
                role: SynapseType::Condition,
            },
            SynapseKey {
                from_uuid: "output-0".to_string(),
                to_uuid: "input-0".to_string(),
                role: SynapseType::Standard,
            },
        ],
    );
    assert!(!has_tiny_edge(&creature), "{answer}");
    assert!(rules(&answer).iter().any(|rule| rule == "aggressivePrune"));
}

#[test]
fn an_explicit_threshold_below_the_tiny_weight_keeps_the_edge() {
    // 1e-7 < 1e-6, so the edge sits above this threshold and is kept.
    let threshold = 1e-7;
    let (answer, creature) =
        aggressive_answer(json!({ "weightThreshold": threshold }), threshold, vec![]);
    assert!(has_tiny_edge(&creature), "{answer}");
    assert!(!rules(&answer).iter().any(|rule| rule == "aggressivePrune"));
}

#[test]
fn an_explicit_threshold_above_the_default_prunes_a_heavier_edge() {
    // Raise the edge to 0.002, above the default (0.001) but below 0.01: only
    // the explicit threshold prunes it, so ignoring `weightThreshold` fails.
    let threshold = 0.01;
    let input = {
        let mut creature = changed_with_tiny_edge();
        for synapse in &mut creature.synapses {
            if synapse.weight == TINY_WEIGHT {
                synapse.weight = 0.002;
            }
        }
        creature
    };
    assert!(0.002 > AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD && 0.002 < threshold);
    let heavy = |creature: &CreatureExport| {
        creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0")
    };

    let defaulted = answer(&request(
        &input,
        json!({ "mode": "aggressive", "feedbackLoop": true }),
    ));
    let kept: CreatureExport = serde_json::from_value(defaulted["creature"].clone()).unwrap();
    assert!(heavy(&kept), "the default keeps 0.002: {defaulted}");

    let explicit = answer(&request(
        &input,
        json!({ "mode": "aggressive", "feedbackLoop": true, "weightThreshold": threshold }),
    ));
    let pruned: CreatureExport = serde_json::from_value(explicit["creature"].clone()).unwrap();
    assert!(!heavy(&pruned), "0.01 prunes 0.002: {explicit}");
}

#[test]
fn the_default_threshold_is_exactly_the_aggressive_prune_constant() {
    // An edge 10% under `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD` (1e-3) is pruned
    // by a request that names no threshold, and one 10% over it is kept, so
    // the wire default is pinned to the constant, not merely bracketed.
    let with_weight = |weight: f64| {
        let mut creature = changed_with_tiny_edge();
        for synapse in &mut creature.synapses {
            if synapse.weight == TINY_WEIGHT {
                synapse.weight = weight;
            }
        }
        creature
    };
    let keeps_edge = |weight: f64| {
        let answer = answer(&request(
            &with_weight(weight),
            json!({ "mode": "aggressive", "feedbackLoop": true }),
        ));
        assert_eq!(answer["ok"], true, "{answer}");
        let creature: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
        creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0")
    };
    assert!(!keeps_edge(0.9 * AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD));
    assert!(keeps_edge(1.1 * AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD));
}

// The golden record a later gate replays against the built WASM bundle, whose
// `compact_creature` export is a rename over `compact_creature_json`.

const WASM_GOLDEN_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/golden/compact_wasm_parity.json"
);

fn fixture_neuron(neuron_type: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn fixture_edge(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

fn fixture_creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

/// The zero-pruned edge exposes a constant IF condition that a single pass
/// cannot collapse; later passes fold what that collapse exposes, and the
/// final pass confirms stability (4 passes in all in Safe mode).
fn exposed_if_fixture() -> CreatureExport {
    fixture_creature(
        vec![
            fixture_neuron("hidden", "cond-1", 1.0, "IDENTITY"),
            fixture_neuron("hidden", "if-1", 0.0, "IF"),
            fixture_neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            fixture_edge("input-0", "cond-1", 0.0, None),
            fixture_edge("cond-1", "if-1", 1.0, Some("condition")),
            fixture_edge("input-0", "if-1", 1.0, Some("positive")),
            fixture_edge("input-0", "if-1", 2.0, Some("negative")),
            fixture_edge("if-1", "output-0", 1.0, None),
        ],
    )
}

/// Five IDENTITY relays, which fold one per call and all within the first pass
/// (2 passes in Safe mode).
fn relay_chain_fixture() -> CreatureExport {
    let mut neurons: Vec<NeuronExport> = (0..5)
        .map(|i| fixture_neuron("hidden", &format!("r{i}"), 0.0, "IDENTITY"))
        .collect();
    neurons.push(fixture_neuron("output", "output-0", 0.0, "IDENTITY"));
    let mut synapses = vec![fixture_edge("input-0", "r0", 1.0, None)];
    for i in 0..4 {
        synapses.push(fixture_edge(
            &format!("r{i}"),
            &format!("r{}", i + 1),
            1.0,
            None,
        ));
    }
    synapses.push(fixture_edge("r4", "output-0", 1.0, None));
    fixture_creature(neurons, synapses)
}

/// Mirrors `late_constant_step_fixture` in `compact_fixed_point.rs`: pass 1 is
/// accepted and pass 2 is rejected by the Issue #814 probe.
fn late_constant_step_fixture() -> CreatureExport {
    fixture_creature(
        vec![
            fixture_neuron("hidden", "a", 0.7, "IDENTITY"),
            fixture_neuron("hidden", "h", 0.0, "MAXIMUM"),
            fixture_neuron("hidden", "s", -0.20999999344348907, "STEP"),
            fixture_neuron("hidden", "d", 0.0, "IDENTITY"),
            fixture_neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            fixture_edge("input-0", "a", -0.0, None),
            fixture_edge("a", "h", 0.3, None),
            fixture_edge("input-0", "h", 1.0, None),
            fixture_edge("h", "s", 1.0, None),
            fixture_edge("s", "output-0", 1.0, None),
            fixture_edge("input-0", "d", 1.0, None),
            fixture_edge("d", "output-0", -0.0, None),
        ],
    )
}

fn wasm_golden_cases() -> Vec<GoldenCase> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy.json"
    );
    let captures: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let wire = |body: String| -> Value { serde_json::from_str(&body).unwrap() };

    let mut cases = Vec::new();
    for mode in ["safe", "aggressive", "postPrune"] {
        for capture in &captures {
            let name = capture["name"].as_str().unwrap();
            let creature: CreatureExport = serde_json::from_value(capture["before"].clone())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            cases.push(GoldenCase {
                name: format!("{mode}/{name}"),
                note: format!("frozen TypeScript capture {name} in {mode} mode"),
                request: wire(request(
                    &creature,
                    json!({ "mode": mode, "feedbackLoop": capture["feedbackLoop"] }),
                )),
            });
        }
    }

    for mode in ["safe", "aggressive"] {
        for (name, draws) in [
            ("accept", vec![0.0]),
            ("reject", vec![0.999999]),
            ("exhausted", vec![]),
        ] {
            cases.push(GoldenCase {
                name: format!("{mode}/mcmc_{name}"),
                note: "existing MCMC rescale acceptance with an explicit random stream".to_string(),
                request: json!({ "creature": compact_mcmc_fixture::fixture(), "mode": mode,
                    "mcmc": {"temperature": 1.0, "draws": draws} }),
            });
        }
    }
    for (name, note, creature) in [
        (
            "fixed_point_exposed_if",
            "a constant IF condition exposed by a pruned edge needs several passes to fold",
            exposed_if_fixture(),
        ),
        (
            "fixed_point_relay_chain",
            "a chain of identity relays folds completely within one pass",
            relay_chain_fixture(),
        ),
        (
            "fixed_point_late_constant_step",
            "pass 1 is accepted and pass 2 is rejected by the late-constant probe",
            late_constant_step_fixture(),
        ),
    ] {
        for mode in ["safe", "aggressive"] {
            cases.push(GoldenCase {
                name: format!("{mode}/{name}"),
                note: note.to_string(),
                request: wire(request(
                    &creature,
                    json!({ "mode": mode, "feedbackLoop": false }),
                )),
            });
        }
    }
    let tiny = changed_with_tiny_edge();
    cases.push(GoldenCase {
        name: "aggressive/explicit_threshold_and_frozen_synapse".to_string(),
        note: "an explicit weightThreshold prunes a heavier edge while a frozen synapse keeps the tiny one"
            .to_string(),
        request: wire(request(
            &tiny,
            json!({
                "mode": "aggressive",
                "feedbackLoop": true,
                "weightThreshold": 0.01,
                "frozenSynapses": [
                    { "fromUUID": "input-0", "toUUID": "output-0", "type": "standard" }
                ],
            }),
        )),
    });

    let complement = capture("complement_bypass").before;
    cases.push(GoldenCase {
        name: "simplify/complement_bypass".to_string(),
        note: "legacy standalone simplify is exposed through the canonical ABI".to_string(),
        request: wire(request(
            &complement,
            json!({"mode": "simplify", "selectionDraw": 0.5}),
        )),
    });
    let mut tagged = wire(request(&complement, json!({"feedbackLoop": true})));
    tagged["creature"]["synapses"][0]["tags"] = json!([{"name": "source", "value": "first"}]);
    tagged["creature"]["synapses"][1]["tags"] = json!([{"name": "source", "value": "second"}]);
    cases.push(GoldenCase {
        name: "safe/rewired_tags".to_string(),
        note: "rewritten edges preserve metadata in native and WASM answers".to_string(),
        request: tagged,
    });
    cases.push(GoldenCase {
        name: "tracedConstants/supplied_observation".to_string(),
        note: "a speculative observed constant is folded without being recomputed".to_string(),
        request: json!({"mode":"tracedConstants", "constants":[{"uuid":"h", "constantOutput":0.5}],
            "creature":{"input":1,"output":1,"neurons":[
                {"uuid":"h","type":"hidden","squash":"TANH","bias":0.0},
                {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
                "synapses":[{"fromUUID":"input-0","toUUID":"h","weight":1.0},
                    {"fromUUID":"h","toUUID":"output-0","weight":2.0}]}}),
    });
    let narrow = json!({"input":1,"output":1,"neurons":[
        {"uuid":"h","type":"hidden","squash":"IDENTITY","bias":-0.58,"frozen":true},
        {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.25}],
        "synapses":[{"fromUUID":"h","toUUID":"output-0","weight":1.5}]});
    let mut narrow_unfrozen = narrow.clone();
    narrow_unfrozen["neurons"][0]
        .as_object_mut()
        .unwrap()
        .remove("frozen");
    for (suffix, creature) in [("", &narrow), ("_unfrozen", &narrow_unfrozen)] {
        for mode in ["cleanupOrphans", "removeHidden", "mergeDuplicates"] {
            let mut request = json!({"mode":mode,"creature":creature});
            if mode == "removeHidden" {
                request["neuronUUID"] = json!("h");
            }
            if mode == "mergeDuplicates" {
                let edge = request["creature"]["synapses"][0].clone();
                request["creature"]["synapses"]
                    .as_array_mut()
                    .unwrap()
                    .push(edge);
            }
            cases.push(GoldenCase {
            name: format!("{mode}/narrow_operation{suffix}"),
            note: "the standalone legacy operation preserves its narrow scope; a frozen neuron refuses it".to_string(),
            request,
        });
        }
    }
    for clear in [false, true] {
        for (suffix, frozen) in [("", true), ("_unfrozen", false)] {
            let mut negative =
                json!({"fromUUID":"missing","toUUID":"h","weight":0.5,"type":"negative"});
            if frozen {
                negative["frozen"] = json!(true);
            }
            cases.push(GoldenCase {
            name: format!("repairInward/clear_roles_{clear}{suffix}"),
            note: "partial producer repair preserves role distinctions unless explicitly cleared; a frozen synapse keeps its role".to_string(),
            request: json!({"mode":"repairInward","neuronUUID":"h","clearRoles":clear,
                "creature":{"input":1,"output":1,"neurons":[
                    {"uuid":"h","type":"hidden","squash":"IF","bias":0}],
                    "synapses":[
                        {"fromUUID":"missing","toUUID":"h","weight":0.25,"type":"positive","tags":[{"name":"x","value":"first"}]},
                        negative,
                        {"fromUUID":"missing","toUUID":"h","weight":0.25,"type":"positive","tags":[{"name":"x","value":"second"}]}]}}),
        });
        }
    }
    cases.push(GoldenCase {
        name: "malformed/unknown_key".to_string(),
        note: "an unknown top-level key is a malformed request".to_string(),
        request: wire(request(&complement, json!({ "statz": 1 }))),
    });
    cases.push(GoldenCase {
        name: "malformed/trace_block_outside_trace_mode".to_string(),
        note: "a traceDependent block in safe mode is a malformed request".to_string(),
        request: wire(request(
            &complement,
            json!({
                "mode": "safe",
                "traceDependent": {
                    "candidates": [],
                    "shuffled": [],
                    "plankConstant": 0.0,
                    "unityUuid": "u",
                },
            }),
        )),
    });
    cases.push(GoldenCase {
        name: "variants/shared_safe_pass".to_string(),
        note: "both reports reuse one safe pass, including one caller-owned random stream"
            .to_string(),
        request: json!({"creature": compact_mcmc_fixture::fixture(), "mode": "variants",
            "mcmc": {"temperature": 1.0, "draws": [0.0]}}),
    });
    cases.push(GoldenCase {
        name: "variants/exhausted_mcmc_stream".to_string(),
        note: "exhaustion refuses both candidates atomically".to_string(),
        request: json!({"creature": compact_mcmc_fixture::fixture(), "mode": "variants",
            "mcmc": {"temperature": 1.0, "draws": []}}),
    });
    cases.push(GoldenCase {
        name: "variants/noop_shared_safe".to_string(),
        note: "an unchanged safe floor does not launch aggressive pruning".to_string(),
        request: json!({"mode": "variants", "creature": {"input":1,"output":1,
            "neurons":[{"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
            "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}}),
    });
    let mut widthless = complement;
    widthless.input = 0;
    cases.push(GoldenCase {
        name: "refused/invalid_creature".to_string(),
        note: "a zero input width is refused as INVALID_CREATURE, not as malformed".to_string(),
        request: wire(request(&widthless, json!({}))),
    });

    // Issue #967 — the narrow exact-zero finalisation mode (NEAT-AI #4266).
    let creature_of = |fixture: Value| -> CreatureExport {
        serde_json::from_value(fixture).expect("exactZero fixture parses")
    };
    let zero_edge = json!({"input":2,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
            {"weight":0.0,"fromUUID":"input-1","toUUID":"h-1"},
            {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/removes_plus_zero".to_string(),
        note: "an exact +0 edge into a hidden goes; no edge is fabricated".to_string(),
        request: wire(request(
            &creature_of(zero_edge.clone()),
            json!({"mode": "exactZero"}),
        )),
    });
    let mut neg_zero = zero_edge.clone();
    neg_zero["synapses"][1]["weight"] = json!(-0.0);
    cases.push(GoldenCase {
        name: "exactZero/removes_negative_zero".to_string(),
        note: "an exact -0 edge is an exact zero too".to_string(),
        request: wire(request(
            &creature_of(neg_zero),
            json!({"mode": "exactZero"}),
        )),
    });
    let mut underflow = zero_edge.clone();
    underflow["synapses"][1]["weight"] = json!(1e-46);
    cases.push(GoldenCase {
        name: "exactZero/removes_f32_underflow".to_string(),
        note: "a finite weight that underflows f32 is functionally an exact zero".to_string(),
        request: wire(request(
            &creature_of(underflow),
            json!({"mode": "exactZero"}),
        )),
    });
    let cascade = json!({"input":2,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"hidden","uuid":"h-0","bias":0.0,"squash":"LOGISTIC"},
            {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
            {"type":"hidden","uuid":"h-2","bias":0.2,"squash":"LOGISTIC"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":1.0,"fromUUID":"input-0","toUUID":"h-0"},
            {"weight":1.0,"fromUUID":"h-0","toUUID":"h-1"},
            {"weight":0.0,"fromUUID":"h-1","toUUID":"h-2"},
            {"weight":1.0,"fromUUID":"h-2","toUUID":"output-0"},
            {"weight":1.0,"fromUUID":"input-1","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/multi_hop_cascade".to_string(),
        note: "stranded neurons cascade to the fixed point; the folded tail becomes a bias-1 support constant"
            .to_string(),
        request: wire(request(&creature_of(cascade), json!({"mode": "exactZero"}))),
    });
    let if_fixture = json!({"input":1,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":0.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
            {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"positive"},
            {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"negative"},
            {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/if_last_role_edge_kept".to_string(),
        note: "the last edge of an IF role stays (rule 12)".to_string(),
        request: wire(request(
            &creature_of(if_fixture),
            json!({"mode": "exactZero"}),
        )),
    });
    let minimum = json!({"input":1,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"hidden","uuid":"h-1","bias":0.0,"squash":"MINIMUM"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":0.0,"fromUUID":"input-0","toUUID":"h-1"},
            {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/minimum_zero_term_kept".to_string(),
        note: "a zero term into MINIMUM counts, so it stays".to_string(),
        request: wire(request(
            &creature_of(minimum.clone()),
            json!({"mode": "exactZero"}),
        )),
    });
    let output_only_zero = json!({"input":1,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":0.0,"fromUUID":"input-0","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/probe_removes_output_last_inbound".to_string(),
        note: "a caller-marked probe goes even as an output's last inbound; without the mark the guard keeps it"
            .to_string(),
        request: json!({"mode":"exactZero",
            "probeSynapses":[{"fromUUID":"input-0","toUUID":"output-0"}],
            "creature": output_only_zero}),
    });
    cases.push(GoldenCase {
        name: "exactZero/probe_into_minimum_stays".to_string(),
        note: "a marked probe into MINIMUM stays: the zero term counts".to_string(),
        request: json!({"mode":"exactZero",
            "probeSynapses":[{"fromUUID":"input-0","toUUID":"h-1"}],
            "creature": minimum}),
    });
    let clean = json!({"input":2,"output":1,"forwardOnly":true,
        "neurons":[
            {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
            {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}]});
    cases.push(GoldenCase {
        name: "exactZero/noop_on_clean_creature".to_string(),
        note: "a clean creature answers noOp with the input unchanged".to_string(),
        request: wire(request(&creature_of(clean), json!({"mode": "exactZero"}))),
    });
    cases.push(GoldenCase {
        name: "exactZero/malformed_unknown_probe_role".to_string(),
        note: "a probe key naming a role this crate does not carry is malformed".to_string(),
        request: json!({"mode":"exactZero",
            "probeSynapses":[{"fromUUID":"input-0","toUUID":"output-0","type":"bogus"}],
            "creature": output_only_zero}),
    });
    cases.push(GoldenCase {
        name: "exactZero/malformed_probes_elsewhere".to_string(),
        note: "probeSynapses is read only in exactZero mode".to_string(),
        request: json!({"mode":"safe",
            "probeSynapses":[{"fromUUID":"input-0","toUUID":"output-0"}],
            "creature": {"input":1,"output":1,
                "neurons":[{"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
                "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}}),
    });
    for mode in ["exactZero", "variants"] {
        for weight in [0.0, 1.0] {
            cases.push(GoldenCase {
                name: format!("{mode}/omit_noop_weight_{weight}"),
                note: "opt-in omits only noOp creatures; changed candidates carry pruned metadata".into(),
                request: json!({"mode":mode,"omitNoOpCreature":true,"creature":{
                    "input":2,"output":1,"forwardOnly":true,
                    "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
                    "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0},
                        {"fromUUID":"input-1","toUUID":"output-0","weight":weight}],
                    "memetic":{"biases":{},"weights":[{"fromUUID":"input-1","toUUID":"output-0","weight":0.25}],
                        "generation":3,"ancestry":[{"weights":[{"fromUUID":"past","toUUID":"gone","weight":2.0}]}]}
                }}),
            });
        }
    }
    cases
}

#[test]
fn the_wasm_golden_record_is_what_the_native_abi_answers_today() {
    check_or_update(
        WASM_GOLDEN_PATH,
        "compact_creature_json",
        &wasm_golden_cases(),
    );
}

#[test]
fn the_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on() {
    let record: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(WASM_GOLDEN_PATH).unwrap()).unwrap();
    let responses: Vec<&Value> = record.iter().map(|entry| &entry["response"]).collect();
    let oks: Vec<&&Value> = responses.iter().filter(|r| r["ok"] == true).collect();

    for mode in ["safe", "aggressive", "postPrune"] {
        assert!(
            oks.iter().any(|r| r["provenance"]["mode"] == mode),
            "no ok answer was recorded in {mode} mode"
        );
    }
    for outcome in ["changed", "noOp"] {
        assert!(
            oks.iter().any(|r| r["outcome"] == outcome),
            "no answer with outcome {outcome} was recorded"
        );
    }
    assert!(
        oks.iter()
            .any(|r| r["provenance"]["mode"] == "safe" && r["passes"].as_u64().unwrap_or(0) >= 3),
        "no ok Safe answer needed 3 or more passes, so the golden record never grades a fixed point that changed the creature in two passes"
    );
    assert!(
        oks.iter()
            .any(|r| r["steps"].as_array().is_some_and(|s| !s.is_empty())),
        "no ok answer with steps was recorded"
    );
    let failures: Vec<&&Value> = responses.iter().filter(|r| r["ok"] == false).collect();
    assert!(
        failures.iter().any(|r| r["failure"]["malformed"] == true),
        "no malformed failure was recorded"
    );
    assert!(
        failures.iter().any(|r| r["failure"]["malformed"] == false),
        "no non-malformed failure was recorded"
    );
    assert!(
        responses
            .iter()
            .all(|r| r["provenance"].get("crateVersion").is_none()),
        "a recorded response still carries provenance.crateVersion"
    );

    let names: Vec<&str> = record
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    for name in [
        "aggressive/explicit_threshold_and_frozen_synapse",
        "malformed/unknown_key",
        "malformed/trace_block_outside_trace_mode",
        "refused/invalid_creature",
    ] {
        assert!(names.contains(&name), "the case {name} is missing");
    }
}

#[test]
fn json_reports_the_passes_a_fixed_point_needed() {
    let neuron = fixture_neuron;
    let edge = fixture_edge;
    let creature = exposed_if_fixture();
    let answer = answer(&request(
        &creature,
        json!({ "mode": "safe", "feedbackLoop": false }),
    ));
    let native = compact_creature(
        &creature,
        &CompactOptions {
            mode: CompactMode::Safe,
            feedback_loop: false,
        },
    )
    .unwrap();
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed");
    assert_eq!(answer["passes"], 4);
    assert_eq!(answer["passes"], native.passes);

    let trivial = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses: vec![edge("input-0", "output-0", 1.0, None)],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let noop = answer_ok(&trivial);
    assert_eq!(noop["outcome"], "noOp");
    assert_eq!(noop["passes"], 1);
}

// ---------------------------------------------------------------------------
// Tiny role-typed edges into an IF node (Issue #895).
// ---------------------------------------------------------------------------

fn if_neuron(kind: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias: 0.0,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn if_edge(from: &str, weight: f64, role: Option<&str>, to: &str) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

/// Hidden `IF` over three inputs. `tiny_positive_has_sibling` adds a 1.0 sibling
/// beside the 1e-6 positive edge; without it that edge is the positive role's only one.
fn if_role_creature(tiny_positive_has_sibling: bool) -> CreatureExport {
    let mut synapses = vec![
        if_edge("input-1", 1.0, Some("condition"), "if-0"),
        if_edge("input-2", 1e-4, Some("condition"), "if-0"),
    ];
    if tiny_positive_has_sibling {
        synapses.push(if_edge("input-0", 1.0, Some("positive"), "if-0"));
        synapses.push(if_edge("input-2", 1e-6, Some("positive"), "if-0"));
    } else {
        synapses.push(if_edge("input-0", 1e-6, Some("positive"), "if-0"));
    }
    synapses.push(if_edge("input-0", -1.0, Some("negative"), "if-0"));
    synapses.push(if_edge("if-0", 1.0, None, "output-0"));
    CreatureExport {
        input: 3,
        output: 1,
        neurons: vec![
            if_neuron("hidden", "if-0", "IF"),
            if_neuron("output", "output-0", "IDENTITY"),
        ],
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

fn has_edge(c: &CreatureExport, from: &str, role: &str, weight: f64) -> bool {
    c.synapses.iter().any(|s| {
        s.from_uuid == from
            && s.to_uuid == "if-0"
            && s.synapse_type.as_deref() == Some(role)
            && s.weight == weight
    })
}

fn aggressive_if_answer(input: &CreatureExport) -> (Value, CreatureExport, CompactReport) {
    let answer = answer(&request(
        input,
        json!({ "mode": "aggressive", "weightThreshold": 1e-3, "feedbackLoop": false }),
    ));
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed", "{answer}");
    let native = compact_creature(
        input,
        &CompactOptions {
            mode: CompactMode::Aggressive {
                weight_threshold: 1e-3,
                frozen_synapses: vec![],
            },
            feedback_loop: false,
        },
    )
    .unwrap();
    let creature: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_eq!(creature, native.creature, "wire and native creatures agree");
    (answer, creature, native)
}

#[test]
fn aggressive_json_prunes_a_tiny_if_role_edge_exactly_as_native() {
    let (answer, creature, _) = aggressive_if_answer(&if_role_creature(true));

    assert!(!has_edge(&creature, "input-2", "condition", 1e-4));
    assert!(!has_edge(&creature, "input-2", "positive", 1e-6));
    assert!(has_edge(&creature, "input-1", "condition", 1.0));
    assert!(has_edge(&creature, "input-0", "positive", 1.0));
    assert!(has_edge(&creature, "input-0", "negative", -1.0));
    assert_eq!(
        creature.synapses.len(),
        4,
        "three role edges and the output"
    );
    assert!(rules(&answer).contains(&"aggressivePrune".to_string()));
}

#[test]
fn aggressive_json_keeps_the_only_tiny_edge_of_an_if_role() {
    let (answer, creature, _) = aggressive_if_answer(&if_role_creature(false));

    // The positive role has no other inbound edge, so its tiny edge stays.
    assert!(has_edge(&creature, "input-0", "positive", 1e-6));
    // The condition role keeps input-1, so its tiny sibling goes.
    assert!(!has_edge(&creature, "input-2", "condition", 1e-4));
    assert_eq!(creature.synapses.len(), 4);
    assert!(rules(&answer).contains(&"aggressivePrune".to_string()));
}
