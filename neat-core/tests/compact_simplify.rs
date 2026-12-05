//! Existing NEAT-AI `test/optimize/simplify` behaviour at the Rust boundary.
use neat_core::compact_simplify::simplify_creature;
use neat_core::{CreatureExport, compile_creature, parse_creature_json};
use serde_json::json;

fn fixture(neurons: serde_json::Value, synapses: serde_json::Value) -> CreatureExport {
    parse_creature_json(&json!({"input":2,"output":1,"neurons":neurons,"synapses":synapses,"semanticVersion":"4.0.0"}).to_string()).unwrap()
}
fn compare(before: &CreatureExport, after: &CreatureExport) {
    for row in [[0.0, 0.0], [1.0, -1.0], [-1.0, 1.0], [0.25, 0.75]] {
        let a = compile_creature(before).unwrap().activate(&row, 1)[0];
        let b = compile_creature(after).unwrap().activate(&row, 1)[0];
        assert!((a - b).abs() <= 1e-5, "{row:?}: {a} != {b}");
    }
}
#[test]
fn complement_output_becomes_identity_with_negated_weights() {
    let original = fixture(
        json!([{"type":"output","uuid":"output-0","bias":0.25,"squash":"COMPLEMENT"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.5},
        {"fromUUID":"input-1","toUUID":"output-0","weight":-2.0}]),
    );
    let result = simplify_creature(&original, 0.0).unwrap().unwrap();
    assert_eq!(result.neurons[0].squash.as_deref(), Some("IDENTITY"));
    assert_eq!(result.neurons[0].bias, 0.75);
    assert_eq!(result.synapses[0].weight, -0.5);
    assert_eq!(result.synapses[1].weight, 2.0);
    compare(&original, &result);
}
#[test]
fn general_identity_splice_folds_bias_and_existing_direct_edge() {
    let original = fixture(
        json!([
        {"type":"hidden","uuid":"h","bias":-1.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":2.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"h","weight":0.5},
        {"fromUUID":"input-1","toUUID":"h","weight":2.0},
        {"fromUUID":"input-1","toUUID":"output-0","weight":0.5},
        {"fromUUID":"h","toUUID":"output-0","weight":1.0}]),
    );
    let result = simplify_creature(&original, 0.0).unwrap().unwrap();
    assert_eq!(result.neurons.len(), 1);
    assert_eq!(result.neurons[0].bias, 1.0);
    assert_eq!(result.synapses.len(), 2);
    assert_eq!(
        result
            .synapses
            .iter()
            .find(|s| s.from_uuid == "input-1")
            .unwrap()
            .weight,
        2.5
    );
    compare(&original, &result);
}
#[test]
fn identity_feeding_aggregate_is_unchanged() {
    let original = fixture(
        json!([
        {"type":"hidden","uuid":"h","bias":-1.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":2.0,"squash":"MAXIMUM"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"h","weight":0.5},
        {"fromUUID":"input-1","toUUID":"h","weight":2.0},
        {"fromUUID":"h","toUUID":"output-0","weight":1.0}]),
    );
    assert_eq!(simplify_creature(&original, 0.0).unwrap(), None);
}
#[test]
fn periodic_bias_reduction_keeps_signed_remainder() {
    for (squash, period) in [
        ("SINE", std::f64::consts::TAU),
        ("Cosine", std::f64::consts::TAU),
        ("TAN", std::f64::consts::PI),
    ] {
        let original = fixture(
            json!([{"type":"output","uuid":"output-0","bias":-period-0.25,"squash":squash}]),
            json!([
            {"fromUUID":"input-0","toUUID":"output-0","weight":0.5}]),
        );
        let result = simplify_creature(&original, 0.0).unwrap().unwrap();
        assert_eq!(result.neurons[0].bias, (-period - 0.25) % period);
        compare(&original, &result);
    }
}

#[test]
fn existing_typescript_simplify_fixtures_retain_their_behavioural_assertions() {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("golden/simplify_legacy_inputs.json")).unwrap();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let before = parse_creature_json(&case["creature"].to_string()).unwrap();
        let result = simplify_creature(&before, 0.0).unwrap();
        let aggregate_refusal = before
            .neurons
            .iter()
            .any(|n| n.neuron_type == "output" && n.squash.as_deref() == Some("MAXIMUM"));
        if aggregate_refusal {
            assert_eq!(result, None, "{name}");
            continue;
        }
        let after =
            result.unwrap_or_else(|| panic!("{name}: existing TS test requires a candidate"));
        let tolerance = if name == "Constant-8" {
            6e-5
        } else if name == "Constant-10" || name == "Constant-11" {
            5e-5
        } else {
            1e-5
        };
        for row_index in 0..32 {
            let row: Vec<f32> = (0..before.input)
                .map(|i| match row_index {
                    0 => 0.0,
                    1 => 1.0,
                    2 => -1.0,
                    _ => ((row_index * 17 + i * 7) % 41) as f32 / 10.0 - 2.0,
                })
                .collect();
            let expected = compile_creature(&before)
                .unwrap()
                .activate(&row, before.output)
                .to_vec();
            let actual = compile_creature(&after)
                .unwrap()
                .activate(&row, after.output)
                .to_vec();
            assert_eq!(actual.len(), expected.len(), "{name}");
            for (a, b) in expected.iter().zip(&actual) {
                let tolerance = if name.starts_with("TAN-") {
                    0.04_f32.max(a.abs().max(b.abs()).max(1.0) * 0.005)
                } else {
                    tolerance
                };
                assert!(
                    (a - b).abs() <= tolerance,
                    "{name}, row {row_index}: {a} != {b}"
                );
            }
        }
    }
}

#[test]
fn selection_draw_chooses_one_identity_without_changing_other_neuron_ids() {
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"a","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"b","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.25,"squash":"TANH"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"a","weight":0.5},
        {"fromUUID":"input-1","toUUID":"b","weight":0.25},
        {"fromUUID":"a","toUUID":"output-0","weight":2.0},
        {"fromUUID":"b","toUUID":"output-0","weight":4.0}]),
    );
    for (draw, remaining) in [(0.0, "b"), (0.999, "a")] {
        let result = simplify_creature(&before, draw).unwrap().unwrap();
        assert_eq!(
            result
                .neurons
                .iter()
                .map(|n| n.uuid.as_str())
                .collect::<Vec<_>>(),
            vec![remaining, "output-0"]
        );
        assert_eq!(result.semantic_version, before.semantic_version);
        compare(&before, &result);
    }
}
#[test]
fn invalid_draw_is_an_error_and_noop_does_not_invalidate_memetic() {
    let mut before = fixture(
        json!([{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]),
    );
    before.memetic = Some(
        serde_json::from_value(json!({"generation":2,"score":0.5,"biases":{},"weights":{}}))
            .unwrap(),
    );
    for draw in [-0.1, 1.0, f64::NAN, f64::INFINITY] {
        assert!(simplify_creature(&before, draw).is_err());
    }
    assert_eq!(simplify_creature(&before, 0.0).unwrap(), None);
    assert!(before.memetic.is_some());
}
#[test]
fn a_self_connected_identity_retains_its_recurrent_state() {
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"h","bias":0.1,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"h","weight":1.0},
        {"fromUUID":"h","toUUID":"h","weight":0.5},
        {"fromUUID":"h","toUUID":"output-0","weight":1.0}]),
    );
    assert_eq!(simplify_creature(&before, 0.0).unwrap(), None);
}

#[test]
fn known_sign_source_does_not_justify_splicing_absolute_with_negative_bias() {
    // LOGISTIC(0) = 0.5, but ABSOLUTE(0.5 - 1) = +0.5. The legacy
    // range-only selection would splice ABSOLUTE and return -0.5 instead.
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"positive","bias":0.0,"squash":"LOGISTIC"},
        {"type":"hidden","uuid":"absolute","bias":-1.0,"squash":"ABSOLUTE"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"positive","weight":1.0},
        {"fromUUID":"positive","toUUID":"absolute","weight":1.0},
        {"fromUUID":"absolute","toUUID":"output-0","weight":1.0}]),
    );
    assert_eq!(
        compile_creature(&before).unwrap().activate(&[0.0, 0.0], 1)[0],
        0.5
    );
    assert_eq!(simplify_creature(&before, 0.0).unwrap(), None);
}

#[test]
fn malformed_noop_is_refused_before_returning_the_original() {
    let mut before = fixture(
        json!([{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]),
    );
    before.synapses[0].from_uuid = "missing".to_string();
    assert!(simplify_creature(&before, 0.0).is_err());
}

#[test]
fn legacy_selected_identity_can_expand_more_than_nine_synapses() {
    let mut neurons = vec![json!({"type":"hidden","uuid":"relay","bias":0.25,"squash":"IDENTITY"})];
    let mut synapses = vec![];
    for i in 0..5 {
        synapses
            .push(json!({"fromUUID":format!("input-{i}"),"toUUID":"relay","weight":(i+1) as f64}));
    }
    for i in 0..4 {
        let uuid = format!("output-{i}");
        neurons.push(json!({"type":"output","uuid":uuid,"bias":1.0,"squash":"IDENTITY"}));
        synapses.push(json!({"fromUUID":"relay","toUUID":uuid,"weight":(i+1) as f64}));
    }
    let before = parse_creature_json(
        &json!({"input":5,"output":4,"neurons":neurons,"synapses":synapses,
        "semanticVersion":"4.0.0","memetic":{"generation":2,"score":0.5,"biases":{},"weights":{}}})
        .to_string(),
    )
    .unwrap();
    let after = simplify_creature(&before, 0.0)
        .unwrap()
        .expect("legacy selected splice is not cleanup's score-policy selection");
    // Five feeds × four consumers replaces nine incident edges with twenty:
    // eleven net new edges, deliberately beyond cleanup's nine-edge policy.
    assert_eq!(after.synapses.len(), 5 * 4);
    assert_eq!(after.neurons.len(), 4);
    assert!(!after.neurons.iter().any(|n| n.uuid == "relay"));
    assert_eq!(after.memetic, None);
    assert_eq!(after.semantic_version, before.semantic_version);
    let row = [-1.0, 0.5, 1.0, 2.0, 0.0];
    let expected = compile_creature(&before)
        .unwrap()
        .activate(&row, 4)
        .to_vec();
    let actual = compile_creature(&after).unwrap().activate(&row, 4).to_vec();
    assert_eq!(expected, vec![12.25, 23.5, 34.75, 46.0]);
    assert_eq!(actual, expected);
}
