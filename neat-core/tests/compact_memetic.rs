//! Memetic data is observable at the complete JSON boundary.
use neat_core::compact_tags::CompactionTags;
use neat_core::{CreatureExport, cleanup_creature, compact_creature_json, finalise_exact_zero};
use serde_json::{Value, json};

fn fixture() -> Value {
    json!({"input":2,"output":1,"forwardOnly":true,
        "neurons":[
            {"uuid":"hidden","id":7,"type":"hidden","bias":0.1,"squash":"TANH"},
            {"uuid":"output-0","id":-1,"type":"output","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"hidden","weight":1.0},
            {"fromUUID":"input-1","toUUID":"hidden","weight":0.0},
            {"fromUUID":"hidden","toUUID":"output-0","weight":1.0}],
        "memetic":{"biases":{"hidden":0.25},"weights":[
            {"fromUUID":"input-0","toUUID":"hidden","weight":0.5},
            {"fromUUID":"input-1","toUUID":"hidden","weight":0.75}],
            "generation":3,"ancestry":[{"weights":[{"fromUUID":"old","toUUID":"gone","weight":2.0}],"generation":1}]}}
    )
}
fn call(creature: &Value, mode: &str) -> Value {
    serde_json::from_str(&compact_creature_json(
        &json!({"mode":mode,"creature":creature}).to_string(),
    ))
    .unwrap()
}

#[test]
fn exact_zero_prunes_current_rows_but_preserves_history_and_surviving_values() {
    let original = fixture();
    let answer = call(&original, "exactZero");
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed");
    assert_eq!(
        answer["creature"]["synapses"],
        json!([original["synapses"][0], original["synapses"][2]])
    );
    assert_eq!(
        answer["creature"]["memetic"],
        json!({
        "biases":{"hidden":0.25},"weights":[original["memetic"]["weights"][0]],
        "generation":3,"ancestry":original["memetic"]["ancestry"]})
    );
    assert_eq!(answer["steps"][0]["rule"], "zeroWeightPrune");
    assert_eq!(answer["steps"].as_array().unwrap().len(), 1);
}

#[test]
fn no_op_keeps_the_original_memetic_record_in_both_variants_and_exact_zero() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1.0);
    for mode in ["exactZero", "variants"] {
        let answer = call(&original, mode);
        assert_eq!(answer["ok"], true, "{answer}");
        let reports = if mode == "variants" {
            vec![&answer["safe"], &answer["aggressive"]]
        } else {
            vec![&answer]
        };
        for report in reports {
            assert_eq!(report["outcome"], "noOp", "{report}");
            assert_eq!(report["creature"]["memetic"], original["memetic"]);
            assert_eq!(report["creature"]["synapses"], original["synapses"]);
            assert_eq!(report["steps"], json!([]));
        }
    }
}

#[test]
fn stale_memetic_references_alone_are_a_cleanup_change() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1.0);
    original["memetic"]["biases"]["gone"] = json!(9.0);
    original["memetic"]["weights"]
        .as_array_mut()
        .unwrap()
        .push(json!({"fromUUID":"input-0","toUUID":"gone","weight":8.0}));
    for mode in ["exactZero", "postPrune"] {
        let answer = call(&original, mode);
        assert_eq!(answer["outcome"], "changed", "{answer}");
        assert_eq!(answer["steps"][0]["rule"], "cleanup");
        assert_eq!(
            answer["creature"]["memetic"]["biases"],
            json!({"hidden":0.25})
        );
        assert_eq!(
            answer["creature"]["memetic"]["weights"],
            json!(fixture()["memetic"]["weights"])
        );
        assert_eq!(
            answer["creature"]["memetic"]["ancestry"],
            original["memetic"]["ancestry"]
        );
    }
    let answer = call(&original, "variants");
    for report in [&answer["safe"], &answer["aggressive"]] {
        assert_eq!(report["outcome"], "changed", "{report}");
        assert!(report["creature"].get("memetic").is_none());
    }
}

#[test]
fn exact_zero_reports_the_pruning_of_an_empty_id_keyed_weight_group() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1.0);
    original["memetic"]["weights"] = json!({"7":[],"99":[]});
    let creature: CreatureExport = serde_json::from_value(original.clone()).unwrap();
    let result = finalise_exact_zero(&creature, &[], &mut CompactionTags::default()).unwrap();
    assert!(result.changed);
    assert_eq!(result.steps.len(), 1);
    assert_eq!(result.steps[0].rule, neat_core::CompactRule::Cleanup);
    assert_eq!(result.creature.neurons, creature.neurons);
    assert_eq!(result.creature.synapses, creature.synapses);
    original["memetic"]["weights"] = json!({"7":[]});
    assert_eq!(serde_json::to_value(result.creature).unwrap(), original);
}

#[test]
fn exact_zero_keeps_native_nan_weight_rows_and_their_cleanup_change() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1.0);
    let mut creature: CreatureExport = serde_json::from_value(original.clone()).unwrap();
    let neat_core::MemeticWeights::Rows(rows) = &mut creature.memetic.as_mut().unwrap().weights
    else {
        panic!("fixture uses UUID-keyed rows");
    };
    rows[0].weight = Some(f64::NAN);
    let result = finalise_exact_zero(&creature, &[], &mut CompactionTags::default()).unwrap();
    assert!(result.changed);
    assert_eq!(result.steps.len(), 1);
    assert_eq!(result.steps[0].rule, neat_core::CompactRule::Cleanup);
    let mut result = result.creature;
    let row = &mut result.memetic.as_mut().unwrap().weights;
    let neat_core::MemeticWeights::Rows(rows) = row else {
        panic!("UUID-keyed form must survive");
    };
    assert!(rows[0].weight.unwrap().is_nan());
    // Restore the NaN solely to compare every other observable field exactly.
    rows[0].weight = Some(0.5);
    assert_eq!(serde_json::to_value(result).unwrap(), original);
}

#[test]
fn narrowing_a_zero_prune_preserves_its_original_memetic_pruning() {
    let mut original = fixture();
    original["synapses"][0]["weight"] = json!(0.0);
    original["synapses"][0]["frozen"] = json!(true);
    let answer = call(&original, "exactZero");
    assert_eq!(answer["outcome"], "changed", "{answer}");
    assert_eq!(
        answer["creature"]["synapses"],
        json!([original["synapses"][0], original["synapses"][2]])
    );
    // Pruning precedes frozen restoration: restoring the edge does not restore its row.
    assert_eq!(answer["creature"]["memetic"]["weights"], json!([]));
    assert_eq!(
        answer["creature"]["memetic"]["ancestry"],
        original["memetic"]["ancestry"]
    );
}

#[test]
fn cleanup_prunes_id_keyed_rows_and_keeps_opaque_ancestry() {
    let mut original = fixture();
    original["memetic"]["biases"] = json!({"7":0.25,"99":1.5});
    original["memetic"]["weights"] =
        json!({"7":[{"toId":-1,"weight":0.125},{"toId":99,"weight":0.75}]});
    let creature: CreatureExport = serde_json::from_value(original.clone()).unwrap();
    let cleaned = cleanup_creature(&creature).unwrap();
    assert!(cleaned.changed);
    let memetic = serde_json::to_value(cleaned.creature.memetic.unwrap()).unwrap();
    assert_eq!(
        memetic,
        json!({"biases":{"7":0.25},"weights":{"7":[{"toId":-1,"weight":0.125}]},"generation":3,"ancestry":original["memetic"]["ancestry"]})
    );
}

#[test]
fn omitted_no_op_creatures_are_opt_in_and_changed_reports_still_carry_candidates() {
    for mode in ["exactZero", "variants", "safe", "postPrune"] {
        for weight in [0.0, 1.0] {
            let mut creature = fixture();
            creature["synapses"][1]["weight"] = json!(weight);
            let ordinary = call(&creature, mode);
            let compact: Value = serde_json::from_str(&compact_creature_json(
                &json!({
                    "mode":mode,"creature":creature,"omitNoOpCreature":true
                })
                .to_string(),
            ))
            .unwrap();
            assert_eq!(compact["ok"], true, "{compact}");
            let mut expected = ordinary;
            if mode == "variants" {
                for name in ["safe", "aggressive"] {
                    if expected[name]["outcome"] == "noOp" {
                        expected[name].as_object_mut().unwrap().remove("creature");
                    }
                }
            } else if expected["outcome"] == "noOp" {
                expected.as_object_mut().unwrap().remove("creature");
            }
            assert_eq!(compact, expected, "{mode}, weight {weight}");
        }
    }
}

#[test]
fn variants_keep_safe_history_when_only_the_aggressive_candidate_changes() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1e-6);
    let answer = call(&original, "variants");
    assert_eq!(answer["safe"]["outcome"], "noOp", "{answer}");
    assert_eq!(answer["safe"]["creature"]["memetic"], original["memetic"]);
    assert_eq!(answer["aggressive"]["outcome"], "changed");
    assert!(answer["aggressive"]["creature"].get("memetic").is_none());
    assert_eq!(
        answer["aggressive"]["creature"]["synapses"],
        json!([original["synapses"][0], original["synapses"][2]])
    );
    let compact: Value = serde_json::from_str(&compact_creature_json(
        &json!({
            "mode":"variants", "creature":original, "omitNoOpCreature":true
        })
        .to_string(),
    ))
    .unwrap();
    let mut expected = answer;
    expected["safe"].as_object_mut().unwrap().remove("creature");
    assert_eq!(
        compact, expected,
        "each nested report applies omission independently"
    );
}

#[test]
fn opaque_metadata_is_preserved_with_escaped_keys_and_arbitrary_json_values() {
    let request = r#"{"mode":"exactZero","creature":{"input":1,"output":1,"forwardOnly":true,
        "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0}],
        "m\u0065metic":{"weights":{},"biases":{},"unknown":[null,true,{"text":"a\"b","value":1.2345678901234567}],
            "generation":1,"generation":2}}}"#;
    let expected: Value = serde_json::from_str(request).unwrap();
    let answer: Value = serde_json::from_str(&compact_creature_json(request)).unwrap();
    assert_eq!(answer["outcome"], "noOp", "{answer}");
    assert_eq!(
        answer["creature"]["memetic"],
        expected["creature"]["memetic"]
    );
}

#[test]
fn malformed_records_and_non_boolean_omission_are_refused() {
    let mut good = fixture();
    good["synapses"][1]["weight"] = json!(1.0);
    assert_eq!(call(&good, "exactZero")["outcome"], "noOp");
    let mut bad = good.clone();
    bad["memetic"]["weights"] = json!("not weights");
    let answer = call(&bad, "exactZero");
    assert_eq!(answer["failure"]["reason"], "MALFORMED_REQUEST");
    assert!(
        answer["failure"]["message"]
            .as_str()
            .unwrap()
            .contains("memetic weights as an array")
    );
    let answer: Value = serde_json::from_str(&compact_creature_json(
        &json!({
            "mode":"exactZero","creature":good,"omitNoOpCreature":"yes"
        })
        .to_string(),
    ))
    .unwrap();
    assert_eq!(answer["failure"]["reason"], "MALFORMED_REQUEST");
    assert!(
        answer["failure"]["message"]
            .as_str()
            .unwrap()
            .contains("expected a boolean")
    );
}

#[test]
fn a_live_malformed_memetic_row_is_still_refused_at_cleanup() {
    let mut original = fixture();
    original["synapses"][1]["weight"] = json!(1.0);
    for mode in ["exactZero", "postPrune", "variants"] {
        assert_eq!(call(&original, mode)["ok"], true);
        let mut malformed = original.clone();
        malformed["memetic"]["weights"][0]
            .as_object_mut()
            .unwrap()
            .remove("weight");
        let answer = call(&malformed, mode);
        assert_eq!(answer["failure"]["reason"], "CLEANUP_REFUSED", "{answer}");
        assert!(
            answer["failure"]["message"]
                .as_str()
                .unwrap()
                .contains("Memetic from id input-0 to id hidden has invalid weight at index 0.")
        );
    }
}

#[test]
fn opaque_history_still_refuses_numbers_outside_the_json_value_range() {
    for mode in ["exactZero", "variants"] {
        let request = json!({"mode":mode, "creature":fixture()}).to_string();
        for (bad_value, good_value) in [("1e400", "1e308"), ("-1e400", "-1e308")] {
            for nested in [false, true] {
                let replace = |value: &str| {
                    let value = if nested {
                        format!(r#"[{{"weight":{value}}}]"#)
                    } else {
                        value.to_string()
                    };
                    request.replace("\"generation\":3", &format!("\"generation\":{value}"))
                };
                let answer: Value =
                    serde_json::from_str(&compact_creature_json(&replace(bad_value))).unwrap();
                assert_eq!(answer["failure"]["reason"], "MALFORMED_REQUEST", "{answer}");
                assert!(
                    answer["failure"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("number out of range")
                );
                let control: Value =
                    serde_json::from_str(&compact_creature_json(&replace(good_value))).unwrap();
                let report = if mode == "variants" {
                    &control["safe"]
                } else {
                    &control
                };
                assert_eq!(report["outcome"], "changed", "{control}");
            }
        }
    }
}

#[test]
fn opaque_history_keeps_string_validation_and_the_request_depth_limit() {
    let request = json!({"mode":"exactZero", "creature":fixture()}).to_string();
    for (value, cause, allowed) in [
        (
            r#""\ud800""#.to_string(),
            "unexpected end of hex escape",
            r#""\ud800\udc00""#.to_string(),
        ),
        (
            format!("{}0{}", "[".repeat(125), "]".repeat(125)),
            "recursion limit exceeded",
            format!("{}0{}", "[".repeat(124), "]".repeat(124)),
        ),
    ] {
        let bad = request.replace("\"generation\":3", &format!("\"generation\":{value}"));
        let answer: Value = serde_json::from_str(&compact_creature_json(&bad)).unwrap();
        assert_eq!(answer["failure"]["reason"], "MALFORMED_REQUEST", "{answer}");
        assert!(
            answer["failure"]["message"]
                .as_str()
                .unwrap()
                .contains(cause),
            "{answer}"
        );
        let good = request.replace("\"generation\":3", &format!("\"generation\":{allowed}"));
        let answer: Value = serde_json::from_str(&compact_creature_json(&good)).unwrap();
        assert_eq!(answer["outcome"], "changed", "{answer}");
    }
}

/// The echoed `creature` of each report, as the exact response bytes.
fn echoed_creatures(request: &Value) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Report {
        creature: Option<Box<serde_json::value::RawValue>>,
    }
    #[derive(serde::Deserialize)]
    struct Answer {
        creature: Option<Box<serde_json::value::RawValue>>,
        safe: Option<Report>,
        aggressive: Option<Report>,
    }
    let text = compact_creature_json(&request.to_string());
    let answer: Answer = serde_json::from_str(&text).unwrap();
    let raw = [
        answer.creature,
        answer.safe.and_then(|r| r.creature),
        answer.aggressive.and_then(|r| r.creature),
    ];
    raw.into_iter()
        .flatten()
        .map(|r| r.get().to_string())
        .collect()
}

fn rich_rows_fixture() -> Value {
    let mut creature = fixture();
    creature["memetic"] = json!({
        "biases":{"output-0":-0.0,"hidden":2.6645352591003757e-15},
        "weights":[
            {"fromUUID":"input-0","toUUID":"hidden","weight":-0.0},
            {"fromUUID":"hidden","toUUID":"output-0","weight":1.0},
            {"fromUUID":"input-1","toUUID":"hidden","weight":1e-7}],
        "generation":3,
        "ancestry":[{"id":"\u{e9}t\u{e9}","scale":1.5e-3,"parents":[[],{}],"note":null}],
        "zz":{"b":[1,2,{"c":"\u{e9}"}],"a":true}});
    creature
}

fn rich_by_id_fixture() -> Value {
    let mut creature = rich_rows_fixture();
    creature["memetic"]["weights"] =
        json!({"7":[{"toId":-1,"weight":0.5},{"toId":-1,"weight":-0.0}]});
    creature["memetic"]["biases"] = json!({"7":0.25,"-1":1e-7});
    creature
}

/// Exact response bytes of the echoed creature (keys sorted, as the response writes them).
fn expected_bytes(memetic: Option<&str>, synapses: &str) -> String {
    let record = memetic.map_or(String::new(), |m| format!(r#""memetic":{m},"#));
    format!(
        r#"{{"forwardOnly":true,"input":2,{record}"neurons":[{{"bias":0.1,"id":7,"squash":"TANH","type":"hidden","uuid":"hidden"}},{{"bias":0.0,"id":-1,"squash":"IDENTITY","type":"output","uuid":"output-0"}}],"output":1,"synapses":[{synapses}]}}"#
    )
}

#[test]
fn echoed_memetic_records_keep_their_exact_bytes() {
    const EXTRAS: &str = r#""ancestry":[{"id":"été","note":null,"parents":[[],{}],"scale":0.0015}],"generation":3,"zz":{"a":true,"b":[1,2,{"c":"é"}]}}"#;
    const BIASES: &str =
        r#"{"biases":{"hidden":2.6645352591003757e-15,"output-0":-0.0},"weights":["#;
    const ROW_A: &str = r#"{"fromUUID":"input-0","toUUID":"hidden","weight":-0.0},{"fromUUID":"hidden","toUUID":"output-0","weight":1.0}"#;
    const ROW_B: &str = r#",{"fromUUID":"input-1","toUUID":"hidden","weight":1e-7}"#;
    let rows_full = format!("{BIASES}{ROW_A}{ROW_B}],{EXTRAS}");
    let rows_pruned = format!("{BIASES}{ROW_A}],{EXTRAS}");
    let by_id = format!(
        r#"{{"biases":{{"-1":1e-7,"7":0.25}},"weights":{{"7":[{{"toId":-1,"weight":0.5}},{{"toId":-1,"weight":-0.0}}]}},{EXTRAS}"#
    );
    const A: &str = r#"{"fromUUID":"input-0","toUUID":"hidden","weight":1.0}"#;
    const C: &str = r#"{"fromUUID":"hidden","toUUID":"output-0","weight":1.0}"#;
    let ones = format!(r#"{A},{{"fromUUID":"input-1","toUUID":"hidden","weight":1.0}},{C}"#);
    let tiny = format!(r#"{A},{{"fromUUID":"input-1","toUUID":"hidden","weight":1e-6}},{C}"#);
    let pruned = format!("{A},{C}");
    let both = |m: &str, s: &str| vec![expected_bytes(Some(m), s), expected_bytes(Some(m), s)];
    let dropped = || vec![expected_bytes(None, &pruned), expected_bytes(None, &pruned)];
    let mixed = |m: &str| {
        vec![
            expected_bytes(Some(m), &tiny),
            expected_bytes(None, &pruned),
        ]
    };
    let rows = rich_rows_fixture();
    let ids = rich_by_id_fixture();
    // (record, weight, mode, expected echoed creatures in response order)
    let cases: Vec<(&Value, f64, &str, Vec<String>)> = vec![
        (
            &rows,
            1.0,
            "exactZero",
            vec![expected_bytes(Some(&rows_full), &ones)],
        ),
        (&rows, 1.0, "variants", both(&rows_full, &ones)),
        (
            &rows,
            0.0,
            "exactZero",
            vec![expected_bytes(Some(&rows_pruned), &pruned)],
        ),
        (&rows, 0.0, "variants", dropped()),
        (
            &rows,
            1e-6,
            "exactZero",
            vec![expected_bytes(Some(&rows_full), &tiny)],
        ),
        (&rows, 1e-6, "variants", mixed(&rows_full)),
        (
            &ids,
            1.0,
            "exactZero",
            vec![expected_bytes(Some(&by_id), &ones)],
        ),
        (&ids, 1.0, "variants", both(&by_id, &ones)),
        (
            &ids,
            0.0,
            "exactZero",
            vec![expected_bytes(Some(&by_id), &pruned)],
        ),
        (&ids, 0.0, "variants", dropped()),
        (
            &ids,
            1e-6,
            "exactZero",
            vec![expected_bytes(Some(&by_id), &tiny)],
        ),
        (&ids, 1e-6, "variants", mixed(&by_id)),
    ];
    for (base, weight, mode, expected) in cases {
        let mut creature = base.clone();
        creature["synapses"][1]["weight"] = json!(weight);
        let got = echoed_creatures(&json!({"mode":mode,"creature":creature}));
        assert_eq!(got, expected, "{mode}, weight {weight}");
    }
}
