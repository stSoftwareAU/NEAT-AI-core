//! Original MAXIMUM variant inputs after the deliberate zero-edge guard (#823).
//! These are native/JSON boundary regressions, not a caller-side selector port.
use neat_core::{
    CompactMode, CompactOptions, CompactOutcome, CompactRule, CreatureExport, compact_creature,
    compact_creature_json, compile_creature,
};
use serde_json::{Value, json};

fn capture(name: &str) -> Value {
    let records: Vec<Value> =
        serde_json::from_str(include_str!("golden/compact_legacy_variants.json")).unwrap();
    records.into_iter().find(|r| r["name"] == name).unwrap()
}

fn output(creature: &CreatureExport, inputs: &[f32]) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(inputs, creature.output)[0]
}

fn preserves_original_maximum(name: &str) {
    let record = capture(name);
    let input: CreatureExport = serde_json::from_value(record["before"].clone()).unwrap();
    let threshold = record["threshold"].as_f64().unwrap();
    // MAXIMUM(-2, 0[, -1e-6]) is exactly 0. Removing the zero term
    // changes the answer. This probe is additional to the original tests,
    // which asserted candidate existence/UUIDs and assigned, not measured, scores.
    let inputs = vec![-1.0; input.input];
    assert_eq!(output(&input, &inputs), 0.0, "independent MAXIMUM oracle");
    let legacy_safe: CreatureExport =
        serde_json::from_value(record["safe"]["graph"].clone()).unwrap();
    let legacy_aggressive: CreatureExport =
        serde_json::from_value(record["aggressive"]["graph"].clone()).unwrap();
    let safe_expected = if name == "aggressive_variants" {
        -1e-6_f32
    } else {
        -2.0
    };
    assert_eq!(output(&legacy_safe, &inputs), safe_expected);
    assert_eq!(output(&legacy_aggressive, &inputs), -2.0);

    for (mode, wire_mode) in [
        (CompactMode::Safe, "safe"),
        (
            CompactMode::Aggressive {
                weight_threshold: threshold,
                frozen_synapses: vec![],
            },
            "aggressive",
        ),
    ] {
        let report = compact_creature(
            &input,
            &CompactOptions {
                mode,
                feedback_loop: false,
            },
        )
        .unwrap();
        let mut request = json!({"creature": input, "mode": wire_mode, "feedbackLoop": false});
        if wire_mode == "aggressive" {
            request["weightThreshold"] = json!(threshold);
        }
        let answer: Value =
            serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
        assert_eq!(answer["ok"], true, "{name}/{wire_mode}: {answer}");
        let restored: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
        // Issue #895: exact zeros are never speculative candidates, so the
        // zero term survives in both modes. Only the tiny edge (when present)
        // is pruned in aggressive mode, and MAXIMUM(-2, 0) is still 0.
        let tiny_pruned = wire_mode == "aggressive" && name == "aggressive_variants";
        assert!(
            restored.synapses.iter().any(|s| s.weight == 0.0),
            "{name}/{wire_mode}: zero term kept"
        );
        if tiny_pruned {
            assert_eq!(report.outcome, CompactOutcome::Changed, "{name}");
            assert!(
                report
                    .steps
                    .iter()
                    .any(|step| step.rule == CompactRule::AggressivePrune),
                "{name}"
            );
            assert_eq!(report.creature.synapses.len(), input.synapses.len() - 1);
            assert_eq!(output(&report.creature, &inputs), 0.0, "{name}");
            assert_eq!(answer["outcome"], "changed");
            assert_eq!(restored, report.creature);
        } else {
            assert_eq!(report.outcome, CompactOutcome::NoOp, "{name}/{wire_mode}");
            assert!(report.steps.is_empty(), "{name}/{wire_mode}");
            assert_eq!(report.creature, input, "{name}/{wire_mode}");
            assert_eq!(output(&report.creature, &inputs), 0.0);
            assert_eq!(answer["outcome"], "noOp");
            assert_eq!(answer["steps"], json!([]));
            assert_eq!(restored, input);
            assert_eq!(output(&restored, &inputs), 0.0);
        }
    }
}

#[test]
fn original_tiny_maximum_variants_keep_the_zero_term_and_aggressive_prunes_only_the_tiny_edge() {
    preserves_original_maximum("aggressive_variants");
}

#[test]
fn original_no_tiny_maximum_variants_keep_the_zero_term_and_offer_no_native_change() {
    preserves_original_maximum("aggressive_equal");
}
