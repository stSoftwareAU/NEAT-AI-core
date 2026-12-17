//! Duplicate-row ingestion refuses a merged weight that overflows to infinity (Issue #1002).

use neat_core::compact_duplicate_synapses::{merge_duplicate_synapses, repair_inward_synapses};
use neat_core::{CleanupError, CreatureExport, compact_creature_json};
use serde_json::{Value, json};

fn fixture(w: f64) -> Value {
    json!({
        "input": 1,
        "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "h-1", "squash": "IDENTITY", "bias": 0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0}
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h-1", "weight": w},
            {"fromUUID": "input-0", "toUUID": "h-1", "weight": w},
            {"fromUUID": "h-1", "toUUID": "output-0", "weight": 1.0}
        ]
    })
}

fn creature(w: f64) -> CreatureExport {
    serde_json::from_value(fixture(w)).unwrap()
}

fn expect_non_finite(error: CleanupError, expected: f64) {
    match error {
        CleanupError::NonFiniteWeight {
            from_uuid,
            to_uuid,
            weight,
        } => {
            assert_eq!(from_uuid, "input-0");
            assert_eq!(to_uuid, "h-1");
            assert_eq!(weight, expected);
        }
        other => panic!("expected NonFiniteWeight, got {other:?}"),
    }
}

#[test]
fn merge_duplicate_synapses_refuses_an_overflowing_sum() {
    // Two weights of f64::MAX / 1.5 sum to 4/3 * f64::MAX, which overflows.
    let error = merge_duplicate_synapses(&creature(f64::MAX / 1.5)).unwrap_err();
    expect_non_finite(error, f64::INFINITY);

    let ok = merge_duplicate_synapses(&creature(0.5)).unwrap();
    assert_eq!(ok.merged, 1);
    assert_eq!(ok.creature.synapses.len(), 2);
    let row = ok
        .creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == "input-0" && s.to_uuid == "h-1")
        .unwrap();
    assert_eq!(row.weight, 1.0);
}

#[test]
fn repair_inward_synapses_refuses_an_overflowing_negative_sum() {
    // Two weights of -f64::MAX / 1.5 sum to -4/3 * f64::MAX, which overflows.
    let error = repair_inward_synapses(&creature(-f64::MAX / 1.5), "h-1", false).unwrap_err();
    expect_non_finite(error, f64::NEG_INFINITY);

    let ok = repair_inward_synapses(&creature(-0.5), "h-1", false).unwrap();
    assert_eq!(ok.rows.merged, 1);
    let row = ok
        .rows
        .creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == "input-0" && s.to_uuid == "h-1")
        .unwrap();
    assert_eq!(row.weight, -1.0);
}

#[test]
fn merge_duplicates_json_mode_answers_cleanup_refused_on_overflow() {
    let request = |w: f64| json!({"mode": "mergeDuplicates", "creature": fixture(w)}).to_string();

    let answer: Value =
        serde_json::from_str(&compact_creature_json(&request(f64::MAX / 1.5))).unwrap();
    assert_eq!(answer["ok"], false);
    assert_eq!(answer["failure"]["reason"], "CLEANUP_REFUSED");
    assert_eq!(answer["failure"]["malformed"], false);
    let message = answer["failure"]["message"].as_str().unwrap();
    assert!(message.contains("Non-finite weight"), "{message}");
    assert!(message.contains("input-0"), "{message}");
    assert!(message.contains("h-1"), "{message}");

    let answer: Value = serde_json::from_str(&compact_creature_json(&request(0.5))).unwrap();
    assert_eq!(answer["ok"], true);
    assert_eq!(answer["merged"], 1);
}
