use super::*;
use crate::magnitude_penalty::MAX_SAFE_MAGNITUDE;

fn neuron(uuid: &str, bias: f64) -> CompensationNeuron<'_> {
    CompensationNeuron {
        uuid: Some(uuid),
        bias,
    }
}

fn edge<'a>(from: &'a str, to: &'a str, weight: f64) -> CompensationSynapse<'a> {
    CompensationSynapse {
        from_uuid: Some(from),
        to_uuid: Some(to),
        weight,
    }
}

fn survivor(delta: f64) -> SurvivorWeightDelta<'static> {
    SurvivorWeightDelta {
        survivor_uuid: "survivor",
        target_uuid: "target",
        delta,
    }
}

#[test]
fn no_remedy_leaves_even_nonfinite_rows_alone() {
    let result = apply_remove_neuron_compensation_rows(
        &[neuron("target", f64::NAN)],
        &[edge("removed", "target", 4.0)],
        "removed",
        3.0,
        &[],
        None,
    );
    assert_eq!(result.mode, CompensationMode::None);
    assert!(result.writes.is_empty());
    assert!(!result.missing_survivor);
}

#[test]
fn constant_precedence_uses_first_rows_and_each_previous_clamped_value() {
    let neurons = [
        neuron("target", MAX_SAFE_MAGNITUDE - 1.0),
        neuron("target", 100.0),
    ];
    let deltas = [
        ConstantBiasDelta {
            target_uuid: "target",
            delta: 10.0,
        },
        ConstantBiasDelta {
            target_uuid: "missing",
            delta: f64::NAN,
        },
        ConstantBiasDelta {
            target_uuid: "target",
            delta: -2.0,
        },
    ];
    let result = apply_remove_neuron_compensation_rows(
        &neurons,
        &[],
        "removed",
        5.0,
        &deltas,
        Some(survivor(7.0)),
    );
    assert_eq!(result.mode, CompensationMode::Constant);
    assert!(!result.missing_survivor);
    assert_eq!(result.writes.len(), 2);
    assert_eq!(
        result.writes[0],
        CompensationWrite {
            kind: CompensationWriteKind::ConstantBias,
            index: 0,
            raw: (MAX_SAFE_MAGNITUDE - 1.0) + 10.0,
            value: MAX_SAFE_MAGNITUDE,
            clamped: true
        }
    );
    assert_eq!(result.writes[1].value, MAX_SAFE_MAGNITUDE - 2.0);
    assert!(!result.writes[1].clamped);
    assert_eq!(neurons[0].bias, MAX_SAFE_MAGNITUDE - 1.0);
}

#[test]
fn nonempty_constant_remedy_wins_even_when_all_targets_are_missing() {
    let result = apply_remove_neuron_compensation_rows(
        &[],
        &[],
        "removed",
        0.0,
        &[ConstantBiasDelta {
            target_uuid: "absent",
            delta: 1.0,
        }],
        Some(survivor(2.0)),
    );
    assert_eq!(result.mode, CompensationMode::Constant);
    assert!(result.writes.is_empty());
    assert!(!result.missing_survivor);
}

#[test]
fn mean_fold_sums_before_multiplying_and_writes_targets_in_encounter_order() {
    let neurons = [
        neuron("target", 0.75),
        neuron("other", -1.0),
        neuron("target", 99.0),
    ];
    let edges = [
        edge("removed", "other", 2.0),
        edge("removed", "target", 1e16),
        edge("removed", "target", 1.0),
        edge("removed", "other", 3.0),
        edge("removed", "target", -1e16),
        edge("survivor", "target", 4.0),
        edge("survivor", "target", 100.0),
    ];
    let result = apply_remove_neuron_compensation_rows(
        &neurons,
        &edges,
        "removed",
        0.1,
        &[],
        Some(survivor(-0.5)),
    );
    assert_eq!(result.mode, CompensationMode::Variance);
    assert_eq!(
        result
            .writes
            .iter()
            .map(|w| (w.index, w.value))
            .collect::<Vec<_>>(),
        vec![(1, -0.5), (0, 0.75), (5, 3.5)]
    );
    // (1e16 + 1 - 1e16) * .1 is zero; summing products instead adds .125.
    assert_eq!(result.writes[0].kind, CompensationWriteKind::MeanBias);
    assert_eq!(result.writes[2].kind, CompensationWriteKind::SurvivorWeight);
    assert!(!result.missing_survivor);
}

#[test]
fn mean_skips_empty_self_missing_and_absent_keys_but_constant_empty_key_is_valid() {
    let neurons = [
        CompensationNeuron {
            uuid: None,
            bias: 33.0,
        },
        neuron("", 2.0),
        neuron("removed", 3.0),
    ];
    let edges = [
        edge("removed", "", 1.0),
        edge("removed", "removed", 2.0),
        edge("removed", "missing", 3.0),
        CompensationSynapse {
            from_uuid: Some("removed"),
            to_uuid: None,
            weight: 4.0,
        },
        edge("unrelated", "", 5.0),
    ];
    let result = apply_remove_neuron_compensation_rows(
        &neurons,
        &edges,
        "removed",
        8.0,
        &[],
        Some(survivor(1.0)),
    );
    assert_eq!(result.mode, CompensationMode::Variance);
    assert!(result.writes.is_empty());
    assert!(result.missing_survivor);
    let constant = apply_remove_neuron_compensation_rows(
        &neurons,
        &edges,
        "removed",
        8.0,
        &[ConstantBiasDelta {
            target_uuid: "",
            delta: 7.0,
        }],
        None,
    );
    assert_eq!(constant.writes[0].index, 1);
    assert_eq!(constant.writes[0].value, 9.0);
}

#[test]
fn nonfinite_mean_skips_bias_but_still_redistributes() {
    for mean in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = apply_remove_neuron_compensation_rows(
            &[neuron("target", 2.0)],
            &[
                edge("removed", "target", 8.0),
                edge("survivor", "target", 3.0),
            ],
            "removed",
            mean,
            &[],
            Some(survivor(4.0)),
        );
        assert_eq!(result.writes.len(), 1);
        assert_eq!(result.writes[0].kind, CompensationWriteKind::SurvivorWeight);
        assert_eq!(result.writes[0].value, 7.0);
    }
}

#[test]
fn only_finite_overflows_clamp_and_nonfinite_arithmetic_survives() {
    for (bias, delta, expected, clamped) in [
        (0.0, -1e20, -MAX_SAFE_MAGNITUDE, true),
        (f64::MAX, f64::MAX, f64::INFINITY, false),
        (f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY, false),
        (f64::INFINITY, f64::NEG_INFINITY, f64::NAN, false),
        (0.0, f64::NAN, f64::NAN, false),
        (-0.0, -0.0, -0.0, false),
    ] {
        let result = apply_remove_neuron_compensation_rows(
            &[neuron("target", bias)],
            &[],
            "removed",
            0.0,
            &[ConstantBiasDelta {
                target_uuid: "target",
                delta,
            }],
            None,
        );
        let write = result.writes[0];
        if expected.is_nan() {
            assert!(write.value.is_nan());
        } else {
            assert_eq!(write.value.to_bits(), expected.to_bits());
        }
        assert_eq!(write.clamped, clamped);
    }
}

#[test]
fn mean_overflow_is_preserved_and_weight_overflow_has_its_own_diagnostic() {
    let result = apply_remove_neuron_compensation_rows(
        &[neuron("target", 0.0)],
        &[
            edge("removed", "target", f64::MAX),
            edge("removed", "target", f64::MAX),
            edge("survivor", "target", 1e20),
        ],
        "removed",
        1.0,
        &[],
        Some(survivor(0.0)),
    );
    assert_eq!(result.writes[0].value, f64::INFINITY);
    assert!(!result.writes[0].clamped);
    assert_eq!(result.writes[1].value, MAX_SAFE_MAGNITUDE);
    assert!(result.writes[1].clamped);
}
