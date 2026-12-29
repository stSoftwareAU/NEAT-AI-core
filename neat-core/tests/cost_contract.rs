//! The cost contract (NEAT-AI#4487): every built-in cost scores a record,
//! finalises a dataset, describes its task and stops a run as NEAT-AI's
//! TypeScript did. `golden/cost_contract.md` says how it was recorded.

use neat_core::cost::{
    CostError, CostKind, cost_facts_json, cost_record_error, finalise_mean, is_better_champion,
    output_squash_for_cost, should_stop_early,
};
use neat_core::loss::{
    cross_entropy_record, cross_entropy_sum_batch_packed, hinge_record, hinge_sum_batch_packed,
    mae_record, mae_sum_batch_packed, mape_record, mape_sum_batch_packed, mse_record,
    mse_sum_batch_packed, msle_record, msle_sum_batch_packed,
};
use neat_core::{CompiledNetwork, NeuronData, SynapseData};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!("golden/cost_contract.json")).unwrap()
}

fn rows<'a>(golden: &'a Value, key: &str) -> &'a Vec<Value> {
    golden[key].as_array().unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|number| number.as_f64().unwrap())
        .collect()
}

fn narrow(value: &Value) -> Vec<f32> {
    numbers(value).into_iter().map(|n| n as f32).collect()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let allowed = tolerance * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= allowed,
        "{what}: {actual} is not {expected}"
    );
}

#[test]
fn every_cost_scores_a_record_as_the_typescript_did() {
    let golden = golden();
    let mut refused = 0;
    for (index, record) in rows(&golden, "records").iter().enumerate() {
        let (targets, outputs) = (narrow(&record["targets"]), narrow(&record["outputs"]));
        for (cost, recorded) in rows(&golden, "costs").iter().zip(rows(record, "errors")) {
            let name = cost.as_str().unwrap();
            let what = format!("record {index}, {name}");
            let answer = cost_record_error(name, &targets, &outputs);
            if let Some(expected) = recorded.as_f64() {
                let tolerance = match name {
                    "MSE" | "RMSE" | "MAE" => 2e-7,
                    _ => 1e-12,
                };
                assert_close(answer.unwrap(), expected, tolerance, &what);
                continue;
            }
            refused += 1;
            // Several outputs can be outside. The TypeScript named the last.
            let error = answer.unwrap_err();
            let CostError::NotAProbability { index, output } = error else {
                panic!("{what}: {error}");
            };
            assert_eq!(outputs[index], output, "{what}");
            assert!(!(0.0..=1.0).contains(&output), "{what}");
            assert!(index as u64 <= recorded["outside"].as_u64().unwrap());
        }
    }
    assert_eq!(refused, 16);
}

#[test]
fn every_name_means_what_it_did_in_the_typescript() {
    let golden = golden();
    let counts = numbers(&golden["outputCounts"]);
    let errors = numbers(&golden["stopErrors"]);
    let targets = numbers(&golden["stopTargets"]);
    for row in rows(&golden, "contract") {
        let name = row["name"].as_str().unwrap();

        let facts: Value = serde_json::from_str(&cost_facts_json(name)).unwrap();
        for field in [
            "costName",
            "topology",
            "range",
            "outputSquashFamily",
            "discovery",
            "rootOfMean",
        ] {
            assert_eq!(facts[field], row[field], "{name}: {field}");
        }
        assert_eq!(
            facts["acceptsOutputWeights"],
            json!(["MSE", "RMSE"].contains(&name)),
            "{name}"
        );

        assert_eq!(
            finalise_mean(name, 12.5, 5.0),
            row["finalised"].as_f64().unwrap()
        );

        let squashes: Vec<_> = counts
            .iter()
            .map(|count| output_squash_for_cost(name, *count))
            .collect();
        assert_eq!(json!(squashes), row["outputSquash"], "{name}");

        let stops: Vec<String> = targets
            .iter()
            .map(|target| {
                errors
                    .iter()
                    .map(|error| match should_stop_early(*error, *target, name) {
                        true => 'Y',
                        false => 'n',
                    })
                    .collect()
            })
            .collect();
        assert_eq!(json!(stops), row["stops"], "{name}");
    }
}

#[test]
fn the_names_are_the_ones_recorded_and_match_exactly() {
    let names: Vec<_> = CostKind::ALL.iter().map(|kind| kind.name()).collect();
    assert_eq!(json!(names), golden()["costs"]);
    for kind in CostKind::ALL {
        assert_eq!(CostKind::from_name(kind.name()), Some(kind));
        assert_eq!(kind.to_string(), kind.name());
    }
    for name in ["mse", " MSE", "", "BINARY_CROSS_ENTROPY", "OTHER"] {
        assert_eq!(CostKind::from_name(name), None, "{name:?}");
    }
}

#[test]
fn a_callers_own_cost_is_never_named_or_scored() {
    let facts = cost_facts_json("ACME secret margin");
    assert!(!facts.contains("ACME"), "{facts}");
    let error = cost_record_error("ACME secret margin", &[1.0], &[1.0]).unwrap_err();
    assert_eq!(error, CostError::UnknownCost);
    assert!(!error.to_string().contains("ACME"), "{error}");
}

#[test]
fn a_record_without_one_target_per_output_is_refused() {
    for kind in CostKind::ALL {
        for (targets, outputs) in [(&[0.5][..], &[0.5, 0.5][..]), (&[0.5, 0.5], &[0.5])] {
            let error = kind.record_error(targets, outputs).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!(
                    "{} target(s) given for {} output(s)",
                    targets.len(),
                    outputs.len()
                )
            );
        }
    }
}

#[test]
fn cross_entropy_names_the_output_that_is_not_a_probability() {
    let refuse = |outputs: &[f32]| {
        CostKind::CrossEntropy
            .record_error(&[1.0, 0.0], outputs)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        refuse(&[0.5, 1.5]),
        "CROSS_ENTROPY: output[1] = 1.5 is outside [0,1]"
    );
    assert_eq!(
        refuse(&[-0.25, 0.5]),
        "CROSS_ENTROPY: output[0] = -0.25 is outside [0,1]"
    );
}

/// A damaged record must not pass for a good one.
#[test]
fn a_nan_target_or_output_never_scores_as_a_number() {
    for kind in CostKind::ALL {
        for (target, output) in [(f32::NAN, 0.5), (0.5, f32::NAN)] {
            let error = kind.record_error(&[target, 0.5], &[output, 0.5]).unwrap();
            assert!(error.is_nan(), "{kind}: ({target}, {output}) gave {error}");
        }
    }
}

/// Early stop and the champion never read NaN as success.
#[test]
fn a_nan_error_or_score_is_never_a_success() {
    for name in ["MSE", "CROSS_ENTROPY", "HINGE", "my-cost"] {
        assert!(!should_stop_early(f64::NAN, 1.0, name), "{name}");
        assert!(!should_stop_early(0.0, f64::NAN, name), "{name}");
    }
    assert!(!is_better_champion(f64::NAN, -1.0));
    assert!(!is_better_champion(f64::NAN, f64::NAN));
    assert!(is_better_champion(-1.0, f64::NAN));
}

#[test]
fn a_champion_needs_a_strictly_higher_score() {
    assert!(is_better_champion(-1.0, -2.0));
    assert!(!is_better_champion(-2.0, -1.0));
    assert!(!is_better_champion(-1.0, -1.0));
    assert!(is_better_champion(-1.0, f64::NEG_INFINITY));
}

#[test]
fn a_number_of_outputs_that_is_not_a_count_gets_no_squash() {
    for count in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -3.0, 0.0] {
        for name in ["CROSS_ENTROPY", "BINARY_CROSS_ENTROPY", "HINGE"] {
            assert_eq!(output_squash_for_cost(name, count), None, "{name}: {count}");
        }
    }
}

/// `inputs` neurons that each repeat one input, so a record's outputs are its
/// inputs.
fn pass_through(inputs: usize) -> CompiledNetwork {
    let neurons = (0..inputs)
        .map(|index| NeuronData {
            bias: 0.0,
            start_synapse: index as u32,
            num_synapses: 1,
            squash_type: 0,
            is_constant: false,
        })
        .collect();
    let synapses = (0..inputs)
        .map(|index| SynapseData {
            weight: 1.0,
            from_index: index as u16,
            synapse_type: 0,
        })
        .collect();
    CompiledNetwork::from_parts(inputs, neurons, synapses).unwrap()
}

/// A dataset scored in one call is the sum of its records scored one at a time.
#[test]
fn a_batch_adds_up_what_each_record_costs() {
    type Batch = fn(&mut CompiledNetwork, &[f32], usize, usize, bool) -> f64;
    type Record = fn(&[f32], &[f32]) -> f64;
    let losses: [(&str, Batch, Record); 6] = [
        ("MSE", mse_sum_batch_packed, mse_record),
        ("MAE", mae_sum_batch_packed, mae_record),
        ("MAPE", mape_sum_batch_packed, mape_record),
        ("MSLE", msle_sum_batch_packed, msle_record),
        ("HINGE", hinge_sum_batch_packed, hinge_record),
        (
            "CROSS_ENTROPY",
            cross_entropy_sum_batch_packed,
            cross_entropy_record,
        ),
    ];
    let records: [([f32; 2], [f32; 2]); 3] = [
        ([0.25, 0.75], [0.0, 1.0]),
        ([0.5, 0.125], [0.5, 0.0]),
        ([0.0, 0.0], [0.0, 0.0]),
    ];
    let packed: Vec<f32> = records
        .iter()
        .flat_map(|(outputs, targets)| [outputs[0], outputs[1], targets[0], targets[1]])
        .collect();
    for (name, batch, record) in losses {
        let one_at_a_time: f64 = records
            .iter()
            .map(|(outputs, targets)| record(targets, outputs))
            .sum();
        let together = batch(&mut pass_through(2), &packed, 2, 2, true);
        assert_close(together, one_at_a_time, 1e-12, name);
    }
}

/// Only the divisor is floored: a perfect answer to a target of zero is free.
#[test]
fn mape_charges_nothing_for_a_perfect_answer() {
    assert_eq!(mape_record(&[0.0, 5.0], &[0.0, 5.0]), 0.0);
    assert_eq!(
        mape_sum_batch_packed(&mut pass_through(1), &[0.0, 0.0], 1, 1, true),
        0.0
    );
}

/// Worked out by hand, so a wrong recording cannot hide a wrong cost.
#[test]
fn every_cost_gives_the_answer_worked_out_by_hand() {
    type Row = (CostKind, &'static [f32], &'static [f32], f64);
    use CostKind::{CrossEntropy, Hinge, Mae, Mape, Mse, Msle, Rmse};
    let worked: [Row; 19] = [
        (Mse, &[1.0, 2.0, 3.0], &[0.5, 2.5, 3.5], 0.25),
        (Mse, &[5.0], &[3.0], 4.0),
        (Rmse, &[1.0, 2.0, 3.0], &[0.5, 2.5, 3.5], 0.5),
        (Rmse, &[5.0], &[3.0], 2.0),
        (Mae, &[1.0, 2.0, 3.0], &[0.5, 2.5, 3.5], 0.5),
        (Mae, &[5.0], &[3.0], 2.0),
        (Mae, &[-1.0, -2.0], &[1.0, 2.0], 3.0),
        (Mape, &[1.0, 2.0, 3.0], &[0.9, 2.1, 2.85], 0.2 / 3.0),
        // The same share of a small and a large target costs the same.
        (Mape, &[10.0], &[9.0], 0.1),
        (Mape, &[1000.0], &[900.0], 0.1),
        (
            Msle,
            &[1.0, 1.0],
            &[2.0, 2.0],
            -2.0 * std::f64::consts::LN_2,
        ),
        (Msle, &[10.0], &[1.0], std::f64::consts::LN_10),
        (Msle, &[0.001], &[0.001], 0.0),
        (Hinge, &[1.0, -1.0], &[0.5, -0.3], 1.2),
        (Hinge, &[1.0], &[0.0], 1.0),
        (Hinge, &[1.0], &[-1.0], 2.0),
        // Past the margin there is nothing left to charge, and nothing to pay
        // back.
        (Hinge, &[1.0, -1.0, 1.0], &[100.0, -100.0, 50.0], 0.0),
        (CrossEntropy, &[1.0], &[0.5], std::f64::consts::LN_2),
        (
            CrossEntropy,
            &[1.0, 0.0],
            &[0.25, 0.25],
            (4.0f64 * 4.0 / 3.0).ln() / 2.0,
        ),
    ];
    for (kind, targets, outputs, expected) in worked {
        let actual = kind.record_error(targets, outputs).unwrap();
        assert_close(actual, expected, 1e-6, &format!("{kind} {targets:?}"));
    }
}

/// Cross entropy charges for being unsure, and far more for being sure and
/// wrong.
#[test]
fn cross_entropy_rises_with_the_mistake() {
    let cost = |targets: &[f32], outputs: &[f32]| {
        CostKind::CrossEntropy
            .record_error(targets, outputs)
            .unwrap()
    };
    let sure = cost(&[1.0, 0.0, 1.0], &[0.99, 0.01, 0.99]);
    assert!(sure > 0.0 && sure < 0.1, "{sure}");
    assert!(cost(&[1.0, 0.0], &[0.1, 0.9]) > cost(&[1.0, 0.0], &[0.9, 0.1]));
    // Next to 0 and 1 the logarithms stay finite.
    let edge = cost(&[0.0, 1.0], &[0.0000001, 0.9999999]);
    assert!(edge.is_finite() && edge >= 0.0, "{edge}");
}

/// Only RMSE takes a root, and it takes it once, over the whole dataset.
#[test]
fn a_dataset_of_one_record_or_no_error_is_finalised_like_any_other() {
    for (name, sum, records, expected) in [
        ("MSE", 8.0, 2.0, 4.0),
        ("RMSE", 8.0, 2.0, 2.0),
        ("RMSE", 0.0, 5.0, 0.0),
        ("MSE", 0.0, 5.0, 0.0),
        ("RMSE", 0.25, 1.0, 0.5),
        ("MSE", 0.25, 1.0, 0.25),
        ("my-cost", 9.0, 3.0, 3.0),
    ] {
        assert_eq!(finalise_mean(name, sum, records), expected, "{name} {sum}");
    }
}
