//! Weighted MSE: a mean squared error that weights each output (NEAT-AI
//! multi-horizon cost, replacing GRQ's CostFX).
//!
//! A model with several outputs on different scales (for example one forecast
//! per horizon, where long horizons move far more than short ones) needs each
//! output's squared error scaled so no output drowns the others out. Weighting
//! output `i` by `1 / E[target_i²]` makes each term the error relative to
//! predicting zero, which is the usual scale-free multi-output loss.

use neat_core::{
    OutputWeightsError, compile_creature, creature::CreatureExport, mse_record,
    mse_sum_batch_packed, validate_output_weights, validate_output_weights_json,
    weighted_mse_record, weighted_mse_sum_batch_packed,
};

const OUTPUTS: usize = 3;

/// One input per output, wired straight through IDENTITY outputs, so each
/// record's outputs equal its inputs.
fn pass_through_creature() -> CreatureExport {
    let neurons: Vec<String> = (0..OUTPUTS)
        .map(|i| format!(r#"{{"type":"output","uuid":"o{i}","bias":0,"squash":"IDENTITY"}}"#))
        .collect();
    let synapses: Vec<String> = (0..OUTPUTS)
        .map(|i| format!(r#"{{"fromUUID":"input-{i}","toUUID":"o{i}","weight":1}}"#))
        .collect();
    let json = format!(
        r#"{{"input":{n},"output":{n},"forwardOnly":true,"neurons":[{}],"synapses":[{}]}}"#,
        neurons.join(","),
        synapses.join(","),
        n = OUTPUTS
    );
    serde_json::from_str(&json).unwrap()
}

/// `records` packed records `[outputs…, targets…]` with varied values.
fn packed(records: usize) -> Vec<f32> {
    let mut packed = Vec::new();
    for r in 0..records {
        for i in 0..OUTPUTS {
            packed.push(((r * 7 + i * 3) % 11) as f32 * 0.05 - 0.2);
        }
        for i in 0..OUTPUTS {
            packed.push(((r * 5 + i * 2) % 13) as f32 * 0.04 - 0.25);
        }
    }
    packed
}

#[test]
fn each_output_s_squared_error_is_scaled_by_its_weight() {
    let targets = [0.1f32, 0.2, 0.4];
    let outputs = [0.0f32, 0.0, 0.0];
    let weights = [4.0f32, 1.0, 0.25];
    // (4·0.01 + 1·0.04 + 0.25·0.16) / 3 = 0.12 / 3
    let got = weighted_mse_record(&targets, &outputs, &weights);
    assert!((got - 0.04).abs() < 1e-7, "got {got}");
}

#[test]
fn unit_weights_give_plain_mse() {
    let targets = [0.3f32, -0.2, 0.05];
    let outputs = [0.1f32, 0.1, -0.05];
    assert_eq!(
        weighted_mse_record(&targets, &outputs, &[1.0; OUTPUTS]),
        mse_record(&targets, &outputs)
    );
}

/// Ported from GRQ's `CostFX scores IDENTITY output worse than TANH-bounded
/// output (#2156/#4363)` test, which guarded the FX tacit-knowledge flow:
/// swapping an output's TANH squash for IDENTITY can emit |y| > 1, and the
/// cost itself must make that worse. FX targets are `tanh(ratio)`, so with
/// GRQ's per-horizon weights the out-of-range outputs must cost more.
#[test]
fn outputs_beyond_the_tanh_range_cost_more_than_bounded_ones() {
    let fx_weights = [2.82752f32, 1.03770, 0.524758, 0.350738, 0.259281];
    let targets = [0.0f32; 5];
    let tanh_like = [0.99f32; 5];
    let identity_like = [1.5f32; 5];
    let tanh_loss = weighted_mse_record(&targets, &tanh_like, &fx_weights);
    let identity_loss = weighted_mse_record(&targets, &identity_like, &fx_weights);
    assert!(
        identity_loss > tanh_loss,
        "identity-like {identity_loss} should cost more than tanh-like {tanh_loss}"
    );
}

#[test]
fn a_perfect_prediction_costs_nothing() {
    let t = [0.3f32, -0.2, 0.05];
    assert_eq!(weighted_mse_record(&t, &t, &[2.0, 3.0, 0.5]), 0.0);
}

#[test]
fn the_batch_sum_is_the_sum_of_the_per_record_costs() {
    // 13 records exercises every record grouping a scan might use.
    let records = 13;
    let packed = packed(records);
    let weights = [2.0f32, 0.5, 1.5];
    let stride = OUTPUTS * 2;
    let want: f64 = packed
        .chunks(stride)
        .map(|r| weighted_mse_record(&r[OUTPUTS..], &r[..OUTPUTS], &weights))
        .sum();
    for forward_only in [true, false] {
        let mut network = compile_creature(&pass_through_creature()).unwrap();
        let got = weighted_mse_sum_batch_packed(
            &mut network,
            &packed,
            OUTPUTS,
            OUTPUTS,
            forward_only,
            &weights,
        )
        .unwrap();
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "forward_only {forward_only}: got {got}, want {want}"
        );
    }
}

/// Every output reads every input through weights `f32` cannot hold exactly, so
/// two activation routes that round differently score it differently.
fn mixing_creature() -> CreatureExport {
    let neurons: Vec<String> = (0..OUTPUTS)
        .map(|i| format!(r#"{{"type":"output","uuid":"o{i}","bias":0.1,"squash":"TANH"}}"#))
        .collect();
    let synapses: Vec<String> = (0..OUTPUTS * OUTPUTS)
        .map(|s| {
            let (from, to) = (s % OUTPUTS, s / OUTPUTS);
            let weight = 0.37 - 0.113 * s as f32;
            format!(r#"{{"fromUUID":"input-{from}","toUUID":"o{to}","weight":{weight}}}"#)
        })
        .collect();
    let json = format!(
        r#"{{"input":{n},"output":{n},"forwardOnly":true,"neurons":[{}],"synapses":[{}]}}"#,
        neurons.join(","),
        synapses.join(","),
        n = OUTPUTS
    );
    serde_json::from_str(&json).unwrap()
}

/// Weights of one leave plain MSE, down to the last bit, on a creature whose
/// activations round.
#[test]
fn unit_weights_match_the_mse_batch_sum() {
    for records in [1, 7, 8, 13, 32, 71] {
        let packed = packed(records);
        for forward_only in [true, false] {
            let mut network = compile_creature(&mixing_creature()).unwrap();
            let plain = mse_sum_batch_packed(&mut network, &packed, OUTPUTS, OUTPUTS, forward_only);
            let weighted = weighted_mse_sum_batch_packed(
                &mut network,
                &packed,
                OUTPUTS,
                OUTPUTS,
                forward_only,
                &[1.0; OUTPUTS],
            )
            .unwrap();
            assert_eq!(
                plain.to_bits(),
                weighted.to_bits(),
                "{records} records, forward_only {forward_only}: {plain} vs {weighted}"
            );
        }
    }
}

#[test]
fn weights_must_be_one_per_output() {
    let err = validate_output_weights(&[1.0, 2.0], OUTPUTS).unwrap_err();
    assert_eq!(
        err,
        OutputWeightsError::WrongCount {
            weights: 2,
            outputs: OUTPUTS
        }
    );
    assert!(err.to_string().contains("2 output weights"), "{err}");
    assert!(err.to_string().contains("3 outputs"), "{err}");

    let mut network = compile_creature(&pass_through_creature()).unwrap();
    assert_eq!(
        weighted_mse_sum_batch_packed(&mut network, &packed(2), OUTPUTS, OUTPUTS, true, &[1.0])
            .unwrap_err(),
        OutputWeightsError::WrongCount {
            weights: 1,
            outputs: OUTPUTS
        }
    );
}

#[test]
fn weights_must_be_positive_and_finite() {
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = validate_output_weights(&[1.0, bad, 1.0], OUTPUTS).unwrap_err();
        assert!(
            matches!(err, OutputWeightsError::NotPositive { index: 1, .. }),
            "{bad}: {err:?}"
        );
        assert!(err.to_string().contains("output weight 1"), "{err}");
    }
    assert!(validate_output_weights(&[0.5, 1.0, 1e6], OUTPUTS).is_ok());
    // The smallest and the largest number an `f32` can hold are weights too.
    assert!(validate_output_weights(&[f32::from_bits(1), 1.0, f32::MAX], OUTPUTS).is_ok());
}

/// The JSON twin NEAT-AI reads through WASM (NEAT-AI#4339) answers with the
/// same verdict as `validate_output_weights`, naming the kind, the index and
/// the counts the host needs for its own error.
#[test]
fn json_answer_carries_the_verdict() {
    let ok: serde_json::Value =
        serde_json::from_str(&validate_output_weights_json(&[0.5, 1.0, 1e6], OUTPUTS)).unwrap();
    assert_eq!(ok, serde_json::json!({ "ok": true }));

    let count: serde_json::Value =
        serde_json::from_str(&validate_output_weights_json(&[1.0, 2.0], OUTPUTS)).unwrap();
    assert_eq!(count["ok"], false);
    assert_eq!(count["kind"], "wrongCount");
    assert_eq!(count["weights"], 2);
    assert_eq!(count["outputs"], OUTPUTS);
    assert!(
        count["message"]
            .as_str()
            .unwrap()
            .contains("2 output weights"),
        "{count}"
    );

    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let answer: serde_json::Value =
            serde_json::from_str(&validate_output_weights_json(&[1.0, 1.0, bad], OUTPUTS)).unwrap();
        assert_eq!(answer["ok"], false, "{bad}");
        assert_eq!(answer["kind"], "notPositive", "{bad}");
        assert_eq!(answer["index"], 2, "{bad}");
        assert!(
            answer["message"]
                .as_str()
                .unwrap()
                .contains("output weight 2"),
            "{answer}"
        );
    }
}
