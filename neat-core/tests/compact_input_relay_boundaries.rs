//! Input-fed IDENTITY relays with a non-unit inbound weight retain observable f32
//! rounding/clamping, so they stay refused under the #864 exact subset.
//! These additional numerical probes are not original Ockham test captures.

use neat_core::{
    CompactMode, CompactOptions, CompactOutcome, CreatureExport, compact_creature,
    compact_creature_json, compile_creature, fold_identity_chain,
};
use serde_json::json;

fn relay(incoming: f64, outgoing: f64, bias: f64) -> CreatureExport {
    serde_json::from_value(json!({
        "input": 1, "output": 1, "forwardOnly": true,
        "neurons": [
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": bias},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "relay", "weight": incoming},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": outgoing}
        ]
    }))
    .unwrap()
}

fn direct(weight: f64, bias: f64) -> CreatureExport {
    serde_json::from_value(json!({
        "input": 1, "output": 1, "forwardOnly": true,
        "neurons": [
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": bias}
        ],
        "synapses": [{"fromUUID": "input-0", "toUUID": "output-0", "weight": weight}]
    }))
    .unwrap()
}

fn output(creature: &CreatureExport, input: f32) -> f32 {
    compile_creature(creature).unwrap().activate(&[input], 1)[0]
}

fn preserves_boundary(original: &CreatureExport, probes: &[(f32, f32)]) {
    let folded = fold_identity_chain(original);
    for (input, expected) in probes {
        assert_eq!(output(original, *input), *expected, "original oracle");
        assert_eq!(output(&folded.creature, *input), *expected, "chain fold");
    }
    assert_eq!(folded.creature, *original);
    assert_eq!(folded.removed_neuron, None);

    let report = compact_creature(
        original,
        &CompactOptions {
            mode: CompactMode::Safe,
            feedback_loop: true,
        },
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, *original);
    let request = json!({"creature": original, "mode": "safe", "feedbackLoop": true});
    let response: serde_json::Value =
        serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
    assert_eq!(response["ok"], true);
    assert_eq!(response["outcome"], "noOp");
    let restored: CreatureExport = serde_json::from_value(response["creature"].clone()).unwrap();
    assert_eq!(restored, *original);
    for (input, expected) in probes {
        assert_eq!(
            output(&report.creature, *input),
            *expected,
            "safe entry point"
        );
        assert_eq!(output(&restored, *input), *expected, "host JSON boundary");
    }
}

#[test]
fn input_relay_keeps_overflow_clamping_before_downscaling() {
    let original = relay(2.0, 0.25, 0.5);
    // Over the reals: .25 * (.5 + 2*x) = .125 + .5*x.
    // At +/- f32::MAX the relay overflows and clamps to +/- MAX first,
    // so the original produces +/- MAX/4; the direct graph produces +/- MAX/2.
    // These are exact power-of-two scalings, not tolerance-based comparisons.
    let algebraic_candidate = direct(0.5, 0.125);
    let probes = [(f32::MAX, f32::MAX / 4.0), (-f32::MAX, -f32::MAX / 4.0)];
    for (input, expected) in probes {
        assert_eq!(output(&algebraic_candidate, input), input / 2.0);
        assert_ne!(output(&algebraic_candidate, input), expected);
    }
    preserves_boundary(&original, &probes);
}

#[test]
fn input_relay_keeps_subnormal_rounding_before_upscaling() {
    let original = relay(0.5, 2.0, 0.0);
    let smallest = f32::from_bits(1); // 2^-149, the smallest positive f32.
    // The relay rounds 2^-150 to even (zero); multiplying that zero by two
    // cannot recover 2^-149. A direct unit-weight edge retains 2^-149.
    let algebraic_candidate = direct(1.0, 0.0);
    assert_eq!(output(&algebraic_candidate, smallest).to_bits(), 1);
    preserves_boundary(&original, &[(smallest, 0.0)]);
}
