//! `Softsign` and `Square` on a non-finite pre-activation
//! (stSoftwareAU/NEAT-AI-Discovery#2618).
//!
//! Both arms used to turn a non-finite input into an ordinary finite output:
//! `Softsign` divided `inf / inf` into NaN and then let `f32::max` (which
//! returns the non-NaN operand) clamp it to `-limit`, so `+inf` came out with
//! the wrong sign and NaN read as a plausible activation; `Square` clamped
//! NaN up to the output ceiling with `f64::min`. A caller that drops bad
//! samples with `is_finite()` could no longer see them.
//!
//! The contract pinned here: an infinite input saturates by its sign at the
//! arm's own bound, and NaN stays NaN. Every expected value is derived from the
//! formula and the documented bound, never from the kernel under test, and the
//! lane kernels and the network forward/batched paths are each checked against
//! those literals rather than against the scalar `apply_squash`.

use neat_core::squash::{SquashType, apply_squash};
use neat_core::squash_simd::{squash_x4, squash_x8};
use neat_core::{CompiledNetwork, NeuronData, SynapseData};

/// Softsign's bound, derived independently of the implementation: the JS
/// `ActivationRange` is `±0.99` in f64, and the activation must stay inside it
/// once widened to f64, so the bound is the largest f32 whose f64 value is
/// strictly below `0.99`.
fn softsign_bound() -> f32 {
    let mut bound = 0.99_f32;
    while f64::from(bound) >= 0.99 {
        bound = f32::from_bits(bound.to_bits() - 1);
    }
    assert!(
        f64::from(bound) < 0.99 && bound > 0.989_999,
        "bound {bound}"
    );
    bound
}

/// Square's ceiling: `x^2` is clamped at `1e6` (#2151), exactly representable
/// in f32.
const SQUARE_CEILING: f32 = 1_000_000.0;

#[test]
fn softsign_saturates_an_infinite_input_by_its_sign() {
    // x / (1 + |x|) -> +1 as x -> +inf and -1 as x -> -inf; both lie past the
    // bound, so the clamp lands on +bound and -bound.
    let bound = softsign_bound();
    assert_eq!(apply_squash(SquashType::Softsign, f32::INFINITY), bound);
    assert_eq!(
        apply_squash(SquashType::Softsign, f32::NEG_INFINITY),
        -bound
    );
}

#[test]
fn softsign_infinity_agrees_with_the_largest_finite_input() {
    // f32::MAX / (1 + f32::MAX) rounds to exactly 1, past the bound, so the
    // largest finite inputs already saturate; infinity must land on the same
    // value rather than on the opposite bound.
    let bound = softsign_bound();
    assert_eq!(apply_squash(SquashType::Softsign, f32::MAX), bound);
    assert_eq!(apply_squash(SquashType::Softsign, -f32::MAX), -bound);
}

#[test]
fn softsign_propagates_nan() {
    let y = apply_squash(SquashType::Softsign, f32::NAN);
    assert!(y.is_nan(), "SOFTSIGN(NaN) = {y}, expected NaN");
}

#[test]
fn square_saturates_an_infinite_input_at_the_output_ceiling() {
    // (+/-inf)^2 = +inf, past the 1e6 ceiling.
    assert_eq!(
        apply_squash(SquashType::Square, f32::INFINITY),
        SQUARE_CEILING
    );
    assert_eq!(
        apply_squash(SquashType::Square, f32::NEG_INFINITY),
        SQUARE_CEILING
    );
}

#[test]
fn square_propagates_nan() {
    let y = apply_squash(SquashType::Square, f32::NAN);
    assert!(y.is_nan(), "SQUARE(NaN) = {y}, expected NaN");
}

#[test]
fn finite_softsign_and_square_values_are_unchanged() {
    // Guards the fix against moving the finite curve: 0.5 / 1.5 = 1/3,
    // -3 / 4 = -0.75 (exact), 1e4 / 10001 ~ 0.9999 clamps to the bound, and
    // 3^2 = 9, 2000^2 = 4e6 clamps to the ceiling, -0^2 = +0.
    let bound = softsign_bound();
    assert_eq!(
        apply_squash(SquashType::Softsign, 0.5),
        (1.0_f64 / 3.0) as f32
    );
    assert_eq!(apply_squash(SquashType::Softsign, -3.0), -0.75);
    assert_eq!(apply_squash(SquashType::Softsign, 1.0e4), bound);
    assert_eq!(apply_squash(SquashType::Softsign, -1.0e4), -bound);
    assert_eq!(
        apply_squash(SquashType::Softsign, -0.0).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(apply_squash(SquashType::Square, 3.0), 9.0);
    assert_eq!(apply_squash(SquashType::Square, 2000.0), SQUARE_CEILING);
    assert_eq!(apply_squash(SquashType::Square, -0.0).to_bits(), 0);
}

/// Assert `got` matches the literal expectation, NaN included.
fn assert_lane(label: &str, got: f32, want: f32) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: got {got}, expected NaN");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: got {got}, expected {want}"
        );
    }
}

#[test]
fn batched_softsign_lanes_match_the_non_finite_contract_in_every_lane() {
    // Each non-finite value visits several lane positions, mixed with finite
    // values, so a lane slip or a whole-vector NaN taint would show.
    let bound = softsign_bound();
    let third = (1.0_f64 / 3.0) as f32;
    let x8 = [
        f32::INFINITY,
        0.5,
        f32::NEG_INFINITY,
        f32::NAN,
        -3.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let want8 = [
        bound,
        third,
        -bound,
        f32::NAN,
        -0.75,
        f32::NAN,
        bound,
        -bound,
    ];

    let got8 = squash_x8(SquashType::Softsign, x8).expect("Softsign is vectorised");
    for (lane, (&got, &want)) in got8.iter().zip(&want8).enumerate() {
        assert_lane(&format!("x8 lane {lane}"), got, want);
    }
    for half in 0..2 {
        let x4: [f32; 4] = x8[half * 4..half * 4 + 4].try_into().unwrap();
        let got4 = squash_x4(SquashType::Softsign, x4).expect("Softsign is vectorised");
        for lane in 0..4 {
            assert_lane(
                &format!("x4 half {half} lane {lane}"),
                got4[lane],
                want8[half * 4 + lane],
            );
        }
    }
}

/// One input wired straight into one output neuron (`weight 1`, `bias 0`), so
/// the output's pre-activation is the record's input.
fn single_neuron(squash: SquashType) -> CompiledNetwork {
    CompiledNetwork::from_parts(
        1,
        vec![NeuronData {
            bias: 0.0,
            start_synapse: 0,
            num_synapses: 1,
            squash_type: squash as u8,
            is_constant: false,
        }],
        vec![SynapseData {
            weight: 1.0,
            from_index: 0,
            synapse_type: 0,
        }],
    )
    .expect("fixture must satisfy the load-time index invariant")
}

#[test]
fn network_outputs_saturate_infinite_pre_activations_by_sign() {
    // A network output is the squash followed by the range limit, which maps
    // NaN to its documented safe default of 0 and leaves an in-range value
    // alone. So +inf / -inf now give the arm's own bound with the input's sign,
    // and NaN gives 0 rather than a plausible-looking bound. 13 records cover
    // the 8-record block, the 4-record block and the scalar tail of the
    // batched scorer.
    let bound = softsign_bound();
    let pattern = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.5, -3.0];
    let inputs: Vec<f32> = (0..13).map(|r| pattern[r % pattern.len()]).collect();

    for (squash, want_of) in [
        (
            SquashType::Softsign,
            [bound, -bound, 0.0, (1.0_f64 / 3.0) as f32, -0.75],
        ),
        (
            SquashType::Square,
            [SQUARE_CEILING, SQUARE_CEILING, 0.0, 0.25, 9.0],
        ),
    ] {
        let net = single_neuron(squash);
        let batched = net.score_records_flat(&inputs, 1, 1);
        let mut scalar_net = net.clone();
        assert_eq!(batched.len(), inputs.len(), "{squash:?}: batched length");
        for (r, &x) in inputs.iter().enumerate() {
            let want = want_of[r % pattern.len()];
            let scalar = scalar_net.activate(&[x], 1)[0];
            assert_lane(
                &format!("{squash:?} activate record {r} ({x})"),
                scalar,
                want,
            );
            // The batched path may use the vectorised approximation, which
            // is within 5e-6 of scalar on finite inputs; the non-finite lanes
            // are exact.
            assert!(
                (batched[r] - want).abs() <= 1e-5,
                "{squash:?} batched record {r} ({x}): got {}, expected {want}",
                batched[r]
            );
        }
    }
}
