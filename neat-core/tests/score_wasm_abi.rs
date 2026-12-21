//! NEAT-AI#4303 — the score formula as NEAT-AI's TypeScript reaches it through
//! the WASM ABI.
//!
//! `neat-core/src/wasm_exports.rs` is compiled for the wasm family only, so its
//! `#[wasm_bindgen]` shims cannot run under `cargo test`. Each shim is one
//! `map_err` over a native function, and this file drives those native
//! functions with the arguments the shims pass — the wasm names in brackets:
//!
//! - `score::value_penalty` (`value_penalty`)
//! - `score::magnitude_penalty` (`magnitude_penalty`)
//! - `mean_magnitude_penalty` over a slice (`mean_magnitude_penalty`)
//! - `score::sum_magnitude_penalties` (`sum_magnitude_penalties`)
//! - `score_wire::calculate_score_from_parts` (`calculate_score`)
//! - `score::MAGNITUDE_COST` (`magnitude_cost`)
//!
//! NEAT-AI's `test/score/FullCorpusScoreFixture.ts` compares IEEE-754 bit
//! patterns, so the two aggregates are pinned here to the summation order of
//! NEAT-AI `src/architecture/Score.ts` bit for bit: `sumOfValuePenalties` adds
//! every weight, then every bias, left to right from 0; `calculateScore` adds
//! the four complexity terms left to right and subtracts error, complexity and
//! version penalty from 1 in that order. Each oracle is that TypeScript
//! arithmetic transcribed with literal numbers, never a call into core, and
//! each fixture is checked to be order-sensitive, so a reordered sum cannot
//! pass by coincidence.

use neat_core::mean_magnitude_penalty;
use neat_core::score::{
    MAGNITUDE_COST, ScoreError, magnitude_penalty, sum_magnitude_penalties, value_penalty,
};
use neat_core::score_wire::{ScoreWireError, calculate_score_from_parts};

/// Penalty of `10^k` for `k < 12`: `log10(10^k)` is exactly `k`, so the
/// per-value curve `0.999 * decades / 12` needs no logarithm in the oracle.
fn decade_penalty(k: f64) -> f64 {
    0.999 * k / 12.0
}

// ---------------------------------------------------------------------------
// value_penalty / magnitude_penalty
// ---------------------------------------------------------------------------

#[test]
fn value_penalty_charges_each_decade_and_the_tail_beyond_twelve() {
    assert_eq!(value_penalty(0.0).unwrap(), 0.0);
    assert_eq!(value_penalty(1.0).unwrap(), 0.0);
    assert_eq!(value_penalty(10.0).unwrap(), decade_penalty(1.0));
    assert_eq!(value_penalty(1e3).unwrap(), decade_penalty(3.0));
    // Twelve decades is the cap: 0.999 + 0.001 * (1 - 12 / 12).
    assert_eq!(value_penalty(1e12).unwrap(), 0.999);
    // Twenty-four decades: 0.999 + 0.001 * (1 - 12 / 24) = 0.9995.
    assert_eq!(value_penalty(1e24).unwrap(), 0.999 + 0.001 * 0.5);
}

#[test]
fn value_penalty_refusals_carry_the_message_the_js_error_throws() {
    let negative = value_penalty(-2.0).unwrap_err();
    assert!(matches!(negative, ScoreError::NegativeValue { value } if value == -2.0));
    assert_eq!(
        negative.to_string(),
        "magnitude penalty of negative value -2"
    );

    let infinite = value_penalty(f64::INFINITY).unwrap_err();
    assert!(matches!(infinite, ScoreError::NonFiniteValue { .. }));
    assert_eq!(
        infinite.to_string(),
        "magnitude penalty of non-finite value inf"
    );

    let nan = value_penalty(f64::NAN).unwrap_err();
    assert!(matches!(nan, ScoreError::NonFiniteValue { value } if value.is_nan()));
    assert_eq!(nan.to_string(), "magnitude penalty of non-finite value NaN");
}

#[test]
fn magnitude_penalty_ignores_sign_clamps_infinity_and_refuses_nan() {
    assert_eq!(magnitude_penalty(-100.0).unwrap(), decade_penalty(2.0));
    assert_eq!(magnitude_penalty(100.0).unwrap(), decade_penalty(2.0));
    // An infinity is charged as the clamp, 2^53 - 1, not refused.
    assert_eq!(
        magnitude_penalty(f64::NEG_INFINITY).unwrap(),
        value_penalty(9_007_199_254_740_991.0).unwrap()
    );
    let nan = magnitude_penalty(f64::NAN).unwrap_err();
    assert!(matches!(nan, ScoreError::NonFiniteValue { value } if value.is_nan()));
    assert_eq!(nan.to_string(), "magnitude penalty of non-finite value NaN");
}

// ---------------------------------------------------------------------------
// mean_magnitude_penalty (the slice NEAT-AI hands over as a Float64Array)
// ---------------------------------------------------------------------------

#[test]
fn mean_magnitude_penalty_of_a_slice_skips_non_finite_values() {
    let values: &[f64] = &[1e2, f64::NAN, -1e4, f64::INFINITY, 0.5];
    // TypeScript `meanMagnitudePenalty`: sum the finite values' penalties in
    // order from 0, divide by how many there were (three).
    let expected = (0.0 + decade_penalty(2.0) + decade_penalty(4.0) + 0.0) / 3.0;
    assert_eq!(mean_magnitude_penalty(values.iter().copied()), expected);
    let empty: &[f64] = &[];
    assert_eq!(mean_magnitude_penalty(empty.iter().copied()), 0.0);
    let nothing_finite: &[f64] = &[f64::NAN, f64::NEG_INFINITY];
    assert_eq!(mean_magnitude_penalty(nothing_finite.iter().copied()), 0.0);
}

// ---------------------------------------------------------------------------
// sum_magnitude_penalties
// ---------------------------------------------------------------------------

/// Weights and biases whose penalty sum depends on the order it is taken in.
/// `p(10^k) = 0.999 * k / 12`.
const SUM_WEIGHTS: [f64; 3] = [1e7, -1e7, 1e10];
const SUM_BIASES: [f64; 3] = [-1e6, 1e3, 1e1];

/// TypeScript `sumOfValuePenalties`, transcribed: `sum = 0`, `+=` each
/// weight's penalty, then each bias's, left to right.
fn typescript_sum() -> f64 {
    let mut sum = 0.0;
    for k in [7.0, 7.0, 10.0] {
        sum += decade_penalty(k);
    }
    for k in [6.0, 3.0, 1.0] {
        sum += decade_penalty(k);
    }
    sum
}

#[test]
fn the_sum_fixture_is_order_sensitive() {
    // Guards the next test against a vacuous pass: the same six penalties,
    // biases first or in reverse, give different bits, so only the
    // weights-then-biases left fold matches.
    let penalties = [7.0, 7.0, 10.0, 6.0, 3.0, 1.0].map(decade_penalty);
    let biases_first: f64 = [3, 4, 5, 0, 1, 2]
        .iter()
        .fold(0.0, |sum, &i| sum + penalties[i]);
    let reversed: f64 = penalties.iter().rev().fold(0.0, |sum, &p| sum + p);
    assert_ne!(biases_first.to_bits(), typescript_sum().to_bits());
    assert_ne!(reversed.to_bits(), typescript_sum().to_bits());
}

#[test]
fn sum_magnitude_penalties_adds_weights_then_biases_bit_for_bit() {
    let sum = sum_magnitude_penalties(&SUM_WEIGHTS, &SUM_BIASES).unwrap();
    assert_eq!(sum.to_bits(), typescript_sum().to_bits(), "{sum}");
    // The decimal it should be close to: 0.999 * (7+7+10+6+3+1) / 12 = 2.8305.
    assert!((sum - 2.8305).abs() < 1e-12);
}

#[test]
fn sum_magnitude_penalties_of_no_values_is_zero() {
    assert_eq!(sum_magnitude_penalties(&[], &[]).unwrap(), 0.0);
    assert_eq!(
        sum_magnitude_penalties(&[], &[1e2]).unwrap(),
        decade_penalty(2.0)
    );
    assert_eq!(
        sum_magnitude_penalties(&[1e2], &[]).unwrap(),
        decade_penalty(2.0)
    );
}

#[test]
fn sum_magnitude_penalties_charges_infinity_as_the_clamp() {
    let clamp = value_penalty(9_007_199_254_740_991.0).unwrap();
    assert_eq!(
        sum_magnitude_penalties(&[f64::INFINITY], &[f64::NEG_INFINITY]).unwrap(),
        0.0 + clamp + clamp
    );
}

#[test]
fn sum_magnitude_penalties_refuses_nan_in_either_slice() {
    for (weights, biases) in [
        (&[1.0, f64::NAN][..], &[2.0][..]),
        (&[1.0][..], &[2.0, f64::NAN][..]),
    ] {
        let err = sum_magnitude_penalties(weights, biases).unwrap_err();
        assert!(
            matches!(err, ScoreError::NonFiniteValue { value } if value.is_nan()),
            "{err:?}"
        );
        assert_eq!(err.to_string(), "magnitude penalty of non-finite value NaN");
    }
}

// ---------------------------------------------------------------------------
// calculate_score
// ---------------------------------------------------------------------------

// A fixture whose score changes bits when the complexity terms are added in
// another order, or when the three penalties are summed before subtracting,
// so the TypeScript order is the only one that passes.
const ERROR: f64 = 0.0123456789;
const HIDDEN: f64 = 80.0;
const SYNAPSES: f64 = 1445.0;
const SQUASH: f64 = 45.0;
const MEAN_VALUE: f64 = 0.0205789;
const GROWTH: f64 = 1e-4;

/// TypeScript `calculateScore`, transcribed with the fixture's literals.
fn typescript_complexity() -> f64 {
    HIDDEN * GROWTH
        + SYNAPSES * GROWTH / 10.0
        + SQUASH * GROWTH / 100.0
        + MEAN_VALUE * GROWTH * 100.0
}

fn typescript_score(version_penalty: f64) -> f64 {
    1.0 - ERROR - typescript_complexity() - version_penalty
}

fn score_of(version: Option<&str>) -> Result<f64, ScoreWireError> {
    calculate_score_from_parts(ERROR, HIDDEN, SYNAPSES, SQUASH, MEAN_VALUE, GROWTH, version)
}

#[test]
fn the_score_fixture_is_order_sensitive() {
    // Guards the next tests against a vacuous pass: each reassociation moves
    // the score itself, not only the complexity sum, by at least one ULP.
    let reversed_complexity = MEAN_VALUE * GROWTH * 100.0
        + SQUASH * GROWTH / 100.0
        + SYNAPSES * GROWTH / 10.0
        + HIDDEN * GROWTH;
    assert_ne!(
        (1.0 - ERROR - reversed_complexity).to_bits(),
        typescript_score(0.0).to_bits()
    );
    let grouped = 1.0 - (ERROR + typescript_complexity() + 1e-6);
    assert_ne!(grouped.to_bits(), typescript_score(1e-6).to_bits());
}

#[test]
fn calculate_score_matches_typescript_bit_for_bit_for_a_v4_creature() {
    let score = score_of(Some("4.0.0")).unwrap();
    assert_eq!(score.to_bits(), typescript_score(0.0).to_bits(), "{score}");
    // By hand: complexity = 80*1e-4 + 1445*1e-4/10 + 45*1e-4/100
    //   + 0.0205789*1e-4*100 = 0.008 + 0.01445 + 0.000045 + 0.000205789
    //   = 0.022700789, so score = 1 - 0.0123456789 - 0.022700789.
    assert!((score - 0.9649535321).abs() < 1e-12, "{score}");
}

#[test]
fn every_other_version_pays_the_version_penalty_bit_for_bit() {
    // TypeScript charges 1e-6 unless `semanticVersion` is truthy and starts
    // with "4.", so a missing, empty or other-major version all pay it.
    for version in [None, Some(""), Some("3.9.0"), Some("40.0.0"), Some("4")] {
        let score = score_of(version).unwrap();
        assert_eq!(
            score.to_bits(),
            typescript_score(1e-6).to_bits(),
            "{version:?}: {score}"
        );
    }
    assert!((score_of(None).unwrap() - 0.9649525321).abs() < 1e-12);
    // "4." alone is the current major.
    assert_eq!(
        score_of(Some("4.")).unwrap().to_bits(),
        typescript_score(0.0).to_bits()
    );
}

#[test]
fn a_zero_growth_cost_scores_one_minus_error() {
    let score = calculate_score_from_parts(0.25, 4.0, 9.0, 3.0, 0.5, 0.0, Some("4.1.0")).unwrap();
    assert_eq!(score, 0.75);
}

#[test]
fn an_invalid_error_is_refused_with_cores_message() {
    let refuse = |error: f64| {
        calculate_score_from_parts(error, 1.0, 1.0, 0.0, 0.0, 1e-4, Some("4.0.0")).unwrap_err()
    };

    let nan = refuse(f64::NAN);
    assert!(matches!(
        nan,
        ScoreWireError::Score(ScoreError::AverageErrorNaN)
    ));
    assert_eq!(nan.to_string(), "average error is NaN");

    let negative = refuse(-0.1);
    assert!(matches!(
        negative,
        ScoreWireError::Score(ScoreError::NegativeAverageError { error }) if error == -0.1
    ));
    assert_eq!(negative.to_string(), "average error -0.1 is negative");

    let infinite = refuse(f64::INFINITY);
    assert!(matches!(
        infinite,
        ScoreWireError::Score(ScoreError::NonFiniteAverageError { .. })
    ));
    assert_eq!(infinite.to_string(), "average error inf is not finite");
}

#[test]
fn a_count_that_is_not_a_whole_non_negative_number_is_refused() {
    // JS hands counts over as numbers; a truncating or wrapping conversion
    // would score a different creature, so each of these is an error.
    for (bad, which) in [
        (-1.0, "hiddenNeuronCount"),
        (1.5, "hiddenNeuronCount"),
        (f64::NAN, "hiddenNeuronCount"),
        (f64::INFINITY, "hiddenNeuronCount"),
        (9_007_199_254_740_992.0, "hiddenNeuronCount"),
    ] {
        let err = calculate_score_from_parts(0.1, bad, 1.0, 0.0, 0.0, 1e-4, None).unwrap_err();
        assert!(
            matches!(err, ScoreWireError::InvalidCount { name, .. } if name == which),
            "{bad}: {err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!("{which} {bad} is not a whole number of at least 0")
        );
    }
    let err = calculate_score_from_parts(0.1, 1.0, -3.0, 0.0, 0.0, 1e-4, None).unwrap_err();
    assert!(
        matches!(err, ScoreWireError::InvalidCount { name: "synapseCount", value } if value == -3.0)
    );
    assert_eq!(
        err.to_string(),
        "synapseCount -3 is not a whole number of at least 0"
    );
}

#[test]
fn the_largest_safe_count_is_accepted() {
    // 2^53 - 1 is the largest count a JS number holds exactly; on a 32-bit
    // usize it does not fit and must be refused rather than truncated.
    let max_safe = 9_007_199_254_740_991.0;
    let result = calculate_score_from_parts(0.0, max_safe, 0.0, 0.0, 0.0, 0.0, Some("4.0.0"));
    if usize::BITS >= 64 {
        assert_eq!(result.unwrap(), 1.0);
    } else {
        assert!(matches!(
            result,
            Err(ScoreWireError::InvalidCount {
                name: "hiddenNeuronCount",
                ..
            })
        ));
    }
}

#[test]
fn a_negative_or_non_finite_cost_term_is_refused() {
    let cases: [(&str, [f64; 3]); 6] = [
        ("squashComplexityPenalty", [-1.0, 0.0, 1e-4]),
        ("squashComplexityPenalty", [f64::NAN, 0.0, 1e-4]),
        ("meanValuePenalty", [0.0, -0.5, 1e-4]),
        ("meanValuePenalty", [0.0, f64::INFINITY, 1e-4]),
        ("growthCost", [0.0, 0.0, -1e-4]),
        ("growthCost", [0.0, 0.0, f64::NAN]),
    ];
    for (which, [squash, mean, growth]) in cases {
        let err =
            calculate_score_from_parts(0.1, 1.0, 1.0, squash, mean, growth, None).unwrap_err();
        let bad = match which {
            "squashComplexityPenalty" => squash,
            "meanValuePenalty" => mean,
            _ => growth,
        };
        assert!(
            matches!(err, ScoreWireError::InvalidTerm { name, .. } if name == which),
            "{which}: {err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!("{which} {bad} is not a finite number of at least 0")
        );
    }
}

// ---------------------------------------------------------------------------
// magnitude_cost
// ---------------------------------------------------------------------------

#[test]
fn the_magnitude_cost_is_one_hundred_and_is_what_the_score_charges() {
    assert_eq!(MAGNITUDE_COST, 100.0);
    // A mean value penalty of 0.5 at growth cost 1e-3 and nothing else costs
    // 0.5 * 1e-3 * MAGNITUDE_COST = 0.05 of score.
    let score = calculate_score_from_parts(0.0, 0.0, 0.0, 0.0, 0.5, 1e-3, Some("4.0.0")).unwrap();
    assert_eq!(score, 1.0 - 0.5 * 1e-3 * MAGNITUDE_COST);
    assert!((score - 0.95).abs() < 1e-12);
}
