//! Graduated outlier repair (NEAT-AI#4306, moved to core by NEAT-AI#4340).
//!
//! Expected values are derived by hand beside each assertion, not computed
//! through the functions under test.

use neat_core::{OutlierRepairError, pick_outlier, shrink_outlier};

/// The value reported in NEAT-AI#4306.
const OUTLIER: f64 = 8_986_517_513_291_761.0;
/// NEAT-AI's default `maxAbsoluteWeight` and `maxAbsoluteBias`.
const LIMIT: f64 = 100.0;

#[test]
fn a_step_drops_one_decade_keeping_the_sign() {
    // 8986517513291761 / 10, exactly as f64 division rounds it.
    assert_eq!(shrink_outlier(OUTLIER, LIMIT), Ok(898_651_751_329_176.1));
    assert_eq!(shrink_outlier(-OUTLIER, LIMIT), Ok(-898_651_751_329_176.1));
    // 5000 / 10 = 500, still above the limit.
    assert_eq!(shrink_outlier(-5000.0, LIMIT), Ok(-500.0));
}

#[test]
fn a_step_never_goes_below_the_limit() {
    // 500 / 10 = 50 < 100, so the step stops at the limit.
    assert_eq!(shrink_outlier(500.0, LIMIT), Ok(100.0));
    // 150 / 10 = 15 < 100, sign kept.
    assert_eq!(shrink_outlier(-150.0, LIMIT), Ok(-100.0));
}

#[test]
fn fourteen_steps_walk_the_reported_outlier_into_range() {
    // log10(8.99e15 / 100) = 13.95, so 14 decade steps reach the limit and 13 do not.
    let mut value = OUTLIER;
    for _ in 0..13 {
        value = shrink_outlier(value, LIMIT).unwrap();
    }
    assert!(value > LIMIT, "13 steps leave {value}");
    value = shrink_outlier(value, LIMIT).unwrap();
    assert_eq!(value, LIMIT);
}

#[test]
fn a_step_refuses_a_value_that_is_not_an_outlier() {
    assert_eq!(
        shrink_outlier(100.0, LIMIT),
        Err(OutlierRepairError::WithinLimit {
            index: 0,
            value: 100.0,
            limit: LIMIT
        })
    );
    assert!(matches!(
        shrink_outlier(-3.0, LIMIT),
        Err(OutlierRepairError::WithinLimit { .. })
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            matches!(
                shrink_outlier(bad, LIMIT),
                Err(OutlierRepairError::NonFiniteValue { index: 0, .. })
            ),
            "{bad}"
        );
    }
}

#[test]
fn an_invalid_limit_is_refused() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                shrink_outlier(1e6, bad),
                Err(OutlierRepairError::InvalidLimit { .. })
            ),
            "shrink {bad}"
        );
        assert!(
            matches!(
                pick_outlier(&[1e6], bad, 0.5),
                Err(OutlierRepairError::InvalidLimit { .. })
            ),
            "pick {bad}"
        );
    }
}

// Weights: log10(150/100) = 0.17609 and log10(OUTLIER/100) = 13.95359, so the
// total is 14.12968 and the mild value owns draws below 0.17609 / 14.12968 =
// 0.012462.
#[test]
fn the_pick_favours_the_value_with_more_decades_left() {
    let values = [150.0, OUTLIER];
    assert_eq!(pick_outlier(&values, LIMIT, 0.05), Ok(1));
    assert_eq!(pick_outlier(&values, LIMIT, 0.013), Ok(1));
    assert_eq!(pick_outlier(&values, LIMIT, 0.012), Ok(0));
    assert_eq!(pick_outlier(&values, LIMIT, 0.01), Ok(0));
    assert_eq!(pick_outlier(&values, LIMIT, 0.0), Ok(0));
}

#[test]
fn equal_decades_are_weighted_equally_ignoring_sign() {
    // One decade each: thirds at 1/3 and 2/3.
    let values = [1000.0, -1000.0, 1000.0];
    assert_eq!(pick_outlier(&values, LIMIT, 0.2), Ok(0));
    assert_eq!(pick_outlier(&values, LIMIT, 0.5), Ok(1));
    assert_eq!(pick_outlier(&values, LIMIT, 0.8), Ok(2));
    // A draw exactly on a boundary belongs to the later value: 0.5 · 2 = 1.0
    // is where the first one-decade share ends.
    assert_eq!(pick_outlier(&[1000.0, 1000.0], LIMIT, 0.5), Ok(1));
}

#[test]
fn the_pick_weights_by_decades_not_by_magnitude() {
    // 1e4 is two decades and 1e3 one, so 1e4 owns 2/3 of the draws, not the
    // 10/11 a magnitude weighting would give it: 0.5 lands on 1e4 and 0.7 on 1e3.
    let values = [1e4, 1e3];
    assert_eq!(pick_outlier(&values, LIMIT, 0.5), Ok(0));
    assert_eq!(pick_outlier(&values, LIMIT, 0.7), Ok(1));
}

#[test]
fn the_pick_answers_a_valid_index_at_the_top_of_the_range() {
    assert_eq!(pick_outlier(&[150.0, OUTLIER], LIMIT, 0.999_999_999), Ok(1));
    assert_eq!(pick_outlier(&[1000.0, 1000.0], LIMIT, 0.999_999_999), Ok(1));
}

#[test]
fn the_pick_refuses_bad_input() {
    assert_eq!(
        pick_outlier(&[], LIMIT, 0.5),
        Err(OutlierRepairError::NoCandidates)
    );
    for draw in [1.0, -0.1, f64::NAN] {
        assert!(
            matches!(
                pick_outlier(&[1e6], LIMIT, draw),
                Err(OutlierRepairError::InvalidDraw { .. })
            ),
            "{draw}"
        );
    }
    assert!(matches!(
        pick_outlier(&[1e6, 50.0], LIMIT, 0.5),
        Err(OutlierRepairError::WithinLimit { index: 1, .. })
    ));
    assert!(matches!(
        pick_outlier(&[1e6, f64::NAN], LIMIT, 0.5),
        Err(OutlierRepairError::NonFiniteValue { index: 1, .. })
    ));
}
