//! Numerical convention for quantising IF-neuron condition coefficients
//! (NEAT-AI-Lamarck #320).
//!
//! An IF neuron takes the positive branch when the sum of its
//! `synapse_type == "condition"` inputs is strictly positive
//! (`network.rs`, `SquashType::If`: `if condition_sum > 0.0`). The IF neuron's
//! own bias is added to the *chosen branch* only; it is not part of the
//! predicate. A constant neuron's activation is its bias
//! (`network.rs`, `if neuron.is_constant`), so a condition edge from a constant
//! neuron with a finite bias contributes `weight * bias` (0 for a zero-bias
//! constant). A constant with a non-finite bias counts as a plain weight, as
//! does any non-constant source.
//!
//! Normalisation divides every term (constants included) by the largest
//! absolute coefficient of the non-constant terms, so a constant (threshold)
//! term may exceed magnitude 1. Only when that scale is zero or non-finite
//! does it fall back to the largest absolute coefficient over all terms.
//!
//! The grid is zero-anchored: the representable values are `k * factor` for
//! integer `k`. Only the convention lives here; callers decide when to snap.

use crate::creature::CreatureExport;

/// Grid factors a run may choose from, as fractions of the normalised
/// (largest-magnitude = 1) condition coefficient.
pub const CONDITION_QUANTISE_FACTORS: [f64; 4] = [0.01, 0.025, 0.05, 0.10];

/// Name of the quantisation scheme: a zero-anchored grid of `k * factor`.
pub const CONDITION_QUANTISE_SCHEME: &str = "grid-v1";

/// Checks that `f` is usable as a grid factor: finite, greater than zero and at
/// most one.
pub fn validate_condition_factor(f: f64) -> Result<(), String> {
    if !f.is_finite() {
        return Err(format!("condition factor must be finite, got {f}"));
    }
    if f <= 0.0 {
        return Err(format!("condition factor must be greater than 0, got {f}"));
    }
    if f > 1.0 {
        return Err(format!("condition factor must be at most 1, got {f}"));
    }
    Ok(())
}

/// Magnitude (2^52) from which every `f64` is an integer, so a grid index this
/// large needs no rounding.
const GRID_INDEX_EXACT_LIMIT: f64 = 4_503_599_627_370_496.0;

/// Rounds `x` to the nearest `k * factor` (ties away from zero, as
/// [`f64::round`]). `x` is returned unchanged when it is non-finite or when
/// `factor` is non-finite or not greater than zero.
///
/// Once `|x / factor|` reaches 2^52 the quotient is already an integer and the
/// grid is finer than `f64` can resolve around `x`, so `x` is returned
/// unchanged (this also covers a quotient that overflows to infinity). The
/// grid index is never narrowed to an integer type, so a tiny valid factor or a
/// large finite coefficient is not clamped.
pub fn round_to_condition_grid(x: f64, factor: f64) -> f64 {
    if !x.is_finite() || !factor.is_finite() || factor <= 0.0 {
        return x;
    }
    let q = x / factor;
    if !q.is_finite() || q.abs() >= GRID_INDEX_EXACT_LIMIT {
        return x;
    }
    q.round() * factor
}

/// Whether `x` already sits on the grid, within `1e-9 * max(1, |x|)`.
pub fn on_condition_grid(x: f64, factor: f64) -> bool {
    (x - round_to_condition_grid(x, factor)).abs() <= 1e-9 * x.abs().max(1.0)
}

/// Whether `n` counts as a constant condition source: a `"constant"` neuron
/// with a finite bias.
fn is_finite_constant(n: &crate::creature::NeuronExport) -> bool {
    n.neuron_type == "constant" && n.bias.is_finite()
}

/// Effective coefficients of the IF neuron's condition inputs, as
/// `(source uuid, coefficient)` in synapse order. A source counts as a
/// constant only when its `neuron_type` is `"constant"` and its bias is
/// finite; its term is then `weight * bias` (0 for a zero-bias constant). Any
/// other source, including a constant with a non-finite bias, contributes its
/// plain `weight`. The IF neuron's own bias is excluded because it is not part
/// of the predicate.
pub fn condition_terms(creature: &CreatureExport, neuron_uuid: &str) -> Vec<(String, f64)> {
    condition_terms_flagged(creature, neuron_uuid)
        .into_iter()
        .map(|(u, c, _)| (u, c))
        .collect()
}

/// Like [`condition_terms`], with a flag marking finite-bias constant sources.
fn condition_terms_flagged(
    creature: &CreatureExport,
    neuron_uuid: &str,
) -> Vec<(String, f64, bool)> {
    creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == neuron_uuid && s.synapse_type.as_deref() == Some("condition"))
        .map(|s| {
            let constant = creature
                .neurons
                .iter()
                .find(|n| n.uuid == s.from_uuid && is_finite_constant(n));
            match constant {
                Some(n) => (s.from_uuid.clone(), s.weight * n.bias, true),
                None => (s.from_uuid.clone(), s.weight, false),
            }
        })
        .collect()
}

/// [`condition_terms`] divided by a positive scale, which preserves the sign
/// of the predicate sum. The scale is the largest absolute coefficient of the
/// non-constant terms (constant as in [`condition_terms`]); only when that is
/// zero or non-finite does it fall back to the largest absolute coefficient
/// over all terms. Every term, constants included, is divided by the scale, so
/// a constant (threshold) term may exceed magnitude 1. Returns `None` when the
/// neuron is missing, is not an IF neuron, has no condition terms, or the
/// (fallback) scale is still zero or non-finite.
pub fn normalised_condition(
    creature: &CreatureExport,
    neuron_uuid: &str,
) -> Option<Vec<(String, f64)>> {
    let neuron = creature.neurons.iter().find(|n| n.uuid == neuron_uuid)?;
    if neuron.squash.as_deref() != Some("IF") {
        return None;
    }
    let terms = condition_terms_flagged(creature, neuron_uuid);
    if terms.is_empty() {
        return None;
    }
    let max_abs = |non_constant_only: bool| {
        terms
            .iter()
            .filter(|(_, _, k)| !(non_constant_only && *k))
            .fold(0.0_f64, |m, (_, c, _)| m.max(c.abs()))
    };
    let mut scale = max_abs(true);
    if !scale.is_finite() || scale <= 0.0 {
        scale = max_abs(false);
    }
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    Some(terms.into_iter().map(|(u, c, _)| (u, c / scale)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::{NeuronExport, SynapseExport};

    fn neuron(kind: &str, uuid: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
        NeuronExport {
            neuron_type: kind.to_string(),
            uuid: uuid.to_string(),
            bias,
            squash: squash.map(str::to_string),
            id: None,
            tags: None,
            frozen: None,
        }
    }

    fn syn(from: &str, to: &str, weight: f64, kind: Option<&str>) -> SynapseExport {
        SynapseExport {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
            weight,
            synapse_type: kind.map(str::to_string),
            frozen: None,
        }
    }

    fn sample() -> CreatureExport {
        CreatureExport {
            neurons: vec![
                neuron("hidden", "a", 0.0, None),
                neuron("hidden", "b", 0.0, None),
                neuron("constant", "k", 0.5, None),
                neuron("hidden", "if", 7.0, Some("IF")),
            ],
            synapses: vec![
                syn("a", "if", 2.0, Some("condition")),
                syn("b", "if", -4.0, Some("condition")),
                syn("k", "if", 3.0, Some("condition")),
                syn("a", "if", 9.0, Some("positive")),
            ],
            input: 0,
            output: 0,
            semantic_version: None,
            forward_only: false,
            memetic: None,
        }
    }

    #[test]
    fn constants_and_scheme() {
        assert_eq!(CONDITION_QUANTISE_FACTORS, [0.01, 0.025, 0.05, 0.10]);
        assert_eq!(CONDITION_QUANTISE_SCHEME, "grid-v1");
    }

    #[test]
    fn rounding_nearest_ties_negatives() {
        assert_eq!(round_to_condition_grid(0.26, 0.05), 5.0 * 0.05);
        assert_eq!(round_to_condition_grid(0.024, 0.05), 0.0);
        assert_eq!(round_to_condition_grid(-0.26, 0.05), -5.0 * 0.05);
        // 0.5 / 1.0 ties away from zero.
        assert_eq!(round_to_condition_grid(0.5, 1.0), 1.0);
        assert_eq!(round_to_condition_grid(-0.5, 1.0), -1.0);
        assert_eq!(round_to_condition_grid(2.5, 1.0), 3.0);
    }

    #[test]
    fn non_finite_unchanged() {
        assert!(round_to_condition_grid(f64::NAN, 0.05).is_nan());
        assert_eq!(round_to_condition_grid(f64::INFINITY, 0.05), f64::INFINITY);
        assert_eq!(
            round_to_condition_grid(f64::NEG_INFINITY, 0.05),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn on_grid_checks() {
        assert!(on_condition_grid(0.25, 0.05));
        assert!(on_condition_grid(0.0, 0.1));
        assert!(on_condition_grid(-0.3, 0.1));
        assert!(!on_condition_grid(0.26, 0.05));
        assert!(!on_condition_grid(f64::NAN, 0.05));
    }

    #[test]
    fn validation() {
        assert!(validate_condition_factor(0.05).is_ok());
        assert!(validate_condition_factor(1.0).is_ok());
        assert!(validate_condition_factor(0.0).is_err());
        assert!(validate_condition_factor(-0.1).is_err());
        assert!(validate_condition_factor(1.5).is_err());
        assert!(validate_condition_factor(f64::NAN).is_err());
        assert!(validate_condition_factor(f64::INFINITY).is_err());
    }

    #[test]
    fn terms_scale_constants_and_ignore_other_edges_and_bias() {
        let t = condition_terms(&sample(), "if");
        assert_eq!(
            t,
            vec![
                ("a".to_string(), 2.0),
                ("b".to_string(), -4.0),
                ("k".to_string(), 1.5),
            ]
        );
        assert!(condition_terms(&sample(), "a").is_empty());
    }

    #[test]
    fn normalised_divides_by_max_abs_and_keeps_sign() {
        let n = normalised_condition(&sample(), "if").unwrap();
        assert_eq!(
            n,
            vec![
                ("a".to_string(), 0.5),
                ("b".to_string(), -1.0),
                ("k".to_string(), 0.375),
            ]
        );
        // a=1, b=0.25, k=1 -> raw 2 - 1 + 1.5 = 2.5 > 0; normalised 0.5 - 0.25 + 0.375 = 0.625 > 0.
        let raw: f64 = 2.0 * 1.0 + -4.0 * 0.25 + 1.5;
        let norm: f64 = 0.5 * 1.0 + -1.0 * 0.25 + 0.375;
        assert!(raw > 0.0 && norm > 0.0);
        // a=0, b=1, k=1 -> raw -4 + 1.5 = -2.5; normalised -1 + 0.375 < 0.
        let (raw2, norm2): (f64, f64) = (-4.0 * 1.0 + 1.5 * 1.0, -1.0 * 1.0 + 0.375 * 1.0);
        assert!(raw2 < 0.0 && norm2 < 0.0);
    }

    #[test]
    fn normalised_refusals() {
        let c = sample();
        assert!(normalised_condition(&c, "a").is_none()); // not IF
        assert!(normalised_condition(&c, "missing").is_none());
        let mut empty = sample();
        empty.synapses.clear();
        assert!(normalised_condition(&empty, "if").is_none());
        let mut zero = sample();
        zero.synapses = vec![syn("a", "if", 0.0, Some("condition"))];
        assert!(normalised_condition(&zero, "if").is_none());
        let mut inf = sample();
        inf.synapses = vec![syn("a", "if", f64::INFINITY, Some("condition"))];
        assert!(normalised_condition(&inf, "if").is_none());
    }

    fn if_creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
        let mut all = neurons;
        all.push(neuron("hidden", "if", 0.0, Some("IF")));
        CreatureExport {
            neurons: all,
            synapses,
            input: 0,
            output: 0,
            semantic_version: None,
            forward_only: false,
            memetic: None,
        }
    }

    fn assert_pairs(actual: &[(String, f64)], expected: &[(&str, f64)]) {
        assert_eq!(actual.len(), expected.len());
        for ((u, c), (eu, ec)) in actual.iter().zip(expected) {
            assert_eq!(u, eu);
            assert!((c - ec).abs() <= 1e-12, "{u}: {c} != {ec}");
        }
    }

    #[test]
    fn tiny_valid_factor_keeps_representable_coefficient() {
        // 2^-64 passes validate_condition_factor; 1.0 / 2^-64 = 2^64 is far past
        // i64::MAX, but 1.0 is exactly on the grid (k = 2^64) and must stay 1.0.
        let tiny = 2.0_f64.powi(-64);
        assert!(validate_condition_factor(tiny).is_ok());
        assert_eq!(round_to_condition_grid(1.0, tiny), 1.0);
        assert_eq!(round_to_condition_grid(-1.0, tiny), -1.0);
        assert_eq!(round_to_condition_grid(0.75, tiny), 0.75);
        assert!(on_condition_grid(1.0, tiny));
        assert!(on_condition_grid(-1.0, tiny));
    }

    #[test]
    fn large_finite_threshold_is_not_clamped() {
        for factor in CONDITION_QUANTISE_FACTORS {
            for x in [1e30, -1e30, 1e300, -1e300, f64::MAX, -f64::MAX] {
                assert_eq!(round_to_condition_grid(x, factor), x, "x={x} f={factor}");
                assert!(on_condition_grid(x, factor), "x={x} f={factor}");
            }
        }
    }

    #[test]
    fn rounding_is_unchanged_just_below_the_exact_limit() {
        // 2^51 + 0.3 is representable; with factor 1.0 it rounds to 2^51.
        let base = 2.0_f64.powi(51);
        assert_eq!(round_to_condition_grid(base + 0.25, 1.0), base);
        assert_eq!(round_to_condition_grid(-(base + 0.25), 1.0), -base);
    }

    #[test]
    fn rounding_ignores_invalid_factor() {
        assert_eq!(round_to_condition_grid(0.3, 0.0), 0.3);
        assert_eq!(round_to_condition_grid(0.3, -0.1), 0.3);
        assert_eq!(round_to_condition_grid(0.3, f64::NAN), 0.3);
    }

    #[test]
    fn zero_bias_constant_term_is_zero() {
        let c = if_creature(
            vec![
                neuron("hidden", "a", 0.0, None),
                neuron("hidden", "b", 0.0, None),
                neuron("constant", "c", 0.0, None),
            ],
            vec![
                syn("a", "if", 0.5, Some("condition")),
                syn("b", "if", 0.3, Some("condition")),
                syn("c", "if", 2.0, Some("condition")),
            ],
        );
        assert_pairs(
            &condition_terms(&c, "if"),
            &[("a", 0.5), ("b", 0.3), ("c", 0.0)],
        );
        assert_pairs(
            &normalised_condition(&c, "if").unwrap(),
            &[("a", 1.0), ("b", 0.6), ("c", 0.0)],
        );
    }

    #[test]
    fn threshold_may_exceed_one() {
        let c = if_creature(
            vec![
                neuron("hidden", "a", 0.0, None),
                neuron("constant", "c", 1.0, None),
            ],
            vec![
                syn("a", "if", 0.5, Some("condition")),
                syn("c", "if", 3.75, Some("condition")),
            ],
        );
        assert_pairs(
            &normalised_condition(&c, "if").unwrap(),
            &[("a", 1.0), ("c", 7.5)],
        );
    }

    #[test]
    fn constants_only_falls_back_to_all_terms() {
        let c = if_creature(
            vec![
                neuron("constant", "k1", 1.0, None),
                neuron("constant", "k2", 2.0, None),
            ],
            vec![
                syn("k1", "if", 2.0, Some("condition")),
                syn("k2", "if", -0.5, Some("condition")),
            ],
        );
        assert_pairs(
            &normalised_condition(&c, "if").unwrap(),
            &[("k1", 1.0), ("k2", -0.5)],
        );
    }

    #[test]
    fn only_zero_bias_constant_is_none() {
        let c = if_creature(
            vec![neuron("constant", "c", 0.0, None)],
            vec![syn("c", "if", 2.0, Some("condition"))],
        );
        assert!(normalised_condition(&c, "if").is_none());
    }

    #[test]
    fn non_finite_bias_constant_counts_as_plain_weight() {
        let c = if_creature(
            vec![
                neuron("hidden", "a", 0.0, None),
                neuron("constant", "k", f64::NAN, None),
            ],
            vec![
                syn("a", "if", 0.2, Some("condition")),
                syn("k", "if", 0.4, Some("condition")),
            ],
        );
        assert_pairs(&condition_terms(&c, "if"), &[("a", 0.2), ("k", 0.4)]);
        assert_pairs(
            &normalised_condition(&c, "if").unwrap(),
            &[("a", 0.5), ("k", 1.0)],
        );
    }
}
