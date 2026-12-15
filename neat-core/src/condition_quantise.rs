//! Numerical convention for quantising IF-neuron condition coefficients
//! (NEAT-AI-Lamarck #320).
//!
//! An IF neuron takes the positive branch when the sum of its
//! `synapse_type == "condition"` inputs is strictly positive
//! (`network.rs`, `SquashType::If`: `if condition_sum > 0.0`). The IF neuron's
//! own bias is added to the *chosen branch* only; it is not part of the
//! predicate. A constant neuron's activation is its bias
//! (`network.rs`, `if neuron.is_constant`), so a condition edge from a constant
//! contributes `weight * bias`.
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

/// Rounds `x` to the nearest `k * factor` (ties away from zero, as
/// [`f64::round`]). Non-finite input is returned unchanged.
pub fn round_to_condition_grid(x: f64, factor: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let k = (x / factor).round() as i64;
    k as f64 * factor
}

/// Whether `x` already sits on the grid, within `1e-9 * max(1, |x|)`.
pub fn on_condition_grid(x: f64, factor: f64) -> bool {
    (x - round_to_condition_grid(x, factor)).abs() <= 1e-9 * x.abs().max(1.0)
}

/// Effective coefficients of the IF neuron's condition inputs, as
/// `(source uuid, coefficient)` in synapse order. A constant-neuron source has
/// its weight multiplied by the constant's bias; the IF neuron's own bias is
/// excluded because it is not part of the predicate.
pub fn condition_terms(creature: &CreatureExport, neuron_uuid: &str) -> Vec<(String, f64)> {
    creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == neuron_uuid && s.synapse_type.as_deref() == Some("condition"))
        .map(|s| {
            let scale = creature
                .neurons
                .iter()
                .find(|n| n.uuid == s.from_uuid && n.neuron_type == "constant")
                .map_or(1.0, |n| n.bias);
            (s.from_uuid.clone(), s.weight * scale)
        })
        .collect()
}

/// [`condition_terms`] divided by the largest absolute coefficient. A positive
/// scale preserves the sign of the predicate sum. Returns `None` when the
/// neuron is not an IF neuron, has no condition terms, or the scale is zero or
/// non-finite.
pub fn normalised_condition(
    creature: &CreatureExport,
    neuron_uuid: &str,
) -> Option<Vec<(String, f64)>> {
    let neuron = creature.neurons.iter().find(|n| n.uuid == neuron_uuid)?;
    if neuron.squash.as_deref() != Some("IF") {
        return None;
    }
    let terms = condition_terms(creature, neuron_uuid);
    if terms.is_empty() {
        return None;
    }
    let scale = terms.iter().fold(0.0_f64, |m, (_, c)| m.max(c.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    Some(terms.into_iter().map(|(u, c)| (u, c / scale)).collect())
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
        }
    }

    fn syn(from: &str, to: &str, weight: f64, kind: Option<&str>) -> SynapseExport {
        SynapseExport {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
            weight,
            synapse_type: kind.map(str::to_string),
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
}
