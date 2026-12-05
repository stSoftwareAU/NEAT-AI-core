//! The whole-creature ABI must preserve the existing MCMC option, not silently
//! force the already-ported simplify-large-weights primitive to be greedy.
use neat_core::compact_creature_json;
use serde_json::{Value, json};

#[path = "common/compact_mcmc_fixture.rs"]
mod compact_mcmc_fixture;
use compact_mcmc_fixture::fixture;

#[test]
fn native_mcmc_is_lazy_and_preserves_the_input() {
    use neat_core::{CompactOptions, McmcAcceptance, compact_creature_with_mcmc_until};
    let creature: neat_core::CreatureExport = serde_json::from_value(fixture()).unwrap();
    let snapshot = creature.clone();
    let mut calls = 0;
    let mut uniform = || {
        calls += 1;
        0.0
    };
    let accepted = compact_creature_with_mcmc_until(
        &creature,
        &CompactOptions::default(),
        Some(McmcAcceptance {
            temperature: 1.0,
            uniform: &mut uniform,
        }),
        || false,
    )
    .unwrap();
    assert_eq!(calls, 1, "the frozen case has one non-improving proposal");
    assert_ne!(accepted.creature, snapshot);
    assert_eq!(creature, snapshot);

    let mut uniform = || panic!("greedy or expired calls must not draw");
    let greedy = compact_creature_with_mcmc_until(
        &creature,
        &CompactOptions::default(),
        Some(McmcAcceptance {
            temperature: f64::NAN,
            uniform: &mut uniform,
        }),
        || false,
    )
    .unwrap();
    assert_eq!(
        greedy,
        neat_core::compact_creature(&creature, &CompactOptions::default()).unwrap()
    );
    let expired = compact_creature_with_mcmc_until(
        &creature,
        &CompactOptions::default(),
        Some(McmcAcceptance {
            temperature: 1.0,
            uniform: &mut uniform,
        }),
        || true,
    );
    assert!(matches!(
        expired,
        Err(neat_core::CompactError::DeadlineExceeded { steps_completed: 0 })
    ));
}

fn answer(mode: &str, mcmc: Value) -> Value {
    serde_json::from_str(&compact_creature_json(
        &json!({
            "creature": fixture(), "mode": mode, "mcmc": mcmc,
        })
        .to_string(),
    ))
    .unwrap()
}

#[test]
fn safe_and_aggressive_accept_the_frozen_worsening_rescale() {
    for mode in ["safe", "aggressive"] {
        let accepted = answer(mode, json!({"temperature": 1.0, "draws": [0.0]}));
        assert_eq!(accepted["ok"], true, "{accepted}");
        let rescale = accepted["steps"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["rule"] == "simplifyLargeWeights")
            .expect("accepted rescale");
        assert_eq!(rescale["rescaledNeurons"], 1);
        let rejected = answer(mode, json!({"temperature": 1.0, "draws": [0.999999]}));
        assert_eq!(rejected["ok"], true, "{rejected}");
        assert!(
            !rejected["steps"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["rule"] == "simplifyLargeWeights")
        );
        assert_ne!(accepted["creature"], rejected["creature"]);
    }
}

#[test]
fn exhausted_mcmc_draws_refuse_the_whole_candidate() {
    let result = answer("safe", json!({"temperature": 1.0, "draws": []}));
    assert_eq!(result["ok"], false);
    assert_eq!(result["failure"]["reason"], "MCMC_DRAWS_EXHAUSTED");
    assert!(result.get("creature").is_none());
}

#[test]
fn non_positive_temperature_needs_no_draws() {
    for temperature in [0.0, -1.0] {
        let result = answer("safe", json!({"temperature": temperature, "draws": []}));
        assert_eq!(result["ok"], true, "{result}");
    }
}

#[test]
fn malformed_mcmc_is_refused_before_compaction() {
    for mcmc in [
        json!({"temperature": 1.0, "draws": [-0.1]}),
        json!({"temperature": 1.0, "draws": [1.0]}),
        json!({"temperature": 1.0, "draws": [0.0], "typo": true}),
    ] {
        let result = answer("safe", mcmc);
        assert_eq!(result["failure"]["reason"], "MALFORMED_REQUEST");
    }
    let result = answer("postPrune", json!({"temperature": 1.0, "draws": []}));
    assert_eq!(result["failure"]["reason"], "MALFORMED_REQUEST");
}
