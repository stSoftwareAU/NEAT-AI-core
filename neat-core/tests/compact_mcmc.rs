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

/// Issue #894: the fixed point repeats the safe sequence, but a call still
/// makes exactly **one** MCMC proposal round — only the first pass draws. The
/// frozen case has one worsening proposal, so a rejecting draw is consumed
/// once; a later pass must not re-propose and re-draw the rescale it rejected,
/// which would both raise the chance a worsening rescale is accepted and
/// exhaust a host's finite draw list.
#[test]
fn a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale() {
    use neat_core::{
        CompactMode, CompactOptions, McmcAcceptance, compact_creature_with_mcmc_until,
    };
    let creature: neat_core::CreatureExport = serde_json::from_value(multi_pass_fixture()).unwrap();
    for mode in [
        CompactMode::Safe,
        CompactMode::Aggressive {
            weight_threshold: neat_core::AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: Vec::new(),
        },
    ] {
        let mut calls = 0;
        let mut uniform = || {
            calls += 1;
            0.999_999
        };
        let report = compact_creature_with_mcmc_until(
            &creature,
            &CompactOptions {
                mode: mode.clone(),
                feedback_loop: false,
            },
            Some(McmcAcceptance {
                temperature: 1.0,
                uniform: &mut uniform,
            }),
            || false,
        )
        .unwrap();
        // Guard against a vacuous pass: the fixture must need more than one
        // pass, or a per-pass draw could not show up as a second call.
        assert!(report.passes >= 2, "{mode:?}: passes = {}", report.passes);
        assert_eq!(calls, 1, "{mode:?}: one proposal round per call");
        assert!(
            !report
                .steps
                .iter()
                .any(|s| s.rule == neat_core::CompactRule::SimplifyLargeWeights),
            "{mode:?}: the rejected rescale is not applied by a later pass"
        );
    }

    // Over JSON a single rejecting draw is therefore enough: a per-pass
    // re-draw would run the list dry and refuse the whole candidate.
    for mode in ["safe", "aggressive"] {
        let result: Value = serde_json::from_str(&compact_creature_json(
            &json!({
                "creature": multi_pass_fixture(), "mode": mode,
                "mcmc": {"temperature": 1.0, "draws": [0.999999]},
            })
            .to_string(),
        ))
        .unwrap();
        assert_eq!(result["ok"], true, "{mode}: {result}");
        assert!(result["passes"].as_u64().unwrap() >= 2, "{result}");
    }
}

/// The frozen MCMC case plus the exposed-`IF` gadget of
/// `compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`
/// feeding `output-4`: a signed-zero edge makes `cond-1` a constant only after
/// pass 1's cleanup, so the constant `IF` collapses in a later pass. The
/// worsening rescale of `hidden-0` is untouched by the gadget.
fn multi_pass_fixture() -> Value {
    let mut creature = fixture();
    let neurons = creature["neurons"].as_array_mut().unwrap();
    neurons.insert(
        1,
        json!({"uuid": "cond-1", "type": "hidden", "squash": "IDENTITY", "bias": 1.0}),
    );
    neurons.insert(
        2,
        json!({"uuid": "if-1", "type": "hidden", "squash": "IF", "bias": 0.0}),
    );
    let synapses = creature["synapses"].as_array_mut().unwrap();
    for edge in [
        json!({"fromUUID": "input-0", "toUUID": "cond-1", "weight": 0.0}),
        json!({"fromUUID": "cond-1", "toUUID": "if-1", "weight": 1.0, "type": "condition"}),
        json!({"fromUUID": "input-0", "toUUID": "if-1", "weight": 1.0, "type": "positive"}),
        json!({"fromUUID": "input-0", "toUUID": "if-1", "weight": 2.0, "type": "negative"}),
        json!({"fromUUID": "if-1", "toUUID": "output-4", "weight": 1.0}),
    ] {
        synapses.push(edge);
    }
    creature
}
