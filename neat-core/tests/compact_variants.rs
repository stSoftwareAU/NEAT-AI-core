//! A shared safe pass must produce the same independent canonical reports.
use neat_core::compact_creature_json;
use serde_json::{Value, json};
#[path = "common/compact_mcmc_fixture.rs"]
mod compact_mcmc_fixture;
fn call(request: &Value) -> Value {
    serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
}
#[test]
fn variants_match_separate_reports_across_recorded_safe_cases() {
    let records: Vec<Value> =
        serde_json::from_str(include_str!("golden/compact_wasm_parity.json")).unwrap();
    let mut checked = 0;
    for record in records {
        let mut request = record["request"].clone();
        if !matches!(request["mode"].as_str(), None | Some("safe" | "aggressive")) {
            continue;
        }
        request["mode"] = json!("safe");
        let mut safe_request = request.clone();
        safe_request
            .as_object_mut()
            .unwrap()
            .remove("weightThreshold");
        safe_request
            .as_object_mut()
            .unwrap()
            .remove("frozenSynapses");
        let safe = call(&safe_request);
        if safe["ok"] != true {
            continue;
        }
        request["mode"] = json!("aggressive");
        let aggressive = call(&request);
        request["mode"] = json!("variants");
        let both = call(&request);
        assert_eq!(both["ok"], true, "{}: {both}", record["name"]);
        assert_eq!(both["safe"], safe, "{} safe", record["name"]);
        assert_eq!(
            both["aggressive"], aggressive,
            "{} aggressive",
            record["name"]
        );
        checked += 1;
    }
    assert!(checked > 20, "exercise the frozen structural cases");
}
#[test]
fn variants_consume_only_one_supplied_mcmc_stream_and_refuse_exhaustion() {
    let mut request = json!({"mode":"variants","creature":compact_mcmc_fixture::fixture(),"mcmc":{"temperature":1.0,"draws":[0.0]}});
    let both = call(&request);
    assert_eq!(both["ok"], true, "{both}");
    assert_eq!(both["safe"]["outcome"], "changed");
    assert_eq!(both["aggressive"]["ok"], true);
    request["mcmc"]["draws"] = json!([]);
    let refused = call(&request);
    assert_eq!(refused["failure"]["reason"], "MCMC_DRAWS_EXHAUSTED");
    assert!(refused.get("safe").is_none());
}

#[test]
fn native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires() {
    use neat_core::compact_creature::{CompactError, compact_creature_variants_until};
    use neat_core::compact_simplify_large_weights::McmcAcceptance;
    use neat_core::compact_tags::CompactionTags;
    let creature: neat_core::CreatureExport =
        serde_json::from_value(compact_mcmc_fixture::fixture()).unwrap();
    let tags = CompactionTags::default();
    let snapshot = creature.clone();
    let mut draws = 0;
    let mut uniform = || {
        draws += 1;
        0.0
    };
    // Issue #894: the safe stage iterates to stability, consulting the
    // deadline once per rule per pass (10 consults a pass). Learn the
    // fixture's safe pass count with an unlimited budget, then expire one
    // consult into the aggressive continuation.
    // The probe must replay the same MCMC acceptance — with it the rescale
    // happens (one draw) and the safe stage may need a different number of
    // passes than without it.
    let mut probe_draws = 0;
    let mut probe_uniform = || {
        probe_draws += 1;
        0.0
    };
    let mut probe_checks = 0;
    let probe = compact_creature_variants_until(
        &creature,
        false,
        0.001,
        &[],
        Some(McmcAcceptance {
            temperature: 1.0,
            uniform: &mut probe_uniform,
        }),
        &tags,
        || {
            probe_checks += 1;
            false
        },
    )
    .unwrap();
    let safe_consults = 10 * probe.safe.passes;
    let mut checks = 0;
    let both = compact_creature_variants_until(
        &creature,
        false,
        0.001,
        &[],
        Some(McmcAcceptance {
            temperature: 1.0,
            uniform: &mut uniform,
        }),
        &tags,
        || {
            checks += 1;
            checks > safe_consults
        },
    )
    .unwrap();
    assert_eq!(draws, 1);
    assert_eq!(both.safe.outcome, neat_core::CompactOutcome::Changed);
    assert!(matches!(
        both.aggressive,
        Err(CompactError::DeadlineExceeded { .. })
    ));
    assert_eq!(creature, snapshot);
    assert_eq!(tags, CompactionTags::default());
    let expired =
        compact_creature_variants_until(&creature, false, 0.001, &[], None, &tags, || true);
    assert!(matches!(
        expired,
        Err(CompactError::DeadlineExceeded { steps_completed: 0 })
    ));
}

#[test]
fn noop_variants_preserve_the_callers_unmatched_sidecar_entries() {
    use neat_core::compact_tags::{CompactTag, CompactionTags};
    let creature: neat_core::CreatureExport = serde_json::from_value(json!({
        "input":1,"output":1,
        "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]
    }))
    .unwrap();
    let mut tags = CompactionTags::default();
    tags.neurons.insert(
        "detached".into(),
        vec![CompactTag {
            name: "lineage".into(),
            value: "retained".into(),
        }],
    );
    let both = neat_core::compact_creature_variants_until(
        &creature,
        false,
        0.001,
        &[],
        None,
        &tags,
        || false,
    )
    .unwrap();
    assert_eq!(both.safe.outcome, neat_core::CompactOutcome::NoOp);
    assert_eq!(both.safe_tags, tags);
    assert_eq!(
        both.aggressive.unwrap().outcome,
        neat_core::CompactOutcome::NoOp
    );
    assert_eq!(both.aggressive_tags, tags);
}

#[test]
fn variants_prune_a_tiny_edge_when_the_safe_report_is_a_no_op() {
    // Issue #895: the aggressive report no longer waits for a safe change.
    let creature: neat_core::CreatureExport = serde_json::from_value(json!({
        "input":2,"output":1,
        "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0},{"fromUUID":"input-1","toUUID":"output-0","weight":1e-6}]
    }))
    .unwrap();
    let both = neat_core::compact_creature_variants_until(
        &creature,
        false,
        0.001,
        &[],
        None,
        &neat_core::compact_tags::CompactionTags::default(),
        || false,
    )
    .unwrap();
    assert_eq!(both.safe.outcome, neat_core::CompactOutcome::NoOp);
    assert_eq!(both.safe.creature, creature);
    let aggressive = both.aggressive.unwrap();
    assert_eq!(aggressive.outcome, neat_core::CompactOutcome::Changed);
    assert!(
        aggressive
            .steps
            .iter()
            .any(|step| step.rule == neat_core::CompactRule::AggressivePrune)
    );
    assert_eq!(aggressive.creature.synapses.len(), 1);
}
