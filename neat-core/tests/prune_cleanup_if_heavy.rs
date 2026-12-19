//! Cleanup on a fleet-sized `IF`-heavy creature (NEAT-AI#4281, #4283).
//!
//! The production creatures that froze NEAT-AI's main thread carry ~9k `IF`
//! neurons and ~64k synapses. This suite runs cleanup on that size class —
//! the generator `benches/if_repair_cleanup.rs` times — and derives what each
//! policy must report from how the creature was built, so the indexed `IF`
//! repair is checked at the scale it exists for. The exhaustive differential
//! against the pre-change scan lives beside the engine
//! (`src/prune_cleanup/if_repair_index_tests.rs`).

#[path = "common/if_heavy_scale.rs"]
mod if_heavy_scale;
use if_heavy_scale::{
    DECIDING_CONSTANT, FLEET_SCALE, FLEET_SCALE_BROKEN, FLEET_SCALE_DECIDED, build, if_count,
    is_decided,
};

use neat_core::{CleanupOptions, IfRepair, StaticIfRewrite, SynapseType, cleanup_creature_with};

fn options(if_repair: IfRepair) -> CleanupOptions {
    CleanupOptions {
        if_repair,
        ..CleanupOptions::default()
    }
}

/// The `IF`s [`FLEET_SCALE_BROKEN`] builds without a negative arm, in listing
/// order: every `broken_stride`-th one.
fn broken_ifs() -> Vec<String> {
    (0..FLEET_SCALE_BROKEN.ifs)
        .step_by(FLEET_SCALE_BROKEN.broken_stride)
        .map(|k| format!("if-{k}"))
        .collect()
}

#[test]
fn the_fleet_scale_creature_has_the_production_shape() {
    let creature = build(&FLEET_SCALE);
    assert_eq!(if_count(&creature), FLEET_SCALE.ifs);
    assert_eq!(
        creature.neurons.len(),
        FLEET_SCALE.hidden + FLEET_SCALE.ifs + FLEET_SCALE.outputs
    );
    // Three inputs per hidden neuron, condition + positive + negative per `IF`,
    // the extra arms, and one output edge per hidden and per `IF` neuron.
    let expected_synapses = 3 * FLEET_SCALE.hidden
        + 3 * FLEET_SCALE.ifs
        + FLEET_SCALE.extra_arms
        + FLEET_SCALE.hidden
        + FLEET_SCALE.ifs;
    assert_eq!(creature.synapses.len(), expected_synapses);
    assert_eq!(expected_synapses, 64_000);
}

#[test]
fn a_whole_fleet_scale_creature_keeps_every_if_and_settles_to_a_no_op() {
    for if_repair in [IfRepair::Downgrade, IfRepair::Rewrite] {
        let first = cleanup_creature_with(&build(&FLEET_SCALE), options(if_repair))
            .expect("the generated creature cleans");
        assert!(first.downgraded_if_neurons.is_empty(), "{if_repair:?}");
        assert!(first.static_if_neurons.is_empty(), "{if_repair:?}");
        assert!(first.restored_if_roles.is_empty(), "{if_repair:?}");
        assert_eq!(if_count(&first.creature), FLEET_SCALE.ifs, "{if_repair:?}");

        let again = cleanup_creature_with(&first.creature, options(if_repair))
            .expect("the fixed point cleans");
        assert!(!again.changed, "{if_repair:?}: a fixed point is a no-op");
        assert_eq!(again.creature, first.creature, "{if_repair:?}");
    }
}

#[test]
fn downgrade_retypes_exactly_the_ifs_built_without_a_negative_arm() {
    let outcome = cleanup_creature_with(&build(&FLEET_SCALE_BROKEN), options(IfRepair::Downgrade))
        .expect("the broken creature cleans");
    assert_eq!(outcome.downgraded_if_neurons, broken_ifs());
    assert_eq!(
        if_count(&outcome.creature),
        FLEET_SCALE_BROKEN.ifs - broken_ifs().len()
    );
}

#[test]
fn rewrite_restores_exactly_the_missing_negative_arms_in_listing_order() {
    let outcome = cleanup_creature_with(&build(&FLEET_SCALE_BROKEN), options(IfRepair::Rewrite))
        .expect("the broken creature cleans");
    let restored: Vec<(String, SynapseType)> = outcome
        .restored_if_roles
        .iter()
        .map(|key| (key.to_uuid.clone(), key.role))
        .collect();
    let expected: Vec<(String, SynapseType)> = broken_ifs()
        .into_iter()
        .map(|uuid| (uuid, SynapseType::Negative))
        .collect();
    assert_eq!(restored, expected);
    assert!(outcome.static_if_neurons.is_empty());
    assert_eq!(if_count(&outcome.creature), FLEET_SCALE_BROKEN.ifs);
}

#[test]
fn rewrite_flattens_exactly_the_ifs_the_constant_decides_each_to_its_weights_branch() {
    let creature = build(&FLEET_SCALE_DECIDED);
    // The condition sum of a decided `IF` is `1 · w` for its one condition
    // edge from the constant (bias `1`), and `IF` takes its positive branch
    // exactly when that sum is `> 0`. Every weight has magnitude >= 0.05, so
    // its sign is the branch.
    let expected: Vec<StaticIfRewrite> = (0..FLEET_SCALE_DECIDED.ifs)
        .filter(|&k| is_decided(&FLEET_SCALE_DECIDED, k))
        .map(|k| {
            let uuid = format!("if-{k}");
            let weight = creature
                .synapses
                .iter()
                .find(|s| s.from_uuid == DECIDING_CONSTANT && s.to_uuid == uuid)
                .expect("a decided IF reads the constant")
                .weight;
            let branch = if weight > 0.0 {
                SynapseType::Positive
            } else {
                SynapseType::Negative
            };
            StaticIfRewrite { uuid, branch }
        })
        .collect();
    assert_eq!(expected.len(), FLEET_SCALE_DECIDED.ifs.div_ceil(3));
    // Both branches occur, so neither half of the rule is checked vacuously.
    assert!(expected.iter().any(|r| r.branch == SynapseType::Positive));
    assert!(expected.iter().any(|r| r.branch == SynapseType::Negative));

    let outcome = cleanup_creature_with(&creature, options(IfRepair::Rewrite))
        .expect("the decided creature cleans");
    assert_eq!(outcome.static_if_neurons, expected);
    assert!(outcome.restored_if_roles.is_empty());
    assert_eq!(
        if_count(&outcome.creature),
        FLEET_SCALE_DECIDED.ifs - expected.len()
    );
    // The constant fed only the decided conditions, so it went with them.
    assert!(
        outcome
            .creature
            .neurons
            .iter()
            .all(|n| n.uuid != DECIDING_CONSTANT)
    );
}
