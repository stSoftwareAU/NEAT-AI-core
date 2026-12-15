//! Frozen topology at the direct cleanup and score-verified entry points
//! (Issue #964).
//!
//! Every expected value is a literal worked out by hand from the fixture. Each
//! refusal has an unfrozen control, identical but for the mark, that succeeds
//! and rewrites: the mark is what holds the structure.

use neat_core::compact_tags::CompactionTags;
use neat_core::prune_cleanup::cleanup_creature_with_tags;
use neat_core::{
    CandidateScore, CleanupError, CleanupOptions, CompactMode, CompactOptions, CompactOutcome,
    CreatureExport, FrozenTopologyError, ScoreVerifiedOptions, SynapseKey, SynapseType,
    cleanup_creature, cleanup_creature_with, compact_creature, parse_creature_json,
    score_verified_prune,
};

/// `input-0 -> h-dead` goes nowhere (no path to an output); `input-0 ->
/// output-0` is the live path. Cleanup removes `h-dead` and its inward edge.
fn dead_end(neuron_mark: &str, synapse_mark: &str) -> CreatureExport {
    parse_creature_json(&format!(
        r#"{{
          "input":1,"output":1,"forwardOnly":true,
          "neurons":[
            {{"type":"hidden","uuid":"h-dead","bias":0.5,"squash":"IDENTITY"{neuron_mark}}},
            {{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}}
          ],
          "synapses":[
            {{"weight":1.0,"fromUUID":"input-0","toUUID":"h-dead"{synapse_mark}}},
            {{"weight":1.0,"fromUUID":"input-0","toUUID":"output-0"}}
          ]
        }}"#
    ))
    .expect("fixture parses")
}

const FROZEN: &str = r#","frozen":true"#;

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

#[test]
fn cleanup_creature_refuses_to_remove_a_frozen_dead_end_neuron() {
    let result = cleanup_creature(&dead_end(FROZEN, ""));
    match result {
        Err(CleanupError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid })) => {
            assert_eq!(uuid, "h-dead");
        }
        other => panic!("expected a frozen refusal, got {other:?}"),
    }
}

#[test]
fn cleanup_creature_removes_the_same_dead_end_neuron_when_unfrozen() {
    let outcome = cleanup_creature(&dead_end("", "")).expect("cleanup");
    assert_eq!(outcome.removed_neurons, vec!["h-dead".to_string()]);
    assert!(!has_neuron(&outcome.creature, "h-dead"));
    assert_eq!(outcome.creature.synapses.len(), 1);
}

#[test]
fn cleanup_creature_with_refuses_to_remove_a_frozen_synapse() {
    // Only the synapse into the dead end is frozen; the neuron is not.
    let result = cleanup_creature_with(&dead_end("", FROZEN), CleanupOptions::default());
    match result {
        Err(CleanupError::FrozenTopology(FrozenTopologyError::SynapseRemoved {
            from_uuid,
            to_uuid,
            role,
        })) => {
            assert_eq!(from_uuid, "input-0");
            assert_eq!(to_uuid, "h-dead");
            assert_eq!(role, None);
        }
        other => panic!("expected a frozen refusal, got {other:?}"),
    }
}

#[test]
fn cleanup_creature_with_rewrites_when_nothing_is_frozen() {
    let outcome =
        cleanup_creature_with(&dead_end("", ""), CleanupOptions::default()).expect("cleanup");
    assert!(outcome.changed);
    assert_eq!(outcome.creature.neurons.len(), 1);
}

#[test]
fn cleanup_creature_with_tags_honours_a_tag_only_frozen_neuron() {
    let mut tags = CompactionTags::default();
    tags.frozen_neurons.insert("h-dead".to_string());
    let result =
        cleanup_creature_with_tags(&dead_end("", ""), CleanupOptions::default(), &mut tags);
    match result {
        Err(CleanupError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid })) => {
            assert_eq!(uuid, "h-dead");
        }
        other => panic!("expected a frozen refusal, got {other:?}"),
    }
}

#[test]
fn cleanup_creature_with_tags_removes_the_neuron_without_the_tag() {
    let mut tags = CompactionTags::default();
    let outcome =
        cleanup_creature_with_tags(&dead_end("", ""), CleanupOptions::default(), &mut tags)
            .expect("cleanup");
    assert!(!has_neuron(&outcome.creature, "h-dead"));
}

#[test]
fn compaction_narrows_instead_of_refusing_a_frozen_dead_end_neuron() {
    for mode in [CompactMode::Safe, CompactMode::PostPrune] {
        let label = format!("{mode:?}");
        let report = compact_creature(
            &dead_end(FROZEN, ""),
            &CompactOptions {
                mode,
                feedback_loop: false,
            },
        )
        .expect("compaction narrows rather than refuses");
        assert!(has_neuron(&report.creature, "h-dead"), "{label}");
        assert!(
            report
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-0" && s.to_uuid == "h-dead"),
            "{label}"
        );
    }
}

/// Low-weight edges (1e-6) in five situations; the scorer prefers fewer
/// synapses.
///
/// - `h-src -> output-0`: its source `h-src` is struct-frozen.
/// - `input-1 -> h-dst`: its target `h-dst` is struct-frozen.
/// - `input-3 -> output-0`: touches nothing frozen (the control).
/// - `input-4 -> output-0`: carries its own `frozen` mark.
fn low_weight_fixture() -> CreatureExport {
    parse_creature_json(
        r#"{
          "input":5,"output":1,"forwardOnly":true,
          "neurons":[
            {"type":"hidden","uuid":"h-src","bias":0.0,"squash":"IDENTITY","frozen":true},
            {"type":"hidden","uuid":"h-dst","bias":0.0,"squash":"IDENTITY","frozen":true},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
          ],
          "synapses":[
            {"weight":1.0,"fromUUID":"input-0","toUUID":"output-0"},
            {"weight":1.0,"fromUUID":"input-0","toUUID":"h-src"},
            {"weight":1e-6,"fromUUID":"h-src","toUUID":"output-0"},
            {"weight":1e-6,"fromUUID":"input-1","toUUID":"h-dst"},
            {"weight":1.0,"fromUUID":"input-2","toUUID":"h-dst"},
            {"weight":1.0,"fromUUID":"h-dst","toUUID":"output-0"},
            {"weight":1e-6,"fromUUID":"input-3","toUUID":"output-0"},
            {"weight":1e-6,"fromUUID":"input-4","toUUID":"output-0","frozen":true}
          ]
        }"#,
    )
    .expect("fixture parses")
}

fn edge(from: &str, to: &str) -> SynapseKey {
    SynapseKey {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        role: SynapseType::Standard,
    }
}

#[test]
fn score_verified_prune_spares_struct_frozen_structure_and_removes_the_control() {
    let input = low_weight_fixture();
    let options = ScoreVerifiedOptions {
        weight_threshold: 1e-3,
        frozen_synapses: vec![],
        feedback_loop: false,
    };
    let mut tags = CompactionTags::default();
    let report = score_verified_prune::<std::convert::Infallible>(
        &input,
        &options,
        &mut tags,
        |c| {
            Ok(CandidateScore {
                score: -(c.synapses.len() as f64),
                out_of_sample: None,
            })
        },
        || false,
    )
    .expect("score-verified prune");

    assert_eq!(report.outcome, CompactOutcome::Changed);
    // Only the control edge is removed.
    assert_eq!(report.accepted, vec![edge("input-3", "output-0")]);
    assert_eq!(report.creature.synapses.len(), 7);
    let kept = |from: &str, to: &str| {
        report
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == from && s.to_uuid == to)
    };
    assert!(kept("h-src", "output-0"), "edge from a frozen source");
    assert!(kept("input-1", "h-dst"), "edge into a frozen target");
    assert!(kept("input-4", "output-0"), "edge with its own frozen mark");
    assert!(!kept("input-3", "output-0"), "the control is removed");
    assert!(has_neuron(&report.creature, "h-src"));
    assert!(has_neuron(&report.creature, "h-dst"));
}
