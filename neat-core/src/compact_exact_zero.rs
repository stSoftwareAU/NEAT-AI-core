//! Narrow exact-zero finalisation (Issue #967; NEAT-AI #4266).
//!
//! The `exactZero` compact mode runs exactly two rules and nothing else:
//!
//! 1. the narrow zero-weight prune — [`prune_zero_weight_synapses_with`](crate::compact_zero_weight::prune_zero_weight_synapses_with)
//!    under [`NarrowZeroWeightOptions`] with f32-underflow treated as exact
//!    zero and the caller's probe edges marked — then
//! 2. the Issue #894 fixed-point orphan cleanup —
//!    `cleanup_creature_with_tags_unchecked` followed by the validated
//!    dead-subgraph removal (`prune_dead_subgraphs_validated`, crate-private)
//!    — which converts or removes every
//!    neuron the prune stranded, to a fixed point.
//!
//! It is the replacement for NEAT-AI `CreatureMutation.fix()`'s TypeScript
//! exact-zero filter and random inbound repair: it removes redundant exact
//! zeros, **never fabricates an edge** (Issue #908), keeps the `memetic`
//! record (rows for removed edges are pruned, the record itself survives),
//! and answers `noOp` on a clean creature. A refusal (a creature the cleanup
//! cannot exactly repair) is reported to the caller, never papered over.
//!
//! The activation runtime stores weights as `f32` ([`crate::network`] hot
//! weights), so a finite wire weight that underflows `f32` (for example
//! `1e-46`) is functionally an exact zero here.

use crate::compact_creature::{
    CompactRule, CompactStep, advance, frozen_gated_detached, frozen_gated_with_error, same_content,
};
use crate::compact_dead_subgraphs::{
    prune_dead_subgraphs_validated, prune_dead_subgraphs_validated_owned,
};
use crate::compact_tags::CompactionTags;
use crate::compact_zero_weight::{
    NarrowZeroWeightOptions, prune_zero_weight_synapses_with_unchecked,
};
use crate::creature::CreatureExport;
use crate::prune_cleanup::{
    CleanupError, CleanupOptions, SynapseKey, cleanup_creature_moving_memetic,
    cleanup_creature_with_tags_unchecked,
};

/// What [`finalise_exact_zero`] produced.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactZeroFinalise {
    /// The finalised creature. Equal to the input when `changed` is false.
    pub creature: CreatureExport,
    /// The steps the mode recorded (`zeroWeightPrune`, then `cleanup`).
    pub steps: Vec<CompactStep>,
    /// `true` when any rule changed the creature.
    pub changed: bool,
}

/// Run the narrow exact-zero finalisation (Issue #967).
///
/// `probes` are the caller-marked temporary edges; a key matching no edge is
/// ignored. The result is the input unchanged when nothing needed doing, and
/// a `noOp` answer carries the original bytes.
///
/// # Errors
///
/// Returns the [`CleanupError`] when the cleanup cannot exactly repair the
/// creature — a refusal the caller must surface, not skip.
pub fn finalise_exact_zero(
    creature: &CreatureExport,
    probes: &[SynapseKey],
    tags: &mut CompactionTags,
) -> Result<ExactZeroFinalise, CleanupError> {
    let working = creature.without_memetic_history().into_owned();
    let mut result = finalise_exact_zero_owned(working, probes, tags)?;
    result.creature.restore_memetic_history(creature);
    Ok(result)
}

/// The JSON request already owns its record; keep it through no-op finalisation.
pub(crate) fn finalise_exact_zero_owned(
    mut current: CreatureExport,
    probes: &[SynapseKey],
    tags: &mut CompactionTags,
) -> Result<ExactZeroFinalise, CleanupError> {
    let mut steps = Vec::new();
    tags.absorb_frozen_marks(&current);

    let prune = frozen_gated_detached::<CleanupError>(tags, &mut current, |current, _| {
        let prune = prune_zero_weight_synapses_with_unchecked(
            current,
            &NarrowZeroWeightOptions {
                f32_underflow_is_zero: true,
                probe_edges: probes.to_vec(),
            },
        );
        Ok(prune.changed().then_some(prune.creature))
    })?;
    let mut changed = false;
    if let Some(next) = prune {
        advance(
            &mut steps,
            CompactRule::ZeroWeightPrune,
            &mut current,
            next,
            0,
        );
        changed = true;
    }

    // With nothing frozen, cleanup can own the current rows as well as history.
    // The structural comparison still ignores order; record-only pruning is a change.
    if tags.frozen_neurons.is_empty() && tags.frozen_synapses.is_empty() {
        let (cleaned, record_changed) = cleanup_creature_moving_memetic(&mut current, tags)?;
        let mut reachable = prune_dead_subgraphs_validated_owned(cleaned.creature);
        let record = reachable.memetic.take();
        let cleanup_changed = record_changed || !same_content(&current, &reachable);
        if cleanup_changed {
            reachable.memetic = record;
            advance(&mut steps, CompactRule::Cleanup, &mut current, reachable, 0);
            changed = true;
        } else {
            current.memetic = record;
        }
    } else {
        // Use the same frozen gate as canonical compaction. A frozen
        // neighbourhood must not prevent unrelated orphan/dead-subgraph cleanup.
        let whole = frozen_gated_with_error::<CleanupError>(tags, &current, |tags| {
            let outcome =
                cleanup_creature_with_tags_unchecked(&current, CleanupOptions::default(), tags)?;
            Ok(Some(prune_dead_subgraphs_validated_owned(outcome.creature)))
        })?;
        let reachable = match whole {
            Some(reachable) => reachable,
            None => {
                let orphans = frozen_gated_with_error::<CleanupError>(tags, &current, |tags| {
                    cleanup_creature_with_tags_unchecked(&current, CleanupOptions::default(), tags)
                        .map(|outcome| Some(outcome.creature))
                })?
                .unwrap_or_else(|| current.clone());
                frozen_gated_with_error::<CleanupError>(tags, &orphans, |_| {
                    Ok(Some(prune_dead_subgraphs_validated(&orphans)))
                })?
                .unwrap_or(orphans)
            }
        };
        if !same_content(&current, &reachable) {
            advance(&mut steps, CompactRule::Cleanup, &mut current, reachable, 0);
            changed = true;
        }
    }
    if changed {
        tags.apply_frozen_marks(&mut current);
        tags.retain_for(&current);
    }

    Ok(ExactZeroFinalise {
        creature: current,
        steps,
        changed,
    })
}

#[cfg(test)]
mod tests {
    use super::finalise_exact_zero;
    use crate::compact_tags::CompactionTags;
    use crate::creature::parse_creature_json;

    /// A minimal two-input one-output creature with one hidden and no zero edges.
    fn creature() -> crate::creature::CreatureExport {
        parse_creature_json(
            r#"{
            "input":2,"output":1,"forwardOnly":true,
            "neurons":[
              {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
              {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
            ],
            "synapses":[
              {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
              {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
            ]
          }"#,
        )
        .expect("fixture parses")
    }

    /// The same creature with an exact-zero inbound edge on the hidden, kept
    /// in canonical `(from, to, type)` order.
    fn creature_with_zero_edge() -> crate::creature::CreatureExport {
        let mut creature = creature();
        creature.synapses.insert(
            1,
            crate::creature::SynapseExport {
                from_uuid: "input-1".to_string(),
                to_uuid: "h-1".to_string(),
                weight: 0.0,
                synapse_type: None,
                frozen: None,
            },
        );
        creature
    }

    #[test]
    fn clean_creature_is_no_op() {
        let creature = creature();
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(!result.changed);
        assert_eq!(result.creature, creature);
        assert!(result.steps.is_empty());
    }

    #[test]
    fn removes_exact_zeros_and_keeps_memetic() {
        let mut creature = creature_with_zero_edge();
        creature.memetic = Some(
            serde_json::from_value(serde_json::json!({
                "generation": 3,
                "weights": [
                    { "fromUUID": "input-0", "toUUID": "h-1", "weight": 1.0 },
                    { "fromUUID": "input-1", "toUUID": "h-1", "weight": 0.0 }
                ],
            }))
            .expect("memetic parses"),
        );
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(result.changed);
        assert_eq!(result.creature.synapses.len(), 2);
        assert!(
            result
                .creature
                .synapses
                .iter()
                .all(|s| s.weight != 0.0 && !(s.weight as f32 == 0.0))
        );
        let memetic = result.creature.memetic.as_ref().expect("record kept");
        assert_eq!(memetic.extra["generation"], 3);
    }

    #[test]
    fn f32_underflow_counts_as_exact_zero() {
        let mut creature = creature_with_zero_edge();
        creature.synapses[1].weight = 1e-46;
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(result.changed);
        assert_eq!(result.creature.synapses.len(), 2);
        assert!(
            result
                .creature
                .synapses
                .iter()
                .all(|s| s.weight != 0.0 && !(s.weight as f32 == 0.0))
        );
    }

    #[test]
    fn idempotent_second_call() {
        let creature = creature_with_zero_edge();
        let mut tags = CompactionTags::default();
        let once = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        let mut tags = CompactionTags::default();
        let twice = finalise_exact_zero(&once.creature, &[], &mut tags).expect("finalises");
        assert!(!twice.changed);
        assert_eq!(twice.creature, once.creature);
    }

    #[test]
    fn frozen_zero_probe_stays_while_unfrozen_zero_is_removed() {
        let creature = parse_creature_json(
            r#"{
                "input":3,"output":1,"forwardOnly":true,
                "neurons":[
                    {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
                    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
                ],
                "synapses":[
                    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
                    {"weight":0.0,"fromUUID":"input-1","toUUID":"h-1","frozen":true},
                    {"weight":0.0,"fromUUID":"input-2","toUUID":"h-1"},
                    {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
                ]
            }"#,
        )
        .expect("fixture parses");
        let probe = crate::prune_cleanup::SynapseKey {
            from_uuid: "input-1".to_string(),
            to_uuid: "h-1".to_string(),
            role: crate::SynapseType::Standard,
        };
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[probe], &mut tags).expect("finalises");
        assert!(result.changed);
        assert_eq!(result.creature.synapses.len(), 3);
        assert!(
            result
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-1" && s.is_frozen())
        );
        assert!(
            !result
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-2")
        );
        crate::frozen_topology::check_frozen_topology(&creature, &result.creature)
            .expect("frozen topology stays");
    }

    #[test]
    fn negative_zero_is_an_exact_zero() {
        let mut creature = creature_with_zero_edge();
        creature.synapses[1].weight = -0.0;
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(result.changed);
        assert_eq!(result.creature.synapses.len(), 2);
    }

    #[test]
    fn non_finite_weight_is_removed_as_repair() {
        let mut creature = creature_with_zero_edge();
        creature.synapses[1].weight = f64::INFINITY;
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(result.changed);
        assert_eq!(result.creature.synapses.len(), 2);
    }

    /// An output whose only inbound edge is an exact zero keeps that edge
    /// unless the caller marks it a probe — a zero term adds nothing to the
    /// sum, so the caller-owned probe goes and the output reads its bias.
    #[test]
    fn probe_removes_output_last_inbound_zero() {
        let mut creature = creature();
        creature.synapses = vec![crate::creature::SynapseExport {
            from_uuid: "input-0".to_string(),
            to_uuid: "output-0".to_string(),
            weight: 0.0,
            synapse_type: None,
            frozen: None,
        }];
        let mut tags = CompactionTags::default();
        let guarded = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert_eq!(guarded.creature.synapses.len(), 1, "guard keeps the edge");
        let probe = crate::prune_cleanup::SynapseKey {
            from_uuid: "input-0".to_string(),
            to_uuid: "output-0".to_string(),
            role: crate::SynapseType::Standard,
        };
        let mut tags = CompactionTags::default();
        let probed = finalise_exact_zero(&creature, &[probe], &mut tags).expect("finalises");
        assert!(probed.changed);
        assert!(
            probed.creature.synapses.is_empty(),
            "marked probe goes even as the last inbound"
        );
    }

    /// A zero term into a `MINIMUM` counts, so a marked probe there stays:
    /// removing it would change the aggregate the accepted creature computes.
    #[test]
    fn probe_into_minimum_stays() {
        let creature = parse_creature_json(
            r#"{
            "input":1,"output":1,"forwardOnly":true,
            "neurons":[
              {"type":"hidden","uuid":"h-1","bias":0.0,"squash":"MINIMUM"},
              {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
            ],
            "synapses":[
              {"weight":0.0,"fromUUID":"input-0","toUUID":"h-1"},
              {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
            ]
          }"#,
        )
        .expect("fixture parses");
        let probe = crate::prune_cleanup::SynapseKey {
            from_uuid: "input-0".to_string(),
            to_uuid: "h-1".to_string(),
            role: crate::SynapseType::Standard,
        };
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[probe], &mut tags).expect("finalises");
        assert_eq!(result.creature.synapses.len(), 2, "zero MINIMUM term stays");
    }

    /// The last edge of an `IF` role stays, probe or not — validation rule 12
    /// requires one edge per role and the mode never returns an invalid creature.
    #[test]
    fn if_last_role_edge_stays() {
        let creature = parse_creature_json(
            r#"{
            "input":1,"output":1,"forwardOnly":true,
            "neurons":[
              {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
              {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
            ],
            "synapses":[
              {"weight":0.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
              {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"positive"},
              {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"negative"},
              {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
            ]
          }"#,
        )
        .expect("fixture parses");
        let probe = crate::prune_cleanup::SynapseKey {
            from_uuid: "input-0".to_string(),
            to_uuid: "if-1".to_string(),
            role: crate::SynapseType::Condition,
        };
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[probe], &mut tags).expect("finalises");
        assert_eq!(
            result
                .creature
                .synapses
                .iter()
                .filter(|s| s.synapse_type.as_deref() == Some("condition"))
                .count(),
            1,
            "the last condition edge stays (rule 12)"
        );
    }

    /// A multi-hop orphan cascade: pruning the zero edge leaves `h-1` with no
    /// outward edge, and removing `h-1` deletes `h-0`'s only outward edge, so
    /// the fixed-point cleanup removes `h-0` too — no edge is fabricated.
    /// `h-2`, fed only by the pruned edge, becomes the canonical bias-1
    /// support constant with its outward weight rescaled to `squash(bias)`.
    #[test]
    fn multi_hop_orphan_cascade() {
        let creature = parse_creature_json(
            r#"{
            "input":2,"output":1,"forwardOnly":true,
            "neurons":[
              {"type":"hidden","uuid":"h-0","bias":0.0,"squash":"LOGISTIC"},
              {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
              {"type":"hidden","uuid":"h-2","bias":0.2,"squash":"LOGISTIC"},
              {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
            ],
            "synapses":[
              {"weight":1.0,"fromUUID":"input-0","toUUID":"h-0"},
              {"weight":1.0,"fromUUID":"h-0","toUUID":"h-1"},
              {"weight":0.0,"fromUUID":"h-1","toUUID":"h-2"},
              {"weight":1.0,"fromUUID":"h-2","toUUID":"output-0"},
              {"weight":1.0,"fromUUID":"input-1","toUUID":"output-0"}
            ]
          }"#,
        )
        .expect("fixture parses");
        let mut tags = CompactionTags::default();
        let result = finalise_exact_zero(&creature, &[], &mut tags).expect("finalises");
        assert!(result.changed);
        assert!(result.creature.synapses.iter().all(|s| s.weight != 0.0));
        let uuids: Vec<&str> = result
            .creature
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect();
        assert!(
            !uuids.contains(&"h-0"),
            "h-0 lost its only outward edge via h-1's removal"
        );
        assert!(
            !uuids.contains(&"h-1"),
            "h-1 was stranded by the zero prune"
        );
        let h2 = result
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == "h-2")
            .expect("h-2 survives as the support constant");
        assert_eq!(h2.neuron_type, "constant");
        assert_eq!(h2.bias, 1.0, "bias-1 support constant");
        assert_eq!(
            result
                .steps
                .iter()
                .map(|s| s.rule.name())
                .collect::<Vec<_>>(),
            ["zeroWeightPrune", "cleanup"]
        );
    }
}
