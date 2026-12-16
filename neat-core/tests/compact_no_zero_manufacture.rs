//! Issue #908: no successful compaction operation may manufacture an exact
//! signed-zero synapse. Table-driven over every compaction mode and the direct
//! primitives, on adversarial inputs (weight cancellation, signed zero, f32
//! underflow, stranded hidden neurons, short `IF` roles, read-late feeds).
//!
//! Issue #909 extends the table to every remaining public creature-rewriting
//! entry point: the standalone `compact_creature_json` modes, role repair and
//! cleanup, the narrow prunes and removals, the single-rule primitives, the
//! host-driven range-based rewrites and `score_verified_prune`.

use std::collections::BTreeMap;

use neat_core::compact_dead_subgraphs::prune_dead_subgraphs;
use neat_core::compact_duplicate_synapses::{merge_duplicate_synapses, repair_inward_synapses};
use neat_core::compact_remove_neuron::remove_hidden_neuron;
use neat_core::compact_simplify::simplify_creature;
use neat_core::compact_tags::CompactionTags;
use neat_core::prune_cleanup::cleanup_orphaned_neurons;
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, AggregateBypassScope, CandidateScore, CleanupOptions,
    CompactMode, CompactOptions, CreatureExport, IfRepair, NarrowZeroWeightOptions, NeuronExport,
    ObservedRange, PruneStats, ScoreVerifiedOptions, SynapseExport, SynapseKey, bypass_complement,
    bypass_single_input_aggregates, cleanup_creature, cleanup_creature_with, collapse_constant_if,
    collapse_identity_target, compact_creature, compact_creature_json,
    drop_dominated_aggregate_inputs, drop_saturated_inputs, finalise_exact_zero, fold_constants,
    fold_flat_squashes, fold_identity_chain, merge_parallel_bridges, merge_redundant_constants,
    merge_shared_signature_neurons, parse_synapse_type, prune_neuron, prune_synapse,
    prune_zero_weight_synapses, prune_zero_weight_synapses_with, remove_backward_synapses,
    remove_neuron, remove_neuron_by_bias_fold, score_verified_prune, simplify_large_weights,
};

fn neuron(kind: &str, uuid: &str, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn edge(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn typed(from: &str, to: &str, weight: f64, role: &str) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    }
}

fn creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// The read-late fixture is recurrent: its back edge is legal only when the
/// creature is not forward-only.
fn recurrent(creature: &mut CreatureExport) {
    creature.forward_only = false;
}

/// The zero-weight edges of a creature, as `(from, to, role, bits)` rows.
fn zero_edges(creature: &CreatureExport) -> Vec<(String, String, String, u64)> {
    creature
        .synapses
        .iter()
        .filter(|s| s.weight == 0.0)
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone().unwrap_or_default(),
                s.weight.to_bits(),
            )
        })
        .collect()
}

/// Assert the result manufactures no zero edge the input did not already
/// carry: every zero row of the result is a zero row of the input.
fn assert_no_new_zero_edges(name: &str, input: &CreatureExport, result: &CreatureExport) {
    let before = zero_edges(input);
    for row in zero_edges(result) {
        assert!(
            before.contains(&row),
            "{name}: manufactured zero-weight edge {row:?}"
        );
    }
}

/// Every adversarial fixture: input creature plus the mode/primitives that
/// must not manufacture a zero edge.
fn cases() -> Vec<(&'static str, CreatureExport)> {
    vec![
        // Weight cancellation: merging the +1/-1 constants would produce a
        // zero-weight edge; the merge must decline instead.
        (
            "cancelling_constants",
            creature(
                vec![
                    neuron("hidden", "h", "IDENTITY", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "h", 0.5),
                    edge("input-1", "h", -0.5),
                    edge("h", "output-0", 1.0),
                ],
            ),
        ),
        // Exact signed zero stranding a hidden neuron.
        (
            "signed_zero_stranding",
            creature(
                vec![
                    neuron("hidden", "h-1", "IDENTITY", 0.0),
                    neuron("hidden", "h-2", "IDENTITY", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "h-1", 1.0),
                    edge("h-1", "h-2", -0.0),
                    edge("input-0", "h-2", 1.0),
                    edge("h-2", "output-0", 1.0),
                ],
            ),
        ),
        // f32 underflow: products of tiny weights round to zero; every
        // product-forming rewrite must decline rather than manufacture.
        (
            "underflowing_products",
            creature(
                vec![
                    neuron("hidden", "r", "IDENTITY", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![edge("input-0", "r", 1e-200), edge("r", "output-0", 1e-200)],
            ),
        ),
        // A hidden target stranded by a bias-fold removal: converts to a
        // constant, never a reconnect.
        (
            "stranded_bias_fold_target",
            creature(
                vec![
                    neuron("hidden", "removed", "IDENTITY", 0.0),
                    neuron("hidden", "target", "TANH", 0.5),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "removed", 1.0),
                    edge("removed", "target", 1.0),
                    edge("target", "output-0", 1.0),
                ],
            ),
        ),
        // A zero-inward hidden read through a back edge: fed by a unit-weight
        // edge from a zero-valued constant, never a zero-weight edge.
        {
            let mut recurrent_creature = creature(
                vec![
                    neuron("hidden", "h1", "IDENTITY", 0.0),
                    neuron("hidden", "h-z", "IDENTITY", 0.5),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "h1", 1.0),
                    edge("h1", "output-0", 1.0),
                    edge("h-z", "h1", 1.0),
                ],
            );
            recurrent(&mut recurrent_creature);
            ("read_late_zero_inward_hidden", recurrent_creature)
        },
        // An IF short a role: the Rewrite repair restores the role with a
        // unit-weight edge from a zero-valued constant.
        (
            "if_short_a_role",
            creature(
                vec![
                    neuron("hidden", "if-0", "IF", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    typed("input-0", "if-0", 1.0, "condition"),
                    typed("input-1", "if-0", 1.0, "positive"),
                    edge("if-0", "output-0", 1.0),
                ],
            ),
        ),
    ]
}

#[test]
fn every_compaction_mode_manufactures_no_zero_edge() {
    for (name, input) in cases() {
        let modes = [
            ("safe", CompactMode::Safe),
            (
                "aggressive",
                CompactMode::Aggressive {
                    weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
                    frozen_synapses: vec![],
                },
            ),
            ("postPrune", CompactMode::PostPrune),
        ];
        for (mode_name, mode) in modes {
            let report = compact_creature(
                &input,
                &CompactOptions {
                    mode,
                    feedback_loop: false,
                },
            )
            .unwrap_or_else(|error| panic!("{name}/{mode_name}: {error:?}"));
            assert_no_new_zero_edges(&format!("{name}/{mode_name}"), &input, &report.creature);
        }
    }
}

#[test]
fn the_direct_primitives_manufacture_no_zero_edge() {
    let mut checked = 0;
    for (name, input) in cases() {
        // fold_constants
        let folded = fold_constants(&input);
        assert_no_new_zero_edges(&format!("{name}/fold_constants"), &input, &folded.creature);
        checked += 1;
        // merge_redundant_constants
        let merged = merge_redundant_constants(&input);
        assert_no_new_zero_edges(&format!("{name}/merge_constants"), &input, &merged.creature);
        // merge_parallel_bridges
        if let Ok(bridges) = merge_parallel_bridges(&input) {
            assert_no_new_zero_edges(
                &format!("{name}/parallel_bridge"),
                &input,
                &bridges.creature,
            );
        }
        // fold_identity_chain
        let chain = fold_identity_chain(&input);
        assert_no_new_zero_edges(&format!("{name}/identity_chain"), &input, &chain.creature);
    }
    assert!(checked >= cases().len());

    // The bias-fold removal on the stranding fixture: the stranded hidden
    // becomes a constant and no edge is manufactured at all.
    let (_, input) = cases()
        .into_iter()
        .find(|(name, _)| *name == "stranded_bias_fold_target")
        .unwrap();
    let removed = remove_neuron_by_bias_fold(&input, "removed", 0.0)
        .unwrap()
        .unwrap();
    assert_no_new_zero_edges("stranded_bias_fold_target/remove_neuron", &input, &removed);
    assert!(
        removed.synapses.iter().all(|s| s.weight != 0.0),
        "the removal manufactures no zero edge at all"
    );
    assert!(
        removed
            .neurons
            .iter()
            .any(|n| n.uuid == "target" && n.neuron_type == "constant"),
        "the stranded hidden converts to a constant"
    );
}

/// The Rewrite repair restores an `IF` role with a unit-weight edge from a
/// zero-valued constant — the role's term reads `1.0 · 0.0`.
#[test]
fn the_if_role_restore_reads_zero_through_a_zero_valued_constant() {
    let (_, input) = cases()
        .into_iter()
        .find(|(name, _)| *name == "if_short_a_role")
        .unwrap();
    let outcome = cleanup_creature_with(
        &input,
        CleanupOptions {
            if_repair: IfRepair::Rewrite,
            splice_identity: false,
        },
    )
    .unwrap();
    assert_no_new_zero_edges("if_short_a_role/rewrite_cleanup", &input, &outcome.creature);
    let negative = outcome
        .creature
        .synapses
        .iter()
        .find(|s| s.to_uuid == "if-0" && s.synapse_type.as_deref() == Some("negative"))
        .expect("the negative role is restored");
    assert_eq!(negative.weight, 1.0);
    let support = outcome
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == negative.from_uuid)
        .unwrap();
    assert_eq!(support.neuron_type, "constant");
    assert_eq!(support.bias, 0.0);
}

/// Extra fixtures that arm the range-based and aggregate rewrites, which the
/// adversarial `cases()` never reach (they hold no aggregate or saturated
/// neuron). Used only by the Issue #909 sweep.
fn arming_cases() -> Vec<(&'static str, CreatureExport)> {
    vec![
        // A MAXIMUM with a single feed: the single-input bypass fires.
        (
            "single_input_maximum",
            creature(
                vec![
                    neuron("hidden", "mx", "MAXIMUM", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![edge("input-0", "mx", 0.5), edge("mx", "output-0", 1.0)],
            ),
        ),
        // A MAXIMUM whose constant feed dominates the [-1, 1] input.
        (
            "dominated_maximum",
            creature(
                vec![
                    neuron("constant", "k", "IDENTITY", 5.0),
                    neuron("hidden", "mx", "MAXIMUM", 0.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "mx", 1.0),
                    edge("k", "mx", 1.0),
                    edge("mx", "output-0", 1.0),
                ],
            ),
        ),
        // A ReLU that can never fire on [-1, 1] inputs: flat at zero.
        (
            "flat_relu",
            creature(
                vec![
                    neuron("hidden", "dead", "RELU", -10.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "dead", 1.0),
                    edge("input-1", "dead", 1.0),
                    edge("dead", "output-0", 1.0),
                ],
            ),
        ),
        // A TANH driven hard into saturation: the input cannot change it.
        (
            "saturated_tanh",
            creature(
                vec![
                    neuron("hidden", "sat", "TANH", 1000.0),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "sat", 0.001),
                    edge("input-1", "sat", 1.0),
                    edge("sat", "output-0", 1.0),
                ],
            ),
        ),
        // Two hidden neurons with identical signatures, and a duplicate edge.
        (
            "shared_signature_and_duplicate",
            creature(
                vec![
                    neuron("hidden", "twin-a", "TANH", 0.25),
                    neuron("hidden", "twin-b", "TANH", 0.25),
                    neuron("output", "output-0", "IDENTITY", 0.0),
                ],
                vec![
                    edge("input-0", "twin-a", 0.75),
                    edge("input-0", "twin-b", 0.75),
                    edge("input-0", "twin-b", 0.5),
                    edge("twin-a", "output-0", 1.0),
                    edge("twin-b", "output-0", 1.0),
                ],
            ),
        ),
    ]
}

/// Per-primitive count of successful (non-refused) runs.
#[derive(Default)]
struct Tally(BTreeMap<&'static str, usize>, Vec<String>, String);

impl Tally {
    /// Count a success for `primitive` and assert the result manufactures no
    /// zero edge. A refusal (`Err`) is never passed here.
    fn check(
        &mut self,
        primitive: &'static str,
        case: &str,
        input: &CreatureExport,
        result: &CreatureExport,
    ) {
        *self.0.entry(primitive).or_insert(0) += 1;
        // Collected rather than panicking, so one run lists every violation.
        let before = zero_edges(input);
        for row in zero_edges(result) {
            if !before.contains(&row) {
                self.1.push(format!(
                    "{case}/{primitive} [{}]: manufactured zero-weight edge {row:?}",
                    self.2
                ));
            }
        }
    }

    /// Register a primitive that ran (so a zero count is visible) without
    /// counting a success.
    fn expect(&mut self, primitive: &'static str) {
        self.0.entry(primitive).or_insert(0);
    }
}

/// Every non-input neuron, the targets role repair and the narrow removals take.
fn hidden_uuids(input: &CreatureExport) -> Vec<String> {
    input
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.clone())
        .collect()
}

fn json_creature(answer: &serde_json::Value) -> Option<CreatureExport> {
    if answer["ok"] != true {
        return None;
    }
    Some(serde_json::from_value(answer["creature"].clone()).expect("the answer carries a creature"))
}

/// Issue #909: the no-new-exact-zero invariant holds on every public rewrite,
/// not only the compaction modes and the five primitives of the tests above.
///
/// Not covered, and why: `fold_traced_constants`, `fold_observed_constants`,
/// `flatten_corpus_decided_ifs`, `score_observed_constants`,
/// `score_dominated_aggregate_inputs`, `delete_smooth_synapse` and
/// `score_smooth_synapse_deletions` need recorded traces, a scored corpus or a
/// source-range table that is host data; `merge_affine_target`,
/// `substitute_constant_target` and `ablate_mean_target` need a host-chosen
/// target and measured value; `squash_trial` swaps one squash on a host-chosen
/// neuron without touching weights; the `graft_*` functions add host-specified
/// nodes with host-chosen weights; `discovery_compensation` works on rows, not
/// on a creature. `compact_creature_json` `traceDependent` and `variants`
/// modes need trace data or nest the safe/aggressive answers already swept.
#[test]
fn every_remaining_public_rewrite_manufactures_no_zero_edge() {
    let mut tally = Tally::default();
    let all: Vec<_> = cases().into_iter().chain(arming_cases()).collect();
    for (case, input) in &all {
        let hidden = hidden_uuids(input);
        let ranges: Vec<ObservedRange> = ["input-0", "input-1"]
            .iter()
            .map(|uuid| ObservedRange {
                uuid: (*uuid).to_string(),
                min: -1.0,
                max: 1.0,
            })
            .collect();

        // compact_creature_json: every standalone mode that needs no host data.
        let request = |extra: serde_json::Value| {
            let mut body = serde_json::json!({
                "creature": serde_json::to_value(input).unwrap(),
            });
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            body.to_string()
        };
        let mut json_modes: Vec<(&'static str, serde_json::Value)> = vec![
            ("json/safe", serde_json::json!({ "mode": "safe" })),
            (
                "json/aggressive",
                serde_json::json!({ "mode": "aggressive" }),
            ),
            ("json/postPrune", serde_json::json!({ "mode": "postPrune" })),
            ("json/simplify", serde_json::json!({ "mode": "simplify" })),
            (
                "json/mergeDuplicates",
                serde_json::json!({ "mode": "mergeDuplicates" }),
            ),
            (
                "json/cleanupOrphans",
                serde_json::json!({ "mode": "cleanupOrphans" }),
            ),
            ("json/exactZero", serde_json::json!({ "mode": "exactZero" })),
        ];
        let constants: Vec<_> = hidden
            .iter()
            .map(|uuid| serde_json::json!({ "uuid": uuid, "constantOutput": 0.5 }))
            .collect();
        json_modes.push((
            "json/tracedConstants",
            serde_json::json!({ "mode": "tracedConstants", "constants": constants }),
        ));
        for uuid in &hidden {
            json_modes.push((
                "json/removeHidden",
                serde_json::json!({ "mode": "removeHidden", "neuronUUID": uuid }),
            ));
            json_modes.push((
                "json/repairInward",
                serde_json::json!({ "mode": "repairInward", "neuronUUID": uuid }),
            ));
            json_modes.push((
                "json/repairInwardClearRoles",
                serde_json::json!({
                    "mode": "repairInward", "neuronUUID": uuid, "clearRoles": true
                }),
            ));
        }
        for (primitive, extra) in json_modes {
            let answer: serde_json::Value =
                serde_json::from_str(&compact_creature_json(&request(extra)))
                    .expect("the ABI answers JSON");
            tally.expect(primitive);
            if let Some(result) = json_creature(&answer) {
                tally.check(primitive, case, input, &result);
            }
        }

        // Role repair and duplicate merging.
        for target in input.neurons.iter().map(|n| n.uuid.as_str()) {
            for clear_roles in [false, true] {
                if let Ok(repair) = repair_inward_synapses(input, target, clear_roles) {
                    tally.check("repair_inward_synapses", case, input, &repair.rows.creature);
                }
            }
        }
        if let Ok(merged) = merge_duplicate_synapses(input) {
            tally.check("merge_duplicate_synapses", case, input, &merged.creature);
        }

        // Cleanup family.
        if let Ok(outcome) = cleanup_creature(input) {
            tally.check("cleanup_creature", case, input, &outcome.creature);
        }
        for if_repair in [IfRepair::Downgrade, IfRepair::Rewrite] {
            for splice_identity in [false, true] {
                tally.2 = format!("{if_repair:?}, splice_identity={splice_identity}");
                if let Ok(outcome) = cleanup_creature_with(
                    input,
                    CleanupOptions {
                        if_repair,
                        splice_identity,
                    },
                ) {
                    tally.check("cleanup_creature_with", case, input, &outcome.creature);
                }
            }
        }
        if let Ok(orphans) = cleanup_orphaned_neurons(input) {
            tally.check("cleanup_orphaned_neurons", case, input, &orphans.creature);
        }
        if let Ok(pruned) = prune_dead_subgraphs(input) {
            tally.check("prune_dead_subgraphs", case, input, &pruned);
        }

        // Exact-zero family.
        tally.check(
            "prune_zero_weight_synapses",
            case,
            input,
            &prune_zero_weight_synapses(input).creature,
        );
        tally.check(
            "prune_zero_weight_synapses_with",
            case,
            input,
            &prune_zero_weight_synapses_with(
                input,
                &NarrowZeroWeightOptions {
                    f32_underflow_is_zero: true,
                    ..NarrowZeroWeightOptions::default()
                },
            )
            .creature,
        );
        if let Ok(finalised) = finalise_exact_zero(input, &[], &mut CompactionTags::default()) {
            tally.check("finalise_exact_zero", case, input, &finalised.creature);
        }

        // Single-rule primitives not in the table above.
        for draw in [0.0, 0.5] {
            tally.2 = format!("selection_draw={draw}");
            if let Ok(simplified) = simplify_creature(input, draw) {
                tally.check(
                    "simplify_creature",
                    case,
                    input,
                    simplified.as_ref().unwrap_or(input),
                );
            }
        }
        for feedback_loop in [false, true] {
            tally.check(
                "bypass_complement",
                case,
                input,
                &bypass_complement(input, feedback_loop).creature,
            );
        }
        tally.check(
            "collapse_constant_if",
            case,
            input,
            &collapse_constant_if(input).creature,
        );
        tally.check(
            "remove_backward_synapses",
            case,
            input,
            &remove_backward_synapses(input).creature,
        );
        tally.check(
            "simplify_large_weights",
            case,
            input,
            &simplify_large_weights(input, None).creature,
        );

        // Neuron removal and pruning, on every hidden neuron.
        for uuid in &hidden {
            tally.2 = format!("neuron {uuid}");
            if let Ok(removed) = remove_hidden_neuron(input, uuid) {
                tally.check("remove_hidden_neuron", case, input, &removed);
            }
            for activation in [0.0, 0.5] {
                if let Ok(Some(removed)) = remove_neuron_by_bias_fold(input, uuid, activation) {
                    tally.check("remove_neuron_by_bias_fold", case, input, &removed);
                }
                if let Ok(Some(removal)) =
                    remove_neuron(input, uuid, activation, &[], || "unity-new".to_string())
                {
                    tally.check("remove_neuron", case, input, &removal.creature);
                }
            }
            for stats in [None, Some(PruneStats::mean(0.5))] {
                if let Ok(result) = prune_neuron(input, uuid, stats.as_ref()) {
                    tally.check("prune_neuron", case, input, &result.creature);
                }
            }
            if let Ok(collapse) = collapse_identity_target(input, uuid) {
                tally.check("collapse_identity_target", case, input, &collapse.creature);
            }
        }
        for synapse in &input.synapses {
            let key = SynapseKey {
                from_uuid: synapse.from_uuid.clone(),
                to_uuid: synapse.to_uuid.clone(),
                role: parse_synapse_type(synapse.synapse_type.as_deref()),
            };
            for stats in [None, Some(PruneStats::mean(0.5))] {
                tally.2 = format!("{key:?}, stats={}", stats.is_some());
                if let Ok(result) = prune_synapse(input, &key, stats.as_ref()) {
                    tally.check("prune_synapse", case, input, &result.creature);
                }
            }
        }

        tally.2.clear();

        // Host-driven rewrites that need only a creature and an input range map.
        if let Ok(fold) = fold_flat_squashes(input, &ranges) {
            tally.check("fold_flat_squashes", case, input, &fold.creature);
        }
        if let Ok(drop) = drop_saturated_inputs(input, &ranges) {
            tally.check("drop_saturated_inputs", case, input, &drop.creature);
        }
        for scope in [
            AggregateBypassScope::Exact,
            AggregateBypassScope::Candidates,
        ] {
            if let Ok(bypass) = bypass_single_input_aggregates(input, scope) {
                tally.check(
                    "bypass_single_input_aggregates",
                    case,
                    input,
                    &bypass.creature,
                );
            }
        }
        for feedback_loop in [false, true] {
            if let Ok(drop) = drop_dominated_aggregate_inputs(input, &ranges, &[], feedback_loop) {
                tally.check(
                    "drop_dominated_aggregate_inputs",
                    case,
                    input,
                    &drop.creature,
                );
            }
        }
        if let Ok(merge) = merge_shared_signature_neurons(input) {
            tally.check(
                "merge_shared_signature_neurons",
                case,
                input,
                &merge.creature,
            );
        }

        // Score-verified pruning with the deterministic scorer from the bench.
        let options = ScoreVerifiedOptions {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: vec![],
            feedback_loop: false,
        };
        if let Ok(report) = score_verified_prune::<std::convert::Infallible>(
            input,
            &options,
            &mut CompactionTags::default(),
            |c| {
                Ok(CandidateScore {
                    score: -(c.synapses.len() as f64),
                    out_of_sample: None,
                })
            },
            || false,
        ) {
            tally.check("score_verified_prune", case, input, &report.creature);
        }
    }

    assert!(
        tally.1.is_empty(),
        "zero-weight edges manufactured:\n{}",
        tally.1.join("\n")
    );

    // Not vacuous: every primitive succeeded on at least one fixture.
    let silent: Vec<_> = tally.0.iter().filter(|(_, n)| **n == 0).collect();
    assert!(silent.is_empty(), "primitives never succeeded: {silent:?}");
    println!("successes per primitive: {:#?}", tally.0);
}
