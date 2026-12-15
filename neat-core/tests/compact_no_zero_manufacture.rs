//! Issue #908: no successful compaction operation may manufacture an exact
//! signed-zero synapse. Table-driven over every compaction mode and the direct
//! primitives, on adversarial inputs (weight cancellation, signed zero, f32
//! underflow, stranded hidden neurons, short `IF` roles, read-late feeds).

use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CleanupOptions, CompactMode, CompactOptions, CreatureExport,
    IfRepair, NeuronExport, SynapseExport, cleanup_creature_with, compact_creature, fold_constants,
    fold_identity_chain, merge_parallel_bridges, merge_redundant_constants,
    remove_neuron_by_bias_fold,
};

fn neuron(kind: &str, uuid: &str, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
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
