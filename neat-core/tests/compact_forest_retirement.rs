//! Executes the original public 277-constant fixture before retiring its TS helper.
//! Source: NEAT-AI at 29597761564221b8883417a72216b43623473de1,
//! test/data/grq-23-forests-constants.json (unchanged Apache-2.0 fixture).
//! SHA-256: 36dcda9e779c785ecc9d50bbf53e859170bb8671a539d0e11a205f4c63cabb0a.
//! Assertions preserve CompactCreatureConstantMerge.ts's helper regression;
//! deterministic signed probes replace its five unseeded random records.

use std::collections::{HashMap, HashSet};

fn edge_row(s: &neat_core::SynapseExport) -> (String, String, String, u64) {
    (
        s.from_uuid.clone(),
        s.to_uuid.clone(),
        s.synapse_type.clone().unwrap_or_default(),
        s.weight.to_bits(),
    )
}

use neat_core::creature_validate::{ValidateOptions, creature_validate};
use neat_core::{
    CANONICAL_CONSTANT_UUIDS, CreatureExport, compile_creature, merge_redundant_constants,
};

#[test]
fn original_forest_merges_277_constants_without_duplicate_edges_or_changed_outputs() {
    let mut before: CreatureExport =
        serde_json::from_str(include_str!("golden/compact_forest277.json")).unwrap();
    load_order(&mut before);
    let options = ValidateOptions {
        forward_only: true,
        ..ValidateOptions::default()
    };
    creature_validate(&before, &options).unwrap();
    let old_constants = before
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .count();
    assert_eq!(old_constants, 277, "the original fixture's constant pile");
    let result = merge_redundant_constants(&before);
    assert!(result.changed(), "the constants must merge");
    let mut merged = result.creature;
    load_order(&mut merged);
    let after = &merged;
    creature_validate(after, &options).unwrap();
    let constants: Vec<_> = after
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .collect();
    // Issue #908: every mergeable constant still merges onto the canonical
    // slots, and no zero-weight edge is manufactured. The fixture's own
    // zero-valued constants survive unmerged — their unit-weight edges read
    // `1.0 · 0.0`, a genuine semantic term, and a zero-valued merge has no
    // room in the frozen three-slot budget.
    let canonical: Vec<_> = constants
        .iter()
        .filter(|n| CANONICAL_CONSTANT_UUIDS.contains(&n.uuid.as_str()))
        .collect();
    assert!(canonical.len() <= CANONICAL_CONSTANT_UUIDS.len());
    for neuron in &canonical {
        assert_eq!(neuron.bias, 1.0);
    }
    // Every unmerged group keeps its original edges byte-for-byte — either a
    // unit-weight term from a zero-valued constant (`1.0 · 0.0`) or the
    // fixture's own zero-weight edge, which is a kept input, never a
    // manufactured one.
    let before_rows: Vec<_> = before.synapses.iter().map(edge_row).collect();
    for neuron in constants
        .iter()
        .filter(|n| !CANONICAL_CONSTANT_UUIDS.contains(&n.uuid.as_str()))
    {
        for edge in after.synapses.iter().filter(|s| s.from_uuid == neuron.uuid) {
            assert!(
                before_rows.contains(&edge_row(edge)),
                "{}: edge {}→{} changed without merging",
                neuron.uuid,
                edge.from_uuid,
                edge.to_uuid
            );
        }
    }
    assert_eq!(
        after.neurons.len(),
        before.neurons.len() - old_constants + constants.len(),
        "only merged-away constants disappear"
    );
    let mut pairs = HashSet::new();
    for edge in &after.synapses {
        assert!(
            pairs.insert((&edge.from_uuid, &edge.to_uuid)),
            "duplicate endpoints"
        );
    }
    for row in 0..5 {
        let inputs: Vec<f32> = (0..before.input)
            .map(|column| (((column * 37 + row * 101) % 2001) as f32 - 1000.0) / 1000.0)
            .collect();
        let expected = compile_creature(&before)
            .unwrap()
            .activate(&inputs, before.output);
        let actual = compile_creature(after)
            .unwrap()
            .activate(&inputs, after.output);
        for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "row {row} output {output}: {actual} != {expected}"
            );
        }
    }
}

fn load_order(creature: &mut CreatureExport) {
    // Creature.fromJSON in the original test loads constants before hidden neurons
    // and sorts synapses by loaded indices. Mirror that representation-only boundary.
    creature
        .neurons
        .sort_by_key(|n| match n.neuron_type.as_str() {
            "constant" => 0,
            "hidden" => 1,
            _ => 2,
        });
    let indices: HashMap<_, _> = (0..creature.input)
        .map(|i| (format!("input-{i}"), i))
        .chain(
            creature
                .neurons
                .iter()
                .enumerate()
                .map(|(i, n)| (n.uuid.clone(), creature.input + i)),
        )
        .collect();
    creature
        .synapses
        .sort_by_key(|s| (indices[&s.from_uuid], indices[&s.to_uuid]));
}
