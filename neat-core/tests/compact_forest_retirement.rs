//! Executes the original public 277-constant fixture before retiring its TS helper.
//! Source: NEAT-AI at 29597761564221b8883417a72216b43623473de1,
//! test/data/grq-23-forests-constants.json (unchanged Apache-2.0 fixture).
//! SHA-256: 36dcda9e779c785ecc9d50bbf53e859170bb8671a539d0e11a205f4c63cabb0a.
//! Assertions preserve CompactCreatureConstantMerge.ts's helper regression;
//! deterministic signed probes replace its five unseeded random records.

use std::collections::{HashMap, HashSet};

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
    assert!(constants.len() <= CANONICAL_CONSTANT_UUIDS.len());
    for neuron in &constants {
        assert_eq!(neuron.bias, 1.0);
        assert!(CANONICAL_CONSTANT_UUIDS.contains(&neuron.uuid.as_str()));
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
