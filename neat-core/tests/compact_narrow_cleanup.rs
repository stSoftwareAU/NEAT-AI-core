//! Existing TS repair helpers must not run whole-creature compaction.
use neat_core::compact_remove_neuron::remove_hidden_neuron;
use neat_core::prune_cleanup::cleanup_orphaned_neurons;
use neat_core::{CreatureExport, parse_creature_json};
use serde_json::json;
fn fixture(neurons: serde_json::Value, synapses: serde_json::Value) -> CreatureExport {
    parse_creature_json(&json!({"input":1,"output":1,"neurons":neurons,"synapses":synapses,"semanticVersion":"4.0.0"}).to_string()).unwrap()
}
#[test]
fn orphan_conversion_preserves_f64_bias_uuid_and_outgoing_weight() {
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"convert","bias":-0.58,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"convert","toUUID":"output-0","weight":1.5}]),
    );
    let result = cleanup_orphaned_neurons(&before).unwrap();
    assert_eq!((result.removed, result.converted), (0, 1));
    assert_eq!(result.creature.neurons[0].uuid, "convert");
    assert_eq!(result.creature.neurons[0].neuron_type, "constant");
    assert_eq!(
        result.creature.neurons[0].bias.to_bits(),
        (-0.58_f64).to_bits()
    );
    assert_eq!(result.creature.neurons[0].squash, None);
    assert_eq!(result.creature.synapses, before.synapses);
    assert_eq!(result.creature.neurons[1], before.neurons[1]);
}
#[test]
fn orphan_conversion_is_counted_even_when_the_converted_neuron_then_dies() {
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"source","bias":0.5,"squash":"LOGISTIC"},
        {"type":"hidden","uuid":"end","bias":0.1,"squash":"TANH"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"source","toUUID":"end","weight":1.0},
        {"fromUUID":"input-0","toUUID":"output-0","weight":2.0}]),
    );
    let result = cleanup_orphaned_neurons(&before).unwrap();
    assert_eq!((result.removed, result.converted), (2, 1));
    assert_eq!(result.creature.neurons, vec![before.neurons[2].clone()]);
    assert_eq!(result.creature.synapses, vec![before.synapses[1].clone()]);
}
#[test]
fn orphan_cleanup_keeps_dead_cycles_zero_edges_identity_relays_and_malformed_if() {
    let before = fixture(
        json!([
        {"type":"hidden","uuid":"cycle","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"relay","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IF"}]),
        json!([
        {"fromUUID":"cycle","toUUID":"cycle","weight":1.0},
        {"fromUUID":"input-0","toUUID":"relay","weight":0.0},
        {"fromUUID":"relay","toUUID":"output-0","weight":1.0,"type":"positive"}]),
    );
    let result = cleanup_orphaned_neurons(&before).unwrap();
    assert_eq!((result.removed, result.converted), (0, 0));
    assert_eq!(result.creature, before);
}
#[test]
fn named_removal_cascades_only_newly_dead_feeders_without_compensation() {
    let mut before = fixture(
        json!([
        {"type":"constant","uuid":"shared","bias":0.5},
        {"type":"constant","uuid":"dead-feeder","bias":0.5},
        {"type":"hidden","uuid":"unrelated-orphan","bias":0.1,"squash":"LOGISTIC"},
        {"type":"hidden","uuid":"remove","bias":0.4,"squash":"TANH"},
        {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}]),
        json!([
        {"fromUUID":"shared","toUUID":"remove","weight":1.0},
        {"fromUUID":"shared","toUUID":"output-0","weight":2.0},
        {"fromUUID":"dead-feeder","toUUID":"remove","weight":3.0},
        {"fromUUID":"remove","toUUID":"output-0","weight":4.0}]),
    );
    before.memetic = Some(
        serde_json::from_value(json!({"generation":2,"score":0.5,"biases":{},"weights":{}}))
            .unwrap(),
    );
    let result = remove_hidden_neuron(&before, "remove").unwrap();
    assert_eq!(
        result
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect::<Vec<_>>(),
        vec!["shared", "unrelated-orphan", "output-0"]
    );
    assert_eq!(result.neurons[2].bias, 0.25);
    assert_eq!(result.synapses, vec![before.synapses[1].clone()]);
    assert_eq!(result.memetic, None);
    assert_eq!(result.semantic_version, before.semantic_version);
    assert!(remove_hidden_neuron(&before, "input-0").is_err());
    assert!(remove_hidden_neuron(&before, "output-0").is_err());
}

#[test]
fn orphan_conversion_keeps_memetic_and_aggregate_bias_in_intermediate_graph() {
    let mut before = fixture(
        json!([
            {"type":"hidden","uuid":"aggregate","bias":-0.58,"squash":"IF"},
            {"type":"constant","uuid":"existing","bias":0.75},
            {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}
        ]),
        json!([
            {"fromUUID":"aggregate","toUUID":"existing","weight":1.5},
            {"fromUUID":"existing","toUUID":"output-0","weight":2.0}
        ]),
    );
    before.memetic = Some(
        serde_json::from_value(json!({"generation":2,"score":0.5,"biases":{},"weights":{}}))
            .unwrap(),
    );
    let result = cleanup_orphaned_neurons(&before).unwrap();
    assert_eq!((result.removed, result.converted), (0, 1));
    assert_eq!(
        result.creature.neurons[0].bias.to_bits(),
        (-0.58_f64).to_bits()
    );
    assert_eq!(result.creature.neurons[0].squash, None);
    assert_eq!(result.creature.memetic, before.memetic);
    assert_eq!(result.creature.synapses, before.synapses);
}

#[test]
fn orphan_cleanup_accepts_missing_squash_but_rejects_surviving_dangling_edges() {
    let mut before = fixture(
        json!([
            {"type":"hidden","uuid":"convert","bias":0.125},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
        ]),
        json!([{"fromUUID":"convert","toUUID":"output-0","weight":2.0}]),
    );
    let result = cleanup_orphaned_neurons(&before).unwrap();
    assert_eq!(result.converted, 1);
    assert_eq!(result.creature.neurons[0].bias, 0.125);
    before.synapses[0].to_uuid = "absent".into();
    assert!(cleanup_orphaned_neurons(&before).is_err());
}
