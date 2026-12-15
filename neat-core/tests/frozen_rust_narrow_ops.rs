//! The public Rust narrow operations refuse a result that breaks the
//! frozen-topology rule against their input (Issue #964), without going
//! through the JSON ABI. Each refusal has an identical unfrozen control that
//! succeeds and changes the creature, and compaction (which narrows rather
//! than refuses) still succeeds on a frozen creature.

use neat_core::compact_duplicate_synapses::{merge_duplicate_synapses, repair_inward_synapses};
use neat_core::prune_cleanup::cleanup_orphaned_neurons;
use neat_core::{
    CleanupError, CompactOptions, CreatureExport, FrozenTopologyError, NeuronRemovalError,
    RemoveNeuronError, compact_creature, remove_neuron, remove_neuron_by_bias_fold,
};
use serde_json::{Value, json};

fn frozen(error: CleanupError) -> FrozenTopologyError {
    match error {
        CleanupError::FrozenTopology(e) => e,
        other => panic!("expected FrozenTopology, got {other:?}"),
    }
}

fn creature(value: Value) -> CreatureExport {
    serde_json::from_value(value).unwrap()
}

fn frozen_if(frozen: bool, mut value: Value) -> Value {
    if frozen {
        value["frozen"] = json!(true);
    }
    value
}

/// Hidden `h` feeds the output; `h` has no inward edge (an orphan to convert).
fn orphan_hidden(frozen: bool) -> CreatureExport {
    creature(json!({"input":1,"output":1,"neurons":[
        frozen_if(frozen, json!({"type":"hidden","uuid":"h","bias":-0.58,"squash":"IDENTITY"})),
        {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}],
        "synapses":[{"fromUUID":"h","toUUID":"output-0","weight":1.5}]}))
}

/// Two rows `input-0 -> output-0`; the second is frozen when asked.
fn duplicate_rows(frozen: bool) -> CreatureExport {
    creature(json!({"input":1,"output":1,"neurons":[
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"output-0","weight":0.25},
            frozen_if(frozen, json!({"fromUUID":"input-0","toUUID":"output-0","weight":0.75}))]}))
}

/// A `negative` row into `target`; clearing the role rewrites it.
fn typed_row(frozen: bool) -> CreatureExport {
    creature(json!({"input":1,"output":1,"neurons":[
        {"type":"hidden","uuid":"target","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            frozen_if(frozen, json!({"fromUUID":"input-0","toUUID":"target","weight":2.0,"type":"negative"})),
            {"fromUUID":"target","toUUID":"output-0","weight":1.0}]}))
}

#[test]
fn merge_duplicates_refuses_to_merge_a_frozen_row() {
    let error = merge_duplicate_synapses(&duplicate_rows(true)).unwrap_err();
    assert_eq!(
        frozen(error),
        FrozenTopologyError::WeightChanged {
            from_uuid: "input-0".into(),
            to_uuid: "output-0".into(),
            role: None,
            before: 0.75,
            after: 1.0,
        }
    );
    let control = merge_duplicate_synapses(&duplicate_rows(false)).unwrap();
    assert_eq!(control.merged, 1);
    assert_eq!(control.creature.synapses.len(), 1);
}

#[test]
fn repair_inward_refuses_to_clear_a_frozen_role() {
    let error = repair_inward_synapses(&typed_row(true), "target", true).unwrap_err();
    assert_eq!(
        frozen(error),
        FrozenTopologyError::SynapseRemoved {
            from_uuid: "input-0".into(),
            to_uuid: "target".into(),
            role: Some("negative".into()),
        }
    );
    let control = repair_inward_synapses(&typed_row(false), "target", true).unwrap();
    assert_eq!(control.cleared, 1);
    assert_eq!(control.rows.creature.synapses[0].synapse_type, None);
}

#[test]
fn repair_inward_refuses_to_merge_a_frozen_row() {
    let error = repair_inward_synapses(&duplicate_rows(true), "output-0", false).unwrap_err();
    // The coalesce folds the two `input-0 -> output-0` rows into one carrying
    // 0.25 + 0.75 = 1.0, so the frozen 0.75 row's weight changes.
    assert_eq!(
        frozen(error),
        FrozenTopologyError::WeightChanged {
            from_uuid: "input-0".into(),
            to_uuid: "output-0".into(),
            role: None,
            before: 0.75,
            after: 1.0,
        }
    );
    let control = repair_inward_synapses(&duplicate_rows(false), "output-0", false).unwrap();
    assert_eq!(control.rows.merged, 1);
}

#[test]
fn cleanup_orphans_refuses_to_convert_a_frozen_neuron() {
    let error = cleanup_orphaned_neurons(&orphan_hidden(true)).unwrap_err();
    assert_eq!(
        frozen(error),
        FrozenTopologyError::NeuronChanged { uuid: "h".into() }
    );
    let control = cleanup_orphaned_neurons(&orphan_hidden(false)).unwrap();
    assert_eq!(control.converted, 1);
    assert_eq!(control.creature.neurons[0].neuron_type, "constant");
}

#[test]
fn remove_hidden_refuses_a_frozen_neuron() {
    let error = neat_core::compact_remove_neuron::remove_hidden_neuron(&orphan_hidden(true), "h")
        .unwrap_err();
    assert_eq!(
        error,
        RemoveNeuronError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid: "h".into() })
    );
    let control =
        neat_core::compact_remove_neuron::remove_hidden_neuron(&orphan_hidden(false), "h").unwrap();
    assert_eq!(control.neurons.len(), 1);
}

#[test]
fn bias_fold_refuses_a_frozen_neuron() {
    let error = remove_neuron_by_bias_fold(&orphan_hidden(true), "h", 0.5).unwrap_err();
    assert_eq!(
        error,
        RemoveNeuronError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid: "h".into() })
    );
    let control = remove_neuron_by_bias_fold(&orphan_hidden(false), "h", 0.5)
        .unwrap()
        .unwrap();
    assert_eq!(control.neurons.len(), 1);
}

#[test]
fn remove_neuron_refuses_a_frozen_neuron() {
    let refused = remove_neuron(&orphan_hidden(true), "h", 0.5, &[], || "unused".into());
    assert_eq!(
        refused.unwrap_err(),
        NeuronRemovalError::Remove(RemoveNeuronError::FrozenTopology(
            FrozenTopologyError::NeuronRemoved { uuid: "h".into() }
        ))
    );
    let control = remove_neuron(&orphan_hidden(false), "h", 0.5, &[], || "unused".into())
        .unwrap()
        .unwrap();
    assert!(control.creature.neurons.iter().all(|n| n.uuid != "h"));
}

#[test]
fn compaction_narrows_around_a_frozen_neuron_instead_of_erroring() {
    // `d` is a dead end (no outward edge): compaction removes it when free,
    // and keeps it, still succeeding, when frozen.
    let build = |frozen: bool| {
        creature(json!({"input":1,"output":1,"neurons":[
            frozen_if(frozen, json!({"type":"hidden","uuid":"d","bias":0.1,"squash":"IDENTITY"})),
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
            "synapses":[
                {"fromUUID":"input-0","toUUID":"d","weight":0.5},
                {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
    };
    let free = compact_creature(&build(false), &CompactOptions::default()).unwrap();
    assert!(free.creature.neurons.iter().all(|n| n.uuid != "d"));
    let kept = compact_creature(&build(true), &CompactOptions::default()).unwrap();
    assert!(kept.creature.neurons.iter().any(|n| n.uuid == "d"));
}
