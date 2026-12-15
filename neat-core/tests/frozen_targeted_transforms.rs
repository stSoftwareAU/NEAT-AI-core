//! The targeted rewrites refuse a result that breaks a frozen mark (Issue #964).
//!
//! Each public entry point is run twice on the same fixture: once with the
//! touched neuron marked `frozen: true`, which must be refused with the exact
//! variant and the inner [`FrozenTopologyError`], and once unfrozen, which must
//! succeed and change the creature (so the refusal cannot come from a broken
//! fixture).
use neat_core::compact_simplify::{SimplifyError, simplify_creature};
use neat_core::compact_traced_constants::{
    TracedConstant, TracedConstantError, fold_traced_constants,
};
use neat_core::frozen_topology::FrozenTopologyError;
use neat_core::{
    CreatureExport, TargetTransformError, ablate_mean_target, merge_affine_target,
    parse_creature_json, substitute_constant_target,
};
use serde_json::{Value, json};

fn parse(neurons: Value, synapses: Value) -> CreatureExport {
    parse_creature_json(
        &json!({"input":1,"output":1,"neurons":neurons,"synapses":synapses,
            "semanticVersion":"4.0.0"})
        .to_string(),
    )
    .unwrap()
}

/// `a` and `b` are hidden identities feeding the output; `b` is optionally frozen.
fn two_hidden(b_frozen: bool) -> CreatureExport {
    let mut b = json!({"type":"hidden","uuid":"b","bias":0.25,"squash":"IDENTITY"});
    if b_frozen {
        b["frozen"] = json!(true);
    }
    parse(
        json!([
            {"type":"hidden","uuid":"a","bias":0.0,"squash":"IDENTITY"},
            b,
            {"type":"output","uuid":"output-0","bias":0.5,"squash":"IDENTITY"}]),
        json!([
            {"fromUUID":"input-0","toUUID":"a","weight":1.0},
            {"fromUUID":"input-0","toUUID":"b","weight":2.0},
            {"fromUUID":"a","toUUID":"output-0","weight":0.5},
            {"fromUUID":"b","toUUID":"output-0","weight":1.5}]),
    )
}

fn removed(uuid: &str) -> TargetTransformError {
    TargetTransformError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid: uuid.into() })
}

#[test]
fn merge_affine_target_refuses_removing_a_frozen_neuron() {
    let frozen = two_hidden(true);
    assert_eq!(
        merge_affine_target(&frozen, "a", "b", 1.0, 0.0).unwrap_err(),
        removed("b")
    );
    let control = two_hidden(false);
    let merged = merge_affine_target(&control, "a", "b", 1.0, 0.0).unwrap();
    assert!(merged.creature.neurons.iter().all(|n| n.uuid != "b"));
}

#[test]
fn substitute_constant_target_refuses_retyping_a_frozen_neuron() {
    let frozen = two_hidden(true);
    assert_eq!(
        substitute_constant_target(&frozen, "b", 0.5).unwrap_err(),
        TargetTransformError::FrozenTopology(FrozenTopologyError::NeuronChanged {
            uuid: "b".into()
        })
    );
    let control = two_hidden(false);
    let changed = substitute_constant_target(&control, "b", 0.5).unwrap();
    let b = changed.neurons.iter().find(|n| n.uuid == "b").unwrap();
    assert_eq!(b.neuron_type, "constant");
}

#[test]
fn ablate_mean_target_refuses_removing_a_frozen_neuron() {
    let frozen = two_hidden(true);
    assert_eq!(
        ablate_mean_target(&frozen, "b", 0.5).unwrap_err(),
        removed("b")
    );
    let control = two_hidden(false);
    let ablated = ablate_mean_target(&control, "b", 0.5).unwrap();
    assert!(ablated.neurons.iter().all(|n| n.uuid != "b"));
}

#[test]
fn fold_traced_constants_refuses_removing_a_frozen_neuron() {
    let constants = [TracedConstant {
        uuid: "b".into(),
        constant_output: 0.75,
    }];
    let frozen = two_hidden(true);
    assert_eq!(
        fold_traced_constants(&frozen, &constants).unwrap_err(),
        TracedConstantError::FrozenTopology(FrozenTopologyError::NeuronRemoved {
            uuid: "b".into()
        })
    );
    let control = two_hidden(false);
    let folded = fold_traced_constants(&control, &constants).unwrap();
    assert!(folded.creature.neurons.iter().all(|n| n.uuid != "b"));
    assert_eq!(folded.records.len(), 1);
}

fn complement_output(frozen: bool) -> CreatureExport {
    let mut output = json!({"type":"output","uuid":"output-0","bias":0.25,"squash":"COMPLEMENT"});
    if frozen {
        output["frozen"] = json!(true);
    }
    parse(
        json!([output]),
        json!([{"fromUUID":"input-0","toUUID":"output-0","weight":0.5}]),
    )
}

#[test]
fn simplify_creature_refuses_rewriting_a_frozen_neuron() {
    assert_eq!(
        simplify_creature(&complement_output(true), 0.0).unwrap_err(),
        SimplifyError::FrozenTopology(FrozenTopologyError::NeuronChanged {
            uuid: "output-0".into()
        })
    );
    let changed = simplify_creature(&complement_output(false), 0.0)
        .unwrap()
        .unwrap();
    assert_eq!(changed.neurons[0].squash.as_deref(), Some("IDENTITY"));
}
