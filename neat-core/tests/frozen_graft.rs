//! A graft must not break the frozen-topology rule (Issue #964).
//!
//! Every assertion is on an observable outcome: the typed refusal, or the
//! returned creature and the marks it carries.

use neat_core::frozen_topology::FrozenTopologyError;
use neat_core::if_graft::{
    GraftError, IfCorrectionSpec, IfNodeSpec, RelaySpec, graft_if_correction, graft_if_node,
    graft_if_nodes, graft_relay_node,
};
use neat_core::{CreatureExport, NeuronExport, SynapseExport};

fn neuron(uuid: &str, kind: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias: 0.0,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

/// Two inputs, hidden-1 and hidden-2 (both TANH), one identity output.
fn base_creature() -> CreatureExport {
    CreatureExport {
        memetic: None,
        input: 2,
        output: 1,
        neurons: vec![
            neuron("hidden-1", "hidden", "TANH"),
            neuron("hidden-2", "hidden", "TANH"),
            neuron("output-0", "output", "IDENTITY"),
        ],
        synapses: vec![
            synapse("input-0", "hidden-1", 1.0),
            synapse("input-1", "hidden-2", 0.5),
            synapse("hidden-1", "output-0", 1.0),
            synapse("hidden-2", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: true,
    }
}

fn freeze(creature: &mut CreatureExport, uuid: &str) {
    creature
        .neurons
        .iter_mut()
        .find(|n| n.uuid == uuid)
        .expect("neuron present")
        .frozen = Some(true);
}

fn if_spec(source: &str, target: &str) -> IfNodeSpec {
    IfNodeSpec::new("if-1", 0.0)
        .with_constant("if-1-one", 1.0)
        .with_constant("if-1-pos", 1.0)
        .with_constant("if-1-neg", 1.0)
        .with_condition(source, 1.0)
        .with_condition("if-1-one", -0.25)
        .with_positive("if-1-pos", 2.0)
        .with_negative("if-1-neg", 0.0)
        .with_target(target, 1.0)
}

fn relay_spec(source: &str, target: &str) -> RelaySpec {
    RelaySpec::new("relay-1", 0.0)
        .with_source(source, 1.0)
        .with_target(target, 1.0)
}

fn correction_spec(target: &str) -> IfCorrectionSpec {
    IfCorrectionSpec {
        uuid: "residual-0".to_string(),
        feature_uuid: "input-0".to_string(),
        threshold: 0.5,
        positive_value: 1.0,
        negative_value: 0.0,
        target_uuid: target.to_string(),
        target_weight: 1.0,
    }
}

/// Assert the refusal is a synapse added between exactly `from` and `to`.
fn assert_added(result: Result<CreatureExport, GraftError>, from: &str, to: &str) {
    match result {
        Err(GraftError::FrozenTopology(FrozenTopologyError::SynapseAdded {
            from_uuid,
            to_uuid,
            ..
        })) => {
            assert_eq!((from_uuid.as_str(), to_uuid.as_str()), (from, to));
        }
        other => panic!("expected FrozenTopology SynapseAdded {from}->{to}, got {other:?}"),
    }
}

#[test]
fn if_node_into_a_frozen_target_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "output-0");
    assert_added(
        graft_if_node(&frozen, &if_spec("input-0", "output-0")),
        "if-1",
        "output-0",
    );
    graft_if_node(&base_creature(), &if_spec("input-0", "output-0"))
        .expect("the same graft onto an unfrozen target succeeds");
}

#[test]
fn if_node_into_a_frozen_hidden_target_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "hidden-2");
    assert_added(
        graft_if_node(&frozen, &if_spec("input-0", "hidden-2")),
        "if-1",
        "hidden-2",
    );
    graft_if_node(&base_creature(), &if_spec("input-0", "hidden-2"))
        .expect("the same graft onto an unfrozen hidden target succeeds");
}

#[test]
fn if_node_branching_from_a_frozen_source_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "hidden-1");
    assert_added(
        graft_if_node(&frozen, &if_spec("hidden-1", "output-0")),
        "hidden-1",
        "if-1",
    );
    graft_if_node(&base_creature(), &if_spec("hidden-1", "output-0"))
        .expect("the same graft from an unfrozen source succeeds");
}

#[test]
fn relay_from_a_frozen_source_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "hidden-1");
    assert_added(
        graft_relay_node(&frozen, &relay_spec("hidden-1", "output-0")),
        "hidden-1",
        "relay-1",
    );
    graft_relay_node(&base_creature(), &relay_spec("hidden-1", "output-0"))
        .expect("the same relay from an unfrozen source succeeds");
}

#[test]
fn batch_into_a_frozen_target_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "output-0");
    let specs = [if_spec("input-0", "output-0")];
    assert_added(graft_if_nodes(&frozen, &specs), "if-1", "output-0");
    graft_if_nodes(&base_creature(), &specs)
        .expect("the same batch onto an unfrozen target succeeds");
}

#[test]
fn correction_into_a_frozen_target_is_refused() {
    let mut frozen = base_creature();
    freeze(&mut frozen, "output-0");
    assert_added(
        graft_if_correction(&frozen, &correction_spec("output-0")),
        "residual-0",
        "output-0",
    );
    graft_if_correction(&base_creature(), &correction_spec("output-0"))
        .expect("the same correction onto an unfrozen target succeeds");
}

#[test]
fn a_graft_clear_of_frozen_structure_keeps_every_mark() {
    let mut base = base_creature();
    freeze(&mut base, "hidden-2");
    base.synapses[1].frozen = Some(true);

    let grafted = graft_if_node(&base, &if_spec("input-0", "output-0"))
        .expect("a graft that touches nothing frozen succeeds");

    let neuron = grafted
        .neurons
        .iter()
        .find(|n| n.uuid == "hidden-2")
        .expect("frozen neuron kept");
    assert_eq!(neuron.frozen, Some(true));
    let syn = grafted
        .synapses
        .iter()
        .find(|s| s.from_uuid == "input-1" && s.to_uuid == "hidden-2")
        .expect("frozen synapse kept");
    assert_eq!(syn.frozen, Some(true));
    assert_eq!(syn.weight, 0.5);
}
