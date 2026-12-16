//! Exact characterisation of Discovery's accepted f32 structural rewrites.
use neat_core::compact_recorded_f32::{collapse_recorded_branches_f32, fold_recorded_constant_f32};
use neat_core::creature::{CreatureExport, NeuronExport, SynapseExport};

fn graph(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons,
        synapses,
        semantic_version: Some("parity-marker".into()),
        forward_only: false,
        memetic: None,
    }
}
fn neuron(uuid: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        uuid: uuid.into(),
        neuron_type: "hidden".into(),
        squash: Some("MAXIMUM".into()),
        bias,
        tags: None,
        frozen: None,
    }
}
fn edge(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.into(),
        to_uuid: to.into(),
        weight,
        synapse_type: role.map(str::to_owned),
        frozen: None,
    }
}

#[test]
fn ordered_fold_rows_round_each_bias_to_f32_and_preserve_other_metadata() {
    let mut creature = graph(
        vec![
            neuron("source", 0.0),
            neuron("target", 1.0),
            neuron("target", 3.0),
        ],
        vec![
            edge("input-0", "source", 2.0, None),
            edge("source", "target", 16_777_216.0, Some("positive")),
            edge("source", "target", -16_777_216.0, Some("negative")),
            edge("input-0", "target", -0.0, Some("condition")),
        ],
    );
    creature.neurons[1].neuron_type = "output".into();
    creature.neurons[1].squash = Some("IF".into());
    creature.neurons[2].squash = Some("IDENTITY".into());
    fold_recorded_constant_f32(&mut creature, "source", 1.0);
    assert_eq!(creature.neurons.len(), 2);
    assert_eq!(creature.neurons[0].bias.to_bits(), 0.0_f64.to_bits());
    assert_eq!(creature.neurons[1].bias.to_bits(), 4.0_f64.to_bits());
    assert_eq!(creature.neurons[0].squash.as_deref(), Some("IF"));
    assert_eq!(creature.neurons[1].neuron_type, "hidden");
    assert_eq!(creature.synapses.len(), 1);
    assert_eq!(creature.synapses[0].weight.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        creature.synapses[0].synapse_type.as_deref(),
        Some("condition")
    );
    assert_eq!(creature.semantic_version.as_deref(), Some("parity-marker"));
}

#[test]
fn branch_deletion_is_one_level_and_keeps_other_consumers() {
    let mut creature = graph(
        vec![
            neuron("ancestor", 0.0),
            neuron("dead", 0.0),
            neuron("shared", 0.0),
            neuron("aggregate", 0.0),
        ],
        vec![
            edge("input-0", "ancestor", 1.0, None),
            edge("ancestor", "dead", 1.0, None),
            edge("dead", "aggregate", 1.0, None),
            edge("shared", "aggregate", 1.0, None),
            edge("shared", "other", 2.0, Some("positive")),
        ],
    );
    collapse_recorded_branches_f32(
        &mut creature,
        "aggregate",
        &["dead".into(), "shared".into()],
        false,
    );
    assert_eq!(
        creature
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect::<Vec<_>>(),
        ["ancestor", "shared", "aggregate"]
    );
    assert_eq!(creature.synapses.len(), 2);
    assert_eq!(creature.synapses[0].to_uuid, "ancestor");
    assert_eq!(
        creature.synapses[1].synapse_type.as_deref(),
        Some("positive")
    );
}

#[test]
fn passthrough_keeps_first_edge_role_rounds_f32_and_preserves_negative_zero() {
    let mut creature = graph(
        vec![
            neuron("aggregate", 0.0),
            neuron("target", -0.0),
            neuron("new-target", -0.0),
        ],
        vec![
            edge(
                "survivor",
                "aggregate",
                f64::from(1.000_000_1_f32),
                Some("condition"),
            ),
            edge("ignored", "aggregate", 99.0, None),
            edge(
                "survivor",
                "target",
                -f64::from(1.000_000_2_f32),
                Some("positive"),
            ),
            edge("survivor", "target", 7.0, Some("negative")),
            edge(
                "aggregate",
                "target",
                f64::from(1.000_000_1_f32),
                Some("condition"),
            ),
            edge("aggregate", "new-target", 2.0, Some("positive")),
        ],
    );
    collapse_recorded_branches_f32(&mut creature, "aggregate", &[], true);
    assert_eq!(creature.neurons.len(), 2);
    assert!(
        creature
            .neurons
            .iter()
            .all(|n| n.bias.to_bits() == (-0.0_f64).to_bits())
    );
    assert_eq!(creature.synapses.len(), 3);
    assert_eq!(creature.synapses[0].weight.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        creature.synapses[0].synapse_type.as_deref(),
        Some("positive")
    );
    assert_eq!(creature.synapses[1].weight, 7.0);
    assert_eq!(
        creature.synapses[1].synapse_type.as_deref(),
        Some("negative")
    );
    assert_eq!(creature.synapses[2].from_uuid, "survivor");
    assert_eq!(creature.synapses[2].to_uuid, "new-target");
    assert_eq!(
        creature.synapses[2].weight.to_bits(),
        f64::from(2.000_000_2_f32).to_bits()
    );
    assert_eq!(creature.synapses[2].synapse_type, None);
}

#[test]
fn passthrough_bias_product_rounds_before_adding_to_target() {
    let mut creature = graph(
        vec![
            neuron("aggregate", f64::from(1.000_000_1_f32)),
            neuron("target", -f64::from(1.000_000_2_f32)),
        ],
        vec![
            edge("survivor", "aggregate", 1.0, None),
            edge("aggregate", "target", f64::from(1.000_000_1_f32), None),
        ],
    );
    collapse_recorded_branches_f32(&mut creature, "aggregate", &[], true);
    assert_eq!(creature.neurons[0].bias.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn recorded_mean_keeps_f64_precision_until_bias_write() {
    let mut creature = graph(
        vec![neuron("source", 0.0), neuron("target", -1.0)],
        vec![edge("source", "target", 1.0, None)],
    );
    let constant = (2.0 + f64::from(1.000_000_1_f32)) / 3.0;
    fold_recorded_constant_f32(&mut creature, "source", constant);
    assert_eq!(
        creature.neurons[0].bias.to_bits(),
        f64::from(f32::EPSILON / 3.0).to_bits()
    );
}
