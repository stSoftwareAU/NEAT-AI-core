//! A prune whose cleanup cascade would remove frozen structure answers with the
//! prune's own frozen refusal (Issue #964).
//!
//! `prune_neuron` and `prune_synapse` settle the cut through cleanup. Since
//! direct cleanup refuses a frozen break itself, the prune paths must not let
//! that refusal surface as `PruneError::Cleanup` / `CLEANUP_FAILED`: the
//! caller asked for a prune, and the prune's contract names the frozen neuron
//! with `PruneError::FrozenTopology` / `FROZEN_TOPOLOGY`.
//!
//! Every expected value is worked out by hand from the fixture, and each
//! refusal has an unfrozen control that succeeds and removes `f`.

use neat_core::{
    CreatureExport, FrozenTopologyError, PruneError, SynapseKey, SynapseType, parse_creature_json,
    prune_neuron, prune_neuron_json, prune_synapse,
};
use serde_json::{Value, json};

/// `input-0 -> f -> g -> h -> output-0`, plus the live edge `input-0 ->
/// output-0`. Removing `h` (or the edge `h -> output-0`) strands `g`, and then
/// `f`, with no path to an output, so cleanup's dead-structure cascade removes
/// `g` and `f` along with their edges.
fn chain(f_mark: &str) -> CreatureExport {
    parse_creature_json(&format!(
        r#"{{
          "input":1,"output":1,"forwardOnly":true,
          "neurons":[
            {{"type":"hidden","uuid":"f","bias":0.0,"squash":"ReLU"{f_mark}}},
            {{"type":"hidden","uuid":"g","bias":0.0,"squash":"ReLU"}},
            {{"type":"hidden","uuid":"h","bias":0.0,"squash":"ReLU"}},
            {{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}}
          ],
          "synapses":[
            {{"weight":1.0,"fromUUID":"input-0","toUUID":"f"}},
            {{"weight":1.0,"fromUUID":"f","toUUID":"g"}},
            {{"weight":1.0,"fromUUID":"g","toUUID":"h"}},
            {{"weight":1.0,"fromUUID":"h","toUUID":"output-0"}},
            {{"weight":1.0,"fromUUID":"input-0","toUUID":"output-0"}}
          ]
        }}"#
    ))
    .expect("fixture parses")
}

const FROZEN: &str = r#","frozen":true"#;

fn h_to_output() -> SynapseKey {
    SynapseKey {
        from_uuid: "h".into(),
        to_uuid: "output-0".into(),
        role: SynapseType::Standard,
    }
}

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

#[test]
fn prune_neuron_whose_cascade_would_remove_a_frozen_neuron_is_a_frozen_topology_refusal() {
    match prune_neuron(&chain(FROZEN), "h", None) {
        Err(PruneError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid })) => {
            assert_eq!(uuid, "f");
        }
        other => panic!("expected FrozenTopology(NeuronRemoved {{ f }}), got {other:?}"),
    }
}

#[test]
fn prune_neuron_cascade_removes_the_same_neuron_when_unfrozen() {
    let result = prune_neuron(&chain(""), "h", None).expect("prune");
    // `h` is the target; the cascade takes `g` and then `f`.
    assert!(!has_neuron(&result.creature, "h"));
    assert!(!has_neuron(&result.creature, "g"));
    assert!(!has_neuron(&result.creature, "f"));
    // Only the live edge `input-0 -> output-0` survives.
    assert_eq!(result.creature.synapses.len(), 1);
}

#[test]
fn prune_synapse_whose_cascade_would_remove_a_frozen_neuron_is_a_frozen_topology_refusal() {
    match prune_synapse(&chain(FROZEN), &h_to_output(), None) {
        Err(PruneError::FrozenTopology(FrozenTopologyError::NeuronRemoved { uuid })) => {
            assert_eq!(uuid, "f");
        }
        other => panic!("expected FrozenTopology(NeuronRemoved {{ f }}), got {other:?}"),
    }
}

#[test]
fn prune_synapse_cascade_removes_the_same_neuron_when_unfrozen() {
    let result = prune_synapse(&chain(""), &h_to_output(), None).expect("prune");
    // Cutting `h -> output-0` strands `h`, `g` and `f`.
    assert!(!has_neuron(&result.creature, "h"));
    assert!(!has_neuron(&result.creature, "g"));
    assert!(!has_neuron(&result.creature, "f"));
    assert_eq!(result.creature.synapses.len(), 1);
}

#[test]
fn prune_neuron_json_names_a_frozen_cascade_refusal_frozen_topology() {
    let request = json!({ "creature": chain(FROZEN), "uuid": "h" });
    let answer: Value = serde_json::from_str(&prune_neuron_json(&request.to_string())).unwrap();
    assert_eq!(answer["ok"], false);
    assert_eq!(answer["failure"]["reason"], "FROZEN_TOPOLOGY");

    let control = json!({ "creature": chain(""), "uuid": "h" });
    let answer: Value = serde_json::from_str(&prune_neuron_json(&control.to_string())).unwrap();
    assert_eq!(answer["ok"], true);
}
