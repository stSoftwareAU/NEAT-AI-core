//! Shared creature-JSON test builders (Issue #999).
//!
//! NEAT-AI-Ockham and NEAT-AI-Rebase each carried identical neuron and synapse
//! constructors. They live here behind the `test-fixtures` feature (off by
//! default) so downstream test suites share one copy.

use crate::{NeuronExport, SynapseExport};

/// Listed neuron constructor.
#[allow(clippy::needless_update)]
pub fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.into(),
        uuid: uuid.into(),
        bias,
        squash: squash.map(str::to_string),
        ..Default::default()
    }
}

/// Ordinary (untyped) synapse constructor.
#[allow(clippy::needless_update)]
pub fn synapse(from_uuid: &str, to_uuid: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from_uuid.into(),
        to_uuid: to_uuid.into(),
        weight,
        synapse_type: None,
        ..Default::default()
    }
}

/// Typed synapse constructor (`positive` / `negative` / `condition`).
#[allow(clippy::needless_update)]
pub fn typed_synapse(
    from_uuid: &str,
    to_uuid: &str,
    weight: f64,
    synapse_type: &str,
) -> SynapseExport {
    SynapseExport {
        from_uuid: from_uuid.into(),
        to_uuid: to_uuid.into(),
        weight,
        synapse_type: Some(synapse_type.into()),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CreatureExport, compile_creature, creature_to_json};

    fn creature() -> CreatureExport {
        CreatureExport {
            input: 1,
            output: 1,
            forward_only: true,
            semantic_version: None,
            memetic: None,
            neurons: vec![
                neuron("hidden", "h1", 0.5, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            synapses: vec![
                typed_synapse("input-0", "h1", 1.0, "positive"),
                synapse("h1", "output-0", 2.0),
            ],
        }
    }

    #[test]
    fn builders_make_a_creature_core_compiles_and_serialises() {
        let c = creature();
        compile_creature(&c).expect("fixture creature compiles");
        let json = creature_to_json(&c).unwrap();
        assert!(json.contains(r#""type":"hidden""#), "{json}");
        assert!(json.contains(r#""squash":"IDENTITY""#), "{json}");
        assert!(json.contains(r#""type":"positive""#), "{json}");
    }

    #[test]
    fn untyped_synapse_has_no_role_and_no_frozen_mark() {
        let s = synapse("a", "b", 1.5);
        assert_eq!(s.synapse_type, None);
        assert_eq!(s.frozen, None);
        assert_eq!(s.weight, 1.5);
    }

    #[test]
    fn typed_synapse_carries_its_role() {
        let s = typed_synapse("a", "b", 1.0, "condition");
        assert_eq!(s.synapse_type.as_deref(), Some("condition"));
    }

    #[test]
    fn neuron_without_squash_has_none() {
        let n = neuron("hidden", "h", 0.25, None);
        assert_eq!(n.squash, None);
        assert_eq!(n.frozen, None);
        assert_eq!(n.bias, 0.25);
    }
}
