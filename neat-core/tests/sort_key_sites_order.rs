//! Order-sensitivity guard for the observed-input sort in `fold_observed_constants`
//! (Issue #1030). Observed inputs fold in ascending numeric input order, and that
//! order is observable because bias accumulation in `f64` is not associative.
//!
//! Derivation: bias starts at 0.0 and each observation adds `value * weight`
//! (weight 1.0). With inputs 2, 10 and 11 holding 2^60, 100 and 100:
//! - ascending: 2^60 + 100 rounds back to 2^60 (the spacing at 2^60 is 256, so
//!   100 is under half), and again for the second 100, so the bias is 2^60;
//! - any other order that adds the two 100s first gets 200, then 2^60 + 200
//!   rounds to 2^60 + 256.
//!
//! Input 10 sorting after input 2 also pins numeric (not lexicographic) order.

use neat_core::{
    CreatureExport, NeuronExport, ObservedConstant, SynapseExport, fold_observed_constants,
};

fn neuron(neuron_type: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias: 0.0,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: &str, to: &str) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight: 1.0,
        synapse_type: None,
        frozen: None,
    }
}

#[test]
fn observed_inputs_fold_in_ascending_numeric_input_order() {
    let creature = CreatureExport {
        input: 12,
        output: 1,
        neurons: vec![
            neuron("hidden", "h", "IDENTITY"),
            neuron("output", "output-0", "IDENTITY"),
        ],
        synapses: vec![
            synapse("input-2", "h"),
            synapse("input-10", "h"),
            synapse("input-11", "h"),
            synapse("h", "output-0"),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let big = (2.0_f64).powi(60) as f32;
    let observed = [
        ObservedConstant {
            input: 11,
            value: 100.0,
        },
        ObservedConstant {
            input: 2,
            value: big,
        },
        ObservedConstant {
            input: 10,
            value: 100.0,
        },
    ];
    let folded = fold_observed_constants(&creature, &observed).unwrap();
    let h = folded
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "h")
        .expect("h kept");
    assert_eq!(h.bias.to_bits(), (2.0_f64).powi(60).to_bits());
}
