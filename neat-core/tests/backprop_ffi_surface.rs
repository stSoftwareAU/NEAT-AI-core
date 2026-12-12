//! Issue #544 — the per-sample propagate surface an out-of-crate host reaches.
//!
//! NEAT-AI-Backpropagation and NEAT-AI-Lamarck own their training loops and
//! call into this crate one sample at a time through the typed
//! `propagate_topological_loop_with_roles`. It is exercised from **outside**
//! the crate here, so narrowing it to `pub(crate)`, or moving it out of
//! `neat-core`, fails this file at compile time — the "do keep" half of the
//! ownership fence in AGENTS.md. (The byte-packed `propagate_codec` ABI went
//! with the TypeScript back-propagation path in NEAT-AI #4240.)

use neat_core::SynapseType;
use neat_core::topological_backprop::{
    NEURON_TYPE_INPUT, NEURON_TYPE_OUTPUT, NeuronInput, PropagateInput, PropagateOutcome,
    PropagateOutput, SynapseInput, propagate_topological_loop_with_roles,
};

const PLANK: f32 = 1.0e-7;
/// Both inputs sit at this activation, so every inward link is a positive one.
const INPUT_ACTIVATION: f32 = 0.5;
/// The identity output neuron's own activation before propagation.
const OUTPUT_ACTIVATION: f32 = 0.5;

fn neuron(neuron_type: u8, adjusted_activation: f32) -> NeuronInput {
    NeuronInput {
        squash_type: 0, // Identity — target activation passes through unsquashed.
        neuron_type,
        propagate_needed: true,
        update_needed: true,
        hint_value: 0.0,
        range_low: -1.0e6,
        range_high: 1.0e6,
        adjusted_activation,
        adjusted_bias: 0.0,
    }
}

/// 2 input neurons (0, 1) → 1 identity output neuron (2), one unit-weight
/// synapse each. Returns the pieces a [`PropagateInput`] borrows.
fn fixture() -> (Vec<NeuronInput>, Vec<SynapseInput>) {
    let neurons = vec![
        neuron(NEURON_TYPE_INPUT, INPUT_ACTIVATION),
        neuron(NEURON_TYPE_INPUT, INPUT_ACTIVATION),
        neuron(NEURON_TYPE_OUTPUT, OUTPUT_ACTIVATION),
    ];
    let synapses = vec![
        SynapseInput {
            from: 0,
            to: 2,
            original_weight: 1.0,
            adjusted_weight: 1.0,
            is_self_loop: false,
        },
        SynapseInput {
            from: 1,
            to: 2,
            original_weight: 1.0,
            adjusted_weight: 1.0,
            is_self_loop: false,
        },
    ];
    (neurons, synapses)
}

fn run(neurons: &[NeuronInput], synapses: &[SynapseInput], expected: &[f32]) -> PropagateOutput {
    let inward_starts = [0u32, 0, 0];
    let inward_counts = [0u32, 0, 2];
    let inward_indices = [0u32, 1];
    let order = [2u32];
    let input = PropagateInput {
        neurons,
        synapses,
        inward_starts: &inward_starts,
        inward_counts: &inward_counts,
        inward_synapse_indices: &inward_indices,
        reverse_topo_order: &order,
        expected,
        input_count: 2,
        output_count: 1,
        plank_constant: PLANK,
        normalise_gradients: false,
    };
    let roles = [SynapseType::Standard; 2];
    let (output, _) =
        propagate_topological_loop_with_roles(&input, &roles).expect("the fixture is well formed");
    assert_eq!(output.neurons.len(), neurons.len());
    assert_eq!(output.synapses.len(), synapses.len());
    output
}

#[test]
fn typed_propagate_loop_drives_an_identity_output_to_its_expected_value() {
    let (neurons, synapses) = fixture();
    // expected − activation = 1.0 − 0.5 = 0.5, an error well above PLANK.
    let output = run(&neurons, &synapses, &[1.0]);

    // One inward link per input neuron, each accumulated exactly once with the
    // source activation on the positive side (INPUT_ACTIVATION > 0).
    for (i, delta) in output.synapses.iter().enumerate() {
        assert_eq!(delta.count, 1.0, "synapse {i} accumulation count");
        assert_eq!(
            delta.total_positive_activation, INPUT_ACTIVATION,
            "synapse {i} positive activation"
        );
        assert_eq!(
            delta.total_negative_activation, 0.0,
            "synapse {i} negative activation"
        );
        assert_eq!(delta.count_positive, 1.0, "synapse {i} positive count");
        assert_eq!(delta.count_negative, 0.0, "synapse {i} negative count");
    }

    match output.neurons[2] {
        PropagateOutcome::Standard(s) => {
            assert_eq!(
                s.total_error_absolute_delta, 0.5,
                "|expected − adjusted_activation|"
            );
            // Identity squash: the clamped target activation (0.5 + 0.5) is the
            // new cached activation, unchanged by unsquash.
            assert_eq!(s.cached_activation, 1.0, "identity target activation");
            assert!(!s.no_change, "update_needed neuron is not flagged noChange");
            assert_eq!(s.bias_count_delta, 1, "one bias accumulation");
            assert_eq!(
                s.trace_activation,
                Some(1.0),
                "trace activation is recorded for an update_needed neuron"
            );
        }
        other => panic!("expected a Standard outcome, got {other:?}"),
    }
}

#[test]
fn typed_propagate_loop_reports_no_change_when_the_output_already_matches() {
    let (neurons, synapses) = fixture();
    // expected == adjusted_activation ⇒ error 0.0, below PLANK.
    let output = run(&neurons, &synapses, &[OUTPUT_ACTIVATION]);

    match output.neurons[2] {
        PropagateOutcome::NoChange { cached_activation } => {
            assert_eq!(cached_activation, OUTPUT_ACTIVATION);
        }
        other => panic!("expected NoChange, got {other:?}"),
    }
    // The loop bails before accumulation, so no weight statistics move.
    for (i, delta) in output.synapses.iter().enumerate() {
        assert_eq!(delta.count, 0.0, "synapse {i} accumulation count");
        assert_eq!(
            delta.total_positive_activation, 0.0,
            "synapse {i} positive activation"
        );
    }
}
