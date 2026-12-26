//! Parity guard for the record-interleaved scoring fast path (Issue #287).
//!
//! `CompiledNetwork::score_batch_into` scores eight records at a time in a
//! record-interleaved layout, aggregate squashes included. These are
//! "what" tests: they build real forward networks, score batches through the
//! public `score_records_flat` entry point, and assert the flat output matches
//! the scalar single-record `activate` reference — so a lane transposition, a
//! dropped tail record, or a wrong aggregate branch would surface as a parity break.
//!
//! Record counts straddle the 8-record group boundary (1, 7, 8, 9, 16, 17) so
//! both the vectorised group path and the exact single-record tail are covered.

use neat_core::squash::SquashType;
use neat_core::{CompiledNetwork, NeuronData, SynapseData, SynapseType};

/// Build a two-hidden-plus-one-output feedforward network where every non-input
/// neuron uses `squash`. `num_inputs` inputs fully connect into each hidden
/// neuron; both hiddens feed the output.
fn build_network(num_inputs: usize, squash: SquashType) -> CompiledNetwork {
    let mut synapses = Vec::new();
    let mut neurons = Vec::new();

    for h in 0..2 {
        let start = synapses.len() as u32;
        for i in 0..num_inputs {
            synapses.push(SynapseData {
                weight: 0.25 - 0.09 * (i as f32) + 0.05 * (h as f32),
                from_index: i as u16,
                // Every role, so an `If` neuron takes both branches.
                synapse_type: (i % 4) as u8,
            });
        }
        neurons.push(NeuronData {
            bias: 0.03 * (h as f32) - 0.01,
            start_synapse: start,
            num_synapses: num_inputs as u16,
            squash_type: squash as u8,
            is_constant: false,
        });
    }

    let start = synapses.len() as u32;
    let hidden0 = num_inputs as u16;
    let hidden1 = num_inputs as u16 + 1;
    // (weight, source, role): an `If` output needs a condition and both
    // branches, or it returns its bias whatever the hidden neurons hold.
    let output_synapses = [
        (0.7, hidden0, SynapseType::Positive),
        (-0.5, hidden1, SynapseType::Negative),
        (0.9, hidden0, SynapseType::Condition),
    ];
    for (weight, from_index, role) in output_synapses {
        synapses.push(SynapseData {
            weight,
            from_index,
            synapse_type: role as u8,
        });
    }
    neurons.push(NeuronData {
        bias: 0.02,
        start_synapse: start,
        num_synapses: 3,
        squash_type: squash as u8,
        is_constant: false,
    });

    CompiledNetwork::from_parts(num_inputs, neurons, synapses)
        .expect("fixture must satisfy the load-time index invariant")
}

/// Deterministic distinct input records so a lane mix-up cannot hide.
fn records(num_inputs: usize, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|r| {
            (0..num_inputs)
                .map(|i| ((r * 47 + i * 3) as f32 * 0.017).sin() * 0.9)
                .collect()
        })
        .collect()
}

/// Pack per-record vectors into the flat `record * stride` layout the scoring
/// entry point takes (Issue #386).
fn flatten(recs: &[Vec<f32>]) -> Vec<f32> {
    recs.iter().flat_map(|r| r.iter().copied()).collect()
}

/// Reference outputs from the scalar single-record `activate` path.
fn reference(net: &CompiledNetwork, recs: &[Vec<f32>], num_outputs: usize) -> Vec<f32> {
    let mut scratch = net.clone();
    let mut out = Vec::with_capacity(recs.len() * num_outputs);
    for rec in recs {
        out.extend_from_slice(&scratch.activate(rec, num_outputs));
    }
    out
}

const COUNTS: [usize; 6] = [1, 7, 8, 9, 16, 17];
/// SIMD tolerance the batched vectorised squash/weighted-sum already carries
/// (Issue #230 / #243); the exact single-record tail is well within it.
const TOL: f32 = 2e-3;

#[test]
fn interleaved_fast_path_matches_reference_across_boundaries() {
    let num_inputs = 12;
    let net = build_network(num_inputs, SquashType::Tanh);
    for &count in &COUNTS {
        let recs = records(num_inputs, count);
        let got = net.score_records_flat(&flatten(&recs), num_inputs, 1);
        let want = reference(&net, &recs, 1);
        assert_eq!(got.len(), want.len(), "count {count}: length mismatch");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= TOL,
                "count {count} record {i}: interleaved {g} vs reference {w}"
            );
        }
    }
}

#[test]
fn interleaved_single_record_is_bit_identical_to_activate() {
    // A single record runs the exact scalar tail, so it must match bit-for-bit.
    let num_inputs = 12;
    let net = build_network(num_inputs, SquashType::Tanh);
    let recs = records(num_inputs, 1);
    assert_eq!(
        net.score_records_flat(&flatten(&recs), num_inputs, 1),
        reference(&net, &recs, 1)
    );
}

#[test]
fn aggregate_neurons_are_bit_identical_to_activate_across_boundaries() {
    // `activate` carries its own copy of the aggregate rule, so it is an
    // independent oracle; the reductions run in the same order, so it is exact.
    let num_inputs = 12;
    for squash in [SquashType::Minimum, SquashType::Maximum, SquashType::If] {
        let net = build_network(num_inputs, squash);
        for &count in &COUNTS {
            let recs = records(num_inputs, count);
            let got = net.score_records_flat(&flatten(&recs), num_inputs, 1);
            let want = reference(&net, &recs, 1);
            assert_eq!(got, want, "{squash:?} count {count}: must be exact");
            assert!(
                count == 1 || want.iter().any(|v| *v != want[0]),
                "{squash:?} count {count}: the fixture must vary between records"
            );
        }
    }
}
