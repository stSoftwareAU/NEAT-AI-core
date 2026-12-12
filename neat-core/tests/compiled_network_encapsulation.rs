//! Issue #625 — `CompiledNetwork` holds the SIMD index invariant by construction.
//!
//! The forward and batched-scoring paths call the `simd::*_unchecked` kernels
//! and discharge their index contract from the load-time validation in
//! `CompiledNetwork::new` (Issue #613). That discharge only holds while nothing
//! outside the crate can rewrite the validated values afterwards, so the fields
//! are private and every construction path validates.
//!
//! These are "what" tests: they build networks through the public entry points
//! and assert on observable outcomes — the error a bad network is refused with,
//! and the state a good one exposes. The **refusal of the safe write itself** is
//! a compile-time outcome, so it cannot be asserted from Rust here; it is pinned
//! by the `compile_fail` doctest pair on `CompiledNetwork`
//! (`neat-core/src/network.rs`), which a doctest run compiles as an out-of-crate
//! caller.

use neat_core::network::{
    CompiledNetwork, NetworkError, NeuronData, SynapseData, doc_fixture_bytes,
};

/// Two inputs into one identity output neuron reading both of them.
fn valid_parts() -> (usize, Vec<NeuronData>, Vec<SynapseData>) {
    let synapses = vec![
        SynapseData {
            weight: 0.5,
            from_index: 0,
            synapse_type: 0,
        },
        SynapseData {
            weight: -0.25,
            from_index: 1,
            synapse_type: 0,
        },
    ];
    let neurons = vec![NeuronData {
        bias: 0.125,
        start_synapse: 0,
        num_synapses: 2,
        squash_type: 0, // IDENTITY
        is_constant: false,
    }];
    (2, neurons, synapses)
}

#[test]
fn from_parts_builds_a_network_that_activates() {
    let (num_inputs, neurons, synapses) = valid_parts();
    let mut net = CompiledNetwork::from_parts(num_inputs, neurons, synapses)
        .expect("well-formed parts must assemble");

    assert_eq!(net.num_inputs(), 2);
    assert_eq!(net.num_neurons(), 3, "2 inputs + 1 output");
    // identity(1.0 * 0.5 + 2.0 * -0.25 + 0.125)
    let out = net.activate(&[1.0, 2.0], 1);
    assert_eq!(out.len(), 1);
    assert!((out[0] - 0.125).abs() < 1e-6, "{out:?}");
}

#[test]
fn from_parts_derives_the_hot_view_and_buffers_from_the_synapses_given() {
    let (num_inputs, neurons, synapses) = valid_parts();
    let net = CompiledNetwork::from_parts(num_inputs, neurons, synapses)
        .expect("well-formed parts must assemble");

    // The struct-of-arrays view is derived, never taken from the caller, so it
    // cannot be handed in already drifted (Issue #533).
    assert_eq!(net.hot_from(), [0u16, 1]);
    assert_eq!(net.hot_weights(), [0.5f32, -0.25]);
    // Every buffer the unchecked gather indexes is sized to the node count.
    assert_eq!(net.activations().len(), net.num_neurons());
    assert_eq!(net.hint_values().len(), net.neurons().len());
}

#[test]
fn from_parts_refuses_a_source_index_past_the_last_neuron() {
    // The Issue #625 attack value: the write that used to be reachable in safe
    // code is now only expressible as an argument, and it is refused.
    let (num_inputs, neurons, mut synapses) = valid_parts();
    synapses[0].from_index = 60_000;

    let Err(err) = CompiledNetwork::from_parts(num_inputs, neurons, synapses) else {
        panic!("an out-of-range source index must be refused");
    };
    assert_eq!(
        err,
        NetworkError::InvalidSynapseIndex {
            from_index: 60_000,
            num_neurons: 3,
        }
    );
}

#[test]
fn from_parts_accepts_the_last_valid_source_index() {
    // Guard the boundary: `num_neurons - 1` is the last activation slot and must
    // still assemble, or "reject out of range" would quietly become "reject the
    // boundary".
    let (num_inputs, neurons, mut synapses) = valid_parts();
    synapses[0].from_index = 2; // num_neurons - 1

    let net = CompiledNetwork::from_parts(num_inputs, neurons, synapses)
        .expect("the boundary index must assemble");
    assert_eq!(net.synapses()[0].from_index, 2);
}

#[test]
fn from_parts_refuses_a_span_running_past_the_synapse_table() {
    // The other half of the unchecked contract: the kernels walk
    // `start_synapse..start_synapse + num_synapses` with `get_unchecked`, so an
    // overrunning span is an out-of-bounds read even when every `from_index` is
    // in range.
    let (num_inputs, mut neurons, synapses) = valid_parts();
    neurons[0].num_synapses = 5; // only 2 synapses exist

    let Err(err) = CompiledNetwork::from_parts(num_inputs, neurons, synapses) else {
        panic!("an overrunning synapse span must be refused");
    };
    assert_eq!(
        err,
        NetworkError::InvalidSynapseSpan {
            neuron: 0,
            end: 5,
            len: 2,
        }
    );
}

/// Wire-format buffer for a one-input network with two non-input neurons:
/// neuron 0 is an IDENTITY passthrough, neuron 1 declares `code` and reads the
/// input twice with the given synapse types and weights. Format: u32 counts,
/// then per neuron f64 bias / u8 squash / u8 is_constant / u16 num_synapses,
/// then per synapse u16 from_index / u8 synapse_type / u8 padding / f64 weight.
fn boundary_buffer(code: u8, types: [u8; 2], weights: [f64; 2]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&3u32.to_le_bytes()); // num_neurons = 1 input + 2
    bytes.extend_from_slice(&1u32.to_le_bytes()); // num_inputs
    // Neuron 0: IDENTITY passthrough, weight 1.0, bias 0.0.
    bytes.extend_from_slice(&0.0f64.to_le_bytes());
    bytes.push(0);
    bytes.push(0);
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.push(0);
    bytes.push(0);
    bytes.extend_from_slice(&1.0f64.to_le_bytes());
    // Neuron 1: the squash under test, bias 0.25.
    bytes.extend_from_slice(&0.25f64.to_le_bytes());
    bytes.push(code);
    bytes.push(0);
    bytes.extend_from_slice(&2u16.to_le_bytes());
    for (ty, weight) in types.into_iter().zip(weights) {
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.push(ty);
        bytes.push(0);
        bytes.extend_from_slice(&weight.to_le_bytes());
    }
    bytes
}

/// The parts form of [`boundary_buffer`], for `CompiledNetwork::from_parts`.
fn boundary_parts(
    code: u8,
    types: [u8; 2],
    weights: [f32; 2],
) -> (usize, Vec<NeuronData>, Vec<SynapseData>) {
    let synapses = vec![
        SynapseData {
            weight: 1.0,
            from_index: 0,
            synapse_type: 0,
        },
        SynapseData {
            weight: weights[0],
            from_index: 0,
            synapse_type: types[0],
        },
        SynapseData {
            weight: weights[1],
            from_index: 0,
            synapse_type: types[1],
        },
    ];
    let neurons = vec![
        NeuronData {
            bias: 0.0,
            start_synapse: 0,
            num_synapses: 1,
            squash_type: 0, // IDENTITY
            is_constant: false,
        },
        NeuronData {
            bias: 0.25,
            start_synapse: 1,
            num_synapses: 2,
            squash_type: code,
            is_constant: false,
        },
    ];
    (1, neurons, synapses)
}

#[test]
fn the_loaders_refuse_retired_squash_codes_35_and_36() {
    // Issue #831 - a stored HYPOT / HYPOTv2 network must fail loudly at load
    // rather than silently computing the `IDENTITY` fallback.
    for code in [35u8, 36] {
        let Err(err) = CompiledNetwork::new(&boundary_buffer(code, [0, 0], [0.5, 0.5])) else {
            panic!("code {code} must be refused by the deserialiser");
        };
        assert_eq!(err, NetworkError::RetiredSquashCode { neuron: 1, code });
        assert!(
            err.to_string().contains(&code.to_string()),
            "Display must name the code: {err}"
        );

        let (num_inputs, neurons, synapses) = boundary_parts(code, [0, 0], [0.5, 0.5]);
        let Err(err) = CompiledNetwork::from_parts(num_inputs, neurons, synapses) else {
            panic!("code {code} must be refused by from_parts");
        };
        assert_eq!(err, NetworkError::RetiredSquashCode { neuron: 1, code });
    }
}

#[test]
fn codes_34_and_37_still_load_and_activate_to_the_forward_formula() {
    // Boundary: IF (34) and MEAN (37) remain loadable, and the activation is
    // the value the forward formula derives. Input a = 0.5, bias 0.25.
    //
    // IF: synapse 1 is the condition (0.5 · 2.0 = 1.0 > 0), synapse 2 is
    // positive (0.5 · 0.5 = 0.25), so the positive branch plus bias is
    // 0.25 + 0.25 = 0.5.
    // MEAN: (0.5 · 2.0 + 0.5 · 1.0) / 2 + 0.25 = 0.75 + 0.25 = 1.0.
    // Both squashes have an UNBOUNDED output range, so the limit clamp is a
    // no-op at these values.
    let cases: [(u8, [u8; 2], [f32; 2], f32); 2] = [
        (34, [1, 3], [2.0, 0.5], 0.5), // IF: Condition then Positive
        (37, [0, 0], [2.0, 1.0], 1.0), // MEAN: two Standard edges
    ];
    for (code, types, weights, expected) in cases {
        let mut net = CompiledNetwork::new(&boundary_buffer(
            code,
            types,
            [weights[0] as f64, weights[1] as f64],
        ))
        .unwrap_or_else(|e| panic!("code {code} must remain loadable, got {e}"));
        let out = net.activate(&[0.5], 1);
        assert_eq!(out.len(), 1);
        assert!(
            (out[0] - expected).abs() < 1e-6,
            "code {code}: activation {} diverged from the derived {expected}",
            out[0]
        );
    }
}

#[test]
fn the_deserialiser_exposes_the_loaded_values_through_the_accessors() {
    // The accessors replaced the public fields, so they have to carry the same
    // information a consumer used to read directly. Asserted against the values
    // the buffer actually declares, not against whatever the network happens to
    // hold: re-deriving the expectation from the network under test would pass
    // for any network at all.
    //
    // Fixture: 1 input, 1 identity output, weight 1.0, bias 0.5.
    let net = CompiledNetwork::new(&doc_fixture_bytes()).expect("fixture must load");

    assert_eq!(net.num_neurons(), 2);
    assert_eq!(net.num_inputs(), 1);
    assert_eq!(net.num_synapses(), 1);

    assert_eq!(net.neurons().len(), 1);
    assert_eq!(net.neurons()[0].bias, 0.5);
    assert_eq!(net.neurons()[0].start_synapse, 0);
    assert_eq!(net.neurons()[0].num_synapses, 1);

    assert_eq!(net.synapses().len(), 1);
    assert_eq!(net.synapses()[0].from_index, 0);
    assert_eq!(net.synapses()[0].weight, 1.0);

    assert_eq!(net.hot_from(), [0u16]);
    assert_eq!(net.hot_weights(), [1.0f32]);
    assert_eq!(net.activations(), [0.0f32, 0.0]);
    assert_eq!(net.hint_values(), [0.0f32]);
    assert!(net.trace_data().is_empty());
}
