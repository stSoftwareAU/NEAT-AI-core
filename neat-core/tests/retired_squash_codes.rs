//! Issue #831 - a compiled network declaring the retired squash codes 35
//! (`HYPOT`) or 36 (`HYPOTv2`) fails to load with a named error, through both
//! loaders, while every other code keeps its behaviour.
//!
//! Fixture: 3 inputs (nodes 0..=2) and two non-input neurons.
//! - neuron 0 (node 3): IDENTITY, bias 0, one synapse from node 0, weight 1.
//! - neuron 1 (node 4, the output): the code under test, bias 0.1, synapses
//!   from node 3 (Condition, 1.0), node 1 (Positive, 2.0), node 2 (Negative, 3.0).

use neat_core::{CompiledNetwork, NetworkError, NeuronData, SynapseData};

const NUM_INPUTS: usize = 3;

fn parts(code: u8) -> (Vec<NeuronData>, Vec<SynapseData>) {
    let neurons = vec![
        NeuronData {
            bias: 0.0,
            start_synapse: 0,
            num_synapses: 1,
            squash_type: 0,
            is_constant: false,
        },
        NeuronData {
            bias: 0.1,
            start_synapse: 1,
            num_synapses: 3,
            squash_type: code,
            is_constant: false,
        },
    ];
    let synapses = vec![
        SynapseData {
            weight: 1.0,
            from_index: 0,
            synapse_type: 0,
        },
        SynapseData {
            weight: 1.0,
            from_index: 3,
            synapse_type: 1,
        },
        SynapseData {
            weight: 2.0,
            from_index: 1,
            synapse_type: 3,
        },
        SynapseData {
            weight: 3.0,
            from_index: 2,
            synapse_type: 2,
        },
    ];
    (neurons, synapses)
}

/// Encode the same parts into the `CompiledNetwork::new` wire format.
fn serialise(neurons: &[NeuronData], synapses: &[SynapseData]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&((NUM_INPUTS + neurons.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(NUM_INPUTS as u32).to_le_bytes());
    for n in neurons {
        out.extend_from_slice(&f64::from(n.bias).to_le_bytes());
        out.push(n.squash_type);
        out.push(u8::from(n.is_constant));
        out.extend_from_slice(&n.num_synapses.to_le_bytes());
        let start = n.start_synapse as usize;
        for s in &synapses[start..start + n.num_synapses as usize] {
            out.extend_from_slice(&s.from_index.to_le_bytes());
            out.push(s.synapse_type);
            out.push(0);
            out.extend_from_slice(&f64::from(s.weight).to_le_bytes());
        }
    }
    out
}

fn load_new(code: u8) -> Result<CompiledNetwork, NetworkError> {
    let (n, s) = parts(code);
    CompiledNetwork::new(&serialise(&n, &s))
}

fn load_parts(code: u8) -> Result<CompiledNetwork, NetworkError> {
    let (n, s) = parts(code);
    CompiledNetwork::from_parts(NUM_INPUTS, n, s)
}

fn output(net: &mut CompiledNetwork) -> f32 {
    net.activate(&[0.5, 0.25, -1.0], 1)[0]
}

#[test]
fn a_buffer_declaring_squash_code_35_or_36_is_refused_on_load() {
    for code in [35u8, 36] {
        assert_eq!(
            load_new(code).err(),
            Some(NetworkError::RetiredSquash { neuron: 1, code })
        );
    }
}

#[test]
fn parts_declaring_squash_code_35_or_36_are_refused_on_load() {
    for code in [35u8, 36] {
        assert_eq!(
            load_parts(code).err(),
            Some(NetworkError::RetiredSquash { neuron: 1, code })
        );
    }
}

#[test]
fn the_retired_squash_error_names_the_code() {
    let m35 = load_new(35)
        .err()
        .expect("code 35 must be refused")
        .to_string();
    assert!(m35.contains("squash code 35 (HYPOT)"), "{m35}");
    assert!(m35.contains("Neuron 1"), "{m35}");
    let m36 = load_parts(36)
        .err()
        .expect("code 36 must be refused")
        .to_string();
    assert!(m36.contains("squash code 36 (HYPOTv2)"), "{m36}");
    assert!(m36.contains("Neuron 1"), "{m36}");
}

#[test]
fn an_if_neuron_still_loads_and_activates_by_the_if_rule() {
    for load in [load_new, load_parts] {
        let mut net = load(34).expect("IF (34) must load");
        // Hidden IDENTITY = 0.5 * 1.0 = 0.5. Condition sum = 0.5 * 1.0 = 0.5 > 0,
        // so the output is the positive sum 0.25 * 2.0 = 0.5 plus bias 0.1 = 0.6
        // (the negative branch would give -1.0 * 3.0 + 0.1 = -2.9).
        let got = output(&mut net);
        assert!((got - 0.6).abs() < 1e-6, "got {got}");
    }
}

#[test]
fn a_mean_neuron_still_loads_and_activates_by_the_mean_rule() {
    for load in [load_new, load_parts] {
        let mut net = load(37).expect("MEAN (37) must load");
        // Mean of the weighted inputs: (0.5*1.0 + 0.25*2.0 + (-1.0)*3.0) / 3
        // = -2.0 / 3.0, plus bias 0.1.
        let expected = -2.0_f32 / 3.0 + 0.1;
        let got = output(&mut net);
        assert!((got - expected).abs() < 1e-6, "got {got}, want {expected}");
    }
}

#[test]
fn code_38_keeps_the_identity_fallback() {
    for load in [load_new, load_parts] {
        let mut net = load(38).expect("code 38 is out of scope and must load");
        // IDENTITY weighted sum: 0.5*1.0 + 0.25*2.0 + (-1.0)*3.0 + 0.1 = -1.9.
        let got = output(&mut net);
        assert!((got - (-1.9)).abs() < 1e-5, "got {got}");
    }
}
