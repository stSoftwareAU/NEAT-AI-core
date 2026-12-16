//! Host-driven rewrites that compaction never calls honour frozen marks
//! (Issue #964): `collapse_identity_target`, `merge_shared_signature_neurons`
//! and `fold_observed_constants` refuse a result that would remove or retype a
//! frozen neuron, drop a synapse touching one, or drop a frozen synapse.
//!
//! Every refusal has a positive control: the same fixture without the mark
//! succeeds and rewrites, so the refusal cannot come from a broken fixture.

use std::convert::Infallible;

use neat_core::{
    CandidateScore, CreatureExport, IdentityTargetError, NeuronExport, ObservedConstant,
    ObservedConstantError, ObservedFoldScoreError, SignatureMergeError, SynapseExport,
    collapse_identity_target, fold_observed_constants, merge_shared_signature_neurons,
    score_observed_constants,
};

fn neuron(kind: &str, uuid: &str, bias: f64, frozen: bool) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some("IDENTITY".to_string()),
        tags: None,
        frozen: frozen.then_some(true),
    }
}

fn edge(from: &str, to: &str, weight: f64, frozen: bool) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: frozen.then_some(true),
    }
}

fn creature(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

// ---- collapse_identity_target -------------------------------------------

/// input-0 -> relay -> output-0; `relay_frozen` and `in_frozen` set the marks.
fn relay(relay_frozen: bool, in_frozen: bool) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("hidden", "relay", 0.5, relay_frozen),
            neuron("output", "output-0", 0.0, false),
        ],
        vec![
            edge("input-0", "relay", 2.0, in_frozen),
            edge("relay", "output-0", 3.0, false),
        ],
    )
}

#[test]
fn collapse_refuses_to_remove_a_frozen_neuron() {
    let before = relay(true, false);
    let saved = before.clone();
    let err = collapse_identity_target(&before, "relay").unwrap_err();
    assert!(
        matches!(err, IdentityTargetError::FrozenTopology(_)),
        "{err:?}"
    );
    assert_eq!(before, saved);
}

#[test]
fn collapse_without_the_mark_removes_the_neuron() {
    let result = collapse_identity_target(&relay(false, false), "relay").unwrap();
    assert!(!has_neuron(&result.creature, "relay"));
    // Bypass input-0 -> output-0 carries 2.0 * 3.0.
    assert_eq!(result.creature.synapses.len(), 1);
    assert_eq!(result.creature.synapses[0].weight, 6.0);
}

#[test]
fn collapse_refuses_to_drop_a_frozen_synapse() {
    let err = collapse_identity_target(&relay(false, true), "relay").unwrap_err();
    assert!(
        matches!(err, IdentityTargetError::FrozenTopology(_)),
        "{err:?}"
    );
}

// ---- merge_shared_signature_neurons -------------------------------------

/// h-a and h-b share input-0, so h-b (the later twin) is merged into h-a.
fn twins(b_frozen: bool, out_edge_frozen: bool) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("hidden", "h-a", 0.1, false),
            neuron("hidden", "h-b", 0.5, b_frozen),
            neuron("output", "output-0", 0.0, false),
        ],
        vec![
            edge("input-0", "h-a", 1.0, false),
            edge("input-0", "h-b", 2.0, false),
            edge("h-a", "output-0", 0.5, false),
            edge("h-b", "output-0", 0.25, out_edge_frozen),
        ],
    )
}

#[test]
fn merge_refuses_to_remove_a_frozen_twin() {
    let err = merge_shared_signature_neurons(&twins(true, false)).unwrap_err();
    assert!(
        matches!(err, SignatureMergeError::FrozenTopology(_)),
        "{err:?}"
    );
}

#[test]
fn merge_without_the_mark_removes_the_twin() {
    let merged = merge_shared_signature_neurons(&twins(false, false)).unwrap();
    assert_eq!(merged.removed_neurons, 1);
    assert!(!has_neuron(&merged.creature, "h-b"));
}

#[test]
fn merge_refuses_to_drop_a_frozen_synapse() {
    let err = merge_shared_signature_neurons(&twins(false, true)).unwrap_err();
    assert!(
        matches!(err, SignatureMergeError::FrozenTopology(_)),
        "{err:?}"
    );
}

// ---- fold_observed_constants --------------------------------------------

/// h(bias 0.5) <- input-0 (2.0), input-1 (3.0); h -> output-0.
fn sum(h_frozen: bool, in0_frozen: bool) -> CreatureExport {
    creature(
        2,
        vec![
            neuron("hidden", "h", 0.5, h_frozen),
            neuron("output", "output-0", 0.0, false),
        ],
        vec![
            edge("input-0", "h", 2.0, in0_frozen),
            edge("input-1", "h", 3.0, false),
            edge("h", "output-0", 1.0, false),
        ],
    )
}

fn obs0() -> [ObservedConstant; 1] {
    [ObservedConstant {
        input: 0,
        value: 1.5,
    }]
}

#[test]
fn fold_refuses_to_drop_an_edge_into_a_frozen_neuron() {
    let err = fold_observed_constants(&sum(true, false), &obs0()).unwrap_err();
    assert!(
        matches!(err, ObservedConstantError::FrozenTopology(_)),
        "{err:?}"
    );
}

#[test]
fn fold_refuses_to_drop_a_frozen_synapse() {
    let err = fold_observed_constants(&sum(false, true), &obs0()).unwrap_err();
    assert!(
        matches!(err, ObservedConstantError::FrozenTopology(_)),
        "{err:?}"
    );
}

#[test]
fn fold_without_the_mark_drops_the_edge_and_folds_its_bias() {
    let folded = fold_observed_constants(&sum(false, false), &obs0()).unwrap();
    assert_eq!(folded.removed_synapses, 1);
    // 0.5 + 2.0 * 1.5 = 3.5
    let h = folded
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "h")
        .unwrap();
    assert_eq!(h.bias, 3.5);
}

#[test]
fn the_frozen_refusal_surfaces_through_score_observed_constants() {
    let result = score_observed_constants(
        &sum(true, false),
        &obs0(),
        |_| {
            Ok::<_, Infallible>(CandidateScore {
                score: 1.0,
                out_of_sample: None,
            })
        },
        || false,
    );
    assert!(
        matches!(
            result,
            Err(ObservedFoldScoreError::Observation(
                ObservedConstantError::FrozenTopology(_)
            ))
        ),
        "{:?}",
        result.err()
    );
}
