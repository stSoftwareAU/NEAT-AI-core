//! Signature merge (Issue #847): hidden neurons that share the same inward
//! sources with proportional weights, and whose squashes make one an affine
//! image of the other, are merged into the earlier one.
//!
//! Oracle: every merged creature is graded against the INPUT creature on a
//! test-local set of 25 deterministic probe rows, scored through
//! `compile_creature(..).activate(..)`. Expected values never come from the
//! pass or from its own internal probe. Output tolerance is absolute 1e-5
//! (the fixtures keep outputs of order one).

use std::collections::BTreeMap;

use neat_core::creature::{MemeticExport, MemeticWeightRowExport, MemeticWeights};
use neat_core::{
    CreatureExport, NeuronExport, SignatureMergeError, SynapseExport, compile_creature,
    merge_shared_signature_neurons,
};

const PROBE_ROWS: usize = 25;
const INPUTS: usize = 2;
const OUT_TOL: f32 = 1e-5;

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
    }
}

fn edge(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
    }
}

fn typed(from: &str, to: &str, weight: f64, role: &str) -> SynapseExport {
    let mut synapse = edge(from, to, weight);
    synapse.synapse_type = Some(role.to_string());
    synapse
}

fn creature_of(
    input: usize,
    forward_only: bool,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    let output = neurons.iter().filter(|n| n.neuron_type == "output").count();
    CreatureExport {
        input,
        output,
        neurons,
        synapses,
        semantic_version: None,
        forward_only,
        memetic: None,
    }
}

/// Base inward weights of the earlier neuron `h-a`, from input-0 and input-1.
const BASE: [f64; INPUTS] = [0.7, -0.4];

fn inward(uuid: &str, scale: f64) -> Vec<SynapseExport> {
    BASE.iter()
        .enumerate()
        .map(|(i, w)| edge(&format!("input-{i}"), uuid, w * scale))
        .collect()
}

/// A pair `h-a`, `h-b` (B's inward weights are `k` times A's) feeding a single
/// output `output-0` (IDENTITY, bias 0.2) with weights `wa` and `wb`.
fn pair(squash: &str, k: f64, ba: f64, bb: f64, wa: f64, wb: f64) -> CreatureExport {
    let mut synapses = inward("h-a", 1.0);
    synapses.extend(inward("h-b", k));
    synapses.push(edge("h-a", "output-0", wa));
    synapses.push(edge("h-b", "output-0", wb));
    creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", ba, squash),
            neuron("hidden", "h-b", bb, squash),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    )
}

/// Pair with a chosen output squash and edge role, for the aggregate rules.
fn pair_into(target_squash: &str, role: Option<&str>) -> CreatureExport {
    let mut c = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    c.neurons[2].squash = Some(target_squash.to_string());
    if let Some(role) = role {
        for s in &mut c.synapses {
            if s.to_uuid == "output-0" {
                s.synapse_type = Some(role.to_string());
            }
        }
    }
    c
}

fn probe_rows() -> Vec<Vec<f32>> {
    (0..PROBE_ROWS)
        .map(|r| {
            (0..INPUTS)
                .map(|i| ((r * 7 + i * 13) % 17) as f32 / 4.0 - 2.0)
                .collect()
        })
        .collect()
}

fn outputs(creature: &CreatureExport, row: &[f32]) -> Vec<f32> {
    let mut net = compile_creature(creature).unwrap();
    net.activate(row, creature.output)
}

fn assert_probe_parity(input: &CreatureExport, merged: &CreatureExport) {
    assert_eq!(input.output, merged.output);
    for row in probe_rows() {
        let expected = outputs(input, &row);
        let got = outputs(merged, &row);
        for (e, g) in expected.iter().zip(&got) {
            assert!(
                (e - g).abs() <= OUT_TOL,
                "row {row:?}: expected {e}, got {g}"
            );
        }
    }
}

fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12, "{a} != {b}");
}

fn weight_of(c: &CreatureExport, from: &str, to: &str) -> f64 {
    let hits: Vec<_> = c
        .synapses
        .iter()
        .filter(|s| s.from_uuid == from && s.to_uuid == to)
        .collect();
    assert_eq!(hits.len(), 1, "exactly one {from}->{to} edge");
    hits[0].weight
}

fn bias_of(c: &CreatureExport, uuid: &str) -> f64 {
    c.neurons.iter().find(|n| n.uuid == uuid).unwrap().bias
}

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

fn assert_b_gone(input: &CreatureExport, merged: &CreatureExport) {
    assert_eq!(merged.neurons.len(), input.neurons.len() - 1);
    assert!(!has_neuron(merged, "h-b"));
    assert!(has_neuron(merged, "h-a"), "the earlier neuron survives");
    assert!(
        merged
            .synapses
            .iter()
            .all(|s| s.from_uuid != "h-b" && s.to_uuid != "h-b"),
        "no synapse touches the removed neuron"
    );
}

fn assert_declined(input: &CreatureExport) {
    let result = merge_shared_signature_neurons(input).unwrap();
    assert_eq!(result.removed_neurons, 0);
    assert_eq!(&result.creature, input);
}

#[test]
fn a_ratio_that_overflows_is_not_proportional() {
    // Input-0 ratio is 2.0 / 1.0 = 2; input-1 ratio is 1e10 / 1e-300 = inf in
    // f64. Without a finiteness check `inf > tol * inf` is false, so 2 and inf
    // would count as proportional.
    let input = creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", 0.1, "IDENTITY"),
            neuron("hidden", "h-b", 0.5, "IDENTITY"),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        vec![
            edge("input-0", "h-a", 1.0),
            edge("input-1", "h-a", 1e-300),
            edge("input-0", "h-b", 2.0),
            edge("input-1", "h-b", 1e10),
            edge("h-a", "output-0", 0.5),
            edge("h-b", "output-0", 0.25),
        ],
    );
    assert_declined(&input);
}

#[test]
fn exact_twins_with_a_nonlinear_squash_merge_into_the_earlier_neuron() {
    let input = pair("TANH", 1.0, 0.1, 0.1, 0.5, 0.25);
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    assert_b_gone(&input, &result.creature);
    assert_probe_parity(&input, &result.creature);
    // Exact twins: alpha = 1, beta = 0, so w(h-a->out) = 0.5 + 1 * 0.25 and
    // the output bias is 0.2 + 0 * 0.25.
    assert_close(
        weight_of(&result.creature, "h-a", "output-0"),
        0.5 + 1.0 * 0.25,
    );
    assert_close(bias_of(&result.creature, "output-0"), 0.2 + 0.0 * 0.25);
}

#[test]
fn identity_pair_folds_weight_and_bias_and_creates_a_missing_edge() {
    let (k, ba, bb, wa, wb, w2) = (2.0, 0.1, 0.5, 0.5, 0.25, 0.8);
    let mut input = pair("IDENTITY", k, ba, bb, wa, wb);
    input
        .neurons
        .push(neuron("output", "output-1", 0.05, "IDENTITY"));
    input.output = 2;
    input.synapses.push(edge("h-b", "output-1", w2));
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert_b_gone(&input, m);
    assert_probe_parity(&input, m);
    // IDENTITY: alpha = k = 2, c = bb - k*ba = 0.5 - 0.2 = 0.3, beta = c.
    let (alpha, beta) = (k, bb - k * ba);
    assert_close(weight_of(m, "h-a", "output-0"), wa + alpha * wb);
    assert_close(bias_of(m, "output-0"), 0.2 + beta * wb);
    // h-a had no edge to output-1: a fresh one carries alpha * w2.
    assert_close(weight_of(m, "h-a", "output-1"), alpha * w2);
    assert_close(bias_of(m, "output-1"), 0.05 + beta * w2);
}

#[test]
fn complement_pair_folds_with_the_one_minus_k_minus_c_offset() {
    let (k, ba, bb, wa, wb) = (-2.0, 0.1, 0.5, 0.5, 0.25);
    let input = pair("COMPLEMENT", k, ba, bb, wa, wb);
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert_b_gone(&input, m);
    assert_probe_parity(&input, m);
    // COMPLEMENT: alpha = k = -2; c = bb - k*ba = 0.5 + 0.2 = 0.7;
    // beta = 1 - k - c = 1 + 2 - 0.7 = 2.3.
    let c = bb - k * ba;
    let (alpha, beta) = (k, 1.0 - k - c);
    assert_close(weight_of(m, "h-a", "output-0"), wa + alpha * wb);
    assert_close(bias_of(m, "output-0"), 0.2 + beta * wb);
}

fn three_identity_group() -> CreatureExport {
    let mut synapses = inward("h-a", 1.0);
    synapses.extend(inward("h-b", 2.0));
    synapses.extend(inward("h-c", -0.5));
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "output-0", 0.25));
    synapses.push(edge("h-c", "output-0", -0.75));
    creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", 0.1, "IDENTITY"),
            neuron("hidden", "h-b", 0.5, "IDENTITY"),
            neuron("hidden", "h-c", -0.3, "IDENTITY"),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    )
}

#[test]
fn three_member_identity_group_collapses_to_one_survivor_and_reaches_a_fixpoint() {
    let input = three_identity_group();
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 2);
    let m = &result.creature;
    assert_eq!(m.neurons.len(), input.neurons.len() - 2);
    assert!(has_neuron(m, "h-a"));
    assert!(!has_neuron(m, "h-b") && !has_neuron(m, "h-c"));
    assert_probe_parity(&input, m);

    let again = merge_shared_signature_neurons(m).unwrap();
    assert_eq!(again.removed_neurons, 0);
    assert_eq!(&again.creature, m);
}

#[test]
fn pair_with_mismatched_sources_is_declined() {
    let synapses = vec![
        edge("input-0", "h-a", 0.7),
        edge("input-1", "h-b", 1.4),
        edge("h-a", "output-0", 0.5),
        edge("h-b", "output-0", 0.25),
    ];
    let input = creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", 0.1, "IDENTITY"),
            neuron("hidden", "h-b", 0.5, "IDENTITY"),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    );
    assert_declined(&input);
}

#[test]
fn pair_with_non_proportional_weights_is_declined() {
    let mut input = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    // input-0 ratio stays 2, input-1 ratio becomes 3.
    for s in &mut input.synapses {
        if s.from_uuid == "input-1" && s.to_uuid == "h-b" {
            s.weight = BASE[1] * 3.0;
        }
    }
    assert_declined(&input);
}

#[test]
fn removed_neuron_feeding_an_aggregate_target_is_declined() {
    for aggregate in ["MAXIMUM", "MINIMUM", "MEAN"] {
        assert_declined(&pair_into(aggregate, None));
        let control = merge_shared_signature_neurons(&pair_into("IDENTITY", None)).unwrap();
        assert_eq!(control.removed_neurons, 1, "{aggregate} control");
    }
}

#[test]
fn removed_neuron_feeding_an_if_target_is_declined() {
    fn if_fixture(squash: &str) -> CreatureExport {
        let mut c = pair_into(squash, Some("condition"));
        // The IF node also needs its positive and negative roles.
        c.synapses
            .push(typed("input-0", "output-0", 1.0, "positive"));
        c.synapses
            .push(typed("input-1", "output-0", -1.0, "negative"));
        c
    }
    assert_declined(&if_fixture("IF"));
    let control = merge_shared_signature_neurons(&if_fixture("IDENTITY")).unwrap();
    assert_eq!(control.removed_neurons, 1);
}

#[test]
fn self_loop_on_the_removed_neuron_is_declined() {
    let mut input = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    input.forward_only = false;
    let control = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(control.removed_neurons, 1, "control: no recurrent edge");
    input.synapses.push(edge("h-b", "h-b", 0.3));
    assert_declined(&input);
}

#[test]
fn backward_edge_from_the_removed_neuron_is_declined() {
    let mut input = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    input.forward_only = false;
    input.synapses.push(edge("h-b", "h-a", 0.3));
    assert_declined(&input);
}

#[test]
fn relu_pair_with_no_affine_relation_is_declined_but_relu_twins_merge() {
    // k = 2 and b_B = 2 * b_A: B = relu(2u) = 2 relu(u) is NOT claimed, so decline.
    assert_declined(&pair("RELU", 2.0, 0.1, 0.2, 0.5, 0.25));
    let twins = pair("RELU", 1.0, 0.1, 0.1, 0.5, 0.25);
    let result = merge_shared_signature_neurons(&twins).unwrap();
    assert_eq!(result.removed_neurons, 1);
    assert_probe_parity(&twins, &result.creature);
}

fn self_guard_input() -> CreatureExport {
    creature_of(
        1,
        true,
        vec![
            neuron("hidden", "h-a", 1.0, "IDENTITY"),
            neuron("hidden", "h-b", 1.0, "IDENTITY"),
            neuron("output", "output-0", -1.0, "STEP"),
        ],
        vec![edge("h-a", "output-0", 1.0), edge("h-b", "output-0", 1e-8)],
    )
}

#[test]
fn a_merge_that_changes_an_output_after_f32_rounding_returns_the_input_unmodified() {
    // Every hidden value is 1.0. The forward pass sums the bias first, then
    // the synapses in f32: original -1 + 1 + 1e-8 = 1e-8 > 0, so STEP (1 for
    // x > 0, else 0) gives 1. The merged weight 1 + 1e-8 rounds to f32 1.0,
    // giving -1 + 1 = 0, so STEP gives 0. The merge is therefore inexact and
    // must be refused.
    let input = self_guard_input();
    assert_eq!(outputs(&input, &[0.0])[0], 1.0);

    let mut hand_merged = input.clone();
    hand_merged.neurons.retain(|n| n.uuid != "h-b");
    hand_merged.synapses = vec![edge("h-a", "output-0", 1.0 + 1e-8)];
    assert_eq!(
        outputs(&hand_merged, &[0.0])[0],
        0.0,
        "the merge would really flip the output"
    );

    assert_declined(&input);
}

#[test]
fn a_folded_weight_that_overflows_is_an_error_naming_the_removed_neuron() {
    let input = pair("IDENTITY", 1e300, 0.0, 0.0, 0.5, 1e300);
    assert_eq!(
        merge_shared_signature_neurons(&input),
        Err(SignatureMergeError::NonFiniteWeight {
            neuron_uuid: "h-b".into()
        })
    );
}

#[test]
fn memetic_rows_naming_the_removed_neuron_are_pruned() {
    let mut input = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    let mut extra = serde_json::Map::new();
    extra.insert("generation".into(), serde_json::json!(7));
    let row = |to: &str, w: f64| MemeticWeightRowExport {
        from_uuid: Some("input-0".to_string()),
        to_uuid: Some(to.to_string()),
        weight: Some(w),
    };
    input.memetic = Some(MemeticExport {
        biases: BTreeMap::from([("h-a".to_string(), 0.1), ("h-b".to_string(), 0.2)]),
        weights: MemeticWeights::Rows(vec![row("h-b", 0.3), row("h-a", 0.4)]),
        extra,
    });
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let memetic = result.creature.memetic.expect("the record stays");
    assert_eq!(memetic.biases.get("h-b"), None);
    assert_eq!(memetic.biases.get("h-a"), Some(&0.1));
    match memetic.weights {
        MemeticWeights::Rows(rows) => assert_eq!(rows, vec![row("h-a", 0.4)]),
        MemeticWeights::ById(_) => panic!("fixture is the row form"),
    }
    assert_eq!(memetic.extra.get("generation"), Some(&serde_json::json!(7)));
}
