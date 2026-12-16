//! Signature merge (Issues #847, #848, #849 and #850): hidden neurons that share the
//! same inward sources with proportional weights, and whose squashes make one
//! an affine image of the other, are merged into the earlier one.
//!
//! Issue #848 adds the point-wise relations (scale, absolute, threshold, odd,
//! even and logistic mirrors), each gated on `c = 0` within tolerance.
//!
//! Issue #849 adds IF pairs: two hidden `IF` neurons reading the same sources in
//! each role, with one positive condition factor and one shared branch factor.
//!
//! Issue #850 lets a removed neuron feed an `IF` target: the survivor's edge in
//! the same role absorbs `alpha * w_B`, and `beta * w_B` rides a bias-1 support
//! constant's edge into that role, because an `IF` bias cannot carry it.
//!
//! Oracle: every merged creature is graded against the INPUT creature on a
//! test-local set of 25 deterministic probe rows, scored through
//! `compile_creature(..).activate(..)`. Expected values never come from the
//! pass or from its own internal probe. Output tolerance is absolute 1e-5
//! (the fixtures keep outputs of order one).

use std::collections::BTreeMap;

use neat_core::creature::{MemeticExport, MemeticWeightRowExport, MemeticWeights};
use neat_core::{
    CreatureExport, MAX_SUPPORT_CONSTANTS, NeuronExport, SUPPORT_CONSTANT_BIAS,
    SignatureMergeError, SynapseExport, compile_creature, merge_shared_signature_neurons,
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
        tags: None,
        frozen: None,
    }
}

fn edge(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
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

/// A dead-end fixture: an IDENTITY pair whose wrong merge only ever touches `t`,
/// a hidden neuron with no path to any output. `h-a` feeds `output-0`, so both
/// members keep an outward edge, while `h-b` feeds only `t` (listed after
/// `h-b`). The probe compares outputs only, so it cannot see damage to `t`:
/// only the decline rule under test can refuse the merge, not the self-guard.
fn dead_end(wa: [f64; 2], wb: [f64; 2], t_squash: &str, t_type: &str) -> CreatureExport {
    let mut synapses = vec![
        edge("input-0", "h-a", wa[0]),
        edge("input-1", "h-a", wa[1]),
        edge("input-0", "h-b", wb[0]),
        edge("input-1", "h-b", wb[1]),
    ];
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "t", 0.25));
    creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", 0.1, "IDENTITY"),
            neuron("hidden", "h-b", 0.5, "IDENTITY"),
            neuron(t_type, "t", 0.3, t_squash),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    )
}

/// `BASE` scaled per input, for the proportional weights of `dead_end`.
fn scaled(k0: f64, k1: f64) -> [f64; 2] {
    [BASE[0] * k0, BASE[1] * k1]
}

fn assert_merges_one(input: &CreatureExport, what: &str) {
    let control = merge_shared_signature_neurons(input).unwrap();
    assert_eq!(control.removed_neurons, 1, "{what}");
}

fn probe_rows() -> Vec<Vec<f32>> {
    (0..PROBE_ROWS)
        .map(|r| {
            (0..INPUTS)
                .map(|i| ((r * 7 + i * 13) % 29) as f32 / 7.0 - 2.0)
                .collect()
        })
        .collect()
}

fn outputs(creature: &CreatureExport, row: &[f32]) -> Vec<f32> {
    let mut net = compile_creature(creature).unwrap();
    net.activate(row, creature.output)
}

/// Every probe-row output where `merged` differs from `input` by more than
/// `OUT_TOL`, as `(row, expected, got)`.
fn probe_mismatches(input: &CreatureExport, merged: &CreatureExport) -> Vec<(Vec<f32>, f32, f32)> {
    assert_eq!(input.output, merged.output);
    let mut out = Vec::new();
    for row in probe_rows() {
        let expected = outputs(input, &row);
        let got = outputs(merged, &row);
        for (e, g) in expected.iter().zip(&got) {
            if (e - g).abs() > OUT_TOL {
                out.push((row.clone(), *e, *g));
            }
        }
    }
    out
}

fn assert_probe_parity(input: &CreatureExport, merged: &CreatureExport) {
    let bad = probe_mismatches(input, merged);
    assert!(bad.is_empty(), "(row, expected, got): {bad:?}");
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
    // input-0 ratio is 2, input-1 ratio is 3.
    assert_declined(&dead_end(BASE, scaled(2.0, 3.0), "IDENTITY", "hidden"));
    assert_merges_one(
        &dead_end(BASE, scaled(2.0, 2.0), "IDENTITY", "hidden"),
        "control: ratios 2 and 2",
    );
}

#[test]
fn a_ratio_that_overflows_is_not_proportional() {
    // Input-0 ratio is 2.0 / 1.0 = 2; input-1 ratio is 1e10 / 1e-300 = inf in
    // f64. Without a finiteness check `inf > tol * inf` is false, so 2 and inf
    // would count as proportional.
    assert_declined(&dead_end([1.0, 1e-300], [2.0, 1e10], "IDENTITY", "hidden"));
    assert_merges_one(
        &dead_end([1.0, 1e-300], [2.0, 2e-300], "IDENTITY", "hidden"),
        "control: ratios 2 and 2",
    );
}

#[test]
fn a_zero_weight_against_a_non_zero_weight_is_not_proportional() {
    assert_declined(&dead_end([0.7, 0.0], [1.4, 0.3], "IDENTITY", "hidden"));
    assert_merges_one(
        &dead_end([0.7, 0.0], [1.4, 0.0], "IDENTITY", "hidden"),
        "control: zero against zero",
    );
}

#[test]
fn removed_neuron_feeding_an_aggregate_target_is_declined() {
    let control = dead_end(BASE, scaled(2.0, 2.0), "IDENTITY", "hidden");
    assert_merges_one(&control, "control: IDENTITY target");
    // `MEAN` left this list with Issue #977: its name is unknown to core.
    for aggregate in ["MAXIMUM", "MINIMUM"] {
        assert_declined(&dead_end(BASE, scaled(2.0, 2.0), aggregate, "hidden"));
    }
}

#[test]
fn removed_neuron_feeding_a_constant_target_is_declined() {
    // beta = c = 0.5 - 2 * 0.1 = 0.3 != 0, so folding would move t's bias.
    assert_declined(&dead_end(BASE, scaled(2.0, 2.0), "IDENTITY", "constant"));
    assert_merges_one(
        &dead_end(BASE, scaled(2.0, 2.0), "IDENTITY", "hidden"),
        "control: hidden IDENTITY target",
    );
}

#[test]
fn self_loop_on_the_removed_neuron_is_declined() {
    // The self-loop puts h-b into its own inward set, so the signature rule
    // declines it first: it no longer shares h-a's signature at all.
    let mut input = pair("IDENTITY", 2.0, 0.1, 0.5, 0.5, 0.25);
    input.forward_only = false;
    assert_merges_one(&input, "control: no recurrent edge");
    input.synapses.push(edge("h-b", "h-b", 0.3));
    assert_declined(&input);
}

/// A dead-end hidden `x` listed BEFORE `h-a`; `h-b` also feeds it (a backward
/// edge) when `backward` is set. `h-b` feeds `output-0` as well.
fn backward_fixture(backward: bool) -> CreatureExport {
    let mut synapses = inward("h-a", 1.0);
    synapses.extend(inward("h-b", 2.0));
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "output-0", 0.25));
    if backward {
        synapses.push(edge("h-b", "x", 0.3));
    }
    creature_of(
        INPUTS,
        false,
        vec![
            neuron("hidden", "x", 0.0, "IDENTITY"),
            neuron("hidden", "h-a", 0.1, "IDENTITY"),
            neuron("hidden", "h-b", 0.5, "IDENTITY"),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    )
}

#[test]
fn backward_edge_from_the_removed_neuron_is_declined() {
    assert_declined(&backward_fixture(true));
    assert_merges_one(&backward_fixture(false), "control: no backward edge");
}

#[test]
fn recurrent_inward_edge_into_the_pair_is_declined() {
    // y is listed after h-b, so y -> h-a and y -> h-b are recurrent inward
    // edges; the weights are proportional (k = 2) so the signatures still match.
    let fixture = |recurrent: bool| {
        let mut synapses = inward("h-a", 1.0);
        synapses.extend(inward("h-b", 2.0));
        if recurrent {
            synapses.push(edge("y", "h-a", 0.6));
            synapses.push(edge("y", "h-b", 1.2));
        }
        synapses.push(edge("h-a", "output-0", 0.5));
        synapses.push(edge("h-b", "output-0", 0.25));
        synapses.push(edge("y", "output-0", 0.1));
        creature_of(
            INPUTS,
            false,
            vec![
                neuron("hidden", "h-a", 0.1, "IDENTITY"),
                neuron("hidden", "h-b", 0.5, "IDENTITY"),
                neuron("hidden", "y", 0.4, "IDENTITY"),
                neuron("output", "output-0", 0.2, "IDENTITY"),
            ],
            synapses,
        )
    };
    assert_declined(&fixture(true));
    assert_merges_one(&fixture(false), "control: no y edges");
}

#[test]
fn one_recurrent_member_leaves_its_whole_group_unmerged() {
    // h-c alone has a backward edge to the earlier dead-end x; h-a and h-b
    // would merge on their own, but the group is left whole.
    let fixture = |backward: bool| {
        let mut c = three_identity_group();
        c.forward_only = false;
        c.neurons.insert(0, neuron("hidden", "x", 0.0, "IDENTITY"));
        if backward {
            c.synapses.push(edge("h-c", "x", 0.3));
        }
        c
    };
    assert_declined(&fixture(true));
    let control = merge_shared_signature_neurons(&fixture(false)).unwrap();
    assert_eq!(control.removed_neurons, 2, "control: no backward edge");
}

#[test]
fn relu6_pair_with_no_affine_relation_is_declined_but_relu_twins_merge() {
    // k = 2 and b_B = 2 * b_A: RELU6 clamps at 6, so relu6(2u) != 2 relu6(u)
    // and RELU6 stays exact-twin only. (RELU itself now scales: Issue #848.)
    assert_declined(&pair("ReLU6", 2.0, 0.1, 0.2, 0.5, 0.25));
    let twins = pair("RELU", 1.0, 0.1, 0.1, 0.5, 0.25);
    let result = merge_shared_signature_neurons(&twins).unwrap();
    assert_eq!(result.removed_neurons, 1);
    assert_probe_parity(&twins, &result.creature);
}

/// Like `pair`, but A's inward weights are `BASE * s` and B's are
/// `BASE * s * k`, with `bb = k * ba` (so `c = 0`) and outward weights
/// `wa = 0.5`, `wb = 0.25`.
fn matching_pair(squash: &str, s: f64, k: f64, ba: f64) -> CreatureExport {
    let mut synapses = inward("h-a", s);
    synapses.extend(inward("h-b", s * k));
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "output-0", 0.25));
    creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", ba, squash),
            neuron("hidden", "h-b", k * ba, squash),
            neuron("output", "output-0", 0.2, "IDENTITY"),
        ],
        synapses,
    )
}

/// `(squash, s, k, ba, alpha, beta, derivation)`.
type Row = (&'static str, f64, f64, f64, f64, f64, &'static str);

const MATCHING_ROWS: &[Row] = &[
    ("RELU", 1.0, 2.0, 0.1, 2.0, 0.0, "relu(2u) = 2 relu(u)"),
    (
        "LeakyReLU",
        1.0,
        2.0,
        0.1,
        2.0,
        0.0,
        "leaky(2u) = 2 leaky(u)",
    ),
    (
        "SQRT",
        1.0,
        4.0,
        0.1,
        2.0,
        0.0,
        "sqrt(4u) = 2 sqrt(u); both 0 for u < 0",
    ),
    (
        "ABSOLUTE",
        1.0,
        -3.0,
        0.1,
        3.0,
        0.0,
        "|-3u| = 3|u|; fitted k = -2.9999999999999996 and bb = -0.30000000000000004 round so c = -5.6e-17, zero within tolerance",
    ),
    ("STEP", 1.0, 2.0, 0.1, 1.0, 0.0, "step(2u) = step(u)"),
    (
        "BIPOLAR",
        1.0,
        2.0,
        0.1,
        1.0,
        0.0,
        "bipolar(2u) = bipolar(u)",
    ),
    ("TANH", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    ("SINE", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    ("ArcTan", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    (
        "BIPOLAR_SIGMOID",
        1.0,
        -1.0,
        0.1,
        -1.0,
        0.0,
        "odd: f(-u) = -f(u)",
    ),
    ("SOFTSIGN", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    ("HARD_TANH", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    ("ISRU", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    ("Cube", 1.0, -1.0, 0.1, -1.0, 0.0, "odd: f(-u) = -f(u)"),
    (
        "TAN",
        0.5,
        -1.0,
        0.1,
        -1.0,
        0.0,
        "odd: f(-u) = -f(u); s = 0.5 keeps |u| < pi/2",
    ),
    ("GAUSSIAN", 1.0, -1.0, 0.1, 1.0, 0.0, "even: f(-u) = f(u)"),
    ("Cosine", 1.0, -1.0, 0.1, 1.0, 0.0, "even: f(-u) = f(u)"),
    ("SQUARE", 1.0, -1.0, 0.1, 1.0, 0.0, "even: f(-u) = f(u)"),
    (
        "LOGISTIC",
        1.0,
        -1.0,
        0.1,
        -1.0,
        1.0,
        "logistic(-u) = 1 - logistic(u)",
    ),
];

#[test]
fn every_point_wise_relation_folds_with_its_derived_alpha_and_beta() {
    for &(squash, s, k, ba, alpha, beta, why) in MATCHING_ROWS {
        eprintln!("row {squash} (k = {k}): {why}");
        let input = matching_pair(squash, s, k, ba);
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{squash}: {why}");
        let m = &result.creature;
        assert_b_gone(&input, m);
        assert_probe_parity(&input, m);
        // w(h-a -> out) = wa + alpha * wb and the bias gains beta * wb.
        assert_close(weight_of(m, "h-a", "output-0"), 0.5 + alpha * 0.25);
        assert_close(bias_of(m, "output-0"), 0.2 + beta * 0.25);
    }
}

/// `dead_end` with `h-a` and `h-b` carrying `squash` and the given biases:
/// `h-b` feeds only the dead-end `t`, so a wrong merge moves no output and the
/// self-guard cannot mask a missing decline.
fn dead_end_pair(squash: &str, k: f64, ba: f64, bb: f64) -> CreatureExport {
    let mut c = dead_end(BASE, scaled(k, k), "IDENTITY", "hidden");
    for n in &mut c.neurons {
        match n.uuid.as_str() {
            "h-a" => {
                n.squash = Some(squash.to_string());
                n.bias = ba;
            }
            "h-b" => {
                n.squash = Some(squash.to_string());
                n.bias = bb;
            }
            _ => {}
        }
    }
    c
}

#[test]
fn step_and_bipolar_are_declined_at_a_negative_ratio_but_merge_at_a_positive_one() {
    // Both map 0 to their low value, so the mirror is not exact at u = 0.
    for squash in ["STEP", "BIPOLAR"] {
        assert_declined(&dead_end_pair(squash, -1.0, 0.1, -0.1));
        assert_merges_one(
            &dead_end_pair(squash, 2.0, 0.1, 0.2),
            &format!("control: {squash} at k = 2"),
        );
    }
}

#[test]
fn an_odd_mirror_with_a_non_zero_offset_is_declined() {
    // c = -0.1 + 0.3 - (-1 * 0.1) = 0.3 != 0.
    assert_declined(&dead_end_pair("TANH", -1.0, 0.1, -0.1 + 0.3));
    assert_merges_one(
        &dead_end_pair("TANH", -1.0, 0.1, -0.1),
        "control: TANH at k = -1, c = 0",
    );
}

#[test]
fn relu_at_a_negative_ratio_is_declined_but_merges_at_a_positive_one() {
    assert_declined(&dead_end_pair("RELU", -2.0, 0.1, -0.2));
    assert_merges_one(
        &dead_end_pair("RELU", 2.0, 0.1, 0.2),
        "control: RELU at k = 2",
    );
}

#[test]
fn squashes_with_no_scale_or_mirror_relation_stay_exact_twin_only() {
    // RELU6 clamps at 6, so relu6(2u) != 2 relu6(u); the rest have no affine
    // image of themselves at all.
    for squash in [
        "ReLU6",
        "SELU",
        "ELU",
        "Softplus",
        "Swish",
        "Mish",
        "GELU",
        "BENT_IDENTITY",
        "Exponential",
        "LogSigmoid",
        "StdInverse",
    ] {
        eprintln!("squash {squash}");
        assert_declined(&dead_end_pair(squash, 2.0, 0.1, 0.2));
        assert_declined(&dead_end_pair(squash, -1.0, 0.1, -0.1));
        assert_merges_one(
            &dead_end_pair(squash, 1.0, 0.1, 0.1),
            &format!("control: {squash} twins"),
        );
    }
}

#[test]
fn every_relation_is_declined_when_the_offset_is_not_zero() {
    // Each row is exercised at its own k with b_B = k * b_A + d. d = 1e-6 is
    // far above the 1e-9 relative tolerance, so only the c = 0 gate can refuse.
    for &(squash, _s, k, ba, _alpha, _beta, _why) in MATCHING_ROWS {
        for d in [0.3, 1e-6] {
            eprintln!("squash {squash} (k = {k}), d = {d}");
            assert_declined(&dead_end_pair(squash, k, ba, k * ba + d));
        }
        assert_merges_one(
            &dead_end_pair(squash, k, ba, k * ba),
            &format!("control: {squash} at k = {k}, c = 0"),
        );
    }
}

#[test]
fn every_mirror_is_declined_when_the_ratio_is_not_minus_one() {
    // c = 0 throughout, so only the k = -1 test can refuse. The control is the
    // k = -1 merge in `every_relation_is_declined_when_the_offset_is_not_zero`.
    for &(squash, _s, k, ba, _alpha, _beta, _why) in MATCHING_ROWS {
        if k != -1.0 {
            continue;
        }
        for kk in [-2.0, -1.001] {
            eprintln!("squash {squash}, kk = {kk}");
            assert_declined(&dead_end_pair(squash, kk, ba, kk * ba));
        }
    }
}

fn threshold_guard_input(w_b: f64) -> CreatureExport {
    creature_of(
        1,
        true,
        vec![
            neuron("hidden", "h-a", 1.0, "STEP"),
            neuron("hidden", "h-b", 2.0, "STEP"),
            neuron("output", "output-0", -1.0, "STEP"),
        ],
        vec![
            edge("input-0", "h-a", 1.0),
            edge("input-0", "h-b", 2.0),
            edge("h-a", "output-0", 1.0),
            edge("h-b", "output-0", w_b),
        ],
    )
}

#[test]
fn a_threshold_merge_that_flips_an_output_after_f32_rounding_is_refused() {
    // k = 2, c = 0: Threshold applies (alpha 1, beta 0). On input 0 both hidden
    // are 1; original STEP(-1 + 1 + 1e-8) = 1, but 1 + 1e-8 rounds to f32 1.0
    // so the merged STEP(0) = 0. The self-guard must refuse.
    // The control (w_B = 0.25) can only merge through the Threshold relation
    // (k = 2, not bit-identical), so the refusal is the self-guard's.
    let input = threshold_guard_input(1e-8);
    assert_eq!(outputs(&input, &[0.0])[0], 1.0);

    let mut hand_merged = input.clone();
    hand_merged.neurons.retain(|n| n.uuid != "h-b");
    hand_merged.synapses = vec![
        edge("input-0", "h-a", 1.0),
        edge("h-a", "output-0", 1.0 + 1e-8),
    ];
    assert_eq!(
        outputs(&hand_merged, &[0.0])[0],
        0.0,
        "the merge would really flip the output"
    );

    assert_declined(&input);
    assert_merges_one(
        &threshold_guard_input(0.25),
        "control: a weight that survives f32 rounding",
    );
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
fn a_folded_bias_that_overflows_is_an_error_naming_the_target() {
    // k = 1, c = 1e300 - 0 = 1e300, so beta * w_B = 1e300 * 1e300 = inf.
    let input = pair("IDENTITY", 1.0, 0.0, 1e300, 0.5, 1e300);
    assert_eq!(
        merge_shared_signature_neurons(&input),
        Err(SignatureMergeError::NonFiniteBias {
            neuron_uuid: "output-0".into()
        })
    );
}

#[test]
fn a_new_edge_weight_that_overflows_is_an_error_naming_the_removed_neuron() {
    // h-b feeds only output-1, which h-a does not feed: the new edge carries
    // alpha * w_B = 1e300 * 1e300 = inf.
    let mut synapses = inward("h-a", 1.0);
    synapses.extend(inward("h-b", 1e300));
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "output-1", 1e300));
    let input = creature_of(
        INPUTS,
        true,
        vec![
            neuron("hidden", "h-a", 0.0, "IDENTITY"),
            neuron("hidden", "h-b", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.2, "IDENTITY"),
            neuron("output", "output-1", 0.2, "IDENTITY"),
        ],
        synapses,
    );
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

/// A's inward `IF` edges as `(input index, role, weight)`. Two roles from one
/// source into an `IF` are legal.
const IF_EDGES: [(usize, &str, f64); 6] = [
    (0, "condition", 0.6),
    (1, "condition", -0.3),
    (0, "positive", 0.5),
    (1, "positive", 0.4),
    (0, "negative", -0.7),
    (1, "negative", 0.8),
];

/// Knobs for `if_pair_with`: per-input condition, positive and negative
/// factors from A's weights to B's, plus the untyped variant.
struct IfOptions {
    cond: [f64; 2],
    pos: [f64; 2],
    neg: [f64; 2],
    dead_end: bool,
    /// B edges of this role carry no synapse type (a standard edge).
    untyped_role: Option<&'static str>,
}

fn if_pair_with(o: &IfOptions) -> CreatureExport {
    let mut synapses = Vec::new();
    for (source, role, w) in IF_EDGES {
        synapses.push(typed(&format!("input-{source}"), "h-a", w, role));
    }
    for (source, role, w) in IF_EDGES {
        let factor = match role {
            "condition" => o.cond[source],
            "positive" => o.pos[source],
            _ => o.neg[source],
        };
        let from = format!("input-{source}");
        if o.untyped_role == Some(role) {
            synapses.push(edge(&from, "h-b", w * factor));
            continue;
        }
        synapses.push(typed(&from, "h-b", w * factor, role));
    }
    synapses.push(edge("h-a", "output-0", 0.5));
    let mut neurons = vec![
        neuron("hidden", "h-a", 0.3, "IF"),
        neuron("hidden", "h-b", -0.2, "IF"),
    ];
    if o.dead_end {
        neurons.push(neuron("hidden", "t", 0.3, "IDENTITY"));
        synapses.push(edge("h-b", "t", 0.25));
    } else {
        synapses.push(edge("h-b", "output-0", 0.25));
    }
    neurons.push(neuron("output", "output-0", 0.2, "IDENTITY"));
    creature_of(INPUTS, true, neurons, synapses)
}

/// Uniform factors per role: condition `cond`, positive `pos`, negative `neg`.
fn if_pair(cond: f64, pos: f64, neg: f64, dead_end: bool) -> CreatureExport {
    if_pair_with(&IfOptions {
        cond: [cond; 2],
        pos: [pos; 2],
        neg: [neg; 2],
        dead_end,
        untyped_role: None,
    })
}

fn inward_roles(c: &CreatureExport, to: &str, role: Option<&str>) -> usize {
    c.synapses
        .iter()
        .filter(|s| s.to_uuid == to && s.synapse_type.as_deref() == role)
        .count()
}

#[test]
fn an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases() {
    let input = if_pair(2.0, -1.5, -1.5, false);
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert_b_gone(&input, m);
    for role in ["condition", "positive", "negative"] {
        assert_eq!(inward_roles(m, "h-b", Some(role)), 0, "no {role} into h-b");
    }
    assert_probe_parity(&input, m);
    // alpha = k = -1.5, so w(h-a -> out) = 0.5 + (-1.5)(0.25) = 0.125.
    assert_close(weight_of(m, "h-a", "output-0"), 0.125);
    // beta = bias_B - k * bias_A = -0.2 - (-1.5)(0.3) = 0.25, so the output
    // bias is 0.2 + 0.25 * 0.25 = 0.2625.
    assert_close(bias_of(m, "output-0"), 0.2625);

    // Vacuous-oracle guard: A's condition sum is positive on some probe rows
    // and non-positive on others, so both branches are exercised.
    let (mut positive, mut non_positive) = (0, 0);
    for row in probe_rows() {
        let cond = 0.6 * f64::from(row[0]) - 0.3 * f64::from(row[1]);
        if cond > 0.0 {
            positive += 1;
        } else {
            non_positive += 1;
        }
    }
    assert!(positive > 0, "some rows take the positive branch");
    assert!(non_positive > 0, "some rows take the negative branch");
}

#[test]
fn a_standard_edge_into_an_if_pairs_with_a_positive_edge() {
    let options = |untyped_role, dead_end| IfOptions {
        cond: [2.0; 2],
        pos: [-1.5; 2],
        neg: [-1.5; 2],
        dead_end,
        untyped_role,
    };
    let input = if_pair_with(&options(Some("positive"), false));
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert_b_gone(&input, m);
    assert_probe_parity(&input, m);
    // Same derivation as the all-typed pair: alpha = -1.5, beta = 0.25.
    assert_close(weight_of(m, "h-a", "output-0"), 0.125);
    assert_close(bias_of(m, "output-0"), 0.2625);

    // A standard edge is a positive edge, never a negative one.
    assert_declined(&if_pair_with(&options(Some("negative"), true)));
    assert_merges_one(
        &if_pair_with(&options(None, true)),
        "control: every role typed",
    );
}

#[test]
fn an_if_pair_whose_condition_factor_is_negative_is_declined() {
    assert_declined(&if_pair(-2.0, -1.5, -1.5, true));
    assert_merges_one(&if_pair(2.0, -1.5, -1.5, true), "control: cond x2");
}

#[test]
fn an_if_pair_whose_positive_and_negative_factors_differ_is_declined() {
    assert_declined(&if_pair(2.0, -1.5, 2.0, true));
    assert_merges_one(&if_pair(2.0, -1.5, -1.5, true), "control: neg x-1.5");
}

/// A and B draw on the same two sources, but each source plays a different
/// role in B. Every B weight is exactly 2x A's weight from the same source in
/// the same sorted position, so a role-blind key would group the pair and the
/// ratio fit would accept it; only keying the inward edges by (source, role)
/// puts them in different signature groups and refuses it.
fn role_keyed_if_pair(b_roles: [(&str, &str, f64); 4]) -> CreatureExport {
    let mut synapses = vec![
        typed("input-0", "h-a", 0.6, "condition"),
        typed("input-1", "h-a", 0.4, "positive"),
        typed("input-0", "h-a", -0.7, "negative"),
        typed("input-1", "h-a", 0.8, "negative"),
    ];
    for (source, role, w) in b_roles {
        synapses.push(typed(source, "h-b", w, role));
    }
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "t", 0.25));
    let neurons = vec![
        neuron("hidden", "h-a", 0.3, "IF"),
        neuron("hidden", "h-b", -0.2, "IF"),
        neuron("hidden", "t", 0.3, "IDENTITY"),
        neuron("output", "output-0", 0.2, "IDENTITY"),
    ];
    creature_of(INPUTS, true, neurons, synapses)
}

#[test]
fn an_if_pair_whose_sources_differ_by_role_is_declined() {
    // B's roles are swapped: input-0 is POSITIVE (A: condition) and input-1 is
    // CONDITION (A: positive), so the (source, role) keys differ.
    assert_declined(&role_keyed_if_pair([
        ("input-0", "positive", 1.2),
        ("input-1", "condition", 0.8),
        ("input-0", "negative", -1.4),
        ("input-1", "negative", 1.6),
    ]));
    // Control: identical weights, but B's roles match A's, so the same
    // (source, role) keys group the pair and every ratio is 2.
    assert_merges_one(
        &role_keyed_if_pair([
            ("input-0", "condition", 1.2),
            ("input-1", "positive", 0.8),
            ("input-0", "negative", -1.4),
            ("input-1", "negative", 1.6),
        ]),
        "control: roles match",
    );
}

#[test]
fn an_if_pair_whose_condition_weights_are_not_proportional_is_declined() {
    let fixture = |cond: [f64; 2]| {
        if_pair_with(&IfOptions {
            cond,
            pos: [-1.5; 2],
            neg: [-1.5; 2],
            dead_end: true,
            untyped_role: None,
        })
    };
    assert_declined(&fixture([2.0, 3.0]));
    assert_merges_one(&fixture([2.0, 2.0]), "control: x2 on both");
}

/// An exact-twin `IF` pair where each neuron takes both an untyped (standard)
/// edge and a `positive` edge from `input-0` — legal, since only the parsed
/// types must differ. Both edges play the positive role, so they share a
/// `(source, role)` key; `b_reversed` lists B's two in the opposite order to
/// A's. The two weights differ, so pairing A's untyped edge with B's positive
/// one would see ratios 0.9/0.5 and 0.5/0.9 and refuse a pair that is in fact
/// bit-identical.
fn if_twin_with_untyped_and_positive_from_one_source(b_reversed: bool) -> CreatureExport {
    let shared = |to: &str| {
        (
            edge("input-0", to, 0.5),
            typed("input-0", to, 0.9, "positive"),
        )
    };
    let mut synapses = Vec::new();
    for (to, reversed) in [("h-a", false), ("h-b", b_reversed)] {
        let (untyped, positive) = shared(to);
        if reversed {
            synapses.extend([positive, untyped]);
        } else {
            synapses.extend([untyped, positive]);
        }
        synapses.push(typed("input-1", to, 0.6, "condition"));
        synapses.push(typed("input-1", to, 0.8, "negative"));
    }
    synapses.push(edge("h-a", "output-0", 0.5));
    synapses.push(edge("h-b", "output-0", 0.25));
    let neurons = vec![
        neuron("hidden", "h-a", 0.3, "IF"),
        neuron("hidden", "h-b", 0.3, "IF"),
        neuron("output", "output-0", 0.2, "IDENTITY"),
    ];
    creature_of(INPUTS, true, neurons, synapses)
}

#[test]
fn an_exact_twin_if_pair_merges_whatever_order_its_shared_role_edges_are_listed() {
    // Fixture guard: the creature compiles, so both edges from input-0 are legal.
    let reordered = if_twin_with_untyped_and_positive_from_one_source(true);
    compile_creature(&reordered).expect("an untyped and a positive edge from one source compile");
    for (b_reversed, what) in [(false, "same order"), (true, "opposite order")] {
        let input = if_twin_with_untyped_and_positive_from_one_source(b_reversed);
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{what}");
        let m = &result.creature;
        assert_b_gone(&input, m);
        assert_probe_parity(&input, m);
        // Exact twins: k = 1, c = 0, so w(h-a -> out) = 0.5 + 0.25 = 0.75 and
        // the output bias is unchanged at 0.2.
        assert_close(weight_of(m, "h-a", "output-0"), 0.75);
        assert_close(bias_of(m, "output-0"), 0.2);
    }
}

// ---- Issue #850: a removed neuron feeding an IF target ----

const ROLES: [&str; 3] = ["condition", "positive", "negative"];
const W_A: f64 = 0.6;
const W_B: f64 = 0.25;
/// `k = 2` and `beta = 0.5 - 2 * 0.1 = 0.3` for the default biases.
const ALPHA: f64 = 2.0;
const BETA: f64 = 0.3;
/// `input-0`'s extra condition weight in the condition-role fixture. It shifts
/// the condition sum so that on some probe rows `beta * w_B` alone decides
/// which branch is taken (see `assert_beta_decides_a_branch`).
const COND_X0: f64 = -1.0;

/// `h-a` / `h-b` (IDENTITY, k = 2) both feed the IF `t` in `role`; `t`'s other
/// two roles come from the inputs. Each listed constant feeds `output-0`.
/// When `role` is `condition`, `input-0` also feeds the condition role with
/// `COND_X0`, so the probe rows see the `beta * w_B` term.
fn if_target_pair_with(role: &str, constants: &[(&str, f64)], b_bias: f64) -> CreatureExport {
    let mut neurons: Vec<NeuronExport> = constants
        .iter()
        .map(|(uuid, bias)| NeuronExport {
            id: None,
            neuron_type: "constant".to_string(),
            uuid: (*uuid).to_string(),
            bias: *bias,
            squash: None,
            tags: None,
            frozen: None,
        })
        .collect();
    neurons.push(neuron("hidden", "h-a", 0.1, "IDENTITY"));
    neurons.push(neuron("hidden", "h-b", b_bias, "IDENTITY"));
    neurons.push(neuron("hidden", "t", 0.15, "IF"));
    neurons.push(neuron("output", "output-0", 0.2, "IDENTITY"));
    let mut synapses = inward("h-a", 1.0);
    synapses.extend(inward("h-b", 2.0));
    synapses.push(typed("h-a", "t", W_A, role));
    synapses.push(typed("h-b", "t", W_B, role));
    if role == "condition" {
        synapses.push(typed("input-0", "t", COND_X0, role));
    }
    // The two roles the pair does not feed.
    for other in ROLES.iter().filter(|r| **r != role) {
        match *other {
            "condition" => {
                synapses.push(typed("input-0", "t", 1.0, other));
                synapses.push(typed("input-1", "t", 0.55, other));
            }
            "positive" => synapses.push(typed("input-0", "t", 0.9, other)),
            _ => synapses.push(typed("input-1", "t", -1.1, other)),
        }
    }
    synapses.push(edge("t", "output-0", 1.0));
    synapses.push(edge("h-a", "output-0", 0.5));
    for (uuid, _) in constants {
        synapses.push(edge(uuid, "output-0", 0.1));
    }
    creature_of(INPUTS, true, neurons, synapses)
}

fn if_target_pair(role: &str, constants: &[(&str, f64)]) -> CreatureExport {
    if_target_pair_with(role, constants, 0.5)
}

fn constants_of(c: &CreatureExport) -> Vec<&NeuronExport> {
    c.neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .collect()
}

fn edges_from_into_t<'a>(c: &'a CreatureExport, from: &str) -> Vec<&'a SynapseExport> {
    c.synapses
        .iter()
        .filter(|s| s.from_uuid == from && s.to_uuid == "t")
        .collect()
}

/// Condition sum of `t` on a probe row, in plain f64 from the fixture weights.
fn condition_sum(role: &str, row: &[f32]) -> f64 {
    let (x0, x1) = (f64::from(row[0]), f64::from(row[1]));
    if role == "condition" {
        let a = BASE[0] * x0 + BASE[1] * x1 + 0.1;
        let b = 2.0 * (BASE[0] * x0 + BASE[1] * x1) + 0.5;
        W_A * a + W_B * b + COND_X0 * x0
    } else {
        x0 + 0.55 * x1
    }
}

fn assert_condition_takes_both_branches(role: &str) {
    let (mut pos, mut non_pos) = (0, 0);
    for row in probe_rows() {
        let cond = condition_sum(role, &row);
        assert!(cond.abs() > 0.02, "{role}: condition {cond} too near zero");
        if cond > 0.0 {
            pos += 1;
        } else {
            non_pos += 1;
        }
    }
    assert!(
        pos > 0 && non_pos > 0,
        "{role}: {pos} positive, {non_pos} not"
    );
}

/// Vacuous-oracle guard for the condition role, in plain f64 from the fixture
/// constants. `cond` is the condition sum with `beta_term` included. Some probe
/// row must be positive with it and negative without it (so dropping the
/// constant edge flips a branch), and some row must be negative with it and
/// positive with it doubled (so doubling the edge flips a branch). Every
/// value compared is clear of zero by 0.02.
fn assert_beta_decides_a_branch(what: &str, beta_term: f64, cond: impl Fn(&[f32]) -> f64) {
    let rows = probe_rows();
    let flips_when_dropped = rows.iter().any(|row| {
        let c = cond(row);
        c > 0.02 && c - beta_term < -0.02
    });
    let flips_when_doubled = rows.iter().any(|row| {
        let c = cond(row);
        c < -0.02 && c + beta_term > 0.02
    });
    assert!(
        flips_when_dropped,
        "{what}: no probe row where dropping beta flips the branch"
    );
    assert!(
        flips_when_doubled,
        "{what}: no probe row where doubling beta flips the branch"
    );
}

#[test]
fn a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant() {
    for role in ROLES {
        let input = if_target_pair(role, &[]);
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{role}");
        let m = &result.creature;
        // One minted constant, one fewer hidden neuron.
        assert_eq!(m.neurons.len(), input.neurons.len(), "{role}");
        assert!(!has_neuron(m, "h-b"), "{role}");
        assert!(has_neuron(m, "h-a"), "{role}");
        assert_probe_parity(&input, m);
        // w(h-a -> t) = w_A + alpha * w_B = 0.6 + 2.0 * 0.25 = 1.1, same role.
        let a_edges = edges_from_into_t(m, "h-a");
        assert_eq!(a_edges.len(), 1, "{role}");
        assert_close(a_edges[0].weight, W_A + ALPHA * W_B);
        assert_eq!(a_edges[0].synapse_type.as_deref(), Some(role));
        // The IF bias cannot carry beta * w_B, so it is untouched.
        assert_close(bias_of(m, "t"), 0.15);
        // beta * w_B = 0.3 * 0.25 = 0.075 rides one bias-1 constant, same role.
        let consts = constants_of(m);
        assert_eq!(consts.len(), 1, "{role}");
        assert_eq!(consts[0].bias, SUPPORT_CONSTANT_BIAS);
        let c_edges = edges_from_into_t(m, &consts[0].uuid);
        assert_eq!(c_edges.len(), 1, "{role}");
        assert_close(c_edges[0].weight, BETA * W_B);
        assert_eq!(c_edges[0].synapse_type.as_deref(), Some(role));
        assert_condition_takes_both_branches(role);
        if role == "condition" {
            assert_beta_decides_a_branch(role, BETA * W_B, |row| condition_sum(role, row));
        }
    }
}

#[test]
fn the_probe_oracle_sees_a_lost_or_missized_beta_edge_in_every_if_role() {
    // Oracle self-test (AGENTS.md oracle rule 5). The pass's own behaviour
    // guard declines a merge that drops beta, so a mutation in `apply_group`
    // never reaches `assert_probe_parity`. Damage the correct merge directly
    // instead: the oracle must see the constant edge lost, negated or doubled.
    for role in ROLES {
        let input = if_target_pair(role, &[]);
        let merged = merge_shared_signature_neurons(&input).unwrap().creature;
        assert!(probe_mismatches(&input, &merged).is_empty(), "{role}");
        let constant = constants_of(&merged)[0].uuid.clone();
        for scale in [0.0, -1.0, 2.0] {
            let mut damaged = merged.clone();
            for s in damaged
                .synapses
                .iter_mut()
                .filter(|s| s.from_uuid == constant && s.to_uuid == "t")
            {
                s.weight *= scale;
            }
            assert!(
                !probe_mismatches(&input, &damaged).is_empty(),
                "{role}: constant edge scaled by {scale} is invisible to the probe"
            );
        }
    }
}

#[test]
fn an_existing_bias_one_constant_absorbs_beta_into_its_edge_in_that_role() {
    for role in ROLES {
        let mut input = if_target_pair(role, &[("c-1", 1.0), ("c-2", 1.0), ("c-3", 1.0)]);
        input.synapses.push(typed("c-1", "t", 0.4, role));
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{role}");
        let m = &result.creature;
        assert_eq!(constants_of(m).len(), MAX_SUPPORT_CONSTANTS, "{role}");
        // existing 0.4 + beta * w_B = 0.4 + 0.3 * 0.25 = 0.475.
        let c_edges = edges_from_into_t(m, "c-1");
        assert_eq!(c_edges.len(), 1, "{role}");
        assert_close(c_edges[0].weight, 0.4 + BETA * W_B);
        assert!(edges_from_into_t(m, "c-2").is_empty(), "{role}");
        assert_probe_parity(&input, m);
    }
}

#[test]
fn a_constant_with_an_edge_in_a_different_role_is_not_added_to() {
    // c-1 feeds t in `positive`; B feeds t in `condition`, so the constant
    // needs a second edge (a constant may feed an IF in two roles).
    let mut input = if_target_pair("condition", &[("c-1", 1.0)]);
    input.synapses.push(typed("c-1", "t", 0.4, "positive"));
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    let edges = edges_from_into_t(m, "c-1");
    assert_eq!(edges.len(), 2);
    let weight_in = |role: &str| {
        edges
            .iter()
            .find(|s| s.synapse_type.as_deref() == Some(role))
            .unwrap()
            .weight
    };
    assert_close(weight_in("positive"), 0.4);
    assert_close(weight_in("condition"), BETA * W_B);
    assert_eq!(constants_of(m).len(), 1);
    assert_probe_parity(&input, m);
}

fn full_of_other_biases() -> [(&'static str, f64); 3] {
    [("k-1", 0.5), ("k-2", 2.0), ("k-3", -1.5)]
}

#[test]
fn a_full_cap_of_non_bias_one_constants_declines_an_if_target_that_needs_beta() {
    assert_eq!(full_of_other_biases().len(), MAX_SUPPORT_CONSTANTS);
    for role in ROLES {
        assert_declined(&if_target_pair(role, &full_of_other_biases()));
        // Positive control: one slot short, a bias-1 constant is minted.
        let input = if_target_pair(role, &full_of_other_biases()[..MAX_SUPPORT_CONSTANTS - 1]);
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{role}");
        let m = &result.creature;
        assert_eq!(constants_of(m).len(), MAX_SUPPORT_CONSTANTS, "{role}");
        assert_eq!(
            constants_of(m)
                .iter()
                .filter(|n| n.bias == SUPPORT_CONSTANT_BIAS)
                .count(),
            1,
            "{role}"
        );
        assert_probe_parity(&input, m);
    }
}

#[test]
fn a_zero_beta_into_an_if_role_needs_no_support_constant() {
    // b_B = 0.2: c = 0.2 - 2 * 0.1 = 0 exactly, so beta * w_B = 0.
    for role in ROLES {
        let input = if_target_pair_with(role, &full_of_other_biases(), 0.2);
        let result = merge_shared_signature_neurons(&input).unwrap();
        assert_eq!(result.removed_neurons, 1, "{role}");
        let m = &result.creature;
        assert_eq!(constants_of(m).len(), MAX_SUPPORT_CONSTANTS, "{role}");
        assert!(
            constants_of(m)
                .iter()
                .all(|n| n.bias != SUPPORT_CONSTANT_BIAS),
            "{role}: no bias-1 constant appears"
        );
        for (uuid, _) in full_of_other_biases() {
            assert!(edges_from_into_t(m, uuid).is_empty(), "{role}");
        }
        let a_edges = edges_from_into_t(m, "h-a");
        assert_close(a_edges[0].weight, W_A + ALPHA * W_B);
        assert_close(bias_of(m, "t"), 0.15);
        assert_probe_parity(&input, m);
    }
}

/// Insert a constant just before `output-0` (so after `t`) feeding `output-0`.
fn add_late_constant(c: &mut CreatureExport, uuid: &str, bias: f64) {
    let at = c.neurons.iter().position(|n| n.uuid == "output-0").unwrap();
    c.neurons.insert(
        at,
        NeuronExport {
            id: None,
            neuron_type: "constant".to_string(),
            uuid: uuid.to_string(),
            bias,
            squash: None,
            tags: None,
            frozen: None,
        },
    );
    c.synapses.push(edge(uuid, "output-0", 0.1));
}

#[test]
fn a_bias_one_constant_listed_after_the_if_target_is_not_reused() {
    let mut input = if_target_pair("condition", &[]);
    add_late_constant(&mut input, "late-1", 1.0);
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert!(edges_from_into_t(m, "late-1").is_empty());
    assert_eq!(constants_of(m).len(), 2);
    // The minted constant is listed before t.
    let t_at = m.neurons.iter().position(|n| n.uuid == "t").unwrap();
    let minted = m
        .neurons
        .iter()
        .position(|n| n.uuid != "late-1" && n.neuron_type == "constant");
    assert!(minted.unwrap() < t_at);
    assert_probe_parity(&input, m);

    // Cap full and every bias-1 constant sits after t: nothing usable.
    let mut full = if_target_pair("condition", &[]);
    for i in 0..MAX_SUPPORT_CONSTANTS {
        add_late_constant(&mut full, &format!("late-{i}"), 1.0);
    }
    assert_declined(&full);
}

#[test]
fn a_removed_neuron_feeding_maximum_is_declined_even_when_it_reaches_an_output() {
    let mut c = dead_end(BASE, scaled(2.0, 2.0), "MAXIMUM", "hidden");
    c.synapses.push(edge("t", "output-0", 1.0));
    assert_declined(&c);
}

/// Both signs of `cond(row)` appear across the probe rows, none near zero.
fn assert_both_signs_clear_of_zero(what: &str, cond: impl Fn(&[f32]) -> f64) {
    let (mut pos, mut neg) = (0, 0);
    for row in probe_rows() {
        let c = cond(&row);
        assert!(c.abs() > 0.02, "{what}: condition {c} too near zero");
        if c > 0.0 {
            pos += 1;
        } else {
            neg += 1;
        }
    }
    assert!(pos > 0 && neg > 0, "{what}: {pos} positive, {neg} negative");
}

#[test]
fn an_if_edge_in_a_role_the_survivor_does_not_feed_is_redirected_not_folded_into_another_role() {
    // A feeds t in `positive`; B feeds t in `condition`. A source may feed an
    // IF in two roles, so B's edge has no partner under A's (t, condition)
    // key and is redirected to A rather than folded into A's positive edge.
    let mut input = if_target_pair("positive", &[]);
    input
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == "h-b" && s.to_uuid == "t")
        .unwrap()
        .synapse_type = Some("condition".to_string());
    // condition = x0 + 0.55 * x1 + W_B * (2 * s + 0.5), with s = BASE . x,
    // computed in plain f64 and checked against both signs.
    assert_both_signs_clear_of_zero("redirected role", |row| {
        let (x0, x1) = (f64::from(row[0]), f64::from(row[1]));
        let s = BASE[0] * x0 + BASE[1] * x1;
        x0 + 0.55 * x1 + W_B * (2.0 * s + 0.5)
    });
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    assert!(!has_neuron(m, "h-b"));
    let a_edges = edges_from_into_t(m, "h-a");
    assert_eq!(a_edges.len(), 2);
    let weight_in = |role: &str| {
        a_edges
            .iter()
            .find(|s| s.synapse_type.as_deref() == Some(role))
            .unwrap()
            .weight
    };
    // positive stays W_A = 0.6; condition is alpha * w_B = 2.0 * 0.25 = 0.5.
    assert_close(weight_in("positive"), W_A);
    assert_close(weight_in("condition"), ALPHA * W_B);
    // beta * w_B = 0.3 * 0.25 = 0.075 on a minted constant, condition role.
    let consts = constants_of(m);
    assert_eq!(consts.len(), 1);
    assert_eq!(consts[0].bias, SUPPORT_CONSTANT_BIAS);
    let c_edges = edges_from_into_t(m, &consts[0].uuid);
    assert_eq!(c_edges.len(), 1);
    assert_close(c_edges[0].weight, BETA * W_B);
    assert_eq!(c_edges[0].synapse_type.as_deref(), Some("condition"));
    assert_close(bias_of(m, "t"), 0.15);
    assert_probe_parity(&input, m);
}

#[test]
fn an_untyped_edge_into_an_if_folds_into_the_survivors_positive_edge() {
    // An untyped edge into an IF counts as role positive, so B's edge folds
    // into A's positive edge.
    let mut input = if_target_pair("positive", &[]);
    input
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == "h-b" && s.to_uuid == "t")
        .unwrap()
        .synapse_type = None;
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let m = &result.creature;
    // w(h-a -> t) = W_A + alpha * W_B = 0.6 + 0.5 = 1.1, typed positive.
    let a_edges = edges_from_into_t(m, "h-a");
    assert_eq!(a_edges.len(), 1);
    assert_close(a_edges[0].weight, W_A + ALPHA * W_B);
    assert_eq!(a_edges[0].synapse_type.as_deref(), Some("positive"));
    // The minted constant carries beta * w_B = 0.075 and keeps B's (absent) type.
    let consts = constants_of(m);
    assert_eq!(consts.len(), 1);
    let c_edges = edges_from_into_t(m, &consts[0].uuid);
    assert_eq!(c_edges.len(), 1);
    assert_close(c_edges[0].weight, BETA * W_B);
    assert_eq!(c_edges[0].synapse_type, None);
    assert_probe_parity(&input, m);
}

#[test]
fn two_removed_neurons_share_one_minted_support_constant() {
    // h-c: bias 0.7, inward scale 3, so k = 3 and beta = 0.7 - 3 * 0.1 = 0.4.
    let mut input = if_target_pair("condition", &[]);
    let at = input.neurons.iter().position(|n| n.uuid == "t").unwrap();
    input
        .neurons
        .insert(at, neuron("hidden", "h-c", 0.7, "IDENTITY"));
    input.synapses.extend(inward("h-c", 3.0));
    input.synapses.push(typed("h-c", "t", 0.2, "condition"));
    // condition = W_A * (s + 0.1) + W_B * (2s + 0.5) + 0.2 * (3s + 0.7)
    //           + COND_X0 * x0.
    let cond = |row: &[f32]| {
        let x0 = f64::from(row[0]);
        let s = BASE[0] * x0 + BASE[1] * f64::from(row[1]);
        W_A * (s + 0.1) + W_B * (2.0 * s + 0.5) + 0.2 * (3.0 * s + 0.7) + COND_X0 * x0
    };
    assert_both_signs_clear_of_zero("three-member group", cond);
    // The shared constant carries 0.3 * 0.25 + 0.4 * 0.2 = 0.155.
    assert_beta_decides_a_branch("three-member group", 0.3 * W_B + 0.4 * 0.2, cond);
    let result = merge_shared_signature_neurons(&input).unwrap();
    assert_eq!(result.removed_neurons, 2);
    let m = &result.creature;
    assert!(!has_neuron(m, "h-b") && !has_neuron(m, "h-c"));
    // w(h-a -> t) = 0.6 + 2 * 0.25 + 3 * 0.2 = 1.7.
    let a_edges = edges_from_into_t(m, "h-a");
    assert_eq!(a_edges.len(), 1);
    assert_close(a_edges[0].weight, W_A + 2.0 * W_B + 3.0 * 0.2);
    // One shared constant: 0.3 * 0.25 + 0.4 * 0.2 = 0.155.
    let consts = constants_of(m);
    assert_eq!(consts.len(), 1);
    assert_eq!(consts[0].bias, SUPPORT_CONSTANT_BIAS);
    let c_edges = edges_from_into_t(m, &consts[0].uuid);
    assert_eq!(c_edges.len(), 1);
    assert_close(c_edges[0].weight, 0.3 * W_B + 0.4 * 0.2);
    assert_probe_parity(&input, m);
}
