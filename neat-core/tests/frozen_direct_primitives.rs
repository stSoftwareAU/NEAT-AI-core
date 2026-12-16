//! The single-rule compaction primitives and the recorded `f32` replays honour
//! frozen marks when a host calls them directly (Issue #964).
//!
//! A frozen neuron is not removed, keeps its type and squash, and no synapse
//! touching it is added or removed; a frozen synapse keeps its endpoints, role
//! and weight. Each case has a positive control: the same fixture without the
//! mark is rewritten, so a kept neuron cannot come from a fixture the rule
//! never fires on.
//!
//! The oracle reads the creatures directly — the neuron row, and the sorted
//! `(from, to, role)` list of the synapses touching it — rather than calling
//! `check_frozen_topology`, which is the gate under test.

use neat_core::compact_recorded_f32::{collapse_recorded_branches_f32, fold_recorded_constant_f32};
use neat_core::compact_tags::CompactionTags;
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CreatureExport, NeuronExport, SynapseExport,
    aggressive_prune, bypass_complement, collapse_constant_if, fold_constants, fold_identity_chain,
    merge_parallel_bridges, merge_redundant_constants, prune_zero_weight_synapses,
    remove_backward_synapses, simplify_large_weights,
};

fn n(kind: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn e(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn role(mut synapse: SynapseExport, role: &str) -> SynapseExport {
    synapse.synapse_type = Some(role.to_string());
    synapse
}

fn creature(
    input: usize,
    forward_only: bool,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only,
        memetic: None,
    }
}

fn freeze_neuron(mut c: CreatureExport, uuid: &str) -> CreatureExport {
    let row = c.neurons.iter_mut().find(|n| n.uuid == uuid).unwrap();
    row.frozen = Some(true);
    c
}

fn freeze_synapse(mut c: CreatureExport, from: &str, to: &str) -> CreatureExport {
    let row = c
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap();
    row.frozen = Some(true);
    c
}

/// Sorted `(from, to, role)` of every synapse touching `uuid`.
fn touching(c: &CreatureExport, uuid: &str) -> Vec<(String, String, Option<String>)> {
    let mut keys: Vec<_> = c
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid || s.to_uuid == uuid)
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone(),
            )
        })
        .collect();
    keys.sort();
    keys
}

/// The frozen neuron `uuid` of `before` is still in `after` with the same type
/// and squash, still marked, and touched by the same synapses.
fn assert_neuron_kept(before: &CreatureExport, after: &CreatureExport, uuid: &str) {
    let was = before.neurons.iter().find(|n| n.uuid == uuid).unwrap();
    let is = after
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap_or_else(|| panic!("frozen neuron {uuid} was removed"));
    assert_eq!(is.neuron_type, was.neuron_type, "type of {uuid}");
    assert_eq!(is.squash, was.squash, "squash of {uuid}");
    assert_eq!(is.frozen, Some(true), "mark of {uuid}");
    assert_eq!(
        touching(after, uuid),
        touching(before, uuid),
        "synapses of {uuid}"
    );
}

/// The frozen synapse `from -> to` of `before` is still in `after` with the
/// same role and bit-identical weight, still marked.
fn assert_synapse_kept(before: &CreatureExport, after: &CreatureExport, from: &str, to: &str) {
    let was = before
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap();
    let is = after
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to && s.synapse_type == was.synapse_type)
        .unwrap_or_else(|| panic!("frozen synapse {from} -> {to} was removed or re-roled"));
    assert_eq!(
        is.weight.to_bits(),
        was.weight.to_bits(),
        "weight {from} -> {to}"
    );
    assert_eq!(is.frozen, Some(true), "mark {from} -> {to}");
}

fn has(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

// ---- do not remove it ---------------------------------------------------

/// input-0 -> c (COMPLEMENT) -> output-0.
fn complement() -> CreatureExport {
    creature(
        1,
        true,
        vec![
            n("hidden", "c", 0.0, "COMPLEMENT"),
            n("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![e("input-0", "c", 1.0), e("c", "output-0", 2.0)],
    )
}

#[test]
fn complement_bypass_keeps_a_frozen_complement() {
    assert!(!has(&bypass_complement(&complement(), false).creature, "c"));
    let before = freeze_neuron(complement(), "c");
    let out = bypass_complement(&before, false);
    assert!(!out.changed());
    assert_neuron_kept(&before, &out.creature, "c");
}

/// input-0 -> a -> b -> output-0, all IDENTITY (the doctest chain).
fn chain() -> CreatureExport {
    creature(
        1,
        false,
        vec![
            n("hidden", "a", 0.0, "IDENTITY"),
            n("hidden", "b", 0.0, "IDENTITY"),
            n("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            e("input-0", "a", 1.0),
            e("a", "b", 1.0),
            e("b", "output-0", 1.0),
        ],
    )
}

#[test]
fn identity_chain_fold_keeps_a_frozen_relay() {
    let removed = fold_identity_chain(&chain()).removed_neuron.unwrap();
    let before = freeze_neuron(chain(), &removed);
    let out = fold_identity_chain(&before);
    assert_neuron_kept(&before, &out.creature, &removed);
}

#[test]
fn identity_chain_fold_with_tags_honours_a_struct_mark() {
    let removed = fold_identity_chain(&chain()).removed_neuron.unwrap();
    let before = freeze_neuron(chain(), &removed);
    let mut tags = CompactionTags::default();
    let out = neat_core::compact_identity_chain::fold_identity_chain_with_tags(&before, &mut tags);
    assert_neuron_kept(&before, &out.creature, &removed);
}

/// Constant `k` (bias 2) -> output-0 (w 3), plus input-0 -> output-0.
fn constant_feed() -> CreatureExport {
    creature(
        1,
        true,
        vec![
            n("constant", "k", 2.0, "IDENTITY"),
            n("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![e("k", "output-0", 3.0), e("input-0", "output-0", 1.0)],
    )
}

#[test]
fn constant_fold_keeps_a_frozen_constant_and_its_edge() {
    assert!(!has(&fold_constants(&constant_feed()).creature, "k"));
    let before = freeze_neuron(constant_feed(), "k");
    let out = fold_constants(&before);
    assert_neuron_kept(&before, &out.creature, "k");
}

#[test]
fn constant_fold_still_folds_an_unrelated_constant_beside_a_frozen_one() {
    let mut fixture = constant_feed();
    fixture
        .neurons
        .insert(1, n("constant", "j", 5.0, "IDENTITY"));
    fixture.synapses.push(e("j", "output-0", 1.0));
    let before = freeze_neuron(fixture, "k");
    let out = fold_constants(&before);
    assert_neuron_kept(&before, &out.creature, "k");
    assert!(
        !has(&out.creature, "j"),
        "the unfrozen constant still folds"
    );
}

#[test]
fn parallel_bridge_merge_keeps_a_frozen_bridge() {
    // Two IDENTITY bridges into output-0 (the doctest shape).
    let bridges = || {
        creature(
            2,
            true,
            vec![
                n("hidden", "h0", 0.5, "IDENTITY"),
                n("hidden", "h1", 0.25, "IDENTITY"),
                n("output", "output-0", 0.0, "IDENTITY"),
            ],
            vec![
                e("input-0", "h0", 2.0),
                e("h0", "output-0", 3.0),
                e("input-1", "h1", 4.0),
                e("h1", "output-0", 0.5),
            ],
        )
    };
    let control = merge_parallel_bridges(&bridges()).unwrap();
    assert_eq!(control.removed_neurons, 1);
    let removed = if has(&control.creature, "h0") {
        "h1"
    } else {
        "h0"
    };
    let before = freeze_neuron(bridges(), removed);
    let out = merge_parallel_bridges(&before).unwrap();
    assert_neuron_kept(&before, &out.creature, removed);
}

#[test]
fn recorded_constant_replay_keeps_a_frozen_source() {
    let fixture = || {
        creature(
            1,
            false,
            vec![
                n("hidden", "source", 0.0, "IDENTITY"),
                n("output", "output-0", 1.0, "IDENTITY"),
            ],
            vec![e("input-0", "source", 2.0), e("source", "output-0", 4.0)],
        )
    };
    let mut control = fixture();
    fold_recorded_constant_f32(&mut control, "source", 1.0);
    assert!(!has(&control, "source"));

    let before = freeze_neuron(fixture(), "source");
    let mut after = before.clone();
    fold_recorded_constant_f32(&mut after, "source", 1.0);
    assert_neuron_kept(&before, &after, "source");
    assert_eq!(
        after, before,
        "a refused replay leaves the creature as it was"
    );
}

#[test]
fn recorded_branch_collapse_keeps_a_frozen_branch() {
    let fixture = || {
        creature(
            1,
            false,
            vec![
                n("hidden", "dead", 0.0, "IDENTITY"),
                n("hidden", "shared", 0.0, "IDENTITY"),
                n("output", "aggregate", 0.0, "MAXIMUM"),
            ],
            vec![
                e("input-0", "dead", 1.0),
                e("input-0", "shared", 1.0),
                e("dead", "aggregate", 1.0),
                e("shared", "aggregate", 1.0),
            ],
        )
    };
    let branches = ["dead".to_string()];
    let mut control = fixture();
    collapse_recorded_branches_f32(&mut control, "aggregate", &branches, false);
    assert!(!has(&control, "dead"));

    let before = freeze_neuron(fixture(), "dead");
    let mut after = before.clone();
    collapse_recorded_branches_f32(&mut after, "aggregate", &branches, false);
    assert_neuron_kept(&before, &after, "dead");
}

// ---- do not change its squash or its type -------------------------------

/// output-0 is an IF whose condition is a constant, so it collapses.
fn constant_if() -> CreatureExport {
    creature(
        2,
        true,
        vec![
            n("constant", "k", 1.0, "IDENTITY"),
            n("output", "output-0", 0.0, "IF"),
        ],
        vec![
            role(e("k", "output-0", 1.0), "condition"),
            role(e("input-0", "output-0", 1.0), "positive"),
            role(e("input-1", "output-0", 1.0), "negative"),
        ],
    )
}

#[test]
fn constant_if_collapse_keeps_a_frozen_if_squash() {
    let control = collapse_constant_if(&constant_if());
    assert!(control.changed());
    let before = freeze_neuron(constant_if(), "output-0");
    let out = collapse_constant_if(&before);
    assert!(!out.changed());
    assert_neuron_kept(&before, &out.creature, "output-0");
}

#[test]
fn constant_if_collapse_with_tags_honours_a_struct_mark() {
    let before = freeze_neuron(constant_if(), "output-0");
    let mut tags = CompactionTags::default();
    let out = neat_core::compact_if_collapse::collapse_constant_if_with_tags(&before, &mut tags);
    assert_neuron_kept(&before, &out.creature, "output-0");
}

// ---- do not add or remove a synapse that touches it ---------------------

#[test]
fn zero_weight_prune_keeps_a_synapse_into_a_frozen_neuron() {
    let fixture = || {
        creature(
            2,
            true,
            vec![n("output", "output-0", 0.0, "IDENTITY")],
            vec![e("input-0", "output-0", 1.0), e("input-1", "output-0", 0.0)],
        )
    };
    assert!(prune_zero_weight_synapses(&fixture()).changed());
    let before = freeze_neuron(fixture(), "output-0");
    let out = prune_zero_weight_synapses(&before);
    assert_neuron_kept(&before, &out.creature, "output-0");
}

#[test]
fn aggressive_prune_keeps_a_synapse_touching_a_frozen_neuron() {
    let fixture = || {
        creature(
            2,
            true,
            vec![n("output", "output-0", 0.0, "IDENTITY")],
            vec![
                e("input-0", "output-0", 1.0),
                e("input-1", "output-0", 1e-6),
            ],
        )
    };
    let control = aggressive_prune(&fixture(), AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, &[]).unwrap();
    assert_eq!(control.removed_synapses, 1);
    let before = freeze_neuron(fixture(), "output-0");
    let out = aggressive_prune(&before, AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, &[]).unwrap();
    assert_eq!(out.removed_synapses, 0);
    assert_neuron_kept(&before, &out.creature, "output-0");
}

/// k1 and k2 are redundant non-canonical constants feeding output-0.
fn redundant_constants() -> CreatureExport {
    creature(
        1,
        true,
        vec![
            n("constant", "k1", 0.5, "IDENTITY"),
            n("constant", "k2", 0.5, "IDENTITY"),
            n("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            e("k1", "output-0", 2.0),
            e("k2", "output-0", 3.0),
            e("input-0", "output-0", 1.0),
        ],
    )
}

#[test]
fn constant_merge_keeps_the_synapses_of_a_frozen_consumer() {
    assert!(merge_redundant_constants(&redundant_constants()).changed());
    let before = freeze_neuron(redundant_constants(), "output-0");
    let out = merge_redundant_constants(&before);
    assert_neuron_kept(&before, &out.creature, "output-0");
}

// ---- a frozen synapse keeps its endpoints and its role -------------------

/// h <-> output-0 with a backward edge output-0 -> h (the doctest shape).
fn backward() -> CreatureExport {
    creature(
        1,
        false,
        vec![
            n("hidden", "h", 0.0, "IDENTITY"),
            n("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            e("input-0", "h", 1.0),
            e("h", "output-0", 1.0),
            e("output-0", "h", 0.5),
            e("input-0", "output-0", 1.0),
        ],
    )
}

#[test]
fn backward_synapse_removal_keeps_a_frozen_backward_synapse() {
    assert!(remove_backward_synapses(&backward()).changed());
    let before = freeze_synapse(backward(), "output-0", "h");
    let out = remove_backward_synapses(&before);
    assert!(!out.changed());
    assert_synapse_kept(&before, &out.creature, "output-0", "h");
}

#[test]
fn zero_weight_prune_keeps_a_frozen_zero_synapse() {
    let fixture = || {
        creature(
            2,
            true,
            vec![n("output", "output-0", 0.0, "IDENTITY")],
            vec![e("input-0", "output-0", 1.0), e("input-1", "output-0", 0.0)],
        )
    };
    let before = freeze_synapse(fixture(), "input-1", "output-0");
    let out = prune_zero_weight_synapses(&before);
    assert_synapse_kept(&before, &out.creature, "input-1", "output-0");
}

#[test]
fn aggressive_prune_keeps_a_frozen_small_synapse() {
    let fixture = creature(
        2,
        true,
        vec![n("output", "output-0", 0.0, "IDENTITY")],
        vec![
            e("input-0", "output-0", 1.0),
            e("input-1", "output-0", 1e-6),
        ],
    );
    let before = freeze_synapse(fixture, "input-1", "output-0");
    let out = aggressive_prune(&before, AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, &[]).unwrap();
    assert_synapse_kept(&before, &out.creature, "input-1", "output-0");
}

#[test]
fn constant_if_collapse_keeps_a_frozen_role_synapse() {
    let before = freeze_synapse(constant_if(), "input-1", "output-0");
    let out = collapse_constant_if(&before);
    assert_synapse_kept(&before, &out.creature, "input-1", "output-0");
}

#[test]
fn large_weight_simplification_keeps_a_frozen_synapse_weight() {
    // The doctest fixture: rescaling rewrites both weights to 1.0.
    let fixture = || {
        creature(
            1,
            true,
            vec![
                n("hidden", "hidden-0", 1e6, "ABSOLUTE"),
                n("output", "output-0", 0.0, "IDENTITY"),
            ],
            vec![
                e("input-0", "hidden-0", 1e6),
                e("hidden-0", "output-0", 1e-6),
            ],
        )
    };
    assert!(simplify_large_weights(&fixture(), None).changed());
    let before = freeze_synapse(fixture(), "input-0", "hidden-0");
    let out = simplify_large_weights(&before, None);
    assert_synapse_kept(&before, &out.creature, "input-0", "hidden-0");
}
