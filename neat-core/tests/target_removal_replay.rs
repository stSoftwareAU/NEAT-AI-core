//! Characterisation tests ported from the two consumers of
//! `neat_core::target_removal` (Issue #1000), so the behaviour they pinned is
//! owned and gated here, not only in each consumer.
//!
//! Every expected value is the hand-derived literal the original test used,
//! with its derivation kept beside it. Expected values are never computed by
//! calling core; `prune_zero_weight_synapses` is called only to observe that a
//! result has no redundant zero left.
//!
//! Sources, read as data:
//!
//! - **NEAT-AI-Rebase**, `rebase/src/ockham.rs` (`mod tests`), at commit
//!   `112469e1ffd6cd41b8cc8df62190ddb3aa7dcd62`: the collapse, the mean
//!   characterisation, the cleanup (orphan fold, constant canonicalisation,
//!   nothing-to-clean), and the zero-weight bypass tests.
//! - **NEAT-AI-Ockham**, `ockham/src/collapse.rs` (`mod tests`), at commit
//!   `cecf08073dcecf746a3c1346a91e0167996c5a47`: the required-zero-role test.
//!
//! What is deliberately not ported:
//!
//! - Rebase's own refusals (not hidden, aggregate neighbours, typed synapses,
//!   unknown squash, self-loops), its idempotence by UUID, its
//!   `retire_folded_hidden_ids` renaming, its canonical synapse sort and its
//!   `validate_creature` gate. They are adapter policy, not core's.
//!   Assertions here are therefore on values (biases, weights looked up by
//!   endpoint, `removed_neurons`, forward outputs) and never on synapse order.
//! - `removed_uuids_report_the_cascade_too` duplicates
//!   `mean_ablation_cascades_through_an_upstream_chain_left_without_an_outlet`
//!   in `target_removal.rs` (same `chain_plus_keep` fixture, same removal, the
//!   same two UUIDs), so it is not repeated.
//! - `exact_cancellation_is_refused`, `negative_zero_incoming_edge_is_refused`
//!   and `underflowing_product_is_refused` are already pinned by
//!   `compact_identity_target.rs`, as
//!   `refuses_a_bypass_that_cancels_a_parallel_edge_to_exactly_zero`,
//!   `refuses_a_bypass_whose_relay_edge_is_negative_zero` and
//!   `refuses_a_bypass_whose_product_underflows_to_zero`.
//! - NEAT-AI-Ockham `ockham/src/ablation.rs` (same commit
//!   `cecf08073dcecf746a3c1346a91e0167996c5a47`):
//!   `core_cleanup_strips_a_chain_that_reaches_no_output`,
//!   `core_cleanup_folds_a_hidden_neuron_left_with_nothing_to_sum`,
//!   `core_cleanup_records_surplus_constants_core_merges` and
//!   `core_cleanup_fails_loud_on_a_creature_core_refuses` pin Ockham's own
//!   `core_cleanup` finish (`cleanup_creature_with`), which the cut-over
//!   replaces with this finish, so their expected creatures are not this
//!   function's. The stranded-chain and orphan-fold cases are covered here and
//!   in `target_removal.rs` through the core finish. `growth_units_count_...`
//!   and `every_skip_names_...` are Ockham's selection and reporting policy.
//! - Ockham `collapse.rs` tests `zero_bypass_products_are_pruned_not_emitted`
//!   and `an_outputs_structural_inbound_zero_is_kept` are not ported because
//!   core's collapse refuses an exact-zero bypass (at Ockham's current pin,
//!   neat-core `v0.43.0`, the collapse had no such refusal, so Ockham builds the
//!   bypass and then prunes or keeps the zero), so Ockham's output changes there
//!   at cut-over; the refusal is pinned in `compact_identity_target.rs`.
use neat_core::{
    CreatureExport, IdentityTargetError, TargetRemovalError, compile_creature, creature_to_json,
    prune_zero_weight_synapses, remove_by_identity_collapse, remove_by_mean_ablation,
};
use serde_json::{Value, json};

// ---- builders --------------------------------------------------------------

/// A neuron. `None` leaves `squash` off, as a constant has none.
fn neuron(kind: &str, uuid: &str, bias: f64, squash: Option<&str>) -> Value {
    let mut v = json!({"uuid":uuid,"type":kind,"bias":bias});
    if let Some(s) = squash {
        v["squash"] = json!(s);
    }
    v
}

fn syn(from: &str, to: &str, weight: f64) -> Value {
    json!({"fromUUID":from,"toUUID":to,"weight":weight})
}

fn creature(
    input: usize,
    output: usize,
    neurons: Vec<Value>,
    synapses: Vec<Value>,
) -> CreatureExport {
    serde_json::from_value(json!({"input":input,"output":output,"forwardOnly":true,
        "semanticVersion":"4.0.0","neurons":neurons,"synapses":synapses}))
    .unwrap()
}

fn bias_of(c: &CreatureExport, uuid: &str) -> f64 {
    c.neurons
        .iter()
        .find(|x| x.uuid == uuid)
        .unwrap_or_else(|| panic!("no neuron {uuid}"))
        .bias
}

fn weight_of(c: &CreatureExport, from: &str, to: &str) -> f64 {
    c.synapses
        .iter()
        .find(|x| x.from_uuid == from && x.to_uuid == to)
        .unwrap_or_else(|| panic!("no synapse {from}->{to}"))
        .weight
}

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|x| x.uuid == uuid)
}

fn no_zero_edges(c: &CreatureExport) {
    for s in &c.synapses {
        assert!(
            s.weight != 0.0,
            "zero weight {} -> {}",
            s.from_uuid,
            s.to_uuid
        );
    }
}

/// The creature's single output at each `x` must match `expected(x)` to 1e-5.
fn assert_matches_at(out: &CreatureExport, expected: impl Fn(f32) -> f32) {
    let mut net = compile_creature(out).unwrap();
    for x in [-1.0_f32, 0.0, 0.7] {
        let got = net.activate(&[x], 1)[0];
        let want = expected(x);
        assert!((got - want).abs() < 1e-5, "x={x}: {got} vs {want}");
    }
}

fn mean_removal(c: &CreatureExport, uuid: &str, mean: f64) -> neat_core::TargetRemoval {
    remove_by_mean_ablation(c, uuid, mean).unwrap()
}

fn collapse_removal(c: &CreatureExport, uuid: &str) -> neat_core::TargetRemoval {
    remove_by_identity_collapse(c, uuid).unwrap().removal
}

/// `input-0 -> h_a -(3)-> out`, `input-0 -> h_b -(1)-> out`, out bias 0.25.
fn two_hidden() -> CreatureExport {
    creature(
        1,
        1,
        vec![
            neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
            neuron("hidden", "h_b", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.25, Some("IDENTITY")),
        ],
        vec![
            syn("input-0", "h_a", 1.0),
            syn("input-0", "h_b", 1.0),
            syn("h_a", "output-0", 3.0),
            syn("h_b", "output-0", 1.0),
        ],
    )
}

// ---- NEAT-AI-Rebase: the two strategies ------------------------------------

#[test]
fn target_collapse_preserves_parallel_cross_products_and_both_biases() {
    let parent = creature(
        2,
        2,
        vec![
            neuron("hidden", "relay", 0.5, Some("IDENTITY")),
            neuron("output", "output-0", 0.25, Some("IDENTITY")),
            neuron("output", "output-1", -1.0, Some("IDENTITY")),
        ],
        vec![
            syn("input-0", "relay", 2.0),
            syn("input-1", "relay", -3.0),
            syn("input-0", "output-0", 5.0),
            syn("relay", "output-0", 4.0),
            syn("relay", "output-1", -2.0),
        ],
    );
    let original = parent.clone();
    let result = collapse_removal(&parent, "relay").creature;
    assert_eq!(parent, original);
    assert!(!has_neuron(&result, "relay"));
    // 0.25 + 0.5*4, and -1 + 0.5*(-2).
    assert_eq!(bias_of(&result, "output-0"), 2.25);
    assert_eq!(bias_of(&result, "output-1"), -2.0);
    for (from, to, expected) in [
        ("input-0", "output-0", 13.0),
        ("input-1", "output-0", -12.0),
        ("input-0", "output-1", -4.0),
        ("input-1", "output-1", 6.0),
    ] {
        // Existing 5 + 2*4, then the other three incoming*outgoing products.
        assert_eq!(weight_of(&result, from, to), expected);
    }
    // Two inputs times two outputs, one bypass edge each.
    assert_eq!(result.synapses.len(), 2 * 2);
}

#[test]
fn mean_characterisation_preserves_sequential_rounding_and_metadata() {
    let mut parent = two_hidden();
    parent
        .neurons
        .iter_mut()
        .find(|n| n.uuid == "output-0")
        .unwrap()
        .bias = 9007199254740992.0; // 2^53
    let edge = parent
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == "h_a" && s.to_uuid == "output-0")
        .unwrap();
    edge.weight = 1.0;
    let mut last = edge.clone();
    last.weight = -9007199254740992.0;
    parent.synapses.push(last);
    parent.memetic = Some(serde_json::from_value(json!({"biases":{},"weights":{}})).unwrap());
    let saved = parent.clone();

    let out = mean_removal(&parent, "h_a", 1.0).creature;
    // Applied in synapse order: 2^53 + 1*1 rounds to 2^53 (ties to even), then
    // 2^53 + 1*(-2^53) = 0. A summed-first fold (1 - 2^53 = -(2^53 - 1), then
    // 2^53 - (2^53 - 1) = 1) would give 1, so the bits pin the sequential order.
    assert_eq!(bias_of(&out, "output-0").to_bits(), 0.0f64.to_bits());
    assert_eq!(parent, saved);
    assert!(out.memetic.is_none());
    assert_eq!(out.semantic_version, saved.semantic_version);
    assert_eq!(out.forward_only, saved.forward_only);
}

#[test]
fn identity_collapse_bypasses_exactly() {
    // input -(a=2)-> h_mid(bias 0.5) -(b=3)-> output(bias 0.25)
    let parent = creature(
        1,
        1,
        vec![
            neuron("hidden", "h_mid", 0.5, Some("IDENTITY")),
            neuron("hidden", "h_keep", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.25, Some("IDENTITY")),
        ],
        vec![
            syn("input-0", "h_mid", 2.0),
            syn("input-0", "h_keep", 1.0),
            syn("h_mid", "output-0", 3.0),
            syn("h_keep", "output-0", 1.0),
        ],
    );
    let out = collapse_removal(&parent, "h_mid").creature;
    // 0.25 + 0.5 * 3 = 1.75; bypass 2 * 3 = 6.
    assert_eq!(bias_of(&out, "output-0"), 1.75);
    assert_eq!(weight_of(&out, "input-0", "output-0"), 6.0);
    // Forward: 6x + x + 1.75.
    assert_matches_at(&out, |x| 7.0 * x + 1.75);
}

// ---- NEAT-AI-Rebase: cleanup after the edit ---------------------------------

#[test]
fn an_orphaned_hidden_left_by_the_removal_is_folded_by_core_cleanup() {
    // input-0 -> h_a -> h_down(tanh, bias 0.3) -> output, plus input-0 -> output.
    // Ablating h_a at mean 0.5 leaves h_down with no inward synapse, so core folds
    // it into constant support. Expected: x + 2*tanh(0.3 + 0.5) + 0.1.
    //
    // Not a duplicate of the 25.75 test in `target_removal.rs`: that one folds an
    // IDENTITY orphan with no live input path; this one folds a TANH orphan and
    // keeps a live `input-0 -> output-0` path.
    let parent = creature(
        1,
        1,
        vec![
            neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
            neuron("hidden", "h_down", 0.3, Some("TANH")),
            neuron("output", "output-0", 0.1, Some("IDENTITY")),
        ],
        vec![
            syn("input-0", "h_a", 1.0),
            syn("h_a", "h_down", 1.0),
            syn("h_down", "output-0", 2.0),
            syn("input-0", "output-0", 1.0),
        ],
    );
    let r = mean_removal(&parent, "h_a", 0.5);
    assert!(r.cleaned);
    assert!(!has_neuron(&r.creature, "h_a"));
    // Core keeps `h_down` as a constant neuron (it is not dropped), so the only
    // neuron removed is `h_a`. Difference from Rebase: its adapter renames a hidden
    // neuron core turned into a constant and appends the old UUID to the removed
    // list; core keeps the UUID on the constant, so it is not "removed".
    let h_down = r
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "h_down")
        .expect("core keeps `h_down` as constant support");
    assert_eq!(h_down.neuron_type, "constant");
    assert_eq!(r.removed_neurons, vec!["h_a".to_string()]);
    assert_matches_at(&r.creature, |x| x + 2.0 * (0.3_f32 + 0.5).tanh() + 0.1);
}

/// `input-0 -> h_a -> h_o(TANH, bias 0.2)`: ablating `h_a` (mean 0.5) orphans
/// `h_o`, which becomes the constant `tanh(0.7)`. `extra_neurons` are listed
/// first; `h_a` and `h_o` go before the first non-constant among them.
fn orphaning_parent(extra_neurons: Vec<Value>, extra: Vec<Value>) -> CreatureExport {
    let mut neurons = extra_neurons;
    let first_non_constant = neurons
        .iter()
        .position(|n| n["type"] != "constant")
        .unwrap_or(neurons.len());
    neurons.splice(
        first_non_constant..first_non_constant,
        [
            neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
            neuron("hidden", "h_o", 0.2, Some("TANH")),
        ],
    );
    let mut synapses = vec![syn("input-0", "h_a", 1.0), syn("h_a", "h_o", 1.0)];
    synapses.extend(extra);
    creature(1, 1, neurons, synapses)
}

#[test]
fn an_orphan_beside_an_existing_constant_folds_into_its_weight_not_a_bias() {
    // The old Rebase cascade wrote `bias(h_z) += tanh(0.7)`; core's cleanup adds
    // `tanh(0.7)` to the existing `one -> h_z` weight instead.
    let parent = orphaning_parent(
        vec![
            neuron("constant", "one", 1.0, None),
            neuron("hidden", "h_z", 0.1, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            syn("one", "h_z", 0.5),
            syn("h_o", "h_z", 1.0),
            syn("input-0", "h_z", 1.0),
            syn("h_z", "output-0", 1.0),
        ],
    );
    let r = mean_removal(&parent, "h_a", 0.5);
    assert_eq!(r.removed_neurons, ["h_a", "h_o"]);
    // 0.5 + tanh(0.2 + 0.5).
    let folded = 0.5 + 0.7_f64.tanh();
    assert!((weight_of(&r.creature, "one", "h_z") - folded).abs() < 1e-6);
    assert_eq!(
        bias_of(&r.creature, "h_z"),
        0.1,
        "the orphan is not folded into a bias"
    );
    // h_z = tanh(x + 0.1 + 0.5 + tanh(0.7)).
    assert_matches_at(&r.creature, |x| (x + 0.1 + 0.5 + 0.7_f32.tanh()).tanh());
}

#[test]
fn core_cleanup_rescales_a_non_unit_constant_it_did_not_need_to_touch() {
    // `c_k` (bias 0.4) is unrelated to the removal. When core cleanup runs it
    // canonicalises constant support over the whole creature: `c_k` becomes bias
    // 1 and `c_k -> h_b` absorbs the old bias (0.3 * 0.4 = 0.12).
    let parent = orphaning_parent(
        vec![
            neuron("constant", "c_k", 0.4, None),
            neuron("hidden", "h_b", 0.0, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            syn("c_k", "h_b", 0.3),
            syn("h_o", "output-0", 1.0),
            syn("input-0", "h_b", 1.0),
            syn("h_b", "output-0", 1.0),
        ],
    );
    let r = mean_removal(&parent, "h_a", 0.5);
    assert_eq!(r.removed_neurons, ["h_a", "h_o"]);
    assert_eq!(bias_of(&r.creature, "c_k"), 1.0);
    assert!((weight_of(&r.creature, "c_k", "h_b") - 0.12).abs() < 1e-12);
    // The folded orphan contributes tanh(0.2 + 0.5) straight to the output.
    assert!((weight_of(&r.creature, "c_k", "output-0") - 0.7_f64.tanh()).abs() < 1e-6);
    assert_matches_at(&r.creature, |x| (x + 0.12).tanh() + 0.7_f32.tanh());
}

#[test]
fn core_cleanup_merges_constants_beyond_its_cap_and_reports_them() {
    // Four bias-1 constants: core keeps three, merges `c4` into `c1`, and the
    // merged constant is reported in `removed_neurons`.
    let parent = orphaning_parent(
        vec![
            neuron("constant", "c1", 1.0, None),
            neuron("constant", "c2", 1.0, None),
            neuron("constant", "c3", 1.0, None),
            neuron("constant", "c4", 1.0, None),
            neuron("hidden", "h_b", 0.0, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            syn("c1", "h_b", 0.1),
            syn("c2", "h_b", 0.2),
            syn("c3", "output-0", 0.3),
            syn("c4", "output-0", 0.4),
            syn("h_o", "output-0", 1.0),
            syn("input-0", "h_b", 1.0),
            syn("h_b", "output-0", 1.0),
        ],
    );
    let r = mean_removal(&parent, "h_a", 0.5);
    assert_eq!(r.removed_neurons, ["h_a", "c4", "h_o"]);
    let constants: Vec<&str> = r
        .creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .map(|n| n.uuid.as_str())
        .collect();
    assert_eq!(constants, ["c1", "c2", "c3"]);
    // c4's 0.4 plus the folded orphan tanh(0.7) land on c1 -> output-0.
    assert!((weight_of(&r.creature, "c1", "output-0") - (0.4 + 0.7_f64.tanh())).abs() < 1e-6);
    // tanh(x + 0.1 + 0.2) + 0.3 + 0.4 + tanh(0.7).
    assert_matches_at(&r.creature, |x| {
        (x + 0.3).tanh() + 0.3 + 0.4 + 0.7_f32.tanh()
    });
}

#[test]
fn a_removal_that_leaves_nothing_to_clean_keeps_every_constant_untouched() {
    // Cleanup is not run when nothing is dead or orphaned, so an unrelated
    // non-unit constant keeps its bias and weight under both strategies.
    let parent = creature(
        1,
        1,
        vec![
            neuron("constant", "c_k", 0.4, None),
            neuron("hidden", "h_a", 0.0, Some("IDENTITY")),
            neuron("hidden", "h_b", 0.0, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            syn("c_k", "h_b", 0.3),
            syn("input-0", "h_a", 1.0),
            syn("h_a", "output-0", 2.0),
            syn("input-0", "h_b", 1.0),
            syn("h_b", "output-0", 1.0),
        ],
    );
    let mean = mean_removal(&parent, "h_a", 0.5);
    let collapse = collapse_removal(&parent, "h_a");
    for r in [&mean, &collapse] {
        assert!(!r.cleaned);
        assert_eq!(r.removed_neurons, ["h_a"]);
        assert_eq!(bias_of(&r.creature, "c_k"), 0.4);
        assert_eq!(weight_of(&r.creature, "c_k", "h_b"), 0.3);
    }
    // Mean ablation: output bias 0 + 0.5 * 2 = 1.
    assert_eq!(bias_of(&mean.creature, "output-0"), 1.0);
    // Collapse: x -> output weight 1 * 2 = 2, so 2x + tanh(x + 0.3 * 0.4).
    assert_eq!(weight_of(&collapse.creature, "input-0", "output-0"), 2.0);
    assert_matches_at(&collapse.creature, |x| 2.0 * x + (x + 0.12).tanh());
}

// ---- NEAT-AI-Rebase: no exact zero from structural edits -----------------------

/// `input-0 -> h_keep -> output-0` (weight 1) keeps the output fed whatever
/// happens to the edges under test.
fn with_keep(mut neurons: Vec<Value>, mut edges: Vec<Value>) -> CreatureExport {
    neurons.push(neuron("hidden", "h_keep", 0.0, Some("IDENTITY")));
    neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
    edges.push(syn("input-0", "h_keep", 1.0));
    edges.push(syn("h_keep", "output-0", 1.0));
    creature(1, 1, neurons, edges)
}

/// `x -> y -> z` with a direct `x -> z` of weight `direct`. The bypass
/// `0.5 * 2.0 = 1.0` merges into the direct edge, so `direct = -1.0` cancels it
/// to exactly zero and `direct = -0.5` leaves `0.5`.
fn bypass_parent(direct: f64) -> CreatureExport {
    with_keep(
        vec![neuron("hidden", "y", 0.0, Some("IDENTITY"))],
        vec![
            syn("input-0", "y", 0.5),
            syn("y", "output-0", 2.0),
            syn("input-0", "output-0", direct),
        ],
    )
}

/// The message of the `IdentityTargetError::Invalid` a collapse of `uuid` is
/// refused with, asserting the input is left as it was.
fn refused_invalid(parent: &CreatureExport, uuid: &str) -> String {
    let saved = parent.clone();
    let err = remove_by_identity_collapse(parent, uuid).unwrap_err();
    assert_eq!(*parent, saved, "a refusal leaves the input unchanged");
    match err {
        TargetRemovalError::Collapse(IdentityTargetError::Invalid(msg)) => msg,
        other => panic!("expected Collapse(Invalid(_)), got {other:?}"),
    }
}

#[test]
fn a_non_cancelling_bypass_applies_and_leaves_no_zero_edge() {
    // The control for the cancelling refusals: only the probed weight differs.
    let parent = bypass_parent(-0.5);
    let out = collapse_removal(&parent, "y").creature;
    no_zero_edges(&out);
    // Bypass 0.5 * 2 = 1.0 merges into the direct -0.5, leaving 0.5.
    assert_eq!(weight_of(&out, "input-0", "output-0"), 0.5);
    // 5 synapses in, minus `input-0 -> y` and `y -> output-0`, with the bypass
    // merged into the existing direct `input-0 -> output-0`, leaves
    // `input-0 -> output-0`, `input-0 -> h_keep` and `h_keep -> output-0`.
    assert_eq!(out.synapses.len(), 3);
    assert_eq!(weight_of(&out, "input-0", "h_keep"), 1.0);
    assert_eq!(weight_of(&out, "h_keep", "output-0"), 1.0);
    // x * 0.5 (merged edge) + x * 1.0 (h_keep).
    assert_matches_at(&out, |x| 1.5 * x);
}

#[test]
fn small_non_zero_residue_is_kept() {
    let parent = with_keep(
        vec![neuron("hidden", "y", 0.0, Some("IDENTITY"))],
        vec![syn("input-0", "y", 1e-30), syn("y", "output-0", 1e-10)],
    );
    let out = collapse_removal(&parent, "y").creature;
    // 1e-30 * 1e-10 = 1e-40: tiny but not zero, so it is kept for the scorer.
    let w = weight_of(&out, "input-0", "output-0");
    assert!(w != 0.0 && (w - 1e-40).abs() < 1e-52, "{w:e}");
}

#[test]
fn overflowing_product_fails_closed() {
    // 1e200 * 1e200 overflows f64 to infinity.
    let parent = with_keep(
        vec![neuron("hidden", "y", 0.0, Some("IDENTITY"))],
        vec![syn("input-0", "y", 1e200), syn("y", "output-0", 1e200)],
    );
    let saved = parent.clone();
    assert!(matches!(
        remove_by_identity_collapse(&parent, "y"),
        // One infinite edge: the bypass `input-0 -> output-0`.
        Err(TargetRemovalError::NonFiniteWeight(1))
    ));
    assert_eq!(parent, saved);

    // Control: 1e100 * 1e100 = 1e200 is finite and kept.
    let control = with_keep(
        vec![neuron("hidden", "y", 0.0, Some("IDENTITY"))],
        vec![syn("input-0", "y", 1e100), syn("y", "output-0", 1e100)],
    );
    let out = collapse_removal(&control, "y").creature;
    assert_eq!(weight_of(&out, "input-0", "output-0"), 1e200);
}

#[test]
fn repeated_application_is_byte_identical_and_already_pruned() {
    // `input-1 -> h_keep` is an exact zero the creature already carries, beside
    // the live `input-0 -> h_keep`, so core's prune treats it as redundant.
    let base = bypass_parent(-0.5);
    let mut synapses: Vec<Value> = base
        .synapses
        .iter()
        .map(|s| syn(&s.from_uuid, &s.to_uuid, s.weight))
        .collect();
    synapses.push(syn("input-1", "h_keep", 0.0));
    let neurons: Vec<Value> = base
        .neurons
        .iter()
        .map(|n| neuron(&n.neuron_type, &n.uuid, n.bias, n.squash.as_deref()))
        .collect();
    let parent = creature(2, 1, neurons, synapses);

    let first = collapse_removal(&parent, "y");
    let second = collapse_removal(&parent, "y");
    assert_eq!(
        creature_to_json(&first.creature).unwrap(),
        creature_to_json(&second.creature).unwrap()
    );
    no_zero_edges(&first.creature);
    assert!(
        !first
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h_keep")
    );
    // The one pre-existing zero is what core's finalisation pruned.
    assert_eq!(first.removed_zero_synapses, 1);
    // Already pruned: a further prune of the result removes nothing.
    assert_eq!(
        prune_zero_weight_synapses(&first.creature).removed_zero_synapses,
        0
    );
}

#[test]
fn a_cancelled_feeder_bypass_is_refused() {
    // f -(0.5)-> y -(2)-> out bypasses to f -> out 1.0, cancelling the direct -1.
    let build = |direct: f64| {
        with_keep(
            vec![
                neuron("hidden", "y", 0.0, Some("IDENTITY")),
                neuron("hidden", "f", 0.0, Some("IDENTITY")),
            ],
            vec![
                syn("input-0", "f", 1.0),
                syn("f", "y", 0.5),
                syn("y", "output-0", 2.0),
                syn("f", "output-0", direct),
            ],
        )
    };
    assert_eq!(
        refused_invalid(&build(-1.0), "y"),
        "bypass would cancel f -> output-0 to an exact-zero weight"
    );
    // Control: only the probed weight differs. -0.5 + 1.0 = 0.5.
    let out = collapse_removal(&build(-0.5), "y").creature;
    assert_eq!(weight_of(&out, "f", "output-0"), 0.5);
    no_zero_edges(&out);
    // f = x; out = 0.5 f + x (h_keep) = 1.5x.
    assert_matches_at(&out, |x| 1.5 * x);
}

#[test]
fn a_cancelling_bypass_into_a_required_zero_is_refused() {
    // The output's only inbound edge would cancel; core refuses the collapse
    // rather than keeping a zero inbound edge.
    let build = |direct: f64| {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "y", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                syn("input-0", "y", 0.5),
                syn("y", "output-0", 2.0),
                syn("input-0", "output-0", direct),
            ],
        )
    };
    assert_eq!(
        refused_invalid(&build(-1.0), "y"),
        "bypass would cancel input-0 -> output-0 to an exact-zero weight"
    );
    // Control: bypass 0.5 * 2 = 1.0 plus -0.5 = 0.5, and the removal succeeds.
    let out = collapse_removal(&build(-0.5), "y").creature;
    assert_eq!(weight_of(&out, "input-0", "output-0"), 0.5);
    assert_matches_at(&out, |x| 0.5 * x);
}

// ---- NEAT-AI-Ockham ---------------------------------------------------------

#[test]
fn required_zero_roles_survive_and_the_prune_is_idempotent() {
    // h_relay collapses into the ordinary h_out; the MINIMUM sits on its own
    // branch with one zero term, which it takes its least over.
    let parent = creature(
        1,
        1,
        vec![
            neuron("hidden", "h_relay", 0.0, Some("IDENTITY")),
            neuron("hidden", "h_out", 0.5, Some("IDENTITY")),
            neuron("hidden", "h_min", 0.0, Some("MINIMUM")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            syn("input-0", "h_relay", 1.0),
            syn("h_relay", "h_out", 2.0),
            syn("input-0", "h_min", 0.0),
            syn("h_out", "h_min", 1.0),
            syn("h_out", "output-0", 1.0),
            syn("h_min", "output-0", 1.0),
        ],
    );
    let result = remove_by_identity_collapse(&parent, "h_relay")
        .unwrap()
        .removal;
    // The bypass is 1 * 2 = 2 onto h_out.
    assert_eq!(weight_of(&result.creature, "input-0", "h_out"), 2.0);
    // The zero term into the MINIMUM survives.
    let zero_into_min = result
        .creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == "h_min" && s.weight == 0.0)
        .count();
    assert_eq!(zero_into_min, 1, "{:?}", result.creature.synapses);
    // The finish removed no zero: the only zero is a MINIMUM term.
    assert_eq!(result.removed_zero_synapses, 0);
    // Idempotence: a second finalisation pass removes nothing.
    assert_eq!(
        prune_zero_weight_synapses(&result.creature).removed_zero_synapses,
        0
    );
}
