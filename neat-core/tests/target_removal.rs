//! Edit-then-finalise for Ockham's removals (Issue #1000), against hand-derived values.
use neat_core::{
    CreatureExport, IdentityTargetError, TargetRemovalError, TargetTransformError,
    compile_creature, remove_by_identity_collapse, remove_by_mean_ablation,
};
use serde_json::{Value, json};

fn creature(neurons: Vec<Value>, synapses: Vec<Value>) -> CreatureExport {
    serde_json::from_value(json!({"input":1,"output":1,"forwardOnly":true,
        "semanticVersion":"4.0.0","neurons":neurons,"synapses":synapses}))
    .unwrap()
}

fn n(kind: &str, uuid: &str, bias: f64) -> Value {
    json!({"uuid":uuid,"type":kind,"bias":bias,"squash":"IDENTITY"})
}

fn s(from: &str, to: &str, weight: f64) -> Value {
    json!({"fromUUID":from,"toUUID":to,"weight":weight})
}

fn bias(c: &CreatureExport, uuid: &str) -> f64 {
    c.neurons.iter().find(|x| x.uuid == uuid).unwrap().bias
}

fn weight(c: &CreatureExport, from: &str, to: &str) -> f64 {
    c.synapses
        .iter()
        .find(|x| x.from_uuid == from && x.to_uuid == to)
        .unwrap()
        .weight
}

/// `input-0 -> h_a -(3)-> out`, `input-0 -> h_b -(1)-> out`, out bias 0.25.
fn two_hidden() -> CreatureExport {
    creature(
        vec![
            n("hidden", "h_a", 0.0),
            n("hidden", "h_b", 0.0),
            n("output", "output-0", 0.25),
        ],
        vec![
            s("input-0", "h_a", 1.0),
            s("input-0", "h_b", 1.0),
            s("h_a", "output-0", 3.0),
            s("h_b", "output-0", 1.0),
        ],
    )
}

/// `input-0 -> h_up -> h_leaf -(2)-> out` plus an untouched `h_keep`.
fn chain_plus_keep() -> CreatureExport {
    creature(
        vec![
            n("hidden", "h_up", 0.1),
            n("hidden", "h_leaf", 0.0),
            n("hidden", "h_keep", 0.0),
            n("output", "output-0", 0.0),
        ],
        vec![
            s("input-0", "h_up", 1.0),
            s("h_up", "h_leaf", 1.0),
            s("h_leaf", "output-0", 2.0),
            s("input-0", "h_keep", 1.0),
            s("h_keep", "output-0", 1.0),
        ],
    )
}

#[test]
fn mean_ablation_folds_the_mean_downstream_and_leaves_clean_structure_alone() {
    let before = two_hidden();
    let saved = before.clone();
    let r = remove_by_mean_ablation(&before, "h_a", 0.5).unwrap();
    assert_eq!(before, saved, "the input is not modified");
    // out bias = 0.25 + mean * w = 0.25 + 0.5 * 3 = 1.75.
    assert_eq!(bias(&r.creature, "output-0"), 1.75);
    assert!(r.creature.neurons.iter().all(|x| x.uuid != "h_a"));
    assert!(
        r.creature
            .synapses
            .iter()
            .all(|x| x.from_uuid != "h_a" && x.to_uuid != "h_a")
    );
    // h_b still has an input and an output: nothing dead or orphaned.
    assert!(!r.cleaned);
    assert_eq!(r.creature, r.edited);
    assert_eq!(r.removed_neurons, vec!["h_a".to_string()]);
    assert_eq!(r.removed_zero_synapses, 0);
    assert!(compile_creature(&r.creature).is_ok());
}

#[test]
fn mean_ablation_cascades_through_an_upstream_chain_left_without_an_outlet() {
    let before = chain_plus_keep();
    let r = remove_by_mean_ablation(&before, "h_leaf", 1.0).unwrap();
    // h_leaf goes; h_up then has no outgoing synapse, so cleanup removes it.
    assert!(r.cleaned);
    assert_eq!(
        r.removed_neurons,
        vec!["h_leaf".to_string(), "h_up".to_string()]
    );
    for gone in ["h_leaf", "h_up"] {
        assert!(r.creature.neurons.iter().all(|x| x.uuid != gone));
        assert!(
            r.creature
                .synapses
                .iter()
                .all(|x| x.from_uuid != gone && x.to_uuid != gone)
        );
    }
    // The pre-cleanup creature still carried the stranded neuron.
    assert!(r.edited.neurons.iter().any(|x| x.uuid == "h_up"));
    // out bias = 0 + 1.0 * 2 = 2, and h_keep survives.
    assert!(r.creature.neurons.iter().any(|x| x.uuid == "h_keep"));
    assert_eq!(bias(&r.creature, "output-0"), 2.0);
    assert!(compile_creature(&r.creature).is_ok());
}

#[test]
fn an_existing_exact_zero_parallel_synapse_is_pruned_after_the_edit() {
    let mut before = two_hidden();
    before
        .synapses
        .push(serde_json::from_value(s("input-0", "h_b", 0.0)).unwrap());
    let r = remove_by_mean_ablation(&before, "h_a", 0.5).unwrap();
    assert_eq!(r.removed_zero_synapses, 1);
    assert_eq!(
        r.creature
            .synapses
            .iter()
            .filter(|x| x.to_uuid == "h_b")
            .count(),
        1
    );
    assert_eq!(bias(&r.creature, "output-0"), 1.75);
}

#[test]
fn identity_collapse_bypasses_and_folds_the_bias() {
    // x -(2)-> y(bias 0.5) -(3)-> z(bias 0.25):
    // x -> z weight 2 * 3 = 6; z bias 0.25 + 0.5 * 3 = 1.75.
    let before = creature(
        vec![n("hidden", "y", 0.5), n("output", "output-0", 0.25)],
        vec![s("input-0", "y", 2.0), s("y", "output-0", 3.0)],
    );
    let saved = before.clone();
    let r = remove_by_identity_collapse(&before, "y").unwrap();
    assert_eq!(before, saved);
    assert_eq!(r.removal.removed_neurons, vec!["y".to_string()]);
    assert!(!r.removal.cleaned);
    assert_eq!(weight(&r.removal.creature, "input-0", "output-0"), 6.0);
    assert_eq!(bias(&r.removal.creature, "output-0"), 1.75);
    assert_eq!(
        r.collapse.bias_updates,
        vec![("output-0".to_string(), 0.25, 1.75)]
    );
    assert_eq!(r.collapse.bypasses.len(), 1);

    // The collapse is exact: forward outputs agree (7.75 at x=1, 13.75 at x=2).
    let mut a = compile_creature(&before).unwrap();
    let mut b = compile_creature(&r.removal.creature).unwrap();
    for (x, expected) in [(1.0f32, 7.75f32), (2.0, 13.75)] {
        assert_eq!(a.activate(&[x], 1), vec![expected]);
        assert_eq!(b.activate(&[x], 1), vec![expected]);
    }
}

fn bypass_fixture(w: f64) -> CreatureExport {
    creature(
        vec![n("hidden", "h", 0.0), n("output", "output-0", 0.0)],
        vec![s("input-0", "h", w), s("h", "output-0", w)],
    )
}

#[test]
fn a_non_finite_bypass_weight_is_refused_not_dropped() {
    // 1e200 * 1e200 overflows f64 to infinity.
    assert!(matches!(
        remove_by_identity_collapse(&bypass_fixture(1e200), "h"),
        Err(TargetRemovalError::NonFiniteWeight(1))
    ));
    // Control: 1e100 * 1e100 = 1e200 is finite and kept.
    let r = remove_by_identity_collapse(&bypass_fixture(1e100), "h").unwrap();
    assert_eq!(weight(&r.removal.creature, "input-0", "output-0"), 1e200);
}

/// `bypass_fixture` widened to two inputs, plus an unrelated IDENTITY hidden
/// `keep` whose `input-1 -> keep` weight-0 edge is frozen, so the zero-weight
/// prune would have to remove a frozen edge and declines its whole result.
fn bypass_with_frozen_zero_edge(w: f64) -> CreatureExport {
    serde_json::from_value(json!({"input":2,"output":1,"forwardOnly":true,
        "semanticVersion":"4.0.0",
        "neurons":[n("hidden","h",0.0), n("hidden","keep",0.0), n("output","output-0",0.0)],
        "synapses":[
            s("input-0","h",w), s("h","output-0",w),
            s("input-0","keep",1.0),
            {"fromUUID":"input-1","toUUID":"keep","weight":0.0,"frozen":true},
            s("keep","output-0",1.0)]}))
    .unwrap()
}

#[test]
fn a_non_finite_bypass_weight_is_refused_even_when_a_frozen_zero_edge_blocks_the_prune() {
    // 1e200 * 1e200 overflows f64 to infinity; the frozen zero edge makes the
    // zero-weight prune decline its whole result.
    assert!(matches!(
        remove_by_identity_collapse(&bypass_with_frozen_zero_edge(1e200), "h"),
        Err(TargetRemovalError::NonFiniteWeight(1))
    ));
    // Control: 1e100 * 1e100 = 1e200 is finite, the removal succeeds and the
    // frozen zero edge survives.
    let r = remove_by_identity_collapse(&bypass_with_frozen_zero_edge(1e100), "h").unwrap();
    assert_eq!(weight(&r.removal.creature, "input-0", "output-0"), 1e200);
    let frozen = r
        .removal
        .creature
        .synapses
        .iter()
        .find(|x| x.from_uuid == "input-1" && x.to_uuid == "keep")
        .expect("the frozen zero edge survives");
    assert_eq!(frozen.weight, 0.0);
    assert_eq!(frozen.frozen, Some(true));
}

#[test]
fn an_orphan_left_by_the_ablation_is_folded_by_cleanup() {
    let before = creature(
        vec![
            n("hidden", "h_a", 0.0),
            n("hidden", "h_b", 0.5),
            n("output", "output-0", 0.25),
        ],
        vec![
            s("input-0", "h_a", 1.0),
            s("h_a", "h_b", 2.0),
            s("h_b", "output-0", 3.0),
        ],
    );
    let r = remove_by_mean_ablation(&before, "h_a", 4.0).unwrap();
    // h_b bias = 0.5 + 4 * 2 = 8.5 and it has no inbound synapse left.
    assert!(r.cleaned);
    assert_eq!(r.removed_neurons[0], "h_a");
    assert!(r.creature.neurons.iter().all(|x| x.uuid != "h_a"));
    // Output is constant: 0.25 + 3 * 8.5 = 25.75 whatever the input.
    let mut net = compile_creature(&r.creature).unwrap();
    for x in [0.0f32, 5.0] {
        let out = net.activate(&[x], 1);
        assert!((out[0] - 25.75).abs() < 1e-4, "got {out:?} at {x}");
    }
}

#[test]
fn pre_existing_dead_structure_is_cleaned_and_reported_with_the_removal() {
    let mut before = two_hidden();
    before
        .neurons
        .push(serde_json::from_value(n("hidden", "h_dead", 0.0)).unwrap());
    before
        .synapses
        .push(serde_json::from_value(s("input-0", "h_dead", 1.0)).unwrap());
    let r = remove_by_mean_ablation(&before, "h_a", 0.5).unwrap();
    assert!(r.cleaned);
    assert_eq!(r.removed_neurons[0], "h_a");
    assert!(r.removed_neurons.contains(&"h_dead".to_string()));
    assert!(r.creature.neurons.iter().all(|x| x.uuid != "h_dead"));
    // Output at input 1: bias 0.25 + 0.5 * 3 = 1.75, plus h_b path 1 * 1 = 2.75.
    let mut net = compile_creature(&r.creature).unwrap();
    let out = net.activate(&[1.0], 1);
    assert!((out[0] - 2.75).abs() < 1e-4, "got {out:?}");
}

#[test]
fn a_non_finite_mean_is_refused_and_a_finite_one_is_accepted() {
    let c = two_hidden();
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            remove_by_mean_ablation(&c, "h_a", bad),
            Err(TargetRemovalError::Ablation(TargetTransformError::Refused(
                _
            )))
        ));
    }
    assert!(remove_by_mean_ablation(&c, "h_a", 0.5).is_ok());
}

#[test]
fn collapsing_a_non_hidden_target_is_refused_and_a_hidden_one_is_accepted() {
    let c = creature(
        vec![n("hidden", "y", 0.5), n("output", "output-0", 0.25)],
        vec![s("input-0", "y", 2.0), s("y", "output-0", 3.0)],
    );
    assert!(matches!(
        remove_by_identity_collapse(&c, "output-0"),
        Err(TargetRemovalError::Collapse(IdentityTargetError::Invalid(
            _
        )))
    ));
    assert!(remove_by_identity_collapse(&c, "y").is_ok());
}
