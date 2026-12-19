//! Issue #1030 — `sort_synapses_canonically` sorts with a cached key. The
//! pre-change implementation (`sort_by_key`, key rebuilt per comparison) is kept
//! verbatim below as a differential reference, built from public pieces only, so
//! the oracle never shares the code path under test.
#![cfg(not(target_family = "wasm"))]

use neat_core::incumbent::sha256_hex;
use neat_core::{
    AggregateBypassScope, CreatureExport, IfCorrectionSpec, NeuronExport, SynapseExport,
    bypass_single_input_aggregates, compile_creature, creature_to_json, graft_if_correction,
    linear_base_creature, parse_synapse_type, prune_neuron, sort_synapses_canonically,
    validate_creature_topology,
};
use std::collections::HashMap;

// ---------------------------------------------------------------- PRNG

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

// ------------------------------------------------------------ reference

/// Pre-change implementation, verbatim in behaviour.
fn reference_sort(creature: &mut CreatureExport) {
    let mut map: HashMap<String, usize> = HashMap::new();
    for i in 0..creature.input {
        map.insert(format!("input-{i}"), i);
    }
    for (j, neuron) in creature.neurons.iter().enumerate() {
        map.insert(neuron.uuid.clone(), creature.input + j);
    }
    let resolve = |uuid: &str| -> usize { map.get(uuid).copied().unwrap_or(usize::MAX) };
    creature.synapses.sort_by_key(|s| {
        (
            resolve(&s.from_uuid),
            resolve(&s.to_uuid),
            parse_synapse_type(s.synapse_type.as_deref()) as u8,
        )
    });
}

// ------------------------------------------------------------- builders

fn neuron(kind: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        neuron_type: kind.into(),
        uuid: uuid.into(),
        bias: 0.25,
        squash: Some(squash.into()),
        ..Default::default()
    }
}

fn syn(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.into(),
        to_uuid: to.into(),
        weight,
        synapse_type: role.map(str::to_string),
        ..Default::default()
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
        forward_only: true,
        semantic_version: None,
        memetic: None,
    }
}

fn hidden_names(n: usize) -> Vec<NeuronExport> {
    (0..n)
        .map(|i| neuron("hidden", &format!("h{i}"), "TANH"))
        .collect()
}

// ------------------------------------------------------------ assertion

fn same_synapses(case: &str, a: &[SynapseExport], b: &[SynapseExport]) {
    assert_eq!(a.len(), b.len(), "{case}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.from_uuid, y.from_uuid, "{case}: row {i} from");
        assert_eq!(x.to_uuid, y.to_uuid, "{case}: row {i} to");
        assert_eq!(
            x.weight.to_bits(),
            y.weight.to_bits(),
            "{case}: row {i} weight"
        );
        assert_eq!(x.synapse_type, y.synapse_type, "{case}: row {i} role");
        assert_eq!(x.frozen, y.frozen, "{case}: row {i} frozen");
    }
}

fn json_or_error(c: &CreatureExport) -> Result<String, String> {
    creature_to_json(c).map_err(|e| format!("{e:?}"))
}

/// New sorter against the reference on one fixture.
fn assert_matches_reference(case: &str, original: &CreatureExport) {
    let mut new = original.clone();
    let mut old = original.clone();
    sort_synapses_canonically(&mut new);
    reference_sort(&mut old);

    same_synapses(case, &new.synapses, &old.synapses);
    assert_eq!(new.neurons, old.neurons, "{case}: neurons untouched");

    let (jn, jo) = (json_or_error(&new), json_or_error(&old));
    assert_eq!(jn, jo, "{case}: JSON");
    if let Ok(text) = &jn {
        assert_eq!(
            sha256_hex(text.as_bytes()),
            sha256_hex(jo.as_ref().unwrap().as_bytes()),
            "{case}: sha256"
        );
    }
    assert_eq!(
        format!("{:?}", validate_creature_topology(&new)),
        format!("{:?}", validate_creature_topology(&old)),
        "{case}: validation"
    );
}

/// The same synapse set in sorted / nearly sorted / reversed / shuffled order.
fn assert_all_orders(case: &str, base: &CreatureExport, seed: u64) {
    let mut rng = Rng(seed);
    let mut sorted = base.clone();
    reference_sort(&mut sorted);
    assert_matches_reference(&format!("{case}/sorted"), &sorted);

    let mut nearly = sorted.clone();
    for _ in 0..3 {
        if nearly.synapses.len() > 1 {
            let i = rng.below(nearly.synapses.len() - 1);
            nearly.synapses.swap(i, i + 1);
        }
    }
    assert_matches_reference(&format!("{case}/nearly-sorted"), &nearly);

    let mut reversed = sorted.clone();
    reversed.synapses.reverse();
    assert_matches_reference(&format!("{case}/reversed"), &reversed);

    for k in 0..4 {
        let mut shuffled = base.clone();
        shuffle(&mut shuffled.synapses, &mut rng);
        assert_matches_reference(&format!("{case}/shuffled-{k}"), &shuffled);
    }
}

// ------------------------------------------------------------- fixtures

fn dense(input: usize, hidden: usize, rng: &mut Rng) -> CreatureExport {
    let mut neurons = hidden_names(hidden);
    neurons.push(neuron("output", "o0", "IDENTITY"));
    let mut synapses = Vec::new();
    for i in 0..input {
        for h in 0..hidden {
            synapses.push(syn(
                &format!("input-{i}"),
                &format!("h{h}"),
                rng.below(1000) as f64 / 7.0 - 50.0,
                None,
            ));
        }
        synapses.push(syn(&format!("input-{i}"), "o0", i as f64 + 0.5, None));
    }
    for h in 0..hidden {
        synapses.push(syn(&format!("h{h}"), "o0", h as f64 - 0.3, None));
    }
    creature(input, neurons, synapses)
}

#[test]
fn cached_sort_matches_pre_change_order_on_ordered_and_shuffled_graphs() {
    let mut rng = Rng(1);
    for (case, input, hidden) in [("small", 3, 2), ("wide", 14, 5), ("tall", 2, 20)] {
        let c = dense(input, hidden, &mut rng);
        assert_all_orders(case, &c, 100 + input as u64);
    }
}

#[test]
fn cached_sort_orders_input_two_and_input_ten_by_index_not_lexically() {
    let mut rng = Rng(2);
    let c = dense(12, 2, &mut rng);
    let mut sorted = c.clone();
    sort_synapses_canonically(&mut sorted);
    let first_from = |name: &str| sorted.synapses.iter().position(|s| s.from_uuid == name);
    assert!(first_from("input-2") < first_from("input-10"));
    assert!(first_from("input-9") < first_from("input-10"));
    assert_all_orders("input-2-vs-10", &c, 7);
}

#[test]
fn cached_sort_places_unknown_endpoints_last_like_the_pre_change_sort() {
    let neurons = vec![
        neuron("hidden", "h0", "TANH"),
        neuron("output", "o0", "IDENTITY"),
    ];
    let synapses = vec![
        syn("ghost-a", "o0", 1.0, None),
        syn("input-0", "ghost-b", 2.0, None),
        syn("input-5", "o0", 3.0, None), // input-N with N >= input
        syn("input-0", "h0", 4.0, None),
        syn("h0", "o0", 5.0, None),
        syn("ghost-a", "ghost-b", 6.0, None),
        syn("input-0", "input-7", 7.0, Some("condition")),
    ];
    let c = creature(2, neurons, synapses);
    let mut sorted = c.clone();
    sort_synapses_canonically(&mut sorted);
    // Derived by hand: `from` is the major key and an unknown one is `usize::MAX`.
    // Sources `input-0` (index 0) and `h0` (index 2) come first; `input-0 -> h0`
    // leads. The unknown-source rows trail, ordered by `to` (known before
    // unknown) with ties kept in input order: ghost-a->o0 (1), input-5->o0 (3),
    // ghost-a->ghost-b (6).
    let order: Vec<f64> = sorted.synapses.iter().map(|s| s.weight).collect();
    assert_eq!(order[0], 4.0);
    assert_eq!(&order[order.len() - 3..], &[1.0, 3.0, 6.0]);
    assert_all_orders("unknown-endpoints", &c, 11);
}

#[test]
fn cached_sort_keeps_if_roles_from_one_source_in_role_order() {
    let neurons = vec![
        neuron("hidden", "src", "IDENTITY"),
        neuron("hidden", "if0", "IF"),
        neuron("output", "o0", "IDENTITY"),
    ];
    let synapses = vec![
        syn("src", "if0", 1.0, Some("negative")),
        syn("src", "if0", 2.0, Some("positive")),
        syn("src", "if0", 3.0, Some("condition")),
        syn("if0", "o0", 4.0, None),
    ];
    let c = creature(1, neurons, synapses);
    let mut sorted = c.clone();
    sort_synapses_canonically(&mut sorted);
    // Standard < Condition < Negative < Positive.
    let roles: Vec<_> = sorted.synapses.iter().map(|s| s.weight).collect();
    assert_eq!(roles, vec![3.0, 1.0, 2.0, 4.0]);
    assert_all_orders("if-roles", &c, 13);
}

#[test]
fn cached_sort_is_stable_for_equal_triples_and_treats_missing_role_as_standard() {
    let neurons = vec![
        neuron("hidden", "h0", "TANH"),
        neuron("output", "o0", "IDENTITY"),
    ];
    let synapses = vec![
        syn("h0", "o0", 3.0, Some("standard")),
        syn("h0", "o0", 1.0, None),
        syn("h0", "o0", 2.0, Some("standard")),
        syn("h0", "o0", 1.0, None), // exact duplicate
        syn("input-0", "h0", -0.0, None),
        syn("input-0", "h0", 0.0, None),
    ];
    let c = creature(1, neurons, synapses);
    let mut sorted = c.clone();
    sort_synapses_canonically(&mut sorted);
    // Stable: ties keep input order (the input -> h0 pair first, then h0 -> o0).
    let w: Vec<u64> = sorted.synapses.iter().map(|s| s.weight.to_bits()).collect();
    let expect: Vec<u64> = [-0.0f64, 0.0, 3.0, 1.0, 2.0, 1.0]
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(w, expect);
    assert_matches_reference("stability", &c);
}

#[test]
fn cached_sort_matches_pre_change_order_when_a_neuron_aliases_an_input_uuid() {
    // The neuron named `input-3` is inserted after the inputs, so it wins.
    let mut neurons = hidden_names(3);
    neurons.push(neuron("hidden", "input-3", "TANH"));
    neurons.push(neuron("output", "o0", "IDENTITY"));
    let mut rng = Rng(3);
    let mut synapses = Vec::new();
    for from in ["input-0", "input-3", "h0", "h2", "o0"] {
        for to in ["input-3", "h1", "o0", "input-1"] {
            synapses.push(syn(from, to, rng.below(100) as f64, None));
        }
    }
    let c = creature(5, neurons, synapses);
    assert_all_orders("alias-input-3", &c, 17);
}

// ------------------------------------- unrepresentable indices (Issue #1035)
//
// The sort is public and documented as safe on an unvalidated width, so a
// Rust caller can declare `input` within `neurons.len()` of `usize::MAX`. The
// pre-change reference cannot serve as the oracle here (it walks the declared
// width), so each expected order below is derived by hand from the documented
// key: listed neuron `j` sits at index `input + j`, an index past `usize::MAX`
// sorts last like an unknown endpoint (`usize::MAX`), and ties keep input
// order.

fn weights(c: &CreatureExport) -> Vec<f64> {
    c.synapses.iter().map(|s| s.weight).collect()
}

#[test]
fn sort_places_a_neuron_past_usize_max_last_instead_of_overflowing() {
    // `input = usize::MAX`: n0 sits at `usize::MAX + 0 = usize::MAX`; n1 at
    // `usize::MAX + 1`, which has no index and so sorts as `usize::MAX`.
    let neurons = vec![
        neuron("hidden", "n0", "TANH"),
        neuron("output", "n1", "IDENTITY"),
    ];
    let synapses = vec![
        syn("n1", "n0", 1.0, None),      // (MAX, MAX)
        syn("input-1", "n1", 2.0, None), // (1,   MAX)
        syn("input-0", "n0", 3.0, None), // (0,   MAX)
    ];
    let mut c = creature(usize::MAX, neurons, synapses);
    sort_synapses_canonically(&mut c);
    // Ascending by from: input-0 (0), input-1 (1), n1 (MAX). A wrapped index
    // would put n1 at 0, colliding with input-0, giving [1.0, 3.0, 2.0].
    assert_eq!(weights(&c), vec![3.0, 2.0, 1.0]);
}

#[test]
fn sort_keeps_representable_neurons_in_place_and_ties_the_overflowed_one_with_unknowns() {
    // `input = usize::MAX - 1`: h0 = MAX-1, h1 = MAX, h2 = MAX+1 (no index, so
    // MAX — tied with h1 and with the unknown `ghost`).
    let neurons = vec![
        neuron("hidden", "h0", "TANH"),
        neuron("hidden", "h1", "TANH"),
        neuron("output", "h2", "IDENTITY"),
    ];
    let synapses = vec![
        syn("ghost", "h0", 1.0, None),   // (MAX,   MAX-1)
        syn("h2", "h0", 2.0, None),      // (MAX,   MAX-1)
        syn("h0", "h1", 3.0, None),      // (MAX-1, MAX)
        syn("h1", "h2", 4.0, None),      // (MAX,   MAX)
        syn("input-0", "h2", 5.0, None), // (0,     MAX)
        syn("h2", "ghost", 6.0, None),   // (MAX,   MAX)
    ];
    let mut c = creature(usize::MAX - 1, neurons, synapses);
    sort_synapses_canonically(&mut c);
    // from 0 (5.0), from MAX-1 (3.0), then the from-MAX group by to: MAX-1
    // ties 1.0, 2.0 in input order, then MAX ties 4.0, 6.0 in input order.
    // A wrapped h2 (index 0) would give [5.0, 2.0, 6.0, 3.0, 4.0, 1.0].
    assert_eq!(weights(&c), vec![5.0, 3.0, 1.0, 2.0, 4.0, 6.0]);
}

// --------------------------------------------------------- random sweep

#[test]
fn cached_sort_matches_pre_change_order_across_a_seeded_random_sweep() {
    let mut rng = Rng(0xC0FFEE);
    let roles = [
        None,
        Some("standard"),
        Some("condition"),
        Some("negative"),
        Some("positive"),
    ];
    for case in 0..200 {
        let input = 1 + rng.below(14);
        let hidden = rng.below(12);
        let mut neurons = hidden_names(hidden);
        if rng.below(5) == 0 {
            neurons.push(neuron(
                "hidden",
                &format!("input-{}", rng.below(input + 2)),
                "TANH",
            ));
        }
        neurons.push(neuron("output", "o0", "IDENTITY"));
        let mut names: Vec<String> = (0..input + 3).map(|i| format!("input-{i}")).collect();
        names.extend(neurons.iter().map(|n| n.uuid.clone()));
        names.push("ghost".into());
        let count = rng.below(300);
        let synapses = (0..count)
            .map(|_| {
                let from = &names[rng.below(names.len())];
                let to = &names[rng.below(names.len())];
                // Small weight alphabet so equal triples with different bits occur.
                let weight = rng.below(9) as f64 * 0.5 - 2.0;
                syn(from, to, weight, roles[rng.below(roles.len())])
            })
            .collect();
        let c = creature(input, neurons, synapses);
        assert_matches_reference(&format!("sweep-{case}"), &c);
    }
}

// ---------------------------------------------------- pipeline outputs

fn key(s: &SynapseExport) -> (String, String, u8) {
    (
        s.from_uuid.clone(),
        s.to_uuid.clone(),
        parse_synapse_type(s.synapse_type.as_deref()) as u8,
    )
}

fn assert_pipeline_output(case: &str, out: &CreatureExport, rows: &[Vec<f32>]) {
    assert_matches_reference(case, out);
    // Unique keys make the canonical order unique, so any correct sorter agrees.
    let mut keys: Vec<_> = out.synapses.iter().map(key).collect();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), out.synapses.len(), "{case}: keys unique");

    let mut rng = Rng(99);
    for k in 0..5 {
        let mut shuffled = out.clone();
        shuffle(&mut shuffled.synapses, &mut rng);
        reference_sort(&mut shuffled);
        same_synapses(
            &format!("{case}/shuffle-{k}"),
            &out.synapses,
            &shuffled.synapses,
        );
        assert_eq!(
            creature_to_json(out).unwrap(),
            creature_to_json(&shuffled).unwrap(),
            "{case}/shuffle-{k}: JSON"
        );
        assert_eq!(
            sha256_hex(creature_to_json(out).unwrap().as_bytes()),
            sha256_hex(creature_to_json(&shuffled).unwrap().as_bytes()),
            "{case}/shuffle-{k}: sha256"
        );
        let mut a = compile_creature(out).expect("compile out");
        let mut b = compile_creature(&shuffled).expect("compile reference");
        for row in rows {
            let ya = a.activate(row, out.output);
            let yb = b.activate(row, out.output);
            let (ba, bb): (Vec<u32>, Vec<u32>) = (
                ya.iter().map(|v| v.to_bits()).collect(),
                yb.iter().map(|v| v.to_bits()).collect(),
            );
            assert_eq!(ba, bb, "{case}/shuffle-{k}: scores {row:?}");
        }
    }
}

fn small_graph() -> CreatureExport {
    creature(
        3,
        vec![
            neuron("hidden", "h0", "TANH"),
            neuron("hidden", "h1", "RELU"),
            neuron("output", "o0", "IDENTITY"),
        ],
        vec![
            syn("input-0", "h0", 0.5, None),
            syn("input-1", "h0", -0.75, None),
            syn("input-1", "h1", 1.25, None),
            syn("input-2", "h1", 0.3, None),
            syn("h0", "o0", 0.9, None),
            syn("h1", "o0", -0.4, None),
            syn("input-2", "o0", 0.2, None),
        ],
    )
}

const ROWS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [0.3, 0.7, -2.0]];

fn rows() -> Vec<Vec<f32>> {
    ROWS.iter().map(|r| r.to_vec()).collect()
}

#[test]
fn graft_output_is_canonical_and_scores_the_same_through_the_reference_order() {
    let spec = IfCorrectionSpec {
        uuid: "fix-0".into(),
        feature_uuid: "input-0".into(),
        threshold: 0.5,
        positive_value: 1.5,
        negative_value: 0.0,
        target_uuid: "output-0".into(),
        target_weight: 1.0,
    };
    let out = graft_if_correction(&linear_base_creature(), &spec).expect("graft");
    assert_pipeline_output(
        "graft",
        &out,
        &[vec![0.0], vec![0.4], vec![0.9], vec![-3.0]],
    );
}

#[test]
fn prune_output_is_canonical_and_scores_the_same_through_the_reference_order() {
    let result = prune_neuron(&small_graph(), "h1", None).expect("prune");
    assert_pipeline_output("prune", &result.creature, &rows());
}

#[test]
fn aggregate_bypass_output_is_canonical_and_scores_the_same_through_the_reference_order() {
    let mut minimum = neuron("hidden", "m", "MINIMUM");
    minimum.bias = -0.0;
    let mut o1 = neuron("output", "o1", "IDENTITY");
    o1.bias = -0.0;
    let mut original = creature(
        2,
        vec![
            neuron("hidden", "h0", "TANH"),
            minimum,
            neuron("output", "o0", "IDENTITY"),
            o1,
        ],
        vec![
            syn("input-0", "h0", 0.5, None),
            syn("input-1", "m", 1.0, None),
            syn("h0", "o0", 0.9, None),
            syn("m", "o1", 0.7, None),
        ],
    );
    original.output = 2;

    let result = bypass_single_input_aggregates(&original, AggregateBypassScope::Exact)
        .expect("aggregate bypass");

    // Hand-derived: the sole-input MINIMUM "m" (weight 1.0, bias -0.0) feeding an
    // IDENTITY consumer with bias -0.0 is bypassed bit-exactly, so input-1 -> m
    // and m -> o1 collapse into input-1 -> o1. The rewrite appends that edge
    // after h0 -> o0; canonical order (from index, to index) puts it before
    // h0 -> o0 because input-1 precedes every hidden neuron. Positive control:
    // exactly one bypass, of "m".
    assert_eq!(result.bypassed.len(), 1, "one aggregate is bypassed");
    assert_eq!(result.bypassed[0].uuid, "m");
    let order: Vec<(&str, &str)> = result
        .creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect();
    assert_eq!(order, [("input-0", "h0"), ("input-1", "o1"), ("h0", "o0")]);
    assert_pipeline_output(
        "aggregate bypass",
        &result.creature,
        &[vec![0.0, 0.0], vec![1.0, -1.0], vec![0.3, -2.0]],
    );
}
