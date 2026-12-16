//! Fixed-point behaviour of the canonical compaction pipeline (Issue #894).
//!
//! Every expected value below is derived by hand in the comment beside it. The
//! original creature is compared with the compacted one only as an additional
//! check, never as the sole oracle.

use std::collections::BTreeSet;

use neat_core::compact_tags::{CompactTag, CompactionTags};
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CompactMode, CompactOptions, CompactOutcome, CompactReport,
    CreatureExport, NeuronExport, SynapseExport, compact_creature, compact_creature_variants_until,
    compact_creature_with_tags_until, compile_creature,
};

fn safe_options(feedback_loop: bool) -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop,
    }
}

fn compact(creature: &CreatureExport, options: &CompactOptions) -> CompactReport {
    compact_creature(creature, options).expect("the fixture is a valid creature")
}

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

fn creature(
    input: usize,
    output: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
    forward_only: bool,
) -> CreatureExport {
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

fn first_output(creature: &CreatureExport, record: &[f32]) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(record, creature.output)[0]
}

fn uuids(creature: &CreatureExport) -> BTreeSet<&str> {
    creature.neurons.iter().map(|n| n.uuid.as_str()).collect()
}

fn edges(creature: &CreatureExport) -> BTreeSet<(&str, &str)> {
    creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect()
}

fn size(creature: &CreatureExport) -> usize {
    creature.neurons.len() + creature.synapses.len()
}

fn zero_edges(creature: &CreatureExport) -> BTreeSet<(&str, &str)> {
    creature
        .synapses
        .iter()
        .filter(|s| s.weight == 0.0)
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect()
}

fn assert_close(actual: f32, expected: f32, tol: f32) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual}"
    );
}

/// The invariants every compacted creature must satisfy.
fn assert_compacted_shape(
    before: &CreatureExport,
    report: &CompactReport,
    options: &CompactOptions,
) {
    let after = &report.creature;
    compile_creature(after).expect("the compacted creature compiles");

    let listed = uuids(after);
    let endpoint_exists = |id: &str| {
        listed.contains(id)
            || id
                .strip_prefix("input-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < after.input)
    };
    for s in &after.synapses {
        assert!(
            endpoint_exists(&s.from_uuid),
            "dangling from {}",
            s.from_uuid
        );
        assert!(endpoint_exists(&s.to_uuid), "dangling to {}", s.to_uuid);
    }

    for n in &after.neurons {
        if n.neuron_type == "hidden" || n.neuron_type == "constant" {
            assert!(
                after.synapses.iter().any(|s| s.from_uuid == n.uuid),
                "{} has no outgoing synapse",
                n.uuid
            );
        }
        if n.neuron_type == "hidden" {
            assert!(
                after.synapses.iter().any(|s| s.to_uuid == n.uuid),
                "{} has no incoming synapse",
                n.uuid
            );
        }
    }

    assert_eq!(after.output, before.output);
    for n in before.neurons.iter().filter(|n| n.neuron_type == "output") {
        assert!(listed.contains(n.uuid.as_str()), "{} was lost", n.uuid);
    }

    let allowed = zero_edges(before);
    for pair in zero_edges(after) {
        assert!(allowed.contains(&pair), "manufactured zero edge {pair:?}");
    }

    if report.outcome == CompactOutcome::Changed {
        assert!(
            size(after) < size(before),
            "a Changed outcome must shrink the creature"
        );
    }

    let again = compact(after, options);
    assert_eq!(again.outcome, CompactOutcome::NoOp, "not idempotent");
    assert_eq!(again.passes, 1);
    assert_eq!(&again.creature, after);
}

#[test]
fn a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives() {
    let before = creature(
        1,
        1,
        vec![
            neuron("hidden", "h0", 0.0, "LOGISTIC"),
            neuron("hidden", "h1", 0.0, "IDENTITY"),
            neuron("hidden", "h2", 0.0, "IDENTITY"),
            neuron("hidden", "h3", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "h0", 1.0),
            edge("h0", "output-0", 1.0),
            edge("h0", "h1", 1.0),
            edge("h1", "h2", 1.0),
            edge("h2", "h3", 1.0),
            edge("h3", "output-0", -0.0),
        ],
        true,
    );
    let options = safe_options(false);
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    // The zero edge h3 -> output-0 strands h3, then h2, then h1 (a cascade). h0
    // survives because output-0 still reads it, and it is a LOGISTIC neuron so
    // the relay fold cannot remove it. Two passes: the first cascades through
    // the whole chain, the second confirms nothing more changes.
    assert_eq!(report.passes, 2);
    assert_eq!(uuids(&report.creature), BTreeSet::from(["h0", "output-0"]));
    assert_eq!(
        edges(&report.creature),
        BTreeSet::from([("input-0", "h0"), ("h0", "output-0")])
    );
    let weight = |from: &str, to: &str| {
        report
            .creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == from && s.to_uuid == to)
            .expect("the edge survives")
            .weight
    };
    assert_eq!(weight("input-0", "h0"), 1.0);
    assert_eq!(weight("h0", "output-0"), 1.0);
    // output = logistic(1.0 * x + 0.0) * 1.0 (output-0 is identity, bias 0).
    // x = 0.5:  1 / (1 + e^-0.5) = 0.6224593.
    // x = -2.0: 1 / (1 + e^2)    = 0.11920292.
    assert_close(first_output(&report.creature, &[0.5]), 0.622_459_3, 1e-6);
    assert_close(first_output(&report.creature, &[-2.0]), 0.119_202_92, 1e-6);
    assert_close(first_output(&before, &[0.5]), 0.622_459_3, 1e-6);
    assert_close(first_output(&before, &[-2.0]), 0.119_202_92, 1e-6);
}

#[test]
fn a_last_zero_inbound_with_zero_bias_removes_the_neuron() {
    let before = creature(
        1,
        1,
        vec![
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "h", 0.0),
            edge("h", "output-0", 2.0),
            edge("input-0", "output-0", 1.0),
        ],
        true,
    );
    let options = safe_options(false);
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    // h has no inbound, so contributes identity(0) * 2.0 = 0 and is removed.
    assert!(!uuids(&report.creature).contains("h"));
    assert_eq!(
        edges(&report.creature),
        BTreeSet::from([("input-0", "output-0")])
    );
    // 0.5 * 1.0 + 0 = 0.5.
    assert_eq!(first_output(&report.creature, &[0.5]), 0.5);
}

#[test]
fn a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution() {
    let before = creature(
        1,
        1,
        vec![
            neuron("hidden", "h", 0.5, "LOGISTIC"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "h", 0.0),
            edge("h", "output-0", 2.0),
            edge("input-0", "output-0", 1.0),
        ],
        true,
    );
    let options = safe_options(false);
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    // Contribution: 2 * logistic(0.5) = 2 / (1 + e^-0.5) = 1.2449186624037092.
    let contribution = 1.244_918_7_f32;
    assert_close(
        first_output(&report.creature, &[0.5]),
        0.5 + contribution,
        1e-6,
    );
    assert_close(
        first_output(&report.creature, &[-1.0]),
        -1.0 + contribution,
        1e-6,
    );
    // Observed: the contribution is folded into output-0's bias.
    assert_eq!(uuids(&report.creature), BTreeSet::from(["output-0"]));
    assert_eq!(
        edges(&report.creature),
        BTreeSet::from([("input-0", "output-0")])
    );
    assert_close(report.creature.neurons[0].bias as f32, contribution, 1e-6);
}

#[test]
fn a_declared_output_fed_only_by_a_zero_edge_is_preserved() {
    let before = creature(
        1,
        2,
        vec![
            neuron("output", "output-0", 0.25, "IDENTITY"),
            neuron("output", "output-1", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "output-0", 0.0),
            edge("input-0", "output-1", 1.0),
        ],
        true,
    );
    let options = safe_options(false);
    let report = compact(&before, &options);
    assert_compacted_shape(&before, &report, &options);
    assert_eq!(report.creature.output, 2);
    assert!(uuids(&report.creature).is_superset(&BTreeSet::from(["output-0", "output-1"])));
    // output-0 = 0.0 * 3.0 + 0.25 = 0.25; output-1 = 1.0 * 3.0 + 0 = 3.0.
    let out = compile_creature(&report.creature)
        .unwrap()
        .activate(&[3.0], 2);
    assert_eq!(out, vec![0.25, 3.0]);
}

#[test]
fn a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop() {
    let before = creature(
        1,
        1,
        vec![
            neuron("hidden", "loop", 0.5, "LOGISTIC"),
            neuron("hidden", "d1", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "LOGISTIC"),
        ],
        vec![
            edge("input-0", "loop", 0.1),
            edge("loop", "loop", 0.7),
            edge("loop", "output-0", 0.2),
            edge("input-0", "d1", 1.0),
            edge("d1", "output-0", 0.0),
        ],
        false,
    );
    let options = safe_options(true);
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    assert!(uuids(&report.creature).contains("loop"));
    assert!(!uuids(&report.creature).contains("d1"));
    assert!(edges(&report.creature).contains(&("loop", "loop")));

    let mut original = compile_creature(&before).unwrap();
    let mut compacted = compile_creature(&report.creature).unwrap();
    for record in [[0.3_f32], [0.6], [-0.2], [1.0]] {
        let a = original.activate(&record, 1);
        let b = compacted.activate(&record, 1);
        assert_eq!(a[0].to_bits(), b[0].to_bits(), "record {record:?}");
    }
}

#[test]
fn a_discontinuous_output_and_an_isolated_neuron() {
    let before = creature(
        1,
        2,
        vec![
            neuron("hidden", "iso", 0.4, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
            neuron("output", "output-1", 0.3, "IDENTITY"),
        ],
        vec![edge("input-0", "output-0", 1.0)],
        true,
    );
    let options = safe_options(false);
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    assert!(!uuids(&report.creature).contains("iso"));
    assert!(uuids(&report.creature).contains("output-1"));
    // output-0 = 1.0 * 2.0 = 2.0; output-1 = bias 0.3 alone.
    let out = compile_creature(&report.creature)
        .unwrap()
        .activate(&[2.0], 2);
    assert_eq!(out, vec![2.0, 0.3]);
}

#[test]
fn aggressive_pruning_cascades_the_neurons_it_strands() {
    let tiny = AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD / 10.0;
    let before = creature(
        2,
        1,
        vec![
            neuron("hidden", "h1", 0.0, "IDENTITY"),
            neuron("hidden", "h2", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "h1", 1.0),
            edge("h1", "h2", 1.0),
            edge("h2", "output-0", tiny),
            edge("input-0", "output-0", 1.0),
            // An exact zero so the safe stage changes something and the
            // aggressive stage is reached.
            edge("input-1", "output-0", 0.0),
        ],
        true,
    );
    let options = CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: vec![],
        },
        feedback_loop: false,
    };
    let report = compact(&before, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_compacted_shape(&before, &report, &options);
    let listed = uuids(&report.creature);
    assert!(!listed.contains("h1") && !listed.contains("h2"));
    assert!(
        report
            .creature
            .synapses
            .iter()
            .all(|s| !s.from_uuid.starts_with('h') && !s.to_uuid.starts_with('h'))
    );
    // Only input-0 -> output-0 (1.0) remains: 0.5 -> 0.5.
    let out = compile_creature(&report.creature)
        .unwrap()
        .activate(&[0.5, 7.0], 1);
    assert_eq!(out, vec![0.5]);
}

// ---------------------------------------------------------------------------
// Long relay chains: slow, steady progress is not a rewrite cycle (Issue #894).
// ---------------------------------------------------------------------------

/// `input-0 -> r000 -> … -> r{n-1} -> output-0`, every relay an `IDENTITY`
/// with bias `0` and weight `1`, forward-only. Rule 2 folds one relay per call
/// and repeats within a pass until it reports no change, so the whole chain
/// folds in one changing pass plus the confirming one.
fn identity_relay_chain(n: usize) -> CreatureExport {
    let relay = |i: usize| format!("r{i:03}");
    let mut neurons: Vec<NeuronExport> = (0..n)
        .map(|i| neuron("hidden", &relay(i), 0.0, "IDENTITY"))
        .collect();
    neurons.push(neuron("output", "output-0", 0.0, "IDENTITY"));
    let mut synapses = vec![edge("input-0", &relay(0), 1.0)];
    synapses.extend((1..n).map(|i| edge(&relay(i - 1), &relay(i), 1.0)));
    synapses.push(edge(&relay(n - 1), "output-0", 1.0));
    creature(1, 1, neurons, synapses, true)
}

/// A chain of more relays than any small fixed pass cap folds completely in
/// one call — through the native Safe entry point, the JSON ABI and the
/// variants entry point alike — to the single edge `input-0 -> output-0`
/// (weight `1·1·…·1 = 1`, output bias `0`, so `output = x`).
#[test]
fn a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call() {
    for n in [70, 200] {
        let chain = identity_relay_chain(n);
        let report = compact(&chain, &safe_options(false));
        assert_eq!(report.outcome, CompactOutcome::Changed, "n = {n}");
        assert!(
            report
                .creature
                .neurons
                .iter()
                .all(|n| n.neuron_type == "output")
        );
        assert_eq!(
            edges(&report.creature),
            BTreeSet::from([("input-0", "output-0")])
        );
        assert_eq!(report.creature.synapses[0].weight, 1.0);
        // One pass folds all `n` relays (`n` steps); the second confirms
        // stability. The pass count does not grow with the chain.
        assert_eq!(report.passes, 2, "n = {n}");
        assert_eq!(report.steps.len(), n, "n = {n}");
        for x in [-2.5_f32, 0.0, 0.75, 3.0] {
            assert_eq!(first_output(&report.creature, &[x]), x, "n = {n}");
        }
        let again = compact(&report.creature, &safe_options(false));
        assert_eq!(again.outcome, CompactOutcome::NoOp);
        assert_eq!(again.passes, 1);

        let json: serde_json::Value = serde_json::from_str(&neat_core::compact_creature_json(
            &serde_json::json!({ "creature": chain, "mode": "safe", "feedbackLoop": false })
                .to_string(),
        ))
        .unwrap();
        assert_eq!(json["ok"], true, "n = {n}: {json}");
        assert_eq!(json["passes"], 2);
        let json_creature: CreatureExport =
            serde_json::from_value(json["creature"].clone()).unwrap();
        assert_eq!(json_creature, report.creature, "n = {n}");

        let variants = neat_core::compact_creature_variants_until(
            &chain,
            false,
            AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            &[],
            None,
            &neat_core::compact_tags::CompactionTags::default(),
            || false,
        )
        .expect("the variants entry point folds the chain too");
        assert_eq!(variants.safe, report, "n = {n}");
        let aggressive = variants.aggressive.expect("aggressive continuation");
        assert_eq!(aggressive.creature, report.creature, "n = {n}");
    }
}

/// `k` independent chains `input-i -> c_i -> l_i -> output-0`: `c_i` is a
/// hidden `COMPLEMENT` (bias `0.25`), `l_i` a hidden `LOGISTIC` (bias `-0.5`),
/// `input-i -> c_i` weighs `0.8`, `c_i -> l_i` weighs `1.5` and
/// `l_i -> output-0` weighs `0.1`; `output-0` is IDENTITY with bias `0`.
fn independent_complement_chains(k: usize) -> CreatureExport {
    let mut neurons = Vec::new();
    let mut synapses = Vec::new();
    for i in 0..k {
        let (c, l) = (format!("c{i:03}"), format!("l{i:03}"));
        neurons.push(neuron("hidden", &c, 0.25, "COMPLEMENT"));
        neurons.push(neuron("hidden", &l, -0.5, "LOGISTIC"));
        synapses.push(edge(&format!("input-{i}"), &c, 0.8));
        synapses.push(edge(&c, &l, 1.5));
        synapses.push(edge(&l, "output-0", 0.1));
    }
    neurons.push(neuron("output", "output-0", 0.0, "IDENTITY"));
    creature(k, 1, neurons, synapses, true)
}

/// Issue #894 verifier finding: the pass count must not grow with the number
/// of independent rule-1 rewrites. COMPLEMENT bypass removes one neuron per
/// call, so before it repeated within a pass `k` chains needed `k + 1` full
/// passes of every rule.
///
/// Derivation. `c_i` emits `1 - (0.8·x_i + 0.25)`, so `l_i`'s sum is
/// `1.5·(0.75 - 0.8·x_i) - 0.5 = 0.625 - 1.2·x_i`: the bypass rewrites
/// `input-i -> l_i` to `-1.5·0.8 = -1.2` and `l_i`'s bias to
/// `-0.5 + 1.5·(1 - 0.25) = 0.625`. The output is
/// `Σ 0.1·logistic(0.625 - 1.2·x_i)`, computed here in plain `f64`.
#[test]
fn independent_complement_bypasses_settle_in_one_changing_pass() {
    for k in [1, 12, 40] {
        let chains = independent_complement_chains(k);
        let report = compact(&chains, &safe_options(false));
        assert_eq!(report.outcome, CompactOutcome::Changed, "k = {k}");
        // One pass rewrites all `k` bypasses; the second confirms stability.
        assert_eq!(report.passes, 2, "k = {k}");
        let bypasses = report
            .steps
            .iter()
            .filter(|s| s.rule == neat_core::CompactRule::ComplementBypass)
            .count();
        assert_eq!(bypasses, k, "k = {k}: one step per rewrite");
        assert!(
            report
                .creature
                .neurons
                .iter()
                .all(|n| n.squash.as_deref() != Some("COMPLEMENT")),
            "k = {k}: every COMPLEMENT is bypassed"
        );
        for i in 0..k {
            let l = format!("l{i:03}");
            let target = report
                .creature
                .neurons
                .iter()
                .find(|n| n.uuid == l)
                .unwrap();
            assert_eq!(target.bias, -0.5 + 1.5 * (1.0 - 0.25), "k = {k}");
            let folded = report
                .creature
                .synapses
                .iter()
                .find(|s| s.to_uuid == l)
                .unwrap();
            assert_eq!(folded.from_uuid, format!("input-{i}"));
            assert_eq!(folded.weight, -1.5 * 0.8, "k = {k}");
        }
        let record: Vec<f32> = (0..k).map(|i| (i as f32) * 0.37 - 2.0).collect();
        let expected: f64 = record
            .iter()
            .map(|&x| 0.1 / (1.0 + (-(0.625 - 1.2 * f64::from(x))).exp()))
            .sum();
        assert_close(
            first_output(&report.creature, &record),
            expected as f32,
            1e-3,
        );

        let again = compact(&report.creature, &safe_options(false));
        assert_eq!(again.outcome, CompactOutcome::NoOp, "k = {k}");
        assert_eq!(again.passes, 1);
    }
}

/// Issue #894, probe per pass. A step neuron keeps the Issue #814/#820 exactness
/// probe armed. Pass 1 is exact and pass 2 is the rewrite the probe rejects.
///
/// Derivation. `a` is a hidden IDENTITY neuron (bias 0.7) whose only inbound is
/// the signed-zero edge `input-0 -> a` (weight -0.0). Pass 1: `ZeroWeightPrune`
/// drops that edge and cleanup turns the now input-less `a` into a constant
/// (exact: `a` was already always 0.7). `d` (IDENTITY) is fed by `input-0` and
/// reaches `output-0` only through `d -> output-0` at -0.0, so pass 1 prunes that
/// edge and cleanup removes the dead `d` and `input-0 -> d` (exact: it
/// contributed `-0.0 * x`, a zero). Pass 2: `ConstantMerge` rewires the new
/// constant `a -> h` onto the shared constant, moving `h` by one ulp
/// (`f32(0.7) * f32(0.3) = 0.21000000834` becomes `0.20999999344`), which closes
/// the STEP `s` (bias -0.20999999344348907): the probe rejects that pass.
/// For every x in the probe records (-1.0, 0.0, 0.1 and 0.5),
/// `h = max(0.21000000834, x)` is at least 0.21000000834, so the pre-activation
/// of `s` is at least 1.49e-8 > 0, `s` answers 1 and `output-0` is 1.0.
fn late_constant_step_fixture() -> CreatureExport {
    creature(
        1,
        1,
        vec![
            neuron("hidden", "a", 0.7, "IDENTITY"),
            neuron("hidden", "h", 0.0, "MAXIMUM"),
            neuron("hidden", "s", -0.20999999344348907, "STEP"),
            neuron("hidden", "d", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "a", -0.0),
            edge("a", "h", 0.3),
            edge("input-0", "h", 1.0),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
            edge("input-0", "d", 1.0),
            edge("d", "output-0", -0.0),
        ],
        false,
    )
}

const LATE_PROBE_RECORDS: [f32; 4] = [-1.0, 0.0, 0.1, 0.5];

fn assert_pass_one_kept_and_pass_two_rejected(
    input: &CreatureExport,
    result: &CreatureExport,
    label: &str,
) {
    assert!(!uuids(result).contains("d"), "{label}: d is removed");
    assert!(
        zero_edges(result).is_empty(),
        "{label}: the zero edges are gone"
    );
    assert!(
        edges(result).contains(&("input-0", "h")) && edges(result).contains(&("s", "output-0")),
        "{label}: the live path stays"
    );
    // Pass 2's constant merge was rejected, so `a` is still the constant pass 1
    // made, feeding `h` directly.
    assert!(
        edges(result).contains(&("a", "h")),
        "{label}: the rejected merge is not applied"
    );
    for x in LATE_PROBE_RECORDS {
        assert_eq!(first_output(result, &[x]), 1.0, "{label}: x = {x}");
        assert_eq!(
            first_output(result, &[x]),
            first_output(input, &[x]),
            "{label}: x = {x}"
        );
    }
}

#[test]
fn a_probe_rejected_later_pass_keeps_the_exact_first_pass_result() {
    let input = late_constant_step_fixture();
    for x in LATE_PROBE_RECORDS {
        assert_eq!(first_output(&input, &[x]), 1.0, "oracle: x = {x}");
    }

    let safe = compact(&input, &safe_options(false));
    assert_eq!(safe.outcome, CompactOutcome::Changed);
    assert_eq!(
        safe.passes, 2,
        "pass 1 accepted, pass 2 rejected by the probe"
    );
    assert_pass_one_kept_and_pass_two_rejected(&input, &safe.creature, "safe");
    assert!(size(&safe.creature) < size(&input));

    let again = compact(&safe.creature, &safe_options(false));
    assert_eq!(again.outcome, CompactOutcome::NoOp);

    let variants = compact_creature_variants_until(
        &input,
        false,
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        &[],
        None,
        &neat_core::compact_tags::CompactionTags::default(),
        || false,
    )
    .expect("variants run");
    assert_eq!(variants.safe, safe);
    assert_eq!(variants.safe.outcome, CompactOutcome::Changed);

    let json: serde_json::Value = serde_json::from_str(&neat_core::compact_creature_json(
        &serde_json::json!({ "creature": input, "mode": "variants", "feedbackLoop": false })
            .to_string(),
    ))
    .unwrap();
    assert_eq!(json["ok"], true, "{json}");
    assert_eq!(json["safe"]["ok"], true, "{json}");
    assert_eq!(json["safe"]["outcome"], "changed");
    let result: CreatureExport = serde_json::from_value(json["safe"]["creature"].clone()).unwrap();
    assert_pass_one_kept_and_pass_two_rejected(&input, &result, "variants json safe");
    assert_eq!(json["safe"]["passes"], 2);
}

/// The aggressive modes on the same fixture. Their continuation revisits the
/// safe rules after the prune and probes each pass against the post-prune
/// creature it starts from, so the inexact `ConstantMerge` that would close the
/// STEP is rejected there as it is in the safe stage. The expectations are the
/// hand-derived ones above: the STEP stays open, so `output-0` is 1.0 at every
/// probe record.
#[test]
fn an_aggressive_continuation_keeps_the_exact_first_pass_result() {
    let input = late_constant_step_fixture();
    let aggressive_options = CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: Vec::new(),
        },
        feedback_loop: false,
    };
    let aggressive = compact(&input, &aggressive_options);
    assert_eq!(aggressive.outcome, CompactOutcome::Changed);
    assert_pass_one_kept_and_pass_two_rejected(&input, &aggressive.creature, "aggressive");

    let variants = compact_creature_variants_until(
        &input,
        false,
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        &[],
        None,
        &neat_core::compact_tags::CompactionTags::default(),
        || false,
    )
    .expect("variants run");
    let variant_aggressive = variants.aggressive.expect("aggressive continuation");
    assert_eq!(variant_aggressive.outcome, CompactOutcome::Changed);
    assert_pass_one_kept_and_pass_two_rejected(
        &input,
        &variant_aggressive.creature,
        "variants aggressive",
    );

    let json: serde_json::Value = serde_json::from_str(&neat_core::compact_creature_json(
        &serde_json::json!({ "creature": input, "mode": "variants", "feedbackLoop": false })
            .to_string(),
    ))
    .unwrap();
    assert_eq!(json["aggressive"]["outcome"], "changed", "{json}");
    let result: CreatureExport =
        serde_json::from_value(json["aggressive"]["creature"].clone()).unwrap();
    assert_pass_one_kept_and_pass_two_rejected(&input, &result, "variants json aggressive");
}

/// Pass 2's rejected `ConstantMerge` of `a -> h` rewrites the caller's tags
/// while it runs: the tag on `a -> h` moves onto the canonical constant edge
/// and the source edge's entry is dropped with the edge. Because the probe
/// rejects that merge, the surviving `a -> h` must still carry its tag, while
/// pass 1's committed result stays `Changed`.
#[test]
fn a_rejected_later_pass_rolls_back_its_tag_transfers() {
    let input = late_constant_step_fixture();
    let ah = edge("a", "h", 0.3);
    let key = CompactionTags::synapse_key(&ah);
    let tag = CompactTag {
        name: "origin".to_string(),
        value: "late".to_string(),
    };
    let mut tags = CompactionTags::default();
    tags.synapses.insert(key.clone(), vec![tag.clone()]);

    let report =
        compact_creature_with_tags_until(&input, &safe_options(false), None, &mut tags, || false)
            .expect("the fixture is a valid creature");

    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_pass_one_kept_and_pass_two_rejected(&input, &report.creature, "tags");
    assert_eq!(
        tags.synapses.get(&key),
        Some(&vec![tag]),
        "the surviving a -> h keeps the tag the rejected merge had moved"
    );
}

/// Pre-PR verifier finding on #894: a STEP that arms the Issue #814 probe and is
/// removed by the safe stage's **accepted** pass, so the creature that pass
/// leaves no longer arms the probe on its own.
///
/// Derivation. `d` is a recurrent STEP (self-loop `d -> d`) whose only edge
/// towards an output is the signed-zero `d -> output-0` (weight -0.0). `c` is a
/// hidden IDENTITY neuron (bias 0.7) whose only inbound is the signed-zero
/// `input-0 -> c`. Pass 1: `ZeroWeightPrune` drops both zero edges. The cleanup
/// engine turns `c` into a constant, keeping its value 0.7 because `c` still
/// reaches the STEP `d`, and keeps `d` (its self-loop is an outgoing edge). The
/// dead-subgraph walk that closes the cleanup step then removes `d` and its
/// edges. Pass 1 is exact: `d` contributed `-0.0 * d`, and `c` was always 0.7.
/// Pass 2: `ConstantMerge` rewires `c -> h` onto a unit constant with weight
/// `0.7 * 0.3` in `f64`, moving `h` by one ulp (`f32(0.7) * f32(0.3) =
/// 0.21000000834` becomes `f32(0.21) = 0.20999999344`). The TANH `g` amplifies
/// that ulp. For x0 in `PROBE_X` (all below 0.21) `h = max(0.21000000834, x0)`
/// is 0.21000000834, so `1e6 * h - 210000 = 0.00834` rounds onto the `f32` grid
/// at 2^-6 to `2^-6`, and `output-0 = tanh(2^-6) = 0.0156237`. After the merge
/// it is `-0.00656`, which rounds to 0 and gives `output-0 = 0`, a move of 0.0156,
/// far past the probe tolerance of `1e-4` (the saturated rows put `max |before|`
/// at 1). The input arms the probe (it carries the STEP), so pass 2 is rejected.
fn disarming_step_fixture() -> CreatureExport {
    creature(
        2,
        1,
        vec![
            neuron("hidden", "c", 0.7, "IDENTITY"),
            neuron("hidden", "h", 0.0, "MAXIMUM"),
            neuron("hidden", "g", -210_000.0, "TANH"),
            neuron("hidden", "d", 0.0, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "c", -0.0),
            edge("c", "h", 0.3),
            edge("input-0", "h", 1.0),
            edge("h", "g", 1.0e6),
            edge("g", "output-0", 1.0),
            edge("c", "d", 1.0),
            edge("input-1", "d", 1.0),
            edge("d", "d", 1.0),
            edge("d", "output-0", -0.0),
        ],
        false,
    )
}

const PROBE_X: [f32; 3] = [-1.0, 0.0, 0.1];

/// `tanh(2^-6)`: the hand-derived output while `c -> h` keeps weight 0.3.
fn exact_disarming_output() -> f32 {
    (2.0_f64.powi(-6)).tanh() as f32
}

fn assert_disarming_step_kept_c(input: &CreatureExport, result: &CreatureExport, label: &str) {
    assert!(
        !uuids(result).contains("d"),
        "{label}: the STEP d is removed"
    );
    assert!(
        uuids(result).contains("c"),
        "{label}: the rejected merge keeps c"
    );
    let ch = result
        .synapses
        .iter()
        .find(|s| s.from_uuid == "c" && s.to_uuid == "h")
        .unwrap_or_else(|| panic!("{label}: c -> h survives"));
    assert_eq!(ch.weight, 0.3, "{label}: c -> h is not rescaled");
    for x in PROBE_X {
        let out = first_output(result, &[x, 0.5]);
        assert_close(out, exact_disarming_output(), 1e-6);
        assert_eq!(out, first_output(input, &[x, 0.5]), "{label}: x = {x}");
    }
}

#[test]
fn an_aggressive_continuation_stays_probed_after_the_safe_stage_removes_the_step() {
    let input = disarming_step_fixture();
    for x in PROBE_X {
        assert_close(
            first_output(&input, &[x, 0.5]),
            exact_disarming_output(),
            1e-6,
        );
    }

    let safe = compact(&input, &safe_options(false));
    assert_eq!(safe.outcome, CompactOutcome::Changed);
    assert_eq!(
        safe.passes, 2,
        "pass 1 accepted, pass 2 rejected by the probe"
    );
    assert_disarming_step_kept_c(&input, &safe.creature, "safe");

    let aggressive_options = CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: Vec::new(),
        },
        feedback_loop: false,
    };
    let aggressive = compact(&input, &aggressive_options);
    assert_eq!(aggressive.outcome, CompactOutcome::Changed);
    assert_disarming_step_kept_c(&input, &aggressive.creature, "aggressive");

    let variants = compact_creature_variants_until(
        &input,
        false,
        AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        &[],
        None,
        &CompactionTags::default(),
        || false,
    )
    .expect("variants run");
    assert_disarming_step_kept_c(&input, &variants.safe.creature, "variants safe");
    let variant_aggressive = variants.aggressive.expect("aggressive continuation");
    assert_eq!(variant_aggressive.outcome, CompactOutcome::Changed);
    assert_disarming_step_kept_c(&input, &variant_aggressive.creature, "variants aggressive");

    let json: serde_json::Value = serde_json::from_str(&neat_core::compact_creature_json(
        &serde_json::json!({ "creature": input, "mode": "variants", "feedbackLoop": false })
            .to_string(),
    ))
    .unwrap();
    assert_eq!(json["ok"], true, "{json}");
    assert_eq!(json["aggressive"]["outcome"], "changed", "{json}");
    let result: CreatureExport =
        serde_json::from_value(json["aggressive"]["creature"].clone()).unwrap();
    assert_disarming_step_kept_c(&input, &result, "variants json aggressive");
}

/// Arming is decided per call from the creature that call receives. Once the
/// accepted pass has removed the STEP, the result arms nothing, so a further
/// call applies the `ConstantMerge` the first call's probe rejected, exactly as
/// it would for any creature without an `IF` or discontinuous neuron. The
/// result of a probe-rejected later pass is therefore not guaranteed to be a
/// fixed point for a further call. Expected values: `c` is replaced by the unit
/// constant and `output-0` becomes `tanh(0) = 0` (derivation on the fixture).
#[test]
fn a_further_call_on_a_disarmed_result_applies_the_rewrite_the_probe_rejected() {
    let input = disarming_step_fixture();
    let first = compact(&input, &safe_options(false));
    assert_eq!(first.outcome, CompactOutcome::Changed);
    assert!(uuids(&first.creature).contains("c"));

    let again = compact(&first.creature, &safe_options(false));
    assert_eq!(
        again.outcome,
        CompactOutcome::Changed,
        "an unarmed call is not probed"
    );
    assert!(
        !uuids(&again.creature).contains("c"),
        "the merge replaces c"
    );
    for x in PROBE_X {
        assert_eq!(first_output(&again.creature, &[x, 0.5]), 0.0, "x = {x}");
    }
}
