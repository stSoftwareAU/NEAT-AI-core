//! Fixed-point behaviour of the canonical compaction pipeline (Issue #894).
//!
//! Every expected value below is derived by hand in the comment beside it. The
//! original creature is compared with the compacted one only as an additional
//! check, never as the sole oracle.

use std::collections::BTreeSet;

use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CompactMode, CompactOptions, CompactOutcome, CompactReport,
    CreatureExport, NeuronExport, SynapseExport, compact_creature, compile_creature,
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
/// with bias `0` and weight `1`, forward-only. Rule 2 folds one relay per pass,
/// so the chain needs `n` changing passes plus the confirming one.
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
        // `n` folds plus the pass that confirms stability.
        assert_eq!(report.passes, n + 1, "n = {n}");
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
        assert_eq!(json["passes"], n + 1);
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
