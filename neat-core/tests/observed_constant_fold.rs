//! Caller-observed constant folding (Issue #899).
//!
//! Every expected value is derived by hand; the output checks use the original
//! creature, activated with the observation as a real input, as the oracle.

use neat_core::{
    ConstantFold, CreatureExport, NeuronExport, ObservedConstant, ObservedConstantError,
    SynapseExport, compile_creature, fold_constants, fold_observed_constants,
};

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: squash.map(str::to_string),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

fn creature_with(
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
        forward_only: false,
        memetic: None,
    }
}

fn obs(input: usize, value: f32) -> ObservedConstant {
    ObservedConstant { input, value }
}

fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap_or_else(|| panic!("missing {uuid}"))
        .bias
}

fn edges(creature: &CreatureExport) -> Vec<(&str, &str)> {
    creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect()
}

fn fold(creature: &CreatureExport, observed: &[ObservedConstant]) -> ConstantFold {
    let folded = fold_observed_constants(creature, observed).unwrap();
    assert!(compile_creature(&folded.creature).is_ok());
    folded
}

fn run(creature: &CreatureExport, inputs: &[f32]) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(inputs, creature.output)[0]
}

/// h(IDENTITY, bias 0.5) <- input-0 (2.0), input-1 (3.0); h -> output (1.0).
fn sum_fixture() -> CreatureExport {
    creature_with(
        2,
        vec![
            neuron("hidden", "h", 0.5, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "h", 2.0, None),
            synapse("input-1", "h", 3.0, None),
            synapse("h", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn a_nonzero_observation_folds_into_the_bias_of_a_sum_consumer() {
    let original = sum_fixture();
    let folded = fold(&original, &[obs(0, 1.5)]);
    // 0.5 + 2.0 * 1.5 = 3.5
    assert_eq!(bias_of(&folded.creature, "h"), 3.5);
    assert_eq!(
        edges(&folded.creature),
        vec![("input-1", "h"), ("h", "output-0")]
    );
    assert_eq!(folded.removed_synapses, 1);
    assert_eq!(folded.removed_neurons, 0);
    for x in [-2.0_f32, 0.0, 0.7, 4.0] {
        let expected = run(&original, &[1.5, x]);
        let actual = run(&folded.creature, &[1.5, x]);
        assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
        // Independent hand value: 0.5 + 3.0 + 3x.
        assert!((actual - (3.5 + 3.0 * x)).abs() <= 1e-5);
    }
}

#[test]
fn a_zero_observation_drops_the_edge_and_leaves_the_bias() {
    let folded = fold(&sum_fixture(), &[obs(0, 0.0)]);
    assert_eq!(bias_of(&folded.creature, "h"), 0.5);
    assert_eq!(
        edges(&folded.creature),
        vec![("input-1", "h"), ("h", "output-0")]
    );
}

#[test]
fn plain_fold_never_treats_an_observation_as_constant() {
    let original = sum_fixture();
    let plain = fold_constants(&original);
    assert!(!plain.changed());
    assert_eq!(plain.creature, original);
    assert_eq!(fold_observed_constants(&original, &[]).unwrap(), plain);
}

#[test]
fn aggregate_targets_keep_every_observed_edge() {
    for squash in ["MINIMUM", "MAXIMUM"] {
        for value in [0.0_f32, 2.5] {
            let original = creature_with(
                2,
                vec![
                    neuron("hidden", "m", 0.0, Some(squash)),
                    neuron("output", "output-0", 0.0, Some("IDENTITY")),
                ],
                vec![
                    synapse("input-0", "m", 1.0, None),
                    synapse("input-1", "m", 1.0, None),
                    synapse("m", "output-0", 1.0, None),
                ],
            );
            let folded = fold(&original, &[obs(0, value)]);
            assert_eq!(
                folded.creature.synapses, original.synapses,
                "{squash} {value}"
            );
            assert!(!folded.changed());
        }
    }
}

fn if_fixture(roles: &[(&str, &str)]) -> CreatureExport {
    let width = roles.len();
    let synapses = roles
        .iter()
        .map(|(from, role)| synapse(from, "output-0", 1.0, Some(role)))
        .collect();
    creature_with(
        width,
        vec![neuron("output", "output-0", 0.0, Some("IF"))],
        synapses,
    )
}

#[test]
fn a_zero_observation_drops_a_surplus_positive_edge_into_an_if() {
    // Condition input-1, positives input-0 and input-2, negative input-3.
    let original = if_fixture(&[
        ("input-0", "positive"),
        ("input-1", "condition"),
        ("input-2", "positive"),
        ("input-3", "negative"),
    ]);
    let folded = fold(&original, &[obs(0, 0.0)]);
    assert_eq!(
        edges(&folded.creature),
        vec![
            ("input-1", "output-0"),
            ("input-2", "output-0"),
            ("input-3", "output-0")
        ]
    );
    // Dropping a +0 term leaves the branch sums, so the output is unchanged.
    for probe in [[0.0, 1.0, 2.0, 3.0], [0.0, -1.0, 2.0, 3.0]] {
        assert_eq!(run(&folded.creature, &probe), run(&original, &probe));
    }
}

#[test]
fn an_if_with_exactly_three_edges_keeps_them_all() {
    let original = if_fixture(&[
        ("input-0", "positive"),
        ("input-1", "condition"),
        ("input-2", "negative"),
    ]);
    let folded = fold(&original, &[obs(0, 0.0)]);
    assert_eq!(folded.creature.synapses, original.synapses);
    assert!(!folded.changed());
}

#[test]
fn a_nonzero_observation_with_no_constant_anchor_keeps_its_if_edge() {
    let original = if_fixture(&[
        ("input-0", "positive"),
        ("input-1", "condition"),
        ("input-2", "positive"),
        ("input-3", "negative"),
    ]);
    let folded = fold(&original, &[obs(0, 1.25)]);
    assert_eq!(folded.creature.synapses, original.synapses);
}

#[test]
fn a_consumer_keeps_its_last_inbound_edge() {
    // h is constant (its only source is observed) but feeds only a MINIMUM,
    // so it cannot fold as a producer, and as a consumer it keeps its edge.
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("hidden", "m", 0.0, Some("MINIMUM")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "h", 1.0, None),
            synapse("h", "m", 1.0, None),
            synapse("input-1", "m", 1.0, None),
            synapse("m", "output-0", 1.0, None),
        ],
    );
    let folded = fold(&original, &[obs(0, 2.0)]);
    assert_eq!(folded.creature.synapses, original.synapses);
    assert!(!folded.changed());
}

#[test]
fn a_neuron_made_constant_by_an_observation_folds_onward() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "h", 0.1, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "h", 0.5, None),
            synapse("h", "output-0", 1.0, None),
            synapse("input-1", "output-0", 1.0, None),
        ],
    );
    let folded = fold(&original, &[obs(0, 1.5)]);
    assert_eq!(folded.removed_neurons, 1);
    assert_eq!(folded.creature.neurons.len(), 1);
    assert_eq!(edges(&folded.creature), vec![("input-1", "output-0")]);
    // tanh(0.1 + 0.5 * 1.5) = tanh(0.85) = 0.6910694698...
    let bias = bias_of(&folded.creature, "output-0");
    assert!((bias - 0.691_069_469_832_930_5).abs() <= 1e-6, "{bias}");
    for x in [-1.0_f32, 0.0, 2.5] {
        let expected = run(&original, &[1.5, x]);
        let actual = run(&folded.creature, &[1.5, x]);
        assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn a_consumer_that_reaches_a_discontinuity_is_not_folded_into() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "s", 0.0, Some("STEP")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "s", 1.0, None),
            synapse("input-1", "s", 1.0, None),
            synapse("s", "output-0", 1.0, None),
        ],
    );
    let folded = fold(&original, &[obs(0, 1.5)]);
    assert_eq!(folded.creature.synapses, original.synapses);
    assert_eq!(bias_of(&folded.creature, "s"), 0.0);

    // Positive control: only the squash differs (IDENTITY), and it folds.
    let mut control = original.clone();
    control.neurons[0].squash = Some("IDENTITY".to_string());
    let folded = fold(&control, &[obs(0, 1.5)]);
    assert_eq!(
        edges(&folded.creature),
        vec![("input-1", "s"), ("s", "output-0")]
    );
    // 0.0 + 1.0 * 1.5 = 1.5
    assert_eq!(bias_of(&folded.creature, "s"), 1.5);
}

#[test]
fn a_fold_that_would_overflow_f32_is_refused() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "h", 3.0e38, None),
            synapse("input-1", "h", 1.0, None),
            synapse("h", "output-0", 1.0, None),
        ],
    );
    // 3.0e38 * 10 = 3.0e39 is finite in f64 but not in f32.
    let folded = fold(&original, &[obs(0, 10.0)]);
    assert_eq!(folded.creature.synapses, original.synapses);
    assert_eq!(bias_of(&folded.creature, "h"), 0.0);

    // Positive control: only the weight differs (3.0), and it folds.
    let mut control = original.clone();
    control.synapses[0].weight = 3.0;
    let folded = fold(&control, &[obs(0, 10.0)]);
    assert_eq!(
        edges(&folded.creature),
        vec![("input-1", "h"), ("h", "output-0")]
    );
    // 3.0 * 10.0 = 30.0
    assert_eq!(bias_of(&folded.creature, "h"), 30.0);
}

#[test]
fn a_hidden_producer_made_constant_by_an_observation_is_refused_when_its_fold_would_overflow_f32() {
    // h = IDENTITY(input-0) = 1.0 on every record. Folding h into the output
    // bias would give 3e38 + 1e38 = 4e38, past f32::MAX (about 3.4e38), even
    // though the forward sum (3e38 - 3e38) + 1e38 - 1e38 is 0.
    let original = creature_with(
        3,
        vec![
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 3.0e38, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "h", 1.0, None),
            synapse("input-1", "output-0", -3.0e38, None),
            synapse("h", "output-0", 1.0e38, None),
            synapse("input-2", "output-0", -1.0e38, None),
        ],
    );
    let folded = fold(&original, &[obs(0, 1.0)]);
    assert_eq!(folded.removed_neurons, 0);
    assert_eq!(bias_of(&folded.creature, "output-0"), 3.0e38);
    assert_eq!(run(&folded.creature, &[1.0, 1.0, 1.0]), 0.0);
    assert_eq!(run(&original, &[1.0, 1.0, 1.0]), 0.0);

    // Positive control: only the magnitudes differ (a scale of 1), and h folds.
    let mut control = original.clone();
    control.neurons[1].bias = 3.0;
    control.synapses[1].weight = -3.0;
    control.synapses[2].weight = 1.0;
    control.synapses[3].weight = -1.0;
    let folded = fold(&control, &[obs(0, 1.0)]);
    assert_eq!(folded.removed_neurons, 1);
    // 3.0 + 1.0 * 1.0 (h is 1.0) = 4.0
    assert_eq!(bias_of(&folded.creature, "output-0"), 4.0);
    assert_eq!(run(&folded.creature, &[1.0, 1.0, 1.0]), 0.0);
}

#[test]
fn invalid_observations_and_creatures_are_refused_with_their_own_variant() {
    let valid = sum_fixture();
    assert!(fold_observed_constants(&valid, &[obs(1, 1.0)]).is_ok());
    assert!(matches!(
        fold_observed_constants(&valid, &[obs(2, 1.0)]),
        Err(ObservedConstantError::InvalidObservation(m)) if m.contains("input 2")
    ));
    assert!(matches!(
        fold_observed_constants(&valid, &[obs(0, f32::NAN)]),
        Err(ObservedConstantError::InvalidObservation(m)) if m.contains("input 0")
    ));
    assert!(matches!(
        fold_observed_constants(&valid, &[obs(0, f32::INFINITY)]),
        Err(ObservedConstantError::InvalidObservation(_))
    ));
    assert!(matches!(
        fold_observed_constants(&valid, &[obs(0, 1.0), obs(0, 2.0)]),
        Err(ObservedConstantError::InvalidObservation(m)) if m.contains("input 0")
    ));
    let mut broken = sum_fixture();
    broken.synapses.push(synapse("h", "nowhere", 1.0, None));
    assert!(matches!(
        fold_observed_constants(&broken, &[obs(0, 1.0)]),
        Err(ObservedConstantError::InvalidCreature(_))
    ));
}

fn weight_of(creature: &CreatureExport, from: &str, to: &str, role: Option<&str>) -> f64 {
    creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to && s.synapse_type.as_deref() == role)
        .unwrap_or_else(|| panic!("missing {from} -> {to} {role:?}"))
        .weight
}

/// `k` is a constant neuron (bias `c`); the output is an `IF` whose inward
/// edges are `roles`, each `(from, weight, role)`.
fn anchored_if(input: usize, c: f64, roles: &[(&str, f64, &str)]) -> CreatureExport {
    creature_with(
        input,
        vec![
            neuron("constant", "k", c, None),
            neuron("output", "output-0", 0.0, Some("IF")),
        ],
        roles
            .iter()
            .map(|(from, weight, role)| synapse(from, "output-0", *weight, Some(role)))
            .collect(),
    )
}

#[test]
fn a_nonzero_observation_merges_into_a_constant_edge_of_the_same_if_role() {
    // Positive role: k (c = 2.0, w = 0.5) then input-0 (w = 3.0, observed 1.5).
    let original = anchored_if(
        3,
        2.0,
        &[
            ("k", 0.5, "positive"),
            ("input-0", 3.0, "positive"),
            ("input-1", 1.0, "condition"),
            ("input-2", 1.0, "negative"),
        ],
    );
    let folded = fold(&original, &[obs(0, 1.5)]);
    // 0.5 + (3.0 * 1.5) / 2.0 = 2.75, so the k term is 2.75 * 2 = 5.5 = 1.0 + 4.5.
    assert_eq!(
        weight_of(&folded.creature, "k", "output-0", Some("positive")),
        2.75
    );
    assert_eq!(
        edges(&folded.creature),
        vec![
            ("k", "output-0"),
            ("input-1", "output-0"),
            ("input-2", "output-0")
        ]
    );
    assert_eq!(folded.removed_synapses, 1);
    assert_eq!(folded.removed_neurons, 0);
    // Both branches: the positive sum is 5.5 + 0 bias, the negative sum is x2.
    for (x1, x2) in [(1.0_f32, 7.0_f32), (-1.0, 7.0), (0.0, -3.0)] {
        let probe = [1.5, x1, x2];
        let expected = if x1 > 0.0 { 5.5 } else { x2 };
        assert_eq!(run(&folded.creature, &probe), expected);
        assert_eq!(run(&original, &probe), expected);
    }
}

#[test]
fn a_condition_merge_is_refused_unless_it_is_exact() {
    // A varying condition term sits between the anchor and the observed edge, so
    // merging would re-associate the condition sum: an ulp can flip the branch.
    let condition = anchored_if(
        3,
        3.0,
        &[
            ("k", 0.1, "condition"),
            ("input-1", 1.0, "condition"),
            ("input-0", 0.7, "condition"),
            ("input-2", 1.0, "positive"),
            ("input-2", 1.0, "negative"),
        ],
    );
    let refused = fold(&condition, &[obs(0, 0.3)]);
    assert_eq!(refused.creature.synapses, condition.synapses);
    assert!(!refused.changed());

    // Control: the same layout on the positive role (not a decision) merges.
    let positive = anchored_if(
        3,
        3.0,
        &[
            ("k", 0.1, "positive"),
            ("input-1", 1.0, "positive"),
            ("input-0", 0.7, "positive"),
            ("input-2", 1.0, "condition"),
            ("input-2", 1.0, "negative"),
        ],
    );
    let merged = fold(&positive, &[obs(0, 0.3)]);
    assert_eq!(merged.removed_synapses, 1);
    // 0.1 + (0.7 * 0.3) / 3.0 = 0.17, at f32 term precision.
    let weight = weight_of(&merged.creature, "k", "output-0", Some("positive"));
    assert!((weight - 0.17).abs() < 1e-7, "{weight}");

    // Control: adjacent at the head of the condition role, an exact merge folds.
    // k: 1.0 * 2.0 = 2, input-0: 0.5 * 4.0 = 2, merged 2.0 * 2.0 = 4 = 0 + 2 + 2.
    let exact = anchored_if(
        3,
        2.0,
        &[
            ("k", 1.0, "condition"),
            ("input-0", 0.5, "condition"),
            ("input-1", 1.0, "condition"),
            ("input-2", 1.0, "positive"),
            ("input-2", 1.0, "negative"),
        ],
    );
    let folded = fold(&exact, &[obs(0, 4.0)]);
    assert_eq!(
        weight_of(&folded.creature, "k", "output-0", Some("condition")),
        2.0
    );
    assert_eq!(folded.removed_synapses, 1);
    for x1 in [-4.0_f32, -4.000001, -3.999999, 0.0, 9.0] {
        let probe = [4.0, x1, 1.0];
        assert_eq!(run(&folded.creature, &probe), run(&exact, &probe), "{x1}");
    }
}

#[test]
fn a_constant_smooth_neuron_feeding_an_if_condition_is_rewired_to_a_constant_neuron() {
    // h = TANH(0.25 + 2.0 * input-0); input-0 is observed 0.3, so h = tanh(0.85).
    let original = creature_with(
        4,
        vec![
            neuron("constant", "k", 1.0, None),
            neuron("hidden", "h", 0.25, Some("TANH")),
            neuron("output", "output-0", 0.0, Some("IF")),
        ],
        vec![
            synapse("input-0", "h", 2.0, None),
            synapse("k", "output-0", 0.5, Some("positive")),
            synapse("input-1", "output-0", 1.0, Some("positive")),
            synapse("h", "output-0", 1.5, Some("condition")),
            synapse("input-3", "output-0", 1.0, Some("condition")),
            synapse("input-2", "output-0", 1.0, Some("negative")),
        ],
    );
    let folded = fold(&original, &[obs(0, 0.3)]);
    // The neuron and the edge that only fed it are gone; its condition edge now
    // comes from k, in the same place, carrying 1.5 * tanh(0.85) / 1.0.
    assert_eq!(folded.removed_neurons, 1);
    assert_eq!(folded.removed_synapses, 1);
    assert!(folded.creature.neurons.iter().all(|n| n.uuid != "h"));
    assert_eq!(
        edges(&folded.creature),
        vec![
            ("k", "output-0"),
            ("input-1", "output-0"),
            ("k", "output-0"),
            ("input-3", "output-0"),
            ("input-2", "output-0"),
        ]
    );
    let weight = weight_of(&folded.creature, "k", "output-0", Some("condition"));
    assert!((weight - 1.5 * 0.691_069_469_8).abs() < 1e-6, "{weight}");
    // The rewired term is bit-identical, so both branches agree on every record,
    // including a condition that sits right at the switch (x3 = -weight).
    for x3 in [-(weight as f32), -1.036_604_2, -2.0, 0.0, 5.0] {
        let probe = [0.3, 7.0, -9.0, x3];
        assert_eq!(
            run(&folded.creature, &probe),
            run(&original, &probe),
            "{x3}"
        );
    }
}

#[test]
fn a_hidden_neuron_whose_every_inbound_weight_is_zero_is_folded_and_removed() {
    // g = squash(bias) whatever its inputs; output = 0.1 + 2 * g + input-0.
    for (squash, bias, g) in [("GELU", 0.0, 0.0), ("LOGISTIC", 1.0, 0.731_058_578_6)] {
        let original = creature_with(
            2,
            vec![
                neuron("hidden", "g", bias, Some(squash)),
                neuron("output", "output-0", 0.1, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "g", 0.0, None),
                synapse("input-1", "g", 0.0, None),
                synapse("g", "output-0", 2.0, None),
                synapse("input-0", "output-0", 1.0, None),
            ],
        );
        let folded = fold(&original, &[]);
        assert_eq!(folded.removed_neurons, 1, "{squash}");
        assert_eq!(folded.removed_synapses, 3, "{squash}");
        assert_eq!(edges(&folded.creature), vec![("input-0", "output-0")]);
        let out_bias = bias_of(&folded.creature, "output-0");
        assert!(
            (out_bias - (0.1 + 2.0 * g)).abs() < 1e-6,
            "{squash} {out_bias}"
        );
        for probe in [[0.0_f32, 0.0], [3.0, -5.0], [-1.5, 8.0]] {
            let expected = run(&original, &probe);
            assert!((run(&folded.creature, &probe) - expected).abs() <= 1e-6);
        }
    }
}

#[test]
fn a_hidden_neuron_with_one_nonzero_weight_stays() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "g", 0.0, Some("GELU")),
            neuron("output", "output-0", 0.1, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "g", 0.0, None),
            synapse("input-1", "g", 0.5, None),
            synapse("g", "output-0", 2.0, None),
        ],
    );
    let folded = fold(&original, &[]);
    assert!(!folded.changed());
    assert_eq!(folded.creature, original);
}

#[test]
fn a_merge_that_cancels_to_zero_is_declined() {
    // 0.5 + (-1.0 * 1.0) / 2.0 = 0: the merge would leave a zero-weight k edge.
    let original = anchored_if(
        3,
        2.0,
        &[
            ("k", 0.5, "positive"),
            ("input-0", -1.0, "positive"),
            ("input-1", 1.0, "condition"),
            ("input-2", 1.0, "negative"),
        ],
    );
    let folded = fold(&original, &[obs(0, 1.0)]);
    assert_eq!(folded.creature.synapses, original.synapses);
    assert!(!folded.changed());
    assert!(folded.creature.synapses.iter().all(|s| s.weight != 0.0));
}

#[test]
fn a_feeder_left_with_no_outward_edge_is_removed_with_the_neuron() {
    // v = TANH(input-0) only feeds g through a zero weight; g = GELU(0) = 0.
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "v", 0.0, Some("TANH")),
            neuron("hidden", "g", 0.0, Some("GELU")),
            neuron("output", "output-0", 0.1, Some("IDENTITY")),
        ],
        vec![
            synapse("input-0", "v", 1.0, None),
            synapse("v", "g", 0.0, None),
            synapse("input-1", "g", 0.0, None),
            synapse("g", "output-0", 2.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    let folded = fold(&original, &[]);
    // g and its now-dead feeder v go, with all four edges that only fed them.
    assert_eq!(folded.removed_neurons, 2);
    assert_eq!(folded.removed_synapses, 4);
    assert_eq!(
        folded
            .creature
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect::<Vec<_>>(),
        vec!["output-0"]
    );
    assert_eq!(edges(&folded.creature), vec![("input-0", "output-0")]);
    assert_eq!(bias_of(&folded.creature, "output-0"), 0.1);
    for probe in [[0.0_f32, 0.0], [3.0, -5.0], [-1.5, 8.0]] {
        assert_eq!(run(&folded.creature, &probe), run(&original, &probe));
    }
}
