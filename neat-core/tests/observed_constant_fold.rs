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
    }
}

fn synapse(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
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
fn a_nonzero_observation_never_leaves_an_if_edge() {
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
