//! Bypassing a single-input MINIMUM / MAXIMUM neuron (Issue #905).
//!
//! Every expected weight and bias is derived by hand. The output oracle is the
//! ORIGINAL creature, compiled and activated, so a fault in the bypass cannot
//! move both sides of the assertion.

use neat_core::{
    AggregateBypass, AggregateBypassError, AggregateBypassScope, CreatureExport, NeuronExport,
    SynapseExport, ValidateOptions, bypass_single_input_aggregates, compile_creature,
    compose_affine, creature_validate,
};

const INPUTS: [f32; 6] = [-0.0, 0.0, 1e-45, -2.5, 3.0, 1e30];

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
    let creature = CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    assert!(compile_creature(&creature).is_ok());
    creature
}

/// `input-0 -> a (squash, w_in, bias) -> output-0 (consumer squash, bias)` with out weight `out_w`.
fn single(
    squash: &str,
    w_in: f64,
    bias: f64,
    out_w: f64,
    consumer_squash: &str,
    consumer_bias: f64,
) -> CreatureExport {
    creature_with(
        1,
        vec![
            neuron("hidden", "a", bias, squash),
            neuron("output", "output-0", consumer_bias, consumer_squash),
        ],
        vec![
            synapse("input-0", "a", w_in, None),
            synapse("a", "output-0", out_w, None),
        ],
    )
}

/// Full `creature_validate` (Develop's rules 1-25), not just `compile_creature`.
fn assert_valid(creature: &CreatureExport) {
    if let Err(failure) = creature_validate(creature, &ValidateOptions::default()) {
        panic!("invalid creature: {} ({})", failure.reason, failure.message);
    }
}

fn run2(creature: &CreatureExport, a: f32, b: f32) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(&[a, b], creature.output)[0]
}

fn run(creature: &CreatureExport, input: f32) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(&[input], creature.output)[0]
}

fn bypass(creature: &CreatureExport, scope: AggregateBypassScope) -> AggregateBypass {
    let result = bypass_single_input_aggregates(creature, scope).unwrap();
    assert!(compile_creature(&result.creature).is_ok());
    assert_valid(&result.creature);
    result
}

fn assert_bit_identical(original: &CreatureExport, result: &CreatureExport) {
    for x in INPUTS {
        assert_eq!(
            run(original, x).to_bits(),
            run(result, x).to_bits(),
            "input {x:?}"
        );
    }
}

fn assert_unchanged(creature: &CreatureExport) {
    for scope in [
        AggregateBypassScope::Exact,
        AggregateBypassScope::Candidates,
    ] {
        let result = bypass(creature, scope);
        assert!(!result.changed(), "{scope:?}");
        assert!(result.exact());
        assert_eq!(&result.creature, creature);
        assert_eq!(result.removed_neurons, 0);
        assert_eq!(result.removed_synapses, 0);
    }
}

fn edge_weight(creature: &CreatureExport, from: &str, to: &str) -> Option<f64> {
    creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .map(|s| s.weight)
}

#[test]
fn compose_affine_multiplies_weight_and_offset() {
    let c = compose_affine(3.0, 2.0, 0.5).unwrap();
    assert_eq!(c.weight, 6.0);
    assert_eq!(c.bias_delta, 1.5);
}

#[test]
fn compose_affine_declines_zero_non_finite_and_overflow() {
    assert_eq!(compose_affine(3.0, 0.0, 1.0), None);
    assert_eq!(compose_affine(f64::NAN, 1.0, 0.0), None);
    assert_eq!(compose_affine(1e30, 1e30, 0.0), None);
}

#[test]
fn identity_minimum_with_negative_zero_bias_is_bypassed_bit_exactly() {
    let original = single("MINIMUM", 1.0, -0.0, 0.7, "IDENTITY", -0.0);
    let result = bypass(&original, AggregateBypassScope::Exact);
    assert!(result.changed());
    assert!(result.exact());
    assert_eq!(result.removed_neurons, 1);
    assert!(!result.creature.neurons.iter().any(|n| n.uuid == "a"));
    assert_eq!(
        edge_weight(&result.creature, "input-0", "output-0"),
        Some(0.7)
    );
    assert_bit_identical(&original, &result.creature);
}

#[test]
fn identity_maximum_with_positive_zero_bias_into_a_sole_edge_is_exact() {
    let original = single("MAXIMUM", 1.0, 0.0, 0.7, "IDENTITY", 0.25);
    let result = bypass(&original, AggregateBypassScope::Exact);
    assert!(result.changed());
    assert!(result.exact());
    assert_bit_identical(&original, &result.creature);
}

#[test]
fn positive_zero_bias_into_a_negative_zero_consumer_bias_is_only_a_candidate() {
    let original = single("MAXIMUM", 1.0, 0.0, 1.0, "IDENTITY", -0.0);
    assert!(
        !bypass(&original, AggregateBypassScope::Exact).changed(),
        "exact scope must decline"
    );
    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert!(result.changed());
    assert!(!result.exact());
    assert!(!result.bypassed[0].exact);
    // Input -0: the aggregate yields -0 * 1 + +0 = +0, so the original's sum is
    // -0 + +0 = +0; the bypassed edge carries -0, so its sum is -0 + -0 = -0.
    assert_eq!(run(&original, -0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(run(&result.creature, -0.0).to_bits(), (-0.0f32).to_bits());
}

#[test]
fn identity_into_a_fan_in_consumer_is_only_a_candidate() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "a", -0.0, "MINIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("input-1", "output-0", 1.0, None),
            synapse("a", "output-0", 1.0, None),
        ],
    );
    let exact = bypass(&original, AggregateBypassScope::Exact);
    assert!(!exact.changed());
    assert_eq!(exact.creature, original);
    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert!(result.changed());
    assert!(!result.exact());
}

#[test]
fn affine_minimum_is_composed_into_the_consumer_under_candidates_only() {
    let original = single("MINIMUM", 2.0, 0.5, 3.0, "IDENTITY", 0.25);
    let exact = bypass(&original, AggregateBypassScope::Exact);
    assert!(!exact.changed());
    assert_eq!(exact.creature, original);

    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert!(result.changed());
    assert!(!result.exact());
    assert_eq!(
        edge_weight(&result.creature, "input-0", "output-0"),
        Some(6.0)
    );
    let output = result
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "output-0")
        .unwrap();
    assert_eq!(output.bias, 1.75);
    for x in INPUTS.iter().copied().filter(|x| x.abs() < 1e10) {
        let (a, b) = (run(&original, x), run(&result.creature, x));
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{x}: {a} vs {b}");
    }
}

fn collision(existing: f64) -> CreatureExport {
    creature_with(
        1,
        vec![
            neuron("hidden", "s", 0.0, "IDENTITY"),
            neuron("hidden", "a", 0.0, "MINIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "s", 1.0, None),
            synapse("s", "a", 2.0, None),
            synapse("s", "output-0", existing, None),
            synapse("a", "output-0", 3.0, None),
        ],
    )
}

#[test]
fn a_collision_with_an_existing_edge_merges_the_weights() {
    // 1.0 + 3.0 * 2.0 = 7.0
    let original = collision(1.0);
    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert_eq!(result.removed_neurons, 1);
    assert_eq!(result.removed_synapses, 2);
    assert_eq!(edge_weight(&result.creature, "s", "output-0"), Some(7.0));
    for x in [-2.5f32, 3.0] {
        assert_eq!(run(&original, x), run(&result.creature, x));
    }
}

#[test]
fn an_exact_cancellation_drops_the_edge_and_its_dead_feeder() {
    // -6.0 + 3.0 * 2.0 = 0.0: no zero-weight synapse is kept, and `s` is left dead.
    let mut original = collision(-6.0);
    original
        .synapses
        .push(synapse("input-0", "output-0", 1.0, None));
    assert!(compile_creature(&original).is_ok());
    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert!(result.changed());
    assert_eq!(result.removed_neurons, 2);
    assert_eq!(result.removed_synapses, 4);
    assert!(result.creature.synapses.iter().all(|s| s.weight != 0.0));
    assert!(!result.creature.neurons.iter().any(|n| n.uuid == "s"));
}

#[test]
fn consumers_that_an_ulp_could_flip_are_left_alone() {
    for consumer in ["MAXIMUM", "MINIMUM", "STEP", "BIPOLAR"] {
        assert_unchanged(&single("MINIMUM", 2.0, 0.5, 3.0, consumer, 0.25));
    }
    let if_consumer = creature_with(
        4,
        vec![
            neuron("hidden", "a", 0.5, "MINIMUM"),
            neuron("output", "output-0", 0.0, "IF"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("input-1", "output-0", 1.0, Some("condition")),
            synapse("input-2", "output-0", 1.0, Some("positive")),
            synapse("input-3", "output-0", 1.0, Some("negative")),
            synapse("a", "output-0", 1.0, Some("condition")),
        ],
    );
    assert_unchanged(&if_consumer);
}

#[test]
fn identity_into_a_sole_inbound_step_consumer_is_exact() {
    let original = single("MINIMUM", 1.0, -0.0, 1.0, "STEP", 0.0);
    let result = bypass(&original, AggregateBypassScope::Exact);
    assert!(result.changed());
    assert!(result.exact());
    assert_bit_identical(&original, &result.creature);
}

#[test]
fn two_input_aggregates_are_left_alone() {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "a", 0.0, "MINIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("input-1", "a", 1.0, None),
            synapse("a", "output-0", 1.0, None),
        ],
    );
    assert_unchanged(&original);
}

#[test]
fn a_back_edge_consumer_is_left_alone() {
    let original = creature_with(
        1,
        vec![
            neuron("hidden", "c", 0.0, "IDENTITY"),
            neuron("hidden", "a", -0.0, "MINIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("c", "output-0", 1.0, None),
            synapse("a", "c", 1.0, None),
        ],
    );
    assert_unchanged(&original);
}

#[test]
fn frozen_structure_is_never_bypassed() {
    let mut frozen_aggregate = single("MINIMUM", 1.0, -0.0, 1.0, "IDENTITY", 0.0);
    frozen_aggregate.neurons[0].frozen = Some(true);
    assert_unchanged(&frozen_aggregate);

    let mut frozen_consumer = single("MINIMUM", 1.0, -0.0, 1.0, "IDENTITY", 0.0);
    frozen_consumer.neurons[1].frozen = Some(true);
    assert_unchanged(&frozen_consumer);
}

#[test]
fn an_invalid_creature_is_refused() {
    let mut creature = single("MINIMUM", 1.0, -0.0, 1.0, "IDENTITY", 0.0);
    creature.synapses.push(synapse("a", "nowhere", 1.0, None));
    assert!(matches!(
        bypass_single_input_aggregates(&creature, AggregateBypassScope::Exact),
        Err(AggregateBypassError::InvalidCreature(_))
    ));
}

#[test]
fn independent_aggregates_are_bypassed_in_listing_order() {
    let original = creature_with(
        1,
        vec![
            neuron("hidden", "a1", -0.0, "MINIMUM"),
            neuron("hidden", "h", -0.0, "IDENTITY"),
            neuron("hidden", "a2", -0.0, "MAXIMUM"),
            neuron("output", "output-0", -0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a1", 1.0, None),
            synapse("a1", "h", 1.0, None),
            synapse("h", "a2", 1.0, None),
            synapse("a2", "output-0", 1.0, None),
        ],
    );
    let result = bypass(&original, AggregateBypassScope::Exact);
    let uuids: Vec<&str> = result.bypassed.iter().map(|b| b.uuid.as_str()).collect();
    assert_eq!(uuids, ["a1", "a2"]);
    assert!(result.exact());
    assert_eq!(result.removed_neurons, 2);
    assert_eq!(result.removed_synapses, 2);
    assert_bit_identical(&original, &result.creature);
}

/// Two inputs with edges `input-0 -> a`, `input-1 -> output-0`, `a -> h`,
/// `h -> output-0`: sorted, and retargeting `a -> h` to `input-0 -> h` puts
/// source index 0 after source index 1.
fn sorted_two_input_relay(w_in: f64, bias: f64, w_ah: f64) -> CreatureExport {
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "a", bias, "MINIMUM"),
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", w_in, None),
            synapse("input-1", "output-0", 1.0, None),
            synapse("a", "h", w_ah, None),
            synapse("h", "output-0", 1.0, None),
        ],
    );
    assert_valid(&original);
    original
}

fn assert_sources_non_decreasing(creature: &CreatureExport) {
    let position = |uuid: &str| -> usize {
        match uuid.strip_prefix("input-") {
            Some(n) => n.parse().unwrap(),
            None => {
                2 + creature
                    .neurons
                    .iter()
                    .position(|n| n.uuid == uuid)
                    .unwrap()
            }
        }
    };
    let sources: Vec<usize> = creature
        .synapses
        .iter()
        .map(|s| position(&s.from_uuid))
        .collect();
    assert!(sources.windows(2).all(|w| w[0] <= w[1]), "{sources:?}");
}

#[test]
fn an_exact_bypass_keeps_the_synapses_in_canonical_order() {
    let original = sorted_two_input_relay(1.0, -0.0, 1.0);
    let result = bypass(&original, AggregateBypassScope::Exact);
    assert!(result.changed() && result.exact());
    // input-1 -> output-0, input-0 -> h, h -> output-0 re-sorts to source order 0, 1, h.
    assert_sources_non_decreasing(&result.creature);
    assert_eq!(result.creature.synapses[0].from_uuid, "input-0");
    assert_eq!(result.creature.synapses[0].to_uuid, "h");
    for (a, b) in [(-0.0f32, 0.0f32), (3.0, -2.5), (1e30, 1e-45)] {
        assert_eq!(
            run2(&original, a, b).to_bits(),
            run2(&result.creature, a, b).to_bits()
        );
    }
}

#[test]
fn a_candidate_bypass_keeps_the_synapses_in_canonical_order() {
    // h reads 3 * (2 * x0 + 0.5) = 6 * x0 + 1.5.
    let original = sorted_two_input_relay(2.0, 0.5, 3.0);
    assert!(!bypass(&original, AggregateBypassScope::Exact).changed());
    let result = bypass(&original, AggregateBypassScope::Candidates);
    assert!(result.changed() && !result.exact());
    assert_sources_non_decreasing(&result.creature);
    assert_eq!(edge_weight(&result.creature, "input-0", "h"), Some(6.0));
    assert_eq!(result.creature.neurons[0].uuid, "h");
    assert_eq!(result.creature.neurons[0].bias, 1.5);
    for (a, b) in [(-2.5f32, 1.0f32), (3.0, -0.5)] {
        assert_eq!(run2(&original, a, b), run2(&result.creature, a, b));
    }
}

#[test]
fn a_cancellation_that_would_strand_a_hidden_consumer_is_declined() {
    // h = 1 + (-6 * x + 3 * (2 * x)) would cancel both inward edges into h and
    // leave a hidden neuron with no inward synapse (NO_INWARD_CONNECTIONS).
    let original = creature_with(
        1,
        vec![
            neuron("hidden", "a", 0.0, "MINIMUM"),
            neuron("hidden", "h", 1.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("input-0", "h", -6.0, None),
            synapse("a", "h", 3.0, None),
            synapse("h", "output-0", 1.0, None),
        ],
    );
    assert_valid(&original);
    assert_unchanged(&original);
}
