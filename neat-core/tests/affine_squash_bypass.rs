//! Bypassing a hidden neuron whose squash is provably affine on the supplied
//! ranges (Issue #906).
//!
//! Every expected weight and bias is derived by hand, beside its derivation.
//! The output oracle is the ORIGINAL creature, compiled and activated on a grid
//! of records inside the supplied ranges, so a fault in the bypass cannot move
//! both sides of the assertion. Rounding changes, so the oracle is a tolerance
//! (1e-5 relative + 1e-6 absolute), not bit-exact.

use neat_core::{
    AffineSquashBypass, AffineSquashError, BypassedAffineSquash, CreatureExport, NeuronExport,
    ObservedRange, SquashType, SynapseExport, ValidateOptions, bypass_affine_squashes,
    compile_creature, creature_validate,
};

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

fn creature_outputs(
    input: usize,
    output: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    let creature = CreatureExport {
        input,
        output,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    assert!(compile_creature(&creature).is_ok());
    creature
}

fn creature_with(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    creature_outputs(input, 1, neurons, synapses)
}

fn range(uuid: &str, min: f32, max: f32) -> ObservedRange {
    ObservedRange {
        uuid: uuid.to_string(),
        min,
        max,
    }
}

/// `input-0 -> a (squash, bias, w_in) -> output-0 (consumer squash, bias)`.
fn single(
    squash: &str,
    bias: f64,
    w_in: f64,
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

/// Case 1 fixture: ABSOLUTE bias 0.5, w 2, out w 3, IDENTITY bias 0.25.
fn case_one() -> CreatureExport {
    single("ABSOLUTE", 0.5, 2.0, 3.0, "IDENTITY", 0.25)
}

fn case_one_ranges() -> Vec<ObservedRange> {
    vec![range("input-0", 1.0, 3.0)]
}

fn assert_valid(creature: &CreatureExport) {
    if let Err(failure) = creature_validate(creature, &ValidateOptions::default()) {
        panic!("invalid creature: {} ({})", failure.reason, failure.message);
    }
}

/// Every record built from the low end, midpoint and high end of each range.
fn grid(ranges: &[(f32, f32)]) -> Vec<Vec<f32>> {
    let mut records: Vec<Vec<f32>> = vec![vec![]];
    for &(lo, hi) in ranges {
        let mut next = Vec::new();
        for record in &records {
            for x in [lo, (lo + hi) / 2.0, hi] {
                let mut r = record.clone();
                r.push(x);
                next.push(r);
            }
        }
        records = next;
    }
    records
}

fn assert_same_outputs(original: &CreatureExport, result: &CreatureExport, ranges: &[(f32, f32)]) {
    let mut a = compile_creature(original).unwrap();
    let mut b = compile_creature(result).unwrap();
    for record in grid(ranges) {
        let want = a.activate(&record, original.output).to_vec();
        let got = b.activate(&record, result.output).to_vec();
        assert_eq!(want.len(), got.len());
        for (w, g) in want.iter().zip(got.iter()) {
            let tolerance = 1e-5 * w.abs() + 1e-6;
            assert!(
                (w - g).abs() <= tolerance,
                "record {record:?}: original {w}, bypassed {g}"
            );
        }
    }
}

fn bypass(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    oracle: &[(f32, f32)],
) -> AffineSquashBypass {
    let result = bypass_affine_squashes(creature, ranges).unwrap();
    if result.changed() {
        assert!(compile_creature(&result.creature).is_ok());
        assert_valid(&result.creature);
        assert_same_outputs(creature, &result.creature, oracle);
    }
    result
}

fn assert_unchanged(creature: &CreatureExport, ranges: &[ObservedRange]) {
    let result = bypass_affine_squashes(creature, ranges).unwrap();
    assert!(!result.changed());
    assert!(result.bypassed.is_empty());
    assert_eq!(result.removed_neurons, 0);
    assert_eq!(result.removed_synapses, 0);
    assert_eq!(&result.creature, creature);
}

fn edges(creature: &CreatureExport) -> Vec<(String, String, f64)> {
    let mut e: Vec<_> = creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.clone(), s.to_uuid.clone(), s.weight))
        .collect();
    e.sort_by(|x, y| (&x.0, &x.1).cmp(&(&y.0, &y.1)));
    e
}

fn edge(from: &str, to: &str, weight: f64) -> (String, String, f64) {
    (from.to_string(), to.to_string(), weight)
}

fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap()
        .bias
}

fn applied(uuid: &str, squash: SquashType, scale: f32) -> BypassedAffineSquash {
    BypassedAffineSquash {
        uuid: uuid.to_string(),
        squash,
        scale,
    }
}

#[test]
fn absolute_positive_single_input_is_pushed_into_the_consumer() {
    // preact = 0.5 + 2*[1,3] = [2.5, 6.5] > 0, so ABSOLUTE is the identity (k = 1).
    // weight = 3*1*2 = 6.0; output bias = 0.25 + 3*1*0.5 = 1.75.
    let result = bypass(&case_one(), &case_one_ranges(), &[(1.0, 3.0)]);
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", 6.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 1.75);
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::Absolute, 1.0)]
    );
    assert_eq!(result.removed_neurons, 1);
    assert_eq!(result.removed_synapses, 1);
}

#[test]
fn absolute_negative_with_several_inputs_is_negated() {
    // preact = -10 + 2*[1,2] - [0.5,1] = -10 + [2,4] + [-1,-0.5] = [-9, -6.5] < 0, k = -1.
    // o*k = 0.5 * -1 = -0.5. input-0 -> out: -0.5*2 = -1.0; input-1 -> out: -0.5*-1 = 0.5;
    // output bias = 0 + (-0.5 * -10) = 5.0.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "a", -10.0, "ABSOLUTE"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("input-1", "a", -1.0, None),
            synapse("a", "output-0", 0.5, None),
        ],
    );
    let ranges = [range("input-0", 1.0, 2.0), range("input-1", 0.5, 1.0)];
    let result = bypass(&creature, &ranges, &[(1.0, 2.0), (0.5, 1.0)]);
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![
            edge("input-0", "output-0", -1.0),
            edge("input-1", "output-0", 0.5)
        ]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 5.0);
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::Absolute, -1.0)]
    );
}

#[test]
fn relu_positive_is_the_identity() {
    // preact = 1 + 2*[1,2] = [3,5] > 0, k = 1.
    // weight = 0.5*1*2 = 1.0; output bias = 0.25 + 0.5*1*1 = 0.75.
    let creature = single("RELU", 1.0, 2.0, 0.5, "IDENTITY", 0.25);
    let result = bypass(&creature, &[range("input-0", 1.0, 2.0)], &[(1.0, 2.0)]);
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", 1.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 0.75);
    assert_eq!(result.bypassed, vec![applied("a", SquashType::Relu, 1.0)]);
}

#[test]
fn selu_positive_uses_the_scorer_lambda() {
    // preact = 0 + 1*[1,2] > 0, k = SELU_LAMBDA = 1.050701 (f32).
    // weight = f32(1*k)*1 = k; output bias = 0 + f32(k*0) = 0.
    let creature = single("SELU", 0.0, 1.0, 1.0, "IDENTITY", 0.0);
    let result = bypass(&creature, &[range("input-0", 1.0, 2.0)], &[(1.0, 2.0)]);
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", f64::from(1.050_701_f32))]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 0.0);
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::Selu, 1.050_701_f32)]
    );
}

#[test]
fn selu_below_the_scorer_cap_is_bypassed_and_matches_the_original() {
    // preact = [600,700] is entirely below the scorer's 709 cap on the SELU
    // input, so the positive side is still f32(lambda * x). The original
    // creature is the oracle over the whole range.
    let creature = single("SELU", 0.0, 1.0, 1.0, "IDENTITY", 0.0);
    let result = bypass(
        &creature,
        &[range("input-0", 600.0, 700.0)],
        &[(600.0, 700.0)],
    );
    assert!(result.changed());
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::Selu, 1.050_701_f32)]
    );
}

#[test]
fn selu_ranges_reaching_the_scorer_cap_are_declined() {
    // The scorer clamps SELU's input at 709 before multiplying by lambda, so
    // above the cap the activation is constant f32(lambda * 709), not
    // f32(lambda * x). (low, high) of preact = input range, weight 1, bias 0.
    // Entirely above the cap, and crossing the cap.
    for (lo, hi) in [(1000.0_f32, 1001.0_f32), (700.0, 720.0)] {
        let creature = single("SELU", 0.0, 1.0, 1.0, "IDENTITY", 0.0);
        assert_unchanged(&creature, &[range("input-0", lo, hi)]);
    }
}

#[test]
fn leaky_relu_negative_uses_the_scorer_alpha() {
    // preact = -5 + 1*[0,1] = [-5,-4] < 0, k = 0.01 (f32).
    // o*k = f32(2*0.01); weight = f32(o*k)*1; bias delta = f32(f32(o*k) * -5).
    let creature = single("LeakyReLU", -5.0, 1.0, 2.0, "IDENTITY", 0.0);
    let result = bypass(&creature, &[range("input-0", 0.0, 1.0)], &[(0.0, 1.0)]);
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", f64::from(2.0_f32 * 0.01_f32))]
    );
    assert_eq!(
        bias_of(&result.creature, "output-0"),
        f64::from(2.0_f32 * 0.01_f32 * -5.0_f32)
    );
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::LeakyRelu, 0.01_f32)]
    );
}

#[test]
fn hard_tanh_inside_its_linear_range_feeds_a_hard_tanh_consumer() {
    // preact = 0 + 2*[-0.25,0.25] = [-0.5,0.5] within [-1,1], k = 1.
    // weight = 0.5*1*2 = 1.0; output bias = 0 + 0.5*1*0 = 0.
    let creature = single("HARD_TANH", 0.0, 2.0, 0.5, "HARD_TANH", 0.0);
    let result = bypass(
        &creature,
        &[range("input-0", -0.25, 0.25)],
        &[(-0.25, 0.25)],
    );
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", 1.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 0.0);
    assert_eq!(
        result.bypassed,
        vec![applied("a", SquashType::HardTanh, 1.0)]
    );
}

#[test]
fn regions_that_are_not_linear_are_left_alone() {
    // (squash, bias, weight, range low, range high), each with preact = bias + w*x.
    let cases: [(&str, f64, f64, f32, f32); 6] = [
        // ABSOLUTE preact [-1,1] straddles 0.
        ("ABSOLUTE", 0.0, 1.0, -1.0, 1.0),
        // ABSOLUTE preact [0,1]: low end exactly 0, the rounding margin forbids it.
        ("ABSOLUTE", 0.0, 1.0, 0.0, 1.0),
        // RELU preact [-3,-1] is the flat zero side, not an affine one.
        ("RELU", 0.0, 1.0, -3.0, -1.0),
        // LeakyReLU preact [1,2] is the positive side.
        ("LeakyReLU", 0.0, 1.0, 1.0, 2.0),
        // HARD_TANH preact [0.9,2] goes beyond 1.
        ("HARD_TANH", 0.0, 1.0, 0.9, 2.0),
        // SELU preact [-1,1] straddles 0.
        ("SELU", 0.0, 1.0, -1.0, 1.0),
    ];
    for (squash, bias, weight, lo, hi) in cases {
        let creature = single(squash, bias, weight, 1.0, "IDENTITY", 0.0);
        assert_unchanged(&creature, &[range("input-0", lo, hi)]);
    }
}

#[test]
fn an_unmeasured_source_is_not_bypassed() {
    assert_unchanged(&case_one(), &[]);
}

#[test]
fn consumers_that_an_ulp_could_flip_are_left_alone() {
    for consumer in ["MINIMUM", "MAXIMUM", "STEP", "BIPOLAR"] {
        let creature = single("ABSOLUTE", 0.5, 2.0, 3.0, consumer, 0.25);
        assert_unchanged(&creature, &case_one_ranges());
    }
}

#[test]
fn a_collision_merges_the_weights() {
    // New edge input-0 -> out = 3*1*2 = 6.0, merged into the existing 1.0 = 7.0.
    // Removed: input-0 -> a and a -> out (2 synapses); the merge consumes the new edge.
    let creature = creature_with(
        1,
        vec![
            neuron("hidden", "a", 0.5, "ABSOLUTE"),
            neuron("output", "output-0", 0.25, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("a", "output-0", 3.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    let result = bypass(&creature, &case_one_ranges(), &[(1.0, 3.0)]);
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", 7.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 1.75);
    assert_eq!(result.removed_synapses, 2);
    assert_eq!(result.removed_neurons, 1);
}

#[test]
fn an_exact_cancellation_drops_the_edge() {
    // New edge input-0 -> out = 6.0 plus existing -6.0 = 0.0, so the edge is removed.
    // input-1 -> out (1.0) stays; output bias = 0.25 + 3*1*0.5 = 1.75.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "a", 0.5, "ABSOLUTE"),
            neuron("output", "output-0", 0.25, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("a", "output-0", 3.0, None),
            synapse("input-0", "output-0", -6.0, None),
            synapse("input-1", "output-0", 1.0, None),
        ],
    );
    let ranges = [range("input-0", 1.0, 3.0), range("input-1", 0.0, 1.0)];
    let result = bypass(&creature, &ranges, &[(1.0, 3.0), (0.0, 1.0)]);
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-1", "output-0", 1.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 1.75);
}

#[test]
fn a_cancellation_that_would_empty_a_hidden_consumer_is_declined() {
    // Bypassing a would add input-0 -> h = 1*1*2 = 2.0, cancelling the existing -2.0
    // and leaving h with no inward synapse.
    let creature = creature_with(
        1,
        vec![
            neuron("hidden", "a", 0.0, "RELU"),
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 2.0, None),
            synapse("a", "h", 1.0, None),
            synapse("input-0", "h", -2.0, None),
            synapse("h", "output-0", 1.0, None),
        ],
    );
    assert_unchanged(&creature, &[range("input-0", 1.0, 2.0)]);
}

#[test]
fn a_bypass_that_would_add_synapses_is_declined() {
    let consumers = || {
        vec![
            neuron("output", "output-0", 0.0, "IDENTITY"),
            neuron("output", "output-1", 0.0, "IDENTITY"),
        ]
    };
    // Three inputs, two consumers: adds 3*2 = 6 edges, removes 3 + 2 = 5. Declined.
    let mut neurons = vec![neuron("hidden", "a", 0.0, "ABSOLUTE")];
    neurons.extend(consumers());
    let creature = creature_outputs(
        3,
        2,
        neurons,
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("input-1", "a", 1.0, None),
            synapse("input-2", "a", 1.0, None),
            synapse("a", "output-0", 1.0, None),
            synapse("a", "output-1", 1.0, None),
        ],
    );
    let ranges = [
        range("input-0", 1.0, 2.0),
        range("input-1", 1.0, 2.0),
        range("input-2", 1.0, 2.0),
    ];
    assert_unchanged(&creature, &ranges);

    // Positive control: two inputs, two consumers adds 2*2 = 4, removes 2 + 2 = 4. Applied.
    // preact = [2,4] > 0, k = 1; every new edge has weight 1*1*1 = 1.0; biases stay 0.
    let mut neurons = vec![neuron("hidden", "a", 0.0, "ABSOLUTE")];
    neurons.extend(consumers());
    let creature = creature_outputs(
        2,
        2,
        neurons,
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("input-1", "a", 1.0, None),
            synapse("a", "output-0", 1.0, None),
            synapse("a", "output-1", 1.0, None),
        ],
    );
    let result = bypass(&creature, &ranges[..2], &[(1.0, 2.0), (1.0, 2.0)]);
    assert!(result.changed());
    assert_eq!(
        edges(&result.creature),
        vec![
            edge("input-0", "output-0", 1.0),
            edge("input-0", "output-1", 1.0),
            edge("input-1", "output-0", 1.0),
            edge("input-1", "output-1", 1.0),
        ]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 0.0);
    assert_eq!(bias_of(&result.creature, "output-1"), 0.0);
}

#[test]
fn a_chain_is_bypassed_in_listing_order() {
    // a: RELU preact = 1 + 1*[1,2] = [2,3] > 0, k = 1. Bypass a: input-0 -> b = 2*1*1 = 2.0,
    // b bias = 0 + 2*1*1 = 2.0.
    // b: ABSOLUTE preact = 2 + 2*[1,2] = [4,6] > 0, k = 1. Bypass b: input-0 -> out
    // = 0.5*1*2 = 1.0; output bias = 0 + 0.5*1*2 = 1.0.
    let creature = creature_with(
        1,
        vec![
            neuron("hidden", "a", 1.0, "RELU"),
            neuron("hidden", "b", 0.0, "ABSOLUTE"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("a", "b", 2.0, None),
            synapse("b", "output-0", 0.5, None),
        ],
    );
    let result = bypass(&creature, &[range("input-0", 1.0, 2.0)], &[(1.0, 2.0)]);
    assert_eq!(
        edges(&result.creature),
        vec![edge("input-0", "output-0", 1.0)]
    );
    assert_eq!(bias_of(&result.creature, "output-0"), 1.0);
    assert_eq!(
        result.bypassed,
        vec![
            applied("a", SquashType::Relu, 1.0),
            applied("b", SquashType::Absolute, 1.0)
        ]
    );
    assert_eq!(result.removed_neurons, 2);
}

#[test]
fn frozen_neurons_are_never_bypassed() {
    let mut creature = case_one();
    creature.neurons[0].frozen = Some(true);
    assert_unchanged(&creature, &case_one_ranges());
}

#[test]
fn an_invalid_range_is_refused() {
    let unknown = bypass_affine_squashes(&case_one(), &[range("nope", 0.0, 1.0)]);
    assert!(matches!(unknown, Err(AffineSquashError::InvalidRange(_))));
    let reversed = bypass_affine_squashes(&case_one(), &[range("input-0", 2.0, 1.0)]);
    assert!(matches!(reversed, Err(AffineSquashError::InvalidRange(_))));
}

#[test]
fn an_invalid_creature_is_refused() {
    // Built directly: `creature_with` would assert it compiles, which it cannot.
    let creature = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("hidden", "a", 0.5, "ABSOLUTE"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            synapse("ghost", "a", 2.0, None),
            synapse("a", "output-0", 3.0, None),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    let result = bypass_affine_squashes(&creature, &case_one_ranges());
    assert!(matches!(result, Err(AffineSquashError::InvalidCreature(_))));
}
