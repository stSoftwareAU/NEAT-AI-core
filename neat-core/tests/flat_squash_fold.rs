//! Folding a hidden neuron whose squash is flat on the whole scored corpus (Issue #900).
//!
//! Every expected bias and structure is derived by hand. The output oracle is
//! the ORIGINAL creature, compiled and activated on records inside the claimed
//! ranges, so a fault in the fold cannot move both sides of the assertion.

use neat_core::{
    ConstantFold, CreatureExport, FlatSquashError, NeuronExport, ObservedRange, SynapseExport,
    compile_creature, fold_flat_squashes, fold_observed_constants,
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

fn creature_with(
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

fn range(uuid: &str, min: f32, max: f32) -> ObservedRange {
    ObservedRange {
        uuid: uuid.to_string(),
        min,
        max,
    }
}

/// `r` (squash, bias, weight from input-0) and `c` (IDENTITY, bias 0.25) reading
/// input-1 with weight 1 and `r` with `w2`; `c` feeds `output-0`.
fn pair(squash: &str, bias: f64, w: f64, w2: f64) -> CreatureExport {
    let creature = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "r", bias, squash),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "r", w, None),
            synapse("input-1", "c", 1.0, None),
            synapse("r", "c", w2, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&creature).is_ok());
    creature
}

fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap_or_else(|| panic!("missing {uuid}"))
        .bias
}

fn has_neuron(creature: &CreatureExport, uuid: &str) -> bool {
    creature.neurons.iter().any(|n| n.uuid == uuid)
}

fn has_edge(creature: &CreatureExport, from: &str, to: &str) -> bool {
    creature
        .synapses
        .iter()
        .any(|s| s.from_uuid == from && s.to_uuid == to)
}

fn fold(creature: &CreatureExport, ranges: &[ObservedRange]) -> ConstantFold {
    let folded = fold_flat_squashes(creature, ranges).unwrap();
    assert!(compile_creature(&folded.creature).is_ok());
    folded
}

fn run(creature: &CreatureExport, inputs: &[f32]) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(inputs, creature.output)[0]
}

/// Every combination of min, midpoint and max per input.
fn grid(bounds: &[(f32, f32)]) -> Vec<Vec<f32>> {
    let mut records: Vec<Vec<f32>> = vec![Vec::new()];
    for &(lo, hi) in bounds {
        let mut next = Vec::new();
        for record in &records {
            for x in [lo, (lo + hi) / 2.0, hi] {
                let mut extended = record.clone();
                extended.push(x);
                next.push(extended);
            }
        }
        records = next;
    }
    records
}

fn assert_same_outputs(original: &CreatureExport, folded: &CreatureExport, bounds: &[(f32, f32)]) {
    for record in grid(bounds) {
        let expected = run(original, &record);
        let actual = run(folded, &record);
        assert!(
            (actual - expected).abs() <= 1e-6,
            "{record:?}: {actual} != {expected}"
        );
    }
}

fn assert_unchanged(creature: &CreatureExport, ranges: &[ObservedRange]) {
    let folded = fold(creature, ranges);
    assert!(!folded.changed());
    assert_eq!(&folded.creature, creature);
}

#[test]
fn relu_pinned_at_zero_is_removed_with_its_zero_product() {
    let original = pair("ReLU", 0.0, 1.0, 2.0);
    let ranges = [range("input-0", -3.0, -1.0)];
    let folded = fold(&original, &ranges);
    assert!(!has_neuron(&folded.creature, "r"));
    assert!(!has_edge(&folded.creature, "r", "c"));
    assert!(!has_edge(&folded.creature, "input-0", "r"));
    assert!(has_edge(&folded.creature, "input-1", "c"));
    // 0.25 + 2.0 * 0.
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
    assert_eq!(folded.removed_neurons, 1);
    assert_same_outputs(&original, &folded.creature, &[(-3.0, -1.0), (-1.0, 2.0)]);
}

#[test]
fn hard_tanh_saturated_high_folds_one_into_the_consumer_bias() {
    let original = pair("HARD_TANH", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", 2.0, 5.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 0.5 * 1.
    assert_eq!(bias_of(&folded.creature, "c"), 0.75);
    assert_same_outputs(&original, &folded.creature, &[(2.0, 5.0), (-1.0, 2.0)]);
}

#[test]
fn hard_tanh_saturated_low_folds_minus_one() {
    let original = pair("HARD_TANH", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", -5.0, -2.0)]);
    // 0.25 + 0.5 * -1.
    assert_eq!(bias_of(&folded.creature, "c"), -0.25);
    assert_same_outputs(&original, &folded.creature, &[(-5.0, -2.0), (-1.0, 2.0)]);
}

#[test]
fn relu6_at_or_above_six_folds_six() {
    let original = pair("ReLU6", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", 7.0, 9.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 0.5 * 6.
    assert_eq!(bias_of(&folded.creature, "c"), 3.25);
    assert_same_outputs(&original, &folded.creature, &[(7.0, 9.0), (-1.0, 2.0)]);
}

#[test]
fn relu6_below_zero_folds_zero() {
    let original = pair("ReLU6", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", -4.0, -1.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
}

#[test]
fn step_strictly_positive_folds_one() {
    let original = pair("STEP", 0.0, 1.0, 2.0);
    let folded = fold(&original, &[range("input-0", 1.0, 4.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 2.0 * 1.
    assert_eq!(bias_of(&folded.creature, "c"), 2.25);
    assert_same_outputs(&original, &folded.creature, &[(1.0, 4.0), (-1.0, 2.0)]);
}

#[test]
fn step_not_positive_folds_zero() {
    let original = pair("STEP", 0.0, 1.0, 2.0);
    let folded = fold(&original, &[range("input-0", -4.0, -1e-3)]);
    assert!(!has_neuron(&folded.creature, "r"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
    assert_same_outputs(&original, &folded.creature, &[(-4.0, -1e-3), (-1.0, 2.0)]);
}

#[test]
fn bipolar_low_side_folds_minus_one() {
    let original = pair("BIPOLAR", 0.0, 1.0, 3.0);
    let folded = fold(&original, &[range("input-0", -4.0, -1.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 3.0 * -1.
    assert_eq!(bias_of(&folded.creature, "c"), -2.75);
    assert_same_outputs(&original, &folded.creature, &[(-4.0, -1.0), (-1.0, 2.0)]);
}

#[test]
fn bipolar_high_side_folds_one() {
    let original = pair("BIPOLAR", 0.0, 1.0, 3.0);
    let folded = fold(&original, &[range("input-0", 1.0, 4.0)]);
    // 0.25 + 3.0 * 1.
    assert_eq!(bias_of(&folded.creature, "c"), 3.25);
}

#[test]
fn a_bound_that_clears_zero_by_the_rounding_margin_folds_and_one_that_does_not_is_kept() {
    // One inward term: margin = 3 * 2^-23 * (|0| + 1 * 1) = about 3.6e-7.
    let original = pair("ReLU", 0.0, 1.0, 2.0);
    let clear = fold(&original, &[range("input-0", -1.0, -1e-3)]);
    assert!(!has_neuron(&clear.creature, "r"));
    assert_same_outputs(&original, &clear.creature, &[(-1.0, -1e-3), (-1.0, 2.0)]);

    // -1e-9 sits inside the margin of zero, so flatness is not proven.
    assert_unchanged(&original, &[range("input-0", -1.0, -1e-9)]);
}

#[test]
fn step_whose_bound_touches_zero_from_above_is_kept() {
    let original = pair("STEP", 0.0, 1.0, 2.0);
    assert_unchanged(&original, &[range("input-0", 0.0, 5.0)]);
}

#[test]
fn an_unmeasured_input_is_not_assumed_bounded() {
    let original = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "r", 0.0, "ReLU"),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-1", "r", 1.0, None),
            synapse("input-0", "c", 1.0, None),
            synapse("r", "c", 2.0, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    assert_unchanged(&original, &[range("input-0", -3.0, -1.0)]);
}

fn source_fixture(source_squash: &str) -> CreatureExport {
    let creature = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "s", 0.0, source_squash),
            neuron("hidden", "r", -0.5, "ReLU"),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "s", 1.0, None),
            synapse("s", "r", -1.0, None),
            synapse("input-1", "c", 1.0, None),
            synapse("r", "c", 2.0, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&creature).is_ok());
    creature
}

#[test]
fn a_hidden_source_is_bounded_by_its_squash_range() {
    // LOGISTIC lies in (0, 1): the relu preactivation is -0.5 - s <= -0.5.
    let original = source_fixture("LOGISTIC");
    let folded = fold(&original, &[]);
    assert!(!has_neuron(&folded.creature, "r"));
    assert!(!has_neuron(&folded.creature, "s"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
    assert_same_outputs(&original, &folded.creature, &[(-4.0, 4.0), (-1.0, 2.0)]);

    // An IDENTITY source is unbounded, so nothing is proven.
    assert_unchanged(&source_fixture("IDENTITY"), &[]);
}

#[test]
fn a_feeder_that_only_fed_the_flat_neuron_is_removed() {
    let original = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "f", 0.0, "IDENTITY"),
            neuron("hidden", "r", 0.0, "ReLU"),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "f", 1.0, None),
            synapse("f", "r", 1.0, None),
            synapse("input-1", "c", 1.0, None),
            synapse("r", "c", 2.0, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    let ranges = [range("input-0", -3.0, -1.0), range("f", -3.0, -1.0)];
    let folded = fold(&original, &ranges);
    assert!(!has_neuron(&folded.creature, "r"));
    assert!(!has_neuron(&folded.creature, "f"));
    assert!(!has_edge(&folded.creature, "input-0", "f"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
    assert_same_outputs(&original, &folded.creature, &[(-3.0, -1.0), (-1.0, 2.0)]);
}

#[test]
fn a_maximum_consumer_keeps_the_flat_edge() {
    let original = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "r", 0.0, "ReLU"),
            neuron("hidden", "m", 0.0, "MAXIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "r", 1.0, None),
            synapse("input-1", "m", 1.0, None),
            synapse("r", "m", 1.0, None),
            synapse("m", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    let folded = fold(&original, &[range("input-0", -3.0, -1.0)]);
    assert!(has_neuron(&folded.creature, "r"));
    assert!(has_edge(&folded.creature, "r", "m"));
    assert_eq!(folded.creature, original);
}

fn if_fixture() -> CreatureExport {
    let creature = creature_with(
        4,
        true,
        vec![
            neuron("hidden", "r", 0.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IF"),
        ],
        vec![
            synapse("input-0", "r", 1.0, None),
            synapse("input-1", "output-0", 1.0, Some("condition")),
            synapse("input-2", "output-0", 1.0, Some("positive")),
            synapse("input-3", "output-0", 1.0, Some("negative")),
            synapse("r", "output-0", 1.0, Some("condition")),
        ],
    );
    assert!(compile_creature(&creature).is_ok());
    creature
}

#[test]
fn a_zero_flat_term_into_an_if_condition_is_dropped_when_the_if_keeps_its_roles() {
    let original = if_fixture();
    let folded = fold(&original, &[range("input-0", -3.0, -1.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    assert!(!has_edge(&folded.creature, "r", "output-0"));
    assert!(has_edge(&folded.creature, "input-1", "output-0"));
    assert!(has_edge(&folded.creature, "input-2", "output-0"));
    assert!(has_edge(&folded.creature, "input-3", "output-0"));
    assert_same_outputs(
        &original,
        &folded.creature,
        &[(-3.0, -1.0), (-2.0, 2.0), (1.0, 3.0), (-3.0, -1.0)],
    );
}

#[test]
fn a_nonzero_flat_term_into_a_step_consumer_is_kept() {
    let original = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "r", 0.0, "HARD_TANH"),
            neuron("hidden", "c", 0.0, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "r", 1.0, None),
            synapse("input-1", "c", 1.0, None),
            synapse("r", "c", 1.0, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    let folded = fold(&original, &[range("input-0", 2.0, 5.0)]);
    assert!(has_neuron(&folded.creature, "r"));
    assert!(has_edge(&folded.creature, "r", "c"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.0);
    assert_eq!(folded.creature, original);
}

#[test]
fn invalid_range_is_refused() {
    let original = pair("ReLU", 0.0, 1.0, 2.0);
    let result = fold_flat_squashes(&original, &[range("nope", -3.0, -1.0)]);
    assert!(matches!(result, Err(FlatSquashError::InvalidRange(_))));
}

#[test]
fn a_frozen_neuron_is_never_proven_flat() {
    let ranges = [range("input-0", -3.0, -1.0)];
    // Control: unfrozen, the same creature folds.
    assert!(fold(&pair("ReLU", 0.0, 1.0, 2.0), &ranges).changed());

    let mut frozen = pair("ReLU", 0.0, 1.0, 2.0);
    frozen.neurons[0].frozen = Some(true);
    assert_unchanged(&frozen, &ranges);
}

#[test]
fn a_frozen_synapse_from_the_flat_neuron_refuses_the_fold() {
    let mut original = pair("ReLU", 0.0, 1.0, 2.0);
    original.synapses[2].frozen = Some(true);
    let result = fold_flat_squashes(&original, &[range("input-0", -3.0, -1.0)]);
    assert!(matches!(result, Err(FlatSquashError::FrozenTopology(_))));
}

#[test]
fn nothing_flat_leaves_the_creature_unchanged_even_with_a_zero_weight_neuron() {
    let original = creature_with(
        2,
        true,
        vec![
            neuron("hidden", "z", 0.5, "IDENTITY"),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "z", 0.0, None),
            synapse("input-1", "c", 1.0, None),
            synapse("z", "c", 1.0, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    // Control: the observed-constant fold would fold the zero-weight neuron.
    assert!(fold_observed_constants(&original, &[]).unwrap().changed());
    assert_unchanged(&original, &[range("input-0", -3.0, -1.0)]);
}

#[test]
fn a_back_edge_from_a_flat_neuron_is_not_folded() {
    // `r` is listed after `c`, so `c` reads it one tick late.
    let original = creature_with(
        2,
        false,
        vec![
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("hidden", "r", 0.0, "HARD_TANH"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "r", 1.0, None),
            synapse("input-1", "c", 1.0, None),
            synapse("r", "c", 0.5, None),
            synapse("c", "output-0", 1.0, None),
        ],
    );
    assert!(compile_creature(&original).is_ok());
    let folded = fold(&original, &[range("input-0", 2.0, 5.0)]);
    assert!(has_edge(&folded.creature, "r", "c"));
    assert_eq!(bias_of(&folded.creature, "c"), 0.25);
    assert_eq!(folded.creature, original);
}

/// `r` (squash, bias 0) reads each of `inputs` through its weight; `c` (IDENTITY,
/// bias 0.25) reads `r` with weight 1 and `input-0` with weight 1, and feeds
/// `output-0`.
fn many_input_fixture(squash: &str, inputs: &[(&str, f64)]) -> CreatureExport {
    let mut synapses: Vec<SynapseExport> = inputs
        .iter()
        .map(|(uuid, weight)| synapse(uuid, "r", *weight, None))
        .collect();
    synapses.push(synapse("input-0", "c", 1.0, None));
    synapses.push(synapse("r", "c", 1.0, None));
    synapses.push(synapse("c", "output-0", 1.0, None));
    let creature = creature_with(
        inputs.len(),
        true,
        vec![
            neuron("hidden", "r", 0.0, squash),
            neuron("hidden", "c", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses,
    );
    assert!(compile_creature(&creature).is_ok());
    creature
}

#[test]
fn a_sum_that_underflows_in_f32_is_not_proven_flat() {
    // Each product 2^-75 * 2^-75 = 2^-150 rounds to 0 in f32, so the scorer's
    // preactivation is 0 and STEP gives 0. The exact sum 3 * 2^-150 is positive,
    // which would fold STEP as 1 and add 1 to `c`.
    let tiny = 2f64.powi(-75);
    let original = many_input_fixture(
        "STEP",
        &[("input-0", tiny), ("input-1", tiny), ("input-2", tiny)],
    );
    let x = tiny as f32;
    // c = 0.25 + input-0 (2^-75 vanishes against 0.25) + STEP(0) = 0.25.
    assert_eq!(run(&original, &[x, x, x]), 0.25);
    let ranges = [
        range("input-0", x, x),
        range("input-1", x, x),
        range("input-2", x, x),
    ];
    assert_unchanged(&original, &ranges);
}

#[test]
fn a_product_that_overflows_in_f32_is_not_proven_flat() {
    // 2^100 * 2^30 = 2^130 overflows f32 to +inf and 2^100 * 2^31 to -inf with
    // the negative weight, so the sum is NaN and the scorer's range limiter
    // gives 0. The exact sum 2^130 - 2^131 = -2^130 would fold HARD_TANH as -1.
    let big = 2f64.powi(100);
    let original = many_input_fixture("HARD_TANH", &[("input-0", big), ("input-1", -big)]);
    let (a, b) = (2f32.powi(30), 2f32.powi(31));
    assert_eq!(run(&original, &[a, b]), a + 0.0);
    let ranges = [range("input-0", a, a), range("input-1", b, b)];
    assert_unchanged(&original, &ranges);
}

#[test]
fn selu_on_its_negative_tail_folds_its_f32_constant() {
    let original = pair("SELU", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", -60.0, -30.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    assert!(!has_edge(&folded.creature, "r", "c"));
    // 0.25 + 0.5 * -1.7580993175506592, the f32 SELU tail.
    assert!((bias_of(&folded.creature, "c") - -0.629_049_658_775_329_6).abs() < 1e-9);
    assert_same_outputs(&original, &folded.creature, &[(-60.0, -30.0), (-1.0, 2.0)]);
}

#[test]
fn elu_on_its_negative_tail_folds_minus_one() {
    let original = pair("ELU", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", -60.0, -30.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 0.5 * -1.
    assert_eq!(bias_of(&folded.creature, "c"), -0.25);
    assert_same_outputs(&original, &folded.creature, &[(-60.0, -30.0), (-1.0, 2.0)]);
}

#[test]
fn logistic_on_its_positive_tail_folds_one() {
    let original = pair("LOGISTIC", 0.0, 1.0, 0.5);
    let folded = fold(&original, &[range("input-0", 30.0, 60.0)]);
    assert!(!has_neuron(&folded.creature, "r"));
    // 0.25 + 0.5 * 1.
    assert_eq!(bias_of(&folded.creature, "c"), 0.75);
    assert_same_outputs(&original, &folded.creature, &[(30.0, 60.0), (-1.0, 2.0)]);
}

#[test]
fn a_smooth_tail_bound_that_reaches_minus_28_is_kept() {
    let original = pair("SELU", 0.0, 1.0, 0.5);
    // The rounding margin widens the bound above -28, so it is not provably flat.
    assert_unchanged(&original, &[range("input-0", -60.0, -28.0)]);
    let folded = fold(&original, &[range("input-0", -60.0, -28.01)]);
    assert!(!has_neuron(&folded.creature, "r"));
}

#[test]
fn the_negative_logistic_tail_is_kept() {
    // The scalar exp overflows to 0 while the vectorised path clamps, so no
    // single constant exists.
    let original = pair("LOGISTIC", 0.0, 1.0, 0.5);
    assert_unchanged(&original, &[range("input-0", -60.0, -30.0)]);
}

#[test]
fn a_far_gaussian_tail_is_kept() {
    // The scalar result is 0 while the vectorised one is tiny and nonzero.
    let original = pair("GAUSSIAN", 0.0, 1.0, 0.5);
    assert_unchanged(&original, &[range("input-0", 20.0, 40.0)]);
}

#[test]
fn a_smooth_tail_short_of_28_is_kept() {
    let original = pair("ELU", 0.0, 1.0, 0.5);
    assert_unchanged(&original, &[range("input-0", -20.0, -10.0)]);
}
