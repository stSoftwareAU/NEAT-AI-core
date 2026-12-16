//! Dropping an input that cannot change a saturated squash (Issue #904).
//!
//! Every expected structure is derived by hand beside its fixture. The output
//! oracle is the ORIGINAL creature, compiled and activated on records inside the
//! claimed ranges, so a fault in the drop cannot move both sides of the
//! assertion. Outputs are compared bit for bit: the dropped neuron's activation
//! is the same f32 constant before and after.

use neat_core::{
    CreatureExport, DroppedSaturatedInput, NeuronExport, ObservedRange, SaturatedInputDrop,
    SaturatedInputError, SynapseExport, compile_creature, drop_saturated_inputs,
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

fn synapse(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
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
        forward_only: true,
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

fn dropped(from: &str, to: &str, corpus_dependent: bool) -> DroppedSaturatedInput {
    DroppedSaturatedInput {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        corpus_dependent,
    }
}

fn has_edge(creature: &CreatureExport, from: &str, to: &str) -> bool {
    creature
        .synapses
        .iter()
        .any(|s| s.from_uuid == from && s.to_uuid == to)
}

fn has_neuron(creature: &CreatureExport, uuid: &str) -> bool {
    creature.neurons.iter().any(|n| n.uuid == uuid)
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

fn assert_same_outputs(original: &CreatureExport, result: &CreatureExport, bounds: &[(f32, f32)]) {
    for record in grid(bounds) {
        let expected = run(original, &record);
        let actual = run(result, &record);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{record:?}: {actual} != {expected}"
        );
    }
}

fn drop_inputs(creature: &CreatureExport, ranges: &[ObservedRange]) -> SaturatedInputDrop {
    let result = drop_saturated_inputs(creature, ranges).unwrap();
    assert!(compile_creature(&result.creature).is_ok());
    result
}

fn assert_unchanged(creature: &CreatureExport, ranges: &[ObservedRange]) {
    let result = drop_inputs(creature, ranges);
    assert!(!result.changed());
    assert!(!result.requires_scoring());
    assert!(result.dropped.is_empty());
    assert_eq!(result.removed_neurons, 0);
    assert_eq!(&result.creature, creature);
}

/// `h` (ReLU) reads input-0 and input-1 with weight 1 and feeds output-0.
fn relu_pair(bias: f64) -> CreatureExport {
    creature_with(
        2,
        vec![
            neuron("hidden", "h", bias, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "h", 1.0),
            synapse("input-1", "h", 1.0),
            synapse("h", "output-0", 1.0),
        ],
    )
}

#[test]
fn relu_drops_the_first_input_and_keeps_the_last_inward_edge() {
    // Full preactivation: -5 + [0,1] + [0,1] = [-5,-3], so ReLU is 0. Without
    // input-0 it is -5 + [0,1] = [-5,-4], still 0. input-1 is the last inward
    // edge and is kept.
    let original = relu_pair(-5.0);
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", 0.0, 1.0)];
    let result = drop_inputs(&original, &ranges);
    assert_eq!(result.dropped, vec![dropped("input-0", "h", true)]);
    assert!(result.requires_scoring());
    assert!(result.corpus_dependent());
    assert_eq!(result.removed_neurons, 0);
    assert!(!has_edge(&result.creature, "input-0", "h"));
    assert!(has_edge(&result.creature, "input-1", "h"));
    assert_same_outputs(&original, &result.creature, &[(0.0, 1.0), (0.0, 1.0)]);
}

#[test]
fn an_input_is_kept_when_removing_it_leaves_the_flat_side() {
    // bias 1, input-0 in [-5,-4], input-1 in [0,1]: full = [-4,-2], ReLU 0.
    // Without input-0: 1 + [0,1] = [1,2], not flat, so input-0 stays.
    // Without input-1: 1 + [-5,-4] = [-4,-3], flat, so input-1 goes.
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "h", 1.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "h", 1.0),
            synapse("input-1", "h", 1.0),
            synapse("h", "output-0", 1.0),
        ],
    );
    let ranges = [range("input-0", -5.0, -4.0), range("input-1", 0.0, 1.0)];
    let result = drop_inputs(&original, &ranges);
    assert_eq!(result.dropped, vec![dropped("input-1", "h", true)]);
    assert!(has_edge(&result.creature, "input-0", "h"));
    assert!(!has_edge(&result.creature, "input-1", "h"));
    assert_same_outputs(&original, &result.creature, &[(-5.0, -4.0), (0.0, 1.0)]);
}

#[test]
fn a_hidden_neuron_left_without_outward_edges_is_removed_with_its_feeder_edge() {
    // output-0 is STEP with bias 10, reading b (range [-1,1]) and input-1
    // (range [-1,1]): full = [8,12] > 0, so STEP is 1. Without b: 10 + [-1,1]
    // = [9,11], still 1. b's only outward edge was that one, so b goes with
    // input-0 -> b: one neuron and two synapses.
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "b", 0.0, "IDENTITY"),
            neuron("output", "output-0", 10.0, "STEP"),
        ],
        vec![
            synapse("input-0", "b", 1.0),
            synapse("b", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let ranges = [range("b", -1.0, 1.0), range("input-1", -1.0, 1.0)];
    let result = drop_inputs(&original, &ranges);
    assert_eq!(result.dropped, vec![dropped("b", "output-0", true)]);
    assert_eq!(result.removed_neurons, 1);
    assert!(!has_neuron(&result.creature, "b"));
    assert_eq!(result.creature.synapses.len(), original.synapses.len() - 2);
    assert!(has_edge(&result.creature, "input-1", "output-0"));
    assert_same_outputs(&original, &result.creature, &[(-1.0, 1.0), (-1.0, 1.0)]);
}

#[test]
fn a_saturated_output_neuron_keeps_itself_and_loses_one_input() {
    // HARD_TANH output with bias 5 reading two inputs in [0,1]: full = [5,7],
    // at or above 1, so 1. Without input-0: [5,6], still 1.
    let original = creature_with(
        2,
        vec![neuron("output", "output-0", 5.0, "HARD_TANH")],
        vec![
            synapse("input-0", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", 0.0, 1.0)];
    let result = drop_inputs(&original, &ranges);
    assert_eq!(result.dropped, vec![dropped("input-0", "output-0", true)]);
    assert!(has_neuron(&result.creature, "output-0"));
    assert_eq!(result.creature.synapses.len(), 1);
    assert_same_outputs(&original, &result.creature, &[(0.0, 1.0), (0.0, 1.0)]);
}

#[test]
fn a_drop_proven_from_squash_bounds_alone_needs_no_scoring() {
    // l0 and l1 are LOGISTIC, so each is within [0,1] with no caller range. The
    // ReLU target t has bias -10: [-10,-8], 0. Without l0: [-10,-9], still 0.
    // Both l0 and l1 also feed output-0, so neither is orphaned.
    let original = creature_with(
        2,
        vec![
            neuron("hidden", "l0", 0.0, "LOGISTIC"),
            neuron("hidden", "l1", 0.0, "LOGISTIC"),
            neuron("hidden", "t", -10.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "l0", 1.0),
            synapse("input-1", "l1", 1.0),
            synapse("l0", "t", 1.0),
            synapse("l1", "t", 1.0),
            synapse("t", "output-0", 1.0),
            synapse("l0", "output-0", 1.0),
            synapse("l1", "output-0", 1.0),
        ],
    );
    let result = drop_inputs(&original, &[]);
    assert_eq!(result.dropped, vec![dropped("l0", "t", false)]);
    assert!(!result.corpus_dependent());
    assert!(!result.requires_scoring());
    assert!(result.changed());
    assert_eq!(result.removed_neurons, 0);
    assert_same_outputs(&original, &result.creature, &[(-3.0, 3.0), (-3.0, 3.0)]);
}

#[test]
fn a_boundary_touching_interval_is_not_saturated() {
    // STEP bias 0 with inputs in [0,1]: low is 0, which is not strictly above
    // 0 once widened, and high is above 0, so it is not flat.
    let step = creature_with(
        2,
        vec![neuron("output", "output-0", 0.0, "STEP")],
        vec![
            synapse("input-0", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", 0.0, 1.0)];
    assert_unchanged(&step, &ranges);

    // ReLU bias -1, input-0 in [0,1], input-1 in [-1,0]: full = [-2,0]. The
    // rounding margin widens the high end above 0, so it is not proven.
    let relu = relu_pair(-1.0);
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", -1.0, 0.0)];
    assert_unchanged(&relu, &ranges);
}

#[test]
fn a_single_inward_edge_is_never_dropped() {
    let original = creature_with(
        1,
        vec![neuron("output", "output-0", -5.0, "ReLU")],
        vec![synapse("input-0", "output-0", 1.0)],
    );
    assert_unchanged(&original, &[range("input-0", 0.0, 1.0)]);
}

#[test]
fn nothing_is_dropped_when_every_removal_leaves_the_flat_side() {
    // bias 3.5, both inputs in [-3,-2]: full = [-2.5,-0.5], 0. Without either:
    // 3.5 + [-3,-2] = [0.5,1.5], not flat.
    let original = relu_pair(3.5);
    let ranges = [range("input-0", -3.0, -2.0), range("input-1", -3.0, -2.0)];
    assert_unchanged(&original, &ranges);
}

#[test]
fn an_unmeasured_source_gives_no_proof() {
    // input-1 has no range, so the neuron is not proven saturated.
    let original = relu_pair(-5.0);
    assert_unchanged(&original, &[range("input-0", 0.0, 1.0)]);
}

#[test]
fn a_smooth_tail_squash_is_not_one_of_the_five() {
    // LOGISTIC bias 40 with inputs in [0,1] is flat for Issue #900 (>= 28) but
    // not a piecewise-flat squash, so no input is dropped.
    let original = creature_with(
        2,
        vec![neuron("output", "output-0", 40.0, "LOGISTIC")],
        vec![
            synapse("input-0", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", 0.0, 1.0)];
    assert_unchanged(&original, &ranges);
}

fn three_input_relu() -> CreatureExport {
    creature_with(
        3,
        vec![
            neuron("hidden", "h", -5.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "h", 1.0),
            synapse("input-1", "h", 1.0),
            synapse("input-2", "h", 1.0),
            synapse("h", "output-0", 1.0),
        ],
    )
}

fn unit_ranges(count: usize) -> Vec<ObservedRange> {
    (0..count)
        .map(|i| range(&format!("input-{i}"), 0.0, 1.0))
        .collect()
}

#[test]
fn a_frozen_synapse_is_skipped_and_the_next_input_is_dropped() {
    // Full = -5 + [0,3] = [-5,-2]. input-0 is frozen so it stays; input-1 goes
    // (remaining [-5,-3]); input-2 goes too (remaining input-0: [-5,-4]).
    let mut original = three_input_relu();
    original.synapses[0].frozen = Some(true);
    let result = drop_inputs(&original, &unit_ranges(3));
    assert_eq!(
        result.dropped,
        vec![dropped("input-1", "h", true), dropped("input-2", "h", true)]
    );
    assert!(has_edge(&result.creature, "input-0", "h"));
}

#[test]
fn a_frozen_neuron_is_left_alone() {
    let mut original = three_input_relu();
    original.neurons[0].frozen = Some(true);
    assert_unchanged(&original, &unit_ranges(3));
}

#[test]
fn a_cascade_that_would_remove_frozen_structure_is_refused() {
    // Same shape as the cascade case, but b is fed by a frozen hidden f. Dropping
    // b -> output-0 would orphan b and then f.
    let mut original = creature_with(
        2,
        vec![
            neuron("hidden", "f", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.0, "IDENTITY"),
            neuron("output", "output-0", 10.0, "STEP"),
        ],
        vec![
            synapse("input-0", "f", 1.0),
            synapse("f", "b", 1.0),
            synapse("b", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    original.neurons[0].frozen = Some(true);
    let ranges = [range("b", -1.0, 1.0), range("input-1", -1.0, 1.0)];
    let result = drop_saturated_inputs(&original, &ranges);
    assert!(
        matches!(result, Err(SaturatedInputError::FrozenTopology(_))),
        "{result:?}"
    );
}

#[test]
fn a_range_naming_an_unknown_neuron_is_invalid() {
    let original = relu_pair(-5.0);
    let result = drop_saturated_inputs(&original, &[range("nope", 0.0, 1.0)]);
    assert!(
        matches!(result, Err(SaturatedInputError::InvalidRange(_))),
        "{result:?}"
    );
}

#[test]
fn an_uncompilable_creature_is_invalid() {
    let original = creature_with(
        1,
        vec![neuron("output", "output-0", 0.0, "IDENTITY")],
        vec![synapse("input-0", "ghost", 1.0)],
    );
    let result = drop_saturated_inputs(&original, &[]);
    assert!(
        matches!(result, Err(SaturatedInputError::InvalidCreature(_))),
        "{result:?}"
    );
}

/// One output neuron with `squash` and `bias`, reading input-0 and input-1 with
/// weight 1, both measured in [0,1]. The full preactivation is
/// `[bias, bias + 2]`; without input-0 it is `[bias, bias + 1]`.
fn assert_first_input_dropped_on_flat_side(squash: &str, bias: f64, constant: f32) {
    let original = creature_with(
        2,
        vec![neuron("output", "output-0", bias, squash)],
        vec![
            synapse("input-0", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let bounds = [(0.0, 1.0), (0.0, 1.0)];
    for record in grid(&bounds) {
        assert_eq!(
            run(&original, &record).to_bits(),
            constant.to_bits(),
            "{squash} bias {bias}: the fixture is not saturated at {constant} for {record:?}"
        );
    }
    let ranges = [range("input-0", 0.0, 1.0), range("input-1", 0.0, 1.0)];
    let result = drop_inputs(&original, &ranges);
    assert_eq!(
        result.dropped,
        vec![dropped("input-0", "output-0", true)],
        "{squash} bias {bias}"
    );
    assert!(has_neuron(&result.creature, "output-0"));
    assert!(!has_edge(&result.creature, "input-0", "output-0"));
    assert!(has_edge(&result.creature, "input-1", "output-0"));
    assert_eq!(result.removed_neurons, 0);
    assert_same_outputs(&original, &result.creature, &bounds);
}

#[test]
fn relu6_drops_an_input_on_its_high_side() {
    // bias 10: full = [10,12] >= 6, so ReLU6 is 6. Without input-0: [10,11],
    // still 6.
    assert_first_input_dropped_on_flat_side("ReLU6", 10.0, 6.0);
}

#[test]
fn relu6_drops_an_input_on_its_low_side() {
    // bias -5: full = [-5,-3] <= 0, so ReLU6 is 0. Without input-0: [-5,-4],
    // still 0.
    assert_first_input_dropped_on_flat_side("ReLU6", -5.0, 0.0);
}

#[test]
fn bipolar_drops_an_input_on_its_high_side() {
    // bias 5: full = [5,7] > 0, so BIPOLAR is 1. Without input-0: [5,6], still 1.
    assert_first_input_dropped_on_flat_side("BIPOLAR", 5.0, 1.0);
}

#[test]
fn bipolar_drops_an_input_on_its_low_side() {
    // bias -5: full = [-5,-3] <= 0, so BIPOLAR is -1. Without input-0: [-5,-4],
    // still -1.
    assert_first_input_dropped_on_flat_side("BIPOLAR", -5.0, -1.0);
}
