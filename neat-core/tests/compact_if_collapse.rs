//! Exact constant-condition IF collapse (Issue #779).
//!
//! Each creature is an `IF` neuron `if-0` with bias `0.1`, a positive edge from
//! `input-0` (weight `1.0`), a negative edge from `input-0` (weight `2.0`) and a
//! condition edge, feeding `output-0` (`IDENTITY`, bias `0.0`).
//!
//! The oracle is the compiled original. `compile_creature` runs the IF through
//! the forward pass's own selector, and the collapsed creature runs the same
//! probes through `IDENTITY`, so a wrong branch or a dropped bias disagrees.
//! The literal expectations are derived in comments and never come from calling
//! the collapse.

use std::collections::BTreeMap;

use neat_core::creature::MemeticExport;
use neat_core::{
    CreatureExport, NeuronExport, SynapseExport, collapse_constant_if, compile_creature,
};

/// Both sides run in f32 with a handful of additions, so the gap is far below this.
const TOL: f32 = 1e-6;

/// Positive branch taken: output = `1.0 * x + 0.1`, the IF bias included.
const POSITIVE_PROBES: [(f32, f32); 3] = [(-1.0, -0.9), (0.0, 0.1), (0.5, 0.6)];

/// Negative branch taken: output = `2.0 * x + 0.1`.
const NEGATIVE_PROBES: [(f32, f32); 3] = [(-1.0, -1.9), (0.0, 0.1), (0.5, 1.1)];

fn constant(uuid: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        tags: None,
        frozen: None,
    }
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

fn typed(from: &str, to: &str, weight: f64, role: &str) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    }
}

/// `if-0` fed by `condition_source` (weight `condition_weight`, role
/// `condition`), a positive and a negative edge from `input-0`, into `output-0`.
/// `const-c` is a constant of value `1.0` that the IF reads only when the caller
/// points the condition at it.
fn if_creature(condition_source: &str, condition_weight: f64) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-c", 1.0),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed(condition_source, "if-0", condition_weight, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

fn with_memetic(mut creature: CreatureExport) -> CreatureExport {
    creature.memetic = Some(MemeticExport {
        biases: BTreeMap::from([("if-0".to_string(), 0.25)]),
        ..Default::default()
    });
    creature
}

fn assert_close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() <= TOL, "{actual} != {expected}");
}

/// Each probe's output equals the literal value the derivation gives.
fn assert_outputs(creature: &CreatureExport, expected: &[(f32, f32)]) {
    let mut network = compile_creature(creature).expect("the creature compiles");
    for &(input, want) in expected {
        let got = network.activate(&[input], creature.output);
        assert_close(got[0], want);
    }
}

/// Like [`assert_outputs`], but every probe runs on a freshly compiled network.
/// A back edge reads the previous record's value on a reused network, so only a
/// fresh network pins the first-record behaviour the rewrite must preserve.
fn assert_fresh_outputs(creature: &CreatureExport, expected: &[(f32, f32)]) {
    for &probe in expected {
        assert_outputs(creature, &[probe]);
    }
}

/// Synapses that end at `to`, as `(from, weight, role)`.
fn inbound_rows(creature: &CreatureExport, to: &str) -> Vec<(String, f64, Option<String>)> {
    creature
        .synapses
        .iter()
        .filter(|synapse| synapse.to_uuid == to)
        .map(|synapse| {
            (
                synapse.from_uuid.clone(),
                synapse.weight,
                synapse.synapse_type.clone(),
            )
        })
        .collect()
}

fn squash_of(creature: &CreatureExport, uuid: &str) -> Option<String> {
    creature
        .neurons
        .iter()
        .find(|neuron| neuron.uuid == uuid)
        .unwrap_or_else(|| panic!("missing {uuid}"))
        .squash
        .clone()
}

#[test]
fn a_positive_condition_keeps_the_positive_branch_and_drops_the_rest() {
    let original = if_creature("const-c", 0.5);
    // condition = 0.5 * 1.0 = 0.5 > 0, so the positive branch is taken.
    let collapsed = collapse_constant_if(&original);

    assert!(collapsed.changed());
    assert_eq!(collapsed.collapsed_ifs, 1);
    // The condition edge and the negative edge go: 4 - 2 = 2 synapses remain.
    assert_eq!(collapsed.removed_synapses, 2);
    assert_eq!(collapsed.creature.synapses.len(), 2);

    // The surviving inbound edge is the positive one, now with its role cleared.
    assert_eq!(
        inbound_rows(&collapsed.creature, "if-0"),
        vec![("input-0".to_string(), 1.0, None)]
    );
    assert_eq!(
        squash_of(&collapsed.creature, "if-0").as_deref(),
        Some("IDENTITY")
    );
    // The bias stays, and the stranded constant is left for fold and cleanup.
    let if_neuron = collapsed
        .creature
        .neurons
        .iter()
        .find(|neuron| neuron.uuid == "if-0")
        .expect("the collapsed neuron stays");
    assert_eq!(if_neuron.bias, 0.1);
    assert_eq!(collapsed.creature.neurons.len(), original.neurons.len());

    assert_outputs(&original, &POSITIVE_PROBES);
    assert_outputs(&collapsed.creature, &POSITIVE_PROBES);
}

#[test]
fn a_negative_condition_keeps_the_negative_branch_and_drops_the_rest() {
    let original = if_creature("const-c", -0.5);
    // condition = -0.5 * 1.0 = -0.5 <= 0, so the negative branch is taken.
    let collapsed = collapse_constant_if(&original);

    assert!(collapsed.changed());
    assert_eq!(collapsed.removed_synapses, 2);
    assert_eq!(
        inbound_rows(&collapsed.creature, "if-0"),
        vec![("input-0".to_string(), 2.0, None)]
    );

    assert_outputs(&original, &NEGATIVE_PROBES);
    assert_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

#[test]
fn a_condition_of_exactly_zero_takes_the_negative_branch() {
    let original = if_creature("const-c", 0.0);
    // condition = 0.0 * 1.0 = 0.0, and `0.0 <= 0` is true: the negative branch.
    let collapsed = collapse_constant_if(&original);

    assert!(collapsed.changed());
    assert_eq!(
        inbound_rows(&collapsed.creature, "if-0"),
        vec![("input-0".to_string(), 2.0, None)]
    );

    assert_outputs(&original, &NEGATIVE_PROBES);
    assert_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

#[test]
fn an_untyped_inbound_edge_counts_as_the_positive_branch() {
    let mut original = if_creature("const-c", 0.5);
    // Clear the role on the weight-1.0 edge from input-0, leaving it untyped.
    original
        .synapses
        .iter_mut()
        .find(|synapse| synapse.from_uuid == "input-0" && synapse.weight == 1.0)
        .expect("the positive edge exists")
        .synapse_type = None;

    // condition 0.5 > 0 takes the positive branch, so the untyped edge is kept.
    let collapsed = collapse_constant_if(&original);
    assert!(collapsed.changed());
    assert_eq!(collapsed.removed_synapses, 2);
    assert_eq!(
        inbound_rows(&collapsed.creature, "if-0"),
        vec![("input-0".to_string(), 1.0, None)]
    );
    assert_outputs(&collapsed.creature, &POSITIVE_PROBES);
}

#[test]
fn a_condition_fed_by_an_effectively_constant_hidden_neuron_still_collapses() {
    let mut original = if_creature("hidden-h", 2.0);
    // hidden-h is IDENTITY over const-c: -1.0 + 0.5 * 1.0 = -0.5, a constant.
    // The forward pass evaluates neurons in list order, so a source is listed
    // before the neuron it feeds: hidden-h goes ahead of if-0.
    original
        .neurons
        .insert(1, neuron("hidden", "hidden-h", -1.0, "IDENTITY"));
    original.synapses.push(edge("const-c", "hidden-h", 0.5));

    // condition = 2.0 * -0.5 = -1.0 <= 0, so the negative branch is taken.
    let collapsed = collapse_constant_if(&original);
    assert!(collapsed.changed());
    assert_eq!(collapsed.collapsed_ifs, 1);
    assert_eq!(collapsed.removed_synapses, 2);
    assert_eq!(
        inbound_rows(&collapsed.creature, "if-0"),
        vec![("input-0".to_string(), 2.0, None)]
    );

    assert_outputs(&original, &NEGATIVE_PROBES);
    assert_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

#[test]
fn a_condition_fed_by_a_varying_input_leaves_the_creature_unchanged() {
    let original = with_memetic(if_creature("input-0", 0.5));

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.collapsed_ifs, 0);
    assert_eq!(collapsed.removed_synapses, 0);
    assert_eq!(collapsed.creature, original);
    assert!(
        collapsed.creature.memetic.is_some(),
        "an untouched creature keeps its memetic record"
    );
}

#[test]
fn the_same_creature_with_a_constant_condition_source_collapses() {
    // Positive control for the refusal above: only the condition's source differs.
    let original = with_memetic(if_creature("const-c", 0.5));

    let collapsed = collapse_constant_if(&original);
    assert!(collapsed.changed());
    assert_eq!(collapsed.creature.memetic, None);
    assert_outputs(&collapsed.creature, &POSITIVE_PROBES);
}

#[test]
fn an_if_without_a_condition_edge_is_left_unchanged() {
    let mut original = if_creature("const-c", 0.5);
    original
        .synapses
        .retain(|synapse| synapse.synapse_type.as_deref() != Some("condition"));

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.creature, original);
}

/// The review's fixture: condition edges `const-a` (bias 0.1) x 3.0 and
/// `const-b` (bias 0.3) x -1.0. In f64 the selector is
/// `0.1*3.0 + 0.3*-1.0 = 5.55e-17 > 0`; in f32 `0.1f32*3.0` rounds to the same
/// float as `0.3f32`, so the sum is exactly `0` and the forward pass takes the
/// negative branch.
fn rounding_edge_creature() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.1),
            constant("const-b", 0.3),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("const-a", "if-0", 3.0, "condition"),
            typed("const-b", "if-0", -1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_selector_that_rounds_to_zero_in_f32_leaves_the_if_in_place() {
    let original = rounding_edge_creature();
    // The original takes the negative branch: output = 2.0 * x + 0.1.
    assert_outputs(&original, &NEGATIVE_PROBES);

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.creature, original);
    assert_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

/// The second review's fixture: the condition source `hidden-h` is an
/// effectively constant hidden neuron. `const-a` (0.1) feeds it with weight 0.1
/// and its bias is 0.35. The forward pass sums in f32 with the bias first and
/// reads `hidden-h` as `0.35999998450279236`, which an f64 sum would place at
/// `0.36000001430511475`. Against `const-c` (bias 0.35999999) x -1.0 the
/// forward pass's own selector is therefore not positive, so the original takes
/// the negative branch. Since Issue #820, `constant_values` reads the forward
/// value, so the collapse's value route and the forward pass both see a
/// selector that is not positive, and the collapse to the negative branch is
/// exact.
fn hidden_source_creature() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.1),
            constant("const-c", 0.35999999),
            neuron("hidden", "hidden-h", 0.35, "IDENTITY"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("const-a", "hidden-h", 0.1),
            typed("hidden-h", "if-0", 1.0, "condition"),
            typed("const-c", "if-0", -1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_hidden_source_whose_f32_activation_rounds_the_selector_to_zero_collapses_to_the_negative_branch()
 {
    let original = hidden_source_creature();
    // The original takes the negative branch: output = 2.0 * x + 0.1.
    assert_outputs(&original, &NEGATIVE_PROBES);

    // The forward pass and the collapse's value route both read `hidden-h` as
    // `0.35999998450279236`, so the selector is not positive and the collapse to
    // the negative branch is exact.
    let collapsed = collapse_constant_if(&original);
    assert!(collapsed.changed());
    assert!(
        collapsed
            .creature
            .neurons
            .iter()
            .all(|neuron| neuron.squash.as_deref() != Some("IF"))
    );
    assert_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

#[test]
fn a_nan_selector_leaves_the_if_in_place() {
    let mut original = if_creature("const-c", 0.5);
    // 0 * inf = NaN in both widths; neither branch can be chosen safely.
    original.neurons[0] = constant("const-c", f64::INFINITY);
    original.synapses[0].weight = 0.0;

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.creature, original);
}

/// The third review's fixture: the condition source `hidden-h` (fed by `const-a`,
/// bias 0.5) is listed *after* `if-0`, so the edge into the IF is a back edge. A
/// fresh network reads `hidden-h`'s slot before it is written, so the selector is
/// `0` and the original takes the negative branch, although `hidden-h` settles at
/// `0.5` (a positive selector) once the pass is over.
fn back_edge_creature() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.5),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("hidden", "hidden-h", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("const-a", "hidden-h", 1.0),
            typed("hidden-h", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

/// The condition source `hidden-g` is listed before the IF, so the edge into the
/// IF is ordered, but it sums two back-edge feeds that settle at different
/// ticks: `hidden-h1` (weight `1.0`, value `0.5` after one record) and
/// `hidden-h2` (weight `-1.0`, value `0.5` after two). `hidden-g` is therefore
/// `0` on the first record, `0.5` on the second and `0` from the third on. The
/// first-record and settled selectors are both `0` (negative branch), which is
/// all a two-point check can see, yet the second record takes the positive one.
fn staggered_back_edge_creature() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.5),
            neuron("hidden", "hidden-g", 0.0, "IDENTITY"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("hidden", "hidden-h1", 0.0, "IDENTITY"),
            neuron("hidden", "hidden-h2", 0.0, "IDENTITY"),
            neuron("hidden", "hidden-k", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("const-a", "hidden-h1", 1.0),
            edge("const-a", "hidden-k", 1.0),
            edge("hidden-k", "hidden-h2", 1.0),
            edge("hidden-h1", "hidden-g", 1.0),
            edge("hidden-h2", "hidden-g", -1.0),
            typed("hidden-g", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_condition_source_listed_after_the_if_leaves_the_if_in_place() {
    let original = with_memetic(back_edge_creature());
    // Fresh network: the IF reads hidden-h's slot as 0, so the selector is 0 and
    // the negative branch is taken: output = 2.0 * x + 0.1.
    assert_fresh_outputs(&original, &NEGATIVE_PROBES);

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.creature, original);
    assert_fresh_outputs(&collapsed.creature, &NEGATIVE_PROBES);
}

#[test]
fn a_condition_source_fed_through_a_staggered_back_edge_leaves_the_if_in_place() {
    let original = staggered_back_edge_creature();
    // One network, three records at x = 0.5. hidden-g reads 0, 0.5, 0, so the IF
    // takes the negative branch (2.0 * 0.5 + 0.1 = 1.1), then the positive one
    // (1.0 * 0.5 + 0.1 = 0.6), then the negative one again.
    let run = |creature: &CreatureExport| {
        let mut network = compile_creature(creature).expect("the creature compiles");
        (0..3)
            .map(|_| network.activate(&[0.5], creature.output)[0])
            .collect::<Vec<f32>>()
    };
    for (got, want) in run(&original).into_iter().zip([1.1, 0.6, 1.1]) {
        assert_close(got, want);
    }

    let collapsed = collapse_constant_if(&original);
    assert!(!collapsed.changed());
    assert_eq!(collapsed.creature, original);
}

#[test]
fn the_same_creature_with_the_source_listed_before_the_if_collapses() {
    // Control: moving hidden-h ahead of the IF removes the back edge, and the
    // settled value 0.5 gives a positive selector: output = 1.0 * x + 0.1.
    let mut ordered = back_edge_creature();
    let hidden = ordered.neurons.remove(2);
    ordered.neurons.insert(1, hidden);
    assert_fresh_outputs(&ordered, &POSITIVE_PROBES);

    let collapsed = collapse_constant_if(&ordered);
    assert!(collapsed.changed());
    assert_fresh_outputs(&collapsed.creature, &POSITIVE_PROBES);
}
