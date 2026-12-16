//! Exact redundant-constant merge, graded against the frozen TypeScript captures
//! and against literal expectations (Issue #779).
//!
//! The golden oracle is `tests/golden/compact_legacy_constants.json`, the frozen
//! `mergeRedundantConstants` captures. Structure is compared order-independently
//! (neurons by UUID, synapses as sorted `(from, to, role, weight)` rows), and
//! outputs are compared with the uncompacted creature's own forward pass, so no
//! assertion re-runs the merge as its own expectation.
//!
//! Frozen eligibility is carried separately from `CreatureExport`; the original
//! frozen constant/edge regression is graded by `tests/compact_tags.rs` through
//! the metadata-aware canonical entry point.

use std::collections::BTreeMap;

use neat_core::creature::MemeticExport;
use neat_core::{
    CANONICAL_CONSTANT_BIAS, CANONICAL_CONSTANT_UUIDS, ConstantMerge, CreatureExport, NeuronExport,
    SynapseExport, compile_creature, merge_redundant_constants,
};
use serde_json::Value;

/// Tolerance for the before/after forward pass on the golden probes.
const OUTPUT_TOL: f32 = 1e-6;

/// The NEAT-AI revision the captures were recorded at.
const SOURCE_REVISION: &str = "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab";

fn captures() -> Vec<Value> {
    serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/compact_legacy_constants.json"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn capture(name: &str) -> Value {
    captures()
        .into_iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("missing capture {name}"))
}

fn creature_from(value: &Value) -> CreatureExport {
    serde_json::from_value(value.clone()).expect("the capture deserialises as a CreatureExport")
}

/// Probe inputs for a creature of the given observation width.
fn probes(width: usize) -> Vec<Vec<f32>> {
    match width {
        1 => vec![vec![0.0], vec![0.5], vec![-2.0], vec![3.0]],
        2 => vec![
            vec![0.0, 0.0],
            vec![0.5, -1.0],
            vec![2.0, 0.25],
            vec![-0.75, 1.5],
        ],
        other => panic!("no probes for width {other}"),
    }
}

fn outputs(creature: &CreatureExport, probe: &[f32]) -> Vec<f32> {
    let mut network = compile_creature(creature).expect("the creature compiles");
    network.activate(probe, creature.output)
}

/// Neurons as `uuid -> (type, bias)`, so two creatures compare regardless of list order.
fn neurons_by_uuid(creature: &CreatureExport) -> BTreeMap<String, (String, f64)> {
    creature
        .neurons
        .iter()
        .map(|n| (n.uuid.clone(), (n.neuron_type.clone(), n.bias)))
        .collect()
}

/// Synapses as sorted `(from, to, role, weight)` rows. An untyped edge's role is `""`.
fn synapse_rows(creature: &CreatureExport) -> Vec<(String, String, String, f64)> {
    let mut rows: Vec<_> = creature
        .synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone().unwrap_or_default(),
                s.weight,
            )
        })
        .collect();
    rows.sort_by(|a, b| {
        (&a.0, &a.1, &a.2)
            .cmp(&(&b.0, &b.1, &b.2))
            .then(a.3.total_cmp(&b.3))
    });
    rows
}

fn assert_same_structure(actual: &CreatureExport, expected: &CreatureExport, tol: f64, name: &str) {
    let (actual_neurons, expected_neurons) = (neurons_by_uuid(actual), neurons_by_uuid(expected));
    assert_eq!(
        actual_neurons.keys().collect::<Vec<_>>(),
        expected_neurons.keys().collect::<Vec<_>>(),
        "{name}: neuron UUIDs"
    );
    for (uuid, (neuron_type, bias)) in &actual_neurons {
        let (expected_type, expected_bias) = &expected_neurons[uuid];
        assert_eq!(neuron_type, expected_type, "{name}: type of {uuid}");
        assert!(
            (bias - expected_bias).abs() <= tol,
            "{name}: bias of {uuid}: {bias} != {expected_bias}"
        );
    }

    let (actual_rows, expected_rows) = (synapse_rows(actual), synapse_rows(expected));
    assert_eq!(
        actual_rows.len(),
        expected_rows.len(),
        "{name}: synapse count"
    );
    for (a, e) in actual_rows.iter().zip(&expected_rows) {
        assert_eq!((&a.0, &a.1, &a.2), (&e.0, &e.1, &e.2), "{name}: edge");
        assert!(
            (a.3 - e.3).abs() <= tol,
            "{name}: weight of {} -> {} ({}): {} != {}",
            a.0,
            a.1,
            a.2,
            a.3,
            e.3
        );
    }
}

fn assert_same_outputs(before: &CreatureExport, after: &CreatureExport, name: &str) {
    for probe in probes(before.input) {
        let expected = outputs(before, &probe);
        let actual = outputs(after, &probe);
        assert_eq!(actual.len(), expected.len(), "{name}: output count");
        for (a, e) in actual.iter().zip(&expected) {
            assert!(
                (a - e).abs() <= OUTPUT_TOL,
                "{name} at {probe:?}: {a} != {e}"
            );
        }
    }
}

/// Run the merge on a capture's `before`, and grade it against the capture's
/// `after` and `result`, plus the forward pass on the probes.
fn grade_against_typescript(name: &str) -> ConstantMerge {
    let c = capture(name);
    assert_eq!(c["revision"], SOURCE_REVISION);
    assert_eq!(c["operation"], "mergeRedundantConstants");
    let before = creature_from(&c["before"]);
    let after = creature_from(&c["after"]);
    let tol = c["weightTolerance"].as_f64().unwrap();

    let merged = merge_redundant_constants(&before);
    assert_eq!(
        merged.changed(),
        c["result"]["changed"].as_bool().unwrap(),
        "{name}: changed"
    );
    assert_eq!(
        merged.removed_neurons as u64,
        c["result"]["removedNeurons"].as_u64().unwrap(),
        "{name}: removed neurons"
    );
    assert_eq!(
        merged.removed_synapses as u64,
        c["result"]["removedSynapses"].as_u64().unwrap(),
        "{name}: removed synapses"
    );
    assert_same_structure(&merged.creature, &after, tol, name);
    assert_same_outputs(&before, &merged.creature, name);
    merged
}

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

fn edge(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

fn weight_of(creature: &CreatureExport, from: &str, to: &str) -> f64 {
    creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap_or_else(|| panic!("no edge {from} -> {to}"))
        .weight
}

fn memetic() -> MemeticExport {
    MemeticExport {
        biases: BTreeMap::from([("h".to_string(), 0.5)]),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Behaviour against the frozen TypeScript captures.
// ---------------------------------------------------------------------------

#[test]
fn if_roles_gives_each_role_one_canonical_constant_matching_typescript() {
    grade_against_typescript("if_roles");
}

#[test]
fn same_role_sums_one_role_into_one_edge_matching_typescript() {
    grade_against_typescript("same_role");
}

#[test]
fn maximum_slots_retains_the_surplus_constant_matching_typescript() {
    grade_against_typescript("maximum_slots");
}

#[test]
fn reuse_slot_keeps_the_existing_canonical_constant_matching_typescript() {
    let before = creature_from(&capture("reuse_slot")["before"]);
    let id_of = |creature: &CreatureExport| {
        creature
            .neurons
            .iter()
            .find(|n| n.uuid == "constant-0")
            .and_then(|n| n.id)
    };
    let existing = id_of(&before);
    assert!(existing.is_some(), "the capture carries constant-0's id");

    let merged = grade_against_typescript("reuse_slot");
    assert_eq!(id_of(&merged.creature), existing);
}

#[test]
fn fixpoint_reaches_the_typescript_result_and_a_second_run_is_identical() {
    let merged = grade_against_typescript("fixpoint");
    let second = merge_redundant_constants(&merged.creature);
    assert!(!second.changed());
    assert_eq!(second.removed_neurons, 0);
    assert_eq!(second.removed_synapses, 0);
    assert_eq!(second.creature, merged.creature);
}

// ---------------------------------------------------------------------------
// Focused behaviour with literal expectations.
// ---------------------------------------------------------------------------

/// A `MINIMUM` consumer, which takes the smallest of its inbound terms
/// `weight · value` plus its bias. It is fed by the input and by two constants:
/// `const-a` (bias 0.5) at weight 0.6, and `const-b` (bias 4.0) at weight 0.25.
/// (This was a `MEAN` consumer until Issue #977 made that name unknown.)
fn aggregate_consumer(memetic: Option<MemeticExport>) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("constant", "const-b", 4.0, None),
            neuron("hidden", "min-0", 0.0, Some("MINIMUM")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("input-0", "min-0", 1.0, None),
            edge("const-a", "min-0", 0.6, None),
            edge("const-b", "min-0", 0.25, None),
            edge("min-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic,
    }
}

#[test]
fn an_aggregate_consumer_keeps_one_canonical_edge_per_constant_and_its_output() {
    // Uncompacted, at input 0.5: min(1 * 0.5, 0.6 * 0.5, 0.25 * 4.0) + 0
    // = min(0.5, 0.3, 1.0) = 0.3. Summing the two constant edges into one would
    // give min(0.5, 0.3 + 1.0) = 0.5, so the output would move. Each constant
    // keeps its own edge instead: constant-0 at 0.6 * 0.5 = 0.3 and constant-1
    // at 0.25 * 4.0 = 1.0, over the same three inbound synapses, so
    // min(0.5, 0.3, 1.0) = 0.3 again.
    let input = aggregate_consumer(None);
    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.rewired_synapses, 2);
    assert_eq!(merged.removed_neurons, 2);
    assert_eq!(merged.removed_synapses, 0);

    let inbound = merged
        .creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == "min-0")
        .count();
    assert_eq!(inbound, 3, "the input edge and two canonical edges");
    assert!((weight_of(&merged.creature, "constant-0", "min-0") - 0.3).abs() <= 1e-12);
    assert!((weight_of(&merged.creature, "constant-1", "min-0") - 1.0).abs() <= 1e-12);

    let before = outputs(&input, &[0.5])[0];
    let after = outputs(&merged.creature, &[0.5])[0];
    assert!(
        (before - 0.3).abs() <= OUTPUT_TOL,
        "uncompacted output {before}"
    );
    assert!((after - 0.3).abs() <= OUTPUT_TOL, "merged output {after}");
}

/// `c-big` (bias `bias`) feeds the hidden `h` at `weight`, so its combined weight
/// is `bias * weight`.
fn big_constant(bias: f64, weight: f64) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "c-big", bias, None),
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("input-0", "h", 1.0, None),
            edge("c-big", "h", weight, None),
            edge("h", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_non_finite_combined_weight_leaves_the_creature_unchanged() {
    // 1e300 * 1e300 overflows f64 to +infinity, so the group is skipped.
    let input = big_constant(1e300, 1e300);
    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.removed_neurons, 0);
    assert_eq!(merged.removed_synapses, 0);
    assert_eq!(merged.creature, input);
}

#[test]
fn a_finite_combined_weight_on_the_same_shape_merges() {
    // Positive control for the test above, on a bias the `f32` forward pass can
    // hold (1e30 is below `f32::MAX`, 1e300 is not): 1e30 * 0.5 = 5e29 is finite
    // in both, so the same fixture rewires onto constant-0.
    let input = big_constant(1e30, 0.5);
    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.removed_neurons, 1);
    let weight = weight_of(&merged.creature, "constant-0", "h");
    assert!(
        (weight - 5e29).abs() <= 5e29 * 1e-12,
        "combined weight {weight}"
    );
}

#[test]
fn a_creature_without_candidate_constants_comes_back_equal_with_its_memetic_record() {
    // `constant-0` is canonical, so it is not a candidate, and nothing else is a
    // constant. No group forms, so the creature is returned as it went in.
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "constant-0", CANONICAL_CONSTANT_BIAS, None),
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("input-0", "h", 1.0, None),
            edge("constant-0", "h", 0.5, None),
            edge("h", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: Some(memetic()),
    };
    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
    assert!(merged.creature.memetic.is_some());
}

#[test]
fn a_rewrite_drops_the_memetic_record() {
    let merged = merge_redundant_constants(&aggregate_consumer(Some(memetic())));
    assert!(merged.changed());
    assert_eq!(merged.creature.memetic, None);
}

#[test]
fn a_fourth_constant_into_a_maximum_consumer_is_retained_with_its_bias() {
    // Four constants feed `max-0` once each at weight 1.0, with biases 1.0 to 4.0.
    // Three canonical slots exist, so the first three are rewired to
    // weight * bias = 1.0, 2.0 and 3.0. The fourth has no slot left and keeps its
    // own bias and edge.
    let max = |from: &str, to: &str, weight: f64| edge(from, to, weight, None);
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "c-1", 1.0, None),
            neuron("constant", "c-2", 2.0, None),
            neuron("constant", "c-3", 3.0, None),
            neuron("constant", "c-4", 4.0, None),
            neuron("hidden", "max-0", 0.0, Some("MAXIMUM")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            max("input-0", "max-0", 1.0),
            max("c-1", "max-0", 1.0),
            max("c-2", "max-0", 1.0),
            max("c-3", "max-0", 1.0),
            max("c-4", "max-0", 1.0),
            max("max-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.removed_neurons, 3);
    assert_eq!(merged.removed_synapses, 0);
    assert_eq!(merged.rewired_synapses, 3);

    for (slot, expected) in [(0, 1.0), (1, 2.0), (2, 3.0)] {
        let uuid = CANONICAL_CONSTANT_UUIDS[slot];
        let created = merged
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == uuid)
            .unwrap_or_else(|| panic!("{uuid} is created"));
        assert_eq!(created.bias, CANONICAL_CONSTANT_BIAS);
        assert!((weight_of(&merged.creature, uuid, "max-0") - expected).abs() <= 1e-12);
    }

    let surplus = merged
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "c-4")
        .expect("the surplus constant survives");
    assert_eq!(surplus.bias, 4.0);
    assert!((weight_of(&merged.creature, "c-4", "max-0") - 1.0).abs() <= 1e-12);
}

// ---------------------------------------------------------------------------
// The IF condition selector guard: a group whose f32 contribution the merged
// edge would change is left alone.
// ---------------------------------------------------------------------------

/// An `IF` consumer `if-0` whose condition selector is fed by two constants,
/// `const-a` (bias 0.1) and `const-b` (bias 0.3). The positive and negative arms
/// read the input, so the only constant-sourced edges are the two conditions.
/// The condition sum is `weight_a * 0.1 + (-1.0) * 0.3` over the constants.
fn if_condition_pair(weight_a: f64) -> CreatureExport {
    let condition = |from: &str, weight: f64| edge(from, "if-0", weight, Some("condition"));
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "const-a", 0.1, None),
            neuron("constant", "const-b", 0.3, None),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            condition("const-a", weight_a),
            condition("const-b", -1.0),
            edge("input-0", "if-0", 1.0, Some("positive")),
            edge("input-0", "if-0", 2.0, Some("negative")),
            edge("if-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_condition_sum_that_rounds_to_zero_in_f32_is_left_unmerged() {
    // In f64, 3.0 * 0.1 - 1.0 * 0.3 = 5.55e-17, which is positive. In f32 the
    // two products round to 0.3f32 and -0.3f32, which cancel to exactly 0, so the
    // forward pass takes the negative branch. A single merged edge of 5.55e-17
    // would read positive, so the pair must not merge.
    let input = if_condition_pair(3.0);
    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.removed_neurons, 0);
    assert_eq!(merged.removed_synapses, 0);
    assert_eq!(merged.creature, input);
}

#[test]
fn a_condition_sum_that_is_clearly_non_zero_merges_into_one_condition_edge() {
    // Control for the test above: with weight 4.0 the condition sum is
    // 4.0 * 0.1 - 0.3 = 0.1, clearly positive in both f64 and f32 (f32 gives
    // about 0.1 to within one ulp). The branch is the same as the merged edge's,
    // so the two condition edges merge onto constant-0 at the combined weight 0.1.
    let input = if_condition_pair(4.0);
    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.rewired_synapses, 1);
    assert_eq!(merged.removed_neurons, 2);
    let conditions: Vec<_> = merged
        .creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == "if-0" && s.synapse_type.as_deref() == Some("condition"))
        .collect();
    assert_eq!(conditions.len(), 1, "one merged condition edge");
    assert_eq!(conditions[0].from_uuid, "constant-0");
    assert!((conditions[0].weight - 0.1).abs() <= 1e-12);
}

// ---------------------------------------------------------------------------
// The guard covers every summed group, not only `IF` conditions: a group that
// feeds an `IF` condition one hop downstream must not turn a zero term non-zero.
// ---------------------------------------------------------------------------

/// `if-1`'s positive arm is fed by `const-a` (bias 0.1) and `const-b` (bias 0.3)
/// at weights `weight_a` and `-1.0`; `if-1` in turn is the condition of `if-0`.
///
/// With `weight_a = 3.0` the f32 forward pass sums the positive arm to
/// `0.3f32 - 0.3f32 = 0`, so `if-0`'s selector is 0 and it takes its negative
/// arm: `output = 0.1 + 2.0 * x`, which is 1.1 at `x = 0.5`. An f64 merge would
/// give `3.0 * 0.1 - 0.3 = 5.55e-17`, a positive selector, and the positive arm
/// `0.1 + x = 0.6`.
fn if_feeding_if_condition(weight_a: f64) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "const-a", 0.1, None),
            neuron("constant", "const-b", 0.3, None),
            neuron("hidden", "if-1", 0.0, Some("IF")),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("input-0", "if-1", 1.0, Some("condition")),
            edge("const-a", "if-1", weight_a, Some("positive")),
            edge("const-b", "if-1", -1.0, Some("positive")),
            edge("input-0", "if-1", 1.0, Some("negative")),
            edge("if-1", "if-0", 1.0, Some("condition")),
            edge("input-0", "if-0", 1.0, Some("positive")),
            edge("input-0", "if-0", 2.0, Some("negative")),
            edge("if-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

fn first_output(creature: &CreatureExport, x: f32) -> f32 {
    outputs(creature, &[x])[0]
}

#[test]
fn an_if_arm_that_sums_to_zero_in_f32_is_left_unmerged() {
    let input = if_feeding_if_condition(3.0);
    assert!(
        (first_output(&input, 0.5) - 1.1).abs() <= OUTPUT_TOL,
        "the oracle takes if-0's negative arm"
    );

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
    assert!((first_output(&merged.creature, 0.5) - 1.1).abs() <= OUTPUT_TOL);
}

#[test]
fn an_if_arm_with_a_clearly_non_zero_sum_still_merges() {
    // Control: 4.0 * 0.1 - 0.3 = 0.1, positive in f64 and f32, so the two arm
    // edges merge onto constant-0 at weight 0.1 and the output is unchanged.
    let input = if_feeding_if_condition(4.0);
    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.rewired_synapses, 1);
    assert!((weight_of(&merged.creature, "constant-0", "if-1") - 0.1).abs() <= 1e-12);
    for x in [0.5_f32, 2.0] {
        assert!(
            (first_output(&merged.creature, x) - first_output(&input, x)).abs() <= OUTPUT_TOL,
            "output at {x}"
        );
    }
}

#[test]
fn an_additive_group_that_sums_to_zero_in_f32_is_left_unmerged() {
    // Typed same-role edges into an IDENTITY hidden that feeds an IF condition:
    // the same 0 vs 5.55e-17 split, one hop downstream of the merged group.
    let mut input = if_feeding_if_condition(3.0);
    input.neurons[2] = neuron("hidden", "if-1", 0.0, Some("IDENTITY"));
    input.synapses = vec![
        edge("const-a", "if-1", 3.0, Some("positive")),
        edge("const-b", "if-1", -1.0, Some("positive")),
        edge("if-1", "if-0", 1.0, Some("condition")),
        edge("input-0", "if-0", 1.0, Some("positive")),
        edge("input-0", "if-0", 2.0, Some("negative")),
        edge("if-0", "output-0", 1.0, None),
    ];
    assert!((first_output(&input, 0.5) - 1.1).abs() <= OUTPUT_TOL);

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

// ---------------------------------------------------------------------------
// The guard judges the value the forward pass forms at the consumer, not the
// merged group alone: an `IF` arm adds the `IF`'s own bias, an additive consumer
// sums every role group and its bias together, and an infinite term is refused.
// ---------------------------------------------------------------------------

/// `if_feeding_if_condition` with the arm's bias cancelling it exactly.
///
/// `const-a` (bias 0.1, weight 1.0) and `const-b` (bias 0.1, weight 1.3) feed
/// `if-1`'s positive arm. In `f32` that arm is `0.1 + f32(0.1 * 1.3) =
/// 0.22999998927`, and `if-1`'s bias is that value negated, so the arm plus bias
/// is exactly `0` and `if-0` takes its negative arm: `0.1 + 2.0 * x`, which is
/// 1.1 at `x = 0.5` and 4.1 at `x = 2.0`. The `f64` merged weight
/// `0.1 * 1.0 + 0.1 * 1.3 = 0.23000000000000004` reads back as `0.23000000417`
/// in `f32`: the same sign as the group's own sum, but plus the bias it is
/// `1.49e-8`, `if-0` takes its positive arm, and the output becomes 0.6 / 2.1.
fn if_arm_cancelled_by_the_consumer_bias() -> CreatureExport {
    let mut creature = if_feeding_if_condition(1.0);
    creature.neurons = vec![
        neuron("constant", "const-a", 0.1, None),
        neuron("constant", "const-b", 0.1, None),
        neuron("hidden", "if-1", -0.229_999_989_271_163_94, Some("IF")),
        neuron("hidden", "if-0", 0.1, Some("IF")),
        neuron("output", "output-0", 0.0, Some("IDENTITY")),
    ];
    creature.synapses[2] = edge("const-b", "if-1", 1.3, Some("positive"));
    creature
}

#[test]
fn an_if_arm_that_cancels_against_the_if_bias_in_f32_is_left_unmerged() {
    let input = if_arm_cancelled_by_the_consumer_bias();
    for (x, expected) in [(0.5_f32, 1.1_f32), (2.0, 4.1)] {
        assert!(
            (first_output(&input, x) - expected).abs() <= OUTPUT_TOL,
            "the oracle takes if-0's negative arm at {x}"
        );
    }

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

#[test]
fn an_if_arm_whose_bias_leaves_a_clearly_non_zero_value_still_merges() {
    // Control: the same two constants with a bias of 0 leave the arm at 0.23,
    // positive before and after the merge, so the pair merges.
    let mut input = if_arm_cancelled_by_the_consumer_bias();
    input.neurons[2] = neuron("hidden", "if-1", 0.0, Some("IF"));

    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert_eq!(merged.rewired_synapses, 1);
    assert!((weight_of(&merged.creature, "constant-0", "if-1") - 0.23).abs() <= 1e-9);
    for x in [0.5_f32, 2.0] {
        assert!(
            (first_output(&merged.creature, x) - first_output(&input, x)).abs() <= OUTPUT_TOL,
            "output at {x}"
        );
    }
}

#[test]
fn an_additive_group_that_cancels_against_the_consumer_bias_in_f32_is_left_unmerged() {
    // The same cancellation through an IDENTITY hidden: its typed same-role edges
    // plus its own bias are exactly 0 in f32, so the IF downstream takes its
    // negative arm. The merged weight is positive and so is the group's own sum,
    // but with the bias the hidden would read 1.49e-8.
    let mut input = if_arm_cancelled_by_the_consumer_bias();
    input.neurons[2] = neuron(
        "hidden",
        "if-1",
        -0.229_999_989_271_163_94,
        Some("IDENTITY"),
    );
    input.synapses = vec![
        edge("const-a", "if-1", 1.0, Some("positive")),
        edge("const-b", "if-1", 1.3, Some("positive")),
        edge("if-1", "if-0", 1.0, Some("condition")),
        edge("input-0", "if-0", 1.0, Some("positive")),
        edge("input-0", "if-0", 2.0, Some("negative")),
        edge("if-0", "output-0", 1.0, None),
    ];
    for (x, expected) in [(0.5_f32, 1.1_f32), (2.0, 4.1)] {
        assert!((first_output(&input, x) - expected).abs() <= OUTPUT_TOL);
    }

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

/// An IDENTITY hidden `h` (bias -0.5) fed by two constants, feeding `if-0`'s
/// condition. The forward pass starts the sum at the bias:
/// `(-0.5 + f32(0.1 * 2.3)) + f32(0.3 * 0.9) = +2.98e-8`, so `if-0` takes its
/// positive arm (`1.0 * x + 0.1`: 0.6 at `x = 0.5`, 2.1 at `x = 2.0`). Summed
/// bias-last, `(0.23000000417 + 0.27000001073) - 0.5` is exactly `0`, and the
/// `f64` merged weight `0.5` gives exactly `0` with the bias: the negative arm.
fn additive_sum_that_depends_on_the_bias_first_order() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "const-a", 0.1, None),
            neuron("constant", "const-b", 0.3, None),
            neuron("hidden", "h", -0.5, Some("IDENTITY")),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("const-a", "h", 2.3, Some("positive")),
            edge("const-b", "h", 0.9, Some("positive")),
            edge("h", "if-0", 1.0, Some("condition")),
            edge("input-0", "if-0", 1.0, Some("positive")),
            edge("input-0", "if-0", 2.0, Some("negative")),
            edge("if-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn an_additive_sum_is_judged_with_the_bias_first_as_the_forward_pass_forms_it() {
    let input = additive_sum_that_depends_on_the_bias_first_order();
    for (x, expected) in [(0.5_f32, 0.6_f32), (2.0, 2.1)] {
        assert!(
            (first_output(&input, x) - expected).abs() <= OUTPUT_TOL,
            "the oracle takes if-0's positive arm at {x}"
        );
    }

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

#[test]
fn an_additive_sum_that_a_vector_kernel_could_order_either_way_is_left_unmerged() {
    // `h` reads four inbound synapses, so the forward pass runs a vector kernel
    // whose order differs by target. Its bias -0.22999980 leaves the constants'
    // sum at about +1.9e-7 (+2.0e-7 once merged): positive in any one order, but
    // inside the f32 error bound of the terms (about 3e-7), so no order is proved
    // to agree and the group is left alone. The two zero-bias constants only
    // lift the synapse count to four.
    let mut input = additive_sum_that_depends_on_the_bias_first_order();
    input.neurons[0] = neuron("constant", "const-a", 0.1, None);
    input.neurons[1] = neuron("constant", "const-b", 0.1, None);
    input.neurons[2] = neuron("hidden", "h", -0.229_999_8, Some("IDENTITY"));
    input
        .neurons
        .insert(0, neuron("constant", "const-y", 0.0, None));
    input
        .neurons
        .insert(0, neuron("constant", "const-z", 0.0, None));
    input.synapses[0] = edge("const-a", "h", 1.0, Some("positive"));
    input.synapses[1] = edge("const-b", "h", 1.3, Some("positive"));
    input
        .synapses
        .insert(2, edge("const-y", "h", 1.0, Some("positive")));
    input
        .synapses
        .insert(3, edge("const-z", "h", 1.0, Some("positive")));

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

#[test]
fn an_additive_sum_a_vector_kernel_cannot_flip_still_merges() {
    // Control: the same four-synapse shape with bias 0 leaves a sum of 0.23,
    // positive in every order, so the group merges.
    let mut input = additive_sum_that_depends_on_the_bias_first_order();
    input.neurons[0] = neuron("constant", "const-a", 0.1, None);
    input.neurons[1] = neuron("constant", "const-b", 0.1, None);
    input.neurons[2] = neuron("hidden", "h", 0.0, Some("IDENTITY"));
    input
        .neurons
        .insert(0, neuron("constant", "const-y", 0.0, None));
    input
        .neurons
        .insert(0, neuron("constant", "const-z", 0.0, None));
    input.synapses[0] = edge("const-a", "h", 1.0, Some("positive"));
    input.synapses[1] = edge("const-b", "h", 1.3, Some("positive"));
    input
        .synapses
        .insert(2, edge("const-y", "h", 1.0, Some("positive")));
    input
        .synapses
        .insert(3, edge("const-z", "h", 1.0, Some("positive")));

    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert!((weight_of(&merged.creature, "constant-0", "h") - 0.23).abs() <= 1e-9);
}

#[test]
fn an_additive_sum_that_overflows_f32_in_the_forward_pass_order_is_left_unmerged() {
    // bias 1e38, then +1.7e19 * 1.7e19 = 2.89e38 overflows f32 to +inf, which
    // the forward pass clamps, while the f64 view of the group stays finite.
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "c1", 1.7e19, None),
            neuron("constant", "c2", -1.7e19, None),
            neuron("hidden", "h", 1e38, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("c1", "h", 1.7e19, Some("positive")),
            edge("c2", "h", 1.7e19, Some("positive")),
            edge("h", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

#[test]
fn an_if_arm_that_overflows_f32_but_not_f64_is_left_unmerged() {
    // c1: 2e19 * 2e19 overflows f32 to +inf, which the forward pass clamps to
    // f32::MAX, while the f64 combined weight 2e19*2e19 - 1e19*2e19 = 2e38 is
    // finite and would read back as 2e38. The group is not finite in f32, so it
    // is refused.
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "c1", 2e19, None),
            neuron("constant", "c2", -1e19, None),
            neuron("hidden", "if-1", 0.0, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("input-0", "if-1", 1.0, Some("condition")),
            edge("c1", "if-1", 2e19, Some("positive")),
            edge("c2", "if-1", 2e19, Some("positive")),
            edge("if-1", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };

    let merged = merge_redundant_constants(&input);

    assert!(!merged.changed());
    assert_eq!(merged.creature, input);
}

// ---------------------------------------------------------------------------
// An existing canonical constant is reused only when it emits 1.
// ---------------------------------------------------------------------------

/// `c1` (bias 0.5) feeds the `MAXIMUM` `m` next to the input, and the creature
/// already holds `constant-0` with the given bias, feeding the output directly.
/// No canonical constant feeds `m`, so slot 0 is free for it, but reusing
/// `constant-0` moves the rewired weight onto a neuron that emits `bias`, not 1.
fn maximum_beside_an_existing_canonical_constant(canonical_bias: f64) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("constant", "constant-0", canonical_bias, None),
            neuron("constant", "c1", 0.5, None),
            neuron("hidden", "m", 0.0, Some("MAXIMUM")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            edge("c1", "m", 1.0, None),
            edge("input-0", "m", 1.0, None),
            edge("m", "output-0", 1.0, None),
            edge("constant-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn an_existing_canonical_constant_that_does_not_emit_one_is_not_reused() {
    // m = max(0.5, x) and the output adds constant-0's 2.0: 2.5 at x = 0 and
    // 2.75 at x = 0.75. Re-pointing c1 at constant-0 with weight 0.5 would make
    // m read 2.0 * 0.5 = 1.0 and move the outputs to 3.0 and 3.0.
    let input = maximum_beside_an_existing_canonical_constant(2.0);
    assert!((first_output(&input, 0.0) - 2.5).abs() <= 1e-6);
    assert!((first_output(&input, 0.75) - 2.75).abs() <= 1e-6);

    let merged = merge_redundant_constants(&input);

    // c1 takes the next free slot instead of the occupied constant-0, so every
    // output is unchanged and constant-0 keeps its own bias.
    assert!((first_output(&merged.creature, 0.0) - 2.5).abs() <= 1e-6);
    assert!((first_output(&merged.creature, 0.75) - 2.75).abs() <= 1e-6);
    let kept = merged
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "constant-0")
        .expect("constant-0 is kept");
    assert_eq!(kept.bias, 2.0);
    assert!(
        !merged
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "constant-0" && s.to_uuid == "m"),
        "nothing is re-pointed at a canonical constant that does not emit 1"
    );
}

#[test]
fn an_existing_canonical_constant_that_emits_one_is_still_reused() {
    // The allowed control: the same shape with constant-0 at bias 1 reuses it,
    // so c1's 0.5 moves onto constant-0 -> m and the outputs hold (2.5 at
    // x = 0 would be 1.0 + 0.5 here, with constant-0 emitting 1).
    let input = maximum_beside_an_existing_canonical_constant(1.0);
    let before = (first_output(&input, 0.0), first_output(&input, 0.75));
    assert!((before.0 - 1.5).abs() <= 1e-6);
    assert!((before.1 - 1.75).abs() <= 1e-6);

    let merged = merge_redundant_constants(&input);

    assert!(merged.changed());
    assert!((weight_of(&merged.creature, "constant-0", "m") - 0.5).abs() <= 1e-12);
    assert!((first_output(&merged.creature, 0.0) - before.0).abs() <= 1e-6);
    assert!((first_output(&merged.creature, 0.75) - before.1).abs() <= 1e-6);
}
