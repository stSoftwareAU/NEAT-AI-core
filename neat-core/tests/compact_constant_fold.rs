//! Exact constant folding (Issue #777), graded against the frozen captures.
//!
//! A disconnected constant is not this pass's to remove: it has no outbound
//! edge, and [`cleanup_creature`](neat_core::cleanup_creature) already owns
//! that cascade. A typed edge into an IF is left in place.

use neat_core::{CreatureExport, NeuronExport, SynapseExport, compile_creature, fold_constants};
use serde::Deserialize;

#[derive(Deserialize)]
struct Capture {
    name: String,
    before: CreatureExport,
    after: Option<CreatureExport>,
    probes: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
    #[serde(rename = "activationTolerance")]
    activation_tolerance: f32,
}

fn captures() -> Vec<Capture> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn case(name: &str) -> Capture {
    captures()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("missing capture {name}"))
}

fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|neuron| neuron.uuid == uuid)
        .unwrap_or_else(|| panic!("missing {uuid}"))
        .bias
}

fn assert_outputs(creature: &CreatureExport, case: &Capture) {
    let mut network = compile_creature(creature).unwrap();
    for (probe, expected) in case.probes.iter().zip(&case.outputs) {
        let actual = network.activate(probe, creature.output);
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= case.activation_tolerance,
                "{}: {actual} != {expected}",
                case.name
            );
        }
    }
}

#[test]
fn a_constant_chain_folds_into_the_output_bias() {
    let case = case("constant_transitive_fold");
    let folded = fold_constants(&case.before);
    assert_eq!(folded.removed_neurons, 2);
    assert_eq!(folded.creature.neurons.len(), 1);
    assert_eq!(folded.creature.neurons[0].uuid, "output-0");
    assert_eq!(folded.creature.synapses.len(), 1);
    assert_eq!(folded.creature.synapses[0].weight, 0.6);
    // logistic(0.2 + 0.5 * 0.5) * 0.5 + 0.1, at the forward pass's f32 squash.
    let expected = case.after.as_ref().expect("the capture folded the chain");
    assert!((bias_of(&folded.creature, "output-0") - expected.neurons[0].bias).abs() < 1e-6);
    assert_outputs(&folded.creature, &case);
}

#[test]
fn a_varying_input_keeps_the_hidden_neuron_and_absorbs_the_constant() {
    let case = case("constant_with_varying_input");
    let folded = fold_constants(&case.before);
    assert_eq!(folded.removed_neurons, 1);
    assert!(
        folded
            .creature
            .neurons
            .iter()
            .any(|neuron| neuron.uuid == "hidden-h")
    );
    assert!(
        !folded
            .creature
            .neurons
            .iter()
            .any(|neuron| neuron.uuid == "const-c")
    );
    // 0.2 + 0.5 * 0.4 = 0.4
    assert_eq!(bias_of(&folded.creature, "hidden-h"), 0.4);
    assert_eq!(bias_of(&folded.creature, "output-0"), 0.1);
    assert_eq!(folded.creature.synapses.len(), 2);
    assert_outputs(&folded.creature, &case);
}

#[test]
fn a_constant_into_a_varying_hard_tanh_adds_its_product_to_the_bias() {
    let case = case("constant_fold_full");
    let folded = fold_constants(&case.before);
    assert_eq!(folded.removed_neurons, 1);
    let hidden = "533d8616-037c-4278-b95c-3a2a1ce15ee6";
    // 0.2 + 0.5 * 0.5 = 0.45
    assert_eq!(bias_of(&folded.creature, hidden), 0.45);
    assert!(
        !folded
            .creature
            .neurons
            .iter()
            .any(|neuron| neuron.neuron_type == "constant")
    );
    assert_outputs(&folded.creature, &case);
}

#[test]
fn a_typed_edge_into_an_if_stays_and_the_plain_edge_folds() {
    let case = case("constant_fold_partial_if");
    let folded = fold_constants(&case.before);
    assert_eq!(
        folded.removed_neurons, 0,
        "the typed IF edge still reads it"
    );
    // 0.1 + 0.4 * 0.5, which is the f64 value the frozen capture stores.
    assert_eq!(bias_of(&folded.creature, "nonif-consumer"), 0.1 + 0.4 * 0.5);
    assert_eq!(bias_of(&folded.creature, "neuron-132866057"), 0.5);
    let positive = folded
        .creature
        .synapses
        .iter()
        .find(|synapse| synapse.synapse_type.as_deref() == Some("positive"))
        .expect("the IF role stays");
    assert_eq!(positive.weight, 0.3);
    assert_eq!(positive.from_uuid, "neuron-132866057");
}

#[test]
fn a_disconnected_constant_is_left_for_cleanup() {
    let case = case("constant_disconnected");
    let folded = fold_constants(&case.before);
    assert!(!folded.changed());
    assert!(
        folded
            .creature
            .neurons
            .iter()
            .any(|neuron| neuron.uuid == "unused-const")
    );
    assert_eq!(folded.creature, case.before);
}

#[test]
fn an_output_keeps_one_inbound_when_the_constant_is_its_only_source() {
    let mut original = case("constant_disconnected").before;
    original.neurons.insert(
        0,
        neat_core::NeuronExport {
            id: None,
            neuron_type: "constant".to_string(),
            uuid: "only-source".to_string(),
            bias: 0.5,
            squash: None,
            tags: None,
            frozen: None,
        },
    );
    original.synapses = vec![neat_core::SynapseExport {
        from_uuid: "only-source".to_string(),
        to_uuid: "output-0".to_string(),
        weight: 2.0,
        synapse_type: None,
        frozen: None,
    }];
    let folded = fold_constants(&original);
    assert!(!folded.changed());
    assert_eq!(folded.creature.synapses.len(), 1);
    assert_eq!(bias_of(&folded.creature, "output-0"), 0.0);
}

// ---------------------------------------------------------------------------
// Folds into a neuron that feeds an IF condition (Issue #814).
// ---------------------------------------------------------------------------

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

fn creature_with(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

/// The output of `creature` at the single input `x`, read through the forward pass.
fn outputs_at(creature: &CreatureExport, x: f32) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(&[x], creature.output)[0]
}

fn assert_output_at(creature: &CreatureExport, x: f32, expected: f32) {
    let actual = outputs_at(creature, x);
    assert!(
        (actual - expected).abs() <= 1e-6,
        "output at {x}: {actual} != {expected}"
    );
}

/// The issue's creature. Its selector is `hidden-h` - `const-c`, which is exactly
/// zero in f32, so the forward pass takes the negative branch, `2x + 0.1`. An
/// f64 fold of `const-a` into `hidden-h` (bias 0.35 -> 0.36) moves the selector
/// off zero and flips the branch.
fn issue_creature() -> CreatureExport {
    creature_with(
        vec![
            neuron("constant", "const-a", 0.1, None),
            neuron("constant", "const-c", 0.35999999, None),
            neuron("hidden", "hidden-h", 0.35, Some("IDENTITY")),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "hidden-h", 0.1, None),
            synapse("hidden-h", "if-0", 1.0, Some("condition")),
            synapse("const-c", "if-0", -1.0, Some("condition")),
            synapse("input-0", "if-0", 1.0, Some("positive")),
            synapse("input-0", "if-0", 2.0, Some("negative")),
            synapse("if-0", "output-0", 1.0, None),
        ],
    )
}

/// `issue_creature` with every value exact in f32, so the selector is exactly
/// zero both ways: `hidden-h` (0.75) - `const-c` (0.75) = 0.
fn exact_if_creature() -> CreatureExport {
    creature_with(
        vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("constant", "const-c", 0.75, None),
            neuron("hidden", "hidden-h", 0.5, Some("IDENTITY")),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "hidden-h", 0.5, None),
            synapse("hidden-h", "if-0", 1.0, Some("condition")),
            synapse("const-c", "if-0", -1.0, Some("condition")),
            synapse("input-0", "if-0", 1.0, Some("positive")),
            synapse("input-0", "if-0", 2.0, Some("negative")),
            synapse("if-0", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn a_fold_that_moves_an_if_selector_off_zero_in_f32_is_refused() {
    let input = issue_creature();
    assert_output_at(&input, 0.5, 1.1);
    assert_output_at(&input, 2.0, 4.1);

    let folded = fold_constants(&input);
    assert!(!folded.changed());
    assert_eq!(folded.creature, input);
    assert_output_at(&folded.creature, 0.5, 1.1);
    assert_output_at(&folded.creature, 2.0, 4.1);
}

#[test]
fn an_exact_fold_into_a_neuron_feeding_an_if_condition_still_folds() {
    let input = exact_if_creature();
    let folded = fold_constants(&input);
    assert_eq!(folded.removed_neurons, 1);
    // 0.5 + 0.5 * 0.5 = 0.75, exact in f32 as well as f64.
    assert_eq!(bias_of(&folded.creature, "hidden-h"), 0.75);
    assert_output_at(&folded.creature, 0.5, 1.1);
    assert_output_at(&folded.creature, 2.0, 4.1);
}

#[test]
fn a_partly_varying_consumer_that_feeds_an_if_condition_is_not_folded_into() {
    // A consumer whose value depends on the inputs cannot be proved exact, so it
    // is refused when it reaches an IF condition.
    let mut input = exact_if_creature();
    input
        .synapses
        .push(synapse("input-0", "hidden-h", 1.0, None));
    let folded = fold_constants(&input);
    assert!(!folded.changed());
    assert_eq!(folded.creature, input);
}

#[test]
fn a_partly_varying_consumer_that_feeds_only_an_if_arm_still_folds() {
    let input = creature_with(
        vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("hidden", "hidden-h", 0.5, Some("IDENTITY")),
            neuron("hidden", "if-0", 0.1, Some("IF")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "hidden-h", 0.5, None),
            synapse("input-0", "hidden-h", 1.0, None),
            synapse("input-0", "if-0", 1.0, Some("condition")),
            synapse("hidden-h", "if-0", 1.0, Some("positive")),
            synapse("input-0", "if-0", 2.0, Some("negative")),
            synapse("if-0", "output-0", 1.0, None),
        ],
    );
    let folded = fold_constants(&input);
    assert_eq!(folded.removed_neurons, 1);
    assert_eq!(bias_of(&folded.creature, "hidden-h"), 0.75);
    for x in [0.5_f32, -1.0] {
        assert_output_at(&folded.creature, x, outputs_at(&input, x));
    }
}

#[test]
fn a_fold_two_neurons_upstream_of_an_if_condition_keeps_the_branch() {
    // `hidden-h` now feeds the condition through `hidden-g`, not directly.
    let mut input = issue_creature();
    // Listed between `hidden-h` and `if-0`, so every edge stays forwards.
    input
        .neurons
        .insert(3, neuron("hidden", "hidden-g", 0.0, Some("IDENTITY")));
    input
        .synapses
        .retain(|s| !(s.from_uuid == "hidden-h" && s.to_uuid == "if-0"));
    input
        .synapses
        .push(synapse("hidden-h", "hidden-g", 1.0, None));
    input
        .synapses
        .push(synapse("hidden-g", "if-0", 1.0, Some("condition")));

    assert_output_at(&input, 0.5, 1.1);
    assert_output_at(&input, 2.0, 4.1);

    // The fold of `const-a` into `hidden-h` (bias `0.35 + 0.01` in f64 compiles to
    // `0.36000001`, an ulp above the forward value) is still refused, because
    // `hidden-h` reaches the condition through `hidden-g`. If it were folded, the
    // selector would turn positive and the outputs asserted below would move.
    // Folding `hidden-h`'s forward value into `hidden-g` is bit-identical, so it
    // is allowed.
    let folded = fold_constants(&input);
    assert!(folded.changed());
    assert_output_at(&folded.creature, 0.5, 1.1);
    assert_output_at(&folded.creature, 2.0, 4.1);
}

/// Outputs for successive records `xs`. With `reset`, `reset_state` runs before each
/// record, so no tick's value carries into the next.
fn run_records(creature: &CreatureExport, xs: &[f32], reset: bool) -> Vec<f32> {
    let mut network = compile_creature(creature).unwrap();
    xs.iter()
        .map(|&x| {
            if reset {
                network.reset_state();
            }
            network.activate(&[x], creature.output)[0]
        })
        .collect()
}

fn assert_series(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (got, want) in actual.iter().zip(expected) {
        assert!(
            (got - want).abs() <= 1e-6,
            "{label}: {got} != {want} (all: {actual:?} vs {expected:?})"
        );
    }
}

/// Issue #815: `h2 -> h1` is a back edge (`h2` is listed after `h1`), so `h1` reads
/// `h2` one tick late. `h2` is the constant 0.5 from the second record on.
fn back_edge_chain() -> CreatureExport {
    creature_with(
        vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("hidden", "h1", 0.0, Some("IDENTITY")),
            neuron("hidden", "h2", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "h2", 1.0, None),
            synapse("h2", "h1", 1.0, None),
            synapse("h1", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn a_fold_through_a_back_edge_keeps_the_one_tick_delay() {
    let input = back_edge_chain();
    let xs = [0.25_f32, 0.25, 0.25];
    // h1 reads h2 one tick late: 0 on the first record, then 0.5.
    let stateful = [0.25, 0.75, 0.75];
    // After a reset the delayed value is 0 again, every record.
    let fresh = [0.25, 0.25, 0.25];
    assert_series(
        &run_records(&input, &xs, false),
        &stateful,
        "original stateful",
    );
    assert_series(&run_records(&input, &xs, true), &fresh, "original reset");

    let folded = fold_constants(&input).creature;
    assert_series(
        &run_records(&folded, &xs, false),
        &stateful,
        "folded stateful",
    );
    assert_series(&run_records(&folded, &xs, true), &fresh, "folded reset");
    assert_series(
        &run_records(&folded, &xs[..1], false),
        &fresh[..1],
        "folded fresh",
    );
}

#[test]
fn a_constant_listed_after_its_consumer_is_not_folded_into_it() {
    // `const-b -> h1` is itself a back edge: `h1` reads the constant one tick late.
    let input = creature_with(
        vec![
            neuron("hidden", "h1", 0.0, Some("IDENTITY")),
            neuron("constant", "const-b", 0.5, None),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-b", "h1", 1.0, None),
            synapse("h1", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    let xs = [0.25_f32, 0.25, 0.25];
    let stateful = [0.25, 0.75, 0.75];
    let fresh = [0.25, 0.25, 0.25];
    assert_series(
        &run_records(&input, &xs, false),
        &stateful,
        "original stateful",
    );
    assert_series(&run_records(&input, &xs, true), &fresh, "original reset");

    let folded = fold_constants(&input).creature;
    assert_series(
        &run_records(&folded, &xs, false),
        &stateful,
        "folded stateful",
    );
    assert_series(&run_records(&folded, &xs, true), &fresh, "folded reset");
}

#[test]
fn the_same_chain_with_forward_edges_still_folds() {
    // `h2` is now listed before `h1`, so every edge points forwards.
    let input = creature_with(
        vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("hidden", "h2", 0.0, Some("IDENTITY")),
            neuron("hidden", "h1", 0.0, Some("IDENTITY")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "h2", 1.0, None),
            synapse("h2", "h1", 1.0, None),
            synapse("h1", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    let folded = fold_constants(&input);
    assert!(folded.changed());
    assert!(
        !folded
            .creature
            .neurons
            .iter()
            .any(|n| n.uuid == "h1" || n.uuid == "h2")
    );
    assert_eq!(bias_of(&folded.creature, "output-0"), 0.5);
    let xs = [0.25_f32, 0.25];
    // 0.25 + 0.5 on every record, stateful or not.
    assert_series(&run_records(&input, &xs, false), &[0.75, 0.75], "original");
    assert_series(
        &run_records(&folded.creature, &xs, false),
        &[0.75, 0.75],
        "folded",
    );
    assert_series(
        &run_records(&folded.creature, &xs, true),
        &[0.75, 0.75],
        "folded reset",
    );
}

// ---------------------------------------------------------------------------
// Folds upstream of a threshold squash (Issue #820).
// ---------------------------------------------------------------------------

/// The issue's chain: `h = 0.1 * 1.0 + 0.1 * 1.3` feeds `s`, whose bias
/// `-0.22999998927116394` is `-f32(h)`, so the forward pass sees a pre-activation
/// of exactly 0 and `STEP` answers 0. An f64 sum of the same terms lands an ulp
/// away from that and flips the step.
fn step_chain(s_squash: &str) -> CreatureExport {
    creature_with(
        vec![
            neuron("constant", "const-a", 0.1, None),
            neuron("constant", "const-b", 0.1, None),
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("hidden", "s", -0.22999998927116394, Some(s_squash)),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "h", 1.0, None),
            synapse("const-b", "h", 1.3, None),
            synapse("h", "s", 1.0, None),
            synapse("s", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    )
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-6,
        "{what}: {actual} != {expected}"
    );
}

#[test]
fn a_constant_chain_into_a_step_neuron_keeps_the_step_closed() {
    let input = step_chain("STEP");
    assert_close(outputs_at(&input, 0.5), 0.5, "original at 0.5");
    let folded = fold_constants(&input);
    for x in [0.5_f32, -0.3] {
        assert_close(outputs_at(&folded.creature, x), x, "folded");
    }
}

#[test]
fn a_constant_chain_into_a_bipolar_neuron_keeps_it_negative() {
    let input = step_chain("BIPOLAR");
    assert_close(outputs_at(&input, 0.5), -0.5, "original at 0.5");
    let folded = fold_constants(&input);
    for x in [0.5_f32, -0.3] {
        assert_close(outputs_at(&folded.creature, x), x - 1.0, "folded");
    }
}

#[test]
fn a_step_neuron_fed_by_an_exact_constant_chain_folds_away() {
    // h = 0.5 * 1.0 + 0.25 * 2.0 = 1.0 exactly, so s sees 1.0 - 0.5 > 0 and
    // answers 1: every term is exact in f32, so the guard has nothing to refuse.
    let input = creature_with(
        vec![
            neuron("constant", "const-a", 0.5, None),
            neuron("constant", "const-b", 0.25, None),
            neuron("hidden", "h", 0.0, Some("IDENTITY")),
            neuron("hidden", "s", -0.5, Some("STEP")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("const-a", "h", 1.0, None),
            synapse("const-b", "h", 2.0, None),
            synapse("h", "s", 1.0, None),
            synapse("s", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    let folded = fold_constants(&input);
    assert!(folded.changed());
    assert!(
        !folded
            .creature
            .neurons
            .iter()
            .any(|n| n.uuid == "h" || n.uuid == "s")
    );
    for x in [0.5_f32, -0.3] {
        assert_close(outputs_at(&folded.creature, x), x + 1.0, "folded");
    }
}

#[test]
fn a_fold_into_a_step_neuron_that_reads_an_input_is_refused() {
    let build = |squash: &str| {
        creature_with(
            vec![
                neuron("constant", "const-c", 0.5, None),
                neuron("hidden", "s", -0.25, Some(squash)),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("const-c", "s", 1.0, None),
                synapse("input-0", "s", 1.0, None),
                synapse("s", "output-0", 1.0, None),
            ],
        )
    };
    let has_edge = |creature: &CreatureExport| {
        creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "const-c" && s.to_uuid == "s")
    };
    let step = fold_constants(&build("STEP"));
    assert!(has_edge(&step.creature));

    let identity = fold_constants(&build("IDENTITY"));
    assert!(identity.changed());
    assert!(!has_edge(&identity.creature));
}

/// Issue #834: the forward pass sums in f32, so `f32(0.3) + f32(-0.1) * 3` is
/// exactly 0 and `StdInverse` answers +1e10; an f64 fold (`0.3 + 3 * -0.1 =
/// -5.55e-17`) would land below zero and answer -1e10.
#[test]
fn a_constant_into_a_std_inverse_neuron_keeps_it_on_the_positive_side_of_zero() {
    let input = creature_with(
        vec![
            neuron("constant", "c", -0.1, None),
            neuron("hidden", "h", 0.3, Some("StdInverse")),
            neuron("output", "output-0", 0.0, Some("IDENTITY")),
        ],
        vec![
            synapse("c", "h", 3.0, None),
            synapse("h", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    assert_eq!(outputs_at(&input, 0.0), 1e10_f32);
    let folded = fold_constants(&input);
    assert_eq!(outputs_at(&folded.creature, 0.0), 1e10_f32);
    assert_eq!(
        outputs_at(&folded.creature, 1.0),
        outputs_at(&input, 1.0),
        "folded output at 1.0"
    );
}

#[test]
fn a_fold_into_every_discontinuous_squash_neuron_that_reads_an_input_is_refused() {
    // The IDENTITY control (the fold does happen) lives in the STEP test above.
    for squash in ["StdInverse", "Exponential", "LogSigmoid", "TAN"] {
        let input = creature_with(
            vec![
                neuron("constant", "const-c", 0.5, None),
                neuron("hidden", "s", -0.25, Some(squash)),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("const-c", "s", 1.0, None),
                synapse("input-0", "s", 1.0, None),
                synapse("s", "output-0", 1.0, None),
            ],
        );
        let folded = fold_constants(&input);
        assert!(
            folded
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "const-c" && s.to_uuid == "s"),
            "{squash}: the const-c -> s edge must survive"
        );
    }
}
