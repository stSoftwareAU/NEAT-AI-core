//! The canonical compaction entry point (Issue #779), graded against the frozen
//! TypeScript captures in `tests/golden/compact_legacy.json`.
//!
//! The oracles are independent of the composed pipeline: outputs are compared
//! with the TypeScript-recorded probe outputs, and structure with the
//! TypeScript-recorded `after` creature. Nothing here re-runs a primitive as
//! its own expectation.

use std::collections::BTreeMap;

use neat_core::creature::{MemeticExport, parse_synapse_type};
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, AggressivePruneError, COMPACT_SOURCE_REVISION, CleanupError,
    CompactError, CompactMode, CompactOptions, CompactOutcome, CompactReport, CompactRule,
    CompactStep, CreatureError, CreatureExport, NeuronExport, ParallelBridgeMergeError,
    SynapseExport, SynapseKey, SynapseType, TraceDependentPass, cleanup_creature, compact_creature,
    compact_creature_until, compile_creature, fold_constants, merge_redundant_constants,
    parse_creature_json, prune_zero_weight_synapses,
};
use serde::Deserialize;

/// Tolerance for the structural bias and weight comparison.
///
/// Derivation: `fold_constants` evaluates the squash at f32, the way the forward
/// pass reads it, while the TypeScript captures are f64. The observed gap is
/// about 2.0e-8 on `constant_transitive_fold`. `1e-6` absorbs that precision
/// gap and stays about four orders of magnitude below the O(1e-3) or larger
/// structural slip this comparison exists to catch. `compact_constant_fold.rs`
/// grades the same capture at the same `1e-6`.
const STRUCTURE_TOL: f64 = 1e-6;

#[derive(Deserialize)]
struct Capture {
    name: String,
    before: CreatureExport,
    after: Option<CreatureExport>,
    #[serde(rename = "feedbackLoop")]
    feedback_loop: bool,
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

fn safe_options(feedback_loop: bool) -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop,
    }
}

fn compact(creature: &CreatureExport, options: &CompactOptions) -> CompactReport {
    compact_creature(creature, options).expect("the capture is a valid creature")
}

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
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

fn key(from: &str, to: &str, role: SynapseType) -> SynapseKey {
    SynapseKey {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        role,
    }
}

/// Sorted neuron UUIDs, so two creatures compare regardless of neuron order.
fn sorted_uuids(creature: &CreatureExport) -> Vec<String> {
    let mut uuids: Vec<String> = creature.neurons.iter().map(|n| n.uuid.clone()).collect();
    uuids.sort();
    uuids
}

fn bias_by_uuid(creature: &CreatureExport) -> BTreeMap<String, f64> {
    creature
        .neurons
        .iter()
        .map(|n| (n.uuid.clone(), n.bias))
        .collect()
}

/// Synapse rows as `(from, to, role, weight)`, sorted for a multiset compare.
fn synapse_rows(creature: &CreatureExport) -> Vec<(String, String, SynapseType, f64)> {
    let mut rows: Vec<_> = creature
        .synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                parse_synapse_type(s.synapse_type.as_deref()),
                s.weight,
            )
        })
        .collect();
    rows.sort_by(|a, b| {
        (&a.0, &a.1, a.2 as u8)
            .cmp(&(&b.0, &b.1, b.2 as u8))
            .then(a.3.total_cmp(&b.3))
    });
    rows
}

/// Whether `actual` has the same neurons, biases and synapses as `expected`,
/// within [`STRUCTURE_TOL`].
fn same_structure(actual: &CreatureExport, expected: &CreatureExport) -> bool {
    if sorted_uuids(actual) != sorted_uuids(expected) {
        return false;
    }
    let (bias_a, bias_e) = (bias_by_uuid(actual), bias_by_uuid(expected));
    let biases_match = bias_a
        .iter()
        .all(|(uuid, bias)| (bias - bias_e[uuid]).abs() <= STRUCTURE_TOL);

    let (rows_a, rows_e) = (synapse_rows(actual), synapse_rows(expected));
    let synapses_match = rows_a.len() == rows_e.len()
        && rows_a.iter().zip(&rows_e).all(|(a, e)| {
            a.0 == e.0 && a.1 == e.1 && a.2 == e.2 && (a.3 - e.3).abs() <= STRUCTURE_TOL
        });
    biases_match && synapses_match
}

fn matches_typescript(report: &CompactReport, case: &Capture) -> bool {
    match (&case.after, report.outcome) {
        (None, CompactOutcome::NoOp) => true,
        (Some(after), CompactOutcome::Changed) => same_structure(&report.creature, after),
        _ => false,
    }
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

// ---------------------------------------------------------------------------
// Behaviour against the TypeScript captures.
// ---------------------------------------------------------------------------

#[test]
fn every_capture_answers_the_probes_the_typescript_recorded() {
    for case in captures() {
        let report = compact(&case.before, &safe_options(case.feedback_loop));
        assert_outputs(&report.creature, &case);
    }
}

/// Captures whose structure differs from the TypeScript `after`, each with the
/// stated exact reason. These are not unported rules. The Rust pass applies one
/// more exact rewrite than TypeScript does, and the probe outputs still match, so
/// the divergence is pinned here rather than hidden.
const KNOWN_DIVERGENCES: &[(&str, &str)] = &[(
    "constant_merge_surplus",
    "the Rust Cleanup step removes the surplus constant `const-d` (0.9 * 0.25 = 0.225 \
     into a MAXIMUM), which the TypeScript `after` keeps. `constant-2` contributes 2.4 \
     to the same MAXIMUM, which always exceeds 0.225, so the removal is exact. The \
     ConstantMerge step alone matches the TypeScript `after`.",
)];

#[test]
fn structure_matches_typescript_except_for_the_known_divergences() {
    let all = captures();
    let mismatches: Vec<&str> = all
        .iter()
        .filter_map(|case| {
            let report = compact(&case.before, &safe_options(case.feedback_loop));
            (!matches_typescript(&report, case)).then_some(case.name.as_str())
        })
        .collect();
    let expected: Vec<&str> = KNOWN_DIVERGENCES.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        mismatches, expected,
        "captures whose structure differs from the TypeScript `after`, other than the known divergences"
    );
}

#[test]
fn constant_merge_surplus_diverges_only_through_the_cleanup_removal() {
    let case = case("constant_merge_surplus");
    let after = case
        .after
        .as_ref()
        .expect("the capture carries its TypeScript after");

    let merged = merge_redundant_constants(&case.before);
    assert!(
        same_structure(&merged.creature, after),
        "the ConstantMerge pass alone matches the TypeScript after"
    );

    let report = compact(&case.before, &safe_options(case.feedback_loop));
    assert!(
        report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantMerge),
        "the safe pass runs ConstantMerge"
    );
    let cleanup = report
        .steps
        .iter()
        .find(|step| step.rule == CompactRule::Cleanup)
        .expect("the safe pass runs Cleanup, which removes the surplus constant");
    assert_eq!(cleanup.removed_neurons, vec!["const-d".to_string()]);
}

#[test]
fn a_second_safe_pass_over_a_changed_result_is_a_no_op() {
    for case in captures() {
        let options = safe_options(case.feedback_loop);
        let first = compact(&case.before, &options);
        if first.outcome == CompactOutcome::Changed {
            let second = compact(&first.creature, &options);
            assert_eq!(second.outcome, CompactOutcome::NoOp, "{}", case.name);
            assert_eq!(second.creature, first.creature, "{}", case.name);
        }
    }
}

#[test]
fn two_calls_on_the_same_input_give_identical_reports() {
    for case in captures() {
        let options = safe_options(case.feedback_loop);
        assert_eq!(
            compact(&case.before, &options),
            compact(&case.before, &options),
            "{}",
            case.name
        );
    }
}

// ---------------------------------------------------------------------------
// Memetic record, steps, provenance and counts.
// ---------------------------------------------------------------------------

fn with_memetic(mut creature: CreatureExport) -> CreatureExport {
    creature.memetic = Some(MemeticExport {
        biases: BTreeMap::from([("hidden-0".to_string(), 0.5)]),
        ..Default::default()
    });
    creature
}

#[test]
fn a_changed_result_drops_the_memetic_record() {
    let case = case("complement_bypass");
    let input = with_memetic(case.before);
    let report = compact(&input, &safe_options(true));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.creature.memetic, None);
}

#[test]
fn a_no_op_returns_the_input_with_its_memetic_record_intact() {
    let case = case("nonlinear_noop");
    let input = with_memetic(case.before);
    let report = compact(&input, &safe_options(true));
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.steps.is_empty());
    assert_eq!(report.creature, input);
    assert!(report.creature.memetic.is_some());
}

#[test]
fn old_neurons_counts_the_hidden_neurons_of_the_input() {
    // complement_bypass lists two neurons, hidden-0 and output-0. One is an
    // output, so 2 - 1 = 1 neuron is old.
    let case = case("complement_bypass");
    let report = compact(&case.before, &safe_options(true));
    assert_eq!(report.old_neurons, 1);
}

#[test]
fn the_complement_step_removes_the_neuron_typescript_removed() {
    let case = case("complement_bypass");
    let after = case.after.as_ref().expect("the capture bypassed a neuron");
    let report = compact(&case.before, &safe_options(true));

    let typescript_removed: Vec<String> = sorted_uuids(&case.before)
        .into_iter()
        .filter(|uuid| !sorted_uuids(after).contains(uuid))
        .collect();
    assert_eq!(typescript_removed, vec!["hidden-0".to_string()]);

    let first = report
        .steps
        .first()
        .expect("a complement step was recorded");
    assert_eq!(first.rule, CompactRule::ComplementBypass);
    assert_eq!(first.removed_neurons, typescript_removed);
    assert_eq!(first.synapses_before, case.before.synapses.len());
    assert_eq!(first.synapses_after, after.synapses.len());
    assert_eq!(first.rescaled_neurons, 0);
}

/// `if-0` is an `IF` whose only condition input is `const-c` (value `1.0`, edge
/// weight `0.5`, so the selector is `0.5 > 0`). Its positive branch is `input-0`
/// with weight `1.0`, its negative branch is `input-0` with weight `2.0`.
fn constant_condition_if() -> CreatureExport {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: "const-c".to_string(),
                bias: 1.0,
                squash: None,
                frozen: None,
            },
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("const-c", "if-0", 0.5, "condition"),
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
fn a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant() {
    let input = constant_condition_if();
    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);

    let rules: Vec<CompactRule> = report.steps.iter().map(|step| step.rule).collect();
    // Issue #894: the fixed-point second pass folds the identity chain the
    // collapse exposed — the single-pass parity pin gains one deliberate step.
    assert_eq!(
        rules,
        vec![
            CompactRule::ConstantIfCollapse,
            CompactRule::Cleanup,
            CompactRule::IdentityChainFold
        ]
    );

    // The collapse drops the condition edge and the untaken negative edge: 4 -> 2.
    let collapse = &report.steps[0];
    assert_eq!(collapse.synapses_before, 4);
    assert_eq!(collapse.synapses_after, 2);
    assert!(collapse.removed_neurons.is_empty());

    // Cleanup then removes the constant the collapse stranded.
    assert_eq!(report.steps[1].removed_neurons, vec!["const-c".to_string()]);
    // Issue #894: the fixed-point second pass folds the identity chain the
    // collapse exposed, so the collapsed neuron no longer survives.
    assert_eq!(sorted_uuids(&report.creature), vec!["output-0".to_string()]);
    assert_eq!(report.creature.memetic, None);
}

/// `c-pos` (bias 0.5) feeds the positive role at weight 0.6 and `c-neg` (bias 2.0)
/// the negative role at weight 0.3, into an `IF` whose condition is a live input,
/// so the collapse cannot fire. The fold leaves typed edges alone, so the merge is
/// the rule that rewires both constants.
fn constants_feeding_an_if_roles() -> CreatureExport {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("c-pos", 0.5),
            constant("c-neg", 2.0),
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("input-0", "if-0", 1.0, "condition"),
            typed("c-pos", "if-0", 0.6, "positive"),
            typed("c-neg", "if-0", 0.3, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn two_constants_feeding_an_if_roles_merge_into_canonical_slots_in_safe_mode() {
    let input = constants_feeding_an_if_roles();
    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);

    let merge = report
        .steps
        .iter()
        .find(|step| step.rule == CompactRule::ConstantMerge)
        .expect("a constant merge step is recorded");
    let mut removed = merge.removed_neurons.clone();
    removed.sort();
    assert_eq!(removed, vec!["c-neg".to_string(), "c-pos".to_string()]);

    let uuids = sorted_uuids(&report.creature);
    assert!(uuids.contains(&"constant-0".to_string()));
    assert!(uuids.contains(&"constant-1".to_string()));
    assert!(!uuids.contains(&"c-pos".to_string()));
    assert!(!uuids.contains(&"c-neg".to_string()));
}

/// Condition edges `const-a` (bias 0.1) x 3.0 and `const-b` (bias 0.3) x -1.0.
/// In f64 the selector is `5.55e-17 > 0`; in f32 `0.1f32 * 3.0` rounds to the
/// same float as `0.3f32`, so the forward pass sees exactly `0` and takes the
/// negative branch: output = `2.0 * x + 0.1`, which is `1.1` at `x = 0.5`.
#[test]
fn a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode() {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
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
    };
    let at = |creature: &CreatureExport| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[0.5], creature.output)[0]
    };
    assert!(
        (at(&input) - 1.1).abs() <= 1e-6,
        "the oracle takes the negative branch"
    );

    let report = compact(&input, &safe_options(false));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantIfCollapse),
        "the collapse must not fire when the two widths disagree"
    );
    assert!((at(&report.creature) - 1.1).abs() <= 1e-6);
}

#[test]
fn an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode() {
    // `if-1`'s positive arm sums 3.0 * 0.1 - 1.0 * 0.3 to exactly 0 in f32, so
    // `if-0`'s selector is 0 and it takes the negative arm: 0.1 + 2.0 * x. At
    // x = 0.5 that is 1.1, at x = 2.0 it is 4.1. Merging the two arm edges in f64
    // would leave 5.55e-17, a positive selector, and give 0.6 and 2.1.
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.1),
            constant("const-b", 0.3),
            neuron("hidden", "if-1", 0.0, "IF"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("input-0", "if-1", 1.0, "condition"),
            typed("const-a", "if-1", 3.0, "positive"),
            typed("const-b", "if-1", -1.0, "positive"),
            typed("input-0", "if-1", 1.0, "negative"),
            typed("if-1", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport, x: f32| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[x], creature.output)[0]
    };
    assert!((at(&input, 0.5) - 1.1).abs() <= 1e-6);
    assert!((at(&input, 2.0) - 4.1).abs() <= 1e-6);

    let report = compact(&input, &safe_options(false));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantMerge),
        "the arm group must not merge"
    );
    assert!((at(&report.creature, 0.5) - 1.1).abs() <= 1e-6);
    assert!((at(&report.creature, 2.0) - 4.1).abs() <= 1e-6);
}

#[test]
fn an_if_arm_that_cancels_against_the_if_bias_in_f32_keeps_the_original_output_in_safe_mode() {
    // `if-1`'s positive arm is 0.1f32 + f32(0.1 * 1.3) = 0.22999998927 and its
    // bias is the same value negated, so the arm plus bias is exactly 0 in f32.
    // `if-0`'s selector is then 0 and it takes the negative arm: 1.1 at x = 0.5,
    // 4.1 at x = 2.0. The f64 merged weight reads back as 0.23000000417, whose
    // sum with the bias is 1.49e-8: a positive selector, giving 0.6 and 2.1.
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.1),
            constant("const-b", 0.1),
            neuron("hidden", "if-1", -0.229_999_989_271_163_94, "IF"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("input-0", "if-1", 1.0, "condition"),
            typed("const-a", "if-1", 1.0, "positive"),
            typed("const-b", "if-1", 1.3, "positive"),
            typed("input-0", "if-1", 1.0, "negative"),
            typed("if-1", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport, x: f32| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[x], creature.output)[0]
    };
    assert!((at(&input, 0.5) - 1.1).abs() <= 1e-6);
    assert!((at(&input, 2.0) - 4.1).abs() <= 1e-6);

    let report = compact(&input, &safe_options(false));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantMerge),
        "the arm group must not merge"
    );
    assert!((at(&report.creature, 0.5) - 1.1).abs() <= 1e-6);
    assert!((at(&report.creature, 2.0) - 4.1).abs() <= 1e-6);
}

#[test]
fn an_existing_canonical_constant_that_does_not_emit_one_keeps_the_output_in_safe_mode() {
    // `constant-0` already exists with bias 2.0 and feeds the MAXIMUM `m2`, which
    // `fold_constants` cannot absorb; `c1` (bias 0.5) feeds the MAXIMUM `m`.
    // Re-pointing c1 at constant-0 with weight 0.5 would make `m` read
    // 2.0 * 0.5 = 1.0, and the outputs (m + m2) would move from 2.5 at x = 0 and
    // 2.75 at x = 0.75 to 3.0 at both. Nothing here is an IF, so the exactness
    // probe does not run and only the merge itself can keep the outputs.
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("constant-0", 2.0),
            constant("c1", 0.5),
            neuron("hidden", "m", 0.0, "MAXIMUM"),
            neuron("hidden", "m2", 0.0, "MAXIMUM"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("c1", "m", 1.0),
            edge("input-0", "m", 1.0),
            edge("m", "output-0", 1.0),
            edge("constant-0", "m2", 1.0),
            edge("input-0", "m2", 1.0),
            edge("m2", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport, x: f32| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[x], creature.output)[0]
    };
    assert!((at(&input, 0.0) - 2.5).abs() <= 1e-6);
    assert!((at(&input, 0.75) - 2.75).abs() <= 1e-6);

    let report = compact(&input, &safe_options(false));

    assert!((at(&report.creature, 0.0) - 2.5).abs() <= 1e-6);
    assert!((at(&report.creature, 0.75) - 2.75).abs() <= 1e-6);
}

#[test]
fn an_additive_sum_formed_bias_first_keeps_the_original_output_in_safe_mode() {
    // `h` is (-0.5 + f32(0.1 * 2.3)) + f32(0.3 * 0.9) = +2.98e-8 in the forward
    // pass, which starts its sum at the bias, so `if-0` takes its positive arm:
    // 0.6 at x = 0.5 and 2.1 at x = 2.0. The merged weight 0.5 would give an
    // exact 0 with the bias, and the negative arm (1.1 / 4.1).
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("const-a", 0.1),
            constant("const-b", 0.3),
            neuron("hidden", "h", -0.5, "IDENTITY"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("const-a", "h", 2.3, "positive"),
            typed("const-b", "h", 0.9, "positive"),
            typed("h", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport, x: f32| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[x], creature.output)[0]
    };
    assert!((at(&input, 0.5) - 0.6).abs() <= 1e-6);
    assert!((at(&input, 2.0) - 2.1).abs() <= 1e-6);

    let report = compact(&input, &safe_options(false));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantMerge),
        "the additive group must not merge"
    );
    assert!((at(&report.creature, 0.5) - 0.6).abs() <= 1e-6);
    assert!((at(&report.creature, 2.0) - 2.1).abs() <= 1e-6);
}

#[test]
fn a_hidden_source_that_rounds_the_selector_to_zero_keeps_the_original_output_in_safe_mode() {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    // `hidden-h` is effectively constant: the f64 route reads 0.36000001430511475
    // for it, the forward pass 0.35999998450279236, so against `const-c`
    // (0.35999999) x -1.0 the forward selector is exactly 0 (negative branch)
    // while a selector built from the f64 route's value is positive.
    let input = CreatureExport {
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
            // Typed, so the later constant fold leaves `hidden-h`'s bias alone and
            // the output is decided by the collapse step under test.
            typed("const-a", "hidden-h", 0.1, "positive"),
            typed("hidden-h", "if-0", 1.0, "condition"),
            typed("const-c", "if-0", -1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[0.5], creature.output)[0]
    };
    // Negative branch: 2.0 * 0.5 + 0.1.
    assert!(
        (at(&input) - 1.1).abs() <= 1e-6,
        "the oracle takes the negative branch"
    );

    let report = compact(&input, &safe_options(false));
    // Issue #820: the hidden source is read from the forward pass, so the collapse
    // to the negative branch is exact; the output must not move either way.
    assert!((at(&report.creature) - 1.1).abs() <= 1e-6);
}

#[test]
fn an_untyped_constant_feeding_an_if_condition_source_keeps_the_original_output_in_safe_mode() {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str, bias: f64| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    };
    // `const-a` -> `hidden-h` is untyped, so the f64 constant fold may move its
    // product into `hidden-h`'s bias. The selector `hidden-h` - `const-c` is exactly
    // zero in f32 today, and a fold that changes `hidden-h` by one f32 ulp flips it.
    let input = CreatureExport {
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
    };
    let at = |creature: &CreatureExport, x: f32| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[x], creature.output)[0]
    };
    // Negative branch: 2.0 * x + 0.1.
    assert!(
        (at(&input, 0.5) - 1.1).abs() <= 1e-6,
        "the oracle takes the negative branch at 0.5"
    );
    assert!(
        (at(&input, 2.0) - 4.1).abs() <= 1e-6,
        "the oracle takes the negative branch at 2.0"
    );

    let report = compact(&input, &safe_options(false));
    assert!((at(&report.creature, 0.5) - 1.1).abs() <= 1e-6);
    assert!((at(&report.creature, 2.0) - 4.1).abs() <= 1e-6);
}

#[test]
fn a_condition_source_listed_after_the_if_keeps_the_original_output_in_safe_mode() {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    // `hidden-h` is listed after `if-0`, so the condition edge is a back edge: a
    // fresh network reads the slot as 0 and takes the negative branch, although
    // `hidden-h` settles at 0.5. Typed edges keep the later constant fold away.
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: "const-a".to_string(),
                bias: 0.5,
                squash: None,
                frozen: None,
            },
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("hidden", "hidden-h", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("const-a", "hidden-h", 1.0, "positive"),
            typed("hidden-h", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let at = |creature: &CreatureExport| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[0.5], creature.output)[0]
    };
    // Negative branch: 2.0 * 0.5 + 0.1.
    assert!(
        (at(&input) - 1.1).abs() <= 1e-6,
        "the oracle takes the negative branch"
    );

    let report = compact(&input, &safe_options(false));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::ConstantIfCollapse),
        "the collapse must not fire when the condition is read through a back edge"
    );
    assert!((at(&report.creature) - 1.1).abs() <= 1e-6);
}

fn constant_fed_hidden_behind_a_back_edge() -> CreatureExport {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    // Issue #815: `hidden-h` is listed after `if-0`, so the condition edge is a
    // back edge read one tick late (0 on a fresh network). `const-a -> hidden-h`
    // is untyped, so folding it turns `hidden-h` into a constant listed ahead of
    // `if-0`, which would deliver 0.5 in the same tick and flip the branch.
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: "const-a".to_string(),
                bias: 0.5,
                squash: None,
                frozen: None,
            },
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

/// Fresh-network output at 0.5 must be 1.1, and three successive stateful
/// activations must match the original tick for tick.
fn assert_same_as_the_back_edge_original(result: &CreatureExport) {
    let input = constant_fed_hidden_behind_a_back_edge();
    let fresh = |creature: &CreatureExport| {
        compile_creature(creature)
            .expect("the creature compiles")
            .activate(&[0.5], creature.output)[0]
    };
    // Negative branch on a fresh network: 2.0 * 0.5 + 0.1.
    assert!(
        (fresh(&input) - 1.1).abs() <= 1e-6,
        "the oracle takes the negative branch"
    );
    assert!((fresh(result) - 1.1).abs() <= 1e-6);

    let mut original = compile_creature(&input).expect("the original compiles");
    let mut after = compile_creature(result).expect("the result compiles");
    for x in [0.5_f32, -1.0, 2.0] {
        let want = original.activate(&[x], 1)[0];
        let got = after.activate(&[x], 1)[0];
        assert!(
            (want - got).abs() <= 1e-6,
            "record {x}: original {want}, result {got}"
        );
    }
}

#[test]
fn a_constant_fed_hidden_read_through_a_back_edge_keeps_the_original_output() {
    let input = constant_fed_hidden_behind_a_back_edge();
    let report = compact(&input, &safe_options(false));
    assert_same_as_the_back_edge_original(&report.creature);
}

#[test]
fn fold_constants_then_cleanup_keeps_a_back_edge_hidden_output() {
    let input = constant_fed_hidden_behind_a_back_edge();
    let folded = fold_constants(&input);
    let cleaned = cleanup_creature(&folded.creature).expect("cleanup of the folded creature");
    assert_same_as_the_back_edge_original(&cleaned.creature);
}

#[test]
fn a_back_edge_hidden_keeps_its_last_inbound_edge_through_the_fold() {
    // Folding `const-a -> hidden-h` would leave `hidden-h` with no inward edge,
    // which cleanup could only repair with a zero-weight edge that the next safe
    // pass folds away again. The fold keeps the edge instead, as it does for an
    // output's last inbound.
    let input = constant_fed_hidden_behind_a_back_edge();
    let folded = fold_constants(&input);
    assert!(
        folded
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "const-a" && s.to_uuid == "hidden-h" && s.weight == 1.0)
    );
}

#[test]
fn safe_compaction_of_a_back_edge_hidden_settles_in_one_pass() {
    let input = constant_fed_hidden_behind_a_back_edge();
    let first = compact(&input, &safe_options(false));
    assert_same_as_the_back_edge_original(&first.creature);
    // Nothing to compact: a second pass must report NoOp and change nothing,
    // so a trained creature's memetic record is not dropped for no change.
    let second = compact(&first.creature, &safe_options(false));
    assert!(
        second.outcome == CompactOutcome::NoOp,
        "a second safe pass must be a no-op, got {:?}",
        second.outcome
    );
    assert_eq!(second.creature, first.creature);
}

#[test]
fn a_zero_weight_inbound_of_a_back_edge_hidden_is_kept_by_the_prune() {
    // `hidden-h` has only a zero-weight untyped inbound and is read late. The
    // prune keeps it, as it does an output's last inbound, so cleanup has no
    // neuron left with nothing to sum.
    let mut input = constant_fed_hidden_behind_a_back_edge();
    input.synapses[0].weight = 0.0;
    let pruned = prune_zero_weight_synapses(&input);
    assert_eq!(pruned.removed_zero_synapses, 0);
    assert_eq!(pruned.creature, input);
}

#[test]
fn a_no_op_records_no_steps() {
    let case = case("nonlinear_noop");
    let report = compact(&case.before, &safe_options(true));
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.steps, Vec::<CompactStep>::new());
}

#[test]
fn provenance_names_this_crate_and_the_frozen_typescript_revision() {
    let case = case("complement_bypass");
    let report = compact(&case.before, &safe_options(true));
    assert_eq!(report.provenance.crate_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(
        report.provenance.source_revision,
        "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab"
    );
    assert_eq!(report.provenance.source_revision, COMPACT_SOURCE_REVISION);
    assert_eq!(report.provenance.mode, "safe");
}

#[test]
fn each_rule_has_its_camel_case_wire_name() {
    assert_eq!(CompactRule::ComplementBypass.name(), "complementBypass");
    assert_eq!(CompactRule::ConstantIfCollapse.name(), "constantIfCollapse");
    assert_eq!(CompactRule::ConstantMerge.name(), "constantMerge");
    assert_eq!(CompactRule::ConstantFold.name(), "constantFold");
    assert_eq!(CompactRule::IdentityChainFold.name(), "identityChainFold");
    assert_eq!(
        CompactRule::BackwardSynapseRemoval.name(),
        "backwardSynapseRemoval"
    );
    assert_eq!(
        CompactRule::ParallelBridgeMerge.name(),
        "parallelBridgeMerge"
    );
    assert_eq!(
        CompactRule::SimplifyLargeWeights.name(),
        "simplifyLargeWeights"
    );
    assert_eq!(CompactRule::ZeroWeightPrune.name(), "zeroWeightPrune");
    assert_eq!(CompactRule::AggressivePrune.name(), "aggressivePrune");
    assert_eq!(CompactRule::Cleanup.name(), "cleanup");
}

// ---------------------------------------------------------------------------
// Identity-chain fold and backward-synapse removal (Issue #779).
// ---------------------------------------------------------------------------

/// The `before` creature of a frozen legacy behaviour capture.
fn behaviour_input(name: &str) -> CreatureExport {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy_behaviour.json"
    );
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = cases
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("missing behaviour capture {name}"));
    parse_creature_json(&case["before"].to_string()).unwrap()
}

/// The `input` creature of the frozen `backward_repair` helper capture.
fn backward_repair_input() -> CreatureExport {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy_helpers.json"
    );
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = cases
        .iter()
        .find(|case| case["name"] == "backward_repair")
        .expect("the helper capture exists");
    parse_creature_json(&case["input"].to_string()).unwrap()
}

fn step_names(report: &CompactReport) -> Vec<&'static str> {
    report.steps.iter().map(|step| step.rule.name()).collect()
}

fn row(synapse: &SynapseExport) -> (&str, &str, f64) {
    (&synapse.from_uuid, &synapse.to_uuid, synapse.weight)
}

#[test]
fn the_identity_chain_capture_folds_through_safe_compaction() {
    let input = behaviour_input("identity_chain");
    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    // The fold is the only rewrite: id-a is fed by an input (not listed), so no second
    // fold applies, and nothing else in the pipeline touches the folded creature.
    assert_eq!(step_names(&report), vec!["identityChainFold"]);
    assert_eq!(report.steps[0].removed_neurons, vec!["id-b".to_string()]);
    assert_eq!(report.steps[0].synapses_before, 3);
    assert_eq!(report.steps[0].synapses_after, 2);

    // The TypeScript candidate: id-b gone, 2 * 0.5 = 1 from id-a to the output.
    let uuids: Vec<&str> = report
        .creature
        .neurons
        .iter()
        .map(|n| n.uuid.as_str())
        .collect();
    assert_eq!(uuids, vec!["id-a", "output-0"]);
    let rows: Vec<_> = report.creature.synapses.iter().map(row).collect();
    assert_eq!(
        rows,
        vec![("input-0", "id-a", 1.5), ("id-a", "output-0", 1.0)]
    );
    assert_eq!(report.creature.neurons[1].bias, 0.25);

    // x = 0.5: before 0.25 + 0.5 * (2 * 1.5 * 0.5) = 1.0; after 0.25 + 1 * 1.5 * 0.5 = 1.0.
    let mut before = compile_creature(&input).unwrap();
    let mut after = compile_creature(&report.creature).unwrap();
    assert_eq!(before.activate(&[0.5], 1), vec![1.0]);
    assert_eq!(after.activate(&[0.5], 1), vec![1.0]);
}

#[test]
fn safe_compaction_does_not_fold_a_relay_into_a_step_consumer() {
    // The fold would move the STEP output at x = 0 from 0 to 1 (a one-ulp bias shift).
    let build = |output_squash: &str| CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.1, "IDENTITY"),
            neuron("output", "output-0", -0.3, output_squash),
        ],
        synapses: vec![
            edge("input-0", "a", 1.0),
            edge("a", "b", 2.0),
            edge("b", "output-0", 3.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let step = build("STEP");
    let report = compact(&step, &safe_options(false));
    assert!(
        !step_names(&report).contains(&"identityChainFold"),
        "{:?}",
        step_names(&report)
    );
    let mut before = compile_creature(&step).unwrap();
    let mut after = compile_creature(&report.creature).unwrap();
    assert_eq!(before.activate(&[0.0], 1), vec![0.0]);
    assert_eq!(after.activate(&[0.0], 1), vec![0.0]);

    // Control: an IDENTITY consumer still folds.
    let control = compact(&build("IDENTITY"), &safe_options(false));
    assert!(step_names(&control).contains(&"identityChainFold"));
}

#[test]
fn safe_compaction_does_not_fold_a_relay_into_a_std_inverse_consumer() {
    // At x = 0 the f32 sum is f32(0.3) + f32(f32(-0.1) * 3) = 0, so STD_INVERSE
    // answers +1e10; the folded f64 bias 0.3 + 3 * -0.1 = -5.55e-17 would answer -1e10.
    let build = |output_squash: &str| CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", -0.1, "IDENTITY"),
            neuron("output", "output-0", 0.3, output_squash),
        ],
        synapses: vec![
            edge("input-0", "a", 1.0),
            edge("a", "b", 2.0),
            edge("b", "output-0", 3.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let inverse = build("StdInverse");
    let report = compact(&inverse, &safe_options(false));
    assert!(
        !step_names(&report).contains(&"identityChainFold"),
        "{:?}",
        step_names(&report)
    );
    let mut before = compile_creature(&inverse).unwrap();
    let mut after = compile_creature(&report.creature).unwrap();
    assert_eq!(before.activate(&[0.0], 1), vec![1e10]);
    assert_eq!(after.activate(&[0.0], 1), vec![1e10]);

    // Control: an IDENTITY consumer still folds.
    let control = compact(&build("IDENTITY"), &safe_options(false));
    assert!(step_names(&control).contains(&"identityChainFold"));
}

#[test]
fn safe_compaction_keeps_a_std_inverse_neuron_fed_by_a_constant_at_its_jump() {
    // At x = 0 the f32 pre-activation is f32(0.3) + f32(-0.1) * 3 = 0, so
    // STD_INVERSE answers +1e10; an f64 fold into the bias gives -5.55e-17 and -1e10.
    let creature = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: "c".to_string(),
                bias: -0.1,
                squash: None,
                frozen: None,
            },
            neuron("hidden", "h", 0.3, "StdInverse"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("c", "h", 3.0),
            edge("h", "output-0", 1.0),
            edge("input-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    };
    let report = compact(&creature, &safe_options(false));
    let mut before = compile_creature(&creature).unwrap();
    let mut after = compile_creature(&report.creature).unwrap();
    assert_eq!(before.activate(&[0.0], 1), vec![1e10]);
    assert_eq!(after.activate(&[0.0], 1), vec![1e10]);
}

#[test]
fn the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop() {
    let input = backward_repair_input();
    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    // Issue #894: removing the back edge exposes an identity chain, which the
    // fixed-point second pass folds — a deliberate post-migration step.
    assert_eq!(
        step_names(&report),
        vec!["backwardSynapseRemoval", "identityChainFold"]
    );
    assert_eq!(report.steps[0].synapses_before, 4);
    assert_eq!(report.steps[0].synapses_after, 3);
    let rows: Vec<_> = report.creature.synapses.iter().map(row).collect();
    // Issue #894: the identity chain fold of the second pass spliced hidden-0
    // away, folding its 0.5 weight into hidden-1's inbound edge.
    assert_eq!(
        rows,
        vec![("input-0", "hidden-1", 0.5), ("hidden-1", "output-0", 1.0),]
    );
    assert!(
        !rows.contains(&("hidden-1", "hidden-0", 0.25)),
        "the back edge hidden-1 -> hidden-0 is gone"
    );
}

#[test]
fn the_backward_repair_capture_keeps_its_back_edge_in_a_feedback_loop() {
    let input = backward_repair_input();
    let report = compact(&input, &safe_options(true));
    assert!(
        !step_names(&report).contains(&"backwardSynapseRemoval"),
        "feedback_loop keeps the removal from running"
    );
    assert!(
        report
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "hidden-1" && s.to_uuid == "hidden-0"),
        "the back edge survives"
    );
}

// ---------------------------------------------------------------------------
// Aggressive mode.
// ---------------------------------------------------------------------------

fn aggressive(weight_threshold: f64, frozen: Vec<SynapseKey>) -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold,
            frozen_synapses: frozen,
        },
        feedback_loop: true,
    }
}

/// `nonlinear_noop` with one tiny untyped edge from `input-0` to `output-0`.
/// Nothing in the safe pass changes this creature.
fn noop_with_tiny_edge() -> CreatureExport {
    let mut creature = case("nonlinear_noop").before;
    creature.synapses.push(edge("input-0", "output-0", 1e-6));
    creature
}

/// `noop_with_tiny_edge` plus a hidden neuron that feeds nothing. The safe pass
/// removes it, so the safe result changes and the tiny edge survives it.
fn changed_with_tiny_edge() -> CreatureExport {
    let mut creature = noop_with_tiny_edge();
    creature
        .neurons
        .push(neuron("hidden", "hidden-dead", 0.0, "TANH"));
    creature.synapses.push(edge("input-0", "hidden-dead", 0.5));
    creature
}

fn has_tiny_edge(creature: &CreatureExport) -> bool {
    creature
        .synapses
        .iter()
        .any(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0" && s.weight == 1e-6)
}

#[test]
fn aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op() {
    // Issue #895: the speculative prune no longer waits for a safe change.
    let input = noop_with_tiny_edge();
    let safe = compact(&input, &safe_options(true));
    assert_eq!(safe.outcome, CompactOutcome::NoOp, "precondition");
    assert!(has_tiny_edge(&input), "precondition");

    let report = compact(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]),
    );
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!(
        report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::AggressivePrune),
        "an aggressive step is recorded"
    );
    assert!(!has_tiny_edge(&report.creature));
    assert_eq!(report.provenance.mode, "aggressive");
}

#[test]
fn aggressive_is_a_no_op_when_neither_safe_nor_the_prune_change_anything() {
    let input = case("nonlinear_noop").before;
    let safe = compact(&input, &safe_options(true));
    assert_eq!(safe.outcome, CompactOutcome::NoOp, "precondition");

    let report = compact(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]),
    );
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.steps.is_empty());
    assert_eq!(report.creature, input);
}

#[test]
fn aggressive_removes_the_tiny_edge_that_safe_keeps() {
    let input = changed_with_tiny_edge();

    let safe = compact(&input, &safe_options(true));
    assert_eq!(safe.outcome, CompactOutcome::Changed, "precondition");
    assert!(has_tiny_edge(&safe.creature), "safe keeps the tiny edge");

    let report = compact(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]),
    );
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!(
        report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::AggressivePrune),
        "an aggressive step is recorded"
    );
    assert!(!has_tiny_edge(&report.creature));
    assert_eq!(report.provenance.mode, "aggressive");
}

#[test]
fn a_frozen_synapse_key_keeps_the_tiny_edge() {
    let input = changed_with_tiny_edge();
    let frozen = vec![key("input-0", "output-0", SynapseType::Standard)];
    let report = compact(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, frozen),
    );

    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!(has_tiny_edge(&report.creature));
    assert!(
        !report
            .steps
            .iter()
            .any(|step| step.rule == CompactRule::AggressivePrune),
        "nothing was pruned"
    );
}

#[test]
fn a_nan_threshold_is_refused_and_a_finite_one_succeeds() {
    let input = changed_with_tiny_edge();

    let refused = compact_creature(&input, &aggressive(f64::NAN, vec![]));
    assert!(matches!(
        refused,
        Err(CompactError::Aggressive(AggressivePruneError::NanThreshold))
    ));

    let accepted = compact_creature(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]),
    );
    assert!(accepted.is_ok());
}

// ---------------------------------------------------------------------------
// Refusal and the post-prune mode.
// ---------------------------------------------------------------------------

#[test]
fn a_zero_input_width_is_refused_and_restoring_it_succeeds() {
    let mut creature = case("complement_bypass").before;
    creature.input = 0;
    let refused = compact_creature(&creature, &safe_options(true));
    assert!(matches!(
        refused,
        Err(CompactError::Creature(
            CreatureError::InvalidInputCount { .. }
        ))
    ));

    creature.input = 2;
    assert!(compact_creature(&creature, &safe_options(true)).is_ok());
}

#[test]
fn post_prune_only_cleans_up_what_the_zero_weight_pass_stranded() {
    // The creature the zero-weight pass leaves behind, as `compact_zero_weight`
    // grades it: hidden-unused has no outward edge once the zero edge is gone.
    let case = case("zero_weight_orphan");
    let pruned = prune_zero_weight_synapses(&case.before).creature;

    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        feedback_loop: false,
    };
    let report = compact(&pruned, &options);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(
        report.steps.iter().map(|s| s.rule).collect::<Vec<_>>(),
        vec![CompactRule::Cleanup]
    );

    assert_eq!(report.creature.neurons.len(), 1);
    assert_eq!(report.creature.neurons[0].uuid, "output-0");
    assert_eq!(report.creature.neurons[0].bias, 0.1);
    assert_eq!(report.creature.synapses.len(), 1);
    assert_eq!(report.creature.synapses[0].from_uuid, "input-0");
    assert_eq!(report.creature.synapses[0].to_uuid, "output-0");
    assert_eq!(report.creature.synapses[0].weight, 1.25);
}

/// Two parallel IDENTITY bridges into one output, each `input-i -> hi -> output-0`.
/// With `weight` on every edge, the merge folds one bridge into the other and
/// the kept bridge's inward weight becomes `weight * (1 + weight)`.
fn two_identity_bridges(weight: f64) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("hidden", "h0", 0.5, "IDENTITY"),
            neuron("hidden", "h1", 0.25, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("input-0", "h0", weight),
            edge("h0", "output-0", weight),
            edge("input-1", "h1", weight),
            edge("h1", "output-0", weight),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

#[test]
fn an_overflowing_bridge_merge_is_refused_and_a_finite_one_succeeds() {
    // 1e200 * 1e200 overflows f64 to infinity, so the merged weight is not finite.
    let refused = compact_creature(&two_identity_bridges(1e200), &safe_options(false));
    assert!(
        matches!(
            refused,
            Err(CompactError::ParallelBridge(
                ParallelBridgeMergeError::NonFiniteWeight { .. }
            ))
        ),
        "{refused:?}"
    );

    // Positive control: the same shape with ordinary weights compacts.
    let merged = compact(&two_identity_bridges(2.0), &safe_options(false));
    assert_eq!(merged.outcome, CompactOutcome::Changed);
}

#[test]
fn a_synapse_to_an_unknown_neuron_is_refused_by_cleanup_in_every_mode() {
    let mut creature = case("nonlinear_noop").before;
    creature.synapses.push(edge("input-0", "ghost", 0.5));

    let modes = [
        CompactMode::Safe,
        CompactMode::PostPrune,
        CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: vec![],
        },
    ];
    for mode in modes {
        let options = CompactOptions {
            mode,
            feedback_loop: true,
        };
        match compact_creature(&creature, &options) {
            Err(CompactError::Cleanup(CleanupError::UnknownEndpoint { uuid })) => {
                assert_eq!(uuid, "ghost");
            }
            other => panic!("expected an unknown-endpoint refusal, got {other:?}"),
        }
    }

    // Positive control: the same creature without the stray edge compacts.
    let valid = case("nonlinear_noop").before;
    assert!(compact_creature(&valid, &safe_options(true)).is_ok());
}

// ---------------------------------------------------------------------------
// The role-typed IF exactness probe (Issue #814).
// ---------------------------------------------------------------------------

/// The forward pass of `x` through a creature, as f64.
fn output_at(creature: &CreatureExport, x: f32) -> f64 {
    let mut network = compile_creature(creature).expect("the creature compiles");
    f64::from(network.activate(&[x], creature.output)[0])
}

/// Two chained `IF`s. `if-1` selects `const-a * positive_weight + if_one_bias`
/// (the positive arm) or `x` (the negative arm). In exact arithmetic the
/// positive arm is zero, so `if-1` is a zero selector for `if-0`, which takes
/// its negative arm `2x + 0.1`: `1.1` at `x = 0.5` and `4.1` at `x = 2.0`.
fn rescale_fixture(const_bias: f64, if_one_bias: f64, positive_weight: f64) -> CreatureExport {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: "const-a".to_string(),
                bias: const_bias,
                squash: None,
                frozen: None,
            },
            neuron("hidden", "if-1", if_one_bias, "IF"),
            neuron("hidden", "if-0", 0.1, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            typed("input-0", "if-1", 1.0, "condition"),
            typed("const-a", "if-1", positive_weight, "positive"),
            typed("input-0", "if-1", 1.0, "negative"),
            typed("if-1", "if-0", 1.0, "condition"),
            typed("input-0", "if-0", 1.0, "positive"),
            typed("input-0", "if-0", 2.0, "negative"),
            edge("if-0", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

/// The f32 residual of `if-1`'s positive arm is `f32(0.1) * f32(0.9) + f32(-0.09)`,
/// which is not exactly zero. A constant rescale that computes `1 * f32(0.9 * 0.1)`
/// instead would move that term by one ulp, so the residual would turn positive
/// and `if-0` would take its positive arm `x + 0.1`: `0.6` at `x = 0.5`. Cleanup
/// therefore keeps the constant's bias (Issue #819), and nothing is rewritten.
#[test]
fn a_constant_rescale_that_would_flip_an_if_arm_is_not_made() {
    let input = rescale_fixture(0.1, -0.08999999612569809, 0.9);
    assert!(
        (output_at(&input, 0.5) - 1.1).abs() <= 1e-6,
        "the original takes the negative arm at x = 0.5"
    );
    assert!(
        (output_at(&input, 2.0) - 4.1).abs() <= 1e-6,
        "the original takes the negative arm at x = 2.0"
    );

    // Cleanup alone keeps the constant's bias, so the arm does not flip (Issue
    // #819). The exactness probe in `compact_creature` stays as defence in depth.
    let cleaned = cleanup_creature(&input)
        .expect("cleanup accepts the fixture")
        .creature;
    assert!(
        (output_at(&cleaned, 0.5) - 1.1).abs() <= 1e-6,
        "cleanup alone keeps the x = 0.5 output at 1.1"
    );
    assert!(
        (output_at(&cleaned, 2.0) - 4.1).abs() <= 1e-6,
        "cleanup alone keeps the x = 2.0 output at 4.1"
    );

    let report = compact(&input, &safe_options(false));
    assert!((output_at(&report.creature, 0.5) - 1.1).abs() <= 1e-6);
    assert!((output_at(&report.creature, 2.0) - 4.1).abs() <= 1e-6);
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, input);

    let post_prune = compact(
        &input,
        &CompactOptions {
            mode: CompactMode::PostPrune,
            feedback_loop: false,
        },
    );
    assert!((output_at(&post_prune.creature, 0.5) - 1.1).abs() <= 1e-6);
    assert!((output_at(&post_prune.creature, 2.0) - 4.1).abs() <= 1e-6);
}

/// The control for the probe: the same shape, with weights and biases exact in
/// f32, so the safe rewrite is exact and the probe keeps it.
#[test]
fn a_role_typed_if_creature_whose_safe_rewrite_is_exact_is_still_compacted() {
    let mut input = rescale_fixture(0.5, -0.25, 0.5);
    // Outputs are the last neurons in list order, so the dead neuron goes
    // before `output-0`.
    input
        .neurons
        .insert(3, neuron("hidden", "dead-0", 0.0, "IDENTITY"));
    input.synapses.push(edge("input-0", "dead-0", 1.0));

    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!(
        !report.creature.neurons.iter().any(|n| n.uuid == "dead-0"),
        "the dead neuron is removed"
    );
    for x in [0.5_f32, 2.0] {
        assert!(
            (output_at(&report.creature, x) - output_at(&input, x)).abs() <= 1e-6,
            "the output at x = {x} is unchanged"
        );
    }
}

/// The issue's chain with `const-a` replaced by a hidden `IDENTITY` neuron of
/// bias 0.1 and no inward edge. Folded into its edge to `if-1`, the weight
/// would be `0.9 * f32(0.1)`, which rounds to `0.09000000357627869`; `if-1`'s
/// residual would move off zero and `if-0` would take its positive arm: `0.6`
/// at `x = 0.5`. Cleanup therefore does not make that fold (Issue #826): it
/// keeps the neuron's value as a constant at its own bias, edges untouched.
fn zero_inward_fold_fixture() -> CreatureExport {
    let mut input = rescale_fixture(0.1, -0.08999999612569809, 0.9);
    input.neurons[0] = neuron("hidden", "const-a", 0.1, "IDENTITY");
    input
}

/// The outputs of the zero-inward `IF` fixture through every public route that
/// can rewrite it: each must still give `1.1` at `x = 0.5` and `4.1` at `x = 2.0`.
fn assert_zero_inward_fold_fixture_unchanged(creature: &CreatureExport, route: &str) {
    assert!(
        (output_at(creature, 0.5) - 1.1).abs() <= 1e-6,
        "{route} keeps the x = 0.5 output at 1.1"
    );
    assert!(
        (output_at(creature, 2.0) - 4.1).abs() <= 1e-6,
        "{route} keeps the x = 2.0 output at 4.1"
    );
}

#[test]
fn a_zero_inward_fold_that_would_flip_an_if_arm_is_not_made() {
    let input = zero_inward_fold_fixture();
    assert_zero_inward_fold_fixture_unchanged(&input, "the original");

    // Cleanup alone keeps the value as a constant instead of folding it (Issue
    // #826), so the arm does not flip. The exactness probe stays as defence in
    // depth.
    let cleaned = cleanup_creature(&input)
        .expect("cleanup accepts the fixture")
        .creature;
    assert_zero_inward_fold_fixture_unchanged(&cleaned, "cleanup alone");

    let safe = compact(&input, &safe_options(false));
    assert_zero_inward_fold_fixture_unchanged(&safe.creature, "safe compaction");

    let aggressive_report = compact(&input, &aggressive(1e-9, vec![]));
    assert_zero_inward_fold_fixture_unchanged(&aggressive_report.creature, "aggressive compaction");

    let post_prune = compact(
        &input,
        &CompactOptions {
            mode: CompactMode::PostPrune,
            feedback_loop: false,
        },
    );
    assert_zero_inward_fold_fixture_unchanged(&post_prune.creature, "post-prune compaction");
}

/// Issue #779: the safe rules in the order `compact_creature_until` consults
/// the deadline before each of them, with `feedback_loop: false`.
const SAFE_RULE_ORDER: [CompactRule; 10] = [
    CompactRule::ComplementBypass,
    CompactRule::IdentityChainFold,
    CompactRule::ConstantIfCollapse,
    CompactRule::ConstantFold,
    CompactRule::ConstantMerge,
    CompactRule::ParallelBridgeMerge,
    CompactRule::BackwardSynapseRemoval,
    CompactRule::SimplifyLargeWeights,
    CompactRule::ZeroWeightPrune,
    CompactRule::Cleanup,
];

/// A deadline that never expires must not change the answer. The oracle is the
/// frozen TypeScript capture (structure and probe outputs), not `compact`, which
/// shares the code path under test.
#[test]
fn a_deadline_that_never_expires_matches_the_typescript_captures() {
    let mut mismatches = Vec::new();
    for case in captures() {
        let report =
            compact_creature_until(&case.before, &safe_options(case.feedback_loop), || false)
                .expect("the capture is a valid creature");
        assert_outputs(&report.creature, &case);
        if !matches_typescript(&report, &case) {
            mismatches.push(case.name.clone());
        }
    }
    let expected: Vec<&str> = KNOWN_DIVERGENCES.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        mismatches, expected,
        "only the known divergences differ from the TypeScript `after`"
    );
}

#[test]
fn an_expired_deadline_returns_no_creature_in_any_mode() {
    let creature = case("complement_bypass").before;
    let modes = [
        CompactMode::Safe,
        CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: Vec::new(),
        },
        CompactMode::PostPrune,
        CompactMode::TraceDependent(TraceDependentPass {
            candidates: Vec::new(),
            shuffled: Vec::new(),
            plank_constant: 0.0,
            unity_slots: Vec::new(),
            unity_uuid: "u".to_string(),
            reconnect_draws: Vec::new(),
        }),
    ];
    for mode in modes {
        let options = CompactOptions {
            mode: mode.clone(),
            feedback_loop: false,
        };
        let answer = compact_creature_until(&creature, &options, || true);
        assert!(
            matches!(
                answer,
                Err(CompactError::DeadlineExceeded { steps_completed: 0 })
            ),
            "{mode:?}: {answer:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Threshold squashes (Issue #820).
// ---------------------------------------------------------------------------

fn step_creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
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

fn constant(uuid: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        frozen: None,
    }
}

fn exact_step_chain() -> CreatureExport {
    // h = 0.5 + 0.25 * 2.0 = 1.0 exactly in f32, so s (bias -0.5) answers 1.
    step_creature(
        vec![
            constant("const-a", 0.5),
            constant("const-b", 0.25),
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("hidden", "s", -0.5, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("const-a", "h", 1.0),
            edge("const-b", "h", 2.0),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
            edge("input-0", "output-0", 1.0),
        ],
    )
}

#[test]
fn safe_compaction_keeps_a_step_neuron_closed_after_folding_its_constant_chain() {
    // The pre-activation of `s` is exactly 0 in the forward pass, so STEP gives 0.
    let input = step_creature(
        vec![
            constant("const-a", 0.1),
            constant("const-b", 0.1),
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("hidden", "s", -0.22999998927116394, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("const-a", "h", 1.0),
            edge("const-b", "h", 1.3),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
            edge("input-0", "output-0", 1.0),
        ],
    );
    let report = compact(&input, &safe_options(false));
    for x in [0.5_f32, -0.3] {
        assert!(
            (output_at(&report.creature, x) - f64::from(x)).abs() <= 1e-6,
            "x = {x}"
        );
    }
}

/// Expiring before the k-th rule must stop the pass with exactly the steps the
/// rules ahead of it recorded. The expected count is derived from the full
/// report and the documented rule order (`SAFE_RULE_ORDER`), not from the
/// deadline code.
///
/// Issue #894: the pipeline now iterates to stability, so the full report's
/// steps span several passes. The deadline is consulted before every rule, so
/// expiry before rule k of the *first* pass reports exactly the first-pass
/// steps whose rule precedes k. A pass records at most one step per rule, in
/// `SAFE_RULE_ORDER` order, so the first-pass steps are the longest prefix of
/// the full report's steps whose rule positions strictly increase.
#[test]
fn a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it() {
    let mut armed = 0;
    for case in captures().into_iter().filter(|case| !case.feedback_loop) {
        let options = safe_options(false);
        let full = compact(&case.before, &options);
        if full.steps.len() < 2 {
            continue;
        }
        armed += 1;

        // The first-pass prefix, derived independently of the deadline code.
        // A pass records at most one step per rule, in `SAFE_RULE_ORDER` order,
        // so the first pass is the longest prefix whose rule positions strictly
        // increase. If a capture's second pass began at a rule later than the
        // first pass's last, the prefix would run on into pass 2 and the
        // expectations below would be wrong; the per-k assertions then fail
        // loudly rather than pass silently.
        let position = |step: &CompactStep| {
            SAFE_RULE_ORDER
                .iter()
                .position(|rule| *rule == step.rule)
                .unwrap()
        };
        let mut first_pass_steps = 1;
        while first_pass_steps < full.steps.len()
            && position(&full.steps[first_pass_steps]) > position(&full.steps[first_pass_steps - 1])
        {
            first_pass_steps += 1;
        }
        let pass_one = &full.steps[..first_pass_steps];

        for k in 0..SAFE_RULE_ORDER.len() {
            let expected = pass_one
                .iter()
                .filter(|step| {
                    SAFE_RULE_ORDER
                        .iter()
                        .position(|rule| *rule == step.rule)
                        .unwrap()
                        < k
                })
                .count();
            let mut seen = 0;
            let answer = compact_creature_until(&case.before, &options, || {
                seen += 1;
                seen > k
            });
            assert!(
                matches!(answer, Err(CompactError::DeadlineExceeded { steps_completed }) if steps_completed == expected),
                "{}: expiring before rule {k} ({:?}) should report {expected} steps, got {answer:?}",
                case.name,
                SAFE_RULE_ORDER[k]
            );
        }

        // Expiring only after the last consult of the final pass leaves
        // nothing to stop: the report equals a run with no deadline.
        let mut late = None;
        for budget in 0.. {
            let mut seen = 0;
            let answer = compact_creature_until(&case.before, &options, || {
                seen += 1;
                seen > budget
            });
            match answer {
                Ok(report) => {
                    late = Some(report);
                    break;
                }
                Err(CompactError::DeadlineExceeded { .. }) => continue,
                Err(other) => panic!("{}: unexpected error {other:?}", case.name),
            }
        }
        assert_eq!(
            late.unwrap_or_else(|| panic!("{}: no budget completed the pass", case.name)),
            full,
            "{}: late expiry changes nothing",
            case.name
        );
    }
    assert!(
        armed > 0,
        "at least one capture records two or more safe steps"
    );
}

/// Issue #810. Five bias-1 constants feed two `IF` role sets and one `MEAN`.
/// The cap used to refuse any merge that put a second edge on the `MEAN`, so
/// more than three constants survived. At `x = 0` the `MEAN` is
/// `(0.8 * 0 + 0.2 + 0.4 + 0.6 + 0.3) / 5 = 0.3`; `if-1` (condition `+mean`)
/// takes its positive arm `0.5`, `if-2` (condition `-mean`) its negative arm
/// `0.6`, so the output is `0.5 + 0.6 + 0.3 = 1.4`.
#[test]
fn safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three() {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    let constant = |uuid: &str| NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias: 1.0,
        squash: None,
        frozen: None,
    };
    let input = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            constant("c-1"),
            constant("c-2"),
            constant("c-3"),
            constant("c-4"),
            constant("c-5"),
            neuron("hidden", "mean-1", 0.0, "MEAN"),
            neuron("hidden", "if-1", 0.0, "IF"),
            neuron("hidden", "if-2", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("input-0", "mean-1", 0.8),
            edge("c-3", "mean-1", 0.2),
            edge("c-4", "mean-1", 0.4),
            edge("c-5", "mean-1", 0.6),
            edge("c-1", "mean-1", 0.3),
            typed("mean-1", "if-1", 1.0, "condition"),
            typed("c-1", "if-1", 0.5, "positive"),
            typed("c-2", "if-1", 0.7, "negative"),
            typed("mean-1", "if-2", -1.0, "condition"),
            typed("c-3", "if-2", 0.4, "positive"),
            typed("c-4", "if-2", 0.6, "negative"),
            edge("if-1", "output-0", 1.0),
            edge("if-2", "output-0", 1.0),
            edge("mean-1", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    assert!(
        (output_at(&input, 0.0) - 1.4).abs() <= 1e-6,
        "hand-derived original value at x = 0"
    );

    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);

    let constants: Vec<&NeuronExport> = report
        .creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .collect();
    // The issue asks for at most three. Pinned exactly: the cap keeps three
    // host slots and the surplus merges onto them, so fewer would mean a
    // constant was lost rather than merged.
    assert_eq!(constants.len(), 3, "{} constants survived", constants.len());
    for c in &constants {
        assert_eq!(c.bias, 1.0, "constant {} lost bias 1", c.uuid);
    }

    for x in [-1.5f32, -0.25, 0.0, 0.75, 2.0] {
        let expected = output_at(&input, x);
        let got = output_at(&report.creature, x);
        // The exactness probe's bound, `max(1e-5, 1e-4 * scale)` with its
        // `1e-3` scale floor (`compact_behaviour_guard.rs`), per probe.
        let tolerance = 1e-5_f64.max(1e-4 * expected.abs().max(1e-3));
        assert!(
            (got - expected).abs() <= tolerance,
            "x = {x}: {got} vs {expected}"
        );
    }

    let cleanup = cleanup_creature(&report.creature).expect("cleanup accepts the result");
    assert!(cleanup.surplus_constants.is_empty());
    assert!(
        !cleanup.changed,
        "the compacted creature is not a fixed point"
    );

    let second = compact(&report.creature, &safe_options(false));
    assert_eq!(second.outcome, CompactOutcome::NoOp);
}

#[test]
fn safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant() {
    // h = f32(0.7) * f32(0.3) = 0.21000000834 at x <= 0.21, and the pre-activation
    // of `s` is 1.49e-8 > 0, so STEP answers 1. Rescaling the constant in f64
    // moves h by an ulp and closes the step.
    let input = step_creature(
        vec![
            constant("const-a", 0.7),
            neuron("hidden", "h", 0.0, "MAXIMUM"),
            neuron("hidden", "s", -0.20999999344348907, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("const-a", "h", 0.3),
            edge("input-0", "h", 1.0),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
        ],
    );
    assert_eq!(output_at(&input, 0.0), 1.0, "oracle");
    let report = compact(&input, &safe_options(false));
    // Cleanup alone keeps `const-a` at its own bias, because its rescale would
    // round a term that reaches a threshold neuron (Issues #819, #820); that is
    // pinned by `a_constant_whose_rescale_would_move_a_step_neurons_input_keeps_its_bias`.
    // Compaction's constant merge still rewires `const-a -> h` onto `constant-0`
    // (`h` is an aggregate, so the merge is judged on sign alone) and moves `h`
    // by one ulp, which records a `ConstantMerge` step. The threshold-squash
    // trigger of the exactness probe is what discards that result here.
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.steps.is_empty());
    assert_eq!(report.creature, input);
    // Issue #894: the probe runs after every pass, so the rejected first pass
    // ends the loop and is the only pass run.
    assert_eq!(report.passes, 1);
    for x in [-1.0_f32, 0.0, 0.1, 0.5] {
        assert_eq!(output_at(&report.creature, x), 1.0, "x = {x}");
    }
}

/// The role-typed `IF` analogue of the threshold fixture above. `g`'s condition
/// is `h` plus a constant condition term that cancels it: `c` (bias 1) feeds `g`
/// as a condition at weight `-0.20999999344348907`, `h -> g` is a condition at
/// weight 1.0, and `c` also feeds the positive arm (weight 1.0) and the negative
/// arm (weight 2.0). At `x = 0.0`, `h = f32(0.7) * f32(0.3) = 0.21000000834` and
/// the condition is `0.21000000834 - 0.20999999344 = 1.49e-8 > 0`, so `g` takes
/// its positive arm `1.0 * 1.0 + 0.0 = 1.0` (the negative arm would be `2.0`).
fn if_condition_cancelling_constant_fixture() -> CreatureExport {
    let typed = |from: &str, to: &str, weight: f64, role: &str| SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: Some(role.to_string()),
        frozen: None,
    };
    step_creature(
        vec![
            constant("const-a", 0.7),
            constant("c", 1.0),
            neuron("hidden", "h", 0.0, "MAXIMUM"),
            neuron("hidden", "g", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("const-a", "h", 0.3),
            edge("input-0", "h", 1.0),
            typed("h", "g", 1.0, "condition"),
            typed("c", "g", -0.20999999344348907, "condition"),
            typed("c", "g", 1.0, "positive"),
            typed("c", "g", 2.0, "negative"),
            edge("g", "output-0", 1.0),
        ],
    )
}

#[test]
fn safe_compaction_discards_a_result_that_moves_a_role_typed_if_condition() {
    let input = if_condition_cancelling_constant_fixture();
    assert_eq!(output_at(&input, 0.0), 1.0, "oracle: positive arm");

    // Control: the rewrite compaction's constant merge makes, applied by hand.
    // Moving `const-a -> h` onto the bias-1 constant `c` gives weight
    // `0.3 * 0.7`, whose f32 product differs from `f32(0.7) * f32(0.3)` by an ulp;
    // `h` falls to `0.20999999344`, the condition is 0 (not > 0), and `g` takes
    // its negative arm, `2.0`.
    let mut moved = input.clone();
    let rewired = moved
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == "const-a" && s.to_uuid == "h")
        .expect("the const-a edge exists");
    rewired.from_uuid = "c".to_string();
    rewired.weight = 0.3 * 0.7;
    moved.neurons.retain(|n| n.uuid != "const-a");
    assert_eq!(
        output_at(&moved, 0.0),
        2.0,
        "control: the rewrite moves the condition across zero"
    );

    let report = compact(&input, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.steps.is_empty());
    assert_eq!(report.creature, input);
    assert_eq!(output_at(&report.creature, 0.0), 1.0);
}

/// Aggressive's safe stage probes each of its passes against the input. The same
/// candidate that moves the `IF` condition (output 1 -> 2) must be discarded
/// there too, leaving the original creature rather than a branch-flipped one.
#[test]
fn aggressive_compaction_discards_a_result_that_moves_a_role_typed_if_condition() {
    let input = if_condition_cancelling_constant_fixture();
    assert_eq!(output_at(&input, 0.0), 1.0, "oracle: positive arm");

    let report = compact(&input, &aggressive(1e-9, vec![]));
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.steps.is_empty());
    assert_eq!(report.creature, input);
    assert_eq!(output_at(&report.creature, 0.0), 1.0);
}

/// Issue #895: the aggressive stage now runs after a safe no-op, but it must not
/// take a rewrite the safe stage's exactness probe refused.
///
/// Fixture: the `IF` condition fixture plus `input-0 -> output-0` at `1e-6`. The
/// tiny edge is an untyped edge into a non-`IF` output that keeps `g -> output-0`
/// (1.0), so it is a legal prune candidate. The probe still rejects the
/// `const-a` merge (derivation above the fixture), so the safe report is `NoOp`.
/// At `x = 0.0` the tiny edge adds `1e-6 * 0.0 = 0`, so removing it leaves the
/// positive-arm output `1.0`; had the refused merge been applied the output would
/// be the negative arm, `2.0`, and `const-a` would be gone.
#[test]
fn aggressive_compaction_does_not_bypass_a_rejected_safe_rewrite() {
    let mut input = if_condition_cancelling_constant_fixture();
    input.synapses.push(edge("input-0", "output-0", 1e-6));
    assert_eq!(output_at(&input, 0.0), 1.0, "oracle: positive arm");

    let safe_report = compact(&input, &safe_options(false));
    assert_eq!(safe_report.outcome, CompactOutcome::NoOp);
    assert!(safe_report.steps.is_empty());

    let report = compact(
        &input,
        &aggressive(AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, vec![]),
    );
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(
        report.steps.iter().map(|s| s.rule).collect::<Vec<_>>(),
        vec![CompactRule::AggressivePrune]
    );
    // The tiny edge is gone and nothing else moved: the input minus that edge.
    let mut expected = input.clone();
    expected.synapses.pop();
    // The continuation's canonicalisation may reorder synapses, so compare them
    // as sets ordered by wire identity.
    let ordered = |c: &CreatureExport| {
        let mut synapses = c.synapses.clone();
        synapses.sort_by(|a, b| {
            (&a.from_uuid, &a.to_uuid, &a.synapse_type).cmp(&(
                &b.from_uuid,
                &b.to_uuid,
                &b.synapse_type,
            ))
        });
        synapses
    };
    assert_eq!(report.creature.neurons, expected.neurons);
    assert_eq!(ordered(&report.creature), ordered(&expected));
    // The structure the probe protected survives, and the branch did not flip.
    assert!(report.creature.neurons.iter().any(|n| n.uuid == "const-a"));
    assert!(
        report
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "const-a" && s.to_uuid == "h" && s.weight == 0.3)
    );
    assert_eq!(output_at(&report.creature, 0.0), 1.0);
}

/// The same chain with `const-a` replaced by a hidden `IDENTITY` neuron of bias
/// 0.7 and no inward edge. Folded into its edge to `h`, the weight would be
/// `0.3 * f32(0.7)`, which rounds to `0.20999999344348907`; `h` would then equal
/// `s`'s bias exactly at `x <= 0.21`, the pre-activation would be 0 and `STEP`
/// would answer 0 where the original answered 1. Cleanup therefore does not make
/// that fold (Issue #826): the neuron stays as a constant at its own bias.
fn zero_inward_step_fixture() -> CreatureExport {
    step_creature(
        vec![
            neuron("hidden", "const-a", 0.7, "IDENTITY"),
            neuron("hidden", "h", 0.0, "MAXIMUM"),
            neuron("hidden", "s", -0.20999999344348907, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("const-a", "h", 0.3),
            edge("input-0", "h", 1.0),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
        ],
    )
}

/// Every probe record must still answer 1 through a STEP-fixture result.
fn assert_step_open(creature: &CreatureExport, route: &str) {
    for x in [-1.0_f32, 0.0, 0.1, 0.5] {
        assert_eq!(output_at(creature, x), 1.0, "{route}: x = {x}");
    }
}

#[test]
fn a_zero_inward_fold_that_would_close_a_step_is_not_made() {
    let input = zero_inward_step_fixture();
    assert_eq!(output_at(&input, 0.0), 1.0, "oracle");

    // Cleanup alone keeps the value as a constant, so the step stays open.
    let cleaned = cleanup_creature(&input)
        .expect("cleanup accepts the fixture")
        .creature;
    assert_step_open(&cleaned, "cleanup alone");

    let safe = compact(&input, &safe_options(false));
    assert_step_open(&safe.creature, "safe compaction");

    let aggressive_report = compact(&input, &aggressive(1e-9, vec![]));
    assert_step_open(&aggressive_report.creature, "aggressive compaction");

    let post_prune = compact(
        &input,
        &CompactOptions {
            mode: CompactMode::PostPrune,
            feedback_loop: false,
        },
    );
    assert_step_open(&post_prune.creature, "post-prune compaction");
}

/// Four bias-1 constants over the cap. `c-0` and `c-3` feed `h` with weights
/// `0.01` and `0.04`, whose `f32` sum `0.04999999701976776` equals `-s.bias`, so
/// the STEP neuron `s` answers 0; merged into one `f32(0.05)` edge it would
/// answer 1 (Issue #826).
fn sum_merge_step_fixture() -> CreatureExport {
    step_creature(
        vec![
            constant("c-0", 1.0),
            constant("c-1", 1.0),
            constant("c-2", 1.0),
            constant("c-3", 1.0),
            neuron("hidden", "h", 0.0, "IDENTITY"),
            neuron("hidden", "s", -0.04999999701976776, "STEP"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("c-0", "h", 0.01),
            edge("c-3", "h", 0.04),
            edge("h", "s", 1.0),
            edge("s", "output-0", 1.0),
            edge("c-1", "output-0", 0.5),
            edge("c-2", "output-0", 0.25),
        ],
    )
}

#[test]
fn a_sum_merge_that_would_open_a_step_is_not_made_by_any_compaction_mode() {
    let input = sum_merge_step_fixture();
    assert_eq!(output_at(&input, 0.0), 0.75, "oracle: STEP answers 0");

    let post_prune = compact(
        &input,
        &CompactOptions {
            mode: CompactMode::PostPrune,
            feedback_loop: false,
        },
    );
    let safe = compact(&input, &safe_options(false));
    let cleaned = cleanup_creature(&input)
        .expect("cleanup accepts the fixture")
        .creature;
    for (route, creature) in [
        ("post-prune compaction", &post_prune.creature),
        ("safe compaction", &safe.creature),
        ("cleanup alone", &cleaned),
    ] {
        for x in [-1.0_f32, 0.0, 0.5] {
            assert_eq!(output_at(creature, x), 0.75, "{route}: x = {x}");
        }
    }
}

#[test]
fn safe_compaction_of_an_exact_step_creature_is_still_changed() {
    let report = compact(&exact_step_chain(), &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!((output_at(&report.creature, 0.5) - 1.5).abs() <= 1e-6);
}

/// Two inputs feed hidden `m` (`input-1` weight exactly 0), then an IDENTITY output.
fn zero_edge_into(squash: &str) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("hidden", "m", 0.0, squash),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("input-0", "m", 1.0),
            edge("input-1", "m", 0.0),
            edge("m", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

fn first_output(creature: &CreatureExport, record: &[f32]) -> f32 {
    compile_creature(creature)
        .unwrap()
        .activate(record, creature.output)[0]
}

#[test]
fn a_zero_edge_into_a_maximum_keeps_its_output_in_safe_mode() {
    // max(-1, 0) = 0 originally; dropping the zero term would give -1.
    let original = zero_edge_into("MAXIMUM");
    assert_eq!(first_output(&original, &[-1.0, 5.0]), 0.0);
    let report = compact(&original, &safe_options(false));
    assert_eq!(first_output(&report.creature, &[-1.0, 5.0]), 0.0);
}

#[test]
fn a_zero_edge_into_a_mean_keeps_its_output_in_safe_mode() {
    // (2 + 0) / 2 = 1 originally; dropping the zero term would give 2.
    let original = zero_edge_into("MEAN");
    assert_eq!(first_output(&original, &[2.0, 5.0]), 1.0);
    let report = compact(&original, &safe_options(false));
    assert_eq!(first_output(&report.creature, &[2.0, 5.0]), 1.0);
}

// ---------------------------------------------------------------------------
// Fixed-point compaction (Issue #894): a single safe pass can leave newly
// exposed simplifications on the table; the pipeline must iterate to
// stability.
// ---------------------------------------------------------------------------

/// A hidden neuron whose only inward edge is exact zero folds to a constant
/// during pass-1 cleanup — *after* the constant-IF collapse rule already ran.
/// The IF's condition is now a constant, so only a second pass collapses it.
/// Pass 1 alone strands the static IF in place.
fn if_condition_exposed_by_zero_prune() -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("hidden", "cond-1", 1.0, "IDENTITY"),
            neuron("hidden", "if-1", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("input-0", "cond-1", 0.0),
            {
                let mut e = edge("cond-1", "if-1", 1.0);
                e.synapse_type = Some("condition".to_string());
                e
            },
            {
                let mut e = edge("input-0", "if-1", 1.0);
                e.synapse_type = Some("positive".to_string());
                e
            },
            {
                let mut e = edge("input-0", "if-1", 2.0);
                e.synapse_type = Some("negative".to_string());
                e
            },
            edge("if-1", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

#[test]
fn a_single_pass_reaches_the_fixed_point() {
    let creature = if_condition_exposed_by_zero_prune();
    // The original reads input through the positive branch (condition 1.0).
    assert_eq!(first_output(&creature, &[0.5]), 0.5);
    let report = compact(&creature, &safe_options(false));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    // The collapse only becomes possible in a later pass, so the report must
    // record more than one (Issue #894's pass count).
    assert!(
        report.passes >= 2,
        "one pass cannot expose the collapse, got {} passes",
        report.passes
    );
    // The static IF must be gone after one call — not stranded for a second.
    let ifs: Vec<&NeuronExport> = report
        .creature
        .neurons
        .iter()
        .filter(|n| n.squash.as_deref() == Some("IF"))
        .collect();
    assert_eq!(
        ifs.len(),
        0,
        "the zero-prune-exposed constant condition must collapse the IF"
    );
    assert_eq!(first_output(&report.creature, &[0.5]), 0.5);
    // A second call over the result is a no-op.
    let second = compact(&report.creature, &safe_options(false));
    assert_eq!(second.outcome, CompactOutcome::NoOp);
}

#[test]
fn a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away() {
    // h-1's only outward edge is the exact signed zero into h-2. Pruning the
    // edge strands h-1, and the orphan cascade must remove h-1 together with
    // its inward edge. (An output target would keep one structural inbound,
    // so the strand goes through a hidden neuron.)
    let creature = CreatureExport {
        input: 1,
        output: 1,
        neurons: vec![
            neuron("hidden", "h-1", 0.0, "IDENTITY"),
            neuron("hidden", "h-2", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            edge("input-0", "h-1", 1.0),
            edge("h-1", "h-2", -0.0),
            edge("input-0", "h-2", 1.0),
            edge("h-2", "output-0", 1.0),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    // h-2 = x + (-0.0)·x = x, so the output reads x either way.
    assert_eq!(first_output(&creature, &[0.5]), 0.5);
    let report = compact(&creature, &safe_options(false));
    // The signed-zero edge is redundant, and its removal strands h-1, which
    // the orphan cascade must then remove entirely.
    assert!(
        report.creature.neurons.iter().all(|n| n.uuid != "h-1"),
        "the stranded hidden neuron must cascade away"
    );
    assert_eq!(first_output(&report.creature, &[0.5]), 0.5);
}
