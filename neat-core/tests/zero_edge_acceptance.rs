//! Issue #909 acceptance guard: exact-zero edge prevention across the family.
//!
//! One test per scenario the issue names, each driven through the public
//! release-boundary entry point [`neat_core::compact_creature`] with
//! `CompactOptions::default()` (Safe mode). The scenarios:
//!
//! 1. signed zero (`+0.0` and `-0.0` are removed identically; the JSON ABI
//!    answers with the identical creature),
//! 2. near-zero effective precision (`1e-6` is kept by Safe mode, removed only
//!    by the score-gated aggressive pass; f32 underflow),
//! 3. same-edge cancellation (duplicate rows `w` and `-w`),
//! 4. `IF` roles (zero condition/positive/negative edges go while the role
//!    keeps another; the last edge of a role stays),
//! 5. aggregate counterexamples (an exact zero into MINIMUM / MAXIMUM stays),
//! 6. constant and multi-hop orphan cascades in one call,
//! 7. actual scorer fitness (`score::calculate_score`),
//! 8. cache invalidation (score components and memetic rows).
//!
//! Every test checks, with the expected value derived beside it, the exact
//! synapse and neuron sets left, that outputs are bit-identical through
//! `compile_creature` + `activate` (an oracle independent of the compactor),
//! that a second compaction is `NoOp` and returns an identical creature, and
//! that no edge is fabricated (every `(from, to)` of the result is in the
//! input).
//!
//! This file does not replace the per-issue suites: #893
//! (`compact_zero_weight_roles.rs`), #894 (`compact_fixed_point.rs`), #895
//! (`compact_score_verified.rs`, score-gated approximate pruning) and #908
//! (`compact_no_zero_manufacture.rs`). It is the single place the whole
//! #909 matrix is pinned through the public API.

use std::collections::{BTreeMap, BTreeSet};

use neat_core::score::{calculate_score, compute_score_components};
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CleanupError, CompactError, CompactMode, CompactOptions,
    CompactOutcome, CompactReport, CreatureExport, MemeticExport, MemeticWeightRowExport,
    MemeticWeights, NeuronExport, SynapseExport, ValidateOptions, compact_creature,
    compact_creature_json, compile_creature, creature_to_json, creature_validate,
    parse_creature_json,
};

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

fn neuron(kind: &str, uuid: &str, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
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
        synapse_type: Some(role.to_string()),
        ..edge(from, to, weight)
    }
}

fn creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// `(from, to, role)` of every synapse, in listing order.
type Row = (String, String, String);

fn rows(c: &CreatureExport) -> Vec<Row> {
    c.synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone().unwrap_or_default(),
            )
        })
        .collect()
}

fn row(from: &str, to: &str, role: &str) -> Row {
    (from.to_string(), to.to_string(), role.to_string())
}

fn neuron_ids(c: &CreatureExport) -> Vec<&str> {
    c.neurons.iter().map(|n| n.uuid.as_str()).collect()
}

fn exact_zero_rows(c: &CreatureExport) -> Vec<Row> {
    c.synapses
        .iter()
        .filter(|s| s.weight == 0.0)
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone().unwrap_or_default(),
            )
        })
        .collect()
}

fn weight_of(c: &CreatureExport, from: &str, to: &str, role: &str) -> f64 {
    c.synapses
        .iter()
        .find(|s| {
            s.from_uuid == from
                && s.to_uuid == to
                && s.synapse_type.as_deref().unwrap_or("") == role
        })
        .unwrap_or_else(|| panic!("edge {from} -> {to} [{role}] is present"))
        .weight
}

/// Inputs every case is activated on: both signs of zero, the strict `> 0`
/// boundary neighbourhood, and clearly separated values.
const GRID: [[f32; 2]; 8] = [
    [0.0, 0.0],
    [-0.0, 0.0],
    [1.0, 0.0],
    [-1.0, 0.5],
    [0.5, -2.0],
    [3.0, 3.0],
    [f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
    [-0.75, 1.25],
];

/// Output bits over [`GRID`], through the compiled network (an oracle that
/// shares no code with the compactor).
fn output_bits(c: &CreatureExport) -> Vec<u32> {
    let mut net = compile_creature(c).expect("creature compiles");
    GRID.iter()
        .map(|record| net.activate(record, 1)[0].to_bits())
        .collect()
}

fn run(c: &CreatureExport) -> CompactReport {
    compact_creature(c, &CompactOptions::default()).expect("safe compaction succeeds")
}

fn assert_valid(c: &CreatureExport) {
    creature_validate(
        c,
        &ValidateOptions {
            neurons: None,
            connections: None,
            feedback_loop: None,
            forward_only: true,
        },
    )
    .expect("the compacted creature stays valid");
}

/// The invariants every case shares: outputs bit-identical, validity, no
/// fabricated `(from, to)` key, and a second compaction that is a `NoOp`
/// returning an identical creature.
fn assert_acceptance(input: &CreatureExport, report: &CompactReport) {
    let result = &report.creature;
    assert_eq!(
        output_bits(result),
        output_bits(input),
        "outputs are bit-identical on the grid"
    );
    assert_valid(result);

    let known: BTreeSet<(String, String)> = input
        .synapses
        .iter()
        .map(|s| (s.from_uuid.clone(), s.to_uuid.clone()))
        .collect();
    for s in &result.synapses {
        assert!(
            known.contains(&(s.from_uuid.clone(), s.to_uuid.clone())),
            "fabricated edge {} -> {}",
            s.from_uuid,
            s.to_uuid
        );
    }

    let again = run(result);
    assert_eq!(again.outcome, CompactOutcome::NoOp, "repeat is a no-op");
    assert_eq!(&again.creature, result, "repeat returns the same creature");
}

// ---------------------------------------------------------------------------
// 1. Signed zero
// ---------------------------------------------------------------------------

/// `+0.0` and `-0.0` edges beside real edges, into a hidden neuron and into the
/// output.
fn signed_zero_creature() -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "h", "TANH", 0.3),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "h", 0.7),
            edge("input-1", "h", 0.0),
            edge("input-0", "output-0", -0.0),
            edge("input-1", "output-0", 0.5),
            edge("h", "output-0", 0.8),
        ],
    )
}

#[test]
fn positive_and_negative_zero_edges_are_removed_identically() {
    let input = signed_zero_creature();
    let report = run(&input);
    assert_eq!(report.outcome, CompactOutcome::Changed);

    // Hand derivation: the +0.0 (input-1 -> h) and -0.0 (input-0 -> output-0)
    // rows go; h keeps input-0 and the output keeps input-1 and h.
    assert_eq!(
        rows(&report.creature),
        vec![
            row("input-0", "h", ""),
            row("input-1", "output-0", ""),
            row("h", "output-0", ""),
        ]
    );
    assert_eq!(neuron_ids(&report.creature), vec!["h", "output-0"]);
    assert!(exact_zero_rows(&report.creature).is_empty());
    assert_eq!(weight_of(&report.creature, "input-0", "h", ""), 0.7);
    assert_eq!(weight_of(&report.creature, "input-1", "output-0", ""), 0.5);
    assert_eq!(weight_of(&report.creature, "h", "output-0", ""), 0.8);
    assert_acceptance(&input, &report);

    // The sign of the zero makes no difference: flipping both gives the same
    // result.
    let mut flipped = input.clone();
    flipped.synapses[1].weight = -0.0;
    flipped.synapses[2].weight = 0.0;
    assert_eq!(run(&flipped).creature, report.creature);
}

#[test]
fn json_abi_returns_the_same_creature_as_the_native_entry_point() {
    let input = signed_zero_creature();
    let native = run(&input);

    let request = format!(
        "{{\"creature\":{},\"mode\":\"safe\"}}",
        creature_to_json(&input).expect("creature serialises")
    );
    let response: serde_json::Value =
        serde_json::from_str(&compact_creature_json(&request)).expect("response is JSON");
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["outcome"], "changed");
    let via_json =
        parse_creature_json(&response["creature"].to_string()).expect("response creature parses");
    assert_eq!(via_json, native.creature);
}

// ---------------------------------------------------------------------------
// 2. Near-zero effective precision
// ---------------------------------------------------------------------------

fn near_zero_creature() -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "h", "TANH", 0.3),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "h", 0.9),
            edge("input-1", "h", 1e-6),
            edge("input-0", "output-0", 0.0),
            edge("h", "output-0", 0.8),
        ],
    )
}

#[test]
fn tiny_nonzero_edge_is_kept_by_safe_mode_and_removed_only_by_aggressive() {
    let input = near_zero_creature();
    let report = run(&input);

    // Hand derivation: only the exact 0.0 (input-0 -> output-0) goes; 1e-6 is a
    // real contribution and removing it is a score-gated decision (#895).
    assert_eq!(
        rows(&report.creature),
        vec![
            row("input-0", "h", ""),
            row("input-1", "h", ""),
            row("h", "output-0", ""),
        ]
    );
    assert_eq!(weight_of(&report.creature, "input-1", "h", ""), 1e-6);
    assert_acceptance(&input, &report);

    // 1e-6 < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD (1e-3), so aggressive removes it.
    const { assert!(1e-6 < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD) };
    let aggressive = compact_creature(
        &input,
        &CompactOptions {
            mode: CompactMode::Aggressive {
                weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
                frozen_synapses: vec![],
            },
            feedback_loop: false,
        },
    )
    .expect("aggressive compaction succeeds");
    assert_eq!(
        rows(&aggressive.creature),
        vec![row("input-0", "h", ""), row("h", "output-0", "")]
    );
    assert!(exact_zero_rows(&aggressive.creature).is_empty());
}

#[test]
fn f32_underflow_weights_never_become_a_zero_weight_edge() {
    // Both weights are non-zero f64s whose f32 product underflows to 0. No
    // rewrite may fold them into a fabricated or zero-weight edge.
    let input = creature(
        vec![
            neuron("hidden", "r", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![edge("input-0", "r", 1e-200), edge("r", "output-0", 1e-200)],
    );
    let report = run(&input);
    println!(
        "UNDER {:?} {:?}",
        rows(&report.creature),
        report.creature.synapses
    );
    assert!(
        exact_zero_rows(&report.creature).is_empty(),
        "no zero edge in {:?}",
        rows(&report.creature)
    );
    assert_acceptance(&input, &report);
}

// ---------------------------------------------------------------------------
// 3. Same-edge cancellation
// ---------------------------------------------------------------------------

#[test]
fn cancelling_duplicate_rows_are_refused_rather_than_merged_to_zero() {
    // Observed behaviour: the safe pipeline does not merge duplicate rows whose
    // weights sum to exactly zero. Doing so would manufacture a `0.0` edge, so
    // it refuses with `CleanupError::InexactMerge` and returns no creature
    // (a safe refusal, which the issue accepts). Nothing is fabricated because
    // nothing is returned. The refusal is the same whatever the squash.
    for squash in ["TANH", "IDENTITY"] {
        let input = creature(
            vec![
                neuron("hidden", "h", squash, 0.3),
                neuron("output", "output-0", "IDENTITY", 0.0),
            ],
            vec![
                edge("input-0", "h", 0.5),
                edge("input-0", "h", -0.5),
                edge("input-1", "h", 0.25),
                edge("h", "output-0", 0.8),
            ],
        );
        match compact_creature(&input, &CompactOptions::default()) {
            Err(CompactError::Cleanup(CleanupError::InexactMerge {
                from_uuid,
                to_uuid,
                squash: reported,
            })) => {
                assert_eq!(
                    (from_uuid.as_str(), to_uuid.as_str(), reported),
                    ("input-0", "h", squash)
                );
            }
            other => panic!("expected a safe InexactMerge refusal, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. IF roles
// ---------------------------------------------------------------------------

fn if_creature(synapses: Vec<SynapseExport>) -> CreatureExport {
    // Synapses are listed in canonical (from, to, role) order: input-0, input-1,
    // if-1; roles untyped, condition, negative, positive. Sources are the two
    // inputs only, so no constant is canonicalised and every surviving edge
    // keeps its input `(from, to)` key.
    creature(
        vec![
            neuron("hidden", "if-1", "IF", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        synapses,
    )
}

#[test]
fn zero_if_role_edges_are_removed_while_each_role_keeps_a_real_edge() {
    let input = if_creature(vec![
        typed("input-0", "if-1", 1.0, "condition"),
        typed("input-0", "if-1", 0.0, "negative"),
        typed("input-0", "if-1", 2.0, "positive"),
        typed("input-1", "if-1", 0.0, "condition"),
        typed("input-1", "if-1", -1.0, "negative"),
        typed("input-1", "if-1", -0.0, "positive"),
        edge("if-1", "output-0", 1.0),
    ]);
    let report = run(&input);
    assert_eq!(report.outcome, CompactOutcome::Changed);

    // Hand derivation: condition keeps input-0 (1.0), negative keeps input-1
    // (-1.0), positive keeps input-0 (2.0), so the three zero rows go:
    // input-0 negative (+0.0), input-1 condition (+0.0), input-1 positive (-0.0).
    assert_eq!(
        rows(&report.creature),
        vec![
            row("input-0", "if-1", "condition"),
            row("input-0", "if-1", "positive"),
            row("input-1", "if-1", "negative"),
            row("if-1", "output-0", ""),
        ]
    );
    assert_eq!(neuron_ids(&report.creature), vec!["if-1", "output-0"]);
    assert!(exact_zero_rows(&report.creature).is_empty());
    assert_eq!(
        weight_of(&report.creature, "input-1", "if-1", "negative"),
        -1.0
    );
    assert_eq!(
        weight_of(&report.creature, "input-0", "if-1", "positive"),
        2.0
    );
    assert_acceptance(&input, &report);
}

#[test]
fn the_last_zero_edge_of_each_if_role_stays() {
    let input = if_creature(vec![
        typed("input-0", "if-1", 0.0, "condition"),
        typed("input-0", "if-1", 0.0, "negative"),
        typed("input-1", "if-1", -0.0, "condition"),
        typed("input-1", "if-1", 0.0, "positive"),
        edge("if-1", "output-0", 1.0),
    ]);
    let report = run(&input);
    assert_eq!(report.outcome, CompactOutcome::Changed);

    // Hand derivation: condition has two zero edges, so the first listed
    // (input-0) goes and the last (input-1, -0.0) stays. Negative and positive
    // have exactly one edge each, both zero, and validation rule 12 needs one
    // edge per role, so both stay. Required zeros left: 3, with their signs.
    assert_eq!(
        rows(&report.creature),
        vec![
            row("input-0", "if-1", "negative"),
            row("input-1", "if-1", "condition"),
            row("input-1", "if-1", "positive"),
            row("if-1", "output-0", ""),
        ]
    );
    assert_eq!(exact_zero_rows(&report.creature).len(), 3);
    assert!(
        weight_of(&report.creature, "input-1", "if-1", "condition").is_sign_negative(),
        "the surviving condition edge is the listed-last one, -0.0"
    );
    assert_acceptance(&input, &report);
}

// ---------------------------------------------------------------------------
// 5. Aggregate counterexamples
// ---------------------------------------------------------------------------

#[test]
fn an_exact_zero_into_minimum_and_maximum_stays() {
    for squash in ["MINIMUM", "MAXIMUM"] {
        let input = creature(
            vec![
                neuron("hidden", "agg", squash, 0.0),
                neuron("output", "output-0", "IDENTITY", 0.0),
            ],
            vec![
                edge("input-0", "agg", 1.0),
                edge("input-1", "agg", 0.0),
                edge("agg", "output-0", 0.8),
            ],
        );
        let report = run(&input);

        // Hand derivation: min/max over {x0, 0.0} is not x0 alone, so the zero
        // is a real operand. Nothing may be removed.
        assert_eq!(report.outcome, CompactOutcome::NoOp, "{squash}");
        assert_eq!(report.creature, input, "{squash}");
        assert_eq!(
            exact_zero_rows(&report.creature),
            vec![row("input-1", "agg", "")]
        );
        assert_acceptance(&input, &report);

        // Counterexample: dropping the zero changes the output on the grid
        // (x0 = -1.0 gives min -1 vs 0 and max 0 vs -1 differently), so the
        // zero must not be pruned.
        let mut stripped = input.clone();
        stripped.synapses.remove(1);
        assert_ne!(
            output_bits(&stripped),
            output_bits(&input),
            "{squash}: removing the zero would change the output"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Orphan cascades
// ---------------------------------------------------------------------------

#[test]
fn a_zero_edge_that_strands_a_constant_removes_it_with_its_edges() {
    let input = creature(
        vec![
            neuron("constant", "c", "IDENTITY", 1.0),
            neuron("hidden", "h", "TANH", 0.1),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "output-0", 1.0),
            edge("c", "h", 0.5),
            edge("h", "output-0", 0.0),
        ],
    );
    let report = run(&input);

    // Hand derivation: h -> output-0 is 0.0 and the output keeps input-0, so it
    // goes; h then has no outbound edge, so h and its inbound c -> h go; c has
    // no other consumer, so c goes. Left: the output and input-0 -> output-0.
    assert_eq!(neuron_ids(&report.creature), vec!["output-0"]);
    assert_eq!(rows(&report.creature), vec![row("input-0", "output-0", "")]);
    assert_acceptance(&input, &report);
}

/// `s` (shared) feeds both a 3-hop chain and the output; the chain's last hop
/// into the output is an exact zero.
fn cascade_creature() -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "s", "TANH", 0.2),
            neuron("constant", "c", "IDENTITY", 1.0),
            neuron("hidden", "h1", "TANH", 0.1),
            neuron("hidden", "h2", "TANH", 0.1),
            neuron("hidden", "h3", "TANH", 0.1),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "s", 0.9),
            edge("s", "h1", 0.6),
            edge("c", "h1", 0.7),
            edge("input-1", "h1", 0.4),
            edge("h1", "h2", 0.5),
            edge("h2", "h3", 0.5),
            edge("h3", "output-0", 0.0),
            edge("s", "output-0", 0.8),
            edge("input-1", "output-0", 0.3),
        ],
    )
}

#[test]
fn a_multi_hop_orphan_chain_is_removed_in_one_call_and_shared_upstream_survives() {
    let input = cascade_creature();
    let report = run(&input);

    // Hand derivation: h3 -> output-0 (0.0) goes; h3 is stranded, then h2, then
    // h1 (three hops), then c (its only consumer was h1). Their edges go with
    // them: s -> h1, c -> h1, input-1 -> h1, h1 -> h2, h2 -> h3. `s` still
    // feeds the output, so it and its edges survive. 9 - 6 = 3 edges.
    assert_eq!(neuron_ids(&report.creature), vec!["s", "output-0"]);
    assert_eq!(
        rows(&report.creature),
        vec![
            row("input-0", "s", ""),
            row("input-1", "output-0", ""),
            row("s", "output-0", ""),
        ]
    );
    assert_eq!(weight_of(&report.creature, "s", "output-0", ""), 0.8);
    assert!(exact_zero_rows(&report.creature).is_empty());
    assert_acceptance(&input, &report);
}

// ---------------------------------------------------------------------------
// 7. Scorer fitness
// ---------------------------------------------------------------------------

const GROWTH_COST: f64 = 0.0001;
const MEASURED_ERROR: f64 = 0.1;

fn score_of(c: &CreatureExport) -> f64 {
    let components = compute_score_components(c).expect("components");
    calculate_score(
        MEASURED_ERROR,
        &components,
        GROWTH_COST,
        c.semantic_version.as_deref(),
    )
    .expect("score")
}

#[test]
fn compaction_raises_the_score_by_exactly_the_complexity_penalty_removed() {
    let mut input = cascade_creature();
    input.semantic_version = Some("4.0.0".to_string());
    let report = run(&input);
    assert_eq!(report.creature.semantic_version.as_deref(), Some("4.0.0"));

    // Hand derivation. Penalty = hidden*g + synapses*g/10 + squash*g/100 +
    // meanMagnitude*g*100. Before: hidden {s,c,h1,h2,h3} = 5, synapses 9.
    // After: hidden {s} = 1, synapses 3. TANH/IDENTITY carry no squash penalty
    // and every |weight| and |bias| is <= 1, so both magnitude terms are 0.
    // The same measured error and the "4." version (no version penalty) cancel.
    let before_penalty = 5.0 * GROWTH_COST + 9.0 * GROWTH_COST / 10.0;
    let after_penalty = 1.0 * GROWTH_COST + 3.0 * GROWTH_COST / 10.0;
    assert!((score_of(&input) - (1.0 - MEASURED_ERROR - before_penalty)).abs() < 1e-12);
    assert!((score_of(&report.creature) - (1.0 - MEASURED_ERROR - after_penalty)).abs() < 1e-12);

    // delta = 4 hidden * g + 6 synapses * g / 10 = 0.0004 + 0.00006 = 0.00046.
    let delta = score_of(&report.creature) - score_of(&input);
    assert!(delta > 0.0, "the compacted creature scores strictly higher");
    assert!((delta - 0.00046).abs() < 1e-12, "delta was {delta}");
}

#[test]
fn removing_only_zero_edges_raises_the_score_by_a_tenth_of_growth_per_synapse() {
    let mut input = signed_zero_creature();
    input.semantic_version = Some("4.0.0".to_string());
    let report = run(&input);

    // Hand derivation: no neuron is removed, two synapses are (5 -> 3); squash
    // and magnitude terms are unchanged (0), so delta = 2 * g / 10 = 0.00002.
    let delta = score_of(&report.creature) - score_of(&input);
    assert!((delta - 0.00002).abs() < 1e-12, "delta was {delta}");
}

// ---------------------------------------------------------------------------
// 8. Cache invalidation
// ---------------------------------------------------------------------------

#[test]
fn score_components_follow_the_compacted_creature_and_stale_memetic_is_cleared() {
    let mut input = cascade_creature();
    let rows_in = [
        ("input-0", "s", 0.01),
        ("s", "h1", 0.02),
        ("h3", "output-0", 0.0),
        ("s", "output-0", 0.03),
    ];
    input.memetic = Some(MemeticExport {
        biases: BTreeMap::from([("s".to_string(), 0.01), ("h2".to_string(), 0.02)]),
        weights: MemeticWeights::Rows(
            rows_in
                .iter()
                .map(|(f, t, w)| MemeticWeightRowExport {
                    from_uuid: Some((*f).to_string()),
                    to_uuid: Some((*t).to_string()),
                    weight: Some(*w),
                })
                .collect(),
        ),
        extra: serde_json::Map::new(),
    });
    let before = compute_score_components(&input).expect("components");
    let report = run(&input);
    let after = compute_score_components(&report.creature).expect("components");

    // Hand derivation: counts are recomputed from the result, not carried over.
    assert_eq!((before.hidden_neuron_count, before.synapse_count), (5, 9));
    assert_eq!((after.hidden_neuron_count, after.synapse_count), (1, 3));

    // The safe pipeline rewrote the topology, so the memetic record, whose
    // rows and biases name the removed `s -> h1`, `h3 -> output-0` and `h2`,
    // is cleared whole rather than left dangling (observed behaviour; the
    // narrow `prune_zero_weight_synapses` keeps the record and drops only the
    // dangling rows, see `compact_zero_weight.rs`).
    assert_eq!(report.creature.memetic, None);
}
