//! Role-aware exact-zero pruning regressions (Issue #893).
//!
//! [`neat_core::prune_zero_weight_synapses`] used to keep every synapse that
//! carries a role (`condition`, `positive`, `negative`) unconditionally. An
//! `IF` condition with an input term of weight 1 and an extra unity-constant
//! term of weight `-0.0` then kept a redundant edge, and the scorer's
//! structural penalty paid for it.
//!
//! Issue #893 removes exact-zero **role-typed** terms when the shared guards
//! permit: the target is an `IF` (the only neuron that reads roles), the
//! source activates provably finite (`input` or `constant` — a hidden neuron
//! can overflow, so `0 × a` there is not provably zero), the weight is finite
//! and exactly `±0.0` (the signs are treated identically), and the role keeps
//! at least one other inbound edge. When every edge of a role qualifies, the
//! last one in listing order stays — validation rule 12 requires one edge of
//! each role, and this pass never repairs one back into existence.
//!
//! Three oracles do the work here, and none is a second copy of the
//! implementation:
//!
//! - **compile-and-activate equality.** A removed `±0.0` term changes no
//!   forward pass on finite activations, so the unpruned and pruned creatures
//!   must activate identically — including exactly at the strict `> 0` branch
//!   boundary, where the sign of a zero condition sum still selects the same
//!   branch.
//! - **the shared validator.** Every pruned creature must still clear
//!   [`neat_core::creature_validate`] — rule 12 is the contract the
//!   "last role edge" guard exists for.
//! - **the producer helper.** [`neat_core::redundant_zero_role_edges`] is the
//!   single decision the creature-level pass and any producer (NEAT-AI-Forests
//!   grafting) share; its table tests below pin the decision itself.

use neat_core::{
    CreatureExport, MemeticExport, MemeticWeightRowExport, MemeticWeights, NeuronExport,
    SynapseExport, ValidateOptions, ZeroEdgeSource, compile_creature, creature_to_json,
    creature_validate, parse_creature_json, prune_zero_weight_synapses, redundant_zero_role_edges,
};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn neuron(uuid: &str, kind: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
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

/// A decision creature: `(input-0 + (const-one × threshold-weight)) > 0`
/// picks `2.0` (positive) over `-1.0` (negative), emitted to the output.
/// Synapses are in canonical `(from index, to index, role)` order (rule 25):
/// role order is untyped, condition, negative, positive.
fn decision_creature(threshold_weight: f64) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("const-one", "constant", 1.0, None),
            neuron("if-1", "hidden", 0.0, Some("IF")),
            neuron("output-0", "output", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            synapse("input-0", "if-1", 1.0, Some("condition")),
            synapse("const-one", "if-1", threshold_weight, Some("condition")),
            synapse("const-one", "if-1", -1.0, Some("negative")),
            synapse("const-one", "if-1", 2.0, Some("positive")),
            synapse("if-1", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// The rule-25 sort key: `(from index, to index, role discriminant)`.
fn sort_key(creature: &CreatureExport, edge: &SynapseExport) -> (usize, usize, u8) {
    let index_of = |uuid: &str| {
        if let Some(n) = uuid.strip_prefix("input-") {
            return n.parse::<usize>().expect("wire input");
        }
        creature.input
            + creature
                .neurons
                .iter()
                .position(|n| n.uuid == uuid)
                .expect("known neuron")
    };
    let role = match edge.synapse_type.as_deref() {
        Some("condition") => 1,
        Some("negative") => 2,
        Some("positive") => 3,
        _ => 0,
    };
    (index_of(&edge.from_uuid), index_of(&edge.to_uuid), role)
}

/// Insert `edge` at its canonical rule-25 position so every fixture stays a
/// valid creature.
fn insert_synapse(creature: &mut CreatureExport, edge: SynapseExport) {
    let key = sort_key(creature, &edge);
    let pos = creature
        .synapses
        .iter()
        .position(|s| sort_key(creature, s) > key)
        .unwrap_or(creature.synapses.len());
    creature.synapses.insert(pos, edge);
}

/// Add a bias-zero constant that survives pruning: its live edge into the
/// output keeps it from stranding (which would make the creature invalid —
/// dead-neuron cleanup, not this pass, owns that cascade).
fn with_zero_constant(creature: &mut CreatureExport) {
    creature
        .neurons
        .insert(1, neuron("const-zero", "constant", 0.0, None));
    insert_synapse(creature, synapse("const-zero", "output-0", 0.5, None));
}

fn assert_valid(creature: &CreatureExport) {
    creature_validate(
        creature,
        &ValidateOptions {
            neurons: None,
            connections: None,
            feedback_loop: None,
            forward_only: true,
        },
    )
    .expect("creature must stay valid after pruning");
}

fn activations(creature: &CreatureExport, records: &[[f32; 2]]) -> Vec<f32> {
    let mut net = compile_creature(creature).expect("creature compiles");
    records.iter().map(|r| net.activate(r, 1)[0]).collect()
}

/// The strict-`>` boundary and its neighbourhood: both signs of zero, the
/// smallest representable step, and clearly separated values.
const BOUNDARY: [[f32; 2]; 6] = [
    [0.0, 0.0],
    [-0.0, 0.0],
    [f32::MIN_POSITIVE, 0.0],
    [-f32::MIN_POSITIVE, 0.0],
    [1.0, 0.0],
    [-1.0, 0.0],
];

// ---------------------------------------------------------------------------
// The redundant edge goes
// ---------------------------------------------------------------------------

#[test]
fn plus_and_minus_zero_condition_edges_drop_identically() {
    for threshold_weight in [0.0, -0.0] {
        let creature = decision_creature(threshold_weight);
        assert_valid(&creature);
        let before = activations(&creature, &BOUNDARY);
        let pruned = prune_zero_weight_synapses(&creature);
        assert_eq!(
            pruned.removed_zero_synapses, 1,
            "the {threshold_weight} condition edge is redundant"
        );
        assert_valid(&pruned.creature);
        assert_eq!(activations(&pruned.creature, &BOUNDARY), before);
        assert!(
            !pruned.creature.synapses.iter().any(|s| s.to_uuid == "if-1"
                && s.synapse_type.as_deref() == Some("condition")
                && s.from_uuid == "const-one"),
            "the unity-constant condition edge is gone"
        );
    }
}

#[test]
fn zero_positive_and_negative_edges_drop_when_their_role_survives() {
    let mut creature = decision_creature(-0.25);
    with_zero_constant(&mut creature);
    insert_synapse(
        &mut creature,
        synapse("const-zero", "if-1", 0.0, Some("positive")),
    );
    insert_synapse(
        &mut creature,
        synapse("const-zero", "if-1", -0.0, Some("negative")),
    );
    let before = activations(&creature, &BOUNDARY);
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 2);
    assert_valid(&pruned.creature);
    assert_eq!(activations(&pruned.creature, &BOUNDARY), before);
}

#[test]
fn a_zero_condition_edge_from_an_input_drops() {
    let mut creature = decision_creature(-0.25);
    insert_synapse(
        &mut creature,
        synapse("input-1", "if-1", 0.0, Some("condition")),
    );
    let before = activations(&creature, &BOUNDARY);
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 1);
    assert_valid(&pruned.creature);
    assert_eq!(activations(&pruned.creature, &BOUNDARY), before);
    assert!(
        !pruned
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-1" && s.to_uuid == "if-1")
    );
}

#[test]
fn a_zero_condition_edge_from_a_zero_bias_constant_drops() {
    let mut creature = decision_creature(-0.25);
    with_zero_constant(&mut creature);
    insert_synapse(
        &mut creature,
        synapse("const-zero", "if-1", -0.0, Some("condition")),
    );
    let before = activations(&creature, &BOUNDARY);
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 1);
    assert_valid(&pruned.creature);
    assert_eq!(activations(&pruned.creature, &BOUNDARY), before);
}

// ---------------------------------------------------------------------------
// The guards
// ---------------------------------------------------------------------------

#[test]
fn the_last_edge_of_a_role_survives() {
    // Condition role: only the ±0.0 unity-constant edge. Rule 12 needs one
    // condition edge, so the pass must keep it rather than let validation
    // reinvent it.
    for threshold_weight in [0.0, -0.0] {
        let mut creature = decision_creature(threshold_weight);
        creature
            .synapses
            .retain(|s| !(s.to_uuid == "if-1" && s.from_uuid == "input-0"));
        let pruned = prune_zero_weight_synapses(&creature);
        assert_eq!(
            pruned.removed_zero_synapses, 0,
            "the last condition edge is structurally necessary"
        );
        assert_eq!(pruned.creature, creature);
        assert_valid(&pruned.creature);
    }
}

#[test]
fn a_zero_role_edge_from_a_hidden_neuron_survives() {
    // A hidden source can overflow (`IDENTITY` sums are unbounded), so
    // `0 × a` is not provably zero and the edge stays.
    let mut creature = decision_creature(-0.25);
    creature
        .neurons
        .insert(1, neuron("hidden-h", "hidden", 0.0, Some("IDENTITY")));
    insert_synapse(&mut creature, synapse("input-0", "hidden-h", 1.0, None));
    insert_synapse(
        &mut creature,
        synapse("hidden-h", "if-1", 0.0, Some("condition")),
    );
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(
        pruned.removed_zero_synapses, 0,
        "a zero edge from an unbounded source is not provably removable"
    );
    assert_eq!(pruned.creature, creature);
}

#[test]
fn untyped_zero_edges_into_if_targets_stay_kept() {
    // The frozen untyped contract still keeps every zero edge into an `IF`
    // (it feeds the positive sum by presence rules the old pass preserves).
    let mut creature = decision_creature(-0.25);
    with_zero_constant(&mut creature);
    insert_synapse(&mut creature, synapse("const-zero", "if-1", 0.0, None));
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 0);
    assert_eq!(pruned.creature, creature);
}

#[test]
fn typed_zero_edges_into_non_if_targets_stay_kept() {
    // Roles are only read by `IF` targets; a typed edge aimed elsewhere keeps
    // the old keep-everything contract.
    let mut creature = decision_creature(-0.25);
    with_zero_constant(&mut creature);
    insert_synapse(
        &mut creature,
        synapse("const-zero", "output-0", 0.0, Some("condition")),
    );
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 0);
    assert_eq!(pruned.creature, creature);
}

#[test]
fn aggregate_targets_keep_their_zero_edges() {
    // `MINIMUM` and `MAXIMUM` still count a zero term, so their zero edges
    // stay — the pre-existing safe contract, unchanged. (`MEAN` is an unknown
    // name since Issue #977.)
    for squash in ["MINIMUM", "MAXIMUM"] {
        let creature = CreatureExport {
            input: 2,
            output: 1,
            neurons: vec![
                neuron("agg-1", "hidden", 0.0, Some(squash)),
                neuron("output-0", "output", 0.0, Some("IDENTITY")),
            ],
            synapses: vec![
                synapse("input-0", "agg-1", 1.0, None),
                synapse("input-1", "agg-1", 0.0, None),
                synapse("agg-1", "output-0", 1.0, None),
            ],
            semantic_version: None,
            forward_only: true,
            memetic: None,
        };
        let pruned = prune_zero_weight_synapses(&creature);
        assert_eq!(
            pruned.removed_zero_synapses, 0,
            "{squash} counts a zero term; the edge stays"
        );
        assert_eq!(pruned.creature, creature);
    }
}

// ---------------------------------------------------------------------------
// Stability
// ---------------------------------------------------------------------------

#[test]
fn pruning_is_idempotent_and_keeps_survivor_order() {
    let mut creature = decision_creature(-0.25);
    with_zero_constant(&mut creature);
    insert_synapse(
        &mut creature,
        synapse("input-1", "if-1", 0.0, Some("condition")),
    );
    insert_synapse(
        &mut creature,
        synapse("const-zero", "if-1", 0.0, Some("positive")),
    );
    let once = prune_zero_weight_synapses(&creature);
    let twice = prune_zero_weight_synapses(&once.creature);
    assert_eq!(twice.removed_zero_synapses, 0, "the pass is idempotent");
    assert_eq!(twice.creature, once.creature);
    // Survivors keep their original relative order.
    let survivor_uuids: Vec<(&str, &str)> = creature
        .synapses
        .iter()
        .filter(|s| !once.creature.synapses.contains(*s))
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect();
    let removed: Vec<(&str, &str)> = vec![("input-1", "if-1"), ("const-zero", "if-1")];
    assert_eq!(survivor_uuids, removed);
}

#[test]
fn memetic_rows_of_removed_edges_are_pruned() {
    // A dropped edge whose `(from, to)` pair vanishes entirely — here a
    // zero-weight condition edge on `input-1` — has its memetic row pruned;
    // a row for a surviving pair stays.
    let mut creature = decision_creature(-0.25);
    insert_synapse(
        &mut creature,
        synapse("input-1", "if-1", 0.0, Some("condition")),
    );
    let mut with_memetic = creature.clone();
    with_memetic.memetic = Some(MemeticExport {
        biases: Default::default(),
        weights: MemeticWeights::Rows(vec![
            MemeticWeightRowExport {
                from_uuid: Some("input-1".to_string()),
                to_uuid: Some("if-1".to_string()),
                weight: Some(0.0),
            },
            MemeticWeightRowExport {
                from_uuid: Some("if-1".to_string()),
                to_uuid: Some("output-0".to_string()),
                weight: Some(1.0),
            },
        ]),
        extra: Default::default(),
    });
    let pruned = prune_zero_weight_synapses(&with_memetic);
    assert_eq!(pruned.removed_zero_synapses, 1);
    let rows = match &pruned.creature.memetic {
        Some(m) => match &m.weights {
            MemeticWeights::Rows(rows) => rows.clone(),
            MemeticWeights::ById(_) => panic!("fixture used Rows"),
        },
        None => panic!("the record itself survives"),
    };
    assert_eq!(rows.len(), 1, "the removed edge's row is pruned");
    assert_eq!(rows[0].from_uuid.as_deref(), Some("if-1"));
}

#[test]
fn kept_signed_zero_weights_export_unchanged() {
    // A *kept* `-0.0` weight must survive export with its sign: this pass
    // never rewrites signed zeros, it only removes edges the rule permits.
    let mut creature = decision_creature(-0.0);
    creature
        .synapses
        .retain(|s| !(s.to_uuid == "if-1" && s.from_uuid == "input-0"));
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(pruned.removed_zero_synapses, 0);
    let json = creature_to_json(&pruned.creature).expect("export");
    assert!(
        json.contains("-0.0"),
        "the kept -0.0 weight keeps its sign in the export: {json}"
    );
    let back = parse_creature_json(&json).expect("round trip");
    assert_eq!(back, pruned.creature);
}

// ---------------------------------------------------------------------------
// The shared producer decision
// ---------------------------------------------------------------------------

#[test]
fn producer_helper_drops_only_redundant_zero_edges() {
    use ZeroEdgeSource::{Constant, Input, Unbounded};
    // A role with substance: every removable zero edge goes.
    let role = [
        (Input, 1.0),
        (Constant, -0.0),
        (Input, 0.0),
        (Unbounded, 0.0),
    ];
    assert_eq!(redundant_zero_role_edges(&role), vec![1, 2]);
    // A role of nothing but removable zeros: the last one in order stays.
    let all_zero = [(Input, 0.0), (Constant, -0.0), (Input, 0.0)];
    assert_eq!(redundant_zero_role_edges(&all_zero), vec![0, 1]);
    // Non-finite weights are never this rule's to drop.
    let non_finite = [(Input, f64::NAN), (Constant, 0.0), (Input, 1.0)];
    assert_eq!(redundant_zero_role_edges(&non_finite), vec![1]);
    // Nothing to drop, nothing to report.
    let clean = [(Input, 1.0), (Unbounded, 0.0), (Constant, -0.25)];
    assert_eq!(redundant_zero_role_edges(&clean), Vec::<usize>::new());
}

// ---------------------------------------------------------------------------
// A representative grafted-tree shape
// ---------------------------------------------------------------------------

/// A depth-2 decision tree the way NEAT-AI-Forests grafts one: an `IF` child
/// whose positive leaf is a zero correction, and an `IF` root whose split
/// point rides a unity-constant condition edge of weight `-0.0` (threshold
/// `+0.0`). The pass must drop both redundant edges, keep the structurally
/// necessary zero branch, and change no activation — including records
/// exactly on the strict-`>` boundary.
#[test]
fn a_representative_grafted_tree_loses_only_redundant_edges() {
    let creature = CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("const-one", "constant", 1.0, None),
            neuron("if-child", "hidden", 0.0, Some("IF")),
            neuron("if-root", "hidden", 0.0, Some("IF")),
            neuron("output-0", "output", 0.0, Some("IDENTITY")),
        ],
        synapses: vec![
            // Root condition term: `input-0 > 0` — its `-0.0` threshold edge
            // rides the unity constant and is redundant.
            synapse("input-0", "if-root", 1.0, Some("condition")),
            // Child: `input-1 > 0.5` — zero positive leaf (structurally
            // necessary), `-1.0` negative leaf.
            synapse("input-1", "if-child", 1.0, Some("condition")),
            synapse("const-one", "if-child", -0.5, Some("condition")),
            synapse("const-one", "if-child", -1.0, Some("negative")),
            synapse("const-one", "if-child", 0.0, Some("positive")),
            // Root: the redundant threshold edge, the negative leaf, and the
            // child feeding the positive branch.
            synapse("const-one", "if-root", -0.0, Some("condition")),
            synapse("const-one", "if-root", -1.0, Some("negative")),
            synapse("if-child", "if-root", 1.0, Some("positive")),
            synapse("if-root", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    assert_valid(&creature);
    let before = activations(&creature, &BOUNDARY);
    let pruned = prune_zero_weight_synapses(&creature);
    assert_eq!(
        pruned.removed_zero_synapses, 1,
        "only the root's -0.0 threshold edge is redundant; the child's zero
         positive leaf is the last edge of its role and stays"
    );
    assert_valid(&pruned.creature);
    assert_eq!(activations(&pruned.creature, &BOUNDARY), before);
    // The redundant edge is the unity-constant condition edge of the root.
    assert!(
        pruned
            .creature
            .synapses
            .iter()
            .all(|s| !(s.from_uuid == "const-one"
                && s.to_uuid == "if-root"
                && s.synapse_type.as_deref() == Some("condition"))),
        "the -0.0 condition edge of the root is gone"
    );
}
