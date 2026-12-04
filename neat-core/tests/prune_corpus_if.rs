//! Flattening an `IF` the corpus decides (Issue #898).
//!
//! `flatten_corpus_decided_ifs` trusts a caller's proof that an `IF`'s
//! condition keeps one sign on every record it will be scored on. These tests
//! drive it through the public API only. The oracle is independent of the
//! rewrite: the original creature and the result are both compiled and
//! activated on the corpus records, and the outputs are also compared with
//! values derived by hand in the comments.

use neat_core::{
    CleanupError, CleanupOptions, CorpusIfError, CreatureExport, IfRepair, StaticIfRewrite,
    SynapseKey, SynapseType, cleanup_creature_with, compile_creature, flatten_corpus_decided_ifs,
    parse_creature_json, parse_synapse_type,
};

const TOL: f32 = 1e-5;

/// An `IF` whose condition is `input-0 - 0.5` (the constant `c` has bias 1 and
/// weight -0.5). The positive arm is `input-1` through `h-a`; the negative arm
/// is `LOGISTIC(input-1)` through `h-b`, which feeds nothing else.
fn issue_creature() -> CreatureExport {
    parse_creature_json(
        r#"{
  "input":2,"output":1,"forwardOnly":true,
  "neurons":[
    {"type":"constant","uuid":"c","bias":1.0},
    {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"LOGISTIC"},
    {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-a"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
    {"weight":-0.5,"fromUUID":"c","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
    {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
  ]
}"#,
    )
    .expect("fixture parses")
}

fn outputs(creature: &CreatureExport, inputs: &[f32]) -> Vec<f32> {
    let mut net = compile_creature(creature).expect("creature compiles");
    net.activate(inputs, creature.output)
}

fn rewrite(uuid: &str, branch: SynapseType) -> StaticIfRewrite {
    StaticIfRewrite {
        uuid: uuid.to_string(),
        branch,
    }
}

fn assert_close(name: &str, actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{name}: expected {expected}, got {actual}"
    );
}

fn squash_of<'a>(creature: &'a CreatureExport, uuid: &str) -> Option<&'a str> {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .and_then(|n| n.squash.as_deref())
}

fn edges_into<'a>(creature: &'a CreatureExport, uuid: &str) -> Vec<&'a neat_core::SynapseExport> {
    creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == uuid)
        .collect()
}

#[test]
fn an_observation_condition_is_not_flattened_by_the_creature_alone() {
    let options = CleanupOptions {
        if_repair: IfRepair::Rewrite,
        splice_identity: false,
    };
    let outcome = cleanup_creature_with(&issue_creature(), options).unwrap();
    assert_eq!(squash_of(&outcome.creature, "if-1"), Some("IF"));
    assert!(outcome.static_if_neurons.is_empty());
}

#[test]
fn a_positive_corpus_decision_keeps_only_the_positive_arm() {
    let original = issue_creature();
    let decided = [rewrite("if-1", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();

    assert_eq!(squash_of(&outcome.creature, "if-1"), Some("IDENTITY"));
    assert!(outcome.removed_neurons.contains(&"h-b".to_string()));
    assert!(outcome.creature.neurons.iter().all(|n| n.uuid != "h-b"));
    for edge in edges_into(&outcome.creature, "if-1") {
        assert_ne!(edge.from_uuid, "input-0");
        assert_ne!(edge.from_uuid, "c");
        assert_ne!(edge.from_uuid, "h-b");
        assert!(
            matches!(
                parse_synapse_type(edge.synapse_type.as_deref()),
                SynapseType::Standard | SynapseType::Positive
            ),
            "a surviving edge still carries a condition or negative role"
        );
    }
    assert_eq!(outcome.static_if_neurons, decided.to_vec());
    assert!(outcome.changed);

    // Corpus: input-0 is always 2.0, so the selector is 2.0 - 0.5 = 1.5 > 0
    // and the output is the positive arm, h-a = input-1.
    for x1 in [-1.5_f32, -0.25, 0.0, 0.75, 2.0] {
        let record = [2.0, x1];
        let before = outputs(&original, &record);
        let after = outputs(&outcome.creature, &record);
        assert_close("matches the original", after[0], before[0]);
        assert_close("hand-derived", after[0], x1);
    }
}

/// The mirrored fixture: the selector is `input-0 - 0.5`, and the corpus keeps
/// it at or below zero, so the negative arm is the one ever taken.
#[test]
fn a_negative_corpus_decision_keeps_only_the_negative_arm_and_zero_takes_it() {
    let original = issue_creature();
    let decided = [rewrite("if-1", SynapseType::Negative)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();

    assert_eq!(squash_of(&outcome.creature, "if-1"), Some("IDENTITY"));
    assert!(outcome.removed_neurons.contains(&"h-a".to_string()));
    assert!(outcome.creature.neurons.iter().all(|n| n.uuid != "h-a"));
    assert_eq!(outcome.static_if_neurons, decided.to_vec());

    // input-0 = 0.5 gives selector 0.5 - 0.5 = 0.0 (the negative arm: zero is
    // not > 0); input-0 = -1.0 gives -1.5. Output = LOGISTIC(input-1):
    //   LOGISTIC(0) = 0.5, LOGISTIC(1) = 1 / (1 + e^-1) = 0.7310586.
    let cases = [
        ([0.5_f32, 0.0], 0.5_f32),
        ([0.5, 1.0], 0.731_058_6),
        ([-1.0, 0.0], 0.5),
        ([-1.0, 1.0], 0.731_058_6),
    ];
    for (record, expected) in cases {
        let before = outputs(&original, &record);
        let after = outputs(&outcome.creature, &record);
        assert_close("matches the original", after[0], before[0]);
        assert_close("hand-derived", after[0], expected);
    }
}

#[test]
fn splicing_removes_the_flattened_if_and_keeps_the_corpus_outputs() {
    let original = issue_creature();
    let decided = [rewrite("if-1", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, true).unwrap();

    assert!(outcome.spliced_neurons.contains(&"if-1".to_string()));
    assert!(outcome.creature.neurons.iter().all(|n| n.uuid != "if-1"));
    for x1 in [-1.5_f32, 0.0, 0.75] {
        let record = [2.0, x1];
        assert_close(
            "spliced output",
            outputs(&outcome.creature, &record)[0],
            outputs(&original, &record)[0],
        );
        // Hand-derived: output = input-1.
        assert_close("hand-derived", outputs(&outcome.creature, &record)[0], x1);
    }
}

#[test]
fn a_unknown_or_non_if_uuid_is_refused_and_an_if_is_accepted() {
    let creature = issue_creature();
    let err =
        flatten_corpus_decided_ifs(&creature, &[rewrite("nope", SynapseType::Positive)], false)
            .unwrap_err();
    assert!(matches!(&err, CorpusIfError::NotAnIf { uuid } if uuid == "nope"));

    let err =
        flatten_corpus_decided_ifs(&creature, &[rewrite("h-a", SynapseType::Positive)], false)
            .unwrap_err();
    assert!(matches!(&err, CorpusIfError::NotAnIf { uuid } if uuid == "h-a"));

    flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Positive)], false)
        .expect("the control names a real IF");
}

#[test]
fn a_non_branch_role_is_refused_and_a_branch_is_accepted() {
    let creature = issue_creature();
    let err =
        flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Condition)], false)
            .unwrap_err();
    assert!(matches!(
        &err,
        CorpusIfError::NotABranch { uuid, branch }
            if uuid == "if-1" && *branch == SynapseType::Condition
    ));
    flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Negative)], false)
        .expect("a branch is accepted");
}

#[test]
fn the_same_if_twice_is_refused_and_once_is_accepted() {
    let creature = issue_creature();
    let twice = [
        rewrite("if-1", SynapseType::Positive),
        rewrite("if-1", SynapseType::Positive),
    ];
    let err = flatten_corpus_decided_ifs(&creature, &twice, false).unwrap_err();
    assert!(matches!(&err, CorpusIfError::RepeatedIf { uuid } if uuid == "if-1"));
    flatten_corpus_decided_ifs(&creature, &twice[..1], false).expect("once is fine");
}

#[test]
fn a_claim_the_creature_itself_contradicts_is_refused() {
    // The only condition source is the constant `c` (bias 1, weight 1), so the
    // selector is 1.0 > 0 on every record: the creature decides Positive.
    let creature = parse_creature_json(
        r#"{
  "input":1,"output":1,"forwardOnly":true,
  "neurons":[
    {"type":"constant","uuid":"c","bias":1.0},
    {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-a"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"c","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
    {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
  ]
}"#,
    )
    .unwrap();
    let err =
        flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Negative)], false)
            .unwrap_err();
    assert!(matches!(
        &err,
        CorpusIfError::ContradictsCreature { uuid, claimed, decided }
            if uuid == "if-1"
                && *claimed == SynapseType::Negative
                && *decided == SynapseType::Positive
    ));
    flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Positive)], false)
        .expect("agreeing with the creature is accepted");
}

#[test]
fn an_unknown_squash_name_surfaces_as_a_cleanup_creature_error() {
    let with_squash = |name: &str| {
        let mut creature = issue_creature();
        for n in &mut creature.neurons {
            if n.uuid == "h-a" {
                n.squash = Some(name.to_string());
            }
        }
        creature
    };
    let decided = [rewrite("if-1", SynapseType::Positive)];

    // Naming the IF whose positive arm carries the bad squash, and naming the
    // bad neuron itself: both refused as the shared creature error.
    let broken = with_squash("NOT_A_SQUASH");
    for entry in [&decided[..], &[rewrite("h-a", SynapseType::Positive)][..]] {
        let err = flatten_corpus_decided_ifs(&broken, entry, false).unwrap_err();
        assert!(
            matches!(err, CorpusIfError::Cleanup(CleanupError::Creature(_))),
            "{err:?}"
        );
    }

    // Control: the same creature and entry with a squash that exists.
    flatten_corpus_decided_ifs(&with_squash("IDENTITY"), &decided, false)
        .expect("a known squash name is accepted");
}

#[test]
fn the_input_creature_is_left_unchanged() {
    let original = issue_creature();
    let snapshot = original.clone();
    flatten_corpus_decided_ifs(&original, &[rewrite("if-1", SynapseType::Positive)], true).unwrap();
    assert_eq!(original, snapshot);
}

#[test]
fn a_constant_declaring_if_is_not_an_if_and_is_refused() {
    // A constant emits its bias whatever squash it declares, so it is never an
    // IF: naming it in `decided` must be refused, not flattened.
    let mut creature = issue_creature();
    for n in &mut creature.neurons {
        if n.uuid == "c" {
            n.squash = Some("IF".to_string());
        }
    }
    let err = flatten_corpus_decided_ifs(&creature, &[rewrite("c", SynapseType::Positive)], false)
        .unwrap_err();
    assert!(matches!(&err, CorpusIfError::NotAnIf { uuid } if uuid == "c"));

    // Control: the same creature, naming the real IF, is accepted.
    flatten_corpus_decided_ifs(&creature, &[rewrite("if-1", SynapseType::Positive)], false)
        .expect("the real IF in the same creature is accepted");
}

/// One call decides two IFs. `if-1` selector = input-0 + 1 * c(bias 1) = input-0 + 1,
/// `if-2` selector likewise; the corpus keeps input-0 > 0, so both are positive.
/// `if-1` negative arm: h-n1 (from h-b, from h-c, from input-1) plus shared h-s.
#[test]
fn one_call_decides_two_ifs_and_the_cascade_removes_two_levels() {
    let original = parse_creature_json(
        r#"{
  "input":2,"output":2,"forwardOnly":true,
  "neurons":[
    {"type":"constant","uuid":"c","bias":1.0},
    {"type":"hidden","uuid":"h-c","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-s","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-p1","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-n2","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
    {"type":"hidden","uuid":"if-2","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"output-1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-c"},
    {"weight":1.0,"fromUUID":"h-c","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-s"},
    {"weight":2.0,"fromUUID":"input-1","toUUID":"h-p1"},
    {"weight":3.0,"fromUUID":"input-1","toUUID":"h-n2"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"c","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"h-p1","toUUID":"if-1","type":"positive"},
    {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"h-s","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-2","type":"condition"},
    {"weight":1.0,"fromUUID":"c","toUUID":"if-2","type":"condition"},
    {"weight":1.0,"fromUUID":"h-s","toUUID":"if-2","type":"positive"},
    {"weight":1.0,"fromUUID":"h-n2","toUUID":"if-2","type":"negative"},
    {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"},
    {"weight":1.0,"fromUUID":"if-2","toUUID":"output-1"}
  ]
}"#,
    )
    .expect("fixture parses");

    let decided = [
        rewrite("if-1", SynapseType::Positive),
        rewrite("if-2", SynapseType::Positive),
    ];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();
    let result = &outcome.creature;

    assert_eq!(squash_of(result, "if-1"), Some("IDENTITY"));
    assert_eq!(squash_of(result, "if-2"), Some("IDENTITY"));
    assert_eq!(outcome.static_if_neurons, decided.to_vec());

    // Two levels: h-b loses its only consumer, then h-c loses h-b.
    for gone in ["h-b", "h-c"] {
        assert!(
            outcome.removed_neurons.contains(&gone.to_string()),
            "{gone}"
        );
        assert!(result.neurons.iter().all(|n| n.uuid != gone), "{gone}");
    }
    // h-s still serves if-2's live positive arm, but no longer feeds if-1.
    assert!(result.neurons.iter().any(|n| n.uuid == "h-s"));
    assert!(
        edges_into(result, "if-1")
            .iter()
            .all(|e| e.from_uuid != "h-s")
    );
    assert!(
        edges_into(result, "if-2")
            .iter()
            .any(|e| e.from_uuid == "h-s")
    );

    // Hand-derived with input-0 = 1.0 (selectors 1 + 1 = 2 > 0, both positive):
    //   output-0 = if-1 positive arm = h-p1 = 2 * input-1
    //   output-1 = if-2 positive arm = h-s  = input-1
    for x1 in [-2.0_f32, -0.5, 0.0, 1.5, 4.0] {
        let record = [1.0, x1];
        let before = outputs(&original, &record);
        let after = outputs(result, &record);
        assert_close("output-0 matches the original", after[0], before[0]);
        assert_close("output-1 matches the original", after[1], before[1]);
        assert_close("output-0 hand-derived", after[0], 2.0 * x1);
        assert_close("output-1 hand-derived", after[1], x1);
    }
}

fn key(from: &str, to: &str, role: SynapseType) -> SynapseKey {
    SynapseKey {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        role,
    }
}

/// Apply `edit` to the one `issue_creature` edge `from -> if-1`.
fn with_if_edge(from: &str, edit: impl Fn(&mut neat_core::SynapseExport)) -> CreatureExport {
    let mut creature = issue_creature();
    let edge = creature
        .synapses
        .iter_mut()
        .find(|s| s.from_uuid == from && s.to_uuid == "if-1")
        .expect("fixture edge exists");
    edit(edge);
    creature
}

/// With `if-1` claimed Positive the flatten drops the condition edge
/// `input-0 -> if-1` and the dead-branch edge `h-b -> if-1`. A defect on either
/// is a defect in the creature as supplied, so it is refused with the cleanup's
/// own variant rather than erased by the flatten.
#[test]
fn a_dangling_endpoint_on_an_edge_the_flatten_drops_is_refused() {
    let decided = [rewrite("if-1", SynapseType::Positive)];
    for dropped in ["input-0", "h-b"] {
        let creature = with_if_edge(dropped, |s| s.from_uuid = "ghost".to_string());
        let err = flatten_corpus_decided_ifs(&creature, &decided, false).unwrap_err();
        assert!(
            matches!(
                &err,
                CorpusIfError::Cleanup(CleanupError::UnknownEndpoint { uuid }) if uuid == "ghost"
            ),
            "{dropped}: {err:?}"
        );
    }
    flatten_corpus_decided_ifs(&issue_creature(), &decided, false)
        .expect("control: the same creature with every endpoint listed is accepted");
}

#[test]
fn a_non_finite_weight_on_an_edge_the_flatten_drops_is_refused() {
    let decided = [rewrite("if-1", SynapseType::Positive)];
    for dropped in ["input-0", "h-b"] {
        for bad in [f64::NAN, f64::INFINITY] {
            let creature = with_if_edge(dropped, |s| s.weight = bad);
            let err = flatten_corpus_decided_ifs(&creature, &decided, false).unwrap_err();
            assert!(
                matches!(
                    &err,
                    CorpusIfError::Cleanup(CleanupError::NonFiniteWeight { from_uuid, to_uuid, weight })
                        if from_uuid == dropped && to_uuid == "if-1" && !weight.is_finite()
                ),
                "{dropped} {bad}: {err:?}"
            );
        }
    }
    flatten_corpus_decided_ifs(&issue_creature(), &decided, false)
        .expect("control: the same creature with finite weights is accepted");
}

/// The flatten's own edges come first, in the creature's synapse order, then
/// the cleanup's cascade.
#[test]
fn removed_synapses_lists_the_flatten_edges_then_the_cascade() {
    let decided = [rewrite("if-1", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&issue_creature(), &decided, false).unwrap();
    assert_eq!(
        outcome.removed_synapses,
        vec![
            // flatten_static_if: both condition edges and the negative arm.
            key("input-0", "if-1", SynapseType::Condition),
            key("c", "if-1", SynapseType::Condition),
            key("h-b", "if-1", SynapseType::Negative),
            // cleanup: h-b has lost its only consumer, so its feeder goes.
            key("input-1", "h-b", SynapseType::Standard),
        ]
    );
}

/// An output `IF` fed straight by three observations. After the flatten there
/// is nothing left for the cleanup to remove, so only the flatten changed the
/// creature, and `changed` must still say so.
#[test]
fn changed_is_true_when_only_the_flatten_changed_the_creature() {
    let original = parse_creature_json(
        r#"{
  "input":3,"output":1,"forwardOnly":true,
  "neurons":[
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IF"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"output-0","type":"condition"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"output-0","type":"positive"},
    {"weight":1.0,"fromUUID":"input-2","toUUID":"output-0","type":"negative"}
  ]
}"#,
    )
    .expect("fixture parses");
    let decided = [rewrite("output-0", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();

    assert!(outcome.changed);
    assert_ne!(outcome.creature, original);
    assert_eq!(squash_of(&outcome.creature, "output-0"), Some("IDENTITY"));
    assert!(outcome.removed_neurons.is_empty());
    // Hand-derived: input-0 = 1 > 0 on the corpus, output = input-1.
    for (x1, x2) in [(-2.0_f32, 5.0_f32), (0.0, -1.0), (3.5, 0.25)] {
        let record = [1.0, x1, x2];
        assert_close(
            "matches the original",
            outputs(&outcome.creature, &record)[0],
            outputs(&original, &record)[0],
        );
        assert_close("hand-derived", outputs(&outcome.creature, &record)[0], x1);
    }
}

/// `issue_creature` plus a second output fed by `if-2`, whose only condition
/// source is the constant `c` (bias 1, weight 1): selector 1 > 0 on every
/// record, so the cleanup flattens it to Positive without being asked.
#[test]
fn an_if_the_cleanup_flattens_itself_follows_the_callers_entries() {
    let original = parse_creature_json(
        r#"{
  "input":2,"output":2,"forwardOnly":true,
  "neurons":[
    {"type":"constant","uuid":"c","bias":1.0},
    {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"LOGISTIC"},
    {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
    {"type":"hidden","uuid":"if-2","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"output-1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-a"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
    {"weight":-0.5,"fromUUID":"c","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
    {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"c","toUUID":"if-2","type":"condition"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"if-2","type":"positive"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-2","type":"negative"},
    {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"},
    {"weight":1.0,"fromUUID":"if-2","toUUID":"output-1"}
  ]
}"#,
    )
    .expect("fixture parses");
    let decided = [rewrite("if-1", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();

    assert_eq!(
        outcome.static_if_neurons,
        vec![
            rewrite("if-1", SynapseType::Positive),
            rewrite("if-2", SynapseType::Positive),
        ]
    );
    assert_eq!(squash_of(&outcome.creature, "if-2"), Some("IDENTITY"));
    // Hand-derived with input-0 = 2.0: output-0 = h-a = input-1, output-1 =
    // if-2's positive arm = input-1.
    for x1 in [-1.0_f32, 0.0, 2.5] {
        let record = [2.0, x1];
        let before = outputs(&original, &record);
        let after = outputs(&outcome.creature, &record);
        assert_close("output-0 matches the original", after[0], before[0]);
        assert_close("output-1 matches the original", after[1], before[1]);
        assert_close("output-0 hand-derived", after[0], x1);
        assert_close("output-1 hand-derived", after[1], x1);
    }
}

/// `issue_creature` plus an un-named `if-3` with a varying condition
/// (`input-0`) and no negative arm. The cleanup runs under
/// `IfRepair::Rewrite`, so `if-3` keeps its `IF` squash and gets a zero-weight
/// negative support edge; it is never downgraded to `IDENTITY`.
#[test]
fn an_unnamed_role_short_if_is_repaired_exactly_not_downgraded() {
    let original = parse_creature_json(
        r#"{
  "input":2,"output":2,"forwardOnly":true,
  "neurons":[
    {"type":"constant","uuid":"c","bias":1.0},
    {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"LOGISTIC"},
    {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
    {"type":"hidden","uuid":"if-3","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"output-1","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-a"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
    {"weight":-0.5,"fromUUID":"c","toUUID":"if-1","type":"condition"},
    {"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
    {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-3","type":"condition"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"if-3","type":"positive"},
    {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"},
    {"weight":1.0,"fromUUID":"if-3","toUUID":"output-1"}
  ]
}"#,
    )
    .expect("fixture parses");
    let decided = [rewrite("if-1", SynapseType::Positive)];
    let outcome = flatten_corpus_decided_ifs(&original, &decided, false).unwrap();

    assert_eq!(squash_of(&outcome.creature, "if-3"), Some("IF"));
    assert!(outcome.downgraded_if_neurons.is_empty());
    assert!(
        outcome
            .restored_if_roles
            .iter()
            .any(|k| k.to_uuid == "if-3" && k.role == SynapseType::Negative),
        "{:?}",
        outcome.restored_if_roles
    );
    assert_eq!(outcome.static_if_neurons, decided.to_vec());
    // Hand-derived, input-0 = 2.0 on the corpus: output-0 = input-1; if-3's
    // selector is 2 > 0, so output-1 = input-1 too. input-0 = -1.0 is off the
    // corpus for if-1 but shows if-3 still decides: its empty negative arm is 0.
    for x1 in [-1.0_f32, 0.0, 2.5] {
        let record = [2.0, x1];
        let after = outputs(&outcome.creature, &record);
        assert_close("output-0 hand-derived", after[0], x1);
        assert_close("output-1 hand-derived", after[1], x1);
        let off = outputs(&outcome.creature, &[-1.0, x1]);
        assert_close("if-3 negative arm is still zero", off[1], 0.0);
        assert_close(
            "if-3 matches the original off the if-1 corpus",
            off[1],
            outputs(&original, &[-1.0, x1])[1],
        );
    }
}
