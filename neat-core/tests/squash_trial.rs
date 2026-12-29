//! Intelligent Design squash trial and paired-error verdict (Issue #918).
//!
//! Every expected value below is a literal derived by hand from the fixture,
//! never read back out of the code under test.

use neat_core::compact_tags::CompactionTags;
use neat_core::squash_trial::{
    NotComparable, ScoreContext, ScoredError, SquashTrialError, TrialEvidence, TrialVerdict,
    classify_trial, squash_trial,
};
use neat_core::topology_invariants::IfFault;
use neat_core::{
    Creature, CreatureExport, SynapseType, ValidateOptions, compile_creature, parse_creature_json,
};

fn creature(json: &str) -> CreatureExport {
    parse_creature_json(json).expect("test fixture parses")
}

fn outputs(creature: &CreatureExport, inputs: &[f32]) -> Vec<f32> {
    let mut net = compile_creature(creature).expect("creature compiles");
    net.activate(inputs, creature.output)
}

fn no_tags() -> CompactionTags {
    CompactionTags::default()
}

fn frozen(uuid: &str) -> CompactionTags {
    let mut tags = CompactionTags::default();
    tags.frozen_neurons.insert(uuid.to_string());
    tags
}

const CHAIN_JSON: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h-1","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
    {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
  ]
}"#;

#[test]
fn identity_to_relu_changes_only_that_squash_and_the_negative_response() {
    let parent = creature(CHAIN_JSON);
    let before = parent.clone();
    let trial = squash_trial(&parent, "h-1", "ReLU", &no_tags()).expect("trial is legal");

    assert_eq!(trial.previous_squash, "IDENTITY");
    assert_eq!(trial.next_squash, "ReLU");
    assert_eq!(trial.uuid, "h-1");
    assert_eq!(parent, before, "the input creature is never mutated");

    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("ReLU"));
    assert_eq!(trial.creature.neurons[1], before.neurons[1]);
    assert_eq!(trial.creature.synapses, before.synapses);
    assert!(trial.cleared_rows.is_empty());
    assert_eq!(trial.source_rows, vec![vec![0], vec![1]]);

    assert_eq!(outputs(&parent, &[-2.0]), vec![-2.0]);
    assert_eq!(outputs(&trial.creature, &[-2.0]), vec![0.0]);
    assert_eq!(outputs(&trial.creature, &[3.0]), vec![3.0]);
}

const IF_PAIR_JSON: &str = r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":3,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h-1","bias":0.0,"squash":"IF"},
    {"type":"hidden","uuid":"h-2","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1","type":"condition"},
    {"weight":0.5,"fromUUID":"input-1","toUUID":"h-1","type":"positive"},
    {"weight":0.25,"fromUUID":"input-1","toUUID":"h-1","type":"negative"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-2","type":"condition"},
    {"weight":0.5,"fromUUID":"input-1","toUUID":"h-2","type":"positive"},
    {"weight":0.25,"fromUUID":"input-2","toUUID":"h-2","type":"negative"},
    {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"},
    {"weight":1.0,"fromUUID":"h-2","toUUID":"output-0"}
  ]
}"#;

#[test]
fn leaving_if_clears_roles_and_sums_same_source_rows() {
    let parent = creature(IF_PAIR_JSON);
    let trial = squash_trial(&parent, "h-1", "TANH", &no_tags()).expect("trial is legal");

    assert_eq!(trial.previous_squash, "IF");
    assert_eq!(trial.cleared_rows, vec![0, 1, 2]);
    assert_eq!(
        trial.source_rows,
        vec![
            vec![0],
            vec![1, 2],
            vec![3],
            vec![4],
            vec![5],
            vec![6],
            vec![7]
        ]
    );

    let into_h1: Vec<_> = trial
        .creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == "h-1")
        .collect();
    assert_eq!(into_h1.len(), 2);
    assert!(into_h1.iter().all(|s| s.synapse_type.is_none()));
    let merged = into_h1
        .iter()
        .find(|s| s.from_uuid == "input-1")
        .expect("merged row");
    assert_eq!(merged.weight, 0.75);

    // The other IF neuron keeps all three roles.
    let into_h2: Vec<_> = trial
        .creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == "h-2")
        .map(|s| s.synapse_type.as_deref())
        .collect();
    assert_eq!(
        into_h2,
        vec![Some("condition"), Some("positive"), Some("negative")]
    );
}

/// A hidden IDENTITY neuron `h-1` fed by the given `(from, role)` rows.
fn hidden_fed_by(rows: &[(&str, Option<&str>)]) -> CreatureExport {
    let inward: String = rows
        .iter()
        .map(|(from, role)| {
            let role = role
                .map(|r| format!(r#","type":"{r}""#))
                .unwrap_or_default();
            format!(r#"{{"weight":1.0,"fromUUID":"{from}","toUUID":"h-1"{role}}},"#)
        })
        .collect();
    creature(&format!(
        r#"{{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":3,"output":1,
  "neurons":[
    {{"type":"hidden","uuid":"h-1","bias":0.0,"squash":"IDENTITY"}},
    {{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}}
  ],
  "synapses":[{inward}
    {{"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}}
  ]
}}"#
    ))
}

#[test]
fn entering_if_with_all_three_roles_is_accepted_and_keeps_roles() {
    let parent = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", Some("positive")),
        ("input-2", Some("negative")),
    ]);
    let trial = squash_trial(&parent, "h-1", "IF", &no_tags()).expect("complete IF is legal");
    assert_eq!(trial.creature.synapses, parent.synapses);
    assert!(trial.cleared_rows.is_empty());
    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("IF"));
}

#[test]
fn entering_if_with_two_inward_rows_is_refused() {
    let parent = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", Some("positive")),
    ]);
    let err = squash_trial(&parent, "h-1", "IF", &no_tags()).unwrap_err();
    assert!(
        matches!(
            err,
            SquashTrialError::IfRoles {
                ref uuid,
                fault: IfFault::TooFewInward { found: 2 }
            } if uuid == "h-1"
        ),
        "{err:?}"
    );
}

#[test]
fn entering_if_without_a_negative_role_is_refused_and_control_is_accepted() {
    let missing = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", Some("positive")),
        ("input-2", Some("positive")),
    ]);
    let err = squash_trial(&missing, "h-1", "IF", &no_tags()).unwrap_err();
    assert!(
        matches!(
            err,
            SquashTrialError::IfRoles {
                fault: IfFault::MissingNegative,
                ..
            }
        ),
        "{err:?}"
    );

    let complete = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", Some("positive")),
        ("input-2", Some("negative")),
    ]);
    let trial = squash_trial(&complete, "h-1", "IF", &no_tags()).expect("complete IF is legal");
    assert_eq!(trial.previous_squash, "IDENTITY");
    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("IF"));
    assert_eq!(trial.creature.synapses, complete.synapses);
}

#[test]
fn aggregate_target_clears_a_stale_role() {
    let parent = hidden_fed_by(&[("input-0", Some("condition")), ("input-1", None)]);
    let trial = squash_trial(&parent, "h-1", "MAXIMUM", &no_tags()).expect("aggregate is legal");
    assert_eq!(trial.cleared_rows, vec![0]);
    assert!(
        trial
            .creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == "h-1")
            .all(|s| s.synapse_type.is_none())
    );
}

#[test]
fn output_neuron_squash_may_change() {
    let parent = creature(CHAIN_JSON);
    let trial = squash_trial(&parent, "output-0", "LOGISTIC", &no_tags()).expect("legal");
    assert_eq!(trial.previous_squash, "IDENTITY");
    assert_eq!(
        trial.creature.neurons[1].squash.as_deref(),
        Some("LOGISTIC")
    );
}

#[test]
fn frozen_neuron_is_refused_and_unfrozen_control_is_accepted() {
    let parent = creature(CHAIN_JSON);
    let err = squash_trial(&parent, "h-1", "TANH", &frozen("h-1")).unwrap_err();
    assert!(
        matches!(err, SquashTrialError::Frozen { ref uuid } if uuid == "h-1"),
        "{err:?}"
    );
    let trial = squash_trial(&parent, "h-1", "TANH", &no_tags()).expect("unfrozen is legal");
    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("TANH"));
    assert_eq!(trial.creature.synapses, parent.synapses);
}

#[test]
fn changing_to_the_current_squash_is_not_a_trial() {
    let bare = creature(
        r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h-1","bias":0.0},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"TANH"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
    {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
  ]
}"#,
    );
    let err = squash_trial(&bare, "h-1", "IDENTITY", &no_tags()).unwrap_err();
    assert!(matches!(err, SquashTrialError::NoOp { .. }), "{err:?}");
    let err = squash_trial(&bare, "output-0", "TANH", &no_tags()).unwrap_err();
    assert!(matches!(err, SquashTrialError::NoOp { .. }), "{err:?}");
}

#[test]
fn constant_unknown_neuron_and_unknown_squash_are_refused() {
    let parent = creature(
        r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[
    {"type":"constant","uuid":"c-1","bias":1.0,"squash":"IDENTITY"},
    {"type":"hidden","uuid":"h-1","bias":0.0,"squash":"IDENTITY"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
    {"weight":1.0,"fromUUID":"h-1","toUUID":"output-0"}
  ]
}"#,
    );
    let err = squash_trial(&parent, "c-1", "TANH", &no_tags()).unwrap_err();
    assert!(
        matches!(err, SquashTrialError::NotSubstitutable { ref neuron_type, .. } if neuron_type == "constant"),
        "{err:?}"
    );
    let err = squash_trial(&parent, "nope", "TANH", &no_tags()).unwrap_err();
    assert!(
        matches!(err, SquashTrialError::UnknownNeuron { ref uuid } if uuid == "nope"),
        "{err:?}"
    );
    let err = squash_trial(&parent, "h-1", "NOT_A_SQUASH", &no_tags()).unwrap_err();
    assert!(
        matches!(err, SquashTrialError::UnknownSquash { ref name } if name == "NOT_A_SQUASH"),
        "{err:?}"
    );
    let trial = squash_trial(&parent, "h-1", "TANH", &no_tags()).expect("valid control");
    assert_eq!(trial.uuid, "h-1");
    assert_eq!(trial.previous_squash, "IDENTITY");
    assert_eq!(trial.next_squash, "TANH");
    assert_eq!(trial.creature.neurons[1].squash.as_deref(), Some("TANH"));
}

// --- classify_trial ---------------------------------------------------------

type Mutation = fn(&mut ScoreContext);

fn ctx() -> ScoreContext {
    ScoreContext {
        sample: "s".into(),
        cost: "c".into(),
        scorer: "m".into(),
        parent: "p".into(),
    }
}

fn scored(raw_error: f64) -> ScoredError {
    ScoredError {
        context: ctx(),
        raw_error,
    }
}

fn verdict(parent: f64, trial: f64, tol: f64) -> TrialVerdict {
    classify_trial(&scored(parent), &TrialEvidence::Scored(scored(trial)), tol)
}

#[test]
fn errors_within_tolerance_are_neutral() {
    assert_eq!(verdict(0.5, 0.5 + 5e-9, 1e-8), TrialVerdict::Neutral);
    assert_eq!(verdict(0.5, 0.75, 0.25), TrialVerdict::Neutral);
    assert_eq!(verdict(0.5, 0.25, 0.25), TrialVerdict::Neutral);
}

#[test]
fn lower_trial_error_improves_and_higher_is_worse() {
    assert_eq!(verdict(0.5, 0.4, 1e-8), TrialVerdict::Improved);
    assert_eq!(verdict(0.5, 0.6, 1e-8), TrialVerdict::Worse);
}

#[test]
fn zero_tolerance_demands_exact_equality_for_neutral() {
    assert_eq!(verdict(0.5, 0.5, 0.0), TrialVerdict::Neutral);
    assert_eq!(verdict(0.5, 0.5000001, 0.0), TrialVerdict::Worse);
}

#[test]
fn unscored_and_refused_trials_are_never_neutral() {
    let parent = scored(0.5);
    assert_eq!(
        classify_trial(&parent, &TrialEvidence::Unscored, 1.0),
        TrialVerdict::NotComparable(NotComparable::Unscored)
    );
    assert_eq!(
        classify_trial(&parent, &TrialEvidence::Refused, 1.0),
        TrialVerdict::NotComparable(NotComparable::Refused)
    );
}

#[test]
fn each_context_mismatch_is_named_and_identical_context_is_comparable() {
    let parent = scored(0.5);
    let cases: [(&'static str, Mutation); 4] = [
        ("sample", |c| c.sample = "other".into()),
        ("cost", |c| c.cost = "other".into()),
        ("scorer", |c| c.scorer = "other".into()),
        ("parent", |c| c.parent = "other".into()),
    ];
    for (field, mutate) in cases {
        let mut trial = scored(0.5);
        mutate(&mut trial.context);
        assert_eq!(
            classify_trial(&parent, &TrialEvidence::Scored(trial), 1e-8),
            TrialVerdict::NotComparable(NotComparable::ContextMismatch { field })
        );
    }
    assert_eq!(verdict(0.5, 0.5, 1e-8), TrialVerdict::Neutral);
}

#[test]
fn non_finite_errors_and_invalid_tolerances_are_not_comparable() {
    assert_eq!(
        verdict(f64::NAN, 0.5, 1e-8),
        TrialVerdict::NotComparable(NotComparable::NonFiniteError { side: "parent" })
    );
    assert_eq!(
        verdict(0.5, f64::INFINITY, 1e-8),
        TrialVerdict::NotComparable(NotComparable::NonFiniteError { side: "trial" })
    );
    for tol in [f64::NAN, -1.0, f64::INFINITY] {
        assert_eq!(
            verdict(0.5, 0.5, tol),
            TrialVerdict::NotComparable(NotComparable::InvalidTolerance)
        );
    }
}

// --- frozen synapses --------------------------------------------------------

fn frozen_edge(creature: &CreatureExport, index: usize) -> CompactionTags {
    let mut tags = CompactionTags::default();
    tags.frozen_synapses
        .insert(CompactionTags::synapse_key(&creature.synapses[index]));
    tags
}

#[test]
fn leaving_if_is_refused_when_a_typed_inward_synapse_is_frozen() {
    let parent = creature(IF_PAIR_JSON);
    let err = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 1)).unwrap_err();
    assert!(
        matches!(
            err,
            SquashTrialError::FrozenSynapse { ref from_uuid, ref to_uuid }
                if from_uuid == "input-1" && to_uuid == "h-1"
        ),
        "{err:?}"
    );
}

#[test]
fn a_frozen_synapse_elsewhere_does_not_block_the_trial() {
    let parent = creature(IF_PAIR_JSON);
    // Row 4 is the positive row into the other IF neuron, `h-2`.
    let trial = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 4))
        .expect("a frozen edge into h-2 does not block a trial on h-1");
    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("TANH"));
    // Same lineage as the untagged trial: rows 0..=2 into h-1 cleared, rows 1
    // and 2 (both from input-1) summed, and the frozen row 4 left untouched.
    assert_eq!(trial.cleared_rows, vec![0, 1, 2]);
    assert_eq!(
        trial.source_rows,
        vec![
            vec![0],
            vec![1, 2],
            vec![3],
            vec![4],
            vec![5],
            vec![6],
            vec![7]
        ]
    );
    // Merging rows 1 and 2 shifts original row 4 to retained index 3.
    let row4 = &trial.creature.synapses[3];
    assert_eq!(
        (
            row4.from_uuid.as_str(),
            row4.to_uuid.as_str(),
            row4.synapse_type.as_deref(),
            row4.weight
        ),
        ("input-1", "h-2", Some("positive"), 0.5)
    );
}

#[test]
fn a_frozen_untyped_unduplicated_inward_synapse_is_not_rewritten() {
    let parent = creature(CHAIN_JSON);
    let trial = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 0))
        .expect("nothing to clear or merge");
    assert_eq!(trial.creature.synapses, parent.synapses);
}

fn frozen_synapse_refusal(err: SquashTrialError) -> (String, String) {
    match err {
        SquashTrialError::FrozenSynapse { from_uuid, to_uuid } => (from_uuid, to_uuid),
        other => panic!("expected FrozenSynapse, got {other:?}"),
    }
}

#[test]
fn a_frozen_untyped_row_merged_with_a_same_source_typed_row_is_refused() {
    // Row 1 carries no role, so clearing does not touch it; it is rewritten
    // only because row 2 (same source, role cleared) is summed into it.
    let parent = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", None),
        ("input-1", Some("negative")),
    ]);
    let err = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 1)).unwrap_err();
    assert_eq!(
        frozen_synapse_refusal(err),
        ("input-1".to_string(), "h-1".to_string())
    );
}

#[test]
fn a_frozen_typed_row_is_refused_while_its_untyped_sibling_is_not_frozen() {
    let parent = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", None),
        ("input-1", Some("negative")),
    ]);
    let err = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 2)).unwrap_err();
    assert_eq!(
        frozen_synapse_refusal(err),
        ("input-1".to_string(), "h-1".to_string())
    );
}

#[test]
fn a_frozen_typed_row_with_no_same_source_sibling_is_refused_for_its_role() {
    // Row 0 is never merged (only source input-0); it is rewritten only
    // because its `condition` role is cleared.
    let parent = hidden_fed_by(&[
        ("input-0", Some("condition")),
        ("input-1", None),
        ("input-1", Some("negative")),
    ]);
    let err = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 0)).unwrap_err();
    assert_eq!(
        frozen_synapse_refusal(err),
        ("input-0".to_string(), "h-1".to_string())
    );

    // Control: unfrozen, the same trial clears rows 0 and 2 and sums 1 + 2.
    let trial = squash_trial(&parent, "h-1", "TANH", &no_tags()).expect("unfrozen is legal");
    assert_eq!(trial.cleared_rows, vec![0, 2]);
    assert_eq!(trial.source_rows, vec![vec![0], vec![1, 2], vec![3]]);
}

// --- alias no-ops -----------------------------------------------------------

/// `CHAIN_JSON` with `h-1` carrying the given squash name.
fn chain_with_hidden_squash(squash: &str) -> CreatureExport {
    creature(&CHAIN_JSON.replacen(
        r#""uuid":"h-1","bias":0.0,"squash":"IDENTITY""#,
        &format!(r#""uuid":"h-1","bias":0.0,"squash":"{squash}""#),
        1,
    ))
}

#[test]
fn an_alias_rename_of_the_current_squash_is_not_a_trial() {
    for (current, alias) in [
        ("RELU", "ReLU"),
        ("ReLU", "RELU"),
        ("CLIPPED", "HARD_TANH"),
        ("SINUSOID", "SINE"),
        ("INVERSE", "COMPLEMENT"),
        ("SOFTMAX", "LOGISTIC"),
        ("LOGISTIC", "SOFTMAX"),
    ] {
        let parent = chain_with_hidden_squash(current);
        assert_eq!(parent.neurons[0].squash.as_deref(), Some(current));
        let err = squash_trial(&parent, "h-1", alias, &no_tags()).unwrap_err();
        assert!(
            matches!(
                err,
                SquashTrialError::NoOp { ref uuid, ref squash } if uuid == "h-1" && squash == alias
            ),
            "{current} -> {alias}: {err:?}"
        );
    }
}

#[test]
fn a_legacy_alias_may_still_change_to_a_different_squash() {
    let parent = chain_with_hidden_squash("RELU");
    let trial = squash_trial(&parent, "h-1", "TANH", &no_tags()).expect("RELU -> TANH is legal");
    assert_eq!(trial.previous_squash, "RELU");
    assert_eq!(trial.next_squash, "TANH");
    assert_eq!(trial.creature.neurons[0].squash.as_deref(), Some("TANH"));
    // ReLU(-2) = 0, tanh(-2) = -0.9640276; the output neuron is IDENTITY.
    assert_eq!(outputs(&parent, &[-2.0]), vec![0.0]);
    let tanh = outputs(&trial.creature, &[-2.0]);
    assert!((tanh[0] - (-2.0f32).tanh()).abs() < 1e-6, "{tanh:?}");
}

/// An `IF` that hears `input-0` twice, in a creature with something in every
/// place that the export has no field for.
const WHOLE: &str = r#"{"input":3,"output":1,
"neurons":[
  {"type":"hidden","uuid":"h-1","bias":0.5,"squash":"IF","tags":[{"name":"found","value":"here"}]},
  {"type":"output","uuid":"output-0","bias":0,"squash":"TANH"}],
"synapses":[
  {"weight":0.25,"fromUUID":"input-0","toUUID":"h-1","type":"positive","tags":[{"name":"a","value":"1"}]},
  {"weight":0.5,"fromUUID":"input-0","toUUID":"h-1","type":"condition","tags":[{"name":"a","value":"1"},{"name":"b","value":"2"}]},
  {"weight":2,"fromUUID":"input-1","toUUID":"h-1","type":"negative","tags":[{"name":"c","value":"3"}]},
  {"weight":1,"fromUUID":"h-1","toUUID":"output-0","tags":[{"name":"d","value":"4"}]}],
"tags":[{"name":"score","value":"0.9"}],
"memetic":{"generation":3,"score":0.5,"biases":{"h-1":0.1},"weights":[{"fromUUID":"input-0","toUUID":"h-1","weight":0.2}]}}"#;

#[test]
fn a_whole_creature_keeps_the_rest_when_a_neuron_leaves_if() {
    let mut creature = Creature::from_json(WHOLE).expect("a valid creature");
    let record = creature.memetic().cloned();
    let previous = creature.substitute_squash("h-1", "GELU");
    assert_eq!(previous.expect("it is allowed"), "IF");

    let standard = SynapseType::Standard;
    let rows = &creature.structure().synapses;
    let into: Vec<_> = rows.iter().filter(|s| s.to_uuid == "h-1").collect();
    assert_eq!(into.len(), 2);
    assert!(into.iter().all(|s| s.synapse_type.is_none()));
    assert_eq!(
        (into[0].from_uuid.as_str(), into[0].weight),
        ("input-0", 0.75)
    );

    let tags = |from, to, name| {
        let tags = creature.synapse_tags(from, to, standard);
        tags.expect("the synapse is there").get(name)
    };
    assert_eq!(tags("input-0", "h-1", "a"), Some("1"));
    assert_eq!(tags("input-0", "h-1", "b"), Some("2"));
    assert_eq!(tags("input-1", "h-1", "c"), Some("3"));
    assert_eq!(tags("h-1", "output-0", "d"), Some("4"));
    let both = creature.synapse_tags("input-0", "h-1", standard);
    assert_eq!(both.expect("the merged synapse").as_slice().len(), 2);

    let neuron = &creature.structure().neurons[0];
    assert_eq!(neuron.squash.as_deref(), Some("GELU"));
    assert_eq!(neuron.bias, 0.5);
    let found = creature
        .neuron_tags("h-1")
        .and_then(|tags| tags.get("found"));
    assert_eq!(found, Some("here"));
    assert_eq!(creature.tags().get("score"), Some("0.9"));
    assert_eq!(creature.memetic(), record.as_ref());
    let forward_only = ValidateOptions {
        forward_only: true,
        ..ValidateOptions::default()
    };
    creature.validate(&forward_only).expect("it is still valid");
}

#[test]
fn a_refused_substitution_leaves_the_whole_creature_alone() {
    let whole = Creature::from_json(WHOLE).expect("a valid creature");
    let mut creature = whole.clone();
    let refused = creature.substitute_squash("output-0", "IF");
    assert!(matches!(refused, Err(SquashTrialError::IfRoles { .. })));
    assert_eq!(creature, whole);

    // The marks on the creature itself count.
    creature
        .set_synapse_frozen("input-1", "h-1", SynapseType::Negative, true)
        .expect("the synapse is there");
    let refused = creature.substitute_squash("h-1", "GELU");
    assert!(matches!(
        refused,
        Err(SquashTrialError::FrozenSynapse { .. })
    ));
    creature
        .set_neuron_frozen("h-1", true)
        .expect("the neuron is there");
    let refused = creature.substitute_squash("h-1", "GELU");
    assert!(matches!(refused, Err(SquashTrialError::Frozen { .. })));
}
