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
use neat_core::{CreatureExport, compile_creature, parse_creature_json};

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
    assert!(squash_trial(&complete, "h-1", "IF", &no_tags()).is_ok());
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
    assert!(squash_trial(&parent, "h-1", "TANH", &no_tags()).is_ok());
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
    assert!(squash_trial(&parent, "h-1", "TANH", &no_tags()).is_ok());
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
    assert!(squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 4)).is_ok());
}

#[test]
fn a_frozen_untyped_unduplicated_inward_synapse_is_not_rewritten() {
    let parent = creature(CHAIN_JSON);
    let trial = squash_trial(&parent, "h-1", "TANH", &frozen_edge(&parent, 0))
        .expect("nothing to clear or merge");
    assert_eq!(trial.creature.synapses, parent.synapses);
}
