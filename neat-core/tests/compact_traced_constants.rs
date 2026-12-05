//! Frozen NEAT-AI-Examples #899 constant-folding behaviour.
use neat_core::compact_traced_constants::{TracedConstant, fold_traced_constants};
use neat_core::{CreatureExport, compile_creature};
use serde_json::json;

fn fixture() -> CreatureExport {
    // Same biases/edges as buildPruningParityCreature in Examples at 1d8a462.
    let neurons = [
        ("h2", 0.5),
        ("h3", 0.125),
        ("h4", -0.75),
        ("output-0", 0.25),
        ("output-1", -0.5),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (uuid, bias))| {
        json!({
            "uuid": uuid, "type": if i < 3 { "hidden" } else { "output" },
            "bias": bias, "squash": "IDENTITY"
        })
    })
    .collect::<Vec<_>>();
    let edges = [
        ("input-0", "h2", 0.0),
        ("input-0", "h3", 2.0),
        ("h2", "h3", 0.5),
        ("h2", "h4", 1.0),
        ("h3", "output-0", 0.5),
        ("h2", "output-0", 2.0),
        ("h4", "output-0", -1.0),
        ("input-1", "output-1", 0.25),
        ("h3", "output-1", -1.0),
        ("h4", "output-1", 2.0),
        ("h2", "output-1", -0.5),
    ]
    .into_iter()
    .map(|(from, to, weight)| json!({"fromUUID":from,"toUUID":to,"weight":weight}))
    .collect::<Vec<_>>();
    serde_json::from_value(json!({"input":2,"output":2,"forwardOnly":true,
        "neurons":neurons,"synapses":edges}))
    .unwrap()
}

fn constants() -> Vec<TracedConstant> {
    vec![
        TracedConstant {
            uuid: "h4".into(),
            constant_output: -0.25,
        },
        TracedConstant {
            uuid: "h2".into(),
            constant_output: 0.5,
        },
    ]
}

#[test]
fn batch_fold_preserves_chained_values_reports_and_unselected_neurons() {
    let original = fixture();
    let result = fold_traced_constants(&original, &constants()).unwrap();
    assert_eq!(
        result
            .creature
            .neurons
            .iter()
            .map(|n| (n.uuid.as_str(), n.bias))
            .collect::<Vec<_>>(),
        vec![("h3", 0.375), ("output-0", 1.5), ("output-1", -1.25)]
    );
    assert_eq!(result.creature.synapses.len(), 4);
    assert_eq!(
        result
            .records
            .iter()
            .map(|r| (
                r.uuid.as_str(),
                r.constant_output,
                r.bias_fold_targets
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>(),
        vec![
            ("h2", 0.5, vec!["h3", "h4", "output-0", "output-1"]),
            ("h4", -0.25, vec!["output-0", "output-1"])
        ]
    );
    let mut network = compile_creature(&result.creature).unwrap();
    for [x, y] in [[0.0, -1.0], [0.5, 0.5], [-0.5, 1.0]] {
        assert_eq!(
            network.activate(&[x, y], 2),
            vec![1.6875 + x, -1.625 - 2.0 * x + 0.25 * y]
        );
    }
    assert_eq!(original, fixture());
    assert_eq!(
        fold_traced_constants(&result.creature, &[])
            .unwrap()
            .creature,
        result.creature
    );
}

#[test]
fn supplied_trace_value_is_not_recomputed_or_rounded_to_f32() {
    let original = fixture();
    let value = 0.5000000000000001;
    let result = fold_traced_constants(
        &original,
        &[TracedConstant {
            uuid: "h2".into(),
            constant_output: value,
        }],
    )
    .unwrap();
    assert_eq!(result.creature.neurons[0].bias, 0.125 + 0.5 * value);
    assert_eq!(result.records[0].constant_output, value);
}

#[test]
fn duplicate_nominations_use_last_value_and_do_not_duplicate_reports() {
    let original = fixture();
    let result = fold_traced_constants(
        &original,
        &[
            TracedConstant {
                uuid: "h2".into(),
                constant_output: 10.0,
            },
            TracedConstant {
                uuid: "h2".into(),
                constant_output: 0.5,
            },
        ],
    )
    .unwrap();
    assert_eq!(result.records.len(), 1);
    assert_eq!(result.records[0].constant_output, 0.5);
    assert_eq!(result.creature.neurons[0].bias, 0.375);
    assert_eq!(result.creature.neurons[1].bias, -0.25);
}

#[test]
fn invalid_trace_and_unsupported_graphs_refuse_without_changing_input() {
    for uuid in ["input-0", "output-0", "missing"] {
        assert!(
            fold_traced_constants(
                &fixture(),
                &[TracedConstant {
                    uuid: uuid.into(),
                    constant_output: 0.5
                }]
            )
            .is_err()
        );
    }
    let mut bad = constants();
    bad[0].constant_output = f64::NAN;
    assert!(fold_traced_constants(&fixture(), &bad).is_err());
    let mut recurrent = fixture();
    recurrent.synapses[0].from_uuid = "h3".into();
    assert!(fold_traced_constants(&recurrent, &constants()).is_err());
    let mut aggregate = fixture();
    aggregate.neurons[3].squash = Some("MAXIMUM".into());
    assert!(fold_traced_constants(&aggregate, &constants()).is_err());
    let mut overflow = fixture();
    overflow.synapses[2].weight = f64::MAX;
    let before = overflow.clone();
    assert!(
        fold_traced_constants(
            &overflow,
            &[TracedConstant {
                uuid: "h2".into(),
                constant_output: 2.0
            }]
        )
        .is_err()
    );
    assert_eq!(overflow, before);
}

#[test]
fn json_dispatch_preserves_batch_values_and_original_target_reports() {
    let original = fixture();
    let request = json!({"mode":"tracedConstants","creature":original,"constants":constants()});
    let answer: serde_json::Value =
        serde_json::from_str(&neat_core::compact_creature_json(&request.to_string())).unwrap();
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["outcome"], "changed");
    assert_eq!(
        answer["records"],
        json!([
            {"uuid":"h2","constantOutput":0.5,"biasFoldTargets":["h3","h4","output-0","output-1"]},
            {"uuid":"h4","constantOutput":-0.25,"biasFoldTargets":["output-0","output-1"]}
        ])
    );
    let candidate: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_eq!(
        candidate,
        fold_traced_constants(&original, &constants())
            .unwrap()
            .creature
    );
}
