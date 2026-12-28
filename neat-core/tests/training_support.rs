//! What a training run is set up with: how deep each neuron is, the connections it
//! tries, and its settings (NEAT-AI#4488).
//!
//! `golden/training_support.md` says where the recorded answers are from.

use neat_core::depth::Edge;
use neat_core::synthetic_connections::{DEFAULT_MAX_PER_TARGET, UNTRAINED_THRESHOLD};
use neat_core::{
    Creature, GradientOrthogonalisation, LayerBucket, LearningRateStrategy, TrainingConfig,
    TrainingConfigError, TrainingOptions, Wiring, WiringError, synthetic_connections,
    synthetic_connections_json, training_config_json, untrained_connections,
};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/training_support.json");

fn recorded(rows: &str) -> Vec<Value> {
    let mut recorded: Value = serde_json::from_str(RECORDED).unwrap();
    serde_json::from_value(recorded[rows].take()).unwrap()
}

fn numbers(value: &Value) -> Vec<usize> {
    serde_json::from_value(value.clone()).unwrap()
}

/// A recorded creature, as NEAT-AI saves it.
fn creature_json(row: &Value) -> Value {
    let count = |key: &str| row[key].as_u64().unwrap() as usize;
    let neurons = row["neurons"].as_array().unwrap();
    let first_output = count("input") + neurons.len() - count("output");
    let name = |index: usize| match index {
        input if input < count("input") => format!("input-{input}"),
        output if output >= first_output => format!("output-{}", output - first_output),
        _ => format!("n{index}"),
    };
    let neurons = neurons.iter().enumerate().map(|(index, neuron)| {
        let uuid = name(count("input") + index);
        let mut saved = json!({ "type": neuron[0], "uuid": uuid, "bias": 0.5 });
        if neuron[0] != "constant" {
            saved["squash"] = neuron[1].clone();
        }
        if neuron[2] == true {
            saved["frozen"] = json!(true);
        }
        saved
    });
    let synapses = row["edges"].as_array().unwrap().iter().map(|edge| {
        let end = |side: usize| name(edge[side].as_u64().unwrap() as usize);
        let mut saved = json!({ "fromUUID": end(0), "toUUID": end(1), "weight": 0.5 });
        if let Some(role) = edge.get(2) {
            saved["type"] = role.clone();
        }
        saved
    });
    json!({
        "input": row["input"],
        "output": row["output"],
        "forwardOnly": row["forwardOnly"],
        "neurons": neurons.collect::<Vec<_>>(),
        "synapses": synapses.collect::<Vec<_>>(),
    })
}

fn creature(row: &Value) -> Creature {
    Creature::from_json(&creature_json(row).to_string()).unwrap()
}

/// The wiring of a recorded creature from its columns, as WASM is called.
fn wiring_from_columns(row: &Value) -> Wiring {
    let constant = row["neurons"].as_array().unwrap().iter();
    let constant = constant.map(|neuron| u8::from(neuron[0] == "constant"));
    let mut source_only = vec![1; row["input"].as_u64().unwrap() as usize];
    source_only.extend(constant);
    let edges = row["edges"].as_array().unwrap();
    // Backwards, as the order of the connections does not matter.
    let end = |side: usize| edges.iter().rev().map(move |edge| edge[side].as_u64());
    let end = |side: usize| end(side).map(|index| index.unwrap() as u32).collect();
    let (from, to): (Vec<u32>, Vec<u32>) = (end(0), end(1));
    let outputs = row["output"].as_u64().unwrap() as u32;
    Wiring::from_columns(&source_only, outputs, &from, &to).unwrap()
}

#[test]
fn every_neuron_is_as_deep_as_in_typescript() {
    for row in recorded("creatures") {
        let wiring = Wiring::from(&creature(&row));
        assert_eq!(wiring, wiring_from_columns(&row), "{row}");
        assert_eq!(wiring.depths(), numbers(&row["depths"]), "{row}");
        assert_eq!(wiring.neurons(), wiring.depths().len());
    }
}

#[test]
fn every_serial_chain_is_the_one_typescript_found() {
    for row in recorded("creatures") {
        let chains = Wiring::from(&creature(&row)).serial_chains();
        let recorded = row["chains"].as_array().unwrap();
        assert_eq!(chains.len(), recorded.len(), "{row}");
        for (chain, recorded) in chains.iter().zip(recorded) {
            assert_eq!(json!(chain.start_depth), recorded[0], "{row}");
            assert_eq!(chain.members, numbers(&recorded[1]), "{row}");
            let last = *chain.members.last().unwrap();
            assert_eq!(json!(chain.end_depth()), row["depths"][last], "{row}");
        }
    }
}

#[test]
fn a_chain_stops_where_the_next_neuron_does_not_hear_the_last() {
    // Input 0 feeds 1, which feeds 2 and the output 3. Nothing hears 2.
    let source_only = vec![true, false, false, false];
    let wiring = Wiring::new(source_only, 1, vec![(0, 1), (1, 2), (1, 3)]).unwrap();
    assert_eq!(wiring.depths(), [0, 1, 2, 3]);
    let chains = wiring.serial_chains();
    assert_eq!(chains.len(), 1);
    assert_eq!((chains[0].start_depth, chains[0].end_depth()), (1, 2));
    assert_eq!(chains[0].members, [1, 2]);
}

#[test]
fn a_repeated_connection_is_one() {
    let wiring = |edges| Wiring::new(vec![true, false, false], 1, edges).unwrap();
    let once = wiring(vec![(0, 1), (1, 2)]);
    assert_eq!(wiring(vec![(1, 2), (0, 1), (1, 2)]), once);
}

#[test]
fn every_neuron_is_in_the_bucket_typescript_put_it_in() {
    for row in recorded("creatures") {
        let wiring = Wiring::from(&creature(&row));
        let letters = (0..wiring.neurons()).map(|index| match wiring.layer_bucket(index) {
            LayerBucket::InputAdjacent => 'I',
            LayerBucket::Mid => 'M',
            LayerBucket::OutputAdjacent => 'O',
            other => panic!("{other:?}"),
        });
        assert_eq!(json!(letters.collect::<String>()), row["buckets"], "{row}");
    }
}

#[test]
fn a_bucket_has_one_name_everywhere() {
    for (bucket, name) in [
        (LayerBucket::InputAdjacent, "input-adjacent"),
        (LayerBucket::Mid, "mid"),
        (LayerBucket::OutputAdjacent, "output-adjacent"),
    ] {
        assert_eq!(bucket.name(), name);
        assert_eq!(serde_json::to_value(bucket).unwrap(), name);
    }
}

#[test]
fn wiring_that_cannot_be_is_refused() {
    let columns = |source_only: &[u8], outputs, from: &[u32], to: &[u32]| {
        Wiring::from_columns(source_only, outputs, from, to)
    };
    let cases = [
        (
            columns(&[1, 0], 3, &[], &[]),
            WiringError::TooManyOutputs {
                outputs: 3,
                neurons: 2,
            },
            "3 outputs, but only 2 neurons",
        ),
        (
            columns(&[1, 0], 1, &[0, 0], &[1, 2]),
            WiringError::NoSuchNeuron {
                edge: (0, 2),
                neurons: 2,
            },
            "a connection from neuron 0 to neuron 2, but only 2 neurons",
        ),
        (
            columns(&[1, 0], 1, &[2], &[1]),
            WiringError::NoSuchNeuron {
                edge: (2, 1),
                neurons: 2,
            },
            "a connection from neuron 2 to neuron 1, but only 2 neurons",
        ),
        (
            columns(&[1, 1, 0], 1, &[0, 0], &[2, 1]),
            WiringError::IntoSourceOnly { edge: (0, 1) },
            "a connection from neuron 0 into neuron 1, an input or a constant",
        ),
        (
            columns(&[1, 0], 1, &[0], &[]),
            WiringError::UnpairedEnds {
                sources: 1,
                targets: 0,
            },
            "1 connection sources, but 0 targets",
        ),
    ];
    for (answer, refused, message) in cases {
        let error = answer.unwrap_err();
        assert_eq!(error, refused);
        assert_eq!(error.to_string(), message);
    }
    assert!(columns(&[], 0, &[], &[]).unwrap().depths().is_empty());
    assert_eq!(columns(&[1, 0], 2, &[], &[]).unwrap().neurons(), 2);
}

#[test]
fn the_connections_to_try_are_the_ones_typescript_chose() {
    for row in recorded("creatures") {
        let saved = creature_json(&row);
        for case in row["synthetic"].as_array().unwrap() {
            let limit = &case["maxPerTarget"];
            let limit_or_default = limit
                .as_u64()
                .map_or(DEFAULT_MAX_PER_TARGET, |limit| limit as usize);
            let chosen = synthetic_connections(&creature(&row), limit_or_default);
            let edges: Vec<Edge> = serde_json::from_value(case["connections"].clone()).unwrap();
            assert_eq!(chosen.edges, edges, "limit {limit}: {row}");
            assert_eq!(
                json!(chosen.skipped),
                case["skipped"],
                "limit {limit}: {row}"
            );

            let mut request = json!({ "creature": saved });
            if !limit.is_null() {
                request["maxPerTarget"] = limit.clone();
            }
            let answer = synthetic_connections_json(&request.to_string());
            let answer: Value = serde_json::from_str(&answer).unwrap();
            let expected = json!({
                "ok": true, "connections": case["connections"], "skipped": case["skipped"],
            });
            assert_eq!(answer, expected, "limit {limit}: {row}");
        }
    }
}

/// A forward-only creature goes by the order of its neurons, which need not be
/// the order of their depths (NEAT-AI#4523).
#[test]
fn a_forward_only_creature_is_given_no_connection_backwards() {
    // Hidden 1, 2 and 4 hear the input. Hidden 3 hears 1, so it is deeper than 4.
    let creature = |forward_only: bool| {
        creature(&json!({
            "input": 1, "output": 1, "forwardOnly": forward_only,
            "neurons": [
                ["hidden", "TANH"], ["hidden", "TANH"], ["hidden", "TANH"], ["hidden", "TANH"],
                ["output", "IDENTITY"],
            ],
            "edges": [[0, 1], [0, 2], [0, 4], [1, 3], [2, 5], [3, 5], [4, 5]],
        }))
    };
    let chosen = |forward_only: bool, limit| {
        let chosen = synthetic_connections(&creature(forward_only), limit);
        (chosen.edges, chosen.skipped)
    };
    assert_eq!(chosen(false, 0), (vec![(2, 3), (4, 3)], 0));
    assert_eq!(chosen(true, 0), (vec![(2, 3)], 0));
    // One that cannot be made is not one the limit kept out.
    assert_eq!(chosen(false, 1), (vec![(2, 3)], 1));
    assert_eq!(chosen(true, 1), (vec![(2, 3)], 0));
}

#[test]
fn a_request_for_connections_that_cannot_be_read_says_why() {
    let row = &recorded("creatures")[1];
    let mut dangling = creature_json(row);
    dangling["synapses"][0]["fromUUID"] = json!("nobody");
    for (request, class, malformed) in [
        ("{", "ValidationError", true),
        (r#"{ "creature": {}, "limit": 1 }"#, "ValidationError", true),
        (
            &json!({ "creature": dangling }).to_string(),
            "AssertionError",
            false,
        ),
    ] {
        let answer: Value = serde_json::from_str(&synthetic_connections_json(request)).unwrap();
        assert_eq!(answer["ok"], false, "{request}");
        assert_eq!(answer["failure"]["class"], class, "{answer}");
        assert_eq!(answer["failure"]["malformed"], malformed, "{answer}");
        assert_ne!(answer["failure"]["message"], "", "{answer}");
    }
}

#[test]
fn a_weight_at_the_threshold_is_untrained() {
    let weights = [
        0.0,
        -0.0,
        1e-7,
        -1e-7,
        1.1e-7,
        -1.1e-7,
        0.5,
        f64::NAN,
        f64::NEG_INFINITY,
    ];
    assert_eq!(
        untrained_connections(&weights, UNTRAINED_THRESHOLD),
        [0, 1, 2, 3, 7]
    );
    assert_eq!(
        untrained_connections(&weights, 0.5),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert!(untrained_connections(&[], 1.0).is_empty());
}

/// Equal as numbers: JavaScript writes `1` for what Rust writes `1.0`.
fn assert_same_config(got: &Value, want: &Value, label: &Value) {
    let (got, want) = (got.as_object().unwrap(), want.as_object().unwrap());
    assert_eq!(got.len(), want.len(), "{label}");
    for (key, want) in want {
        match want.as_f64() {
            Some(want) => assert_eq!(got[key].as_f64(), Some(want), "{key}: {label}"),
            None => assert_eq!(&got[key], want, "{key}: {label}"),
        }
    }
}

#[test]
fn the_settings_are_the_ones_typescript_made() {
    for row in recorded("configs") {
        let mut used = 0;
        let answer = training_config_json(&row["options"].to_string(), || {
            used += 1;
            Ok(row["draw"].as_f64().unwrap())
        });
        let answer: Value = serde_json::from_str(&answer).unwrap();
        if let Some(message) = row.get("message") {
            let failure = json!({ "reason": row["reason"], "message": message });
            assert_eq!(answer, json!({ "ok": false, "failure": failure }));
            assert_eq!(used, 0, "{row}");
            continue;
        }
        assert_eq!(answer["ok"], true, "{answer} {row}");
        assert_same_config(&answer["config"], &row["config"], &row);
        assert_eq!(json!(used), row["used"], "{row}");
    }
}

#[test]
fn options_that_cannot_be_used_say_why() {
    let answer = |options: &str| -> Value {
        let answer = training_config_json(options, || Err("no numbers left".to_owned()));
        serde_json::from_str(&answer).unwrap()
    };
    for (options, start) in [
        ("[]", "invalid type: sequence"),
        (
            r#"{ "dropoutRate": 0, "learningRate": "fast" }"#,
            "learningRate: invalid type: string \"fast\"",
        ),
        (
            r#"{ "learningRateStrategy": "warmRestart" }"#,
            "learningRateStrategy: unknown variant `warmRestart`",
        ),
        (
            r#"{ "gradientOrthogonalisation": "adam" }"#,
            "gradientOrthogonalisation: unknown variant `adam`",
        ),
    ] {
        let failure = &answer(options)["failure"];
        assert_eq!(failure["reason"], "INVALID_TYPE", "{options}");
        let message = failure["message"].as_str().unwrap();
        let start = format!("invalid training options: {start}");
        assert!(message.starts_with(&start), "{message}");
    }
    assert_eq!(
        answer("{}"),
        json!({ "ok": false, "failure": { "reason": "RANDOM", "message": "no numbers left" } })
    );
    // Not asked, so nothing to go wrong.
    assert_eq!(answer(r#"{ "learningRate": 0.5 }"#)["ok"], true);
}

#[test]
fn a_rust_caller_sets_a_run_up_without_json() {
    let options = TrainingOptions {
        learning_rate_strategy: Some(LearningRateStrategy::Decay),
        gradient_orthogonalisation: Some(GradientOrthogonalisation::Muon),
        dropout_rate: Some(1.5),
        ..TrainingOptions::default()
    };
    let config = TrainingConfig::new(&options, || unreachable!("the strategy is given"));
    assert_eq!(config.learning_rate_strategy, LearningRateStrategy::Decay);
    assert_eq!(
        config.gradient_orthogonalisation,
        GradientOrthogonalisation::Muon
    );
    assert!((config.dropout_rate - 1.0).abs() < f64::EPSILON);

    let removed = TrainingOptions::from_json(r#"{ "batchSize": null }"#).unwrap_err();
    assert!(
        matches!(removed, TrainingConfigError::RemovedOption { option, .. } if option == "batchSize"),
        "{removed}"
    );
}
