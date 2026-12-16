//! The JSON ABI over score-verified pruning (Issue #895).
//!
//! Every assertion is on an observable outcome: the response document, the
//! creature inside it, the literal score counts derived by hand, and whether
//! the caller's scorer was reached at all. The native driver is used only as a
//! differential reference where a test says so, beside hand-derived literals.

use std::cell::Cell;

use neat_core::compact_tags::CompactionTags;
use neat_core::{
    CandidateScore, CompactOutcome, CreatureExport, NeuronExport, ScoreVerifiedOptions,
    SynapseContribution, SynapseExport, SynapseKey, SynapseType, score_verified_prune,
    score_verified_prune_json, score_verified_prune_json_until, score_verified_prune_ranked,
};
use serde_json::{Value, json};

const OUT: &str = "output-0";

fn neuron(kind: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias: 0.0,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn syn(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

fn creature(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// `input-0 -> output` at 1.0 plus tiny edges `input-k -> output` of weight
/// `k * 1e-6`, negative for even `k`.
fn plain(n: usize) -> CreatureExport {
    let mut synapses = vec![syn("input-0", OUT, 1.0, None)];
    for k in 1..=n {
        let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
        synapses.push(syn(
            &format!("input-{k}"),
            OUT,
            sign * k as f64 * 1e-6,
            None,
        ));
    }
    creature(n + 1, vec![neuron("output", OUT, "IDENTITY")], synapses)
}

/// Two inputs, one edge each of the given weights into the output.
fn pair(w0: f64, w1: f64) -> CreatureExport {
    creature(
        2,
        vec![neuron("output", OUT, "IDENTITY")],
        vec![syn("input-0", OUT, w0, None), syn("input-1", OUT, w1, None)],
    )
}

/// The request document for `creature` with `extra` keys merged in.
fn request(creature: &CreatureExport, extra: Value) -> Value {
    let mut doc = json!({ "creature": serde_json::to_value(creature).unwrap() });
    if let Value::Object(map) = extra {
        for (key, value) in map {
            doc[key] = value;
        }
    }
    doc
}

fn synapse_count(creature_json: &str) -> usize {
    let value: Value = serde_json::from_str(creature_json).unwrap();
    value["synapses"].as_array().unwrap().len()
}

/// The scorer a caller would write: fewer synapses is better.
fn fewer_synapses(creature_json: &str) -> Result<String, String> {
    Ok(format!(
        r#"{{"score": {}}}"#,
        -(synapse_count(creature_json) as f64)
    ))
}

fn call(doc: &Value, scorer: impl FnMut(&str) -> Result<String, String>) -> Value {
    let answer = score_verified_prune_json(&doc.to_string(), scorer);
    serde_json::from_str(&answer).expect("the answer is always JSON")
}

fn failure(answer: &Value) -> (&str, &str, bool) {
    assert_eq!(answer["ok"], json!(false), "{answer}");
    let f = &answer["failure"];
    (
        f["reason"].as_str().unwrap(),
        f["message"].as_str().unwrap(),
        f["malformed"].as_bool().unwrap(),
    )
}

fn answer_creature(answer: &Value) -> CreatureExport {
    serde_json::from_value(answer["creature"].clone()).expect("answer creature")
}

fn native_fewer(
    c: &CreatureExport,
    options: &ScoreVerifiedOptions,
) -> neat_core::ScoreVerifiedReport {
    let mut tags = CompactionTags::default();
    score_verified_prune::<String>(
        c,
        options,
        &mut tags,
        |t| {
            Ok(CandidateScore {
                score: -(t.synapses.len() as f64),
                out_of_sample: None,
            })
        },
        || false,
    )
    .unwrap()
}

fn native_options() -> ScoreVerifiedOptions {
    ScoreVerifiedOptions {
        weight_threshold: 1e-3,
        frozen_synapses: vec![],
        feedback_loop: false,
    }
}

#[test]
fn json_prune_matches_the_native_driver_and_the_hand_derived_counts() {
    // 1 strong + 4 tiny edges: baseline -5, all four tiny removed at once -> -1.
    // Candidates = 4; the root batch is accepted so candidateScores = 1.
    let input = plain(4);
    let answer = call(&request(&input, json!({})), fewer_synapses);
    assert_eq!(answer["ok"], json!(true), "{answer}");
    assert_eq!(answer["outcome"], json!("changed"));
    assert_eq!(answer["candidates"], json!(4));
    assert_eq!(answer["candidateScores"], json!(1));
    assert_eq!(answer["baseline"], json!({"score": -5.0}));
    assert_eq!(answer["best"], json!({"score": -1.0}));
    assert_eq!(answer["accepted"].as_array().unwrap().len(), 4);
    // |weight| ascending: 1e-6, 2e-6, 3e-6, 4e-6.
    assert_eq!(
        answer["accepted"][0],
        json!({"fromUUID": "input-1", "toUUID": OUT, "type": "standard"})
    );
    let kept = answer_creature(&answer);
    assert_eq!(kept.synapses, vec![syn("input-0", OUT, 1.0, None)]);

    let native = native_fewer(&input, &native_options());
    assert_eq!(native.outcome, CompactOutcome::Changed);
    assert_eq!(kept, native.creature);
}

#[test]
fn json_prune_removes_an_if_role_sibling_and_keeps_the_only_edge_of_a_role() {
    // IF `if-0`: condition i1 (1.0) + i2 (1e-6, tiny); positive i0 (1.0);
    // negative i0 (-1.0). The tiny condition edge has a sibling in its role, so
    // it goes. Every other edge is the only one of its role (or above the
    // threshold), so it stays: 5 edges - 1 tiny sibling = 4 kept, in input
    // order: condition i1, positive i0, negative i0, if-0 -> OUT.
    let input = creature(
        3,
        vec![
            neuron("hidden", "if-0", "IF"),
            neuron("output", OUT, "IDENTITY"),
        ],
        vec![
            syn("input-1", "if-0", 1.0, Some("condition")),
            syn("input-2", "if-0", 1e-6, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
        ],
    );
    // A second creature whose tiny edge is the only one of its role.
    let lonely = creature(
        3,
        vec![
            neuron("hidden", "if-0", "IF"),
            neuron("output", OUT, "IDENTITY"),
        ],
        vec![
            syn("input-2", "if-0", 1e-6, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
        ],
    );

    let answer = call(&request(&input, json!({})), fewer_synapses);
    assert_eq!(answer["outcome"], json!("changed"), "{answer}");
    assert_eq!(answer["candidates"], json!(1));
    assert_eq!(answer["candidateScores"], json!(1));
    let kept = answer_creature(&answer);
    assert_eq!(
        kept.synapses,
        vec![
            syn("input-1", "if-0", 1.0, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
        ]
    );
    assert_eq!(kept, native_fewer(&input, &native_options()).creature);

    // The lone condition edge is not nominated: no candidates, nothing scored
    // beyond the baseline, and the creature comes back unchanged.
    let answer = call(&request(&lonely, json!({})), fewer_synapses);
    assert_eq!(answer["outcome"], json!("noOp"), "{answer}");
    assert_eq!(answer["candidates"], json!(0));
    assert_eq!(answer["candidateScores"], json!(0));
    assert_eq!(answer_creature(&answer), lonely);
    assert_eq!(answer["baseline"]["score"], json!(-4.0));
}

#[test]
fn a_scorer_that_never_prefers_a_trial_leaves_the_creature_unchanged() {
    // n = 6 candidates, every node of the bisection tree scored once and
    // rejected: 2n - 1 = 11.
    let input = plain(6);
    let answer = call(&request(&input, json!({})), |_| {
        Ok(r#"{"score": 1.0}"#.to_string())
    });
    assert_eq!(answer["outcome"], json!("noOp"));
    assert_eq!(answer["candidates"], json!(6));
    assert_eq!(answer["candidateScores"], json!(11));
    assert_eq!(answer["accepted"], json!([]));
    assert_eq!(answer_creature(&answer), input);
    assert_eq!(answer["baseline"], answer["best"]);
}

#[test]
fn a_worse_out_of_sample_score_rejects_an_in_sample_improvement() {
    // n = 2 candidates -> 2n - 1 = 3 scores, all rejected: fewer synapses is
    // better in sample but the held-out score drops from 0 to -1.
    let input = plain(2);
    let full = 3;
    let answer = call(&request(&input, json!({})), |c| {
        let n = synapse_count(c);
        let oos = if n < full { -1.0 } else { 0.0 };
        Ok(format!(
            r#"{{"score": {}, "outOfSample": {oos}}}"#,
            -(n as f64)
        ))
    });
    assert_eq!(answer["outcome"], json!("noOp"), "{answer}");
    assert_eq!(answer["candidateScores"], json!(3));
    assert_eq!(
        answer["baseline"],
        json!({"score": -3.0, "outOfSample": 0.0})
    );
    assert_eq!(answer_creature(&answer), input);
}

#[test]
fn a_malformed_request_is_refused_before_the_scorer_runs() {
    let calls = Cell::new(0);
    let counting = |_: &str| -> Result<String, String> {
        calls.set(calls.get() + 1);
        Ok(r#"{"score": 0}"#.to_string())
    };
    let input = plain(1);

    let unknown_key = request(&input, json!({"bogus": 1}));
    let answer = call(&unknown_key, counting);
    let (reason, message, malformed) = failure(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(message.starts_with("MALFORMED_REQUEST"), "{message}");
    assert!(malformed);

    let bad_role = request(
        &input,
        json!({"frozenSynapses": [{"fromUUID": "input-1", "toUUID": OUT, "type": "Plain"}]}),
    );
    let answer = call(&bad_role, |_| {
        calls.set(calls.get() + 1);
        Ok(r#"{"score": 0}"#.to_string())
    });
    let (reason, _, malformed) = failure(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);

    let answer = score_verified_prune_json("not json", |_| -> Result<String, String> {
        calls.set(calls.get() + 1);
        Ok(String::new())
    });
    assert!(answer.contains("MALFORMED_REQUEST"));
    assert_eq!(calls.get(), 0, "the scorer is never reached");
}

#[test]
fn a_bad_scorer_answer_is_a_verdict_on_the_scorer_not_the_request() {
    let input = plain(1);
    let doc = request(&input, json!({}));

    for bad in ["not json", r#"{"score": 1, "extra": 2}"#, "{}"] {
        let answer = call(&doc, |_| Ok(bad.to_string()));
        let (reason, _, malformed) = failure(&answer);
        assert_eq!(reason, "MALFORMED_SCORE", "{bad}");
        assert!(!malformed, "{bad}");
    }

    let answer = call(&doc, |_| Err("boom".to_string()));
    let (reason, message, malformed) = failure(&answer);
    assert_eq!(reason, "SCORER_FAILED");
    assert!(message.contains("boom"), "{message}");
    assert!(!malformed);

    // Out of sample on the baseline only.
    let seen = Cell::new(0);
    let answer = call(&doc, |c| {
        seen.set(seen.get() + 1);
        let oos = if seen.get() == 1 {
            r#", "outOfSample": 0.5"#
        } else {
            ""
        };
        Ok(format!(
            r#"{{"score": {}{oos}}}"#,
            -(synapse_count(c) as f64)
        ))
    });
    let (reason, _, malformed) = failure(&answer);
    assert_eq!(reason, "OUT_OF_SAMPLE_MISMATCH");
    assert!(!malformed);
}

#[test]
fn a_native_refusal_keeps_its_compaction_reason() {
    // A zero-width creature breaks the observation-width contract.
    let mut input = plain(1);
    input.input = 0;
    let answer = call(&request(&input, json!({})), fewer_synapses);
    let (reason, _, malformed) = failure(&answer);
    assert_eq!(reason, "INVALID_CREATURE");
    assert!(!malformed);
}

#[test]
fn a_frozen_synapse_is_kept_while_its_unfrozen_twin_goes() {
    // Two tiny edges (1e-6 and -2e-6) beside a strong one; freezing input-1
    // leaves only input-2 as a candidate: 1 candidate, 1 score, 2 edges kept.
    let input = plain(2);
    let doc = request(
        &input,
        json!({"frozenSynapses": [{"fromUUID": "input-1", "toUUID": OUT}]}),
    );
    let answer = call(&doc, fewer_synapses);
    assert_eq!(answer["outcome"], json!("changed"), "{answer}");
    assert_eq!(answer["candidates"], json!(1));
    assert_eq!(answer["candidateScores"], json!(1));
    let kept = answer_creature(&answer);
    assert_eq!(
        kept.synapses,
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-1", OUT, 1e-6, None)
        ]
    );
}

#[test]
fn the_default_threshold_is_one_thousandth() {
    // 5e-4 < 1e-3 is a candidate and goes; 2e-3 is not and stays.
    let answer = call(&request(&pair(1.0, 5e-4), json!({})), fewer_synapses);
    assert_eq!(answer["outcome"], json!("changed"), "{answer}");
    assert_eq!(answer_creature(&answer).synapses.len(), 1);

    let answer = call(&request(&pair(1.0, 2e-3), json!({})), fewer_synapses);
    assert_eq!(answer["outcome"], json!("noOp"), "{answer}");
    assert_eq!(answer["candidates"], json!(0));

    // An explicit threshold moves the line: 2e-3 < 5e-3 is now a candidate.
    let doc = request(&pair(1.0, 2e-3), json!({"weightThreshold": 5e-3}));
    let answer = call(&doc, fewer_synapses);
    assert_eq!(answer["outcome"], json!("changed"), "{answer}");
}

#[test]
fn synapse_tags_on_a_kept_edge_survive_in_the_answer() {
    let input = plain(1);
    let mut doc = request(&input, json!({}));
    doc["creature"]["synapses"][0]["tags"] = json!([{"name": "source", "value": "keep"}]);
    doc["creature"]["synapses"][1]["tags"] = json!([{"name": "source", "value": "drop"}]);
    let answer = call(&doc, fewer_synapses);
    assert_eq!(answer["outcome"], json!("changed"), "{answer}");
    let synapses = answer["creature"]["synapses"].as_array().unwrap();
    assert_eq!(synapses.len(), 1);
    assert_eq!(
        synapses[0]["tags"],
        json!([{"name": "source", "value": "keep"}])
    );
}

// ---- Contributions and the deadline over the wire -------------------------

#[test]
fn a_contribution_over_the_wire_keeps_a_tiny_weight_and_matches_the_native_driver() {
    // plain(4) with input-1 measured at 0.5 (not below 1e-3): 4 - 1 = 3
    // candidates, all accepted in one batch; input-0 and input-1 remain.
    let input = plain(4);
    let doc = request(
        &input,
        json!({ "contributions": [
            { "fromUUID": "input-1", "toUUID": OUT, "contribution": 0.5 }
        ] }),
    );
    let answer = call(&doc, fewer_synapses);
    assert_eq!(answer["ok"], json!(true), "{answer}");
    assert_eq!(answer["candidates"], json!(3));
    assert_eq!(answer["candidateScores"], json!(1));
    let kept: Vec<String> = answer_creature(&answer)
        .synapses
        .iter()
        .map(|s| s.from_uuid.clone())
        .collect();
    assert_eq!(kept, vec!["input-0", "input-1"]);

    let mut tags = CompactionTags::default();
    let native = score_verified_prune_ranked(
        &input,
        &ScoreVerifiedOptions {
            weight_threshold: 1e-3,
            frozen_synapses: vec![],
            feedback_loop: false,
        },
        &[SynapseContribution {
            key: SynapseKey {
                from_uuid: "input-1".to_string(),
                to_uuid: OUT.to_string(),
                role: SynapseType::Standard,
            },
            contribution: 0.5,
        }],
        &mut tags,
        |c: &CreatureExport| -> Result<CandidateScore, String> {
            Ok(CandidateScore {
                score: -(c.synapses.len() as f64),
                out_of_sample: None,
            })
        },
        || false,
    )
    .unwrap();
    assert_eq!(answer_creature(&answer), native.creature);
}

#[test]
fn a_contribution_with_an_unknown_role_is_a_malformed_request() {
    let doc = request(
        &plain(2),
        json!({ "contributions": [
            { "fromUUID": "input-1", "toUUID": OUT, "type": "sideways", "contribution": 0.0 }
        ] }),
    );
    let calls = Cell::new(0);
    let answer = call(&doc, |c| {
        calls.set(calls.get() + 1);
        fewer_synapses(c)
    });
    let (reason, _, malformed) = failure(&answer);
    assert_eq!(reason, "MALFORMED_REQUEST");
    assert!(malformed);
    assert_eq!(calls.get(), 0);
}

#[test]
fn an_expired_deadline_over_the_wire_refuses_before_any_score() {
    let doc = request(&plain(4), json!({}));
    let calls = Cell::new(0);
    let answer = score_verified_prune_json_until(
        &doc.to_string(),
        |c: &str| {
            calls.set(calls.get() + 1);
            fewer_synapses(c)
        },
        || true,
    );
    let answer: Value = serde_json::from_str(&answer).unwrap();
    let (reason, _, malformed) = failure(&answer);
    assert_eq!(reason, "DEADLINE_EXCEEDED");
    assert!(!malformed);
    assert_eq!(calls.get(), 0);
    assert!(answer.get("creature").is_none());
}

#[test]
fn a_deadline_that_expires_after_the_baseline_returns_no_creature() {
    // The deadline is polled before every scorer call: the baseline is scored
    // (1 call), then the first trial finds it expired. The caller keeps the
    // creature it sent: the answer carries none.
    let doc = request(&plain(4), json!({}));
    let calls = Cell::new(0);
    let answer = score_verified_prune_json_until(
        &doc.to_string(),
        |c: &str| {
            calls.set(calls.get() + 1);
            fewer_synapses(c)
        },
        || calls.get() >= 1,
    );
    let answer: Value = serde_json::from_str(&answer).unwrap();
    let (reason, _, _) = failure(&answer);
    assert_eq!(reason, "DEADLINE_EXCEEDED");
    assert_eq!(calls.get(), 1);
    assert!(answer.get("creature").is_none());
}

#[test]
fn a_deadline_that_never_expires_answers_as_the_plain_entry_point() {
    let doc = request(&plain(4), json!({}));
    let plain_answer = score_verified_prune_json(&doc.to_string(), fewer_synapses);
    let until = score_verified_prune_json_until(&doc.to_string(), fewer_synapses, || false);
    assert_eq!(until, plain_answer);
    assert!(until.contains(r#""outcome":"changed""#));
}
