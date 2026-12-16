//! The golden record of what the native score-verified pruning JSON driver
//! answers (Issue #895).
//!
//! `neat_core::score_verified_prune_json_until` is the function the WASM
//! `score_verified_prune` export wraps, so a Deno gate that drives the built
//! bundle through the same requests with the same deterministic scorer can
//! compare its answers to the ones recorded here. The scorer is a pure
//! function of the trial creature (see `Scorer`), so a TypeScript twin
//! implements the identical rule.
//!
//! `requestText` is the exact byte string sent: the gate sends it verbatim
//! rather than re-serialising `request`, so serde column numbers in error
//! messages agree.
//!
//! Regenerate with
//! `UPDATE_SCORE_VERIFIED_GOLDEN=1 cargo test -p neat-core --test score_verified_wasm_parity`.

use std::cell::Cell;
use std::collections::HashSet;

use neat_core::{CreatureExport, NeuronExport, SynapseExport, score_verified_prune_json_until};
use serde_json::{Value, json};

const OUT: &str = "output-0";
const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/golden/score_verified_wasm_parity.json"
);
const HINT: &str = "regenerate with UPDATE_SCORE_VERIFIED_GOLDEN=1 cargo test -p neat-core --test score_verified_wasm_parity";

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

/// An IF node whose condition role carries a strong edge and a tiny sibling.
fn if_with_tiny_sibling() -> CreatureExport {
    creature(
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
    )
}

fn request(creature: &CreatureExport, extra: Value) -> Value {
    let mut doc = json!({ "creature": serde_json::to_value(creature).unwrap() });
    if let Value::Object(map) = extra {
        for (key, value) in map {
            doc[key] = value;
        }
    }
    doc
}

fn edge(from: &str, to: &str) -> Value {
    json!({ "fromUUID": from, "toUUID": to })
}

struct Case {
    name: &'static str,
    note: &'static str,
    request: Value,
    answer: &'static str,
    protect: Vec<Value>,
    expire_after_scores: Option<u64>,
    /// `poll` (driven by `expire_after_scores`), `throws` or `nonBoolean`.
    deadline: &'static str,
}

impl Case {
    fn scorer_json(&self) -> Value {
        json!({
            "answer": self.answer,
            "protect": self.protect,
            "expireAfterScores": self.expire_after_scores,
            "deadline": self.deadline,
        })
    }
}

/// The deterministic scorer contract (mirrored by the TypeScript twin):
/// `throw` fails every call, `malformed` answers junk, and `score` answers
/// `-(synapse count) - 1000 * (protected edges missing from the trial)`.
/// The shim turns a JS scorer that returns a non-string (`nonString`), throws
/// a string (`throwString`), throws a non-Error object (`throwObject`) or throws
/// an object whose `message` accessor itself throws (`throwGetter`) into the
/// `Err` text modelled below. A deadline callback that throws
/// (`throws`) or answers a non-boolean (`nonBoolean`) is treated as expired.
fn run(case: &Case) -> (u64, Value) {
    let calls = Cell::new(0u64);
    let protect = case.protect.clone();
    let answer = case.answer;
    let expire = case.expire_after_scores;
    let text = serde_json::to_string(&case.request).unwrap();
    let scorer = |creature_json: &str| -> Result<String, String> {
        calls.set(calls.get() + 1);
        match answer {
            "throw" => Err("scorer refused".to_string()),
            "malformed" => Ok("not a score".to_string()),
            "nonString" => Err(
                "the scorer returned a non-string value; it must return a JSON string".to_string(),
            ),
            "throwString" => Err("plain refusal".to_string()),
            "throwObject" => {
                Err("the scorer threw a value that is neither a string nor an Error".to_string())
            }
            "throwGetter" => {
                Err("the scorer threw an object whose message could not be read".to_string())
            }
            "score" => {
                let trial: Value = serde_json::from_str(creature_json).unwrap();
                let synapses = trial["synapses"].as_array().unwrap();
                let missing = protect
                    .iter()
                    .filter(|p| {
                        !synapses
                            .iter()
                            .any(|s| s["fromUUID"] == p["fromUUID"] && s["toUUID"] == p["toUUID"])
                    })
                    .count() as i64;
                let score = -(synapses.len() as i64) - 1000 * missing;
                Ok(format!(r#"{{"score": {score}}}"#))
            }
            other => panic!("unknown scorer answer {other}"),
        }
    };
    let deadline = case.deadline;
    let expired = || match deadline {
        "poll" => expire.is_some_and(|n| calls.get() >= n),
        "throws" | "nonBoolean" => true,
        other => panic!("unknown deadline kind {other}"),
    };
    let response = score_verified_prune_json_until(&text, scorer, expired);
    (
        calls.get(),
        serde_json::from_str(&response).expect("the answer is always JSON"),
    )
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "accept/every_tiny_edge",
            note: "Four tiny edges beside a strong one; one batch removes them all.",
            request: request(&plain(4), json!({})),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "bisect/one_protected_edge",
            note: "Eight tiny edges, input-3 protected: bisection keeps exactly that one.",
            request: request(&plain(8), json!({})),
            answer: "score",
            protect: vec![edge("input-3", OUT)],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "if/role_sibling_pruned",
            note: "A tiny IF condition sibling goes; every role keeps an edge.",
            request: request(&if_with_tiny_sibling(), json!({})),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "reject/every_candidate_protected",
            note: "Both tiny edges are protected, so every trial scores worse: noOp.",
            request: request(&plain(2), json!({})),
            answer: "score",
            protect: vec![edge("input-1", OUT), edge("input-2", OUT)],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "contributions/large_contribution_keeps_a_tiny_weight",
            note: "input-1 is measured at 0.5, so it is not a candidate and stays.",
            request: request(
                &plain(4),
                json!({ "contributions": [
                    { "fromUUID": "input-1", "toUUID": OUT, "contribution": 0.5 }
                ] }),
            ),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/malformed_score",
            note: "The scorer answers something that is not a score.",
            request: request(&plain(2), json!({})),
            answer: "malformed",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/scorer_throws",
            note: "The scorer refuses; the message carries its text.",
            request: request(&plain(2), json!({})),
            answer: "throw",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/deadline_after_baseline",
            note: "The deadline expires once the baseline is scored: no creature returned.",
            request: request(&plain(4), json!({})),
            answer: "score",
            protect: vec![],
            expire_after_scores: Some(1),
            deadline: "poll",
        },
        Case {
            name: "failure/malformed_request",
            note: "An unknown top-level key is refused before the scorer runs.",
            request: request(&plain(2), json!({ "bogus": 1 })),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/scorer_returns_non_string",
            note: "The scorer returns a number, not a JSON string.",
            request: request(&plain(2), json!({})),
            answer: "nonString",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/scorer_throws_a_string",
            note: "The scorer throws a bare string; the shim carries it verbatim.",
            request: request(&plain(2), json!({})),
            answer: "throwString",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/scorer_throws_a_plain_object",
            note: "The scorer throws a non-Error object; the shim names the problem.",
            request: request(&plain(2), json!({})),
            answer: "throwObject",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/scorer_throws_an_object_with_a_throwing_message",
            note: "The scorer throws an object whose message accessor throws; the failure is still structured.",
            request: request(&plain(2), json!({})),
            answer: "throwGetter",
            protect: vec![],
            expire_after_scores: None,
            deadline: "poll",
        },
        Case {
            name: "failure/deadline_callback_throws",
            note: "The deadline callback throws; that counts as expired before any scoring.",
            request: request(&plain(2), json!({})),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "throws",
        },
        Case {
            name: "failure/deadline_callback_answers_non_boolean",
            note: "The deadline callback answers a string; that counts as expired before any scoring.",
            request: request(&plain(2), json!({})),
            answer: "score",
            protect: vec![],
            expire_after_scores: None,
            deadline: "nonBoolean",
        },
    ]
}

fn record_of(case: &Case) -> Value {
    let (calls, response) = run(case);
    json!({
        "name": case.name,
        "note": case.note,
        "request": case.request,
        "requestText": serde_json::to_string(&case.request).unwrap(),
        "scorer": case.scorer_json(),
        "scorerCalls": calls,
        "response": response,
    })
}

fn committed() -> Vec<Value> {
    let text = std::fs::read_to_string(GOLDEN)
        .unwrap_or_else(|e| panic!("cannot read {GOLDEN}: {e}; {HINT}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{GOLDEN} is not JSON: {e}; {HINT}"))
}

#[test]
fn the_wasm_golden_record_is_what_the_native_driver_answers_today() {
    let cases = cases();
    let mut seen = HashSet::new();
    for case in &cases {
        assert!(seen.insert(case.name), "duplicate case name {}", case.name);
    }

    if std::env::var_os("UPDATE_SCORE_VERIFIED_GOLDEN").is_some() {
        let record: Vec<Value> = cases.iter().map(record_of).collect();
        let mut text = serde_json::to_string_pretty(&record).unwrap();
        text.push('\n');
        std::fs::write(GOLDEN, text).unwrap();
    }

    let recorded = committed();
    let recorded_names: Vec<&str> = recorded
        .iter()
        .map(|e| e["name"].as_str().unwrap_or("<unnamed>"))
        .collect();
    let expected_names: Vec<&str> = cases.iter().map(|c| c.name).collect();
    assert_eq!(
        recorded_names, expected_names,
        "the recorded case names differ from the case list; {HINT}"
    );

    for (entry, case) in recorded.iter().zip(&cases) {
        let name = case.name;
        let now = record_of(case);
        for key in ["requestText", "scorer", "scorerCalls", "response"] {
            assert_eq!(
                entry[key], now[key],
                "case {name}: `{key}` differs from what native answers today; {HINT}"
            );
        }
        assert_eq!(
            serde_json::from_str::<Value>(entry["requestText"].as_str().unwrap()).unwrap(),
            entry["request"],
            "case {name}: requestText does not parse to the recorded request; {HINT}"
        );
    }
}

fn by_name<'a>(record: &'a [Value], name: &str) -> &'a Value {
    record
        .iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
}

#[test]
fn the_golden_record_covers_the_shapes_the_bundle_is_graded_on() {
    let record = committed();
    let outcomes: HashSet<&str> = record
        .iter()
        .filter_map(|e| e["response"]["outcome"].as_str())
        .collect();
    assert!(outcomes.contains("changed"), "no changed case");
    assert!(outcomes.contains("noOp"), "no noOp case");

    let reasons: HashSet<&str> = record
        .iter()
        .filter_map(|e| e["response"]["failure"]["reason"].as_str())
        .collect();
    for reason in [
        "MALFORMED_SCORE",
        "SCORER_FAILED",
        "DEADLINE_EXCEEDED",
        "MALFORMED_REQUEST",
    ] {
        assert!(reasons.contains(reason), "no case answers {reason}");
    }

    assert!(
        record.iter().any(|e| {
            e["scorerCalls"].as_u64().unwrap_or(0) > 1
                && e["response"]["candidateScores"].as_u64().unwrap_or(0) > 1
        }),
        "no case bisects"
    );

    for answer in [
        "score",
        "throw",
        "malformed",
        "nonString",
        "throwString",
        "throwObject",
        "throwGetter",
    ] {
        assert!(
            record.iter().any(|e| e["scorer"]["answer"] == answer),
            "no case uses scorer answer {answer}"
        );
    }
    for deadline in ["poll", "throws", "nonBoolean"] {
        assert!(
            record.iter().any(|e| e["scorer"]["deadline"] == deadline),
            "no case uses deadline kind {deadline}"
        );
    }
    for (name, text) in [
        ("failure/scorer_throws", "scorer refused"),
        ("failure/scorer_throws_a_string", "plain refusal"),
        ("failure/scorer_returns_non_string", "non-string value"),
        (
            "failure/scorer_throws_a_plain_object",
            "neither a string nor an Error",
        ),
        (
            "failure/scorer_throws_an_object_with_a_throwing_message",
            "message could not be read",
        ),
    ] {
        let case = by_name(&record, name);
        assert_eq!(
            case["response"]["failure"]["reason"],
            json!("SCORER_FAILED")
        );
        assert!(
            case["response"]["failure"]["message"]
                .as_str()
                .unwrap()
                .contains(text),
            "case {name}: message lacks {text}"
        );
    }
    for name in [
        "failure/deadline_callback_throws",
        "failure/deadline_callback_answers_non_boolean",
    ] {
        let case = by_name(&record, name);
        assert_eq!(
            case["response"]["failure"]["reason"],
            json!("DEADLINE_EXCEEDED")
        );
        assert_eq!(case["scorerCalls"], json!(0));
    }

    let refused = by_name(&record, "failure/malformed_request");
    assert_eq!(refused["scorerCalls"], json!(0));
    let thrown = by_name(&record, "failure/scorer_throws");
    assert!(
        thrown["response"]["failure"]["message"]
            .as_str()
            .unwrap()
            .contains("scorer refused")
    );
}

#[test]
fn the_bisection_case_keeps_exactly_the_protected_edge_with_hand_derived_counts() {
    let record = committed();
    let case = by_name(&record, "bisect/one_protected_edge");
    let response = &case["response"];

    // plain(8): input-0 plus input-1..input-8, so 9 synapses; baseline -9.
    // Candidates (|weight| ascending): input-1..input-8, so 8.
    // Protecting input-3 costs 1000 whenever it is missing from a trial.
    // Bisection scores: root [1..8] (rejected, -1001 - ... < -9), left [1..4]
    // (rejected, holds 3), right [5..8] (accepted, -5), then within left:
    // [1,2] (accepted), [3,4] (rejected), [3] (rejected), [4] (accepted).
    // That is 7 trial scores, plus the baseline = 8 scorer calls.
    // Removed: 5,6,7,8,1,2,4 = 7 edges; kept: input-0 and input-3, score -2.
    assert_eq!(response["outcome"], json!("changed"));
    assert_eq!(response["candidates"], json!(8));
    assert_eq!(response["candidateScores"], json!(7));
    assert_eq!(case["scorerCalls"], json!(8));
    assert_eq!(response["baseline"]["score"], json!(-9.0));
    assert_eq!(response["best"]["score"], json!(-2.0));
    let kept: Vec<&str> = response["creature"]["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["fromUUID"].as_str().unwrap())
        .collect();
    assert_eq!(kept, vec!["input-0", "input-3"]);
}
