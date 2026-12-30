//! The comparator, the golden records' refusals, the scorer twin and the wire
//! format.

use std::path::Path;

use serde_json::{Value, json};
use wasm_bundle_check::Fixtures;
use wasm_bundle_check::arch_parity::{Fixture, Observations, compare};
use wasm_bundle_check::golden::{
    AnswerKind, CompactCase, DeadlineKind, ScorerSpec, callbacks, compare_answer, normalise_answer,
    parse_compact, parse_prune, parse_score_verified, refuse_duplicate_names,
};
use wasm_bundle_check::host::JsValue;
use wasm_bundle_check::surface::ExportLists;

#[test]
fn compare_answer_reports_every_kind_of_difference() {
    let table: [(Value, Value, &[&str]); 11] = [
        (json!({"a": 1}), json!({"a": 1.0}), &[]),
        (
            json!([1, "x", null, true]),
            json!([1, "x", null, true]),
            &[],
        ),
        (
            json!({"a": 1}),
            json!({"a": 1, "b": 2}),
            &["$.b: absent natively, wasm 2"],
        ),
        (
            json!({"a": 1, "b": 2}),
            json!({"a": 1}),
            &["$.b: native 2, absent from wasm"],
        ),
        (
            json!([1, 2]),
            json!([1]),
            &["$: native has 2 entries, wasm has 1"],
        ),
        (json!(null), json!(0), &["$: native null, wasm 0"]),
        (
            json!({"a": []}),
            json!({"a": {}}),
            &["$.a: native [], wasm {}"],
        ),
        (json!("1"), json!(1), &["$: native \"1\", wasm 1"]),
        (json!("ab"), json!("ac"), &["$: native \"ab\", wasm \"ac\""]),
        (json!(true), json!(false), &["$: native true, wasm false"]),
        (
            json!({"z": [{"w": 1}]}),
            json!({"z": [{"w": 2}]}),
            &["$.z[0].w: native 1, wasm 2"],
        ),
    ];
    for (expected, actual, differences) in table {
        assert_eq!(compare_answer(&expected, &actual, "$"), differences);
    }
}

#[test]
fn floats_agree_within_the_tolerance_and_not_beyond_it() {
    // Absolute 1e-9 up to magnitude 1, relative above. The Deno suite
    // (`tests/wasm_prune_parity_test.ts`) holds the same cases.
    for (expected, within, beyond) in [(0.5, 0.9e-9, 1.1e-9), (1000.0, 0.9e-6, 1.1e-6)] {
        let agree = |actual: f64| compare_answer(&json!(expected), &json!(actual), "$").is_empty();
        assert!(agree(expected + within), "{expected} + {within}");
        assert!(!agree(expected + beyond), "{expected} + {beyond}");
    }
}

#[test]
fn the_crate_version_must_be_present_and_is_then_dropped() {
    let stamped = json!({"mode": "safe", "crateVersion": "1"});
    let variant = json!({"ok": true, "provenance": stamped});
    let (answer, problems) =
        normalise_answer(&json!({"ok": true, "safe": variant, "aggressive": variant}));
    assert_eq!(problems, Vec::<String>::new());
    assert_eq!(answer["safe"]["provenance"], json!({"mode": "safe"}));
    assert_eq!(answer["aggressive"]["provenance"], json!({"mode": "safe"}));

    let table: [(Value, &str); 3] = [
        (
            json!({"ok": true, "provenance": {"crateVersion": ""}}),
            "provenance.crateVersion: missing from wasm answer",
        ),
        (
            json!({"ok": true, "safe": variant}),
            "aggressive: missing variant response",
        ),
        (
            json!({"ok": true, "safe": {"ok": true}, "aggressive": variant}),
            "safe.provenance.crateVersion: missing from wasm answer",
        ),
    ];
    for (answer, problem) in table {
        assert_eq!(normalise_answer(&answer).1, [problem]);
    }
    // A failure answer carries no provenance.
    let failure = json!({"ok": false});
    assert_eq!(normalise_answer(&failure), (failure.clone(), vec![]));
}

/// A valid score-verified case with one field replaced (`None` removes it).
fn scored(path: &[&str], value: Option<Value>) -> String {
    let mut case = json!({
        "name": "n", "request": {"x": 1.0}, "requestText": "{\"x\":1}",
        "scorer": {"answer": "score", "deadline": "poll", "protect": [], "expireAfterScores": 2},
        "scorerCalls": 0, "response": {},
    });
    if let Some((last, parents)) = path.split_last() {
        let mut at = &mut case;
        for key in parents {
            at = &mut at[*key];
        }
        match value {
            Some(value) => at[*last] = value,
            None => {
                at.as_object_mut().expect("an object").remove(*last);
            }
        }
    }
    json!([case]).to_string()
}

#[test]
fn a_golden_record_that_would_grade_nothing_is_refused() {
    let parsed = parse_score_verified(&scored(&[], None), "f").expect("the base case is valid");
    assert_eq!(parsed[0].scorer.expire_after_scores, Some(2));
    assert_eq!(parsed[0].request_text, "{\"x\":1}");

    let table: [(&[&str], Option<Value>, &str); 13] = [
        (&["name"], Some(json!(3)), "has no string name"),
        (&["request"], Some(json!([])), "has no object request"),
        (&["requestText"], None, "has no requestText"),
        (
            &["requestText"],
            Some(json!("{\"x\":2}")),
            "does not parse to its request",
        ),
        (&["scorer"], None, "scorer is not an object"),
        (&["scorer", "answer"], Some(json!("nope")), "unknown answer"),
        (&["scorer", "deadline"], None, "has no deadline"),
        (
            &["scorer", "deadline"],
            Some(json!("later")),
            "unknown deadline",
        ),
        (
            &["scorer", "protect"],
            Some(json!([{}])),
            "malformed protect list",
        ),
        (
            &["scorer", "expireAfterScores"],
            None,
            "neither null nor an integer",
        ),
        (
            &["scorer", "expireAfterScores"],
            Some(json!(-1)),
            "neither null nor an integer",
        ),
        (&["scorerCalls"], Some(json!(1.5)), "no integer scorerCalls"),
        (&["response"], None, "has no object response"),
    ];
    for (path, value, expected) in table {
        let error = parse_score_verified(&scored(path, value), "f").expect_err(expected);
        assert!(error.contains(expected), "{error}");
    }

    for empty in ["[]", "{}"] {
        assert!(
            parse_prune(empty, "f")
                .expect_err("empty")
                .contains("no cases")
        );
        assert!(
            parse_compact(empty, "f")
                .expect_err("empty")
                .contains("no cases")
        );
    }
    let no_op = json!([{"name": "n", "request": {}, "response": {}}]).to_string();
    let error = parse_prune(&no_op, "f").expect_err("no op");
    assert!(error.contains("has no string op"), "{error}");
}

#[test]
fn a_name_used_twice_across_compaction_records_is_refused() {
    let text = json!([{"name": "same", "request": {}, "requestText": "{}", "response": {}}]);
    let one = parse_compact(&text.to_string(), "a").expect("valid");
    let two = parse_compact(&text.to_string(), "b").expect("valid");

    let error = refuse_duplicate_names(one.iter().chain(&two)).expect_err("duplicate");

    assert_eq!(error, "duplicate golden case name: same");
}

fn call(function: &JsValue, argument: Option<&str>) -> String {
    let JsValue::Function(f) = function else {
        panic!("not a function");
    };
    match f(argument) {
        Ok(value) => format!("returns {value:?}"),
        Err(thrown) => format!("throws {thrown:?}"),
    }
}

fn spec(answer: AnswerKind, deadline: DeadlineKind, expire: Option<u64>) -> ScorerSpec {
    ScorerSpec {
        answer,
        deadline,
        protect: vec![("a".into(), "b".into()), ("c".into(), "d".into())],
        expire_after_scores: expire,
    }
}

#[test]
fn every_scorer_answer_kind_behaves_as_recorded() {
    // Two synapses, one protected edge missing: -2 - 1000.
    let creature = r#"{"synapses":[{"fromUUID":"a","toUUID":"b"},{"fromUUID":"c","toUUID":"x"}]}"#;
    let table = [
        (AnswerKind::Score, "returns \"{\\\"score\\\":-1002}\""),
        (AnswerKind::Malformed, "returns \"not a score\""),
        (AnswerKind::NonString, "returns 42"),
        (AnswerKind::Throw, "throws Error(\"scorer refused\")"),
        (AnswerKind::ThrowString, "throws \"plain refusal\""),
        (AnswerKind::ThrowObject, "throws object"),
        (AnswerKind::ThrowGetter, "throws object"),
    ];
    for (answer, expected) in table {
        let subject = callbacks(&spec(answer, DeadlineKind::Poll, None));
        assert_eq!(call(&subject.scorer, Some(creature)), expected);
        assert_eq!(subject.calls(), 1);
    }
    let getter = callbacks(&spec(AnswerKind::ThrowGetter, DeadlineKind::Poll, None));
    let JsValue::Function(f) = &getter.scorer else {
        panic!("not a function");
    };
    assert!(matches!(f(None), Err(JsValue::ObjectWithThrowingMessage)));
}

#[test]
fn every_deadline_kind_behaves_as_recorded() {
    let table = [
        (DeadlineKind::Poll, None, ["returns false", "returns false"]),
        (
            DeadlineKind::Poll,
            Some(1),
            ["returns false", "returns true"],
        ),
        (
            DeadlineKind::Throws,
            None,
            ["throws Error(\"clock broken\")"; 2],
        ),
        (DeadlineKind::NonBoolean, None, ["returns \"yes\""; 2]),
    ];
    for (deadline, expire, [before, after]) in table {
        let subject = callbacks(&spec(AnswerKind::Score, deadline, expire));
        assert_eq!(call(&subject.expired, None), before);
        call(&subject.scorer, Some("{}"));
        assert_eq!(call(&subject.expired, None), after);
    }
}

fn small_fixture() -> Value {
    json!({
        "numInputs": 2, "numOutputs": 1,
        "neurons": [{"bias": 1.0, "squash": 7, "synapses": [{"from": 1, "weight": -2.0}]}],
        "records": [{"input": [1.0, 2.0], "targets": [3.0]}],
        "lossEntryPoints": ["mse_sum_batch_packed"],
        "squashSweep": {"squashTypes": [0], "values": [1.0]},
    })
}

#[test]
fn a_network_serialises_to_the_wire_format() {
    let fixture = Fixture::parse(&small_fixture().to_string(), "f").expect("valid");

    let bytes = fixture.network_bytes().expect("serialises");

    #[rustfmt::skip]
    let expected: [u8; 32] = [
        3, 0, 0, 0, 2, 0, 0, 0,             // neurons, inputs
        0, 0, 0, 0, 0, 0, 0xF0, 0x3F,       // bias 1.0
        7, 0, 1, 0,                         // squash, constant, synapses
        1, 0, 0, 0,                         // from, type, padding
        0, 0, 0, 0, 0, 0, 0, 0xC0,          // weight -2.0
    ];
    assert_eq!(bytes, expected);
}

#[test]
fn an_empty_parity_fixture_is_refused() {
    for key in ["neurons", "records", "lossEntryPoints", "squashSweep"] {
        let mut fixture = small_fixture();
        fixture[key] = if key == "squashSweep" {
            json!({"squashTypes": [], "values": []})
        } else {
            json!([])
        };
        let error = Fixture::parse(&fixture.to_string(), "f").expect_err(key);
        assert!(error.contains("non-empty"), "{key}: {error}");
    }
    let error = ExportLists::parse(r#"{"wasm": [], "glue": ["a"]}"#, "f").expect_err("empty");
    assert!(error.contains("\"wasm\""), "{error}");
}

#[test]
fn a_parity_fixture_with_a_wrong_size_is_refused() {
    type Edit = fn(&mut Value);
    let table: [(Edit, &str); 4] = [
        (
            |f| f["records"][0]["input"] = json!([1.0]),
            "\"input\" has 1 values, not 2",
        ),
        (
            |f| f["records"][0]["targets"] = json!([3.0, 4.0]),
            "\"targets\" has 2 values, not 1",
        ),
        (
            |f| f["numInputs"] = json!(0),
            "numInputs and numOutputs must be at least 1",
        ),
        (
            |f| f["numOutputs"] = json!(0),
            "numInputs and numOutputs must be at least 1",
        ),
    ];
    // The unmodified fixture is the control: only the edit refuses it.
    Fixture::parse(&small_fixture().to_string(), "f").expect("the base fixture parses");
    for (edit, expected) in table {
        let mut fixture = small_fixture();
        edit(&mut fixture);
        let error = Fixture::parse(&fixture.to_string(), "f").expect_err(expected);
        assert_eq!(error, format!("f: {expected}"));
    }
}

#[test]
fn observations_that_differ_in_shape_are_reported() {
    let side = |entries: &[(&str, &[&str])]| -> Observations {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect()
    };
    let left = side(&[("a", &["1"]), ("b", &["1", "2"]), ("c", &["1"])]);
    let right = side(&[("b", &["1"]), ("c", &["2"])]);

    assert_eq!(
        compare(&left, &right),
        [
            "a: observed on only one arch",
            "b: length 2 vs 1",
            "c[0]: 0x1 vs 0x2"
        ]
    );
}

#[test]
fn the_repository_fixtures_load_with_something_to_check() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");

    let fixtures = Fixtures::load(&root).expect("they load");

    // One named case per record, so that adding a case stays green.
    let prune = |name: &str| fixtures.prune.iter().any(|c| c.name == name);
    assert!(prune("cascade_orphan_feeders"));
    let compact = |cases: &[CompactCase], name: &str| cases.iter().any(|c| c.name == name);
    assert!(compact(&fixtures.compact, "safe/complement_bypass"));
    assert!(compact(
        &fixtures.compact_unused,
        "traceDependent/newborn_no_grace"
    ));
    let scored = &fixtures.score_verified;
    assert!(scored.iter().any(|c| c.name == "accept/every_tiny_edge"));
    let arch = &fixtures.arch;
    assert_eq!((arch.num_inputs, arch.num_outputs), (12, 3));
    assert_eq!(arch.records.len(), 11);
}
