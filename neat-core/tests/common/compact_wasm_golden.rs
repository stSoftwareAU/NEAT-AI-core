//! The golden record of what the native compaction JSON ABI answers (Issue #779).
//!
//! `neat_core::compact_creature_json` is the function the WASM `compact_creature`
//! export renames, so a Deno gate that drives the built bundle through the same
//! requests can compare its answers to the ones recorded here. The file is a
//! pretty-printed JSON array of `{ name, note, request, requestText, response }`
//! objects.
//!
//! `requestText` is the exact byte string the native answer was produced from
//! (`request.to_string()`). The WASM gate sends that string verbatim rather than
//! re-serialising `request` in JavaScript: a serde error message carries a byte
//! column into the request (`at line 1 column 477`), and `JSON.stringify`
//! writes `-2.0` as `-2`, so a re-serialised request moves that column and a
//! correct bundle would fail the gate.
//!
//! The one thing normalised is `provenance.crateVersion`, which changes on every
//! version bump and so cannot be pinned; it is asserted against this crate's own
//! version and then dropped. Everything else, `sourceRevision` and `mode`
//! included, is recorded as answered.
//!
//! Included by path (`#[path = "common/compact_wasm_golden.rs"] mod compact_wasm_golden;`),
//! like `golden_fixture.rs`, so a target compiles only what it uses.

use neat_core::compact_creature_json;
use serde_json::Value;
use std::collections::HashSet;

/// One request a test asks the ABI, with what it pins.
pub struct GoldenCase {
    pub name: String,
    pub note: String,
    pub request: Value,
}

/// The exact wire string the record sends for `request`.
pub fn request_text(request: &Value) -> String {
    request.to_string()
}

/// The ABI's answer to the wire string `request_text`, with
/// `provenance.crateVersion` checked and removed.
pub fn normalised_answer(request_text: &str) -> Value {
    let mut answer: Value =
        serde_json::from_str(&compact_creature_json(request_text)).expect("the ABI answers JSON");
    normalise_versions(&mut answer);
    answer
}

fn normalise_versions(answer: &mut Value) {
    if answer["ok"] == true {
        if answer.get("safe").is_some() {
            normalise_versions(&mut answer["safe"]);
            normalise_versions(&mut answer["aggressive"]);
            return;
        }
        let provenance = answer["provenance"]
            .as_object_mut()
            .expect("an ok answer carries provenance");
        let version = provenance
            .remove("crateVersion")
            .expect("an ok answer carries provenance.crateVersion");
        assert_eq!(
            version,
            Value::String(env!("CARGO_PKG_VERSION").to_string()),
            "provenance.crateVersion is not this crate's version"
        );
    }
}

/// Writes the record when `UPDATE_COMPACT_GOLDEN` is set, then checks that the
/// file at `path` holds exactly these cases and what the ABI answers for them.
///
/// `test_target` names the test file, for the regenerate hint.
pub fn check_or_update(path: &str, test_target: &str, cases: &[GoldenCase]) {
    let hint = format!(
        "regenerate with UPDATE_COMPACT_GOLDEN=1 cargo test -p neat-core --test {test_target}"
    );

    let mut seen = HashSet::new();
    for case in cases {
        assert!(
            seen.insert(case.name.as_str()),
            "duplicate golden case name {}",
            case.name
        );
    }

    if std::env::var_os("UPDATE_COMPACT_GOLDEN").is_some() {
        let record: Vec<Value> = cases
            .iter()
            .map(|case| {
                serde_json::json!({
                    "name": case.name,
                    "note": case.note,
                    "request": case.request,
                    "requestText": request_text(&case.request),
                    "response": normalised_answer(&request_text(&case.request)),
                })
            })
            .collect();
        let mut text = serde_json::to_string_pretty(&record).unwrap();
        text.push('\n');
        std::fs::write(path, text).unwrap();
    }

    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}; {hint}"));
    let recorded: Vec<Value> =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path} is not JSON: {e}; {hint}"));

    let recorded_names: Vec<&str> = recorded
        .iter()
        .map(|entry| entry["name"].as_str().unwrap_or("<unnamed>"))
        .collect();
    let expected_names: Vec<&str> = cases.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(
        recorded_names, expected_names,
        "the recorded case names differ from the case list; {hint}"
    );

    for (entry, case) in recorded.iter().zip(cases) {
        let name = &case.name;
        assert!(
            entry["note"].as_str().is_some_and(|note| !note.is_empty()),
            "case {name}: the recorded note is empty; {hint}"
        );
        assert_eq!(
            entry["request"], case.request,
            "case {name}: the recorded request differs from the case; {hint}"
        );
        let wire = entry["requestText"]
            .as_str()
            .unwrap_or_else(|| panic!("case {name}: the record carries no requestText; {hint}"));
        assert_eq!(
            wire,
            request_text(&case.request),
            "case {name}: the recorded requestText is not the wire string native answers; {hint}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(wire).ok().as_ref(),
            Some(&entry["request"]),
            "case {name}: the recorded requestText does not parse to the recorded request; {hint}"
        );
        assert_eq!(
            entry["response"],
            normalised_answer(wire),
            "case {name}: the native ABI answers differently from the record; {hint}"
        );
    }
}
