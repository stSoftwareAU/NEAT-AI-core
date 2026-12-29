//! The native/WASM golden records: parsing, comparison and replay.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};

use crate::host::{Bundle, Callback, JsValue};

/// Slack on a float: `FLOAT_TOLERANCE · max(1, |native|)`.
// Twin of `FLOAT_TOLERANCE` in `scripts/check_wasm_prune_parity.ts`.
const FLOAT_TOLERANCE: f64 = 1e-9;

/// Which pruning entry point a case drives, and its answer.
#[derive(Debug, Clone)]
pub struct PruneCase {
    /// Case name.
    pub name: String,
    /// `neuron` or `synapse`.
    pub op: String,
    /// The request.
    pub request: Value,
    /// The answer native gave.
    pub response: Value,
}

/// One compaction request and its answer.
#[derive(Debug, Clone)]
pub struct CompactCase {
    /// Case name.
    pub name: String,
    /// The exact wire string native answered.
    pub request_text: String,
    /// The answer native gave.
    pub response: Value,
}

/// What the deterministic scorer returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerKind {
    /// A well-formed score.
    Score,
    /// A string that is not a score.
    Malformed,
    /// Throws an `Error`.
    Throw,
    /// Returns a number.
    NonString,
    /// Throws a bare string.
    ThrowString,
    /// Throws a plain object.
    ThrowObject,
    /// Throws an object whose `message` accessor throws.
    ThrowGetter,
}

/// How the deadline callback behaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlineKind {
    /// Expires after a number of scorer calls.
    Poll,
    /// Throws.
    Throws,
    /// Answers a string.
    NonBoolean,
}

/// The deterministic scorer of one case.
#[derive(Debug, Clone)]
pub struct ScorerSpec {
    /// What the scorer does.
    pub answer: AnswerKind,
    /// What the deadline does.
    pub deadline: DeadlineKind,
    /// `(fromUUID, toUUID)` edges whose loss costs 1000 each.
    pub protect: Vec<(String, String)>,
    /// Under `poll`, the call count at which the deadline expires.
    pub expire_after_scores: Option<u64>,
}

/// One score-verified request, scorer and answer.
#[derive(Debug, Clone)]
pub struct ScoreVerifiedCase {
    /// Case name.
    pub name: String,
    /// The exact wire string native answered.
    pub request_text: String,
    /// The scorer it was recorded against.
    pub scorer: ScorerSpec,
    /// How many times native called it.
    pub scorer_calls: u64,
    /// The answer native gave.
    pub response: Value,
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// A golden entry: its name and fields.
type Entry = (String, Map<String, Value>);

fn cases(text: &str, path: &str) -> Result<Vec<Entry>, String> {
    let json: Value = serde_json::from_str(text).map_err(|e| format!("{path}: {e}"))?;
    let Value::Array(list) = json else {
        return Err(format!("{path} carries no cases"));
    };
    if list.is_empty() {
        return Err(format!(
            "{path} carries no cases — the parity gate would pass vacuously"
        ));
    }
    list.into_iter()
        .enumerate()
        .map(|(i, entry)| match entry {
            Value::Object(entry) => match entry.get("name").and_then(Value::as_str) {
                Some(name) => Ok((name.to_owned(), entry)),
                None => Err(format!("{path}: case #{i} has no string name")),
            },
            _ => Err(format!("{path}: case #{i} has no string name")),
        })
        .collect()
}

fn object(entry: &Map<String, Value>, key: &str, path: &str, name: &str) -> Result<Value, String> {
    match entry.get(key) {
        Some(value @ Value::Object(_)) => Ok(value.clone()),
        _ => Err(format!("{path}: case {name} has no object {key}")),
    }
}

/// Deep equality as JavaScript sees it: `2` and `2.0` are one number.
fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| same_json(v, w)))
        }
        _ => a == b,
    }
}

fn request_text(entry: &Map<String, Value>, path: &str, name: &str) -> Result<String, String> {
    let request = object(entry, "request", path, name)?;
    let text = entry
        .get("requestText")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| format!("{path}: case {name} has no requestText wire string"))?;
    let parsed: Value = serde_json::from_str(text)
        .map_err(|e| format!("{path}: case {name} has an unreadable requestText: {e}"))?;
    if !same_json(&parsed, &request) {
        return Err(format!(
            "{path}: case {name} has a requestText that does not parse to its request"
        ));
    }
    Ok(text.to_owned())
}

/// Parse the pruning record.
pub fn parse_prune(text: &str, path: &str) -> Result<Vec<PruneCase>, String> {
    cases(text, path)?
        .into_iter()
        .map(|(name, entry)| {
            let op = entry
                .get("op")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{path}: case {name} has no string op"))?
                .to_owned();
            Ok(PruneCase {
                request: object(&entry, "request", path, &name)?,
                response: object(&entry, "response", path, &name)?,
                op,
                name,
            })
        })
        .collect()
}

/// Parse a compaction record.
pub fn parse_compact(text: &str, path: &str) -> Result<Vec<CompactCase>, String> {
    cases(text, path)?
        .into_iter()
        .map(|(name, entry)| {
            Ok(CompactCase {
                request_text: request_text(&entry, path, &name)?,
                response: object(&entry, "response", path, &name)?,
                name,
            })
        })
        .collect()
}

/// Refuse a case name used twice across the compaction records.
pub fn refuse_duplicate_names<'a>(
    cases: impl Iterator<Item = &'a CompactCase>,
) -> Result<(), String> {
    let mut seen = HashSet::new();
    for case in cases {
        if !seen.insert(case.name.as_str()) {
            return Err(format!("duplicate golden case name: {}", case.name));
        }
    }
    Ok(())
}

/// A whole number `>= 0`, however it is written.
fn count(value: &Value) -> Option<u64> {
    value
        .as_f64()
        .filter(|n| n.fract() == 0.0 && *n >= 0.0)
        .map(|n| n as u64)
}

fn scorer_spec(spec: Option<&Value>) -> Result<ScorerSpec, String> {
    let Some(Value::Object(spec)) = spec else {
        return Err("is not an object".to_owned());
    };
    let answer = match spec.get("answer").and_then(Value::as_str) {
        Some("score") => AnswerKind::Score,
        Some("malformed") => AnswerKind::Malformed,
        Some("throw") => AnswerKind::Throw,
        Some("nonString") => AnswerKind::NonString,
        Some("throwString") => AnswerKind::ThrowString,
        Some("throwObject") => AnswerKind::ThrowObject,
        Some("throwGetter") => AnswerKind::ThrowGetter,
        other => return Err(format!("has unknown answer {other:?}")),
    };
    let deadline = match spec.get("deadline") {
        None => return Err("has no deadline".to_owned()),
        Some(value) => match value.as_str() {
            Some("poll") => DeadlineKind::Poll,
            Some("throws") => DeadlineKind::Throws,
            Some("nonBoolean") => DeadlineKind::NonBoolean,
            _ => return Err(format!("has unknown deadline {value}")),
        },
    };
    let protect = spec
        .get("protect")
        .and_then(Value::as_array)
        .and_then(|list| {
            list.iter()
                .map(|p| {
                    Some((
                        p.get("fromUUID")?.as_str()?.to_owned(),
                        p.get("toUUID")?.as_str()?.to_owned(),
                    ))
                })
                .collect::<Option<Vec<_>>>()
        })
        .ok_or("has a malformed protect list")?;
    let expire_after_scores = match spec.get("expireAfterScores") {
        Some(Value::Null) => None,
        other => Some(
            other
                .and_then(count)
                .ok_or("has an expireAfterScores that is neither null nor an integer >= 0")?,
        ),
    };
    Ok(ScorerSpec {
        answer,
        deadline,
        protect,
        expire_after_scores,
    })
}

/// Parse the score-verified record.
pub fn parse_score_verified(text: &str, path: &str) -> Result<Vec<ScoreVerifiedCase>, String> {
    cases(text, path)?
        .into_iter()
        .map(|(name, entry)| {
            Ok(ScoreVerifiedCase {
                request_text: request_text(&entry, path, &name)?,
                scorer: scorer_spec(entry.get("scorer")).map_err(|problem| {
                    format!("{path}: case {name} has no valid scorer spec: scorer {problem}")
                })?,
                scorer_calls: entry.get("scorerCalls").and_then(count).ok_or_else(|| {
                    format!("{path}: case {name} has no integer scorerCalls >= 0")
                })?,
                response: object(&entry, "response", path, &name)?,
                name,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

fn show(value: &Value) -> String {
    let text = value.to_string();
    match text.char_indices().nth(120) {
        Some(_) => format!("{}…", text.chars().take(117).collect::<String>()),
        None => text,
    }
}

fn numbers_agree(expected: f64, actual: f64) -> bool {
    expected == actual
        || (expected.is_finite()
            && actual.is_finite()
            && (expected - actual).abs() <= FLOAT_TOLERANCE * expected.abs().max(1.0))
}

/// One line per difference; empty when the two answers agree.
pub fn compare_answer(expected: &Value, actual: &Value, path: &str) -> Vec<String> {
    let mismatch = || {
        vec![format!(
            "{path}: native {}, wasm {}",
            show(expected),
            show(actual)
        )]
    };
    match (expected, actual) {
        (Value::Number(e), Value::Number(a)) => match (e.as_f64(), a.as_f64()) {
            (Some(e), Some(a)) if numbers_agree(e, a) => Vec::new(),
            _ => mismatch(),
        },
        (Value::Array(e), Value::Array(a)) => {
            if e.len() != a.len() {
                return vec![format!(
                    "{path}: native has {} entries, wasm has {}",
                    e.len(),
                    a.len()
                )];
            }
            e.iter()
                .zip(a)
                .enumerate()
                .flat_map(|(i, (e, a))| compare_answer(e, a, &format!("{path}[{i}]")))
                .collect()
        }
        (Value::Object(e), Value::Object(a)) => {
            let keys: BTreeSet<&String> = e.keys().chain(a.keys()).collect();
            keys.into_iter()
                .flat_map(|key| match (e.get(key), a.get(key)) {
                    (Some(e), Some(a)) => compare_answer(e, a, &format!("{path}.{key}")),
                    (None, Some(a)) => {
                        vec![format!("{path}.{key}: absent natively, wasm {}", show(a))]
                    }
                    (Some(e), None) => vec![format!(
                        "{path}.{key}: native {}, absent from wasm",
                        show(e)
                    )],
                    (None, None) => Vec::new(),
                })
                .collect()
        }
        _ if expected == actual => Vec::new(),
        _ => mismatch(),
    }
}

/// Check `provenance.crateVersion` is present, then drop it: it moves with every
/// release, so no record can pin it.
pub fn normalise_answer(answer: &Value) -> (Value, Vec<String>) {
    let mut copy = answer.clone();
    let mut problems = Vec::new();
    if copy.get("ok") != Some(&Value::Bool(true)) {
        return (copy, problems);
    }
    let Value::Object(map) = &mut copy else {
        return (copy, problems);
    };
    if map.contains_key("safe") || map.contains_key("aggressive") {
        for key in ["safe", "aggressive"] {
            match map.get_mut(key) {
                Some(variant) if variant.get("ok").is_some_and(Value::is_boolean) => {
                    let (normalised, found) = normalise_answer(variant);
                    *variant = normalised;
                    problems.extend(found.into_iter().map(|p| format!("{key}.{p}")));
                }
                _ => problems.push(format!("{key}: missing variant response")),
            }
        }
        return (copy, problems);
    }
    let version = map
        .get("provenance")
        .and_then(|p| p.get("crateVersion"))
        .and_then(Value::as_str);
    if version.is_none_or(str::is_empty) {
        problems.push("provenance.crateVersion: missing from wasm answer".to_owned());
    }
    if let Some(Value::Object(provenance)) = map.get_mut("provenance") {
        provenance.remove("crateVersion");
    }
    (copy, problems)
}

// ---------------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------------

fn surface_missing(bundle: &Bundle, export: &str, surface: &str) -> Option<String> {
    (!bundle.has_function(export))
        .then(|| format!("the bundle exports no {export}() — {surface} never reached wasm"))
}

fn parse_answer(name: &str, raw: &str) -> Result<Value, String> {
    serde_json::from_str(raw)
        .map_err(|e| format!("{name}: wasm answered something that is not JSON: {e}"))
}

fn differences(name: &str, expected: &Value, actual: &Value) -> impl Iterator<Item = String> {
    compare_answer(expected, actual, "$")
        .into_iter()
        .map(move |d| format!("{name}: {d}"))
}

/// Replay the pruning record.
pub fn check_prune(bundle: &mut Bundle, cases: &[PruneCase]) -> Vec<String> {
    let missing: Vec<String> = ["prune_neuron", "prune_synapse"]
        .iter()
        .filter_map(|e| surface_missing(bundle, e, "the pruning surface"))
        .collect();
    if !missing.is_empty() {
        return missing;
    }
    let mut failures = Vec::new();
    for case in cases {
        let export = match case.op.as_str() {
            "neuron" => "prune_neuron",
            "synapse" => "prune_synapse",
            op => {
                failures.push(format!("{}: op '{op}' names no entry point", case.name));
                continue;
            }
        };
        let raw = match bundle.call_text(export, &case.request.to_string(), &[]) {
            Ok(raw) => raw,
            // The instance is unusable after a trap.
            Err(e) => {
                failures.push(format!("{}: {e:#}", case.name));
                break;
            }
        };
        match parse_answer(&case.name, &raw) {
            Ok(answer) => failures.extend(differences(&case.name, &case.response, &answer)),
            Err(e) => failures.push(e),
        }
    }
    failures
}

/// Replay a compaction record.
pub fn check_compact(bundle: &mut Bundle, cases: &[CompactCase]) -> Vec<String> {
    if let Some(missing) = surface_missing(bundle, "compact_creature", "the compaction surface") {
        return vec![missing];
    }
    let mut failures = Vec::new();
    for case in cases {
        let raw = match bundle.call_text("compact_creature", &case.request_text, &[]) {
            Ok(raw) => raw,
            Err(e) => {
                failures.push(format!("{}: {e:#}", case.name));
                break;
            }
        };
        match parse_answer(&case.name, &raw) {
            Ok(parsed) => {
                let (answer, problems) = normalise_answer(&parsed);
                failures.extend(differences(&case.name, &case.response, &answer));
                failures.extend(problems.into_iter().map(|p| format!("{}: {p}", case.name)));
            }
            Err(e) => failures.push(e),
        }
    }
    failures
}

/// The scorer and deadline of one case, and the scorer's call counter.
pub struct Callbacks {
    /// The scorer, as the bundle receives it.
    pub scorer: JsValue,
    /// The deadline callback.
    pub expired: JsValue,
    calls: Arc<AtomicU64>,
}

impl Callbacks {
    /// How many times the scorer has been called.
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::SeqCst)
    }
}

/// The score of a trial creature: fewer synapses is better, a lost protected
/// edge costs 1000.
fn score(creature: &str, protect: &[(String, String)]) -> Result<JsValue, JsValue> {
    let parsed: Value =
        serde_json::from_str(creature).map_err(|e| JsValue::Error(e.to_string()))?;
    let synapses = parsed
        .get("synapses")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let has = |from: &str, to: &str| {
        synapses.iter().any(|s| {
            s.get("fromUUID").and_then(Value::as_str) == Some(from)
                && s.get("toUUID").and_then(Value::as_str) == Some(to)
        })
    };
    let missing = protect.iter().filter(|(f, t)| !has(f, t)).count();
    let score = -(synapses.len() as i64) - 1000 * missing as i64;
    Ok(JsValue::Str(format!("{{\"score\":{score}}}")))
}

/// Fresh callbacks for one case.
pub fn callbacks(spec: &ScorerSpec) -> Callbacks {
    let calls = Arc::new(AtomicU64::new(0));
    let (answer, protect, counter) = (spec.answer, spec.protect.clone(), Arc::clone(&calls));
    let scorer: Callback = Arc::new(move |creature| {
        counter.fetch_add(1, Ordering::SeqCst);
        match answer {
            AnswerKind::Throw => Err(JsValue::Error("scorer refused".to_owned())),
            AnswerKind::ThrowString => Err(JsValue::Str("plain refusal".to_owned())),
            AnswerKind::ThrowObject => Err(JsValue::Object),
            AnswerKind::ThrowGetter => Err(JsValue::ObjectWithThrowingMessage),
            AnswerKind::Malformed => Ok(JsValue::Str("not a score".to_owned())),
            AnswerKind::NonString => Ok(JsValue::Number(42.0)),
            AnswerKind::Score => score(creature.unwrap_or_default(), &protect),
        }
    });
    let (deadline, after, counter) = (spec.deadline, spec.expire_after_scores, Arc::clone(&calls));
    let expired: Callback = Arc::new(move |_| match deadline {
        DeadlineKind::Throws => Err(JsValue::Error("clock broken".to_owned())),
        DeadlineKind::NonBoolean => Ok(JsValue::Str("yes".to_owned())),
        DeadlineKind::Poll => Ok(JsValue::Bool(
            after.is_some_and(|n| counter.load(Ordering::SeqCst) >= n),
        )),
    });
    Callbacks {
        scorer: JsValue::Function(scorer),
        expired: JsValue::Function(expired),
        calls,
    }
}

/// Replay the score-verified record.
pub fn check_score_verified(bundle: &mut Bundle, cases: &[ScoreVerifiedCase]) -> Vec<String> {
    if let Some(missing) =
        surface_missing(bundle, "score_verified_prune", "the score-verified surface")
    {
        return vec![missing];
    }
    let mut failures = Vec::new();
    for case in cases {
        let callbacks = callbacks(&case.scorer);
        let extra = [callbacks.scorer.clone(), callbacks.expired.clone()];
        let raw = match bundle.call_text("score_verified_prune", &case.request_text, &extra) {
            Ok(raw) => raw,
            Err(e) => {
                failures.push(format!("{}: {e:#}", case.name));
                break;
            }
        };
        match parse_answer(&case.name, &raw) {
            Ok(answer) => failures.extend(differences(&case.name, &case.response, &answer)),
            Err(e) => failures.push(e),
        }
        if callbacks.calls() != case.scorer_calls {
            failures.push(format!(
                "{}: scorer called {} time(s), native called it {}",
                case.name,
                callbacks.calls(),
                case.scorer_calls
            ));
        }
    }
    failures
}
