//! A creature's memetic record, brought to its one wire shape (NEAT-AI#4452).
//!
//! NEAT-AI has written the record in several shapes: weights as a map or as
//! rows, neurons named by runtime id or by UUID. It writes one: `biases` keyed
//! by wire identity and `weights` as `{fromUUID, toUUID, weight}` rows, in the
//! record and in every ancestor (NEAT-AI's `test/fixtures/golden/README.md`).
//!
//! [`canonical_memetic`] is the whole path from any readable shape to that one.
//! It is a port of `convertMemeticToIntIds`, `pruneOrphanMemeticReferences` and
//! `convertMemeticExportToWireJson`, in that order, because the order decides
//! what survives: a reference is resolved first, dropped when the creature has
//! no such structure, and only then written. Every key the port does not name
//! (`generation`, `score`, …) keeps its value and its place.

use std::collections::{HashMap, HashSet};

use crate::creature_validate::{ValidationFailure, reason};
use crate::js_json::{JsonObject, JsonValue, number_text};

/// How many ancestors deep a record keeps, `DEFAULT_ANCESTRY_DEPTH` in NEAT-AI.
pub(crate) const MAX_ANCESTRY_DEPTH: usize = 3;

/// What the record's references are checked against.
pub(crate) struct MemeticGraph<'a> {
    /// The runtime id a wire label or a supplied id names.
    pub(crate) resolve: &'a dyn Fn(&str) -> Option<i64>,
    /// The wire label of a runtime id.
    pub(crate) label: &'a dyn Fn(i64) -> Option<String>,
    /// Every synapse, as a pair of runtime ids.
    pub(crate) pairs: &'a HashSet<(i64, i64)>,
}

/// A memetic record in the canonical wire shape, and what that left behind.
pub(crate) struct CanonicalMemetic {
    pub(crate) record: JsonObject,
    /// References dropped because the creature has no such structure.
    pub(crate) pruned: usize,
    /// The first weight that the wire shape has no place for, as validation
    /// refuses it. A load that does not validate drops it, as TypeScript does.
    pub(crate) dropped: Option<ValidationFailure>,
}

/// Bring `record` to the canonical wire shape for the creature `graph`
/// describes.
///
/// # Errors
/// [`reason::MEMETIC`] when a snapshot's `biases` or `weights`, or an ancestor
/// itself, is of a type no engine can read.
pub(crate) fn canonical_memetic(
    record: &JsonObject,
    graph: &MemeticGraph<'_>,
) -> Result<CanonicalMemetic, ValidationFailure> {
    let mut record = record.clone();
    truncate_ancestry(&mut record, MAX_ANCESTRY_DEPTH);
    if needs_conversion(&record, graph) {
        convert_tree(&mut record, graph);
    }
    let mut pruned = prune_snapshot(&mut record, graph);
    // Only the first level: it is what NEAT-AI prunes.
    for ancestor in ancestors_mut(&mut record) {
        if let JsonValue::Object(ancestor) = ancestor {
            pruned += prune_snapshot(ancestor, graph);
        }
    }
    let dropped = unwritable_weight(&record);
    write_tree(&mut record, graph, "memetic")?;
    Ok(CanonicalMemetic {
        record,
        pruned,
        dropped,
    })
}

/// The first weight of a pruned map that is no weight at all, in the words
/// `creature_validate` has for it.
fn unwritable_weight(record: &JsonObject) -> Option<ValidationFailure> {
    let refuse = |message| Some(ValidationFailure::validation(reason::MEMETIC, message));
    let mut weights: Vec<_> = record.get("weights")?.as_object()?.iter().collect();
    // The order the validator reads them in, so both name the same one.
    weights.sort_unstable_by_key(|(from, _)| *from);
    for (from, entries) in weights {
        let Some(entries) = entries.as_array() else {
            return refuse(format!("Synapse with id {from} has invalid weights."));
        };
        for (index, entry) in entries.iter().enumerate() {
            if matches!(member(entry, "weight"), None | Some(JsonValue::Null)) {
                let to = member(entry, "toId").map(JsonValue::display_text)?;
                return refuse(format!(
                    "Memetic from id {from} to id {to} has invalid weight at index {index}."
                ));
            }
        }
    }
    None
}

/// The snapshot's ancestors, when it has a list of them.
fn ancestors_mut(snapshot: &mut JsonObject) -> &mut [JsonValue] {
    match snapshot.get_mut("ancestry") {
        Some(JsonValue::Array(ancestors)) => ancestors,
        _ => &mut [],
    }
}

/// Drop ancestry deeper than the writer keeps.
fn truncate_ancestry(snapshot: &mut JsonObject, remaining: usize) {
    let ancestors = ancestors_mut(snapshot);
    if ancestors.is_empty() {
        return;
    }
    if remaining == 0 {
        snapshot.remove("ancestry");
        return;
    }
    for ancestor in ancestors {
        if let JsonValue::Object(ancestor) = ancestor {
            truncate_ancestry(ancestor, remaining - 1);
        }
    }
}

/// Whether `key` names a neuron by anything but its runtime id.
fn renames(key: &str, graph: &MemeticGraph<'_>) -> bool {
    (graph.resolve)(key).is_some_and(|id| to_number(key) != id as f64)
}

/// Whether the snapshot, or an ancestor, names a neuron by its wire identity.
fn needs_conversion(snapshot: &JsonObject, graph: &MemeticGraph<'_>) -> bool {
    if let Some(JsonValue::Object(biases)) = snapshot.get("biases")
        && biases.iter().any(|(key, _)| renames(key, graph))
    {
        return true;
    }
    match snapshot.get("weights") {
        Some(JsonValue::Array(_)) => return true,
        Some(JsonValue::Object(weights)) => {
            let renamed = weights.iter().any(|(key, entries)| {
                entries.as_array().is_some_and(|entries| {
                    renames(key, graph)
                        || entries.iter().any(|entry| {
                            member(entry, "toId")
                                .is_some_and(|id| renames(&id.display_text(), graph))
                        })
                })
            });
            if renamed {
                return true;
            }
        }
        _ => {}
    }
    snapshot
        .get("ancestry")
        .and_then(JsonValue::as_array)
        .is_some_and(|ancestors| {
            ancestors
                .iter()
                .filter_map(JsonValue::as_object)
                .any(|ancestor| needs_conversion(ancestor, graph))
        })
}

/// `value.key`, when `value` is an object that has it.
fn member<'a>(value: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    value.as_object()?.get(key)
}

/// Key the snapshot, and each ancestor that needs it, by runtime id.
fn convert_tree(snapshot: &mut JsonObject, graph: &MemeticGraph<'_>) {
    convert_snapshot(snapshot, graph);
    for ancestor in ancestors_mut(snapshot) {
        if let JsonValue::Object(ancestor) = ancestor
            && is_readable(ancestor)
            && needs_conversion(ancestor, graph)
        {
            convert_tree(ancestor, graph);
        }
    }
}

/// Whether an ancestor has the shape of a snapshot (`isMemeticWireData`).
fn is_readable(snapshot: &JsonObject) -> bool {
    let biases = snapshot.get("biases");
    let weights = snapshot.get("weights");
    let ancestry = snapshot.get("ancestry");
    biases.is_none_or(|value| value.as_object().is_some())
        && weights.is_none_or(|value| value.as_object().is_some() || value.as_array().is_some())
        && ancestry.is_none_or(|value| value.as_array().is_some())
}

/// The runtime key for `key`: the id it names, or itself when it is a number.
fn runtime_key(key: &str, graph: &MemeticGraph<'_>) -> Option<String> {
    if let Some(id) = (graph.resolve)(key) {
        return Some(id.to_string());
    }
    let number = to_number(key);
    (!number.is_nan()).then(|| number_text(number))
}

fn convert_snapshot(snapshot: &mut JsonObject, graph: &MemeticGraph<'_>) {
    if let Some(JsonValue::Object(biases)) = snapshot.get_mut("biases") {
        *biases = JsonObject::from_pairs(
            biases
                .iter()
                .filter_map(|(key, value)| Some((runtime_key(key, graph)?, value.clone()))),
        );
    }
    let converted = match snapshot.get("weights") {
        Some(JsonValue::Array(rows)) => weights_from_rows(rows, graph),
        Some(JsonValue::Object(weights)) => {
            JsonObject::from_pairs(weights.iter().filter_map(|(key, entries)| {
                let entries = entries.as_array()?;
                let entries = entries.iter().map(|entry| convert_entry(entry, graph));
                Some((
                    runtime_key(key, graph)?,
                    JsonValue::Array(entries.collect()),
                ))
            }))
        }
        _ => return,
    };
    snapshot.insert("weights", JsonValue::Object(converted));
}

/// Rows, grouped by the source each names. A row naming a neuron the creature
/// does not have is dropped, as is one without a numeric weight.
fn weights_from_rows(rows: &[JsonValue], graph: &MemeticGraph<'_>) -> JsonObject {
    let mut order: Vec<i64> = Vec::new();
    let mut by_source: HashMap<i64, Vec<JsonValue>> = HashMap::new();
    for row in rows {
        let endpoint = |key| (graph.resolve)(member(row, key)?.as_str()?);
        let weight = member(row, "weight").and_then(JsonValue::as_number);
        let (Some(from), Some(to), Some(weight)) =
            (endpoint("fromUUID"), endpoint("toUUID"), weight)
        else {
            continue;
        };
        let entries = by_source.entry(from).or_insert_with(|| {
            order.push(from);
            Vec::new()
        });
        entries.push(JsonValue::Object(JsonObject::from_pairs([
            ("toId".to_owned(), JsonValue::Number(to as f64)),
            ("weight".to_owned(), JsonValue::Number(weight)),
        ])));
    }
    JsonObject::from_pairs(order.into_iter().filter_map(|from| {
        let entries = by_source.remove(&from)?;
        Some((from.to_string(), JsonValue::Array(entries)))
    }))
}

/// One entry of a weights map, with its target as a runtime id.
fn convert_entry(entry: &JsonValue, graph: &MemeticGraph<'_>) -> JsonValue {
    let JsonValue::Object(entry) = entry else {
        return entry.clone();
    };
    let mut entry = entry.clone();
    if let Some(id) = entry
        .get("toId")
        .and_then(|id| (graph.resolve)(&id.display_text()))
    {
        entry.insert("toId", JsonValue::Number(id as f64));
    }
    if let Some(id) = entry
        .get("toUUID")
        .and_then(|uuid| (graph.resolve)(uuid.as_str()?))
    {
        entry.insert("toId", JsonValue::Number(id as f64));
        entry.remove("toUUID");
    }
    JsonValue::Object(entry)
}

/// Drop what names a neuron or a synapse the creature does not have, counting
/// each bias and each weight, and a source that is gone once.
fn prune_snapshot(snapshot: &mut JsonObject, graph: &MemeticGraph<'_>) -> usize {
    let live = |key: &str| runtime_id(to_number(key)).filter(|id| (graph.label)(*id).is_some());
    let mut pruned = 0;
    if let Some(JsonValue::Object(biases)) = snapshot.get_mut("biases") {
        let before = biases.len();
        biases.retain(|key, _| live(key).is_some());
        pruned += before - biases.len();
    }
    if let Some(JsonValue::Object(weights)) = snapshot.get_mut("weights") {
        weights.retain(|key, entries| {
            let Some(from) = live(key) else {
                pruned += 1;
                return false;
            };
            let JsonValue::Array(entries) = entries else {
                return true;
            };
            let before = entries.len();
            entries.retain(|entry| {
                member(entry, "toId")
                    .and_then(JsonValue::as_number)
                    .and_then(runtime_id)
                    .is_some_and(|to| graph.pairs.contains(&(from, to)))
            });
            pruned += before - entries.len();
            !entries.is_empty()
        });
    }
    pruned
}

/// Write the snapshot and every ancestor, at any depth, in the wire shape.
fn write_tree(
    snapshot: &mut JsonObject,
    graph: &MemeticGraph<'_>,
    path: &str,
) -> Result<(), ValidationFailure> {
    let biases = wire_biases(snapshot.get("biases"), graph, path)?;
    snapshot.insert("biases", JsonValue::Object(biases));
    let weights = wire_weights(snapshot.get("weights"), graph, path)?;
    snapshot.insert("weights", JsonValue::Array(weights));
    for (index, ancestor) in ancestors_mut(snapshot).iter_mut().enumerate() {
        let path = format!("{path}.ancestry[{index}]");
        let JsonValue::Object(ancestor) = ancestor else {
            return Err(unreadable(ancestor, &path, "a memetic snapshot object"));
        };
        write_tree(ancestor, graph, &path)?;
    }
    Ok(())
}

fn wire_biases(
    biases: Option<&JsonValue>,
    graph: &MemeticGraph<'_>,
    path: &str,
) -> Result<JsonObject, ValidationFailure> {
    let biases = match biases {
        None => return Ok(JsonObject::default()),
        Some(JsonValue::Object(biases)) => biases,
        Some(other) => {
            let path = format!("{path}.biases");
            return Err(unreadable(other, &path, "an object keyed by wire identity"));
        }
    };
    Ok(JsonObject::from_pairs(
        biases
            .iter()
            .filter(|(_, value)| value.as_number().is_some())
            .map(|(key, value)| {
                let label = canonical_id(key).and_then(graph.label);
                (label.unwrap_or_else(|| key.to_owned()), value.clone())
            }),
    ))
}

fn wire_weights(
    weights: Option<&JsonValue>,
    graph: &MemeticGraph<'_>,
    path: &str,
) -> Result<Vec<JsonValue>, ValidationFailure> {
    let row = |from: &str, to: &str, weight: f64| {
        JsonValue::Object(JsonObject::from_pairs([
            ("fromUUID".to_owned(), JsonValue::String(from.to_owned())),
            ("toUUID".to_owned(), JsonValue::String(to.to_owned())),
            ("weight".to_owned(), JsonValue::Number(weight)),
        ]))
    };
    let mut rows = Vec::new();
    match weights {
        None => {}
        Some(JsonValue::Array(entries)) => {
            for entry in entries {
                let text = |key| member(entry, key).and_then(JsonValue::as_str);
                let weight = member(entry, "weight").and_then(JsonValue::as_number);
                if let (Some(from), Some(to), Some(weight)) =
                    (text("fromUUID"), text("toUUID"), weight)
                {
                    rows.push(row(from, to, weight));
                }
            }
        }
        Some(JsonValue::Object(weights)) => {
            for (key, entries) in weights.iter() {
                let from = if is_canonical_number(key) {
                    canonical_id(key).and_then(graph.label)
                } else {
                    Some(key.to_owned())
                };
                let (Some(from), Some(entries)) = (from, entries.as_array()) else {
                    continue;
                };
                for entry in entries {
                    let to = match member(entry, "toUUID").and_then(JsonValue::as_str) {
                        Some(uuid) => Some(uuid.to_owned()),
                        None => member(entry, "toId")
                            .and_then(JsonValue::as_number)
                            .and_then(runtime_id)
                            .and_then(graph.label),
                    };
                    let weight = member(entry, "weight").and_then(JsonValue::as_number);
                    if let (Some(to), Some(weight)) = (to.filter(|to| !to.is_empty()), weight) {
                        rows.push(row(&from, &to, weight));
                    }
                }
            }
        }
        Some(other) => {
            let path = format!("{path}.weights");
            let expected = "an array of {fromUUID, toUUID, weight} rows";
            return Err(unreadable(other, &path, expected));
        }
    }
    Ok(rows)
}

fn unreadable(value: &JsonValue, path: &str, expected: &str) -> ValidationFailure {
    let kind = match value {
        JsonValue::Null => "null",
        JsonValue::Array(_) => "an array",
        JsonValue::Bool(_) => "boolean",
        JsonValue::Number(_) => "number",
        JsonValue::String(_) => "string",
        JsonValue::Object(_) => "object",
    };
    ValidationFailure::validation(
        reason::MEMETIC,
        format!("{path} must be {expected} — got {kind}"),
    )
}

/// `value` as a runtime id, when it is a whole number an id can hold.
fn runtime_id(value: f64) -> Option<i64> {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    (value.fract() == 0.0 && value.abs() <= EXACT).then_some(value as i64)
}

/// Whether `key` is a number written the way JavaScript writes it.
fn is_canonical_number(key: &str) -> bool {
    let number = to_number(key);
    number.is_finite() && number_text(number) == key
}

/// The runtime id `key` spells, when it is spelt the canonical way.
fn canonical_id(key: &str) -> Option<i64> {
    is_canonical_number(key)
        .then(|| to_number(key))
        .and_then(runtime_id)
}

/// JavaScript's `Number(text)`.
fn to_number(text: &str) -> f64 {
    let text = text.trim();
    if text.is_empty() {
        return 0.0;
    }
    for (prefix, radix) in [
        ("0x", 16),
        ("0X", 16),
        ("0o", 8),
        ("0O", 8),
        ("0b", 2),
        ("0B", 2),
    ] {
        if let Some(digits) = text.strip_prefix(prefix) {
            return u64::from_str_radix(digits, radix).map_or(f64::NAN, |value| value as f64);
        }
    }
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    // Rust also reads `inf` and `nan`, which JavaScript does not.
    if unsigned != "Infinity" && !unsigned.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return f64::NAN;
    }
    text.parse().unwrap_or(f64::NAN)
}
