//! Reading a [`Creature`] from JSON, as NEAT-AI's `Creature.fromJSON` does
//! (NEAT-AI#4452).
//!
//! The rules here are the loader's, not the validator's: what a file must look
//! like to be read at all, what an older file is brought up to, and what is
//! repaired on the way in. [`Creature::validate`] says whether the creature
//! that results is sound.
//!
//! # Where this and TypeScript differ
//!
//! - **A hidden or output neuron with no squash is refused.** TypeScript draws
//!   a random one, so the creature saved would not compute what the one read
//!   did.
//! - **Two neurons with one UUID are refused**, `validate` or not. TypeScript
//!   gives every synapse that names them to the later one.
//! - **A neuron with no name at all**, from a file older than UUIDs, is called
//!   after its place in the file. TypeScript draws a new UUID at each load.
//! - **A trace stays with its neuron or synapse** when the load reorders or
//!   removes rows. TypeScript keeps traces by index, which then name another.
//! - **A merge keeps a tag as it was written.** TypeScript drops any field but
//!   `name` and `value`, and refuses a value that is not text.
//! - **An explicit `null`** for a synapse's `type` reads as no type. TypeScript
//!   writes the `null` back.
//! - **An `IF` among the first neurons that lost a role** to a strip or a merge
//!   is repaired like any other. TypeScript looks before it moves constants to
//!   the front, and passes over one that is still at index 2 or below.
//! - **A creature that breaks several rules** can be refused for another of
//!   them, because a squash, a UUID and the memetic record are checked as they
//!   are read.
//! - **JSON nested more than 128 deep** is malformed.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::compact_duplicate_synapses::{
    has_duplicate_synapses_indexed, merge_duplicate_synapses, repair_inward_synapses,
};
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, canonical_input_index, parse_synapse_type,
};
use crate::creature_memetic_wire::{MemeticGraph, canonical_memetic};
use crate::creature_type::{Creature, Extras, Tags, check_weight, role_name};
use crate::creature_validate::{ValidateOptions, ValidationFailure, derived_neuron_id, reason};
use crate::js_json::{JsonObject, JsonValue};
use crate::prune_cleanup::{CleanupError, cleanup_orphaned_neurons};
use crate::synapse_type::SynapseType;

/// The version a creature that names none is saved as.
pub(crate) const DEFAULT_SEMANTIC_VERSION: &str = "4.0.0";
/// `MAX_CREATURE_NEURONS` in NEAT-AI: the widest `input` or `output` read.
const MAX_SHAPE_COUNT: f64 = 1_000_000.0;
/// `MAX_SAFE_WEIGHT_BIAS` in NEAT-AI.
pub(crate) const MAX_WEIGHT_BIAS: f64 = 9_007_199_254_740_991.0;
/// Runtime ids a hidden or constant neuron may bring with it.
const STRUCTURAL_IDS: std::ops::Range<i64> = 1_000_000..2_000_000_000;

/// How to read a creature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions<'a> {
    /// Who is asking, for the messages.
    pub source: &'a str,
    /// Drop a synapse that runs backwards on a forward-only creature, and
    /// repair what that leaves, instead of refusing the creature.
    pub strip_recurrent: bool,
    /// Check the creature once it is read, after repairing a forward-only one
    /// whose hidden neuron hears nothing.
    pub validate: bool,
}

impl Default for LoadOptions<'_> {
    fn default() -> Self {
        Self {
            source: "fromJSON",
            strip_recurrent: false,
            validate: false,
        }
    }
}

/// What reading changed, for a caller to log. All zero for a sound file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadReport {
    /// Biases brought within the range a creature may hold.
    pub clamped_biases: usize,
    /// Weights brought within the range a creature may hold.
    pub clamped_weights: usize,
    /// Backward synapses dropped from a forward-only creature.
    pub stripped_synapses: usize,
    /// Synapses merged into another of the same endpoints and role.
    pub merged_synapses: usize,
    /// Memetic references dropped because the creature has no such structure.
    pub pruned_memetic: usize,
}

/// Why a creature could not be read.
#[derive(Debug, Clone, PartialEq)]
pub enum CreatureLoadError {
    /// It breaks a rule the loader enforces.
    Invalid(ValidationFailure),
    /// A synapse names a neuron the creature does not have.
    UnresolvedEndpoint(String),
    /// It is not JSON, or not the shape of a creature.
    Malformed(String),
}

impl fmt::Display for CreatureLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(failure) => f.write_str(&failure.message),
            Self::UnresolvedEndpoint(message) | Self::Malformed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for CreatureLoadError {}

impl From<ValidationFailure> for CreatureLoadError {
    fn from(failure: ValidationFailure) -> Self {
        Self::Invalid(failure)
    }
}

fn topology(reason: &'static str, message: impl Into<String>) -> CreatureLoadError {
    ValidationFailure::topology(reason, message).into()
}

fn malformed(message: impl Into<String>) -> CreatureLoadError {
    CreatureLoadError::Malformed(message.into())
}

impl Creature {
    /// Read a creature, refusing one that would need repair beyond what every
    /// load does.
    ///
    /// # Errors
    /// See [`CreatureLoadError`].
    pub fn from_json(text: &str) -> Result<Self, CreatureLoadError> {
        Self::load(text, &LoadOptions::default()).map(|(creature, _)| creature)
    }

    /// Read a creature, and say what reading it changed.
    ///
    /// # Errors
    /// See [`CreatureLoadError`].
    pub fn load(
        text: &str,
        options: &LoadOptions<'_>,
    ) -> Result<(Self, LoadReport), CreatureLoadError> {
        let json = JsonValue::parse(text).map_err(|error| malformed(error.to_string()))?;
        Self::load_value(&json, options)
    }

    /// As [`Self::load`], from text already parsed.
    pub(crate) fn load_value(
        json: &JsonValue,
        options: &LoadOptions<'_>,
    ) -> Result<(Self, LoadReport), CreatureLoadError> {
        let json = json.as_object().ok_or_else(not_an_object)?;
        Loader::new(json, *options)?.load()
    }

    /// As [`Self::load_value`], with more synapses, which [`numbered`] reads.
    pub(crate) fn load_numbered(
        json: &JsonValue,
        synapses: &[f64],
    ) -> Result<Self, CreatureLoadError> {
        let json = json.as_object().ok_or_else(not_an_object)?;
        let mut loader = Loader::new(json, LoadOptions::default())?;
        loader.numbered = synapses;
        loader.load().map(|(creature, _)| creature)
    }
}

/// How many numbers a numbered synapse is: the positions of the neurons it is
/// from and to, the inputs first; its weight; and its [`SynapseType`].
pub(crate) const NUMBERED: usize = 4;

/// The positions, weight and role of a numbered synapse, in a creature of
/// `count` neurons.
fn numbered(row: &[f64], count: usize) -> Option<(usize, usize, f64, SynapseType)> {
    let whole = |number: f64, end: usize| {
        (number.fract() == 0.0 && (0.0..end as f64).contains(&number)).then_some(number as usize)
    };
    let &[from, to, weight, role] = row else {
        return None;
    };
    Some((
        whole(from, count)?,
        whole(to, count)?,
        weight,
        SynapseType::from(whole(role, 4)? as u8),
    ))
}

fn not_an_object() -> CreatureLoadError {
    malformed("a creature must be a JSON object")
}

/// The value under `key`, unless JavaScript would call it false.
fn truthy<'a>(object: &'a JsonObject, key: &str) -> Option<&'a JsonValue> {
    object.get(key).filter(|value| value.is_truthy())
}

/// The value under `key`, unless it is absent or `null`.
fn present<'a>(object: &'a JsonObject, key: &str) -> Option<&'a JsonValue> {
    object.get(key).filter(|value| **value != JsonValue::Null)
}

/// `value` as JavaScript's `${value}` prints it.
fn shown(value: Option<&JsonValue>) -> String {
    value.map_or_else(|| "undefined".to_owned(), JsonValue::display_text)
}

/// `value` as the loader's messages quote it.
fn quoted(value: Option<&JsonValue>) -> String {
    match value {
        Some(JsonValue::String(_)) => format!("string {}", value.expect("matched")),
        _ => shown(value),
    }
}

/// The first `limit` UTF-16 units of `text`, marked when that is not all of it.
fn shortened(text: String, limit: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() <= limit {
        return text;
    }
    format!("{}…", String::from_utf16_lossy(&units[..limit]))
}

fn text_field(
    object: &JsonObject,
    key: &str,
    owner: &str,
) -> Result<Option<String>, CreatureLoadError> {
    match present(object, key) {
        None => Ok(None),
        Some(JsonValue::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(malformed(format!(
            "{owner}: '{key}' must be a string, got {}",
            other.display_text()
        ))),
    }
}

fn list<'a>(
    object: &'a JsonObject,
    key: &str,
    legacy_key: &str,
) -> Result<&'a [JsonValue], CreatureLoadError> {
    truthy(object, legacy_key)
        .or_else(|| object.get(key))
        .and_then(JsonValue::as_array)
        .ok_or_else(|| malformed(format!("a creature must have an array of {key}")))
}

/// `input` or `output`: a whole number a creature can be that wide.
fn shape_count(json: &JsonObject, key: &str, source: &str) -> Result<usize, CreatureLoadError> {
    let value = json.get(key);
    match value.and_then(JsonValue::as_number) {
        Some(count) if count.fract() == 0.0 && (1.0..=MAX_SHAPE_COUNT).contains(&count) => {
            Ok(count as usize)
        }
        _ => Err(ValidationFailure::validation(
            reason::OTHER,
            format!(
                "Invalid creature '{key}' count (source={source}): expected an integer in \
                 [1, {MAX_SHAPE_COUNT}], got {}",
                shortened(quoted(value), 64)
            ),
        )
        .into()),
    }
}

/// A creature-level UUID is not kept, but one that is not a UUID means the file
/// is corrupt or hostile (NEAT-AI#3670, #3843).
fn check_creature_uuid(json: &JsonObject, source: &str) -> Result<(), CreatureLoadError> {
    let Some(value) = json.get("uuid") else {
        return Ok(());
    };
    let is_uuid = value.as_str().is_some_and(|text| {
        let groups: Vec<&str> = text.split('-').collect();
        groups.iter().map(|group| group.len()).eq([8, 4, 4, 4, 12])
            && groups
                .iter()
                .all(|group| group.bytes().all(|b| b.is_ascii_hexdigit()))
    });
    if is_uuid {
        return Ok(());
    }
    Err(ValidationFailure::validation(
        reason::OTHER,
        format!(
            "Invalid creature uuid {} (source={source}): expected a canonical UUID. Refusing to \
             load — an arbitrary uuid reaches the filesystem as a path component.",
            shortened(value.to_string(), 128)
        ),
    )
    .into())
}

fn clamp(value: f64, clamped: &mut usize) -> f64 {
    if value.abs() > MAX_WEIGHT_BIAS {
        *clamped += 1;
    }
    value.clamp(-MAX_WEIGHT_BIAS, MAX_WEIGHT_BIAS)
}

/// Neuron tags, one per name: a repeat replaces the value in place.
fn neuron_tags(tags: &[JsonValue]) -> Tags {
    let mut merged: Vec<JsonValue> = Vec::new();
    let name = |tag: &JsonValue| tag.as_object().and_then(|tag| tag.get("name")).cloned();
    for tag in tags {
        let field = |key: &str| Some((key.to_owned(), tag.as_object()?.get(key)?.clone()));
        let tag = JsonValue::Object(JsonObject::from_pairs(
            ["name", "value"].into_iter().filter_map(field),
        ));
        match merged.iter().rposition(|other| name(other) == name(&tag)) {
            Some(place) => merged[place] = tag,
            None => merged.push(tag),
        }
    }
    // TypeScript keeps no empty list on a neuron.
    if merged.is_empty() {
        return Tags::default();
    }
    Tags::from_file(&merged)
}

fn tag_list<'a>(
    object: &'a JsonObject,
    owner: &str,
) -> Result<Option<&'a [JsonValue]>, CreatureLoadError> {
    truthy(object, "tags")
        .map(|tags| {
            tags.as_array()
                .ok_or_else(|| malformed(format!("{owner}: 'tags' must be an array")))
        })
        .transpose()
}

/// What a trace key holds before any training.
#[derive(Clone, Copy)]
enum Untrained {
    Zero,
    /// An infinity, which JSON has only `null` for.
    Infinite,
    /// Nothing, but it keeps its place among the keys.
    Unset,
}

/// A neuron's trace, in the order NEAT-AI's `NeuronState` writes it.
const NEURON_TRACE: [(&str, Untrained); 10] = [
    ("count", Untrained::Zero),
    ("totalBias", Untrained::Zero),
    ("totalAdjustedBias", Untrained::Zero),
    ("batchBias", Untrained::Unset),
    ("hintValue", Untrained::Zero),
    ("maximumActivation", Untrained::Infinite),
    ("minimumActivation", Untrained::Infinite),
    ("totalActivation", Untrained::Zero),
    ("noChange", Untrained::Unset),
    ("totalErrorAbsolute", Untrained::Zero),
];

/// A synapse's trace, in the order NEAT-AI's `SynapseState` writes it.
const SYNAPSE_TRACE: [(&str, Untrained); 9] = [
    ("count", Untrained::Zero),
    ("totalPositiveActivation", Untrained::Zero),
    ("totalNegativeActivation", Untrained::Zero),
    ("countNegativeActivations", Untrained::Zero),
    ("countPositiveActivations", Untrained::Zero),
    ("totalPositiveAdjustedValue", Untrained::Zero),
    ("totalNegativeAdjustedValue", Untrained::Zero),
    ("batchAverageWeight", Untrained::Unset),
    ("used", Untrained::Unset),
];

/// The trace `object` carries, over the state every trace starts from. A key
/// from an older trace that the state no longer has is kept, after the rest.
fn trace(object: &JsonObject, state: &[(&str, Untrained)]) -> Option<JsonObject> {
    let source = object.get("trace")?.as_object()?;
    let known = state.iter().filter_map(|(key, untrained)| {
        let value = source.get(key).cloned().or(match untrained {
            Untrained::Zero => Some(JsonValue::Number(0.0)),
            Untrained::Infinite => Some(JsonValue::Null),
            Untrained::Unset => None,
        });
        Some(((*key).to_owned(), value?))
    });
    let mut trace = JsonObject::from_pairs(known);
    for (key, value) in source.iter() {
        if !matches!(key, "__proto__" | "constructor" | "prototype") {
            trace.insert(key, value.clone());
        }
    }
    Some(trace)
}

struct Loader<'a> {
    json: &'a JsonObject,
    options: LoadOptions<'a>,
    neurons: &'a [JsonValue],
    synapses: &'a [JsonValue],
    /// Synapses beside those of the file, [`NUMBERED`] numbers each.
    numbered: &'a [f64],
    creature: Creature,
    report: LoadReport,
    /// The memetic weight that did not survive reading, for validation to refuse.
    dropped_memetic: Option<ValidationFailure>,
    /// The index of the neuron each name in the file means, observations aside.
    by_uuid: HashMap<String, usize>,
    /// The same for runtime ids, by the bits of the number.
    by_id: HashMap<u64, usize>,
}

impl<'a> Loader<'a> {
    fn new(json: &'a JsonObject, options: LoadOptions<'a>) -> Result<Self, CreatureLoadError> {
        let input = shape_count(json, "input", options.source)?;
        let output = shape_count(json, "output", options.source)?;
        let neurons = list(json, "neurons", "nodes")?;
        let synapses = list(json, "synapses", "connections")?;
        check_creature_uuid(json, options.source)?;
        let forward_only = match present(json, "forwardOnly") {
            None => false,
            Some(JsonValue::Bool(forward_only)) => *forward_only,
            Some(_) => return Err(malformed("a creature's 'forwardOnly' must be a boolean")),
        };
        let version = text_field(json, "semanticVersion", "a creature")?
            .filter(|version| !version.is_empty())
            .unwrap_or_else(|| DEFAULT_SEMANTIC_VERSION.to_owned());
        Ok(Self {
            json,
            options,
            neurons,
            synapses,
            numbered: &[],
            creature: Creature {
                structure: CreatureExport {
                    input,
                    output,
                    neurons: Vec::with_capacity(neurons.len()),
                    synapses: Vec::with_capacity(synapses.len()),
                    semantic_version: Some(version),
                    forward_only,
                    memetic: None,
                },
                neuron_extras: Vec::with_capacity(neurons.len()),
                synapse_extras: Vec::with_capacity(synapses.len()),
                tags: tag_list(json, "a creature")?.map_or_else(Tags::default, Tags::from_file),
                memetic: None,
            },
            report: LoadReport::default(),
            dropped_memetic: None,
            by_uuid: HashMap::with_capacity(neurons.len()),
            by_id: HashMap::with_capacity(neurons.len()),
        })
    }

    fn load(mut self) -> Result<(Creature, LoadReport), CreatureLoadError> {
        self.load_neurons()?;
        self.check_names()?;
        self.load_synapses()?;
        self.load_numbered()?;
        self.merge_duplicates()?;
        if self.report.merged_synapses == 0 {
            self.load_memetic()?;
        }
        self.creature.sort_synapses();
        if self.needs_repair() {
            self.repair()?;
        }
        self.order_neurons()?;
        if self.options.validate {
            self.creature.validate(&ValidateOptions::default())?;
            if let Some(failure) = self.dropped_memetic {
                return Err(failure.into());
            }
        }
        Ok((self.creature, self.report))
    }

    // --- neurons ---------------------------------------------------------

    fn load_neurons(&mut self) -> Result<(), CreatureLoadError> {
        let mut outputs = 0;
        for (index, json) in self.neurons.iter().enumerate() {
            let json = json
                .as_object()
                .ok_or_else(|| malformed(format!("Neuron at index {index} must be an object")))?;
            let neuron_type = json.get("type").and_then(JsonValue::as_str);
            if neuron_type == Some("input") {
                continue;
            }
            let position = self.creature.structure.input + self.creature.structure.neurons.len();
            let uuid = json.get("uuid").and_then(JsonValue::as_str);
            if let Some(uuid) = uuid {
                self.by_uuid.insert(uuid.to_owned(), position);
            }
            let bias = self.bias(index, json)?;
            let (id, uuid) = if neuron_type == Some("output") {
                outputs += 1;
                (-outputs, format!("output-{}", outputs - 1))
            } else {
                let supplied = json.get("id");
                let (id, uuid) = structural_identity(index, uuid, supplied)?;
                if let Some(supplied) = supplied {
                    if let Some(number) = supplied.as_number() {
                        self.by_id.insert(id_key(number), position);
                    }
                    if supplied.as_number() != Some(id as f64) {
                        self.by_uuid.insert(supplied.display_text(), position);
                    }
                }
                (id, uuid)
            };
            self.by_id.insert(id_key(id as f64), position);
            let owner = format!("Neuron at index {index} (uuid={uuid})");
            self.creature.structure.neurons.push(NeuronExport {
                id: Some(id),
                neuron_type: checked_type(json)?,
                bias,
                squash: checked_squash(json, &owner)?,
                tags: None,
                frozen: truthy(json, "frozen").map(|_| true),
                uuid,
            });
            self.creature.neuron_extras.push(Extras {
                tags: tag_list(json, &owner)?.map(neuron_tags).unwrap_or_default(),
                trace: trace(json, &NEURON_TRACE),
            });
        }
        Ok(())
    }

    /// Two neurons with one UUID are refused: nothing outside the process could
    /// tell them apart, so a synapse would land on whichever came last.
    fn check_names(&self) -> Result<(), CreatureLoadError> {
        let structure = &self.creature.structure;
        let mut seen = HashSet::with_capacity(structure.neurons.len());
        for neuron in &structure.neurons {
            if !seen.insert(neuron.uuid.as_str()) {
                return Err(topology(
                    reason::DUPLICATE_UUID,
                    format!("Duplicate neuron UUID {}", neuron.uuid),
                ));
            }
        }
        Ok(())
    }

    fn bias(&mut self, index: usize, json: &JsonObject) -> Result<f64, CreatureLoadError> {
        let Some(bias) = json.get("bias") else {
            return Ok(0.0);
        };
        match bias.as_number().filter(|bias| bias.is_finite()) {
            Some(bias) => Ok(clamp(bias, &mut self.report.clamped_biases)),
            None => Err(topology(
                reason::INVALID_NEURON_BIAS,
                format!(
                    "Neuron at index {index} (uuid={}, type={}): 'bias' must be a finite number, \
                     got {}",
                    present(json, "uuid").map_or("?".to_owned(), JsonValue::display_text),
                    shown(json.get("type")),
                    quoted(Some(bias)),
                ),
            )),
        }
    }

    // --- synapses --------------------------------------------------------

    fn load_synapses(&mut self) -> Result<(), CreatureLoadError> {
        for (index, json) in self.synapses.iter().enumerate() {
            let json = json
                .as_object()
                .ok_or_else(|| malformed(format!("Synapse at index {index} must be an object")))?;
            let from = self.endpoint(index, json, "from", "fromUUID", "fromId")?;
            let to = self.endpoint(index, json, "to", "toUUID", "toId")?;
            if self.creature.structure.forward_only && from >= to {
                if !self.options.strip_recurrent {
                    return Err(self.recurrent(json, from, to));
                }
                self.report.stripped_synapses += 1;
                continue;
            }
            let weight = self.weight(index, json)?;
            let owner = format!("Synapse at index {index}");
            let structure = &mut self.creature.structure;
            let synapse = SynapseExport {
                from_uuid: Creature::wire_uuid(structure, from),
                to_uuid: Creature::wire_uuid(structure, to),
                weight,
                synapse_type: text_field(json, "type", &owner)?,
                frozen: truthy(json, "frozen").map(|_| true),
            };
            structure.synapses.push(synapse);
            self.creature.synapse_extras.push(Extras {
                tags: tag_list(json, &owner)?.map_or_else(Tags::default, Tags::from_file),
                trace: trace(json, &SYNAPSE_TRACE),
            });
        }
        Ok(())
    }

    fn load_numbered(&mut self) -> Result<(), CreatureLoadError> {
        let structure = &mut self.creature.structure;
        let count = structure.input + structure.neurons.len();
        let names: Vec<String> = (0..count)
            .map(|place| Creature::wire_uuid(structure, place))
            .collect();
        for row in self.numbered.chunks(NUMBERED) {
            let (from, to, weight, role) = numbered(row, count)
                .ok_or_else(|| malformed(format!("{row:?} is not a numbered synapse")))?;
            if structure.forward_only && from >= to {
                return Err(topology(
                    reason::INVALID_CONNECTION,
                    format!(
                        "Recurrent synapse {}->{} on a forward-only creature",
                        names[from], names[to]
                    ),
                ));
            }
            check_weight(&names[from], &names[to], weight)?;
            structure.synapses.push(SynapseExport {
                from_uuid: names[from].clone(),
                to_uuid: names[to].clone(),
                weight: clamp(weight, &mut self.report.clamped_weights),
                synapse_type: (role != SynapseType::Standard).then(|| role_name(role).to_owned()),
                frozen: None,
            });
            self.creature.synapse_extras.push(Extras::default());
        }
        Ok(())
    }

    /// The index of the neuron a UUID in the file names.
    fn index_of(&self, uuid: &str) -> Option<usize> {
        self.by_uuid.get(uuid).copied().or_else(|| {
            canonical_input_index(uuid).filter(|index| *index < self.creature.structure.input)
        })
    }

    fn endpoint(
        &self,
        index: usize,
        json: &JsonObject,
        key: &str,
        uuid_key: &str,
        id_key_name: &str,
    ) -> Result<usize, CreatureLoadError> {
        let input = self.creature.structure.input;
        let count = input + self.creature.structure.neurons.len();
        let named = json
            .get(uuid_key)
            .and_then(JsonValue::as_str)
            .and_then(|uuid| self.index_of(uuid))
            .or_else(|| {
                let id = json.get(id_key_name)?.as_number()?;
                let observation = || {
                    (id.fract() == 0.0 && (0.0..input as f64).contains(&id)).then_some(id as usize)
                };
                self.by_id.get(&id_key(id)).copied().or_else(observation)
            });
        if let Some(position) = named {
            return Ok(position);
        }
        let raw = json.get(key);
        if raw.is_none() {
            return Err(self.unresolved(index, json, key));
        }
        raw.and_then(JsonValue::as_number)
            .filter(|at| at.fract() == 0.0 && (0.0..count as f64).contains(at))
            .map(|at| at as usize)
            .ok_or_else(|| {
                topology(
                    reason::INVALID_SYNAPSE_REFERENCE,
                    format!(
                        "Synapse at index {index}: '{key}' must be an integer neuron index in \
                         [0, {count}), got {}",
                        quoted(raw)
                    ),
                )
            })
    }

    fn unresolved(&self, index: usize, json: &JsonObject, key: &str) -> CreatureLoadError {
        CreatureLoadError::UnresolvedEndpoint(if key == "from" {
            let input = self.creature.structure.input;
            let own = |uuid: &&String| canonical_input_index(uuid).is_none_or(|i| i >= input);
            format!(
                "Failed assertion: FROM is undefined: fromId {}, fromUUID {}, index undefined, \
                 synapse[{index}/{}], uuidToIndex size {}",
                shown(json.get("fromId")),
                shown(json.get("fromUUID")),
                self.synapses.len(),
                input + self.by_uuid.keys().filter(own).count(),
            )
        } else {
            format!(
                "Failed assertion: TO is undefined: id {}, index undefined",
                shown(json.get("toId"))
            )
        })
    }

    fn recurrent(&self, json: &JsonObject, from: usize, to: usize) -> CreatureLoadError {
        let label = |uuid, id| shown(present(json, uuid).or_else(|| json.get(id)));
        topology(
            reason::INVALID_CONNECTION,
            format!(
                "🚨 [loadFrom] Recurrent synapse {from}->{to} (fromUUID={}, toUUID={}, depth={}) \
                 on forward-only creature (UUID: hash:{}, source={}). This indicates upstream \
                 corruption (Issue #2514).",
                label("fromUUID", "fromId"),
                label("toUUID", "toId"),
                to as i64 - from as i64,
                self.structural_hash(),
                self.options.source,
            ),
        )
    }

    fn weight(&mut self, index: usize, json: &JsonObject) -> Result<f64, CreatureLoadError> {
        let weight = json.get("weight");
        if let Some(weight) = weight
            .and_then(JsonValue::as_number)
            .filter(|weight| weight.is_finite())
        {
            return Ok(clamp(weight, &mut self.report.clamped_weights));
        }
        let end = |uuid, id| {
            present(json, uuid)
                .or_else(|| present(json, id))
                .map_or("?".to_owned(), JsonValue::display_text)
        };
        Err(topology(
            reason::INVALID_SYNAPSE_WEIGHT,
            format!(
                "Synapse at index {index} (from={} to={}): 'weight' must be a finite number, \
                 got {}",
                end("fromUUID", "fromId"),
                end("toUUID", "toId"),
                quoted(weight)
            ),
        ))
    }

    /// `computeCreatureStructuralHash`: 32-bit FNV-1a over the creature's shape,
    /// so that a corrupt creature with no identity of its own can be followed
    /// through the logs.
    fn structural_hash(&self) -> String {
        let structure = &self.creature.structure;
        let mut parts = vec![
            format!("i{}", structure.input),
            format!("o{}", structure.output),
            format!("fo:{}", u8::from(structure.forward_only)), // codespell:ignore fo
            format!("n{}", self.neurons.len()),
        ];
        for neuron in self.neurons.iter().filter_map(JsonValue::as_object) {
            parts.push(format!(
                "{}:{}",
                present(neuron, "type").map_or("?".to_owned(), JsonValue::display_text),
                neuron.get("uuid").and_then(JsonValue::as_str).unwrap_or("")
            ));
        }
        parts.push(format!("s{}", self.synapses.len()));
        let mut edges: Vec<Vec<u16>> = self
            .synapses
            .iter()
            .filter_map(JsonValue::as_object)
            .map(|synapse| {
                let end = |uuid, id, index| match synapse.get(uuid) {
                    Some(JsonValue::String(uuid)) => uuid.clone(),
                    _ => {
                        let raw = present(synapse, id).or_else(|| present(synapse, index));
                        format!("#{}", raw.map_or("?".to_owned(), JsonValue::display_text))
                    }
                };
                let role = present(synapse, "type").map(JsonValue::display_text);
                format!(
                    "{}->{}:{}",
                    end("fromUUID", "fromId", "from"),
                    end("toUUID", "toId", "to"),
                    role.unwrap_or_default()
                )
                .encode_utf16()
                .collect()
            })
            .collect();
        edges.sort();
        let mut units: Vec<u16> = parts.join("|").encode_utf16().collect();
        for edge in edges {
            units.push(u16::from(b'|'));
            units.extend(edge);
        }
        let hash = units.iter().fold(0x811c_9dc5_u32, |hash, unit| {
            (hash ^ u32::from(*unit)).wrapping_mul(16_777_619)
        });
        format!("{hash:08x}")
    }

    // --- the whole creature ----------------------------------------------

    fn merge_duplicates(&mut self) -> Result<(), CreatureLoadError> {
        let structure = &self.creature.structure;
        let indices: HashMap<&str, u32> = structure
            .neurons
            .iter()
            .zip(structure.input as u32..)
            .map(|(neuron, index)| (neuron.uuid.as_str(), index))
            .collect();
        let index = |uuid: &str| {
            indices
                .get(uuid)
                .copied()
                .or_else(|| canonical_input_index(uuid).map(|index| index as u32))
                .unwrap_or(u32::MAX)
        };
        let rows = &structure.synapses;
        let from: Vec<u32> = rows.iter().map(|s| index(&s.from_uuid)).collect();
        let to: Vec<u32> = rows.iter().map(|s| index(&s.to_uuid)).collect();
        let roles: Vec<u8> = rows
            .iter()
            .map(|s| parse_synapse_type(s.synapse_type.as_deref()) as u8)
            .collect();
        let if_targets: Vec<u32> = structure
            .neurons
            .iter()
            .filter(|neuron| neuron.squash.as_deref() == Some("IF"))
            .map(|neuron| index(&neuron.uuid))
            .collect();
        if !has_duplicate_synapses_indexed(&from, &to, &roles, &if_targets).map_err(malformed)? {
            return Ok(());
        }
        let merge = merge_duplicate_synapses(structure)
            .map_err(|error| refused("mergeDuplicates", &error))?;
        self.report.merged_synapses = merge.merged;
        self.creature
            .replace_synapse_rows(merge.creature.synapses, &merge.source_rows);
        Ok(())
    }

    fn load_memetic(&mut self) -> Result<(), CreatureLoadError> {
        let Some(record) = truthy(self.json, "memetic") else {
            return Ok(());
        };
        let record = record
            .as_object()
            .ok_or_else(|| malformed("a creature's 'memetic' must be an object"))?;
        let structure = &self.creature.structure;
        let input = structure.input;
        let id_at = |position: usize| match position.checked_sub(input) {
            None => position as i64,
            Some(place) => structure.neurons[place]
                .id
                .expect("the loader gave every neuron one"),
        };
        let labels: HashMap<i64, &str> = structure
            .neurons
            .iter()
            .filter_map(|neuron| Some((neuron.id?, neuron.uuid.as_str())))
            .collect();
        let label = |id: i64| match labels.get(&id) {
            Some(uuid) => Some((*uuid).to_owned()),
            None => usize::try_from(id)
                .ok()
                .filter(|index| *index < input)
                .map(crate::creature::input_wire_uuid),
        };
        let wire_ids: HashMap<&str, i64> = structure
            .neurons
            .iter()
            .filter_map(|neuron| Some((neuron.uuid.as_str(), neuron.id?)))
            .collect();
        let end = |uuid: &str| match wire_ids.get(uuid) {
            Some(id) => *id,
            None => canonical_input_index(uuid).map_or(i64::MIN, |index| index as i64),
        };
        let pairs: HashSet<(i64, i64)> = structure
            .synapses
            .iter()
            .map(|synapse| (end(&synapse.from_uuid), end(&synapse.to_uuid)))
            .collect();
        let graph = MemeticGraph {
            resolve: &|uuid| self.index_of(uuid).map(id_at),
            label: &label,
            pairs: &pairs,
        };
        let canonical = canonical_memetic(record, &graph)?;
        self.report.pruned_memetic = canonical.pruned;
        self.creature.memetic = Some(canonical.record);
        self.dropped_memetic = canonical.dropped;
        Ok(())
    }

    fn needs_repair(&self) -> bool {
        let structure = &self.creature.structure;
        let unfed = || {
            let fed: HashSet<&str> = structure
                .synapses
                .iter()
                .map(|s| s.to_uuid.as_str())
                .collect();
            let structural = structure.neurons.len().saturating_sub(structure.output);
            structure.neurons[..structural]
                .iter()
                .any(|n| n.neuron_type == "hidden" && !fed.contains(n.uuid.as_str()))
        };
        structure.forward_only
            && (self.report.merged_synapses > 0
                || self.report.stripped_synapses > 0
                || (self.options.validate && unfed()))
    }

    /// Repair what a merge or a strip leaves: neurons nothing hears or that
    /// hear nothing, and `IF` neurons that lost a role.
    fn repair(&mut self) -> Result<(), CreatureLoadError> {
        let cleaned = cleanup_orphaned_neurons(&self.creature.structure)
            .map_err(|error| refused("cleanupOrphans", &error))?;
        if cleaned.removed > 0 {
            self.creature.clear_memetic();
        }
        self.creature.replace_structure(cleaned.creature);
        self.creature.sort_synapses();
        for uuid in self.broken_ifs() {
            let place = self
                .creature
                .structure
                .neurons
                .iter()
                .position(|neuron| neuron.uuid == uuid)
                .expect("a neuron does not leave while its squash changes");
            self.creature.structure.neurons[place].squash = Some("IDENTITY".to_owned());
            let repair = repair_inward_synapses(&self.creature.structure, &uuid, true)
                .map_err(|error| refused("repairInward", &error))?;
            self.creature
                .replace_synapse_rows(repair.rows.creature.synapses, &repair.rows.source_rows);
            self.creature.clear_memetic();
        }
        Ok(())
    }

    /// The `IF` neurons that do not hear a condition, a positive and a negative.
    fn broken_ifs(&self) -> Vec<String> {
        let structure = &self.creature.structure;
        structure
            .neurons
            .iter()
            .enumerate()
            // An `IF` this early cannot hear three neurons before it, and
            // NEAT-AI leaves it for the validator.
            .filter(|(place, n)| n.squash.as_deref() == Some("IF") && structure.input + place > 2)
            .filter(|(_, neuron)| {
                // By name, not by code: a role this crate does not know feeds
                // no part of an `IF`.
                let roles: Vec<&str> = structure
                    .synapses
                    .iter()
                    .filter(|synapse| synapse.to_uuid == neuron.uuid)
                    .map(|synapse| synapse.synapse_type.as_deref().unwrap_or("positive"))
                    .collect();
                roles.len() < 3
                    || ["condition", "positive", "negative"]
                        .iter()
                        .any(|role| !roles.contains(role))
            })
            .map(|(_, neuron)| neuron.uuid.clone())
            .collect()
    }

    /// Put constants before hidden neurons, where the file mixed them.
    fn order_neurons(&mut self) -> Result<(), CreatureLoadError> {
        let creature = &mut self.creature;
        let neurons = &mut creature.structure.neurons;
        let Some(structural) = neurons.len().checked_sub(creature.structure.output) else {
            return Ok(());
        };
        let kinds = || neurons[..structural].iter().map(|n| n.neuron_type.as_str());
        if !kinds()
            .skip_while(|kind| *kind != "hidden")
            .any(|kind| kind == "constant")
        {
            return Ok(());
        }
        if kinds().any(|kind| kind == "output") {
            return Err(malformed(
                "Computational slice must contain only constant and hidden neurons",
            ));
        }
        let mut rows: Vec<_> = neurons
            .drain(..structural)
            .zip(creature.neuron_extras.drain(..structural))
            .collect();
        rows.sort_by_key(|(neuron, _)| neuron.neuron_type == "hidden");
        let (ordered, extras): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        neurons.splice(..0, ordered);
        creature.neuron_extras.splice(..0, extras);
        creature.sort_synapses();
        Ok(())
    }
}

/// The key of a runtime id: `-0` and `0` are one id.
fn id_key(id: f64) -> u64 {
    (id + 0.0).to_bits()
}

/// How the UUID starts that a neuron from a file older than UUIDs is given.
const PLACEHOLDER_UUID: &str = "legacy-neuron-";

/// Whether a UUID was made up for a neuron from a file older than UUIDs.
///
/// It says where the neuron was in that file, or the id it had there, so two
/// files that have nothing to do with each other can hold the same one.
#[must_use]
pub fn is_placeholder_uuid(uuid: &str) -> bool {
    uuid.starts_with(PLACEHOLDER_UUID)
}

/// The runtime id and the UUID of a hidden or constant neuron.
///
/// Files older than neuron UUIDs get one from the runtime id they carry, or
/// from the neuron's place in the file, so the same file always reads as the
/// same creature. (TypeScript draws the second kind at random.)
fn structural_identity(
    index: usize,
    uuid: Option<&str>,
    supplied: Option<&JsonValue>,
) -> Result<(i64, String), CreatureLoadError> {
    let kept = supplied
        .and_then(JsonValue::as_number)
        .filter(|id| id.fract() == 0.0)
        .map(|id| id as i64)
        .filter(|id| STRUCTURAL_IDS.contains(id));
    let uuid = match (uuid.filter(|uuid| !uuid.is_empty()), kept, supplied) {
        (Some(uuid), _, _) => uuid.to_owned(),
        (None, Some(id), _) => format!("{PLACEHOLDER_UUID}{id}"),
        (None, None, None) => format!("{PLACEHOLDER_UUID}at-{index}"),
        (None, None, Some(_)) => {
            return Err(topology(
                reason::INVALID_STATE,
                "Structural neuron requires a UUID when its supplied ID is unsuitable",
            ));
        }
    };
    let id = kept.or_else(|| derived_neuron_id(&uuid));
    Ok((id.expect("a UUID that is not empty has an id"), uuid))
}

fn checked_type(json: &JsonObject) -> Result<String, CreatureLoadError> {
    match json.get("type").and_then(JsonValue::as_str) {
        Some(known @ ("hidden" | "constant" | "output")) => Ok(known.to_owned()),
        _ => Err(topology(
            reason::INVALID_NEURON_TYPE,
            format!("invalid type: {}", shown(json.get("type"))),
        )),
    }
}

fn checked_squash(json: &JsonObject, owner: &str) -> Result<Option<String>, CreatureLoadError> {
    if json.get("type").and_then(JsonValue::as_str) == Some("constant") {
        return match truthy(json, "squash") {
            None => Ok(None),
            squash => Err(topology(
                reason::INVALID_SQUASH,
                format!("constants should not have a squash was: {}", shown(squash)),
            )),
        };
    }
    match text_field(json, "squash", owner)? {
        Some(squash) if !squash.is_empty() => Ok(Some(squash)),
        _ => Err(topology(
            reason::MISSING_SQUASH,
            format!("Missing squash for {} neuron", shown(json.get("type"))),
        )),
    }
}

/// A core pass that would not take the creature, in the words NEAT-AI wraps it.
fn refused(operation: &str, error: &CleanupError) -> CreatureLoadError {
    let code = match error {
        CleanupError::FrozenTopology(_) => "FROZEN_TOPOLOGY",
        _ => "CLEANUP_REFUSED",
    };
    topology(
        reason::INVALID_STATE,
        format!("Core {operation} refused: {code}: {error}"),
    )
}
