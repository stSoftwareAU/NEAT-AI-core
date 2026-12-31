//! The creature every step of the library works on (NEAT-AI#4452).
//!
//! [`CreatureExport`] is what the arithmetic needs: neurons, synapses and their
//! parameters. A creature on disk holds more: its own tags, tags on its
//! synapses, a training trace, a memetic record in an order the file chose.
//! [`Creature`] is the whole of it. It loads what NEAT-AI's TypeScript loads,
//! writes the bytes TypeScript writes, and hands the arithmetic its
//! [`CreatureExport`] without giving up the rest.
//!
//! ```
//! use neat_core::Creature;
//!
//! let mut creature = Creature::from_json(
//!     r#"{"input":1,"output":1,
//!         "neurons":[{"type":"output","uuid":"output-0","bias":0,"squash":"TANH"}],
//!         "synapses":[{"weight":0.5,"fromUUID":"input-0","toUUID":"output-0"}],
//!         "tags":[{"name":"score","value":"0.9"}]}"#,
//! )?;
//! creature.set_bias("output-0", 0.25)?;
//! assert_eq!(
//!     creature.to_json()?,
//!     concat!(
//!         r#"{"semanticVersion":"4.0.0","neurons":[{"type":"output","uuid":"output-0","#,
//!         r#""bias":0.25,"squash":"TANH"}],"synapses":[{"weight":0.5,"fromUUID":"input-0","#,
//!         r#""toUUID":"output-0"}],"input":1,"output":1,"#,
//!         r#""tags":[{"name":"score","value":"0.9"}]}"#,
//!     )
//! );
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Neurons are named by UUID everywhere: `input-N`, `output-N`, or the UUID a
//! hidden or constant neuron carries. No index and no runtime id leaves here.
//!
//! The creature-level `uuid` is read, checked and then left out, as TypeScript
//! does (NEAT-AI#3843): it is derived from the content, so one that arrived in
//! a file proves nothing.

use std::collections::{HashMap, HashSet};

use crate::compact_tags::deserialize_wire_tags;
use crate::creature::{
    CreatureError, CreatureExport, MemeticExport, NeuronExport, SynapseExport,
    canonical_input_index, compile_creature, input_wire_uuid, is_if_squash, parse_synapse_type,
};
use crate::creature_load::NUMBERED;
use crate::creature_validate::{
    ValidateOptions, ValidationFailure, ValidationStats, creature_validate, reason,
};
use crate::if_graft::canonical_synapse_keys;
use crate::js_json::{JsonObject, JsonValue, write_array, write_number, write_string};
use crate::synapse_type::SynapseType;

/// Tags in the order they were added, each kept as the file wrote it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tags {
    rows: Vec<JsonValue>,
    /// The file wrote a list with nothing in it, so saving does too.
    empty_list: bool,
}

impl Tags {
    /// The tags a file lists, which may be none at all.
    pub(crate) fn from_file(rows: &[JsonValue]) -> Self {
        Self {
            rows: rows.to_vec(),
            empty_list: rows.is_empty(),
        }
    }

    /// Whether there is no tag here.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn write(&self, out: &mut String) {
        if self.empty_list || !self.is_empty() {
            out.push_str(",\"tags\":");
            write_array(&self.rows, out);
        }
    }

    fn place(&self, name: &str) -> Option<usize> {
        self.rows.iter().position(|tag| tag_name(tag) == Some(name))
    }

    /// The value of the first tag called `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.rows[self.place(name)?]
            .as_object()?
            .get("value")?
            .as_str()
    }

    /// Set the tag called `name`, in its existing place or at the end.
    pub fn set(&mut self, name: &str, value: &str) {
        let tag = tag(name, value);
        match self.place(name) {
            Some(place) => self.rows[place] = tag,
            None => self.rows.push(tag),
        }
    }

    /// Add a tag unless there is one of that name with that value.
    pub(crate) fn add(&mut self, name: &str, value: &str) {
        let same = |tag: &JsonValue| {
            let text = |key| tag.as_object()?.get(key)?.as_str();
            text("name") == Some(name) && text("value") == Some(value)
        };
        if !self.rows.iter().any(same) {
            self.rows.push(tag(name, value));
        }
    }

    /// Remove the first tag called `name`, answering whether there was one.
    pub fn remove(&mut self, name: &str) -> bool {
        self.place(name)
            .map(|place| self.rows.remove(place))
            .is_some()
    }

    /// Every tag, as the file wrote it.
    #[must_use]
    pub fn as_slice(&self) -> &[JsonValue] {
        &self.rows
    }

    /// Add each of `others` that is not already here, name and value alike.
    fn union(&mut self, others: &Self) {
        self.empty_list |= others.empty_list;
        for tag in &others.rows {
            if !self.rows.contains(tag) {
                self.rows.push(tag.clone());
            }
        }
    }
}

fn tag(name: &str, value: &str) -> JsonValue {
    JsonValue::Object(JsonObject::from_pairs([
        ("name".to_owned(), JsonValue::String(name.to_owned())),
        ("value".to_owned(), JsonValue::String(value.to_owned())),
    ]))
}

fn tag_name(tag: &JsonValue) -> Option<&str> {
    tag.as_object()?.get("name")?.as_str()
}

/// What a neuron or a synapse carries beyond its parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Extras {
    pub(crate) tags: Tags,
    pub(crate) trace: Option<JsonObject>,
}

/// The `(from, to, role)` identity of a synapse.
type SynapseKey = (String, String, SynapseType);

fn synapse_key(synapse: &SynapseExport) -> SynapseKey {
    (
        synapse.from_uuid.clone(),
        synapse.to_uuid.clone(),
        parse_synapse_type(synapse.synapse_type.as_deref()),
    )
}

/// A whole creature: what is computed with, and everything carried beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Creature {
    /// Neurons, synapses and their parameters. `memetic` and the neurons' own
    /// `tags` stay empty here: this type holds both in full.
    pub(crate) structure: CreatureExport,
    /// One per listed neuron.
    pub(crate) neuron_extras: Vec<Extras>,
    /// One per synapse.
    pub(crate) synapse_extras: Vec<Extras>,
    pub(crate) tags: Tags,
    /// In the canonical wire shape.
    pub(crate) memetic: Option<JsonObject>,
}

impl Creature {
    /// Neurons, synapses and their parameters, for code that only computes.
    ///
    /// It carries no tags and no memetic record. [`Self::export`] does.
    #[must_use]
    pub const fn structure(&self) -> &CreatureExport {
        &self.structure
    }

    /// The creature as the arithmetic's own type, tags and memetic included.
    #[must_use]
    pub fn export(&self) -> CreatureExport {
        let mut export = self.structure.clone();
        for (neuron, extras) in export.neurons.iter_mut().zip(&self.neuron_extras) {
            neuron.id = None;
            if !extras.tags.is_empty() {
                let tags = extras.tags.as_slice().iter().map(JsonValue::to_serde);
                neuron.tags = deserialize_wire_tags(tags.collect::<serde_json::Value>())
                    .expect("any JSON value reads as tags");
            }
        }
        export.memetic = self.typed_memetic();
        export
    }

    /// The memetic record as the validator's own type.
    fn typed_memetic(&self) -> Option<MemeticExport> {
        self.memetic.as_ref().map(|record| {
            serde_json::from_value(serde_json::Value::Object(record.to_serde()))
                .expect("a record in the canonical wire shape has the typed shape")
        })
    }

    /// The outputs that this creature gives for one record of `inputs`.
    ///
    /// It compiles the creature each time. For many records, call [`compile_creature`]
    /// once and [`activate`](crate::CompiledNetwork::activate) the result. That is also
    /// how a creature with feedback remembers earlier records: here it starts afresh.
    ///
    /// # Errors
    /// [`CreatureError::WrongRecordWidth`] when there are more or fewer `inputs` than
    /// the creature has, and what [`compile_creature`] refuses.
    pub fn activate(&self, inputs: &[f32]) -> Result<Vec<f32>, CreatureError> {
        let creature = self.structure();
        if inputs.len() != creature.input {
            return Err(CreatureError::WrongRecordWidth {
                expected: creature.input,
                found: inputs.len(),
            });
        }
        Ok(compile_creature(creature)?.activate(inputs, creature.output))
    }

    /// Check every rule [`creature_validate`] checks.
    ///
    /// # Errors
    /// The first rule the creature breaks.
    pub fn validate(
        &self,
        options: &ValidateOptions,
    ) -> Result<ValidationStats, ValidationFailure> {
        if self.memetic.is_none() {
            return creature_validate(&self.structure, options);
        }
        let mut creature = self.structure.clone();
        creature.memetic = self.typed_memetic();
        creature_validate(&creature, options)
    }

    /// The creature's own tags.
    #[must_use]
    pub const fn tags(&self) -> &Tags {
        &self.tags
    }

    /// The creature's own tags, to change.
    pub const fn tags_mut(&mut self) -> &mut Tags {
        &mut self.tags
    }

    /// The memetic record, in the canonical wire shape.
    #[must_use]
    pub const fn memetic(&self) -> Option<&JsonObject> {
        self.memetic.as_ref()
    }

    /// Take `record`, in the shape that [`Self::memetic`] gives, as what this
    /// creature remembers. What names nothing here is left out.
    ///
    /// # Errors
    /// [`reason::MEMETIC`] when the record is not of that shape. The creature is then
    /// unchanged.
    pub fn set_memetic(&mut self, record: JsonObject) -> Result<(), ValidationFailure> {
        serde_json::from_value::<MemeticExport>(serde_json::Value::Object(record.to_serde()))
            .map_err(|error| ValidationFailure::validation(reason::MEMETIC, error.to_string()))?;
        self.memetic = Some(record);
        self.prune_memetic();
        Ok(())
    }

    /// Drop the memetic record.
    pub fn clear_memetic(&mut self) {
        self.memetic = None;
    }

    /// The tags of the neuron called `uuid`. `None` when the creature lists no
    /// such neuron.
    #[must_use]
    pub fn neuron_tags(&self, uuid: &str) -> Option<&Tags> {
        Some(&self.neuron_extras[self.neuron_place(uuid)?].tags)
    }

    /// The tags of the neuron called `uuid`, to change. `None` when the creature
    /// lists no such neuron.
    pub fn neuron_tags_mut(&mut self, uuid: &str) -> Option<&mut Tags> {
        let place = self.neuron_place(uuid)?;
        Some(&mut self.neuron_extras[place].tags)
    }

    /// The training trace of the neuron called `uuid`.
    #[must_use]
    pub fn neuron_trace(&self, uuid: &str) -> Option<&JsonObject> {
        self.neuron_extras[self.neuron_place(uuid)?].trace.as_ref()
    }

    /// The tags of one synapse. `None` when there is no such synapse.
    #[must_use]
    pub fn synapse_tags(&self, from: &str, to: &str, role: SynapseType) -> Option<&Tags> {
        let place = self.synapse_place(from, to, role)?;
        Some(&self.synapse_extras[place].tags)
    }

    /// The tags of one synapse, to change. `None` when there is no such synapse.
    pub fn synapse_tags_mut(
        &mut self,
        from: &str,
        to: &str,
        role: SynapseType,
    ) -> Option<&mut Tags> {
        let place = self.synapse_place(from, to, role)?;
        Some(&mut self.synapse_extras[place].tags)
    }

    /// The training trace of one synapse.
    #[must_use]
    pub fn synapse_trace(&self, from: &str, to: &str, role: SynapseType) -> Option<&JsonObject> {
        let place = self.synapse_place(from, to, role)?;
        self.synapse_extras[place].trace.as_ref()
    }

    fn neuron_place(&self, uuid: &str) -> Option<usize> {
        self.structure.neurons.iter().position(|n| n.uuid == uuid)
    }

    fn synapse_place(&self, from: &str, to: &str, role: SynapseType) -> Option<usize> {
        self.structure.synapses.iter().position(|synapse| {
            synapse.from_uuid == from
                && synapse.to_uuid == to
                && parse_synapse_type(synapse.synapse_type.as_deref()) == role
        })
    }

    fn existing_synapse(
        &self,
        from: &str,
        to: &str,
        role: SynapseType,
    ) -> Result<usize, ValidationFailure> {
        self.synapse_place(from, to, role).ok_or_else(|| {
            ValidationFailure::topology(
                reason::INVALID_CONNECTION,
                format!(
                    "The creature has no '{}' synapse {from}->{to}",
                    role_name(role)
                ),
            )
        })
    }

    /// Whether a neuron, input or not, is called `uuid`.
    pub(crate) fn has_neuron(&self, uuid: &str) -> bool {
        self.neuron_index(uuid).is_ok()
    }

    /// The index of the neuron called `uuid`, inputs first.
    fn neuron_index(&self, uuid: &str) -> Result<usize, ValidationFailure> {
        let input = self.structure.input;
        self.neuron_place(uuid)
            .map(|place| input + place)
            .or_else(|| canonical_input_index(uuid).filter(|index| *index < input))
            .ok_or_else(|| missing_neuron(uuid))
    }
}

fn missing_neuron(uuid: &str) -> ValidationFailure {
    ValidationFailure::topology(
        reason::MISSING_NEURON,
        format!("The creature has no neuron '{uuid}'"),
    )
}

/// Changing a creature. Every change leaves the rest of it as it was.
impl Creature {
    /// Set the bias of the neuron called `uuid`.
    ///
    /// # Errors
    /// The creature lists no such neuron, or `bias` is not finite.
    pub fn set_bias(&mut self, uuid: &str, bias: f64) -> Result<(), ValidationFailure> {
        let place = self
            .neuron_place(uuid)
            .ok_or_else(|| missing_neuron(uuid))?;
        if !bias.is_finite() {
            return Err(ValidationFailure::topology(
                reason::INVALID_NEURON_BIAS,
                format!("Neuron '{uuid}': 'bias' must be a finite number, got {bias}"),
            ));
        }
        self.structure.neurons[place].bias = bias;
        Ok(())
    }

    /// Set the weight of one synapse.
    ///
    /// # Errors
    /// The creature has no such synapse, or `weight` is not finite.
    pub fn set_weight(
        &mut self,
        from: &str,
        to: &str,
        role: SynapseType,
        weight: f64,
    ) -> Result<(), ValidationFailure> {
        check_weight(from, to, weight)?;
        let place = self.existing_synapse(from, to, role)?;
        self.structure.synapses[place].weight = weight;
        Ok(())
    }

    /// Freeze or unfreeze the neuron called `uuid`.
    ///
    /// The mark is for the operators that choose what to change: mutation,
    /// crossover and training pass a frozen neuron by (NEAT-AI#4260). A caller
    /// that names the neuron itself, as [`Self::set_bias`] has it do, is obeyed.
    ///
    /// # Errors
    /// The creature lists no such neuron.
    pub fn set_neuron_frozen(&mut self, uuid: &str, frozen: bool) -> Result<(), ValidationFailure> {
        let place = self
            .neuron_place(uuid)
            .ok_or_else(|| missing_neuron(uuid))?;
        self.structure.neurons[place].frozen = frozen.then_some(true);
        Ok(())
    }

    /// Freeze or unfreeze one synapse, as [`Self::set_neuron_frozen`] does a
    /// neuron.
    ///
    /// # Errors
    /// The creature has no such synapse.
    pub fn set_synapse_frozen(
        &mut self,
        from: &str,
        to: &str,
        role: SynapseType,
        frozen: bool,
    ) -> Result<(), ValidationFailure> {
        let place = self.existing_synapse(from, to, role)?;
        self.structure.synapses[place].frozen = frozen.then_some(true);
        Ok(())
    }

    /// Add a synapse, in its canonical place.
    ///
    /// # Errors
    /// - either neuron is missing, or `weight` is not finite;
    /// - a forward-only creature would run backwards;
    /// - the target already hears the source, and is not an `IF` that would
    ///   hear it again in another role.
    pub fn connect(
        &mut self,
        from: &str,
        to: &str,
        role: SynapseType,
        weight: f64,
    ) -> Result<(), ValidationFailure> {
        let refuse = |message| ValidationFailure::topology(reason::INVALID_CONNECTION, message);
        check_weight(from, to, weight)?;
        let (from_index, to_index) = (self.neuron_index(from)?, self.neuron_index(to)?);
        if to_index < self.structure.input {
            return Err(refuse(format!("Input neuron '{to}' takes no synapse")));
        }
        let target = &self.structure.neurons[to_index - self.structure.input];
        if target.neuron_type == "constant" {
            return Err(refuse(format!("Constant neuron '{to}' takes no synapse")));
        }
        if self.structure.forward_only && from_index >= to_index {
            let kind = if from_index == to_index {
                "self-connection"
            } else {
                "backward connection"
            };
            return Err(refuse(format!(
                "Forward-only topology forbids {kind} {from}->{to}"
            )));
        }
        let hears_roles = is_if_squash(target.squash.as_deref());
        let taken = self.structure.synapses.iter().any(|synapse| {
            synapse.from_uuid == from
                && synapse.to_uuid == to
                && (!hears_roles || parse_synapse_type(synapse.synapse_type.as_deref()) == role)
        });
        if taken {
            return Err(refuse(format!(
                "The creature already has a synapse {from}->{to}"
            )));
        }
        self.structure.synapses.push(SynapseExport {
            from_uuid: from.to_owned(),
            to_uuid: to.to_owned(),
            weight,
            synapse_type: (role != SynapseType::Standard).then(|| role_name(role).to_owned()),
            frozen: None,
        });
        self.synapse_extras.push(Extras::default());
        self.sort_synapses();
        Ok(())
    }

    /// List a new neuron at `place`, before it is connected to anything.
    pub(crate) fn insert_neuron(&mut self, place: usize, neuron: NeuronExport) {
        self.structure.neurons.insert(place, neuron);
        self.neuron_extras.insert(place, Extras::default());
    }

    /// Give neurons the UUIDs that `renames` has for theirs, wherever they are named
    /// but in the memetic record, which the caller has dropped.
    pub(crate) fn rename_neurons(&mut self, renames: &HashMap<&str, &str>) {
        let rename = |uuid: &mut String| {
            let new = renames.get(uuid.as_str());
            new.map(|new| (*new).clone_into(uuid)).is_some()
        };
        for neuron in &mut self.structure.neurons {
            if rename(&mut neuron.uuid) {
                // The id was made from the old UUID.
                neuron.id = None;
            }
        }
        for synapse in &mut self.structure.synapses {
            rename(&mut synapse.from_uuid);
            rename(&mut synapse.to_uuid);
        }
    }

    /// Set the squash of the neuron at `place`, whose connections already suit it
    /// or are about to.
    pub(crate) fn set_squash(&mut self, place: usize, squash: &str) {
        self.structure.neurons[place].squash = Some(squash.to_owned());
    }

    /// Remove one synapse and what the memetic record says of it, answering
    /// whether there was one.
    pub fn disconnect(&mut self, from: &str, to: &str, role: SynapseType) -> bool {
        let Some(place) = self.synapse_place(from, to, role) else {
            return false;
        };
        self.structure.synapses.remove(place);
        self.synapse_extras.remove(place);
        self.prune_memetic();
        true
    }

    /// Take the result of an operation that works on [`CreatureExport`] —
    /// a prune, a compaction, a graft — and keep everything else.
    ///
    /// Tags and traces follow the neuron's UUID and the synapse's endpoints and
    /// role, so they are lost only with the structure that carried them. The
    /// memetic record keeps only what still names something here.
    pub fn replace_structure(&mut self, structure: CreatureExport) {
        let mut neurons: HashMap<String, Extras> = self
            .structure
            .neurons
            .drain(..)
            .map(|neuron| neuron.uuid)
            .zip(self.neuron_extras.drain(..))
            .collect();
        let mut synapses: HashMap<SynapseKey, Extras> = self
            .structure
            .synapses
            .iter()
            .map(synapse_key)
            .zip(self.synapse_extras.drain(..))
            .collect();
        self.structure = structure;
        self.structure.memetic = None;
        for neuron in &mut self.structure.neurons {
            neuron.tags = None;
            let extras = neurons.remove(&neuron.uuid).unwrap_or_default();
            self.neuron_extras.push(extras);
        }
        for synapse in &self.structure.synapses {
            let extras = synapses.remove(&synapse_key(synapse)).unwrap_or_default();
            self.synapse_extras.push(extras);
        }
        self.prune_memetic();
    }

    /// Take merged synapse rows, giving each the tags and traces of the rows it
    /// came from. `source_rows` holds their places before the merge.
    pub(crate) fn replace_synapse_rows(
        &mut self,
        synapses: Vec<SynapseExport>,
        source_rows: &[Vec<usize>],
    ) {
        let roles: Vec<SynapseType> = self
            .structure
            .synapses
            .iter()
            .map(|synapse| parse_synapse_type(synapse.synapse_type.as_deref()))
            .collect();
        let extras = synapses.iter().zip(source_rows).map(|(synapse, rows)| {
            let role = parse_synapse_type(synapse.synapse_type.as_deref());
            let mut merged = Extras::default();
            for &row in rows {
                let source = &self.synapse_extras[row];
                if row == rows[0] {
                    merged.tags = source.tags.clone();
                } else {
                    merged.tags.union(&source.tags);
                }
                if let Some(trace) = source.trace.as_ref().filter(|_| roles[row] == role) {
                    merged.trace = Some(trace.clone());
                }
            }
            merged
        });
        self.synapse_extras = extras.collect();
        self.structure.synapses = synapses;
    }

    /// Put the synapses, and what each carries, in canonical order.
    pub(crate) fn sort_synapses(&mut self) {
        let keys = canonical_synapse_keys(&self.structure);
        if keys.is_sorted() {
            return;
        }
        let synapses = self.structure.synapses.drain(..);
        let mut rows: Vec<_> = keys
            .into_iter()
            .zip(synapses.zip(self.synapse_extras.drain(..)))
            .collect();
        rows.sort_by_key(|(key, _)| *key);
        let (synapses, extras) = rows.into_iter().map(|(_, row)| row).unzip();
        self.structure.synapses = synapses;
        self.synapse_extras = extras;
    }

    /// Drop what the memetic record says of structure that is gone, at every
    /// depth of its ancestry.
    pub(crate) fn prune_memetic(&mut self) {
        let Some(record) = &mut self.memetic else {
            return;
        };
        let input = self.structure.input;
        let neurons: HashSet<&str> = self
            .structure
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect();
        let synapses: HashSet<(&str, &str)> = self
            .structure
            .synapses
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
            .collect();
        let live = |uuid: &str| {
            neurons.contains(uuid) || canonical_input_index(uuid).is_some_and(|i| i < input)
        };
        let live_row = |row: &JsonValue| {
            let end = |key| row.as_object()?.get(key)?.as_str();
            end("fromUUID")
                .zip(end("toUUID"))
                .is_some_and(|pair| synapses.contains(&pair))
        };
        prune_wire_snapshot(record, &live, &live_row);
    }
}

fn prune_wire_snapshot(
    snapshot: &mut JsonObject,
    live: &impl Fn(&str) -> bool,
    live_row: &impl Fn(&JsonValue) -> bool,
) {
    if let Some(JsonValue::Object(biases)) = snapshot.get_mut("biases") {
        biases.retain(|uuid, _| live(uuid));
    }
    if let Some(JsonValue::Array(rows)) = snapshot.get_mut("weights") {
        rows.retain(live_row);
    }
    if let Some(JsonValue::Array(ancestors)) = snapshot.get_mut("ancestry") {
        for ancestor in ancestors {
            if let JsonValue::Object(ancestor) = ancestor {
                prune_wire_snapshot(ancestor, live, live_row);
            }
        }
    }
}

pub(crate) fn check_weight(from: &str, to: &str, weight: f64) -> Result<(), ValidationFailure> {
    if weight.is_finite() {
        return Ok(());
    }
    Err(ValidationFailure::topology(
        reason::INVALID_SYNAPSE_WEIGHT,
        format!("Synapse {from}->{to}: 'weight' must be a finite number, got {weight}"),
    ))
}

pub(crate) const fn role_name(role: SynapseType) -> &'static str {
    match role {
        SynapseType::Standard => "standard",
        SynapseType::Condition => "condition",
        SynapseType::Negative => "negative",
        SynapseType::Positive => "positive",
    }
}

/// Saving a creature.
impl Creature {
    /// The creature as NEAT-AI's `exportJSON()` writes it, byte for byte.
    ///
    /// The training trace stays behind; [`Self::to_trace_json`] writes it too.
    ///
    /// # Errors
    /// A forward-only creature holds a synapse that runs backwards.
    pub fn to_json(&self) -> Result<String, ValidationFailure> {
        self.write(false)
    }

    /// The creature as NEAT-AI's `traceJSON()` writes it: [`Self::to_json`],
    /// and the trace of each neuron and synapse that recorded anything.
    ///
    /// # Errors
    /// As [`Self::to_json`].
    pub fn to_trace_json(&self) -> Result<String, ValidationFailure> {
        self.write(true)
    }

    fn write(&self, with_trace: bool) -> Result<String, ValidationFailure> {
        self.refuse_backward_synapse()?;
        let structure = &self.structure;
        let mut out = String::from("{");
        if let Some(version) = &structure.semantic_version {
            out.push_str("\"semanticVersion\":");
            write_string(version, &mut out);
            out.push(',');
        }
        if structure.forward_only {
            out.push_str("\"forwardOnly\":true,");
        }
        out.push_str("\"neurons\":[");
        for (index, (neuron, extras)) in structure
            .neurons
            .iter()
            .zip(&self.neuron_extras)
            .enumerate()
        {
            if index > 0 {
                out.push(',');
            }
            write_neuron(neuron, &mut out);
            let traced = with_trace && neuron.neuron_type != "constant";
            write_extras(extras, neuron.is_frozen(), traced, &mut out);
        }
        out.push_str("],\"synapses\":[");
        for (index, (synapse, extras)) in structure
            .synapses
            .iter()
            .zip(&self.synapse_extras)
            .enumerate()
        {
            if index > 0 {
                out.push(',');
            }
            write_synapse(synapse, &mut out);
            write_extras(extras, synapse.is_frozen(), with_trace, &mut out);
        }
        out.push_str(&format!(
            "],\"input\":{},\"output\":{}",
            structure.input, structure.output
        ));
        self.tags.write(&mut out);
        if let Some(memetic) = &self.memetic {
            out.push_str(",\"memetic\":");
            memetic.write(&mut out);
        }
        out.push('}');
        Ok(out)
    }

    /// [`Self::to_json`] without the synapses that are neither frozen nor
    /// tagged, and those as [`Self::load_numbered`] reads them. For a creature of
    /// many synapses this is several times as fast.
    pub(crate) fn into_numbered_json(mut self) -> Result<(String, Vec<f64>), ValidationFailure> {
        self.refuse_backward_synapse()?;
        let keys = canonical_synapse_keys(&self.structure);
        let mut numbered = Vec::with_capacity(keys.len() * NUMBERED);
        let mut plain = Vec::with_capacity(keys.len());
        let rows = self.structure.synapses.iter().zip(&self.synapse_extras);
        for ((from, to, role), (synapse, extras)) in keys.into_iter().zip(rows) {
            let is_plain = !synapse.is_frozen() && extras.tags == Tags::default();
            if is_plain {
                numbered.extend([from as f64, to as f64, synapse.weight, f64::from(role)]);
            }
            plain.push(is_plain);
        }
        let mut is_plain = plain.iter();
        self.synapse_extras
            .retain(|_| !is_plain.next().expect("one for each"));
        let mut is_plain = plain.iter();
        self.structure
            .synapses
            .retain(|_| !is_plain.next().expect("one for each"));
        Ok((self.to_json()?, numbered))
    }

    fn refuse_backward_synapse(&self) -> Result<(), ValidationFailure> {
        if !self.structure.forward_only {
            return Ok(());
        }
        let keys = canonical_synapse_keys(&self.structure);
        match keys.iter().position(|(from, to, _)| from >= to) {
            None => Ok(()),
            Some(index) => {
                let SynapseExport {
                    from_uuid, to_uuid, ..
                } = &self.structure.synapses[index];
                Err(ValidationFailure::topology(
                    reason::INVALID_CONNECTION,
                    format!(
                        "Forward-only creature has recurrent synapse at index {index}: \
                         {from_uuid}->{to_uuid}"
                    ),
                ))
            }
        }
    }

    /// The wire UUID of the neuron at `index`, inputs first.
    pub(crate) fn wire_uuid(structure: &CreatureExport, index: usize) -> String {
        match index.checked_sub(structure.input) {
            None => input_wire_uuid(index),
            Some(place) => structure.neurons[place].uuid.clone(),
        }
    }
}

fn write_neuron(neuron: &NeuronExport, out: &mut String) {
    out.push_str("{\"type\":");
    write_string(&neuron.neuron_type, out);
    out.push_str(",\"uuid\":");
    write_string(&neuron.uuid, out);
    out.push_str(",\"bias\":");
    write_number(neuron.bias, out);
    if let Some(squash) = &neuron.squash {
        out.push_str(",\"squash\":");
        write_string(squash, out);
    }
}

fn write_synapse(synapse: &SynapseExport, out: &mut String) {
    out.push_str("{\"weight\":");
    write_number(synapse.weight, out);
    out.push_str(",\"fromUUID\":");
    write_string(&synapse.from_uuid, out);
    out.push_str(",\"toUUID\":");
    write_string(&synapse.to_uuid, out);
    if let Some(role) = &synapse.synapse_type {
        out.push_str(",\"type\":");
        write_string(role, out);
    }
}

/// The keys a neuron and a synapse end with alike, and the closing brace.
fn write_extras(extras: &Extras, frozen: bool, with_trace: bool, out: &mut String) {
    if frozen {
        out.push_str(",\"frozen\":true");
    }
    extras.tags.write(out);
    let trace = extras
        .trace
        .as_ref()
        .filter(|trace| with_trace && trace.get("count").is_some_and(JsonValue::is_truthy));
    if let Some(trace) = trace {
        out.push_str(",\"trace\":");
        trace.write(out);
    }
    out.push('}');
}
