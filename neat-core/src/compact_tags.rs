//! Tag metadata carried alongside compaction.
//!
//! Compaction still carries tag metadata in this sidecar: rewrite owners update
//! it at the same point they create or redirect edges, so merges and redirects
//! keep their tags and consumers never reconstruct a rewrite to recover them.
//! Outside compaction, `NeuronExport::tags` round-trips neuron tags (Issue #997).
use crate::creature::{CreatureExport, NeuronExport, SynapseExport};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// One descriptive tag. Equal name/value pairs merge once, in encounter order.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct CompactTag {
    /// Tag name.
    pub name: String,
    /// Tag value.
    pub value: String,
}

/// Read neuron tags from the wire with the tolerant rule the family sidecars
/// applied (Issue #997); this is the one owner of that rule.
///
/// `tags` must be a JSON array, otherwise it is treated as absent. Each entry
/// that is an object with a string `name` becomes a tag: a string `value` is
/// kept as is, any other JSON `value` becomes its compact JSON text and a
/// missing `value` is `""`. Other entries are dropped. [`CompactTag`]'s own
/// derived `Deserialize` stays strict, which [`parse_request_tags`] relies on
/// to refuse invalid tag shapes in compaction requests.
pub(crate) fn deserialize_wire_tags<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<Vec<CompactTag>>, D::Error> {
    let serde_json::Value::Array(entries) = serde_json::Value::deserialize(d)? else {
        return Ok(None);
    };
    Ok(Some(
        entries
            .into_iter()
            .filter_map(|entry| {
                let object = entry.as_object()?;
                let name = object.get("name")?.as_str()?.to_owned();
                let value = match object.get("value") {
                    None => String::new(),
                    Some(serde_json::Value::String(text)) => text.clone(),
                    Some(other) => other.to_string(),
                };
                Some(CompactTag { name, value })
            })
            .collect(),
    ))
}

/// Exact wire identity of a tagged synapse.
pub type TaggedSynapseKey = (String, String, Option<String>);

/// Metadata for a creature, independent of its numerical representation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionTags {
    /// Tags indexed by stable neuron UUID.
    pub neurons: HashMap<String, Vec<CompactTag>>,
    /// Tags indexed by source UUID, target UUID and role.
    pub synapses: HashMap<TaggedSynapseKey, Vec<CompactTag>>,
    /// Neurons excluded by the existing frozen eligibility contract.
    pub frozen_neurons: HashSet<String>,
    /// Synapses excluded by the existing frozen eligibility contract.
    pub frozen_synapses: HashSet<TaggedSynapseKey>,
}

impl CompactionTags {
    /// The wire identity used for synapse metadata.
    pub fn synapse_key(edge: &SynapseExport) -> TaggedSynapseKey {
        (
            edge.from_uuid.clone(),
            edge.to_uuid.clone(),
            edge.synapse_type.clone(),
        )
    }

    /// Whether the edge is frozen under its exact wire identity.
    pub fn synapse_frozen(&self, edge: &SynapseExport) -> bool {
        !self.frozen_synapses.is_empty() && self.frozen_synapses.contains(&Self::synapse_key(edge))
    }

    /// Add every `frozen: true` neuron and synapse of `creature` to the frozen
    /// sets, so struct marks and caller tags form one contract (Issue #964).
    pub fn absorb_frozen_marks(&mut self, creature: &CreatureExport) {
        for neuron in creature.neurons.iter().filter(|n| n.is_frozen()) {
            self.frozen_neurons.insert(neuron.uuid.clone());
        }
        for synapse in creature.synapses.iter().filter(|s| s.is_frozen()) {
            self.frozen_synapses.insert(Self::synapse_key(synapse));
        }
    }

    /// Whether `synapse` is frozen, or touches a frozen neuron, under either
    /// its own struct mark or these tags (Issue #964).
    pub(crate) fn synapse_touches_frozen(&self, synapse: &SynapseExport) -> bool {
        synapse.is_frozen()
            || self.synapse_frozen(synapse)
            || self.frozen_neurons.contains(&synapse.from_uuid)
            || self.frozen_neurons.contains(&synapse.to_uuid)
    }

    /// Whether a rewrite of `centre` and the `edges` it removes or redirects
    /// would touch frozen structure: the neuron itself, one of those edges, or
    /// a neighbour at their far end (Issue #964). Single-candidate rules skip
    /// such a candidate and move on to the next, so one frozen neighbourhood
    /// does not hold back every other rewrite of the same rule.
    pub(crate) fn neighbourhood_frozen<'a>(
        &self,
        centre: &NeuronExport,
        edges: impl IntoIterator<Item = &'a SynapseExport>,
    ) -> bool {
        centre.is_frozen()
            || self.frozen_neurons.contains(&centre.uuid)
            || edges
                .into_iter()
                .any(|edge| self.synapse_touches_frozen(edge))
    }

    /// Write `frozen: Some(true)` onto every neuron and synapse in the frozen
    /// sets that is not already so marked. Other rows are never touched: an
    /// absent mark stays absent and an explicit `false` stays `false`.
    pub fn apply_frozen_marks(&self, creature: &mut CreatureExport) {
        if !self.frozen_neurons.is_empty() {
            for neuron in &mut creature.neurons {
                if !neuron.is_frozen() && self.frozen_neurons.contains(&neuron.uuid) {
                    neuron.frozen = Some(true);
                }
            }
        }
        if !self.frozen_synapses.is_empty() {
            for synapse in &mut creature.synapses {
                if !synapse.is_frozen() && self.synapse_frozen(synapse) {
                    synapse.frozen = Some(true);
                }
            }
        }
    }

    /// Discard metadata for structure no longer present in the result.
    pub fn retain_for(&mut self, creature: &CreatureExport) {
        if self.neurons.is_empty()
            && self.synapses.is_empty()
            && self.frozen_neurons.is_empty()
            && self.frozen_synapses.is_empty()
        {
            return;
        }
        let neurons: HashSet<&str> = creature.neurons.iter().map(|n| n.uuid.as_str()).collect();
        self.neurons
            .retain(|uuid, _| neurons.contains(uuid.as_str()));
        let synapses: HashSet<_> = creature.synapses.iter().map(Self::synapse_key).collect();
        self.synapses.retain(|key, _| synapses.contains(key));
        self.frozen_synapses.retain(|key| synapses.contains(key));
        self.frozen_neurons
            .retain(|uuid| neurons.contains(uuid.as_str()));
    }

    /// Merge source-edge tags onto a newly created or existing target edge.
    pub fn merge_synapses(&mut self, target: &SynapseExport, sources: &[&SynapseExport]) {
        if self.synapses.is_empty() {
            return;
        }
        let mut tags = self
            .synapses
            .get(&Self::synapse_key(target))
            .cloned()
            .unwrap_or_default();
        for source in sources {
            if let Some(source_tags) = self.synapses.get(&Self::synapse_key(source)) {
                merge(&mut tags, source_tags);
            }
        }
        if !tags.is_empty() {
            self.synapses.insert(Self::synapse_key(target), tags);
        }
    }

    /// Carry metadata when an existing edge's unreadable role is stripped.
    /// Unlike a newly constructed bypass, this is still the original edge.
    pub(crate) fn normalise_synapse_role(&mut self, old: &SynapseExport, new: &SynapseExport) {
        self.merge_synapses(new, &[old]);
        if self.synapse_frozen(old) {
            self.frozen_synapses.insert(Self::synapse_key(new));
        }
    }

    /// Transfer tags with an edge whose target has changed.
    pub fn redirect_synapse(&mut self, old: &SynapseExport, new: &SynapseExport) {
        if self.frozen_synapses.contains(&Self::synapse_key(old)) {
            self.frozen_synapses.insert(Self::synapse_key(new));
        }
        if let Some(tags) = self.synapses.get(&Self::synapse_key(old)).cloned() {
            self.synapses.insert(Self::synapse_key(new), tags);
        }
    }

    /// Merge a removed bridge's tags onto the surviving bridge.
    pub fn merge_neurons(&mut self, kept: &str, removed: &str) {
        if let Some(tags) = self.neurons.get(removed).cloned() {
            merge(self.neurons.entry(kept.to_string()).or_default(), &tags);
        }
    }
}

pub(crate) fn merge(into: &mut Vec<CompactTag>, tags: &[CompactTag]) {
    let mut seen = HashSet::new();
    into.retain(|tag| seen.insert((tag.name.clone(), tag.value.clone())));
    for tag in tags {
        if seen.insert((tag.name.clone(), tag.value.clone())) {
            into.push(tag.clone());
        }
    }
}

/// Read standard neuron and synapse tags from a compaction JSON request.
///
/// Numeric/topological validation belongs to the compaction request parser.
/// This parallel typed view reads only the metadata, without materialising a
/// second complete JSON value tree. Invalid tag shapes are refused explicitly.
pub fn parse_request_tags(request: &str) -> Result<CompactionTags, serde_json::Error> {
    #[derive(Deserialize)]
    struct Request {
        creature: MetadataCreature,
    }
    #[derive(Deserialize)]
    struct MetadataCreature {
        neurons: Vec<MetadataNeuron>,
        synapses: Vec<MetadataSynapse>,
    }
    #[derive(Deserialize)]
    struct MetadataNeuron {
        uuid: String,
        #[serde(default)]
        tags: Option<Vec<CompactTag>>,
        #[serde(default)]
        frozen: bool,
    }
    #[derive(Deserialize)]
    struct MetadataSynapse {
        #[serde(rename = "fromUUID")]
        from_uuid: String,
        #[serde(rename = "toUUID")]
        to_uuid: String,
        #[serde(rename = "type", default)]
        role: Option<String>,
        #[serde(default)]
        tags: Option<Vec<CompactTag>>,
        #[serde(default)]
        frozen: bool,
    }
    let request: Request = serde_json::from_str(request)?;
    let mut tags = CompactionTags::default();
    for neuron in request.creature.neurons {
        if neuron.frozen {
            tags.frozen_neurons.insert(neuron.uuid.clone());
        }
        if let Some(values) = neuron.tags {
            tags.neurons.insert(neuron.uuid, values);
        }
    }
    for synapse in request.creature.synapses {
        if synapse.frozen {
            tags.frozen_synapses.insert((
                synapse.from_uuid.clone(),
                synapse.to_uuid.clone(),
                synapse.role.clone(),
            ));
        }
        if let Some(values) = synapse.tags {
            merge(
                tags.synapses
                    .entry((synapse.from_uuid, synapse.to_uuid, synapse.role))
                    .or_default(),
                &values,
            );
        }
    }
    Ok(tags)
}

/// Serialise the numerical result and its standard tag metadata together.
///
/// Keys are matched by stable wire identities, including the synapse role.
/// The sidecar is authoritative for neuron tags: a neuron it has no entry for
/// is written without `tags`, whatever `NeuronExport::tags` holds, so the
/// compaction output does not depend on that field (Issue #997).
/// No structural rewrite or inference takes place during serialisation.
pub fn creature_value(
    creature: &CreatureExport,
    tags: &CompactionTags,
) -> Result<serde_json::Value, serde_json::Error> {
    let mut value = serde_json::to_value(creature)?;
    if let Some(neurons) = value
        .get_mut("neurons")
        .and_then(serde_json::Value::as_array_mut)
    {
        for (neuron, wire) in creature.neurons.iter().zip(neurons) {
            if tags.frozen_neurons.contains(&neuron.uuid) {
                wire["frozen"] = true.into();
            }
            if let Some(values) = tags.neurons.get(&neuron.uuid) {
                wire["tags"] = serde_json::to_value(values)?;
            } else if let Some(object) = wire.as_object_mut() {
                object.remove("tags");
            }
        }
    }
    if let Some(synapses) = value
        .get_mut("synapses")
        .and_then(serde_json::Value::as_array_mut)
    {
        for (synapse, wire) in creature.synapses.iter().zip(synapses) {
            if tags.synapse_frozen(synapse) {
                wire["frozen"] = true.into();
            }
            if let Some(values) = tags.synapses.get(&CompactionTags::synapse_key(synapse)) {
                wire["tags"] = serde_json::to_value(values)?;
            }
        }
    }
    Ok(value)
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_sidecar_is_authoritative_for_neuron_tags_in_compaction_output() {
        let struct_tag = vec![CompactTag {
            name: "struct".into(),
            value: "ignored".into(),
        }];
        let creature = CreatureExport {
            input: 1,
            output: 1,
            neurons: vec![NeuronExport {
                neuron_type: "output".into(),
                uuid: "output-0".into(),
                squash: Some("IDENTITY".into()),
                tags: Some(struct_tag.clone()),
                ..Default::default()
            }],
            synapses: vec![],
            semantic_version: None,
            forward_only: false,
            memetic: None,
        };
        let none = creature_value(&creature, &CompactionTags::default()).unwrap();
        assert!(none["neurons"][0].get("tags").is_none());

        let mut tags = CompactionTags::default();
        tags.neurons.insert(
            "output-0".into(),
            vec![CompactTag {
                name: "sidecar".into(),
                value: "wins".into(),
            }],
        );
        let some = creature_value(&creature, &tags).unwrap();
        assert_eq!(
            some["neurons"][0]["tags"],
            json!([{"name":"sidecar","value":"wins"}])
        );
    }

    #[test]
    fn json_tags_round_trip_without_changing_the_numeric_creature() {
        let request = json!({"creature":{"input":1,"output":1,"neurons":[
          {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY",
           "tags":[{"name":"purpose","value":"output"}]}],
          "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0,
           "tags":[{"name":"source","value":"fixture"}]}]}});
        let tags = parse_request_tags(&request.to_string()).unwrap();
        let creature: CreatureExport = serde_json::from_value(request["creature"].clone()).unwrap();
        let result = creature_value(&creature, &tags).unwrap();
        assert_eq!(
            result["neurons"][0]["tags"],
            request["creature"]["neurons"][0]["tags"]
        );
        assert_eq!(
            result["synapses"][0]["tags"],
            request["creature"]["synapses"][0]["tags"]
        );
        assert_eq!(
            serde_json::from_value::<CreatureExport>(result).unwrap(),
            creature
        );
    }

    #[test]
    fn json_tags_distinguish_synapse_roles_and_reject_malformed_tags() {
        let request = json!({"creature":{"neurons":[],"synapses":[
          {"fromUUID":"a","toUUID":"b","type":"positive","tags":[{"name":"branch","value":"positive"}]},
          {"fromUUID":"a","toUUID":"b","type":"negative","tags":[{"name":"branch","value":"negative"}]}]}});
        let tags = parse_request_tags(&request.to_string()).unwrap();
        assert_eq!(tags.synapses.len(), 2);
        assert_eq!(
            tags.synapses[&("a".into(), "b".into(), Some("negative".into()))][0].value,
            "negative"
        );
        let invalid = json!({"creature":{"neurons":[{"uuid":"h","tags":[{"name":"broken","value":{}}]}],"synapses":[]}});
        assert!(parse_request_tags(&invalid.to_string()).is_err());
    }
}
