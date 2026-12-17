//! The legacy duplicate-row ingestion pre-pass, without structural cleanup.
//!
//! Ports NEAT-AI `mergeDuplicateSynapses`: non-IF targets add duplicate weights
//! regardless of role, while IF targets retain distinct role ranks (including
//! untyped versus positive). The first row and first defined role win. This
//! intentionally differs from canonical cleanup's aggregate/role semantics;
//! both operations share the same coalescing traversal in `prune_cleanup`.
//! The one departure from the TypeScript port is that a merged weight that is
//! not finite (a sum past `f64::MAX`) is refused as
//! [`CleanupError::NonFiniteWeight`], as canonical cleanup refuses it, instead
//! of being written.
use std::collections::HashSet;

use serde::Deserialize;

use crate::compact_tags::{CompactTag, CompactionTags, merge};
use crate::creature::{CreatureExport, SynapseExport, parse_synapse_type};
use crate::prune_cleanup::{CleanupError, FirstOccurrence, admit_frozen, coalesce_synapse_rows};
use crate::synapse_type::SynapseType;

/// Result of the duplicate-only pre-pass; no other graph edit is performed.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateSynapseMerge {
    /// Original creature with only duplicate rows merged.
    pub creature: CreatureExport,
    /// Number of duplicate rows removed.
    pub merged: usize,
    /// Original row indices contributing to each retained row, in encounter order.
    pub source_rows: Vec<Vec<usize>>,
}

/// Merge duplicate rows in first-occurrence order, clearing memetic on change.
///
/// This is an ingestion pre-pass: dangling endpoints, incomplete IF structures
/// and other not-yet-valid topology are retained for the caller's validator.
/// It does not compile, repair, reorder neurons or prune any other edge.
///
/// # Errors
/// Propagates a refusal from the shared coalescer, and refuses a merge that
/// breaks the frozen-topology rule as [`CleanupError::FrozenTopology`]
/// (Issue #964). A merged weight that is not finite is refused as
/// [`CleanupError::NonFiniteWeight`].
pub fn merge_duplicate_synapses(
    creature: &CreatureExport,
) -> Result<DuplicateSynapseMerge, CleanupError> {
    let merged = merge_duplicate_synapses_unchecked(creature)?;
    admit_frozen(creature, None, &merged.creature)?;
    Ok(merged)
}

/// [`merge_duplicate_synapses`] without the frozen-topology check
/// (Issue #964), for a caller that narrows the merge itself.
fn merge_duplicate_synapses_unchecked(
    creature: &CreatureExport,
) -> Result<DuplicateSynapseMerge, CleanupError> {
    let if_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.squash.as_deref() == Some("IF"))
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    let mut candidate = creature.clone();
    let result = coalesce_synapse_rows(
        std::mem::take(&mut candidate.synapses),
        true,
        |edge| {
            Ok((
                edge.from_uuid.clone(),
                edge.to_uuid.clone(),
                ingestion_role(
                    if_targets.contains(edge.to_uuid.as_str()),
                    parse_synapse_type(edge.synapse_type.as_deref()),
                ),
            ))
        },
        merge_ingestion_row,
    )?;
    let merged = result.removed.len();
    candidate.synapses = result.kept;
    if merged > 0 {
        candidate.memetic = None;
    }
    Ok(DuplicateSynapseMerge {
        creature: candidate,
        merged,
        source_rows: result.source_rows,
    })
}

/// Selected-target producer repair, retaining partial topology and memetic data.
#[derive(Debug, Clone, PartialEq)]
pub struct InwardSynapseRepair {
    /// Coalesced rows and their original-row lineage.
    pub rows: DuplicateSynapseMerge,
    /// Number of original selected rows whose role was cleared.
    pub cleared: usize,
    /// Original row indices whose role was cleared, including removed rows.
    pub cleared_rows: Vec<usize>,
}

/// Coalesce only the selected neuron's inward rows, optionally clearing roles.
///
/// This is the narrow repair used while a producer is editing an incomplete
/// graph. It never validates unrelated topology, sorts rows, or clears memetic.
/// Without role clearing, IF targets keep untyped and each named role distinct.
/// Other targets add weights and keep the first defined role, like ingestion.
///
/// # Errors
/// Refuses invalid declared widths, an absent target, or a failure from the shared coalescer,
/// and a repair that breaks the frozen-topology rule as
/// [`CleanupError::FrozenTopology`] (Issue #964). A merged weight that is not
/// finite is refused as [`CleanupError::NonFiniteWeight`].
pub fn repair_inward_synapses(
    creature: &CreatureExport,
    target: &str,
    clear_roles: bool,
) -> Result<InwardSynapseRepair, CleanupError> {
    let repair = repair_inward_synapses_unchecked(creature, target, clear_roles)?;
    admit_frozen(creature, None, &repair.rows.creature)?;
    Ok(repair)
}

/// [`repair_inward_synapses`] without the frozen-topology check (Issue #964),
/// for a caller that has already refused frozen structure itself.
pub(crate) fn repair_inward_synapses_unchecked(
    creature: &CreatureExport,
    target: &str,
    clear_roles: bool,
) -> Result<InwardSynapseRepair, CleanupError> {
    crate::creature::validate_creature_width(creature).map_err(CleanupError::Creature)?;
    let neuron = creature
        .neurons
        .iter()
        .find(|neuron| neuron.uuid == target)
        .ok_or_else(|| CleanupError::UnknownEndpoint {
            uuid: target.to_string(),
        })?;
    let is_if = neuron.squash.as_deref() == Some("IF");
    let mut candidate = creature.clone();
    let mut cleared_rows = Vec::new();
    if clear_roles {
        for (index, edge) in candidate.synapses.iter_mut().enumerate() {
            if edge.to_uuid == target && edge.synapse_type.take().is_some() {
                cleared_rows.push(index);
            }
        }
    }
    let mut row = 0;
    let result = coalesce_synapse_rows(
        std::mem::take(&mut candidate.synapses),
        true,
        |edge| {
            // Non-target rows get a disjoint, unique key: even pre-existing
            // duplicates elsewhere survive this deliberately local repair.
            let key = if edge.to_uuid == target {
                (
                    edge.from_uuid.clone(),
                    "selected".to_string(),
                    ingestion_role(is_if, parse_synapse_type(edge.synapse_type.as_deref())),
                )
            } else {
                (
                    row.to_string(),
                    "untouched".to_string(),
                    SynapseType::Standard,
                )
            };
            row += 1;
            Ok(key)
        },
        merge_ingestion_row,
    )?;
    let merged = result.removed.len();
    candidate.synapses = result.kept;
    Ok(InwardSynapseRepair {
        rows: DuplicateSynapseMerge {
            creature: candidate,
            merged,
            source_rows: result.source_rows,
        },
        cleared: cleared_rows.len(),
        cleared_rows,
    })
}

fn merge_ingestion_row(
    existing: &mut SynapseExport,
    incoming: &SynapseExport,
) -> Result<(), CleanupError> {
    existing.weight += incoming.weight;
    // A sum past `f64::MAX` overflows to infinity; refuse rather than write it (Issue #1002).
    if !existing.weight.is_finite() {
        return Err(CleanupError::NonFiniteWeight {
            from_uuid: existing.from_uuid.clone(),
            to_uuid: existing.to_uuid.clone(),
            weight: existing.weight,
        });
    }
    if existing.synapse_type.is_none() {
        existing.synapse_type.clone_from(&incoming.synapse_type);
    }
    Ok(())
}

/// Reattach exact first-row metadata using lineage, including fields unknown to
/// the numerical schema. Unrelated duplicate rows must retain their own tags.
pub(crate) fn inward_repair_value(
    request: &str,
    result: &DuplicateSynapseMerge,
    target: &str,
) -> Result<serde_json::Value, serde_json::Error> {
    let mut raw: serde_json::Value = serde_json::from_str(request)?;
    let mut rows = Vec::with_capacity(result.source_rows.len());
    let original = &raw["creature"]["synapses"];
    for (edge, sources) in result.creature.synapses.iter().zip(&result.source_rows) {
        let mut row = original[sources[0]].clone();
        if edge.to_uuid != target {
            rows.push(row);
            continue;
        }
        row["weight"] = serde_json::json!(edge.weight);
        if let Some(role) = &edge.synapse_type {
            row["type"] = serde_json::json!(role);
        } else if let Some(object) = row.as_object_mut() {
            object.remove("type");
        }
        for source in sources.iter().skip(1) {
            if let Some(tags) = original[*source].get("tags").filter(|tags| tags.is_array()) {
                let incoming: Vec<CompactTag> = serde_json::from_value(tags.clone())?;
                if !incoming.is_empty() {
                    let mut combined: Vec<CompactTag> = row
                        .get("tags")
                        .filter(|tags| tags.is_array())
                        .map(|tags| serde_json::from_value(tags.clone()))
                        .transpose()?
                        .unwrap_or_default();
                    merge(&mut combined, &incoming);
                    row["tags"] = serde_json::to_value(combined)?;
                }
            }
        }
        rows.push(row);
    }
    raw["creature"]["synapses"] = serde_json::Value::Array(rows);
    Ok(raw["creature"].take())
}

/// Transfer tags by exact source-row lineage rather than guessing from endpoints.
///
/// This preserves encounter order even when differently typed non-IF rows merge
/// and a later row repeats an earlier raw role. Tag unions deduplicate equal name/value pairs when later nonempty tags merge.
///
/// # Errors
/// Refuses malformed tag shapes in the same manner as the standard metadata parser.
pub fn merge_duplicate_synapse_tags(
    request: &str,
    result: &DuplicateSynapseMerge,
    tags: &mut CompactionTags,
) -> Result<(), serde_json::Error> {
    #[derive(Deserialize)]
    struct Request {
        creature: Creature,
    }
    #[derive(Deserialize)]
    struct Creature {
        synapses: Vec<Edge>,
    }
    #[derive(Deserialize)]
    struct Edge {
        #[serde(default)]
        tags: Option<Vec<CompactTag>>,
        #[serde(default)]
        frozen: bool,
    }
    let raw: Request = serde_json::from_str(request)?;
    for (edge, rows) in result.creature.synapses.iter().zip(&result.source_rows) {
        if rows.len() < 2 {
            continue;
        }
        let first = rows.first().and_then(|row| raw.creature.synapses.get(*row));
        let mut combined = first
            .and_then(|source| source.tags.clone())
            .unwrap_or_default();
        // The legacy shallow copy retains the first row's frozen flag; only
        // tags/type/weight are merged from subsequent rows.
        let frozen = first.is_some_and(|source| source.frozen);
        let mut had_tags = first.is_some_and(|source| source.tags.is_some());
        for &row in rows.iter().skip(1) {
            if let Some(source) = raw.creature.synapses.get(row)
                && let Some(values) = &source.tags
                && !values.is_empty()
            {
                had_tags = true;
                merge(&mut combined, values);
            }
        }
        let key = CompactionTags::synapse_key(edge);
        tags.frozen_synapses.remove(&key);
        if had_tags {
            tags.synapses.insert(key.clone(), combined);
        } else {
            tags.synapses.remove(&key);
        }
        if frozen {
            tags.frozen_synapses.insert(key);
        }
    }
    tags.retain_for(&result.creature);
    Ok(())
}

/// Frozen legacy key policy: only IF distinguishes the raw role rank.
fn ingestion_role(is_if: bool, role: SynapseType) -> SynapseType {
    if is_if { role } else { SynapseType::Standard }
}

/// Cheap transport for asking whether the canonical ingestion pass can change rows.
///
/// Endpoints are transient uint32 identities, not persisted creature UUIDs. They
/// may be dangling or out of order, as allowed by the ingestion pre-pass. Unknown
/// role codes use the shared Standard default. No weights or metadata are needed:
/// true delegates the actual merge to [`merge_duplicate_synapses`].
///
/// # Errors
/// Refuses unequal parallel buffer lengths before inspecting any row.
pub fn has_duplicate_synapses_indexed(
    from: &[u32],
    to: &[u32],
    roles: &[u8],
    if_targets: &[u32],
) -> Result<bool, &'static str> {
    if from.len() != to.len() || from.len() != roles.len() {
        return Err("duplicate preflight buffer lengths differ");
    }
    let if_targets: HashSet<u32> = if_targets.iter().copied().collect();
    let mut seen = FirstOccurrence::with_capacity(from.len());
    for ((&source, &target), &role) in from.iter().zip(to).zip(roles) {
        let key = (
            source,
            target,
            ingestion_role(if_targets.contains(&target), role.into()),
        );
        if seen.track(key).is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}
