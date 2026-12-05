//! The legacy duplicate-row ingestion pre-pass, without structural cleanup.
//!
//! Ports NEAT-AI `mergeDuplicateSynapses`: non-IF targets add duplicate weights
//! regardless of role, while IF targets retain distinct role ranks (including
//! untyped versus positive). The first row and first defined role win. This
//! intentionally differs from canonical cleanup's aggregate/role semantics;
//! both operations share the same coalescing traversal in `prune_cleanup`.
use std::collections::HashSet;

use serde::Deserialize;

use crate::compact_tags::{CompactTag, CompactionTags, merge};
use crate::creature::{CreatureExport, parse_synapse_type};
use crate::prune_cleanup::{CleanupError, FirstOccurrence, coalesce_synapse_rows};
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
/// Propagates a refusal from the shared coalescer; this additive policy has no
/// topology refusal of its own.
pub fn merge_duplicate_synapses(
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
        |existing, incoming| {
            existing.weight += incoming.weight;
            if existing.synapse_type.is_none() {
                existing.synapse_type.clone_from(&incoming.synapse_type);
            }
            Ok(())
        },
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
