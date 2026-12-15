//! The legacy `optimize/Simplify.ts` orchestration on canonical Rust primitives.
//!
//! This is distinct from the safe compaction pass: every COMPLEMENT is expressed
//! as an affine IDENTITY, one caller-selected hidden identity is spliced, one
//! known-sign relay is considered, constants are folded and periodic biases are
//! reduced. The graph rewrites remain owned by cleanup and constant folding.
//! Selection randomness belongs to the caller and is supplied as a unit draw.
//!
//! Deliberate safety differences follow the existing core contract: recurrent
//! splices must read in the same tick and constants use the canonical precision
//! guards. In addition to the core IF/threshold probe, a known-sign splice is
//! probed because the frozen selection ignores the candidate's bias: a positive
//! LOGISTIC source feeding ABSOLUTE with bias -1 is not an identity. The
//! `known_sign_source_does_not_justify_splicing_absolute_with_negative_bias`
//! regression pins the refusal; ordinary affine splices add no probe cost.

use crate::compact_behaviour_guard::{
    exact_behaviour_preserved, has_discontinuous_squash, has_role_typed_if_structure,
};
use crate::compact_constant_fold::fold_constants_unchecked;
use crate::creature::{CreatureExport, NeuronExport, parse_squash_name, validate_creature_width};
use crate::frozen_topology::check_frozen_topology;
use crate::prune_cleanup::{
    CleanupError, CleanupOptions, check_references, cleanup_creature_with, splice_selected_identity,
};
use crate::range::apply_get_range;
use crate::squash::SquashType;

/// Why the simplification request could not be executed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SimplifyError {
    /// Actionable validation or argument failure.
    Refused {
        /// What was wrong with the request or the topology.
        reason: String,
    },
    /// The simplified result would break a frozen mark the input carries
    /// (Issue #964); no candidate is returned.
    FrozenTopology(crate::frozen_topology::FrozenTopologyError),
}

impl std::fmt::Display for SimplifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused { reason } => f.write_str(reason),
            Self::FrozenTopology(error) => write!(f, "frozen topology: {error}"),
        }
    }
}
impl std::error::Error for SimplifyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused { .. } => None,
            Self::FrozenTopology(error) => Some(error),
        }
    }
}

fn failure(error: impl std::fmt::Display) -> SimplifyError {
    SimplifyError::Refused {
        reason: error.to_string(),
    }
}

fn cleanup_failure(error: CleanupError) -> SimplifyError {
    match error {
        CleanupError::FrozenTopology(frozen) => SimplifyError::FrozenTopology(frozen),
        other => failure(other),
    }
}

/// Run the legacy simplification stages without changing the input.
///
/// `selection_draw` is the caller's uniform draw in `[0, 1)`, used to choose at
/// most one eligible IDENTITY neuron in listing order. No global RNG is used.
/// Returns `None` when no structural/parameter change survives validation and
/// the existing core behaviour probe. Recurrent splices retain core's same-tick
/// guards, and constant folds retain core's precision/aggregate guards.
///
/// # Errors
/// Returns an error for an invalid selection draw, width, or malformed topology,
/// and [`SimplifyError::FrozenTopology`] when the candidate would break a frozen
/// mark of `creature` (Issue #964).
pub fn simplify_creature(
    creature: &CreatureExport,
    selection_draw: f64,
) -> Result<Option<CreatureExport>, SimplifyError> {
    if !(0.0..1.0).contains(&selection_draw) {
        return Err(failure(
            "simplify selection draw must be finite and in [0, 1)",
        ));
    }
    validate_creature_width(creature).map_err(failure)?;
    check_references(creature).map_err(failure)?;
    let mut next = creature.clone();
    for neuron in &mut next.neurons {
        if neuron.squash.as_deref() == Some("COMPLEMENT") {
            neuron.squash = Some("IDENTITY".to_string());
            neuron.bias = 1.0 - neuron.bias;
            for edge in &mut next.synapses {
                if edge.to_uuid == neuron.uuid {
                    edge.weight = -edge.weight;
                }
            }
        }
    }

    let identities: Vec<String> = next
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden" && n.squash.as_deref() == Some("IDENTITY"))
        .filter(|n| !feeds_aggregate(&next, &n.uuid))
        .map(|n| n.uuid.clone())
        .collect();
    if !identities.is_empty() {
        let selected = &identities[(selection_draw * identities.len() as f64).floor() as usize];
        if let Some(spliced) = splice_selected_identity(&next, selected).map_err(failure)? {
            next = spliced;
        }
    }

    let mut spliced_known_sign = false;
    if let Some(uuid) = known_sign_candidate(&next) {
        let mut candidate = next.clone();
        candidate
            .neurons
            .iter_mut()
            .find(|n| n.uuid == uuid)
            .unwrap()
            .squash = Some("IDENTITY".to_string());
        if let Some(spliced) = splice_selected_identity(&candidate, &uuid).map_err(failure)? {
            next = spliced;
            spliced_known_sign = true;
        }
    }
    next = fold_constants_unchecked(&next).creature;
    for neuron in &mut next.neurons {
        match neuron.squash.as_deref() {
            Some("SINE" | "Cosine") => neuron.bias %= std::f64::consts::TAU,
            Some("TAN") => neuron.bias %= std::f64::consts::PI,
            _ => {}
        }
    }
    // No-op memetic invalidation alone is not a candidate, just as the TS
    // implementation compares creature identity after dropping memetic.
    let mut comparable = next.clone();
    comparable.memetic = creature.memetic.clone();
    if comparable == *creature {
        return Ok(None);
    }
    next.memetic = None;
    // Reuse canonical normalisation and validity; do not start a second
    // topology repair implementation in this entry point.
    next = cleanup_creature_with(&next, CleanupOptions::default())
        .map_err(cleanup_failure)?
        .creature;
    // Match the canonical safe pass's IF/threshold guard. Known-sign
    // selection also needs the probe: the frozen TS predicate reads only
    // predecessor ranges, and can overlook a negative bias on ABSOLUTE/ReLU.
    // Plain affine candidates do not pay for compilation and 24 probe rows.
    if (spliced_known_sign
        || has_role_typed_if_structure(creature)
        || has_discontinuous_squash(creature))
        && !exact_behaviour_preserved(creature, &next)
    {
        return Ok(None);
    }
    check_frozen_topology(creature, &next).map_err(SimplifyError::FrozenTopology)?;
    Ok(Some(next))
}

fn squash(neuron: &NeuronExport) -> Option<SquashType> {
    neuron
        .squash
        .as_deref()
        .and_then(|s| parse_squash_name(s).ok())
}

fn feeds_aggregate(creature: &CreatureExport, uuid: &str) -> bool {
    creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid)
        .any(|s| {
            s.synapse_type.is_some()
                || creature
                    .neurons
                    .iter()
                    .find(|n| n.uuid == s.to_uuid)
                    .and_then(squash)
                    .is_some_and(SquashType::is_aggregate)
        })
}

fn known_sign_candidate(creature: &CreatureExport) -> Option<String> {
    for neuron in &creature.neurons {
        if neuron.neuron_type != "hidden"
            || !matches!(
                squash(neuron),
                Some(SquashType::Absolute | SquashType::Relu)
            )
            || feeds_aggregate(creature, &neuron.uuid)
        {
            continue;
        }
        let inward: Vec<_> = creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == neuron.uuid)
            .collect();
        if inward.is_empty() {
            continue;
        }
        // Same range predicate as the frozen TS selection. The final probe
        // refuses a candidate whose bias/sign combination changes behaviour.
        let known = inward.iter().all(|s| {
            let Some(source) = creature.neurons.iter().find(|n| n.uuid == s.from_uuid) else {
                return false;
            };
            let Some(source_squash) = squash(source) else {
                return true;
            };
            let (low, high) = apply_get_range(source_squash);
            !((low < 0.0 && s.weight >= 0.0) || (high <= 0.0 && s.weight <= 0.0))
        });
        if known {
            return Some(neuron.uuid.clone());
        }
    }
    None
}
