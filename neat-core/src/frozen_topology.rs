//! Frozen neurons and synapses are topology-fixed (Issue #964).
//!
//! A `frozen: true` mark on a [`NeuronExport`] or [`SynapseExport`] is part of
//! the creature, so it survives every round trip and every rewrite owner reads
//! it from the same place. The contract is:
//!
//! - A **frozen neuron** is never removed, keeps its `type` and `squash`, and
//!   no synapse touching it (either endpoint) is added or removed.
//! - A **frozen synapse** keeps its endpoints and its role, and its weight stays
//!   exactly as stored (bit for bit) unless the caller passes one new finite
//!   value through the explicit [`refit_frozen_synapse`] lever.
//!
//! [`check_frozen_topology`] is the **one** owner of that rule: every rewrite
//! that must honour it (compaction, pruning) asks it, never restating the
//! comparison. Core does not choose which structure is frozen and does not
//! score; it only refuses a rewrite that would break the marks it is handed.
//!
//! # The structure rule (NEAT-AI#4338)
//!
//! NEAT-AI's evolution freezes a little less and a little more than the rule
//! above: a frozen neuron also keeps its **bias**, but only its **inward**
//! synapses are fixed, so evolution may still add or remove links out of a
//! frozen hidden layer. [`check_frozen_structure`] owns that rule, and
//! [`refit_frozen`] is its one lever for moving a frozen bias or weight on
//! purpose, so NEAT-AI's TypeScript copies can go. Both rules run through one
//! comparison here. This is phase 1 of the three-phase flow in `RELEASING.md`:
//! the rewrites above and the registered consumers still use
//! [`check_frozen_topology`] until they move onto the structure rule.
use crate::creature::{CreatureExport, NeuronExport, SynapseExport, parse_synapse_type};
use crate::synapse_type::SynapseType;
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Why a rewrite broke the frozen-topology contract. The first violation, in
/// listing order, is reported.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FrozenTopologyError {
    /// A frozen neuron is missing from the result.
    NeuronRemoved {
        /// UUID of the frozen neuron.
        uuid: String,
    },
    /// A frozen neuron's `type` or `squash` changed.
    NeuronChanged {
        /// UUID of the frozen neuron.
        uuid: String,
    },
    /// A frozen neuron's bias changed ([`check_frozen_structure`] only).
    BiasChanged {
        /// UUID of the frozen neuron.
        uuid: String,
        /// The stored bias.
        before: f64,
        /// The bias the rewrite produced.
        after: f64,
    },
    /// A frozen neuron lost its `frozen: true` mark.
    MarkDropped {
        /// UUID of the neuron.
        uuid: String,
    },
    /// A synapse touching a frozen neuron appeared.
    SynapseAdded {
        /// Source UUID.
        from_uuid: String,
        /// Target UUID.
        to_uuid: String,
        /// Wire role of the synapse.
        role: Option<String>,
    },
    /// A synapse touching a frozen neuron, or a frozen synapse, is missing.
    SynapseRemoved {
        /// Source UUID.
        from_uuid: String,
        /// Target UUID.
        to_uuid: String,
        /// Wire role of the synapse.
        role: Option<String>,
    },
    /// A frozen synapse's weight changed.
    WeightChanged {
        /// Source UUID.
        from_uuid: String,
        /// Target UUID.
        to_uuid: String,
        /// Wire role of the synapse.
        role: Option<String>,
        /// The stored weight.
        before: f64,
        /// The weight the rewrite produced.
        after: f64,
    },
    /// A frozen synapse lost its `frozen: true` mark.
    SynapseMarkDropped {
        /// Source UUID.
        from_uuid: String,
        /// Target UUID.
        to_uuid: String,
        /// Wire role of the synapse.
        role: Option<String>,
    },
}

fn role_text(role: &Option<String>) -> &str {
    role.as_deref().unwrap_or("standard")
}

impl fmt::Display for FrozenTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeuronRemoved { uuid } => write!(f, "frozen neuron {uuid} was removed"),
            Self::NeuronChanged { uuid } => {
                write!(f, "frozen neuron {uuid} changed its type or squash")
            }
            Self::BiasChanged {
                uuid,
                before,
                after,
            } => write!(
                f,
                "frozen neuron {uuid} changed bias from {before} to {after}"
            ),
            Self::MarkDropped { uuid } => write!(f, "frozen neuron {uuid} lost its frozen mark"),
            Self::SynapseAdded {
                from_uuid,
                to_uuid,
                role,
            } => write!(
                f,
                "synapse {from_uuid} -> {to_uuid} ({}) was added to a frozen neuron",
                role_text(role)
            ),
            Self::SynapseRemoved {
                from_uuid,
                to_uuid,
                role,
            } => write!(
                f,
                "synapse {from_uuid} -> {to_uuid} ({}) was removed from frozen topology",
                role_text(role)
            ),
            Self::WeightChanged {
                from_uuid,
                to_uuid,
                role,
                before,
                after,
            } => write!(
                f,
                "frozen synapse {from_uuid} -> {to_uuid} ({}) changed weight from {before} to {after}",
                role_text(role)
            ),
            Self::SynapseMarkDropped {
                from_uuid,
                to_uuid,
                role,
            } => write!(
                f,
                "frozen synapse {from_uuid} -> {to_uuid} ({}) lost its frozen mark",
                role_text(role)
            ),
        }
    }
}

impl std::error::Error for FrozenTopologyError {}

/// A synapse's identity: endpoints and role. The role is compared as
/// [`parse_synapse_type`] reads it, so an absent `type` and `"standard"` are one
/// role and a cleanup that only rewrites that spelling is not a topology change.
type Key<'a> = (&'a str, &'a str, SynapseType);

fn key(s: &SynapseExport) -> Key<'_> {
    (
        &s.from_uuid,
        &s.to_uuid,
        parse_synapse_type(s.synapse_type.as_deref()),
    )
}

/// Whether any neuron or synapse of `creature` carries `frozen: true`.
pub fn has_frozen(creature: &CreatureExport) -> bool {
    creature.neurons.iter().any(NeuronExport::is_frozen)
        || creature.synapses.iter().any(SynapseExport::is_frozen)
}

/// Check that `after` honours every frozen mark `before` carries.
///
/// For each frozen neuron of `before`: it exists in `after` (matched by UUID),
/// with the same `neuron_type` and `squash`, still marked frozen, and the
/// multiset of `(from, to, role)` keys of the synapses touching it is
/// unchanged. For each frozen synapse of `before`: its own synapse with the same
/// key exists in `after` (matched one-to-one, so a survivor that merged two
/// frozen rows answers for only one), its weight is bit-identical, and it is
/// still marked frozen. Neurons are examined in `before` listing order, then synapses.
///
/// # Errors
/// The first violation as a [`FrozenTopologyError`].
pub fn check_frozen_topology(
    before: &CreatureExport,
    after: &CreatureExport,
) -> Result<(), FrozenTopologyError> {
    check(before, after, Rule::Topology)
}

/// How [`check_frozen_structure`] treats a frozen part missing from the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrozenCheck {
    /// `true` (the default): a frozen neuron or synapse missing from `after` is
    /// a violation. `false`: it is not, but one that is present must still be
    /// intact — for a crossover parent whose frozen parts matter only where
    /// the child took them.
    pub require_present: bool,
}

impl Default for FrozenCheck {
    fn default() -> Self {
        Self {
            require_present: true,
        }
    }
}

/// Check that `after` keeps every frozen part of `before` in place, by the
/// structure rule NEAT-AI's evolution uses (NEAT-AI#4338).
///
/// For each frozen neuron of `before`: it exists in `after` (matched by UUID),
/// still marked frozen, with the same `neuron_type` and `squash`, a
/// bit-identical bias, and the same multiset of `(from, role)` keys among the
/// synapses **into** it. Synapses out of a frozen neuron are not part of it,
/// and the weights of its non-frozen inward synapses may change. Frozen
/// synapses are checked exactly as [`check_frozen_topology`] checks them.
/// With [`FrozenCheck::require_present`] off, a frozen part missing from
/// `after` is skipped rather than refused.
///
/// # Errors
/// The first violation as a [`FrozenTopologyError`].
pub fn check_frozen_structure(
    before: &CreatureExport,
    after: &CreatureExport,
    options: FrozenCheck,
) -> Result<(), FrozenTopologyError> {
    check(
        before,
        after,
        Rule::Structure {
            require_present: options.require_present,
        },
    )
}

/// Which frozen rule [`check`] applies.
#[derive(Clone, Copy)]
enum Rule {
    /// [`check_frozen_topology`]: every synapse touching a frozen neuron is
    /// fixed; bias is free.
    Topology,
    /// [`check_frozen_structure`]: inward synapses and bias are fixed.
    Structure { require_present: bool },
}

impl Rule {
    fn require_present(self) -> bool {
        match self {
            Self::Topology => true,
            Self::Structure { require_present } => require_present,
        }
    }
}

/// The one comparison both frozen rules run through.
fn check(
    before: &CreatureExport,
    after: &CreatureExport,
    rule: Rule,
) -> Result<(), FrozenTopologyError> {
    if !has_frozen(before) {
        return Ok(());
    }
    let mut after_neurons: HashMap<&str, &NeuronExport> = HashMap::new();
    for n in &after.neurons {
        after_neurons.entry(n.uuid.as_str()).or_insert(n);
    }
    // The frozen neurons whose synapses are compared: under the structure rule
    // with absence allowed, one the result dropped has nothing left to keep.
    let mut frozen: HashSet<&str> = HashSet::new();
    for n in before.neurons.iter().filter(|n| n.is_frozen()) {
        let Some(kept) = after_neurons.get(n.uuid.as_str()) else {
            if rule.require_present() {
                return Err(FrozenTopologyError::NeuronRemoved {
                    uuid: n.uuid.clone(),
                });
            }
            continue;
        };
        frozen.insert(n.uuid.as_str());
        if kept.neuron_type != n.neuron_type || kept.squash != n.squash {
            return Err(FrozenTopologyError::NeuronChanged {
                uuid: n.uuid.clone(),
            });
        }
        if matches!(rule, Rule::Structure { .. }) && kept.bias.to_bits() != n.bias.to_bits() {
            return Err(FrozenTopologyError::BiasChanged {
                uuid: n.uuid.clone(),
                before: n.bias,
                after: kept.bias,
            });
        }
        if !kept.is_frozen() {
            return Err(FrozenTopologyError::MarkDropped {
                uuid: n.uuid.clone(),
            });
        }
    }

    let touches = |s: &SynapseExport| match rule {
        Rule::Topology => {
            frozen.contains(s.from_uuid.as_str()) || frozen.contains(s.to_uuid.as_str())
        }
        Rule::Structure { .. } => frozen.contains(s.to_uuid.as_str()),
    };
    let owned = |s: &SynapseExport| {
        (
            s.from_uuid.clone(),
            s.to_uuid.clone(),
            s.synapse_type.clone(),
        )
    };
    if !frozen.is_empty() {
        let mut after_counts: HashMap<Key<'_>, usize> = HashMap::new();
        for s in after.synapses.iter().filter(|s| touches(s)) {
            *after_counts.entry(key(s)).or_default() += 1;
        }
        let mut before_counts: HashMap<Key<'_>, usize> = HashMap::new();
        for s in before.synapses.iter().filter(|s| touches(s)) {
            *before_counts.entry(key(s)).or_default() += 1;
        }
        let mut remaining = after_counts.clone();
        for s in before.synapses.iter().filter(|s| touches(s)) {
            match remaining.get_mut(&key(s)) {
                Some(c) if *c > 0 => *c -= 1,
                _ => {
                    let (from_uuid, to_uuid, role) = owned(s);
                    return Err(FrozenTopologyError::SynapseRemoved {
                        from_uuid,
                        to_uuid,
                        role,
                    });
                }
            }
        }
        for s in after.synapses.iter().filter(|s| touches(s)) {
            match before_counts.get_mut(&key(s)) {
                Some(c) if *c > 0 => *c -= 1,
                _ => {
                    let (from_uuid, to_uuid, role) = owned(s);
                    return Err(FrozenTopologyError::SynapseAdded {
                        from_uuid,
                        to_uuid,
                        role,
                    });
                }
            }
        }
    }

    if before.synapses.iter().any(SynapseExport::is_frozen) {
        // Each surviving row answers for at most one original: a result that
        // coalesced two identical frozen rows into one lost a frozen synapse.
        let mut after_rows: HashMap<Key<'_>, Vec<(&SynapseExport, bool)>> = HashMap::new();
        for s in &after.synapses {
            after_rows.entry(key(s)).or_default().push((s, false));
        }
        for s in before.synapses.iter().filter(|s| s.is_frozen()) {
            let (from_uuid, to_uuid, role) = owned(s);
            let same_bits = |r: &(&SynapseExport, bool)| r.0.weight.to_bits() == s.weight.to_bits();
            let Some(rows) = after_rows.get_mut(&key(s)) else {
                if !rule.require_present() {
                    continue;
                }
                return Err(FrozenTopologyError::SynapseRemoved {
                    from_uuid,
                    to_uuid,
                    role,
                });
            };
            if let Some(row) = rows
                .iter_mut()
                .find(|r| !r.1 && same_bits(r) && r.0.is_frozen())
            {
                row.1 = true;
                continue;
            }
            if let Some(row) = rows.iter_mut().find(|r| !r.1 && same_bits(r)) {
                row.1 = true;
                return Err(FrozenTopologyError::SynapseMarkDropped {
                    from_uuid,
                    to_uuid,
                    role,
                });
            }
            if rows.iter().any(same_bits) {
                // Every row of this weight already answers for another original.
                return Err(FrozenTopologyError::SynapseRemoved {
                    from_uuid,
                    to_uuid,
                    role,
                });
            }
            let after_weight = rows
                .iter()
                .find(|r| !r.1)
                .map_or(rows[0].0.weight, |r| r.0.weight);
            return Err(FrozenTopologyError::WeightChanged {
                from_uuid,
                to_uuid,
                role,
                before: s.weight,
                after: after_weight,
            });
        }
    }
    Ok(())
}

/// Why [`refit_frozen_synapse`] refused. The creature is unchanged.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FrozenRefitError {
    /// No synapse carries the `(from, to, role)` key.
    NotFound,
    /// No neuron carries the UUID a bias refit names.
    NoSuchNeuron,
    /// More than one synapse carries the key (or, with no role named, the
    /// endpoints), so the target is not identified.
    Ambiguous {
        /// How many rows carry the key.
        count: usize,
    },
    /// The neuron or synapse is not frozen; a value that is not frozen needs
    /// no refit lever.
    NotFrozen,
    /// The value is NaN, infinite, or not finite as an `f32`.
    NonFinite {
        /// The refused value.
        weight: f64,
    },
}

impl fmt::Display for FrozenRefitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => write!(f, "no synapse carries that (from, to, role) key"),
            Self::NoSuchNeuron => write!(f, "no neuron carries that uuid"),
            Self::Ambiguous { count } => {
                write!(f, "{count} synapses carry that (from, to, role) key")
            }
            Self::NotFrozen => write!(f, "the target is not frozen; set its value directly"),
            Self::NonFinite { weight } => {
                write!(f, "refit value {weight} is not finite as an f32")
            }
        }
    }
}

impl std::error::Error for FrozenRefitError {}

/// The one frozen value [`refit_frozen`] replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrozenRefitTarget<'a> {
    /// The bias of the neuron with this UUID.
    Bias {
        /// UUID of the frozen neuron.
        neuron: &'a str,
    },
    /// The weight of the synapse `from -> to`. With `role: None` the pair must
    /// carry exactly one synapse, whatever its role; name the role when it
    /// carries more than one.
    Weight {
        /// Source UUID.
        from: &'a str,
        /// Target UUID.
        to: &'a str,
        /// The synapse's role, or `None` for "the only synapse of the pair".
        role: Option<SynapseType>,
    },
}

/// The explicit refit (NEAT-AI#4338): give the one frozen bias or weight that
/// `target` names the new finite `value`. Only that value changes; endpoints,
/// roles and frozen marks are untouched. A caller trying several values calls
/// this once per value on its own copy, so refusing one never drops another.
///
/// # Errors
/// [`FrozenRefitError`]; on error `creature` is unchanged.
pub fn refit_frozen(
    creature: &mut CreatureExport,
    target: FrozenRefitTarget<'_>,
    value: f64,
) -> Result<(), FrozenRefitError> {
    let finite = value.is_finite() && (value as f32).is_finite();
    match target {
        FrozenRefitTarget::Bias { neuron } => {
            let Some(index) = creature.neurons.iter().position(|n| n.uuid == neuron) else {
                return Err(FrozenRefitError::NoSuchNeuron);
            };
            if !creature.neurons[index].is_frozen() {
                return Err(FrozenRefitError::NotFrozen);
            }
            if !finite {
                return Err(FrozenRefitError::NonFinite { weight: value });
            }
            creature.neurons[index].bias = value;
        }
        FrozenRefitTarget::Weight { from, to, role } => {
            let mut rows = creature
                .synapses
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    let (f, t, r) = key(s);
                    f == from && t == to && role.is_none_or(|wanted| r == wanted)
                })
                .map(|(i, _)| i);
            let Some(index) = rows.next() else {
                return Err(FrozenRefitError::NotFound);
            };
            let extra = rows.count();
            if extra > 0 {
                return Err(FrozenRefitError::Ambiguous { count: extra + 1 });
            }
            if !creature.synapses[index].is_frozen() {
                return Err(FrozenRefitError::NotFrozen);
            }
            if !finite {
                return Err(FrozenRefitError::NonFinite { weight: value });
            }
            creature.synapses[index].weight = value;
        }
    }
    Ok(())
}

/// The explicit refit: give the one frozen synapse `(from_uuid, to_uuid, role)`
/// the new finite `weight`. Only that weight changes; endpoints, role and the
/// frozen mark are untouched. `role: None` names the untyped role, as
/// [`parse_synapse_type`] reads it.
///
/// # Errors
/// [`FrozenRefitError`]; on error `creature` is unchanged.
pub fn refit_frozen_synapse(
    creature: &mut CreatureExport,
    from_uuid: &str,
    to_uuid: &str,
    role: Option<&str>,
    weight: f64,
) -> Result<(), FrozenRefitError> {
    refit_frozen(
        creature,
        FrozenRefitTarget::Weight {
            from: from_uuid,
            to: to_uuid,
            role: Some(parse_synapse_type(role)),
        },
        weight,
    )
}
