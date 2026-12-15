//! Exact zero-weight synapse pruning (Issue #777, role-aware since #893).
//!
//! Ports NEAT-AI `pruneZeroWeightSynapses`
//! (`src/compact/SynapsePruning.ts`) into this crate. A synapse whose weight
//! is exactly `0` (including `-0`) does not change a summed forward pass, so
//! dropping it is an algebraic no-op there. It does change an aggregate that
//! counts its terms: `MINIMUM` and `MAXIMUM` take the extreme over a zero term.
//! A zero synapse into one of those is kept (Issue #823). (`MEAN`, which
//! divides by the inward edge count, is an unknown name since Issue #977.) The other
//! guards below are the existing TypeScript ones; this pass does not invent a
//! threshold or a new removal.
//!
//! Issue #893 adds the role-aware rule: a **role-typed** edge (`condition`,
//! `positive`, `negative`) of exactly `±0.0` weight is redundant too, and is
//! dropped when its target is an `IF` (the only neuron that reads roles), its
//! source activates provably finite ([`ZeroEdgeSource::Input`] or
//! [`ZeroEdgeSource::Constant`] — `0 × ±∞` is `NaN`, so a hidden source whose
//! activation can leave the finite range keeps its edge), and its role keeps
//! at least one other inbound edge. When every edge of a role qualifies, the
//! last one in listing order stays: validation rule 12 requires one edge per
//! role, and this pass never repairs one back into existence. The decision
//! lives in [`redundant_zero_role_edges`], which producers (NEAT-AI-Forests
//! grafting) call before emitting so the redundant edge is never built.
//!
//! Dead neurons that removal strands are **not** deleted here.
//! [`crate::prune_cleanup::cleanup_creature`] already removes every non-output
//! neuron with no outward edge, to a fixed point, and is the only rewrite
//! owner for that cascade. Callers that want the compact pipeline's next step
//! hand this function's creature to cleanup. A second dead-subgraph walk would
//! duplicate that algorithm.
//!
//! What this pass does not own:
//!
//! - synapse **tags** — [`crate::creature::CreatureExport`] does not carry
//!   them, so tag merging stays on the TypeScript adapter;
//! - wholesale memetic deletion — a removed edge's memetic row is pruned with
//!   [`CreatureExport::prune_memetic`], and the record itself stays, matching
//!   the rest of this crate rather than TypeScript's `delete memetic`.

use std::collections::{HashMap, HashSet};

use crate::compact_constant_fold::{is_forward_edge, listing_positions};
use crate::creature::{CreatureExport, parse_squash_name, parse_synapse_type};
use crate::prune_cleanup::SynapseKey;
use crate::squash::SquashType;

/// Narrow finalisation options for the `exactZero` compact mode (Issue #967).
///
/// The canonical [`prune_zero_weight_synapses`] keeps its frozen TypeScript
/// parity: these options change nothing when left at their defaults. The
/// `exactZero` mode turns both on.
#[derive(Debug, Clone, Default)]
pub struct NarrowZeroWeightOptions {
    /// Treat a finite weight that underflows to `±0.0` when read as an `f32`
    /// as an exact zero. The activation runtime stores weights as `f32`
    /// (`crate::network` hot weights), so a wire weight like `1e-46` adds
    /// nothing to any sum and is functionally an exact zero (Issue #967).
    pub f32_underflow_is_zero: bool,
    /// Caller-marked temporary probe edges, matched by `(from, to, role)`.
    /// A `Standard` role key matches only untyped edges, and a key matching
    /// no edge is ignored (the `frozenSynapses` precedent). A probe at exact
    /// zero is removed even where the summed-activation guards below would
    /// keep it — the caller declares the edge temporary and owns the removal.
    /// The guards that still apply to probes: a zero term into an aggregate
    /// that counts it stays, a typed probe stays (`0 × ±∞` is `NaN`, and the
    /// role rule above is the only owner of role edges), and the last edge of
    /// an `IF` role stays (validation rule 12).
    pub probe_edges: Vec<SynapseKey>,
}

/// Whether a weight is an exact-zero candidate under the given options.
///
/// `+0.0` and `-0.0` compare equal to `0.0`; with
/// [`NarrowZeroWeightOptions::f32_underflow_is_zero`] a finite weight that
/// rounds to `±0.0` as an `f32` is one too. Non-finite weights are never
/// candidates here — the pass drops them through its separate repair branch.
fn is_exact_zero(weight: f64, options: &NarrowZeroWeightOptions) -> bool {
    weight == 0.0 || (options.f32_underflow_is_zero && weight.is_finite() && (weight as f32) == 0.0)
}

/// How a role edge's source activates, for the exact-zero rule.
///
/// A `±0.0` weight times a **finite** activation is `±0.0` and adds nothing
/// to the role's sum, but `0 × ±∞` is `NaN`, so a zero edge is only redundant
/// when its source's activation is provably finite:
///
/// - [`Input`](Self::Input) — observations are finite under the family data
///   contract the untyped half of this pass already assumes;
/// - [`Constant`](Self::Constant) — validation rule 8 keeps every non-input
///   bias finite, and a constant neuron activates to exactly its bias;
/// - [`Unbounded`](Self::Unbounded) — a hidden or output neuron whose sum or
///   squash can leave the finite range (an `IDENTITY` sum is unbounded, `EXP`
///   overflows); its zero edge stays because `0 × a` is not provably zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZeroEdgeSource {
    /// An input neuron — finite by the family data contract.
    Input,
    /// A constant neuron — finite by validation rule 8.
    Constant,
    /// A hidden or output neuron — not provably finite.
    Unbounded,
}

/// Which exact-zero edges of one `IF` role the canonical rule drops.
///
/// `role` lists the role's inbound edges as `(source kind, weight)` pairs in
/// listing order. An edge is dropped when its weight is finite and exactly
/// zero (`+0.0` and `-0.0` identically), its source is an input or a constant,
/// and the role keeps at least one other edge. When **every** edge qualifies,
/// the last qualifying edge in listing order stays — validation rule 12
/// requires one edge of each role, and neither this rule nor the pass that
/// applies it repairs one back into existence. The returned indices ascend,
/// matching listing order, so callers can remove in place without reordering.
///
/// This is the single owner of the decision:
/// [`prune_zero_weight_synapses`] applies it creature-wide, and producers
/// call it per role before emitting, so a redundant edge is never built
/// (NEAT-AI-Forests #160).
///
/// # Examples
///
/// ```
/// use neat_core::{ZeroEdgeSource, redundant_zero_role_edges};
///
/// // A unity-constant threshold edge of weight -0.0 beside a live input
/// // term: the zero edge is redundant and goes (index 1).
/// let role = [
///     (ZeroEdgeSource::Input, 1.0),
///     (ZeroEdgeSource::Constant, -0.0),
/// ];
/// assert_eq!(redundant_zero_role_edges(&role), vec![1]);
///
/// // Nothing but removable zeros: the last one in order is the required
/// // role edge and stays.
/// let all_zero = [
///     (ZeroEdgeSource::Input, 0.0),
///     (ZeroEdgeSource::Constant, -0.0),
/// ];
/// assert_eq!(redundant_zero_role_edges(&all_zero), vec![0]);
/// ```
#[must_use]
pub fn redundant_zero_role_edges(role: &[(ZeroEdgeSource, f64)]) -> Vec<usize> {
    redundant_zero_role_edges_with(role, &NarrowZeroWeightOptions::default())
}

/// [`redundant_zero_role_edges`] under narrow options: with
/// [`NarrowZeroWeightOptions::f32_underflow_is_zero`] a finite weight that
/// underflows `f32` counts as the exact zero it is at activation time.
#[must_use]
pub fn redundant_zero_role_edges_with(
    role: &[(ZeroEdgeSource, f64)],
    options: &NarrowZeroWeightOptions,
) -> Vec<usize> {
    let removable = |edge: &&(ZeroEdgeSource, f64)| {
        let (kind, weight) = **edge;
        weight.is_finite()
            && is_exact_zero(weight, options)
            && matches!(kind, ZeroEdgeSource::Input | ZeroEdgeSource::Constant)
    };
    let mut drops: Vec<usize> = role
        .iter()
        .enumerate()
        .filter_map(|(i, edge)| removable(&edge).then_some(i))
        .collect();
    // A role may not end up empty: keep its last qualifying zero edge.
    if drops.len() == role.len() {
        drops.pop();
    }
    drops
}

/// Result of [`prune_zero_weight_synapses`].
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroWeightPrune {
    /// The creature after the pass. Equal to the input when nothing was removed.
    pub creature: CreatureExport,
    /// Exact-zero synapses removed: the untyped rule (Issue #777) plus the
    /// role-aware rule (Issue #893).
    ///
    /// Does not count a zero edge that a guard kept, and does not count
    /// non-finite weights.
    pub removed_zero_synapses: usize,
    /// Non-finite weights dropped.
    ///
    /// This is the repair branch already inside TypeScript
    /// `pruneZeroWeightSynapses` (`Number.isFinite` fails, the row goes),
    /// including typed rows and the last inbound edge of an output. It is not
    /// an algebraic rewrite: a non-finite weight was never a defined forward
    /// pass.
    pub repaired_non_finite: usize,
}

impl ZeroWeightPrune {
    /// `true` when either the exact-zero rule or the non-finite repair removed
    /// a synapse.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.removed_zero_synapses > 0 || self.repaired_non_finite > 0
    }
}

/// Drop exact-zero synapses, keeping the TypeScript guards and adding the
/// Issue #893 role-aware rule.
///
/// The untyped rule removes a synapse whose weight is finite and exactly zero,
/// whose target is not an `IF` neuron or an aggregate whose result depends on
/// a zero term (`MINIMUM`, `MAXIMUM`; Issue #823). Further
/// guards keep a row that would otherwise qualify:
///
/// - a zero edge into one of those aggregates stays, because the forward pass
///   counts the term. Every point-wise squash still drops it;
/// - a role (`condition`, `positive`, `negative`, or any other non-empty
///   `type`) stays — **unless** the role-aware rule removes it: an exact
///   `±0.0` role edge into an `IF` target drops when its source is an input
///   or a constant and its role keeps another edge. See
///   [`redundant_zero_role_edges`] for the shared decision, including the
///   last-role-edge guard;
/// - the first exact-zero untyped inbound of an output stays when that output
///   would otherwise have no inbound left. Outputs are part of the declared
///   width and must keep a structural inbound, matching `Creature.fix()`;
/// - the same holds for a neuron read through a back edge, an outward edge into
///   a target listed at or before it (Issue #815). Cleanup refuses to fold such
///   a neuron into a constant, so it needs an inbound edge to stay valid, and
///   dropping its last one would only have cleanup add it back. This departs
///   from the frozen TypeScript, which ignores listing order.
///
/// Non-finite weights are removed unconditionally, before those guards. An
/// empty `type` is untyped, matching JavaScript's falsy check.
///
/// The pass is idempotent. It does not reorder surviving synapses, rewrite
/// weights, or remove neurons. On a no-op the returned creature compares equal
/// to the input, memetic record included.
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, prune_zero_weight_synapses};
///
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![NeuronExport {
///         id: None,
///         neuron_type: "output".to_string(),
///         uuid: "output-0".to_string(),
///         bias: 0.0,
///         squash: Some("IDENTITY".to_string()),
///         frozen: None,
///     }],
///     synapses: vec![
///         SynapseExport {
///             from_uuid: "input-0".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 1.0,
///             synapse_type: None,
///             frozen: None,
///         },
///         SynapseExport {
///             from_uuid: "input-0".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 0.0,
///             synapse_type: None,
///             frozen: None,
///         },
///     ],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let pruned = prune_zero_weight_synapses(&creature);
/// assert_eq!(pruned.removed_zero_synapses, 1);
/// assert_eq!(pruned.creature.synapses.len(), 1);
/// assert_eq!(pruned.creature.synapses[0].weight, 1.0);
/// ```
#[must_use]
pub fn prune_zero_weight_synapses(creature: &CreatureExport) -> ZeroWeightPrune {
    prune_zero_weight_synapses_with(creature, &NarrowZeroWeightOptions::default())
}

/// [`prune_zero_weight_synapses`] under narrow options (Issue #967): the
/// `exactZero` compact mode's first pass.
///
/// [`NarrowZeroWeightOptions::f32_underflow_is_zero`] widens the zero
/// criterion to finite weights that read as `±0.0` in the `f32` activation
/// runtime. [`NarrowZeroWeightOptions::probe_edges`] marks caller-owned
/// temporary probes: a marked untyped edge still at zero is removed even when
/// the output / late-read last-inbound guard kept it, because a zero term adds
/// nothing to a sum and the caller declared the edge temporary. A marked edge
/// into an aggregate that counts zero terms (`MINIMUM` / `MAXIMUM`)
/// stays — removing it would change the aggregate — and a typed edge stays:
/// role edges are the role rule's alone (`0 × ±∞` is `NaN`, and rule 12 keeps
/// the last edge of each role). A probe key matching no edge is ignored.
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// rewrite that would break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
#[must_use]
pub fn prune_zero_weight_synapses_with(
    creature: &CreatureExport,
    options: &NarrowZeroWeightOptions,
) -> ZeroWeightPrune {
    crate::compact_creature::frozen_direct_infallible(creature, None, |_| {
        prune_zero_weight_synapses_with_unchecked(creature, options)
    })
}

/// [`prune_zero_weight_synapses_with`] without the direct-call frozen check,
/// for compaction and the `exactZero` mode, which narrow under their own gate
/// (Issue #964).
pub(crate) fn prune_zero_weight_synapses_with_unchecked(
    creature: &CreatureExport,
    options: &NarrowZeroWeightOptions,
) -> ZeroWeightPrune {
    let zero_term_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| {
            parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
                .is_ok_and(a_zero_term_counts)
        })
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    // Neurons that keep a structural inbound: outputs, and any neuron read through a
    // back edge (Issue #815), which cleanup would otherwise have to feed again.
    let position = listing_positions(creature);
    // Index the same late-read predicate once instead of rescanning every edge
    // for each neuron. Unknown destinations remain late reads, as before.
    let read_late: HashSet<&str> = creature
        .synapses
        .iter()
        .filter(|synapse| !is_forward_edge(&position, synapse))
        .map(|synapse| synapse.from_uuid.as_str())
        .collect();
    let keeps_inbound: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "output" || read_late.contains(neuron.uuid.as_str()))
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    // Role-aware removal (Issue #893): group each `IF` target's typed role
    // edges in listing order and apply the shared decision. An untyped edge
    // into an `IF` feeds the positive sum, so it joins the positive bucket as
    // a [`ZeroEdgeSource::Unbounded`] entry — it counts towards the role's
    // survival but is never itself this rule's to drop.
    //
    // Inputs are wire neurons: they never appear in `creature.neurons`, so
    // their kind comes from the declared width, not the neuron list.
    let input_uuids: HashSet<String> = (0..creature.input).map(|i| format!("input-{i}")).collect();
    let source_kind: HashMap<&str, ZeroEdgeSource> = creature
        .neurons
        .iter()
        .map(|neuron| {
            (
                neuron.uuid.as_str(),
                match neuron.neuron_type.as_str() {
                    "input" => ZeroEdgeSource::Input,
                    "constant" => ZeroEdgeSource::Constant,
                    _ => ZeroEdgeSource::Unbounded,
                },
            )
        })
        .collect();
    let kind_of = |uuid: &str| {
        if input_uuids.contains(uuid) {
            ZeroEdgeSource::Input
        } else {
            source_kind
                .get(uuid)
                .copied()
                .unwrap_or(ZeroEdgeSource::Unbounded)
        }
    };
    let if_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| {
            parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
                .is_ok_and(|squash| squash == SquashType::If)
        })
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    // Per target: condition, positive, negative buckets of
    // `(synapse index, source kind, weight)`.
    type RoleBuckets = [Vec<(usize, ZeroEdgeSource, f64)>; 3];
    let mut if_roles: HashMap<&str, RoleBuckets> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        if !if_targets.contains(synapse.to_uuid.as_str()) {
            continue;
        }
        let kind = kind_of(&synapse.from_uuid);
        // Only the three known role strings are this rule's to drop. An
        // untyped (or unknown-type) edge feeds the positive sum and joins
        // that bucket as an unbounded survivor — it is never removed here.
        let (bucket, kind) = match synapse.synapse_type.as_deref() {
            Some("condition") => (0, kind),
            Some("negative") => (2, kind),
            Some("positive") => (1, kind),
            _ => (1, ZeroEdgeSource::Unbounded),
        };
        let entry = (index, kind, synapse.weight);
        match bucket {
            0 => if_roles.entry(synapse.to_uuid.as_str()).or_default()[0].push(entry),
            2 => if_roles.entry(synapse.to_uuid.as_str()).or_default()[2].push(entry),
            _ => if_roles.entry(synapse.to_uuid.as_str()).or_default()[1].push(entry),
        }
    }
    let mut role_drop: HashSet<usize> = HashSet::new();
    for buckets in if_roles.values() {
        for bucket in buckets {
            let decision = redundant_zero_role_edges_with(
                &bucket
                    .iter()
                    .map(|(_, kind, weight)| (*kind, *weight))
                    .collect::<Vec<_>>(),
                options,
            );
            for dropped in decision {
                role_drop.insert(bucket[dropped].0);
            }
        }
    }

    let mut kept_inbound: HashMap<&str, usize> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        if !synapse.weight.is_finite() {
            continue;
        }
        if always_keep(synapse, &zero_term_targets, options) && !role_drop.contains(&index) {
            *kept_inbound.entry(synapse.to_uuid.as_str()).or_insert(0) += 1;
        }
    }

    let mut preserved_output_zero: HashSet<&str> = HashSet::new();
    let mut kept = Vec::with_capacity(creature.synapses.len());
    let mut removed_zero_synapses = 0usize;
    let mut repaired_non_finite = 0usize;

    for (index, synapse) in creature.synapses.iter().enumerate() {
        if !synapse.weight.is_finite() {
            repaired_non_finite += 1;
            continue;
        }
        if role_drop.contains(&index) {
            // A redundant `±0.0` role edge (Issue #893). An `IF` target keeps
            // one edge per role by rule 12, so the inbound guards below never
            // apply to it.
            removed_zero_synapses += 1;
            continue;
        }
        if always_keep(synapse, &zero_term_targets, options) {
            kept.push(synapse.clone());
            continue;
        }
        // Finite, exactly zero, untyped, and not aimed at a neuron where a zero term counts.
        if keeps_inbound.contains(synapse.to_uuid.as_str()) {
            let inbound = kept_inbound
                .get(synapse.to_uuid.as_str())
                .copied()
                .unwrap_or(0);
            if inbound == 0 && preserved_output_zero.insert(synapse.to_uuid.as_str()) {
                kept.push(synapse.clone());
                continue;
            }
        }
        removed_zero_synapses += 1;
    }

    // Caller-marked temporary probes (Issue #967): an untyped probe still at
    // exact zero is removed even where the last-inbound guard above kept it.
    // Typed edges are the role rule's alone, and a zero term into an aggregate
    // that counts it stays — see [`NarrowZeroWeightOptions::probe_edges`].
    if !options.probe_edges.is_empty() && !kept.is_empty() {
        kept.retain(|synapse| {
            if synapse
                .synapse_type
                .as_deref()
                .is_some_and(|role| !role.is_empty())
            {
                return true;
            }
            if zero_term_targets.contains(synapse.to_uuid.as_str()) {
                return true;
            }
            if !is_exact_zero(synapse.weight, options) {
                return true;
            }
            let marked = options.probe_edges.iter().any(|key| {
                key.from_uuid == synapse.from_uuid
                    && key.to_uuid == synapse.to_uuid
                    && key.role == parse_synapse_type(synapse.synapse_type.as_deref())
            });
            if marked {
                removed_zero_synapses += 1;
                false
            } else {
                true
            }
        });
    }

    if removed_zero_synapses == 0 && repaired_non_finite == 0 {
        return ZeroWeightPrune {
            creature: creature.clone(),
            removed_zero_synapses,
            repaired_non_finite,
        };
    }

    let mut pruned = creature.clone();
    pruned.synapses = kept;
    pruned.prune_memetic();
    ZeroWeightPrune {
        creature: pruned,
        removed_zero_synapses,
        repaired_non_finite,
    }
}

/// TypeScript `shouldAlwaysKeep`: non-zero, typed, or targeting an `IF`, plus
/// targeting a `MINIMUM` or `MAXIMUM` neuron (`HYPOTv2` is an unknown name
/// since Issue #830, `MEAN` since Issue #977).
///
/// A typed `±0.0` edge into an `IF` may still go: the role-aware rule
/// (Issue #893) drops it by the shared [`redundant_zero_role_edges`]
/// decision, which [`prune_zero_weight_synapses`] applies ahead of this guard.
///
/// The aggregates are a departure from TypeScript, which only guards `IF`
/// (Issue #823).
///
/// The caller has already excluded non-finite weights. `-0` compares equal to
/// `0`, so it is not kept here.
fn always_keep(
    synapse: &crate::creature::SynapseExport,
    zero_term_targets: &HashSet<&str>,
    options: &NarrowZeroWeightOptions,
) -> bool {
    if !is_exact_zero(synapse.weight, options) {
        return true;
    }
    if is_typed(synapse) {
        return true;
    }
    zero_term_targets.contains(synapse.to_uuid.as_str())
}

/// JavaScript treats `""` as untyped (`if (s.type)` is false). Any other
/// `type` string is a role and must stay — except a `±0.0` condition,
/// positive or negative edge into an `IF`, which the role-aware rule
/// (Issue #893) may drop.
fn is_typed(synapse: &crate::creature::SynapseExport) -> bool {
    matches!(synapse.synapse_type.as_deref(), Some(role) if !role.is_empty())
}

/// Whether a zero-weight term changes this squash's result, so its synapse stays.
///
/// - `If` reads the edge's role, so the row is structural.
/// - `Minimum` and `Maximum` take the extreme over every term, and a `0` term
///   can be that extreme.
/// - `Mean` divides by the inward edge count, so a zero term moves the mean
///   towards zero.
///
/// Point-wise squashes see only the weighted sum, so they are not listed.
#[allow(deprecated)] // #978: the aggregate list names the deprecated Mean variant
fn a_zero_term_counts(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::If | SquashType::Minimum | SquashType::Maximum | SquashType::Mean
    )
}

impl crate::compact_creature::DirectRewrite for ZeroWeightPrune {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            removed_zero_synapses: 0,
            repaired_non_finite: 0,
        }
    }
}
