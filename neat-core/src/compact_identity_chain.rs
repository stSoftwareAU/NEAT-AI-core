//! Exact IDENTITY relay fold (Issue #779).
//!
//! Ports the chain fold of NEAT-AI `buildSafeCompact`
//! (`src/compact/CompactCreature.ts`, pinned revision
//! `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`, TypeScript step 2). A hidden
//! IDENTITY neuron with one inbound and one outbound synapse is a pure relay of
//! an IDENTITY neuron feeding a summing consumer:
//!
//! ```text
//! relay    = b + w_in * x                   (IDENTITY of its single input)
//! consumer += w_out * relay
//!          = w_out * b + (w_in * w_out) * x
//! ```
//!
//! so the relay disappears into one synapse of weight `w_in * w_out` from the
//! relay's source to the consumer, plus `w_out * b` on the consumer's bias.
//!
//! **One fold per call.** TypeScript's loop carries a `break` after the first
//! fold (its comment says "restart", but the loop is not restarted), so exactly
//! one neuron folds per pass. This port keeps that parity: a chain of several
//! relays folds one neuron per call, and the caller decides whether to call
//! again.
//!
//! The fold applies only when every condition below holds. The bullets not
//! marked as a departure are the TypeScript guards; the rest are deliberate,
//! stricter departures.
//!
//! - the neuron is `hidden`, with exactly one inbound and one outbound synapse;
//! - the consumer is listed and its squash is not an aggregate (an aggregate
//!   reads each input on its own, so the sum identity above does not hold), and
//!   neither synapse carries a role (`type`), because the merged synapse is
//!   plain and would strip it;
//! - the source is a **listed** IDENTITY neuron (the TypeScript rule), or, as a
//!   departure, an observation input under the exact subset in
//!   [Observation-fed relays](#observation-fed-relays-issue-864) below
//!   (TypeScript looks the source up in the neuron map and skips on a miss);
//! - the relay carries exactly `IDENTITY`, and so does a listed source;
//! - neither synapse is a self loop;
//! - the source is not already wired to the consumer by an untyped synapse
//!   (TypeScript skips the fold rather than sum two edges);
//! - the merged weight and the new consumer bias are finite. TypeScript asserts
//!   and throws; here the neuron is skipped and the creature is unchanged;
//! - *(departure, Issue #815)* listing order is `source < relay < consumer`. A
//!   back edge reads the previous tick's value, and the merged edge would read
//!   the source one tick late instead of two, which is not the same pass;
//! - *(departure, Issue #814)* neither the relay nor the consumer reaches an
//!   `IF` condition. The `f32` forward pass forms `w_out * (b + w_in * x)` while
//!   the fold forms `(w_in * w_out) * x + w_out * b`; the two can differ by an
//!   ulp, which can flip an `IF` selector sitting at zero;
//! - *(departure)* neither the relay nor the consumer is, or reaches, a
//!   discontinuous squash (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`,
//!   `LogSigmoid` or `TAN`, see `SquashType::is_discontinuous`). Those jump at
//!   a point an `f32` ulp can straddle, so the same one-ulp difference moves
//!   their output between levels (at an input of zero for `STEP`).
//!
//! ## Observation-fed relays (Issue #864)
//!
//! A relay fed directly by `input-N` folds only for a provably bit-exact
//! subset. Admission requires all of: `N < creature.input` in canonical form;
//! an inbound weight of exactly `+1` or `-1`; no existing synapse of any type
//! from that observation to the consumer; a finite merged weight; a term order
//! that survives cleanup's sort (see below); and one of the two relay shapes
//! below. The shared guards (ordering, `IF`, discontinuous
//! squash, self loop, roles, aggregate consumer) still apply.
//!
//! - **A relay bias of `-0`** (bit pattern `0x8000_0000` in `f32`). Any
//!   consumer.
//! - **A relay bias of `+0`**, only when the relay's outgoing synapse is the
//!   consumer's **only** inbound synapse and the consumer bias is not `-0` in
//!   `f32`.
//!
//! **Proof.** The relay computes `b + (+/-1) * x`. Multiplying by `+/-1` is
//! exact, so the relay's value is `+/-x` for every finite `x` and the IDENTITY
//! limit leaves it unchanged. With `b = -0` the add is exact **including the
//! sign of a zero** (`-0 + y = y` for every `y`, `-0 + +0 = +0`, `-0 + -0 = -0`),
//! so the relay is bit-for-bit `+/-x`. The consumer's term `w_out * relay` and
//! the merged term `(+/-w_out) * x` are then the same `f32` product in every
//! kernel (scalar, SIMD lanes, FMA), and the merged edge takes the **outgoing
//! edge's slot** so every kernel's summation order is unchanged. Nothing else is
//! needed: the accumulator's state does not matter.
//!
//! **Term order survives the Safe pipeline.** Keeping the slot only holds for
//! this primitive. `compact_creature` finishes with
//! `cleanup_creature`, which sorts a target's synapses by source index
//! (observations first, then the neurons in canonical `constant`, `hidden`,
//! `output` order), and an `f32` sum is not associative: `(16777216 + 1) -
//! 16777216` is `0` while `(1 + -16777216) + 16777216` is `1`. The merged edge
//! sorts at the observation's index, **earlier** than the relay's, so it would
//! overtake every other term whose source index lies between the two. The fold
//! is therefore admitted only when each other synapse into the consumer comes
//! from an observation with a lower index than the relay's (it sorts before
//! both), or from a listed `hidden` / `output` neuron placed after the relay
//! (it sorts after both, since hidden neurons keep their relative order and a
//! `constant` would move ahead of the relay). Anything else is refused.
//!
//! With `b = +0` the relay turns an `x` of `-0` into `+0`
//! (`+0 + -0 = +0`), so the two terms can differ **in the sign of a zero**, and
//! only then. That sign changes a sum only when the accumulator holding the
//! term is `-0` at that point. A bias of `-0` is one way to reach that state, but
//! not the only one: an FMA kernel rounds an exact tiny negative result
//! (an underflowing product, or a product that cancels a subnormal bias) to
//! `-0`, so **any earlier term of a fan-in consumer** can leave the accumulator
//! at `-0` for a suitable finite input. Only a consumer whose sole term is the
//! relay's has no earlier term: its sum is `bias + term`, which for a `bias`
//! that is not `-0` is the same bits whichever zero the term is (`+0 + +/-0 = +0`,
//! and a non-zero bias absorbs a zero). Hence both conditions of the second
//! shape.
//!
//! **Domain.** Exact for every finite observation. A NaN or infinite
//! observation is outside the contract (the relay's limit maps NaN to 0 and
//! `+/-inf` to `+/-f32::MAX`, which the consumer does not reproduce), the same
//! finite-observation assumption the zero-weight prune already makes when it
//! drops a `0 * x` input edge.
//!
//! **Refused, with reason.** A non-unit inbound weight (relay overflow clamp and
//! subnormal rounding, see `tests/compact_input_relay_boundaries.rs`); a
//! non-zero relay bias (`b + x` rounds); a `+0` relay into a fan-in consumer or
//! one with a `-0` bias (zero-sign divergence above); an existing direct edge
//! (merging re-associates the sum); and fan-in or fan-out relays (only
//! one-in/one-out relays fold, so a fold always removes one neuron and one net
//! synapse and never increases growth).
//!
//! For a listed source the new synapse is appended at the **end** of `synapses`, as TypeScript
//! pushes it. [`fold_identity_chain_with_tags`] merges the original edges' tags
//! onto the replacement through a metadata sidecar. The
//! memetic record is trimmed with [`CreatureExport::prune_memetic`].

use std::collections::HashMap;

use crate::compact_constant_fold::{
    listing_positions, reaches_discontinuous_squash, reaches_if_condition,
};
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, canonical_input_index, parse_squash_name,
};

/// Result of [`fold_identity_chain`].
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityChainFold {
    /// The creature after the pass. Equal to the input when nothing folded.
    pub creature: CreatureExport,
    /// UUID of the relay neuron that was folded away, if any.
    pub removed_neuron: Option<String>,
}

impl IdentityChainFold {
    /// `true` when a relay neuron was folded.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.removed_neuron.is_some()
    }
}

/// The observation-specific conditions of the exact subset (Issue #864).
///
/// `consumer_inbound` is the number of synapses into `consumer`, the relay's
/// outgoing one included. A relay bias of `-0` makes the relay bit-for-bit `+/-x`
/// and admits any consumer; a bias of `+0` normalises an `x` of `-0` to `+0`, so
/// it is admitted only where the consumer's sum is `bias + term` and the bias is
/// not `-0`. See the module docs for the full proof and the finite-observation
/// domain.
fn exact_observation_relay(
    creature: &CreatureExport,
    incoming: &SynapseExport,
    relay: &NeuronExport,
    consumer: &NeuronExport,
    consumer_inbound: usize,
) -> bool {
    let unit_input = canonical_input_index(&incoming.from_uuid)
        .is_some_and(|index| index < creature.input as usize)
        && incoming.weight.abs() == 1.0;
    if !unit_input {
        return false;
    }
    if relay.bias.to_bits() == (-0.0f64).to_bits() {
        return true;
    }
    relay.bias == 0.0
        && consumer_inbound == 1
        && (consumer.bias as f32).to_bits() != (-0.0f32).to_bits()
}

/// Whether the merged edge keeps its place among the consumer's terms once
/// cleanup sorts the synapses by source index (Issue #864).
///
/// The relay's outgoing synapse (`out_index`) is the term being replaced. Every
/// other synapse into `consumer` must sort on the same side of the relay and of
/// the observation `from`: an observation of a lower index sorts before both, a
/// listed `hidden` / `output` neuron placed after the relay sorts after both.
/// Any other source (a higher-index observation, an earlier neuron, a
/// `constant`, an unlisted one) lets the sort move the merged term past it, and
/// the `f32` sum is not associative. An existing edge from `from` itself is not
/// judged here: the direct-edge guard in [`fold_identity_chain`] refuses it.
fn keeps_canonical_term_order(
    creature: &CreatureExport,
    by_uuid: &HashMap<&str, &NeuronExport>,
    position: &HashMap<String, usize>,
    from: &str,
    relay: &NeuronExport,
    consumer: &NeuronExport,
    out_index: usize,
) -> bool {
    let Some(observation) = canonical_input_index(from) else {
        return false;
    };
    creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(index, synapse)| {
            *index != out_index && synapse.to_uuid == consumer.uuid && synapse.from_uuid != from
        })
        .all(|(_, synapse)| {
            if let Some(index) = canonical_input_index(&synapse.from_uuid) {
                return index < observation;
            }
            by_uuid
                .get(synapse.from_uuid.as_str())
                .is_some_and(|source| {
                    matches!(source.neuron_type.as_str(), "hidden" | "output")
                        && position[source.uuid.as_str()] > position[relay.uuid.as_str()]
                })
        })
}

/// Fold at most one IDENTITY relay into its consumer. See the module docs for
/// the rule and every guard.
///
/// Neurons are tried in listing order and the first that qualifies is folded.
/// The pass does not repeat. On a no-op the returned creature is a clone of the
/// input.
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, fold_identity_chain};
///
/// let hidden = |uuid: &str| NeuronExport {
///     id: None,
///     neuron_type: "hidden".to_string(),
///     uuid: uuid.to_string(),
///     bias: 0.0,
///     squash: Some("IDENTITY".to_string()),
///     tags: None,
///     frozen: None,
/// };
/// let edge = |from: &str, to: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: to.to_string(),
///     weight,
///     synapse_type: None,
///     frozen: None,
/// };
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![
///         hidden("a"),
///         hidden("b"),
///         NeuronExport { neuron_type: "output".to_string(), ..hidden("output-0") },
///     ],
///     synapses: vec![
///         edge("input-0", "a", 1.5),
///         edge("a", "b", 2.0),
///         edge("b", "output-0", 0.5),
///     ],
///     semantic_version: None,
///     forward_only: false,
///     memetic: None,
/// };
/// let folded = fold_identity_chain(&creature);
/// assert_eq!(folded.removed_neuron.as_deref(), Some("b"));
/// // 2.0 * 0.5 = 1.0 from `a` straight to the output.
/// assert_eq!(folded.creature.synapses.len(), 2);
/// assert_eq!(folded.creature.synapses[1].from_uuid, "a");
/// assert_eq!(folded.creature.synapses[1].weight, 1.0);
/// ```
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// frozen candidate is skipped, and a rewrite that would still break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
#[must_use]
pub fn fold_identity_chain(creature: &CreatureExport) -> IdentityChainFold {
    crate::compact_creature::frozen_direct_infallible(creature, None, |tags| {
        fold_identity_chain_impl(creature, tags)
    })
}

/// The same canonical rewrite, preserving tag metadata at each rewritten edge.
///
/// Honours the frozen-topology rule like [`fold_identity_chain`], over the
/// tags' frozen sets as well as the struct marks.
pub fn fold_identity_chain_with_tags(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> IdentityChainFold {
    crate::compact_creature::frozen_direct_infallible(creature, Some(tags), |tags| {
        fold_identity_chain_impl(creature, tags)
    })
}

/// [`fold_identity_chain_with_tags`] without the direct-call frozen check, for
/// compaction, which narrows under its own gate (Issue #964).
pub(crate) fn fold_identity_chain_with_tags_unchecked(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> IdentityChainFold {
    fold_identity_chain_impl(creature, Some(tags))
}

fn fold_identity_chain_impl(
    creature: &CreatureExport,
    mut tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> IdentityChainFold {
    let position = listing_positions(creature);
    let by_uuid: HashMap<&str, &NeuronExport> = creature
        .neurons
        .iter()
        .map(|neuron| (neuron.uuid.as_str(), neuron))
        .collect();
    let reaching = reaches_if_condition(creature);
    let reaching_discontinuous = reaches_discontinuous_squash(creature);

    // One pass: per uuid, (count, index of the first synapse) in each direction.
    let mut inbound: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut outbound: HashMap<&str, (usize, usize)> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        inbound
            .entry(synapse.to_uuid.as_str())
            .or_insert((0, index))
            .0 += 1;
        outbound
            .entry(synapse.from_uuid.as_str())
            .or_insert((0, index))
            .0 += 1;
    }

    for neuron in &creature.neurons {
        if neuron.neuron_type != "hidden" {
            continue;
        }
        let Some(&(1, in_index)) = inbound.get(neuron.uuid.as_str()) else {
            continue;
        };
        let Some(&(1, out_index)) = outbound.get(neuron.uuid.as_str()) else {
            continue;
        };
        let incoming = &creature.synapses[in_index];
        let outgoing = &creature.synapses[out_index];

        if incoming.synapse_type.is_some() || outgoing.synapse_type.is_some() {
            continue;
        }
        if incoming.from_uuid == neuron.uuid || outgoing.to_uuid == neuron.uuid {
            continue;
        }
        // Issue #964: folding removes both edges and adds one between the
        // neighbours, so a frozen neighbourhood is passed over.
        if tags
            .as_deref()
            .is_some_and(|tags| tags.neighbourhood_frozen(neuron, [incoming, outgoing]))
        {
            continue;
        }
        let Some(&to) = by_uuid.get(outgoing.to_uuid.as_str()) else {
            continue;
        };
        let consumer_sums = to
            .squash
            .as_deref()
            .and_then(|name| parse_squash_name(name).ok())
            .is_some_and(|squash| !squash.is_aggregate());
        if !consumer_sums {
            continue;
        }
        if neuron.squash.as_deref() != Some("IDENTITY") {
            continue;
        }
        let source = by_uuid.get(incoming.from_uuid.as_str()).copied();
        match source {
            Some(from) => {
                if from.squash.as_deref() != Some("IDENTITY")
                    || !(position[from.uuid.as_str()] < position[neuron.uuid.as_str()]
                        && position[neuron.uuid.as_str()] < position[to.uuid.as_str()])
                {
                    continue;
                }
            }
            None => {
                if !exact_observation_relay(
                    creature,
                    incoming,
                    neuron,
                    to,
                    inbound.get(to.uuid.as_str()).map_or(0, |entry| entry.0),
                ) || position[neuron.uuid.as_str()] >= position[to.uuid.as_str()]
                    || !keeps_canonical_term_order(
                        creature,
                        &by_uuid,
                        &position,
                        &incoming.from_uuid,
                        neuron,
                        to,
                        out_index,
                    )
                {
                    continue;
                }
            }
        }
        if reaching.contains(&to.uuid) || reaching.contains(&neuron.uuid) {
            continue;
        }
        if reaching_discontinuous.contains(&to.uuid)
            || reaching_discontinuous.contains(&neuron.uuid)
        {
            continue;
        }
        let already_wired = creature.synapses.iter().any(|s| {
            s.from_uuid == incoming.from_uuid
                && s.to_uuid == to.uuid
                && (source.is_none() || matches!(s.synapse_type.as_deref(), None | Some("")))
        });
        if already_wired {
            continue;
        }
        let combined = incoming.weight * outgoing.weight;
        // Issue #908: a product that cancels to exactly zero must not be
        // manufactured as a zero-weight edge; the fold declines.
        if combined == 0.0 {
            continue;
        }
        if source.is_none() {
            if !combined.is_finite() {
                continue;
            }
            // Exact observation relay: the merged edge takes the outgoing
            // edge's slot and the consumer's bias is untouched.
            let mut folded = creature.clone();
            folded.synapses[out_index] = SynapseExport {
                from_uuid: incoming.from_uuid.clone(),
                to_uuid: to.uuid.clone(),
                weight: combined,
                synapse_type: None,
                frozen: None,
            };
            if let Some(tags) = tags.as_deref_mut() {
                tags.merge_synapses(&folded.synapses[out_index], &[incoming, outgoing]);
            }
            folded.synapses.remove(in_index);
            folded.neurons.retain(|n| n.uuid != neuron.uuid);
            folded.prune_memetic();
            if let Some(tags) = tags {
                tags.retain_for(&folded);
            }
            return IdentityChainFold {
                creature: folded,
                removed_neuron: Some(neuron.uuid.clone()),
            };
        }
        let consumer_bias = to.bias + outgoing.weight * neuron.bias;
        if !combined.is_finite() || !consumer_bias.is_finite() {
            continue;
        }

        let mut folded = creature.clone();
        if let Some(target) = folded.neurons.iter_mut().find(|n| n.uuid == to.uuid) {
            target.bias = consumer_bias;
        }
        let mut index = 0usize;
        folded.synapses.retain(|_| {
            let keep = index != in_index && index != out_index;
            index += 1;
            keep
        });
        folded.synapses.push(SynapseExport {
            from_uuid: incoming.from_uuid.clone(),
            to_uuid: to.uuid.clone(),
            weight: combined,
            synapse_type: None,
            frozen: None,
        });
        if let Some(tags) = tags.as_deref_mut() {
            tags.merge_synapses(
                folded.synapses.last().expect("just pushed"),
                &[incoming, outgoing],
            );
        }
        folded.neurons.retain(|n| n.uuid != neuron.uuid);
        folded.prune_memetic();
        if let Some(tags) = tags {
            tags.retain_for(&folded);
        }
        return IdentityChainFold {
            creature: folded,
            removed_neuron: Some(neuron.uuid.clone()),
        };
    }

    IdentityChainFold {
        creature: creature.clone(),
        removed_neuron: None,
    }
}

impl crate::compact_creature::DirectRewrite for IdentityChainFold {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            removed_neuron: None,
        }
    }
}
