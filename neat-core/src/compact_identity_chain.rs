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
//! - the source is a **listed** neuron. A relay fed straight by an observation
//!   input is not folded, because an input is not in `neurons` (TypeScript
//!   looks it up in the neuron map and skips on a miss);
//! - the source and the relay both carry exactly `IDENTITY`;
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
//! The new synapse is appended at the **end** of `synapses`, as TypeScript
//! pushes it. Synapse **tags** are not carried by
//! [`CreatureExport`], so tag merging stays on the TypeScript adapter. The
//! memetic record is trimmed with [`CreatureExport::prune_memetic`].

use std::collections::HashMap;

use crate::compact_constant_fold::{
    listing_positions, reaches_discontinuous_squash, reaches_if_condition,
};
use crate::creature::{CreatureExport, NeuronExport, SynapseExport, parse_squash_name};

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
/// };
/// let edge = |from: &str, to: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: to.to_string(),
///     weight,
///     synapse_type: None,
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
#[must_use]
pub fn fold_identity_chain(creature: &CreatureExport) -> IdentityChainFold {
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
        let Some(&from) = by_uuid.get(incoming.from_uuid.as_str()) else {
            continue;
        };
        if from.squash.as_deref() != Some("IDENTITY")
            || neuron.squash.as_deref() != Some("IDENTITY")
        {
            continue;
        }
        if !(position[from.uuid.as_str()] < position[neuron.uuid.as_str()]
            && position[neuron.uuid.as_str()] < position[to.uuid.as_str()])
        {
            continue;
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
            s.from_uuid == from.uuid
                && s.to_uuid == to.uuid
                && matches!(s.synapse_type.as_deref(), None | Some(""))
        });
        if already_wired {
            continue;
        }
        let combined = incoming.weight * outgoing.weight;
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
            from_uuid: from.uuid.clone(),
            to_uuid: to.uuid.clone(),
            weight: combined,
            synapse_type: None,
        });
        folded.neurons.retain(|n| n.uuid != neuron.uuid);
        folded.prune_memetic();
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
