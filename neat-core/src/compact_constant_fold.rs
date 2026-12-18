//! Exact transitive constant folding (Issue #777).
//!
//! Ports NEAT-AI `foldConstants` (`src/compact/ConstantFold.ts`, pinned
//! revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`). Each step folds one
//! constant producer into its plain consumers, then repeats so a neuron that
//! has just become constant is picked up.
//!
//! A `constant` neuron's value is its bias. A hidden neuron whose every
//! inbound source is already constant, and whose squash is a scalar one, has
//! value `squash(bias + Σ weight · source)`. That squash is
//! [`apply_squash`], evaluated at `f32` the way
//! the forward pass reads it. Aggregate targets are not folded into. A typed
//! edge is left in place, and an output is never left with no inbound edge.
//! A producer with no outbound edge is left for [`cleanup_creature`](crate::cleanup_creature).
//!
//! [`fold_constants_with_tags`] carries frozen eligibility separately from
//! [`CreatureExport`], preserving frozen producers, consumers and edges. The
//! memetic record is pruned of dangling rows; it is not deleted.
//!
//! The decision guard (Issue #814, extended by Issue #820): the fold adds
//! `weight · value` to the consumer's bias in `f64`, which rounds once to `f32`,
//! while the forward pass
//! sums `f32(bias) + f32(activation) · f32(weight)` in `f32`. The two can differ
//! by an ulp. An `IF` takes one branch or the other on the sign of its selector,
//! so an ulp that crosses zero flips the branch on every record. A consumer that
//! feeds an `IF` condition, directly or through other neurons, is therefore
//! folded only when it is fully constant and its own `f32` activation stays
//! bit-identical. A consumer whose value depends on the inputs is refused. This
//! is a deliberate departure from the frozen `ConstantFold.ts`, which folds
//! regardless and relies on the role-typed `IF` exactness probe. That probe is
//! ported as `exact_behaviour_preserved` (Issue #814) and runs in `compact_creature`.
//! A `STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`
//! neuron jumps in the same way, so the same guard covers every neuron that
//! reaches one (Issue #820), the discontinuous neuron included. The values folded are read from the forward pass rather than
//! emulated in `f64`, so a constant hidden neuron's value is the activation the
//! network really computes.
//!
//! The back-edge boundary (Issue #815): the forward pass computes neurons in
//! listing order, so a synapse whose source is listed at or after its target is
//! read one tick late (0 on a fresh or reset network, the previous record's value
//! otherwise). Such an edge does not carry the producer's constant value, so the
//! fold neither treats a neuron with a back edge inbound as constant nor folds
//! along a back edge: it folds only along, and through, edges whose source is
//! listed strictly before its target. This is the boundary `prune_cleanup`'s
//! IDENTITY splice and `compact_if_collapse` apply, and a deliberate departure
//! from the frozen `ConstantFold.ts`, which ignores listing order.
//!
//! Caller-observed constants (Issue #899):
//! [`fold_observed_constants`](crate::fold_observed_constants) folds observation
//! inputs a caller measured as constant on its corpus, through the same fold.
//! Each hidden neuron's value is read from the forward pass activated on the
//! observed input vector, so a neuron fed only by observed inputs and constants
//! is itself constant. An observed producer always leaves its consumer one inward
//! edge, refuses a consumer whose new bias is not finite (in `f64` or `f32`), and
//! is never removed as a neuron. Aggregates are untouched. An observed `0` also
//! drops its edges into an `IF` while the `IF` keeps a condition, a positive, a
//! negative and three inward edges. That corpus-specific entry point also
//! treats a hidden neuron whose every inbound weight is zero as constant at
//! `squash(bias)`, merges a nonzero constant term into an existing edge of the
//! same `IF` role from a `constant` neuron (exact-only on the condition role or
//! into an `IF` that reaches a decision), and rewires a constant neuron's `IF`
//! edge onto a `constant` neuron when the term stays bit-identical; see
//! `route_into_if`. The decision guard applies unchanged. Plain
//! [`fold_constants`] passes no observation and does none of this.
//!
//! Flat squashes (Issue #900): `fold_flat_squashes` passes hidden neurons a
//! caller-proved range shows sit on a flat part of their squash. Their value is
//! the proven constant, never re-read from the forward pass; a neuron fed by one
//! is not treated as constant through it; and a zero flat value drops `IF` edges
//! the same way an observed zero does. `is_current_edge` stays keyed on the
//! observed inputs only, so a back edge from a flat neuron (read one tick late)
//! is never folded.

use std::collections::{HashMap, HashSet};

use crate::compact_behaviour_guard::is_discontinuous_neuron;
use crate::compact_fold_index::{EdgeRows, FoldIndex, retain_rows};
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, compile_creature, parse_squash_name,
    parse_synapse_type,
};
use crate::network::CompiledNetwork;
use crate::squash::{SquashType, apply_squash};
use crate::synapse_type::SynapseType;

/// Result of folding constants to a fixpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantFold {
    /// The creature after the fold. Equal to the input when nothing folded.
    pub creature: CreatureExport,
    /// Producers removed because they had no outbound edge left.
    pub removed_neurons: usize,
    /// Synapses removed, including edges that only existed to feed a removed producer.
    pub removed_synapses: usize,
}

impl ConstantFold {
    /// Whether any producer was folded.
    pub fn changed(&self) -> bool {
        self.removed_neurons > 0 || self.removed_synapses > 0
    }
}

/// Fold constant producers into their plain consumers until nothing else can.
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// frozen candidate is skipped, and a rewrite that would still break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
pub fn fold_constants(creature: &CreatureExport) -> ConstantFold {
    crate::compact_creature::frozen_direct_infallible(creature, None, |tags| {
        fold_constants_impl(creature, tags.as_deref())
    })
}

/// [`fold_constants`] without the direct-call frozen check, for callers that
/// already gate the result themselves (Issue #964).
pub(crate) fn fold_constants_unchecked(creature: &CreatureExport) -> ConstantFold {
    fold_constants_impl(creature, None)
}

/// Fold constants using the existing frozen producer, consumer and edge contract.
///
/// Honours the frozen-topology rule like [`fold_constants`], over the tags'
/// frozen sets as well as the struct marks.
pub fn fold_constants_with_tags(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> ConstantFold {
    crate::compact_creature::frozen_direct_infallible(creature, Some(tags), |tags| match tags {
        Some(tags) => fold_constants_with_tags_unchecked(creature, tags),
        None => fold_constants_impl(creature, None),
    })
}

/// [`fold_constants_with_tags`] without the direct-call frozen check, for
/// compaction, which narrows under its own gate (Issue #964).
pub(crate) fn fold_constants_with_tags_unchecked(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> ConstantFold {
    let result = fold_constants_impl(creature, Some(tags));
    if result.changed() {
        tags.retain_for(&result.creature);
    }
    result
}

fn fold_constants_impl(
    creature: &CreatureExport,
    tags: Option<&crate::compact_tags::CompactionTags>,
) -> ConstantFold {
    fold_constants_cached(creature, tags, true)
}

/// Observation inputs the caller proved constant, and the input vector carrying them.
///
/// An empty `inputs` means "all zero", which is what plain folding activates with.
#[derive(Clone, Copy)]
pub(crate) struct Observed<'a> {
    values: &'a HashMap<String, f64>,
    inputs: &'a [f32],
    /// Hidden neurons a caller-proved range shows sit on a flat part of their
    /// squash, with that constant value (Issue #900). Empty everywhere else.
    flat: &'a HashMap<String, f64>,
    /// The corpus-specific entry point (`fold_observed_constants`): also folds a
    /// neuron whose every inbound weight is zero, and routes constant terms into
    /// an `IF` through a constant neuron. Plain folding leaves this `false`.
    corpus: bool,
}

impl Observed<'_> {
    fn input_vector(&self, width: usize) -> Vec<f32> {
        if self.inputs.is_empty() {
            vec![0.0; width]
        } else {
            self.inputs.to_vec()
        }
    }
}

/// Whether the forward pass reads the edge's source in the same tick: a listed
/// source before its target, or an observed input (loaded before the pass).
fn is_current_edge(
    position: &HashMap<String, usize>,
    synapse: &SynapseExport,
    observed: Observed<'_>,
) -> bool {
    is_forward_edge(position, synapse) || observed.values.contains_key(&synapse.from_uuid)
}

/// Fold caller-observed constant inputs (Issue #899). `inputs` carries each
/// observed value at its input index and zero elsewhere.
// SIMPLE-ON-PURPOSE: observed folds use the uncached reference path — upgrade when a profiled scorer run shows the full recompilation per step dominates
pub(crate) fn fold_observed(
    creature: &CreatureExport,
    observed_values: &HashMap<String, f64>,
    flat: &HashMap<String, f64>,
    inputs: &[f32],
) -> ConstantFold {
    let observed = Observed {
        values: observed_values,
        inputs,
        flat,
        corpus: true,
    };
    fold_constants_observed(creature, None, false, observed)
}

fn fold_constants_cached(
    creature: &CreatureExport,
    tags: Option<&crate::compact_tags::CompactionTags>,
    reuse_unaffected: bool,
) -> ConstantFold {
    let empty = HashMap::new();
    let empty_flat = HashMap::new();
    let observed = Observed {
        values: &empty,
        inputs: &[],
        flat: &empty_flat,
        corpus: false,
    };
    fold_constants_observed(creature, tags, reuse_unaffected, observed)
}

fn fold_constants_observed(
    creature: &CreatureExport,
    tags: Option<&crate::compact_tags::CompactionTags>,
    reuse_unaffected: bool,
    observed: Observed<'_>,
) -> ConstantFold {
    let mut next = creature.clone();
    let mut removed_neurons = 0;
    let mut removed_synapses = 0;
    // Folding only removes edges, so this set, read from the input, is a superset
    // of the folded creature's: the guard is conservative.
    let reaching = reaches_decision(creature);

    let (mut values, mut compiled) = constant_values_observed(&next, false, None, observed);
    let mut lookup_attempted = reuse_unaffected && compiled;
    let mut lookup = if lookup_attempted {
        FoldIndex::new(&next)
    } else {
        None
    };
    while let Some(step) = fold_one(
        &mut next,
        &values,
        &reaching,
        tags,
        lookup.as_mut(),
        observed,
    ) {
        removed_neurons += step.removed_neurons;
        removed_synapses += step.removed_synapses;
        next.prune_memetic();
        if reuse_unaffected && compiled && !step.invalidates_values {
            if let Some(uuid) = step.removed_uuid {
                values.remove(&uuid);
            }
        } else {
            // A successful compilation certified edge uniqueness. This loop
            // only deletes edges/neurons and changes biases, so that certificate
            // remains valid. The reference path always repeats full validation.
            (values, compiled) = constant_values_observed(
                &next,
                reuse_unaffected && compiled,
                lookup.as_ref(),
                observed,
            );
        }
        if reuse_unaffected && compiled && !lookup_attempted {
            lookup_attempted = true;
            lookup = FoldIndex::new(&next);
        }
    }

    ConstantFold {
        creature: next,
        removed_neurons,
        removed_synapses,
    }
}

/// Scalar value of every neuron that is constant from its inputs.
///
/// Shared with [`collapse_constant_if`](crate::compact_if_collapse::collapse_constant_if),
/// which reads the same values for an `IF` neuron's condition inputs, as the
/// TypeScript `collapseConstantIf` reads `computeConstantValues`.
///
/// A hidden neuron is constant only when every inbound source is listed strictly
/// before it. A back edge is read one tick late, so a neuron fed through one is
/// not constant on a fresh network (Issue #815). A source that is not listed (an
/// observation input) has no value, so it already makes the neuron non-constant.
///
/// The structural loop decides *which* hidden neurons are constant. Their
/// *values* are then read from the forward pass (Issue #820): the creature is
/// compiled once and activated on an all-zero input, and each constant hidden
/// neuron's activation slot is its value. Such a neuron reads only forward edges
/// from constants, so its activation does not depend on the input or on state.
/// An f64 emulation of the sum can sit an ulp away from the real `f32` sum, which
/// is a whole unit for a consumer with a discontinuous squash. When the creature does
/// not compile there is no forward pass to match, so the f64 emulation stands.
/// A `constant` neuron's value is its bias in both cases.
///
/// Callers: [`fold_constants`] (every fixpoint step) and
/// [`collapse_constant_if`](crate::compact_if_collapse::collapse_constant_if).
pub(crate) fn constant_values(creature: &CreatureExport) -> HashMap<String, f64> {
    constant_values_checked(creature, false).0
}

fn constant_values_checked(
    creature: &CreatureExport,
    unique_edges_certified: bool,
) -> (HashMap<String, f64>, bool) {
    constant_values_indexed(creature, unique_edges_certified, None)
}

fn constant_values_indexed(
    creature: &CreatureExport,
    unique_edges_certified: bool,
    lookup: Option<&FoldIndex>,
) -> (HashMap<String, f64>, bool) {
    let empty = HashMap::new();
    let empty_flat = HashMap::new();
    let observed = Observed {
        values: &empty,
        inputs: &[],
        flat: &empty_flat,
        corpus: false,
    };
    constant_values_observed(creature, unique_edges_certified, lookup, observed)
}

fn constant_values_observed(
    creature: &CreatureExport,
    unique_edges_certified: bool,
    lookup: Option<&FoldIndex>,
    observed: Observed<'_>,
) -> (HashMap<String, f64>, bool) {
    let fallback_positions;
    let position = if let Some(index) = lookup {
        &index.positions
    } else {
        fallback_positions = listing_positions(creature);
        &fallback_positions
    };
    // Keep each target's original edge order while avoiding a full graph scan
    // for every hidden neuron on every constant-fold fixpoint iteration.
    let mut inward: HashMap<&str, Vec<usize>> = HashMap::new();
    if lookup.is_none() {
        for (row, synapse) in creature.synapses.iter().enumerate() {
            inward
                .entry(synapse.to_uuid.as_str())
                .or_default()
                .push(row);
        }
    }
    let mut values: HashMap<String, f64> = observed.values.clone();
    for neuron in &creature.neurons {
        if neuron.neuron_type == "constant" {
            values.insert(neuron.uuid.clone(), neuron.bias);
        }
    }
    values.extend(observed.flat.iter().map(|(k, v)| (k.clone(), *v)));

    loop {
        let mut added = false;
        for neuron in &creature.neurons {
            if neuron.neuron_type != "hidden" || values.contains_key(&neuron.uuid) {
                continue;
            }
            let Some(squash) = scalar_squash(neuron) else {
                continue;
            };
            let mut pre = neuron.bias;
            let mut all_constant = true;
            // Every inbound weight zero: the forward pass adds `0 · source` to the
            // bias, so the activation is `squash(bias)` on every record. The
            // corpus path runs without a lookup, so `inward` is populated.
            let zero_weighted = observed.corpus
                && lookup.is_none()
                && inward.get(neuron.uuid.as_str()).is_some_and(|rows| {
                    !rows.is_empty() && rows.iter().all(|&row| creature.synapses[row].weight == 0.0)
                });
            let rows = match lookup {
                Some(index) => index.inward(&neuron.uuid),
                None => EdgeRows::Current(
                    inward
                        .get(neuron.uuid.as_str())
                        .map_or(&[][..], Vec::as_slice)
                        .iter(),
                ),
            };
            for row in rows.filter(|_| !zero_weighted) {
                let synapse = &creature.synapses[row];
                let Some(&source) = values.get(&synapse.from_uuid) else {
                    all_constant = false;
                    break;
                };
                if !is_current_edge(position, synapse, observed) {
                    all_constant = false;
                    break;
                }
                // A flat neuron's probe activation is not its corpus value, so
                // nothing downstream is read off the forward pass through it.
                if observed.flat.contains_key(&synapse.from_uuid) {
                    all_constant = false;
                    break;
                }
                pre += synapse.weight * source;
            }
            if !all_constant || !pre.is_finite() {
                continue;
            }
            let value = f64::from(apply_squash(squash, pre as f32));
            if !value.is_finite() {
                continue;
            }
            values.insert(neuron.uuid.clone(), value);
            added = true;
        }
        if !added {
            break;
        }
    }
    let compiled = read_forward_pass_values(
        creature,
        &mut values,
        unique_edges_certified,
        position,
        lookup,
        observed,
    );
    (values, compiled)
}

/// Replace each constant hidden neuron's emulated value with its activation in
/// the forward pass (Issue #820). Leaves `values` untouched when the creature
/// does not compile or a forward value is not finite.
fn read_forward_pass_values(
    creature: &CreatureExport,
    values: &mut HashMap<String, f64>,
    unique_edges_certified: bool,
    position: &HashMap<String, usize>,
    lookup: Option<&FoldIndex>,
    observed: Observed<'_>,
) -> bool {
    if unique_edges_certified
        && let Some(replaced) = read_constant_compilation_view(creature, values, position, lookup)
    {
        values.extend(replaced);
        return true;
    }
    let compiled = if unique_edges_certified {
        crate::creature::compile_creature_after_edge_removal(creature)
    } else {
        compile_creature(creature)
    };
    let Ok(mut network) = compiled else {
        return false;
    };
    network.activate(&observed.input_vector(creature.input), creature.output);
    let activations = network.activations();
    let mut replaced: Vec<(String, f64)> = Vec::new();
    for (index, neuron) in creature.neurons.iter().enumerate() {
        if neuron.neuron_type != "hidden"
            || !values.contains_key(&neuron.uuid)
            || observed.flat.contains_key(&neuron.uuid)
        {
            continue;
        }
        let Some(&activation) = activations.get(creature.input + index) else {
            return false;
        };
        let value = f64::from(activation);
        if !value.is_finite() {
            return false;
        }
        replaced.push((neuron.uuid.clone(), value));
    }
    values.extend(replaced);
    true
}

/// Build an evaluation-only closure after the complete graph has compiled.
/// Kept neurons and each kept target's inbound terms retain their original
/// relative order, so the canonical evaluator uses identical f32 SIMD lanes.
/// Output placeholders satisfy the compiler's width contract but cannot feed
/// the closure. This never substitutes an arithmetic implementation.
fn constant_compilation_view(
    creature: &CreatureExport,
    values: &HashMap<String, f64>,
    _position: &HashMap<String, usize>,
) -> Option<CreatureExport> {
    // Non-fixpoint callers have no retained lookup. The same certified view
    // builder applies; ambiguous UUIDs still refuse the optimisation.
    let lookup = FoldIndex::new(creature)?;
    constant_compilation_view_indexed(creature, values, &lookup)
}

fn constant_compilation_view_indexed(
    creature: &CreatureExport,
    values: &HashMap<String, f64>,
    lookup: &FoldIndex,
) -> Option<CreatureExport> {
    debug_assert_eq!(creature.neurons.len(), lookup.nodes().len());
    let mut hidden = vec![false; lookup.node_count()];
    let mut constants = vec![false; lookup.node_count()];
    for (neuron, &id) in creature.neurons.iter().zip(lookup.nodes()) {
        if !neuron.bias.is_finite() || !(neuron.bias as f32).is_finite() {
            return None;
        }
        if neuron.neuron_type == "constant" {
            constants[id] = true;
        } else if neuron.neuron_type == "hidden" && values.contains_key(&neuron.uuid) {
            hidden[id] = true;
        }
    }
    let mut needed_constants = vec![false; lookup.node_count()];
    let mut synapses = Vec::new();
    for (row, edge) in creature.synapses.iter().enumerate() {
        let (source, target) = lookup.endpoints(row);
        if !edge.weight.is_finite() || !(edge.weight as f32).is_finite() || constants[target] {
            return None;
        }
        if hidden[target] {
            // Implicit inputs use an out-of-range sentinel: like the original
            // listing_positions map, they are never a forward listed source.
            if source >= target {
                return None;
            }
            if constants[source] {
                needed_constants[source] = true;
            } else if !hidden[source] {
                return None;
            }
            synapses.push(edge.clone());
        }
    }
    let neurons = creature
        .neurons
        .iter()
        .zip(lookup.nodes())
        .filter_map(|(neuron, &id)| {
            if neuron.neuron_type == "output" {
                let mut placeholder = neuron.clone();
                placeholder.bias = 0.0;
                placeholder.squash = Some("IDENTITY".into());
                Some(placeholder)
            } else if hidden[id] || needed_constants[id] {
                Some(neuron.clone())
            } else {
                None
            }
        })
        .collect();
    Some(CreatureExport {
        input: creature.input,
        output: creature.output,
        neurons,
        synapses,
        semantic_version: creature.semantic_version.clone(),
        forward_only: creature.forward_only,
        memetic: None,
    })
}

fn read_constant_compilation_view(
    creature: &CreatureExport,
    values: &HashMap<String, f64>,
    position: &HashMap<String, usize>,
    lookup: Option<&FoldIndex>,
) -> Option<Vec<(String, f64)>> {
    let view = match lookup {
        Some(index) => constant_compilation_view_indexed(creature, values, index),
        None => constant_compilation_view(creature, values, position),
    }?;
    let mut network = compile_creature(&view).ok()?;
    network.activate(&vec![0.0; view.input], view.output);
    let mut replaced = Vec::new();
    for (index, neuron) in view.neurons.iter().enumerate() {
        if neuron.neuron_type == "hidden" {
            let value = f64::from(*network.activations().get(view.input + index)?);
            if !value.is_finite() {
                return None;
            }
            replaced.push((neuron.uuid.clone(), value));
        }
    }
    Some(replaced)
}

/// Listing index of every neuron. Observation inputs are not listed.
pub(crate) fn listing_positions(creature: &CreatureExport) -> HashMap<String, usize> {
    creature
        .neurons
        .iter()
        .enumerate()
        .map(|(index, neuron)| (neuron.uuid.clone(), index))
        .collect()
}

/// Whether the source is listed strictly before the target, so the forward pass
/// reads it in the same tick. An unlisted source is not a forward edge.
pub(crate) fn is_forward_edge(position: &HashMap<String, usize>, synapse: &SynapseExport) -> bool {
    match (
        position.get(synapse.from_uuid.as_str()),
        position.get(synapse.to_uuid.as_str()),
    ) {
        (Some(from), Some(to)) => from < to,
        _ => false,
    }
}

/// Whether `uuid` has an outward edge that is not a forward edge, so some target
/// reads it one tick late (Issue #815). The one home of the question for the
/// fold, the zero-weight prune and cleanup.
pub(crate) fn is_read_late(
    creature: &CreatureExport,
    position: &HashMap<String, usize>,
    uuid: &str,
) -> bool {
    creature
        .synapses
        .iter()
        .any(|synapse| synapse.from_uuid == uuid && !is_forward_edge(position, synapse))
}

fn scalar_squash(neuron: &NeuronExport) -> Option<crate::squash::SquashType> {
    let name = neuron.squash.as_deref()?;
    let squash = parse_squash_name(name).ok()?;
    if squash.is_aggregate() {
        return None;
    }
    Some(squash)
}

fn is_aggregate_target(neuron: &NeuronExport) -> bool {
    neuron
        .squash
        .as_deref()
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(|squash| squash.is_aggregate())
}

pub(crate) fn untyped(synapse: &SynapseExport) -> bool {
    match synapse.synapse_type.as_deref() {
        None | Some("") => true,
        Some(_) => false,
    }
}

fn is_if(neuron: &NeuronExport) -> bool {
    neuron
        .squash
        .as_deref()
        .and_then(|name| parse_squash_name(name).ok())
        == Some(SquashType::If)
}

/// Neurons whose value reaches a decision, directly or through other neurons.
///
/// The seeds are the sources of `condition` edges into an `IF`. The walk follows
/// every edge backwards, once per neuron, so a cycle terminates.
pub(crate) fn reaches_if_condition(creature: &CreatureExport) -> HashSet<String> {
    let if_uuids: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| is_if(neuron))
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    let seeds: Vec<&str> = creature
        .synapses
        .iter()
        .filter(|synapse| {
            parse_synapse_type(synapse.synapse_type.as_deref()) == SynapseType::Condition
                && if_uuids.contains(synapse.to_uuid.as_str())
        })
        .map(|synapse| synapse.from_uuid.as_str())
        .collect();
    reach_backwards(creature, seeds)
}

/// Neurons whose value reaches a discontinuous squash
/// ([`SquashType::is_discontinuous`]), the discontinuous neurons themselves
/// included.
///
/// Such a squash jumps across a point an `f32` ulp can straddle, so an ulp of
/// difference in a neuron that feeds one (directly or through other neurons) can
/// move the output from one level to the other. The seeds are the discontinuous
/// neurons; the walk follows every edge backwards, once per
/// neuron, so a cycle terminates.
pub(crate) fn reaches_discontinuous_squash(creature: &CreatureExport) -> HashSet<String> {
    let seeds: Vec<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| is_discontinuous_neuron(neuron))
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    reach_backwards(creature, seeds)
}

/// Neurons whose value reaches a decision, directly or through other neurons.
///
/// A decision is an `IF` condition or a discontinuous squash (Issue #820): the union
/// of [`reaches_if_condition`] and [`reaches_discontinuous_squash`].
pub(crate) fn reaches_decision(creature: &CreatureExport) -> HashSet<String> {
    let mut reaching = reaches_if_condition(creature);
    reaching.extend(reaches_discontinuous_squash(creature));
    reaching
}

/// The seeds and every neuron with a path of edges leading into one of them.
fn reach_backwards<'a>(creature: &'a CreatureExport, seeds: Vec<&'a str>) -> HashSet<String> {
    let mut sources: HashMap<&str, Vec<&str>> = HashMap::new();
    for synapse in &creature.synapses {
        sources
            .entry(synapse.to_uuid.as_str())
            .or_default()
            .push(synapse.from_uuid.as_str());
    }

    let mut reaching: HashSet<&str> = HashSet::new();
    let mut worklist: Vec<&str> = Vec::new();
    for seed in seeds {
        if reaching.insert(seed) {
            worklist.push(seed);
        }
    }
    while let Some(uuid) = worklist.pop() {
        for &source in sources.get(uuid).into_iter().flatten() {
            if reaching.insert(source) {
                worklist.push(source);
            }
        }
    }
    reaching.into_iter().map(str::to_string).collect()
}

/// Whether adding `delta` to `consumer_uuid`'s bias and dropping the `removed`
/// synapses leaves its `f32` activation bit-identical to `before`.
///
/// The consumer's slot is read on two consecutive calls with a zero input, so
/// the state a backward edge carries is compared too. Each side runs on its own
/// copy, so no state from one check leaks into the next.
fn fold_preserves_activation(
    creature: &CreatureExport,
    before: &CompiledNetwork,
    consumer_uuid: &str,
    delta: f64,
    removed: &[usize],
    observed: Observed<'_>,
) -> bool {
    let Some(position) = creature
        .neurons
        .iter()
        .position(|neuron| neuron.uuid == consumer_uuid)
    else {
        return false;
    };

    let mut after_creature = creature.clone();
    after_creature.neurons[position].bias += delta;
    after_creature.synapses = creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(index, _)| !removed.contains(index))
        .map(|(_, synapse)| synapse.clone())
        .collect();
    let Ok(mut after) = compile_creature(&after_creature) else {
        return false;
    };

    let mut before = before.clone();
    // Input neurons come first, so the consumer sits at `input + position`.
    let index = creature.input + position;
    let inputs = observed.input_vector(creature.input);
    for _ in 0..2 {
        before.activate(&inputs, creature.output);
        after.activate(&inputs, creature.output);
        if before.activations()[index].to_bits() != after.activations()[index].to_bits() {
            return false;
        }
    }
    true
}

/// Fold the first producer that has a plain consumer. `(neurons, synapses)` removed.
struct FoldStep {
    removed_neurons: usize,
    removed_synapses: usize,
    removed_uuid: Option<String>,
    invalidates_values: bool,
}

fn fold_one(
    creature: &mut CreatureExport,
    values: &HashMap<String, f64>,
    reaching: &HashSet<String>,
    tags: Option<&crate::compact_tags::CompactionTags>,
    mut lookup: Option<&mut FoldIndex>,
    observed: Observed<'_>,
) -> Option<FoldStep> {
    let mut producers: Vec<(String, f64, bool)> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type != "output")
        .filter(|neuron| !tags.is_some_and(|t| t.frozen_neurons.contains(&neuron.uuid)))
        .filter_map(|neuron| {
            values
                .get(&neuron.uuid)
                .copied()
                .map(|value| (neuron.uuid.clone(), value, false))
        })
        .collect();
    // Observed inputs follow the listed producers, in ascending input order.
    let mut observed_inputs: Vec<(&String, f64)> = observed
        .values
        .iter()
        .map(|(uuid, &value)| (uuid, value))
        .collect();
    // Each input index is parsed once (Issue #1030).
    observed_inputs
        .sort_by_cached_key(|(uuid, _)| uuid.trim_start_matches("input-").parse::<usize>().ok());
    producers.extend(
        observed_inputs
            .into_iter()
            .map(|(uuid, value)| (uuid.clone(), value, true)),
    );

    let fallback_positions;
    let position = if let Some(index) = lookup.as_deref() {
        &index.positions
    } else {
        fallback_positions = listing_positions(creature);
        &fallback_positions
    };
    // This invocation changes topology only when it returns. Index the current
    // graph once, retaining the original order within each producer's edges.
    let mut outbound_by_source: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut inbound_indexes: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut read_late: HashSet<&str> = HashSet::new();
    if lookup.is_none() {
        for (index, synapse) in creature.synapses.iter().enumerate() {
            outbound_by_source
                .entry(synapse.from_uuid.as_str())
                .or_default()
                .push(index);
            inbound_indexes
                .entry(synapse.to_uuid.as_str())
                .or_default()
                .push(index);
            if !is_forward_edge(position, synapse) {
                read_late.insert(synapse.from_uuid.as_str());
            }
        }
    }
    let mut invalidates_values = false;
    for (producer_uuid, value, is_observed) in producers {
        let mut fold_indexes: Vec<usize> = Vec::new();
        let outbound: Vec<usize> = match lookup.as_deref() {
            Some(index) => index.outward(&producer_uuid).collect(),
            None => outbound_by_source
                .get(producer_uuid.as_str())
                .cloned()
                .unwrap_or_default(),
        };

        let mut consumers: Vec<String> = Vec::new();
        for &index in &outbound {
            let synapse = &creature.synapses[index];
            if !untyped(synapse)
                || !is_current_edge(position, synapse, observed)
                || tags.is_some_and(|t| {
                    t.synapse_frozen(synapse) || t.frozen_neurons.contains(&synapse.to_uuid)
                })
            {
                continue;
            }
            let Some(target) = creature
                .neurons
                .iter()
                .find(|neuron| neuron.uuid == synapse.to_uuid)
            else {
                continue;
            };
            if is_aggregate_target(target) {
                continue;
            }
            if !consumers.iter().any(|uuid| uuid == &synapse.to_uuid) {
                consumers.push(synapse.to_uuid.clone());
            }
        }

        // Plan every consumer against the creature as it stands, before any bias moves.
        let mut plans: Vec<(String, Vec<usize>, f64)> = Vec::new();
        for consumer_uuid in &consumers {
            let foldable: Vec<usize> = outbound
                .iter()
                .copied()
                .filter(|&index| {
                    let synapse = &creature.synapses[index];
                    synapse.to_uuid == *consumer_uuid
                        && !tags.is_some_and(|t| t.synapse_frozen(synapse))
                        && untyped(synapse)
                        && is_current_edge(position, synapse, observed)
                })
                .collect();
            let total_inbound = match lookup.as_deref() {
                Some(index) => index.inward_count(consumer_uuid),
                None => inbound_indexes
                    .get(consumer_uuid.as_str())
                    .map_or(0, Vec::len),
            };
            let consumer_is_output = creature
                .neurons
                .iter()
                .any(|neuron| neuron.uuid == *consumer_uuid && neuron.neuron_type == "output");
            // A neuron read through a back edge keeps its last inbound edge too: with
            // none, cleanup would have to feed it a zero-weight edge, which the next
            // safe pass folds away again (Issue #815).
            let keeps_last_inbound = consumer_is_output
                || is_observed
                || match lookup.as_deref() {
                    Some(index) => index.read_late(consumer_uuid),
                    None => read_late.contains(consumer_uuid.as_str()),
                };
            let mut to_fold = foldable;
            if keeps_last_inbound && total_inbound - to_fold.len() < 1 {
                to_fold = to_fold.into_iter().skip(1).collect();
            }
            let delta: f64 = to_fold
                .iter()
                .map(|&index| creature.synapses[index].weight * value)
                .sum();
            // Every producer folded on the corpus path is held to a finite bias: an
            // observed input, and equally a hidden neuron an observation made
            // constant (Issue #899). Plain `fold_constants` keeps its own rules.
            if is_observed || observed.corpus {
                let bias = creature
                    .neurons
                    .iter()
                    .find(|neuron| neuron.uuid == *consumer_uuid)
                    .map_or(0.0, |neuron| neuron.bias);
                // A refusal or an empty observed plan leaves the consumer untouched;
                // the declined edge stays, so the original topology is retained.
                if (is_observed && to_fold.is_empty())
                    || !(bias + delta).is_finite()
                    || !((bias + delta) as f32).is_finite()
                {
                    continue;
                }
            }
            plans.push((consumer_uuid.clone(), to_fold, delta));
        }

        // The "before" network is compiled at most once per producer, and only when a
        // plan reaches a decision (an IF condition or a threshold squash). Each check
        // clones it, so no state carries over.
        let mut before_fold: Option<Option<CompiledNetwork>> = None;
        let mut applied: Vec<(String, f64)> = Vec::new();
        for (consumer_uuid, to_fold, delta) in plans {
            if reaching.contains(&consumer_uuid) {
                let exact = values.contains_key(&consumer_uuid)
                    && before_fold
                        .get_or_insert_with(|| compile_creature(creature).ok())
                        .as_ref()
                        .is_some_and(|network| {
                            fold_preserves_activation(
                                creature,
                                network,
                                &consumer_uuid,
                                delta,
                                &to_fold,
                                observed,
                            )
                        });
                if !exact {
                    continue;
                }
            }
            fold_indexes.extend(to_fold);
            applied.push((consumer_uuid, delta));
        }

        for (consumer_uuid, delta) in applied {
            if let Some(consumer) = creature
                .neurons
                .iter_mut()
                .find(|neuron| neuron.uuid == consumer_uuid)
            {
                consumer.bias += delta;
                // A varying consumer cannot feed a structurally constant hidden
                // neuron. Re-read real forward activations whenever a constant
                // consumer changes, or compilation may cease to be valid.
                let mut rows = match lookup.as_deref() {
                    Some(index) => index.inward(&consumer_uuid),
                    None => EdgeRows::Current(
                        inbound_indexes
                            .get(consumer_uuid.as_str())
                            .map_or(&[][..], Vec::as_slice)
                            .iter(),
                    ),
                };
                let could_be_constant = consumer.neuron_type == "hidden"
                    && rows.all(|row| {
                        let edge = &creature.synapses[row];
                        values.contains_key(&edge.from_uuid)
                            && is_current_edge(position, edge, observed)
                    });
                invalidates_values |= values.contains_key(&consumer_uuid)
                    || could_be_constant
                    || !consumer.bias.is_finite();
            }
        }

        if (is_observed || observed.flat.contains_key(&producer_uuid)) && value == 0.0 {
            let zero_rows = zero_if_drops(
                creature,
                &producer_uuid,
                &outbound,
                |uuid| match lookup.as_deref() {
                    Some(index) => index.inward(uuid).collect(),
                    None => inbound_indexes.get(uuid).cloned().unwrap_or_default(),
                },
                tags,
            );
            fold_indexes.extend(zero_rows);
        }

        let mut if_routing = IfRouting::default();
        if observed.corpus && lookup.is_none() && value != 0.0 {
            if_routing = route_into_if(
                creature,
                &producer_uuid,
                value,
                is_observed,
                &outbound,
                position,
                reaching,
                observed,
                tags,
            );
            fold_indexes.extend(if_routing.drops.iter().copied());
        }

        if fold_indexes.is_empty() && if_routing.rewrites.is_empty() {
            continue;
        }
        if !if_routing.rewrites.is_empty() {
            invalidates_values = true;
        }
        for (row, from, weight) in if_routing.rewrites {
            let synapse = &mut creature.synapses[row];
            synapse.weight = weight;
            if let Some(from) = from {
                synapse.from_uuid = from;
            }
        }

        let before = creature.synapses.len();
        let mut removed = 0;
        // Retain the original rows in place: cloning every surviving UUID on
        // each producer fold makes large WASM workloads allocator-bound.
        fold_indexes.sort_unstable();
        fold_indexes.dedup();
        if let Some(index) = lookup.as_deref_mut() {
            index.remove_rows(&fold_indexes);
        }
        retain_rows(&mut creature.synapses, &fold_indexes);
        removed += before - creature.synapses.len();

        let still_out = match lookup.as_deref() {
            Some(index) => index.outward(&producer_uuid).next().is_some(),
            None => creature
                .synapses
                .iter()
                .any(|synapse| synapse.from_uuid == producer_uuid),
        };
        let mut removed_neurons = 0;
        if !still_out && !is_observed && observed.corpus && lookup.is_none() {
            // The corpus path can remove a neuron whose feeders are not all
            // folded (a zero-weight neuron's varying sources, or a constant
            // feeder whose fold a decision guard refused). Remove each feeder
            // left with no outward edge too, through the canonical cascade.
            let (neurons_before, synapses_before) =
                (creature.neurons.len(), creature.synapses.len());
            crate::compact_remove_neuron::remove_with_orphan_cascade(creature, &producer_uuid);
            removed += synapses_before - creature.synapses.len();
            removed_neurons = neurons_before - creature.neurons.len();
            invalidates_values = true;
        } else if !still_out && !is_observed {
            let before_incident = creature.synapses.len();
            if let Some(index) = lookup.as_deref_mut() {
                let incident = index.incident_rows(&producer_uuid);
                index.remove_rows(&incident);
                retain_rows(&mut creature.synapses, &incident);
                index.remove_neuron(&producer_uuid);
            } else {
                creature.synapses.retain(|synapse| {
                    synapse.from_uuid != producer_uuid && synapse.to_uuid != producer_uuid
                });
            }
            removed += before_incident - creature.synapses.len();
            creature
                .neurons
                .retain(|neuron| neuron.uuid != producer_uuid);
            removed_neurons = 1;
        }

        return Some(FoldStep {
            removed_neurons,
            removed_synapses: removed,
            removed_uuid: (removed_neurons > 0).then_some(producer_uuid),
            invalidates_values,
        });
    }
    None
}

/// Edits that move a constant producer's terms into an `IF` (Issue #899).
#[derive(Default)]
struct IfRouting {
    /// Producer edges whose term was merged into a constant edge of the same role.
    drops: Vec<usize>,
    /// `(row, new source, new weight)`: a merged anchor (source unchanged) or a
    /// producer edge rewired onto a constant neuron.
    rewrites: Vec<(usize, Option<String>, f64)>,
}

/// The `IF` role slot a synapse sums into: condition, positive or negative.
fn if_slot(synapse: &SynapseExport) -> usize {
    match parse_synapse_type(synapse.synapse_type.as_deref()) {
        SynapseType::Condition => 0,
        SynapseType::Positive | SynapseType::Standard => 1,
        SynapseType::Negative => 2,
    }
}

/// Route the constant `producer`'s terms into each `IF` it feeds (Issue #899).
///
/// The `IF` kernel sums each role in synapse order from `+0.0`, one
/// `f32(weight) · f32(source)` term per edge. A producer term `t` goes:
///
/// - **merged** into an existing edge of the same role from a `constant` neuron
///   `k` (activation `c`): that edge's weight becomes `w + t / c`, and the
///   producer edge is dropped. This re-associates the role sum, so it is an
///   approximate, corpus-specific rewrite the caller scores. On the condition
///   role, or into an `IF` that itself reaches a decision, it is taken only when
///   exact: the anchor and the producer are the role's first two terms and
///   `0 + t' == (0 + t_k) + t` bit for bit.
/// - **rewired**, for a listed (non-observed) producer with no such anchor, onto
///   a `constant` neuron listed before the `IF`, in place, with weight `t / c`,
///   only when `f32(t / c) · f32(c)` is `t` bit for bit. The term, its position
///   and every role sum are unchanged, so no branch can move.
///
/// No zero term is ever routed, so no zero-weight edge is created, and every
/// merge leaves the `IF` its anchor in that role and at least three inward edges.
#[allow(clippy::too_many_arguments)]
fn route_into_if(
    creature: &CreatureExport,
    producer: &str,
    value: f64,
    is_observed: bool,
    outbound: &[usize],
    position: &HashMap<String, usize>,
    reaching: &HashSet<String>,
    observed: Observed<'_>,
    tags: Option<&crate::compact_tags::CompactionTags>,
) -> IfRouting {
    let mut routing = IfRouting::default();
    if creature
        .neurons
        .iter()
        .any(|neuron| neuron.uuid == producer && neuron.neuron_type == "constant")
    {
        return routing;
    }
    let frozen = |synapse: &SynapseExport| {
        tags.is_some_and(|t| {
            t.synapse_frozen(synapse) || t.frozen_neurons.contains(&synapse.to_uuid)
        })
    };
    let constant_activation = |uuid: &str| -> Option<f32> {
        let neuron = creature
            .neurons
            .iter()
            .find(|neuron| neuron.uuid == uuid && neuron.neuron_type == "constant")?;
        let c = neuron.bias as f32;
        (c.is_finite() && c != 0.0).then_some(c)
    };
    // Current weights, so a second term merged into the same anchor sees the first.
    let mut weights: HashMap<usize, f64> = HashMap::new();
    let source = value as f32;
    for &row in outbound {
        let synapse = &creature.synapses[row];
        let target = synapse.to_uuid.as_str();
        if !creature
            .neurons
            .iter()
            .any(|neuron| neuron.uuid == target && is_if(neuron))
            || !is_current_edge(position, synapse, observed)
            || frozen(synapse)
        {
            continue;
        }
        let term = (synapse.weight as f32) * source;
        if term == 0.0 || !term.is_finite() {
            continue;
        }
        let slot = if_slot(synapse);
        let inward: Vec<usize> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(index, edge)| edge.to_uuid == target && !routing.drops.contains(index))
            .map(|(index, _)| index)
            .collect();
        let role: Vec<usize> = inward
            .iter()
            .copied()
            .filter(|&index| if_slot(&creature.synapses[index]) == slot)
            .collect();

        let anchor = role.iter().copied().find_map(|index| {
            let edge = &creature.synapses[index];
            if index == row || !is_forward_edge(position, edge) || frozen(edge) {
                return None;
            }
            constant_activation(&edge.from_uuid).map(|c| (index, c))
        });
        if let Some((anchor, c)) = anchor {
            let current = weights
                .get(&anchor)
                .copied()
                .unwrap_or(creature.synapses[anchor].weight);
            let merged = current + f64::from(term) / f64::from(c);
            let merged_term = (merged as f32) * c;
            let exact = role.len() >= 2
                && role[0] == anchor
                && role[1] == row
                && (0.0_f32 + merged_term).to_bits()
                    == ((0.0_f32 + (current as f32) * c) + term).to_bits();
            let needs_exact = slot == 0 || reaching.contains(target);
            // A merge that cancels to zero would leave a zero-weight edge: decline.
            if merged.is_finite()
                && merged_term.is_finite()
                && merged_term != 0.0
                && inward.len() > 3
                && (exact || !needs_exact)
            {
                weights.insert(anchor, merged);
                routing.drops.push(row);
            }
            continue;
        }
        if is_observed {
            continue;
        }
        let Some(&target_position) = position.get(target) else {
            continue;
        };
        let rewire = creature.neurons.iter().find_map(|neuron| {
            let c = constant_activation(&neuron.uuid)?;
            if position
                .get(neuron.uuid.as_str())
                .is_none_or(|&p| p >= target_position)
                || role
                    .iter()
                    .any(|&index| creature.synapses[index].from_uuid == neuron.uuid)
            {
                return None;
            }
            let weight = f64::from(term) / f64::from(c);
            ((weight as f32) * c)
                .to_bits()
                .eq(&term.to_bits())
                .then(|| (neuron.uuid.clone(), weight))
        });
        if let Some((from, weight)) = rewire {
            routing.rewrites.push((row, Some(from), weight));
        }
    }
    routing
        .rewrites
        .extend(weights.into_iter().map(|(row, weight)| (row, None, weight)));
    routing
}

/// Rows of edges from the observed-zero `producer` that an `IF` can lose.
///
/// The `IF` kernel (`neuron_activation_scalar`) sums each role sequentially from
/// +0.0, and adding ±0 never changes such a sum, so dropping the edge is bit-exact.
/// Edges are dropped one at a time while the `IF` keeps one condition, one
/// positive (`Positive` or `Standard`), one negative and three inward edges.
fn zero_if_drops(
    creature: &CreatureExport,
    producer: &str,
    outbound: &[usize],
    inward: impl Fn(&str) -> Vec<usize>,
    tags: Option<&crate::compact_tags::CompactionTags>,
) -> Vec<usize> {
    let mut targets: Vec<&str> = Vec::new();
    for &row in outbound {
        let target = creature.synapses[row].to_uuid.as_str();
        let is_if_target = creature
            .neurons
            .iter()
            .any(|neuron| neuron.uuid == target && is_if(neuron));
        if is_if_target && !targets.contains(&target) {
            targets.push(target);
        }
    }
    let mut drops = Vec::new();
    for target in targets {
        let rows = inward(target);
        let mut counts = [0usize; 3];
        let slot =
            |row: usize| match parse_synapse_type(creature.synapses[row].synapse_type.as_deref()) {
                SynapseType::Condition => 0,
                SynapseType::Negative => 2,
                SynapseType::Positive | SynapseType::Standard => 1,
            };
        for &row in &rows {
            counts[slot(row)] += 1;
        }
        let mut total = rows.len();
        for &row in &rows {
            let synapse = &creature.synapses[row];
            if synapse.from_uuid != producer
                || tags.is_some_and(|t| {
                    t.synapse_frozen(synapse) || t.frozen_neurons.contains(&synapse.to_uuid)
                })
            {
                continue;
            }
            let role = slot(row);
            counts[role] -= 1;
            if counts.iter().all(|&count| count >= 1) && total > 3 {
                total -= 1;
                drops.push(row);
            } else {
                counts[role] += 1;
            }
        }
    }
    drops
}

impl crate::compact_creature::DirectRewrite for ConstantFold {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            removed_neurons: 0,
            removed_synapses: 0,
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn compare(creature: &CreatureExport) {
        let expected = fold_constants_cached(creature, None, false);
        let actual = fold_constants_cached(creature, None, true);
        assert_eq!(actual.removed_neurons, expected.removed_neurons);
        assert_eq!(actual.removed_synapses, expected.removed_synapses);
        // JSON preserves signed zero, unlike float PartialEq.
        assert_eq!(
            serde_json::to_string(&actual.creature).unwrap(),
            serde_json::to_string(&expected.creature).unwrap()
        );
    }

    #[test]
    fn unaffected_constant_cache_matches_full_recomputation_on_frozen_captures() {
        let captures: serde_json::Value =
            serde_json::from_str(include_str!("../tests/golden/compact_legacy.json")).unwrap();
        for case in captures.as_array().unwrap() {
            compare(&serde_json::from_value(case["before"].clone()).unwrap());
        }
    }

    #[test]
    fn unaffected_constant_cache_matches_random_chains_and_invalid_input() {
        let mut state = 314159u64;
        for trial in 0..80 {
            let mut neurons = Vec::new();
            let mut synapses = Vec::new();
            for index in 0..12 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let uuid = format!("h{index}");
                neurons.push(serde_json::json!({"uuid":uuid,"type":"hidden",
                    "bias": if index % 4 == 0 { -0.0 } else { (state % 17) as f64 / 7.0 - 1.0 },
                    "squash":(["IDENTITY","TANH","LOGISTIC","STEP"][(state % 4) as usize])}));
                if index > 0 && state % 3 != 0 {
                    synapses.push(serde_json::json!({"fromUUID":format!("h{}",index-1),
                        "toUUID":uuid,"weight":0.75}));
                }
                if state % 5 == 0 {
                    synapses
                        .push(serde_json::json!({"fromUUID":"input-0","toUUID":uuid,"weight":1.0}));
                }
                synapses
                    .push(serde_json::json!({"fromUUID":uuid,"toUUID":"output-0","weight":0.25}));
            }
            neurons.push(serde_json::json!({"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}));
            if trial % 2 == 0 {
                synapses.push(synapses[0].clone());
            }
            if trial % 3 == 0 {
                synapses.reverse();
            }
            compare(
                &serde_json::from_value(serde_json::json!({"input":1,"output":1,
                "neurons":neurons,"synapses":synapses}))
                .unwrap(),
            );
        }
    }

    #[test]
    fn cache_recomputes_a_previously_overflowing_constant_consumer() {
        compare(
            &serde_json::from_value(serde_json::json!({"input":1,"output":1,
          "neurons":[{"uuid":"a","type":"constant","bias":1.0},
           {"uuid":"b","type":"constant","bias":1.0},
           {"uuid":"c","type":"hidden","bias":1e308,"squash":"LOGISTIC"},
           {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"b","toUUID":"c","weight":1e308},
           {"fromUUID":"a","toUUID":"c","weight":-1e308},
           {"fromUUID":"c","toUUID":"output-0","weight":1.0},
           {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
            .unwrap(),
        );
    }

    #[test]
    fn duplicate_graph_uses_full_validation_until_a_fold_repairs_it() {
        let creature: CreatureExport =
            serde_json::from_value(serde_json::json!({"input":1,"output":1,
          "neurons":[{"uuid":"a","type":"constant","bias":0.5},
           {"uuid":"b","type":"constant","bias":0.25},
           {"uuid":"c","type":"hidden","bias":0.0,"squash":"TANH"},
           {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"a","toUUID":"c","weight":0.5},
           {"fromUUID":"a","toUUID":"c","weight":0.25},
           {"fromUUID":"b","toUUID":"c","weight":0.75},
           {"fromUUID":"c","toUUID":"output-0","weight":1.0},
           {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
            .unwrap();
        assert!(compile_creature(&creature).is_err());
        compare(&creature);
        assert!(compile_creature(&fold_constants(&creature).creature).is_ok());
    }

    #[test]
    fn closure_matches_full_recomputation_with_recurrent_and_aggregate_neighbours() {
        let mut creature: CreatureExport =
            serde_json::from_value(serde_json::json!({"input":1,"output":1,
          "neurons":[{"uuid":"a","type":"constant","bias":0.5},
           {"uuid":"c","type":"hidden","bias":0.125,"squash":"TANH"},
           {"uuid":"v","type":"hidden","bias":0.25,"squash":"TANH"},
           {"uuid":"m","type":"hidden","bias":0.0,"squash":"MAXIMUM"},
           {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"a","toUUID":"c","weight":0.75},
           {"fromUUID":"input-0","toUUID":"v","weight":0.25},
           {"fromUUID":"v","toUUID":"v","weight":0.125},
           {"fromUUID":"c","toUUID":"m","weight":0.5},
           {"fromUUID":"input-0","toUUID":"m","weight":0.5},
           {"fromUUID":"c","toUUID":"output-0","weight":1.0},
           {"fromUUID":"v","toUUID":"output-0","weight":1.0},
           {"fromUUID":"m","toUUID":"output-0","weight":1.0},
           {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
            .unwrap();
        compare(&creature);
        creature.synapses.push(SynapseExport {
            from_uuid: "input-0".into(),
            to_uuid: "a".into(),
            weight: 1.0,
            synapse_type: None,
            frozen: None,
        });
        compare(&creature); // Explicit constant inward edges require the full graph.
        creature.synapses.pop();
        creature.neurons[2].bias = 1e308;
        compare(&creature); // An unrelated non-f32 bias must not be hidden by a view.
    }

    #[test]
    fn closure_preserves_simd_term_order_and_refuses_ambiguous_views() {
        let mut neurons =
            vec![serde_json::json!({"uuid":"varying","type":"hidden","bias":0.25,"squash":"TANH"})];
        let mut synapses = vec![
            serde_json::json!({"fromUUID":"input-0","toUUID":"varying","weight":1.0}),
            serde_json::json!({"fromUUID":"varying","toUUID":"varying","weight":0.25}),
        ];
        let terms = [
            16777216.0,
            1.0,
            -16777216.0,
            -0.0,
            0.25,
            0.5,
            0.75,
            -0.5,
            1.0,
            -1.0,
            0.125,
            0.25,
        ];
        for (i, term) in terms.into_iter().enumerate() {
            neurons.push(serde_json::json!({"uuid":format!("c{i}"),"type":"constant","bias":term}));
            synapses
                .push(serde_json::json!({"fromUUID":format!("c{i}"),"toUUID":"sum","weight":1.0}));
        }
        neurons.push(
            serde_json::json!({"uuid":"sum","type":"hidden","bias":-0.0,"squash":"IDENTITY"}),
        );
        neurons.push(
            serde_json::json!({"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}),
        );
        synapses.push(serde_json::json!({"fromUUID":"sum","toUUID":"output-0","weight":1.0}));
        synapses.push(serde_json::json!({"fromUUID":"input-0","toUUID":"output-0","weight":1.0}));
        let creature: CreatureExport = serde_json::from_value(
            serde_json::json!({"input":1,"output":1,"neurons":neurons,"synapses":synapses}),
        )
        .unwrap();
        assert!(compile_creature(&creature).is_ok());
        let (expected, valid) = constant_values_checked(&creature, false);
        assert!(valid);
        let (actual, valid) = constant_values_checked(&creature, true);
        assert!(valid);
        assert_eq!(expected.len(), actual.len());
        for (uuid, value) in &expected {
            assert_eq!(actual[uuid].to_bits(), value.to_bits(), "{uuid}");
        }
        let position = listing_positions(&creature);
        let view = constant_compilation_view(&creature, &expected, &position).unwrap();
        assert!(view.neurons.len() < creature.neurons.len());
        assert!(view.synapses.len() < creature.synapses.len());
        compare(&creature);
        let mut ambiguous = creature.clone();
        ambiguous.neurons[0].uuid = ambiguous.neurons[1].uuid.clone();
        assert!(
            constant_compilation_view(&ambiguous, &expected, &listing_positions(&ambiguous))
                .is_none()
        );
        let mut inward = creature.clone();
        inward.synapses.push(SynapseExport {
            from_uuid: "input-0".into(),
            to_uuid: "c0".into(),
            weight: 1.0,
            synapse_type: None,
            frozen: None,
        });
        assert!(constant_compilation_view(&inward, &expected, &position).is_none());
        let mut nonfinite = creature.clone();
        nonfinite.neurons[0].bias = f64::INFINITY;
        assert!(constant_compilation_view(&nonfinite, &expected, &position).is_none());
    }

    #[test]
    fn numeric_index_preserves_malformed_id_and_width_fallbacks() {
        let base: CreatureExport = serde_json::from_value(serde_json::json!({"input":1,"output":1,
          "neurons":[{"uuid":"a","type":"constant","bias":0.25},
           {"uuid":"b","type":"constant","bias":0.5},
           {"uuid":"h","type":"hidden","bias":0.0,"squash":"TANH"},
           {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"b","toUUID":"h","weight":0.25},
           {"fromUUID":"input-0","toUUID":"output-0","weight":1.0},
           {"fromUUID":"a","toUUID":"h","weight":0.5},
           {"fromUUID":"h","toUUID":"output-0","weight":1.0}]}))
        .unwrap();
        compare(&base);
        for alias in ["a", "input-0"] {
            let mut creature = base.clone();
            creature.neurons[1].uuid = alias.into();
            for edge in &mut creature.synapses {
                if edge.from_uuid == "b" {
                    edge.from_uuid = alias.into();
                }
            }
            compare(&creature);
        }
        for missing_source in [false, true] {
            let mut creature = base.clone();
            creature.synapses.push(SynapseExport {
                from_uuid: if missing_source { "missing" } else { "a" }.into(),
                to_uuid: if missing_source { "h" } else { "missing" }.into(),
                weight: 0.125,
                synapse_type: None,
                frozen: None,
            });
            compare(&creature);
        }
        for width in [0, usize::MAX] {
            let mut creature = base.clone();
            creature.input = width;
            compare(&creature);
        }
    }

    #[test]
    #[ignore = "explicit production fixture differential; set COMPACT_PROFILE_FIXTURE"]
    fn unaffected_constant_cache_matches_production_full_recomputation() {
        let text =
            std::fs::read_to_string(std::env::var("COMPACT_PROFILE_FIXTURE").unwrap()).unwrap();
        compare(&serde_json::from_str(&text).unwrap());
    }
}
