//! Differential oracle for the saturated-input drop (Issue #1031).
//!
//! `drop_saturated_inputs` once filtered the retained synapses with a binary
//! search of the sorted drop list per synapse; it now walks the list with one
//! monotonic cursor. The pre-change function is kept verbatim below as
//! `reference_drop_saturated_inputs` (including the `binary_search_by_key`
//! filter) and every fixture is run through both. The reference never calls
//! the production function, so a fault in the cursor moves one side only.
//!
//! Each fixture states the number of drops it must produce, so a case that
//! should drop cannot pass vacuously by dropping nothing on both sides.

use crate::compact_constant_fold::untyped;
use crate::compact_creature::{frozen_neuron_set, pinned_by_frozen};
use crate::compact_flat_squash::flat_constant;
use crate::compact_observed_range::{ObservedRange, listed_positions, validate_observed_ranges};
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::compact_saturated_input::{
    DroppedSaturatedInput, SaturatedInputDrop, SaturatedInputError, drop_saturated_inputs,
    retain_undropped,
};
use crate::compact_tags::CompactionTags;
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, compile_creature, parse_squash_name,
};
use crate::frozen_topology::check_frozen_topology;
use crate::squash::SquashType;

fn is_piecewise_flat(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::Relu
            | SquashType::Relu6
            | SquashType::HardTanh
            | SquashType::Step
            | SquashType::Bipolar
    )
}

/// The pre-change `drop_saturated_inputs`, copied verbatim from `Develop`.
fn reference_drop_saturated_inputs(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<SaturatedInputDrop, SaturatedInputError> {
    validate_observed_ranges(creature, ranges).map_err(SaturatedInputError::InvalidRange)?;
    compile_creature(creature)
        .map_err(|error| SaturatedInputError::InvalidCreature(error.to_string()))?;

    let positions = listed_positions(creature);
    let tags = CompactionTags::default();
    let frozen = frozen_neuron_set(creature, &tags);

    // (synapse index, corpus dependent), in the order found.
    let mut drops: Vec<(usize, bool)> = Vec::new();
    for (index, neuron) in creature.neurons.iter().enumerate() {
        if (neuron.neuron_type != "hidden" && neuron.neuron_type != "output")
            || frozen.contains(neuron.uuid.as_str())
        {
            continue;
        }
        let Some(squash) = neuron
            .squash
            .as_deref()
            .and_then(|name| parse_squash_name(name).ok())
            .filter(|&squash| is_piecewise_flat(squash))
        else {
            continue;
        };
        let inward: Vec<(usize, &SynapseExport)> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.to_uuid == neuron.uuid)
            .collect();
        if inward.len() < 2 || inward.iter().any(|(_, s)| !untyped(s)) {
            continue;
        }
        let all: Vec<&SynapseExport> = inward.iter().map(|&(_, s)| s).collect();
        let Some(value) = flat_constant(creature, ranges, &positions, index, squash, &all) else {
            continue;
        };
        let corpus_dependent = inward
            .iter()
            .any(|(_, s)| ranges.iter().any(|r| r.uuid == s.from_uuid));
        let mut kept = inward.clone();
        for &(synapse_index, candidate) in &inward {
            if kept.len() < 2 {
                break;
            }
            if pinned_by_frozen(&tags, &frozen, candidate) {
                continue;
            }
            let trial: Vec<&SynapseExport> = kept
                .iter()
                .filter(|&&(i, _)| i != synapse_index)
                .map(|&(_, s)| s)
                .collect();
            let same = flat_constant(creature, ranges, &positions, index, squash, &trial)
                .is_some_and(|v| v.to_bits() == value.to_bits());
            if same {
                kept.retain(|&(i, _)| i != synapse_index);
                drops.push((synapse_index, corpus_dependent));
            }
        }
    }

    if drops.is_empty() {
        return Ok(SaturatedInputDrop {
            creature: creature.clone(),
            dropped: Vec::new(),
            removed_neurons: 0,
        });
    }
    drops.sort_by_key(|&(i, _)| i);

    let dropped: Vec<DroppedSaturatedInput> = drops
        .iter()
        .map(|&(i, corpus_dependent)| DroppedSaturatedInput {
            from_uuid: creature.synapses[i].from_uuid.clone(),
            to_uuid: creature.synapses[i].to_uuid.clone(),
            corpus_dependent,
        })
        .collect();

    let mut candidate = creature.clone();
    candidate.synapses = creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(i, _)| drops.binary_search_by_key(i, |&(d, _)| d).is_err())
        .map(|(_, s)| s.clone())
        .collect();

    let before = candidate.neurons.len();
    let mut seen: Vec<&str> = Vec::new();
    for entry in &dropped {
        let uuid = entry.from_uuid.as_str();
        if seen.contains(&uuid) {
            continue;
        }
        seen.push(uuid);
        let removable = candidate
            .neurons
            .iter()
            .any(|n| n.uuid == uuid && (n.neuron_type == "hidden" || n.neuron_type == "constant"));
        let has_outward = candidate.synapses.iter().any(|s| s.from_uuid == uuid);
        if removable && !has_outward {
            remove_with_orphan_cascade(&mut candidate, uuid);
        }
    }
    let removed_neurons = before - candidate.neurons.len();
    // Removals invalidate the memetic record.
    candidate.memetic = None;

    check_frozen_topology(creature, &candidate).map_err(SaturatedInputError::FrozenTopology)?;
    Ok(SaturatedInputDrop {
        creature: candidate,
        dropped,
        removed_neurons,
    })
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/// SplitMix64, fixed seed, so every fixture and record set is reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Fisher-Yates.
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn typed(from: &str, to: &str, role: &str) -> SynapseExport {
    SynapseExport {
        synapse_type: Some(role.to_string()),
        ..synapse(from, to, 1.0)
    }
}

fn creature_with(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

fn range(uuid: &str, min: f32, max: f32) -> ObservedRange {
    ObservedRange {
        uuid: uuid.to_string(),
        min,
        max,
    }
}

fn unit_ranges(count: usize) -> Vec<ObservedRange> {
    (0..count)
        .map(|i| range(&format!("input-{i}"), 0.0, 1.0))
        .collect()
}

/// A ReLU hidden neuron `name` with bias -6 reading `inputs` (each in [0,1]),
/// feeding output-0. The full preactivation is at most `-6 + inputs.len()`,
/// at or below -1 for up to five inputs, so every inward edge but the last is
/// droppable: `inputs.len() - 1` drops.
fn saturated_relu(name: &str, inputs: &[usize]) -> (NeuronExport, Vec<SynapseExport>) {
    let mut synapses: Vec<SynapseExport> = inputs
        .iter()
        .map(|i| synapse(&format!("input-{i}"), name, 1.0))
        .collect();
    synapses.push(synapse(name, "output-0", 1.0));
    (neuron("hidden", name, -6.0, "ReLU"), synapses)
}

// ---------------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------------

/// Records drawn inside each input's range when it has one, else in [-1, 1].
fn records(creature: &CreatureExport, ranges: &[ObservedRange]) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64(0x1031);
    (0..16)
        .map(|_| {
            (0..creature.input)
                .map(|i| {
                    let uuid = format!("input-{i}");
                    match ranges.iter().find(|r| r.uuid == uuid) {
                        Some(r) => r.min + rng.unit() * (r.max - r.min),
                        None => rng.unit() * 2.0 - 1.0,
                    }
                })
                .collect()
        })
        .collect()
}

/// Run both implementations and require identical observable behaviour. The
/// drop count is left to the caller.
fn compare(
    case: &str,
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<SaturatedInputDrop, SaturatedInputError> {
    let expected = reference_drop_saturated_inputs(creature, ranges);
    let actual = drop_saturated_inputs(creature, ranges);
    assert_eq!(
        actual, expected,
        "{case}: result differs from the reference"
    );
    let (Ok(actual), Ok(expected)) = (&actual, &expected) else {
        return actual;
    };

    assert_eq!(actual.dropped, expected.dropped, "{case}: dropped");
    assert_eq!(
        actual.removed_neurons, expected.removed_neurons,
        "{case}: removed_neurons"
    );
    let (a, e) = (&actual.creature, &expected.creature);
    assert_eq!(a.synapses.len(), e.synapses.len(), "{case}: synapse count");
    for (x, y) in a.synapses.iter().zip(&e.synapses) {
        assert_eq!(x.from_uuid, y.from_uuid, "{case}: synapse source");
        assert_eq!(x.to_uuid, y.to_uuid, "{case}: synapse target");
        assert_eq!(x.weight.to_bits(), y.weight.to_bits(), "{case}: weight");
        assert_eq!(x.synapse_type, y.synapse_type, "{case}: role");
        assert_eq!(x.frozen, y.frozen, "{case}: synapse frozen");
    }
    assert_eq!(a.neurons.len(), e.neurons.len(), "{case}: neuron count");
    for (x, y) in a.neurons.iter().zip(&e.neurons) {
        assert_eq!(x.uuid, y.uuid, "{case}: neuron uuid");
        assert_eq!(x.bias.to_bits(), y.bias.to_bits(), "{case}: bias");
    }
    assert_eq!(
        crate::creature_to_json(a).unwrap(),
        crate::creature_to_json(e).unwrap(),
        "{case}: serialised creature"
    );
    assert_eq!(
        compile_creature(a).is_ok(),
        compile_creature(e).is_ok(),
        "{case}: compiles"
    );
    assert!(compile_creature(a).is_ok(), "{case}: result must compile");
    assert_eq!(
        format!("{:?}", crate::validate_creature_topology(a)),
        format!("{:?}", crate::validate_creature_topology(e)),
        "{case}: topology validation"
    );
    let mut net_a = compile_creature(a).unwrap();
    let mut net_e = compile_creature(e).unwrap();
    for record in records(creature, ranges) {
        let out_a = net_a.activate(&record, creature.output);
        let out_e = net_e.activate(&record, creature.output);
        let bits_a: Vec<u32> = out_a.iter().map(|v| v.to_bits()).collect();
        let bits_e: Vec<u32> = out_e.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits_a, bits_e, "{case}: activation on {record:?}");
    }
    Ok(actual.clone())
}

/// [`compare`], plus the number of drops the fixture must produce.
fn assert_same(
    case: &str,
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    expected_drops: usize,
) -> SaturatedInputDrop {
    let result = compare(case, creature, ranges).unwrap_or_else(|e| panic!("{case}: {e:?}"));
    assert_eq!(result.dropped.len(), expected_drops, "{case}: drop count");
    result
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

#[test]
fn nothing_is_removed_when_every_candidate_is_unsaturated() {
    // bias 3.5, both inputs in [-3,-2]: full = [-2.5,-0.5] is flat, but without
    // either input it is [0.5,1.5], not flat, so 0 drops. A second neuron with
    // positive bias on [0,1] inputs is never flat at all.
    let creature = creature_with(
        4,
        vec![
            neuron("hidden", "a", 3.5, "ReLU"),
            neuron("hidden", "b", 1.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "a", 1.0),
            synapse("input-1", "a", 1.0),
            synapse("input-2", "b", 1.0),
            synapse("input-3", "b", 1.0),
            synapse("a", "output-0", 1.0),
            synapse("b", "output-0", 1.0),
        ],
    );
    let ranges = [
        range("input-0", -3.0, -2.0),
        range("input-1", -3.0, -2.0),
        range("input-2", 0.0, 1.0),
        range("input-3", 0.0, 1.0),
    ];
    let result = assert_same("no removals", &creature, &ranges, 0);
    assert_eq!(result.creature, creature);
}

#[test]
fn the_first_synapse_index_is_dropped() {
    // h = ReLU(-6 + [0,1] + [0,1]) = 0; input-0 -> h is synapse 0 and goes
    // (remaining [-6,-5]); input-1 is the last inward edge and stays: 1 drop.
    let (h, synapses) = saturated_relu("h", &[0, 1]);
    let creature = creature_with(
        2,
        vec![h, neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses,
    );
    let result = assert_same("first index", &creature, &unit_ranges(2), 1);
    assert_eq!(result.creature.synapses.len(), 2);
    assert_eq!(result.creature.synapses[0].from_uuid, "input-1");
}

#[test]
fn the_last_synapse_index_is_dropped() {
    // bias 1, input-0 in [-5,-4], input-1 in [0,1]: full [-4,-2] is flat.
    // Without input-0 it is [1,2], not flat, so input-0 stays. Without input-1
    // it is [-4,-3], flat, so input-1 goes. input-1 -> h is listed last: 1 drop
    // at the final index.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "h", 1.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("h", "output-0", 1.0),
            synapse("input-0", "h", 1.0),
            synapse("input-1", "h", 1.0),
        ],
    );
    let ranges = [range("input-0", -5.0, -4.0), range("input-1", 0.0, 1.0)];
    let result = assert_same("last index", &creature, &ranges, 1);
    assert_eq!(result.dropped[0].from_uuid, "input-1");
    assert_eq!(result.creature.synapses.len(), 2);
}

#[test]
fn adjacent_synapse_indices_are_dropped() {
    // One ReLU neuron reads four inputs at bias -6: full [-6,-2] is flat, and
    // the first three inward edges (adjacent indices 0, 1, 2) go: 3 drops.
    let (h, synapses) = saturated_relu("h", &[0, 1, 2, 3]);
    let creature = creature_with(
        4,
        vec![h, neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses,
    );
    let result = assert_same("adjacent", &creature, &unit_ranges(4), 3);
    assert_eq!(result.creature.synapses.len(), 2);
}

#[test]
fn sparse_synapse_indices_are_dropped_from_a_shuffled_list() {
    // Four saturated neurons of three inputs each (2 drops apiece = 8) beside
    // one unsaturated neuron (bias 1) of two inputs, whose edges stay. The
    // synapse list is shuffled with a fixed seed so dropped indices are spread.
    let mut neurons = vec![neuron("output", "output-0", 0.0, "IDENTITY")];
    let mut synapses = Vec::new();
    for j in 0..4 {
        let name = format!("s{j}");
        let (n, s) = saturated_relu(&name, &[j, j + 1, j + 2]);
        neurons.push(n);
        synapses.extend(s);
    }
    neurons.push(neuron("hidden", "u", 1.0, "ReLU"));
    synapses.push(synapse("input-0", "u", 1.0));
    synapses.push(synapse("input-5", "u", 1.0));
    synapses.push(synapse("u", "output-0", 1.0));
    SplitMix64(1031).shuffle(&mut synapses);
    let creature = creature_with(6, neurons, synapses);
    let result = assert_same("sparse", &creature, &unit_ranges(6), 8);
    // 4 * (3 inward + 1 outward) + 3 from `u`, less 8 drops.
    assert_eq!(result.creature.synapses.len(), 16 + 3 - 8);
}

#[test]
fn every_candidate_saturated_drops_one_edge_from_each() {
    // Six ReLU neurons of two inputs each at bias -6: every one is a candidate,
    // each drops its first inward edge: 6 drops of 18 synapses.
    let mut neurons = vec![neuron("output", "output-0", 0.0, "IDENTITY")];
    let mut synapses = Vec::new();
    for j in 0..6 {
        let name = format!("s{j}");
        let (n, s) = saturated_relu(&name, &[j % 4, (j + 1) % 4]);
        neurons.push(n);
        synapses.extend(s);
    }
    let creature = creature_with(4, neurons, synapses);
    assert_same("dense", &creature, &unit_ranges(4), 6);
}

#[test]
fn the_most_removable_case_still_keeps_one_inward_edge_per_neuron() {
    // One inward edge per neuron is always kept, so 100% of synapses can never
    // drop. The maximum is a single neuron reading five inputs: full is
    // [-6,-1], flat, and 4 of its 6 synapses (the first four inward edges) go.
    let (h, synapses) = saturated_relu("h", &[0, 1, 2, 3, 4]);
    let creature = creature_with(
        5,
        vec![h, neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses,
    );
    let result = assert_same("maximum", &creature, &unit_ranges(5), 4);
    assert_eq!(result.creature.synapses.len(), 2);
}

#[test]
fn neurons_sharing_a_uuid_are_refused_identically() {
    // Two listed hidden neurons share the uuid "h", so each would collect the
    // same inward synapses (indices 0, 1, 2 of input-0..2 -> h). Before Issue
    // #1038 the creature compiled and both sides reported the shared drops once
    // per listed neuron: five drops for three removed synapses. A repeated
    // neuron uuid is now refused at compile time, so both sides answer with the
    // same InvalidCreature error naming it, and nothing is reported dropped.
    let (h, mut synapses) = saturated_relu("h", &[0, 1, 2]);
    let (h_again, _) = saturated_relu("h", &[0, 1, 2]);
    let (g, g_synapses) = saturated_relu("g", &[3, 4]);
    synapses.extend(g_synapses);
    let creature = creature_with(
        5,
        vec![h, h_again, g, neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses,
    );
    let result = compare("shared uuid", &creature, &unit_ranges(5));
    assert_eq!(
        result,
        Err(SaturatedInputError::InvalidCreature(
            "Duplicate neuron UUID: h".to_string()
        ))
    );
}

#[test]
fn repeated_drop_indices_are_consumed_whole_and_do_not_stall_the_cursor() {
    // Issue #1038 made repeated indices unreachable through the public entry
    // point (it refuses two listed neurons sharing a uuid), so the cursor is
    // driven directly with the drop list the old shared-uuid fixture produced:
    // indices 0, 0, 1, 1 and 4. Six synapses tagged by weight; the survivors
    // are indices 2, 3 and 5. A cursor that stalls on a repeat would stop at
    // the first 0 and retain index 4 (and the second copy of each).
    let synapses: Vec<SynapseExport> = (0..6)
        .map(|i| synapse(&format!("input-{i}"), "h", f64::from(i)))
        .collect();
    let drops = [0_usize, 0, 1, 1, 4];

    let kept = retain_undropped(&synapses, drops);

    // Reference: the pre-change binary-search filter, an independent route.
    let sorted: Vec<(usize, bool)> = drops.iter().map(|&d| (d, false)).collect();
    let expected: Vec<SynapseExport> = synapses
        .iter()
        .enumerate()
        .filter(|(i, _)| sorted.binary_search_by_key(i, |&(d, _)| d).is_err())
        .map(|(_, s)| s.clone())
        .collect();
    let weights: Vec<f64> = kept.iter().map(|s| s.weight).collect();
    assert_eq!(weights, vec![2.0, 3.0, 5.0], "hand-derived survivors");
    assert_eq!(kept, expected);
}

#[test]
fn a_source_feeding_two_saturated_neurons_is_dropped_from_each() {
    // Drop indices are always distinct: a repeated neuron uuid, the one shape
    // that could repeat one, is refused by
    // `neurons_sharing_a_uuid_are_refused_identically`. What can repeat is the
    // source:
    // input-0 feeds both h1 (index 0) and h2 (index 2), each with input-1.
    // Each neuron is -6 + [0,2] = [-6,-4], flat; its input-0 edge goes and the
    // last inward edge stays: 2 drops.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "h1", -6.0, "ReLU"),
            neuron("hidden", "h2", -6.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "h1", 1.0),
            synapse("input-1", "h1", 1.0),
            synapse("input-0", "h2", 1.0),
            synapse("input-1", "h2", 1.0),
            synapse("h1", "output-0", 1.0),
            synapse("h2", "output-0", 1.0),
        ],
    );
    let result = assert_same("shared source", &creature, &unit_ranges(2), 2);
    assert_eq!(result.creature.synapses.len(), 4);
}

#[test]
fn duplicate_parallel_synapses_are_refused_identically() {
    // The same from/to twice (distinct indices) does not compile, so both
    // sides answer with the same InvalidCreature error.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "h", -6.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "h", 1.0),
            synapse("input-0", "h", 1.0),
            synapse("input-1", "h", 1.0),
            synapse("h", "output-0", 1.0),
        ],
    );
    let result = compare("duplicate parallel", &creature, &unit_ranges(2));
    assert!(matches!(
        result,
        Err(SaturatedInputError::InvalidCreature(_))
    ));
}

#[test]
fn if_role_synapses_are_kept_in_order_between_droppable_edges() {
    // `iff` is an IF neuron with condition/positive/negative edges interleaved
    // with the edges of r2, a saturated ReLU (bias -5, input-3 and input-4 in
    // [0,1]): input-3 -> r2 goes, 1 drop. `r` is a saturated ReLU with one
    // typed inward edge, so it is skipped: 0 drops. Total 1.
    let creature = creature_with(
        5,
        vec![
            neuron("hidden", "iff", 0.0, "IF"),
            neuron("hidden", "r", -5.0, "ReLU"),
            neuron("hidden", "r2", -5.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            typed("input-0", "iff", "condition"),
            synapse("input-3", "r2", 1.0),
            typed("input-1", "iff", "positive"),
            synapse("input-4", "r2", 1.0),
            typed("input-2", "iff", "negative"),
            typed("input-3", "r", "condition"),
            synapse("input-4", "r", 1.0),
            synapse("iff", "output-0", 1.0),
            synapse("r", "output-0", 1.0),
            synapse("r2", "output-0", 1.0),
        ],
    );
    let result = assert_same("IF roles", &creature, &unit_ranges(5), 1);
    assert_eq!(result.dropped[0].to_uuid, "r2");
    let roles = |c: &CreatureExport| -> Vec<(String, String, Option<String>)> {
        c.synapses
            .iter()
            .filter(|s| s.synapse_type.is_some())
            .map(|s| {
                (
                    s.from_uuid.clone(),
                    s.to_uuid.clone(),
                    s.synapse_type.clone(),
                )
            })
            .collect()
    };
    assert_eq!(roles(&result.creature), roles(&creature));
    assert_eq!(roles(&creature).len(), 4);
}

#[test]
fn corpus_dependence_is_reported_per_drop() {
    // a = ReLU(-5 + in0 + in1) with ranged inputs: in0 -> a goes, true.
    // t = ReLU(-10 + l0 + l1) with LOGISTIC sources (each in [0,1] with no
    // range): l0 -> t goes, false. l0 and l1 also feed output-0, so neither is
    // orphaned. 2 drops.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "l0", 0.0, "LOGISTIC"),
            neuron("hidden", "l1", 0.0, "LOGISTIC"),
            neuron("hidden", "t", -10.0, "ReLU"),
            neuron("hidden", "a", -5.0, "ReLU"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            synapse("input-0", "l0", 1.0),
            synapse("input-1", "l1", 1.0),
            synapse("l0", "t", 1.0),
            synapse("input-0", "a", 1.0),
            synapse("l1", "t", 1.0),
            synapse("input-1", "a", 1.0),
            synapse("t", "output-0", 1.0),
            synapse("a", "output-0", 1.0),
            synapse("l0", "output-0", 1.0),
            synapse("l1", "output-0", 1.0),
        ],
    );
    let result = assert_same("corpus flags", &creature, &unit_ranges(2), 2);
    let flags: Vec<bool> = result.dropped.iter().map(|d| d.corpus_dependent).collect();
    assert_eq!(flags, vec![false, true]);
}

#[test]
fn an_orphaned_hidden_source_is_removed_by_the_cascade() {
    // output-0 is STEP, bias 10, reading b and input-1 (both in [-1,1]): full
    // [8,12] > 0. Without b it is [9,11], still flat, so b -> output-0 goes
    // (1 drop). b is left with no outward edge and is removed with input-0 -> b.
    let creature = creature_with(
        2,
        vec![
            neuron("hidden", "b", 0.0, "IDENTITY"),
            neuron("output", "output-0", 10.0, "STEP"),
        ],
        vec![
            synapse("input-0", "b", 1.0),
            synapse("b", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    let ranges = [range("b", -1.0, 1.0), range("input-1", -1.0, 1.0)];
    let result = assert_same("orphan cascade", &creature, &ranges, 1);
    // Only `b` is orphaned and removed.
    assert_eq!(result.removed_neurons, 1);
}

#[test]
fn a_randomised_sweep_matches_the_reference() {
    for seed in 1..=20u64 {
        for &(inputs, hidden) in &[(3usize, 2usize), (6, 4), (8, 6)] {
            let mut rng = SplitMix64(seed);
            let fraction = rng.unit();
            let mut neurons = vec![neuron("output", "output-0", 0.0, "IDENTITY")];
            let mut synapses = Vec::new();
            let mut expected = 0;
            for j in 0..hidden {
                let name = format!("h{j}");
                let width = 2 + rng.below(2);
                // `width` distinct consecutive inputs from a random start.
                let start = rng.below(inputs);
                let picks: Vec<usize> = (0..width).map(|k| (start + k) % inputs).collect();
                if rng.unit() < fraction {
                    // Saturated: bias -6 with at most three inputs in [0,1]
                    // leaves `width - 1` drops.
                    let (n, s) = saturated_relu(&name, &picks);
                    neurons.push(n);
                    synapses.extend(s);
                    expected += width - 1;
                } else {
                    // Bias +1 puts the preactivation in [1, 1 + width]: never
                    // flat, so nothing drops.
                    neurons.push(neuron("hidden", &name, 1.0, "ReLU"));
                    for i in &picks {
                        synapses.push(synapse(&format!("input-{i}"), &name, 1.0));
                    }
                    synapses.push(synapse(&name, "output-0", 1.0));
                }
            }
            rng.shuffle(&mut synapses);
            let creature = creature_with(inputs, neurons, synapses);
            let case = format!("sweep seed {seed} shape {inputs}x{hidden}");
            assert_same(&case, &creature, &unit_ranges(inputs), expected);
        }
    }
}

#[test]
fn an_invalid_range_is_the_same_error() {
    let (h, synapses) = saturated_relu("h", &[0, 1]);
    let creature = creature_with(
        2,
        vec![h, neuron("output", "output-0", 0.0, "IDENTITY")],
        synapses,
    );
    let result = compare("unknown range", &creature, &[range("nope", 0.0, 1.0)]);
    assert!(matches!(result, Err(SaturatedInputError::InvalidRange(_))));
}

#[test]
fn an_uncompilable_creature_is_the_same_error() {
    let creature = creature_with(
        1,
        vec![neuron("output", "output-0", 0.0, "IDENTITY")],
        vec![synapse("input-0", "ghost", 1.0)],
    );
    let result = compare("uncompilable", &creature, &[]);
    assert!(matches!(
        result,
        Err(SaturatedInputError::InvalidCreature(_))
    ));
}

#[test]
fn a_frozen_cascade_refusal_is_the_same_error() {
    // b is fed by a frozen hidden f; dropping b -> output-0 would orphan b and
    // then f, which breaks the frozen-topology rule.
    let mut creature = creature_with(
        2,
        vec![
            neuron("hidden", "f", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.0, "IDENTITY"),
            neuron("output", "output-0", 10.0, "STEP"),
        ],
        vec![
            synapse("input-0", "f", 1.0),
            synapse("f", "b", 1.0),
            synapse("b", "output-0", 1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    );
    creature.neurons[0].frozen = Some(true);
    let ranges = [range("b", -1.0, 1.0), range("input-1", -1.0, 1.0)];
    let result = compare("frozen cascade", &creature, &ranges);
    assert!(matches!(
        result,
        Err(SaturatedInputError::FrozenTopology(_))
    ));
}
