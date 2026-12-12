//! Issue #929 — the reverse-topological loop trains IF / MINIMUM / MAXIMUM /
//! MEAN neurons itself instead of handing them back as
//! [`PropagateOutcome::Special`].
//!
//! `propagate_topological_loop_with_roles` takes the synapse roles beside the
//! usual input, selects the links that carried each aggregate's activation on
//! this record, and backpropagates through them as an `IDENTITY` sum:
//!
//! - `MINIMUM` / `MAXIMUM`: the single winning link (first wins a tie);
//! - `IF`: the taken branch — positive and standard links when the condition
//!   links sum above zero, negative links otherwise; condition links gate and
//!   never carry error;
//! - `MEAN`: every inward link.
//!
//! The reference behaviour is NEAT-AI-Backpropagation's
//! `PropagateLayout::linearise_aggregates`, which rewrites the inward lists
//! and presents each aggregate as `IDENTITY` before calling the checked loop.
//! [`reference_linearise`] below is that implementation kept verbatim in
//! shape (an independent route to the same answer), and the differential
//! tests pin the in-loop selection to it bit for bit.

use neat_core::SquashType;
use neat_core::SynapseType;
use neat_core::topological_backprop::{
    NeuronInput, PropagateError, PropagateInput, PropagateOutcome, PropagateOutput, SynapseInput,
    propagate_topological_loop_checked, propagate_topological_loop_with_roles,
};

const NEURON_TYPE_INPUT: u8 = 0;
const NEURON_TYPE_HIDDEN: u8 = 1;
const NEURON_TYPE_OUTPUT: u8 = 2;

fn neuron(squash: SquashType, neuron_type: u8, activation: f32, bias: f32) -> NeuronInput {
    NeuronInput {
        squash_type: squash as u8,
        neuron_type,
        propagate_needed: true,
        update_needed: true,
        hint_value: 0.0,
        range_low: -1.0e6,
        range_high: 1.0e6,
        adjusted_activation: activation,
        adjusted_bias: bias,
    }
}

fn input_neuron(activation: f32) -> NeuronInput {
    neuron(SquashType::Identity, NEURON_TYPE_INPUT, activation, 0.0)
}

fn synapse(from: u32, to: u32, weight: f32) -> SynapseInput {
    SynapseInput {
        from,
        to,
        original_weight: weight,
        adjusted_weight: weight,
        is_self_loop: from == to,
    }
}

/// A creature in the shape every caller hands the loop: export-order inward
/// lists, outputs last, reverse order over the non-inputs.
struct Creature {
    neurons: Vec<NeuronInput>,
    synapses: Vec<SynapseInput>,
    roles: Vec<SynapseType>,
    input_count: u32,
    output_count: u32,
    expected: Vec<f32>,
}

/// Owned inward tables built from the synapse list.
struct Tables {
    starts: Vec<u32>,
    counts: Vec<u32>,
    indices: Vec<u32>,
    order: Vec<u32>,
}

impl Creature {
    fn tables(&self) -> Tables {
        let n = self.neurons.len();
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (idx, s) in self.synapses.iter().enumerate() {
            lists[s.to as usize].push(idx as u32);
        }
        let mut starts = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n);
        let mut indices = Vec::new();
        for list in &lists {
            starts.push(indices.len() as u32);
            counts.push(list.len() as u32);
            indices.extend_from_slice(list);
        }
        let order = (self.input_count as usize..n)
            .rev()
            .map(|i| i as u32)
            .collect();
        Tables {
            starts,
            counts,
            indices,
            order,
        }
    }

    fn input<'a>(&'a self, tables: &'a Tables, neurons: &'a [NeuronInput]) -> PropagateInput<'a> {
        PropagateInput {
            neurons,
            synapses: &self.synapses,
            inward_starts: &tables.starts,
            inward_counts: &tables.counts,
            inward_synapse_indices: &tables.indices,
            reverse_topo_order: &tables.order,
            expected: &self.expected,
            input_count: self.input_count,
            output_count: self.output_count,
            plank_constant: 1.0e-6,
            normalise_gradients: false,
        }
    }

    fn run(&self) -> PropagateOutput {
        let tables = self.tables();
        let input = self.input(&tables, &self.neurons);
        propagate_topological_loop_with_roles(&input, &self.roles)
            .expect("a clean creature propagates")
            .0
    }

    /// The reference: linearise the inward lists the way
    /// NEAT-AI-Backpropagation does, present aggregates as IDENTITY and call
    /// the plain checked loop.
    fn run_reference(&self) -> PropagateOutput {
        let mut tables = self.tables();
        reference_linearise(self, &mut tables);
        let presented: Vec<NeuronInput> = self
            .neurons
            .iter()
            .map(|n| {
                let mut p = n.clone();
                if SquashType::from(n.squash_type).is_aggregate() {
                    p.squash_type = SquashType::Identity as u8;
                }
                p
            })
            .collect();
        let input = self.input(&tables, &presented);
        propagate_topological_loop_checked(&input)
            .expect("the reference propagates")
            .0
    }
}

/// NEAT-AI-Backpropagation `PropagateLayout::linearise_aggregates`, kept as
/// the differential reference (Issue #929: "its current behaviour is the
/// reference").
fn reference_linearise(creature: &Creature, tables: &mut Tables) {
    let link_value = |syn_idx: u32| -> f64 {
        let s = &creature.synapses[syn_idx as usize];
        f64::from(s.adjusted_weight)
            * f64::from(creature.neurons[s.from as usize].adjusted_activation)
    };
    let pristine = tables.indices.clone();
    for (prop_index, n) in creature.neurons.iter().enumerate() {
        let squash = SquashType::from(n.squash_type);
        if !squash.is_aggregate() || n.neuron_type == NEURON_TYPE_INPUT {
            continue;
        }
        let start = tables.starts[prop_index] as usize;
        let count = tables.counts[prop_index] as usize;
        let links: Vec<(u32, SynapseType)> = pristine[start..start + count]
            .iter()
            .filter(|&&s| {
                let syn = &creature.synapses[s as usize];
                syn.from != syn.to
            })
            .map(|&s| (s, creature.roles[s as usize]))
            .collect();
        let mut written = 0usize;
        match squash {
            SquashType::Minimum | SquashType::Maximum => {
                let mut best: Option<(u32, f64)> = None;
                for &(syn_idx, _) in &links {
                    let value = link_value(syn_idx);
                    let better = match best {
                        None => true,
                        Some((_, b)) if squash == SquashType::Minimum => value < b,
                        Some((_, b)) => value > b,
                    };
                    if better {
                        best = Some((syn_idx, value));
                    }
                }
                if let Some((syn_idx, _)) = best {
                    tables.indices[start] = syn_idx;
                    written = 1;
                }
            }
            SquashType::If => {
                let condition: f64 = links
                    .iter()
                    .filter(|(_, role)| matches!(role, SynapseType::Condition))
                    .map(|&(s, _)| link_value(s))
                    .sum();
                let take_positive = condition > 0.0;
                for &(syn_idx, role) in &links {
                    let carries = match role {
                        SynapseType::Condition => false,
                        SynapseType::Negative => !take_positive,
                        SynapseType::Positive | SynapseType::Standard => take_positive,
                    };
                    if carries {
                        tables.indices[start + written] = syn_idx;
                        written += 1;
                    }
                }
            }
            _ => {
                for &(syn_idx, _) in &links {
                    tables.indices[start + written] = syn_idx;
                    written += 1;
                }
            }
        }
        tables.counts[prop_index] = written as u32;
    }
}

/// Three inputs feeding one aggregate output.
fn single_aggregate(
    squash: SquashType,
    activations: [f32; 3],
    weights: [f32; 3],
    roles: [SynapseType; 3],
    output_activation: f32,
    expected: f32,
) -> Creature {
    Creature {
        neurons: vec![
            input_neuron(activations[0]),
            input_neuron(activations[1]),
            input_neuron(activations[2]),
            neuron(squash, NEURON_TYPE_OUTPUT, output_activation, 0.1),
        ],
        synapses: vec![
            synapse(0, 3, weights[0]),
            synapse(1, 3, weights[1]),
            synapse(2, 3, weights[2]),
        ],
        roles: roles.to_vec(),
        input_count: 3,
        output_count: 1,
        expected: vec![expected],
    }
}

/// Which synapses received a weight update (count > 0).
fn trained_synapses(output: &PropagateOutput) -> Vec<usize> {
    output
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, d)| d.count > 0.0)
        .map(|(i, _)| i)
        .collect()
}

fn assert_standard(outcome: &PropagateOutcome) {
    assert!(
        matches!(outcome, PropagateOutcome::Standard(_)),
        "expected a Standard outcome, got {outcome:?}"
    );
}

const STD3: [SynapseType; 3] = [SynapseType::Standard; 3];

#[test]
fn minimum_trains_only_the_smallest_link() {
    // Link values w·a: 0.5, 0.2, 0.9 — the minimum is synapse 1.
    let creature = single_aggregate(
        SquashType::Minimum,
        [0.5, 0.2, 0.9],
        [1.0, 1.0, 1.0],
        STD3,
        0.3,
        0.8,
    );
    let out = creature.run();
    assert_standard(&out.neurons[3]);
    assert_eq!(trained_synapses(&out), vec![1]);
}

#[test]
fn maximum_trains_only_the_largest_link() {
    // Link values w·a: 0.5, -0.4, 0.45 — the maximum is synapse 0.
    let creature = single_aggregate(
        SquashType::Maximum,
        [0.5, 0.2, 0.9],
        [1.0, -2.0, 0.5],
        STD3,
        0.6,
        0.1,
    );
    let out = creature.run();
    assert_standard(&out.neurons[3]);
    assert_eq!(trained_synapses(&out), vec![0]);
}

#[test]
fn a_tie_goes_to_the_first_link_in_the_inward_list() {
    // Link values 0.4, 0.4, 0.9: MINIMUM ties between synapses 0 and 1.
    let creature = single_aggregate(
        SquashType::Minimum,
        [0.4, 0.4, 0.9],
        [1.0, 1.0, 1.0],
        STD3,
        0.5,
        0.9,
    );
    assert_eq!(trained_synapses(&creature.run()), vec![0]);
}

#[test]
fn if_with_a_positive_condition_trains_the_positive_branch_only() {
    // Condition 1.0·0.7 > 0, so the positive link (1) carries; the condition
    // link (0) and the negative link (2) do not.
    let creature = single_aggregate(
        SquashType::If,
        [0.7, 0.3, 0.6],
        [1.0, 1.0, 1.0],
        [
            SynapseType::Condition,
            SynapseType::Positive,
            SynapseType::Negative,
        ],
        0.4,
        0.9,
    );
    let out = creature.run();
    assert_standard(&out.neurons[3]);
    assert_eq!(trained_synapses(&out), vec![1]);
}

#[test]
fn if_with_a_non_positive_condition_trains_the_negative_branch_only() {
    // Condition -1.0·0.7 <= 0, so only the negative link (2) carries.
    let creature = single_aggregate(
        SquashType::If,
        [0.7, 0.3, 0.6],
        [-1.0, 1.0, 1.0],
        [
            SynapseType::Condition,
            SynapseType::Positive,
            SynapseType::Negative,
        ],
        0.7,
        0.1,
    );
    assert_eq!(trained_synapses(&creature.run()), vec![2]);
}

#[test]
fn an_untyped_if_link_reads_as_the_positive_arm() {
    let creature = single_aggregate(
        SquashType::If,
        [0.7, 0.3, 0.6],
        [1.0, 1.0, 1.0],
        [
            SynapseType::Condition,
            SynapseType::Standard,
            SynapseType::Negative,
        ],
        0.4,
        0.9,
    );
    assert_eq!(trained_synapses(&creature.run()), vec![1]);
}

#[test]
fn if_with_no_carrying_link_still_trains_its_bias() {
    // Every link is a condition link: nothing carries, the bias still moves.
    let creature = single_aggregate(
        SquashType::If,
        [0.7, 0.3, 0.6],
        [1.0, 1.0, 1.0],
        [SynapseType::Condition; 3],
        0.4,
        0.9,
    );
    let out = creature.run();
    assert!(trained_synapses(&out).is_empty());
    match out.neurons[3] {
        PropagateOutcome::Standard(s) => assert_eq!(s.bias_count_delta, 1),
        other => panic!("expected Standard, got {other:?}"),
    }
}

#[test]
fn mean_trains_every_inward_link() {
    let creature = single_aggregate(
        SquashType::Mean,
        [0.5, 0.2, 0.9],
        [1.0, 1.0, 1.0],
        STD3,
        0.53,
        0.9,
    );
    let out = creature.run();
    assert_standard(&out.neurons[3]);
    assert_eq!(trained_synapses(&out), vec![0, 1, 2]);
}

/// inputs 0,1,2 → hidden 3 = MINIMUM(0,1), hidden 4 = MEAN(1,2) → output 5 =
/// MAXIMUM(3,4). Hidden 3 wins the output, so only it is blamed, and the
/// blame reaches its own winning link.
fn aggregate_chain() -> Creature {
    Creature {
        neurons: vec![
            input_neuron(0.8),
            input_neuron(0.6),
            input_neuron(0.1),
            neuron(SquashType::Minimum, NEURON_TYPE_HIDDEN, 0.6, 0.0),
            neuron(SquashType::Mean, NEURON_TYPE_HIDDEN, 0.35, 0.0),
            neuron(SquashType::Maximum, NEURON_TYPE_OUTPUT, 0.6, 0.0),
        ],
        synapses: vec![
            synapse(0, 3, 1.0), // 0: value 0.8
            synapse(1, 3, 1.0), // 1: value 0.6 — MINIMUM winner
            synapse(1, 4, 1.0), // 2
            synapse(2, 4, 1.0), // 3
            synapse(3, 5, 1.0), // 4: value 0.6 — MAXIMUM winner
            synapse(4, 5, 1.0), // 5: value 0.35
        ],
        roles: vec![SynapseType::Standard; 6],
        input_count: 3,
        output_count: 1,
        expected: vec![0.2],
    }
}

#[test]
fn a_chain_of_aggregates_carries_blame_down_the_winning_path() {
    let out = aggregate_chain().run();
    assert_standard(&out.neurons[5]);
    assert_standard(&out.neurons[3]);
    assert_eq!(out.neurons[4], PropagateOutcome::Skipped);
    assert_eq!(trained_synapses(&out), vec![1, 4]);
}

#[test]
fn no_outcome_is_ever_special() {
    for creature in [
        aggregate_chain(),
        single_aggregate(
            SquashType::If,
            [0.7, 0.3, 0.6],
            [1.0, 1.0, 1.0],
            [
                SynapseType::Condition,
                SynapseType::Positive,
                SynapseType::Negative,
            ],
            0.4,
            0.9,
        ),
    ] {
        for outcome in creature.run().neurons {
            assert!(
                !matches!(outcome, PropagateOutcome::Special { .. }),
                "Special outcome: {outcome:?}"
            );
        }
    }
}

/// A mixed creature: standard hidden neurons upstream and downstream of every
/// aggregate kind, a self-loop on an aggregate, and an untyped IF link.
fn mixed_creature() -> Creature {
    Creature {
        neurons: vec![
            input_neuron(0.9),
            input_neuron(-0.4),
            input_neuron(0.3),
            neuron(SquashType::Tanh, NEURON_TYPE_HIDDEN, 0.42, 0.05), // 3
            neuron(SquashType::If, NEURON_TYPE_HIDDEN, 0.5, 0.1),     // 4
            neuron(SquashType::Minimum, NEURON_TYPE_HIDDEN, -0.2, 0.0), // 5
            neuron(SquashType::Mean, NEURON_TYPE_HIDDEN, 0.3, -0.1),  // 6
            neuron(SquashType::Logistic, NEURON_TYPE_HIDDEN, 0.61, 0.2), // 7
            neuron(SquashType::Maximum, NEURON_TYPE_OUTPUT, 0.61, 0.0), // 8
            neuron(SquashType::Identity, NEURON_TYPE_OUTPUT, 0.25, 0.1), // 9
        ],
        synapses: vec![
            synapse(0, 3, 0.7),  // 0
            synapse(1, 3, -0.3), // 1
            synapse(2, 4, 1.2),  // 2 condition
            synapse(3, 4, 0.8),  // 3 positive
            synapse(1, 4, 0.5),  // 4 negative
            synapse(0, 4, 0.4),  // 5 untyped → positive
            synapse(4, 4, 0.1),  // 6 self-loop on the IF
            synapse(3, 5, 0.9),  // 7
            synapse(1, 5, 0.6),  // 8
            synapse(4, 6, 0.5),  // 9
            synapse(5, 6, 0.5),  // 10
            synapse(6, 7, 1.1),  // 11
            synapse(5, 7, -0.4), // 12
            synapse(7, 8, 1.0),  // 13
            synapse(3, 8, 0.9),  // 14
            synapse(6, 9, 0.8),  // 15
        ],
        roles: vec![
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Condition,
            SynapseType::Positive,
            SynapseType::Negative,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
            SynapseType::Standard,
        ],
        input_count: 3,
        output_count: 2,
        expected: vec![0.9, -0.3],
    }
}

#[test]
fn in_loop_selection_matches_the_backpropagation_linearisation_bit_for_bit() {
    let creature = mixed_creature();
    let out = creature.run();
    // Guard against a vacuous pass: the aggregates really are trained.
    assert_standard(&out.neurons[4]);
    assert_standard(&out.neurons[8]);
    assert_eq!(out, creature.run_reference());
}

#[test]
fn the_negative_if_branch_matches_the_reference_too() {
    let mut creature = mixed_creature();
    creature.synapses[2].adjusted_weight = -1.2;
    creature.synapses[2].original_weight = -1.2;
    let out = creature.run();
    assert_standard(&out.neurons[4]);
    assert_eq!(out, creature.run_reference());
}

#[test]
fn a_creature_without_aggregates_matches_the_checked_loop_bit_for_bit() {
    let mut creature = mixed_creature();
    for n in creature.neurons.iter_mut().skip(3) {
        if SquashType::from(n.squash_type).is_aggregate() {
            n.squash_type = SquashType::Identity as u8;
        }
    }
    let tables = creature.tables();
    let input = creature.input(&tables, &creature.neurons);
    let checked = propagate_topological_loop_checked(&input).unwrap();
    let with_roles = propagate_topological_loop_with_roles(&input, &creature.roles).unwrap();
    assert_eq!(with_roles, checked);
}

#[test]
fn the_fallback_counts_match_the_reference() {
    let creature = mixed_creature();
    let tables = creature.tables();
    let input = creature.input(&tables, &creature.neurons);
    let (_, counts) = propagate_topological_loop_with_roles(&input, &creature.roles).unwrap();

    let mut ref_tables = creature.tables();
    reference_linearise(&creature, &mut ref_tables);
    let presented: Vec<NeuronInput> = creature
        .neurons
        .iter()
        .map(|n| {
            let mut p = n.clone();
            if SquashType::from(n.squash_type).is_aggregate() {
                p.squash_type = SquashType::Identity as u8;
            }
            p
        })
        .collect();
    let ref_input = creature.input(&ref_tables, &presented);
    let (_, ref_counts) = propagate_topological_loop_checked(&ref_input).unwrap();
    assert_eq!(counts, ref_counts);
}

#[test]
fn a_roles_table_of_the_wrong_length_is_refused_naming_both_lengths() {
    let creature = mixed_creature();
    let tables = creature.tables();
    let input = creature.input(&tables, &creature.neurons);
    let short = &creature.roles[..5];
    assert_eq!(
        propagate_topological_loop_with_roles(&input, short),
        Err(PropagateError::SynapseRolesLengthMismatch {
            roles: 5,
            synapses: 16,
        })
    );
}

#[test]
fn an_aggregate_inward_reference_past_the_synapse_table_is_refused() {
    let creature = single_aggregate(
        SquashType::Minimum,
        [0.5, 0.2, 0.9],
        [1.0, 1.0, 1.0],
        STD3,
        0.3,
        0.8,
    );
    let mut tables = creature.tables();
    tables.indices[1] = 99;
    let input = creature.input(&tables, &creature.neurons);
    assert_eq!(
        propagate_topological_loop_with_roles(&input, &creature.roles),
        Err(PropagateError::UnknownSynapseReference {
            neuron: 3,
            synapse_ref: 99,
        })
    );
}

#[test]
fn an_if_condition_of_exactly_zero_takes_the_negative_branch() {
    // Condition 0.0·0.7 = 0, which is not above zero: the negative link (2).
    let creature = single_aggregate(
        SquashType::If,
        [0.7, 0.3, 0.6],
        [0.0, 1.0, 1.0],
        [
            SynapseType::Condition,
            SynapseType::Positive,
            SynapseType::Negative,
        ],
        0.6,
        0.1,
    );
    assert_eq!(trained_synapses(&creature.run()), vec![2]);
}

#[test]
fn a_self_loop_never_wins_an_aggregate() {
    // The self-loop's link value would be 0.0, below every real link (0.5,
    // 0.2), so it would win the MINIMUM if it took part. The real minimum is
    // synapse 1.
    let creature = Creature {
        neurons: vec![
            input_neuron(0.5),
            input_neuron(0.2),
            neuron(SquashType::Minimum, NEURON_TYPE_OUTPUT, 0.3, 0.1),
        ],
        synapses: vec![synapse(2, 2, 0.0), synapse(0, 2, 1.0), synapse(1, 2, 1.0)],
        roles: vec![SynapseType::Standard; 3],
        input_count: 2,
        output_count: 1,
        expected: vec![0.8],
    };
    assert_eq!(trained_synapses(&creature.run()), vec![2]);
}
