//! Issue #930 — the backprop core fails loud instead of hiding faults.
//!
//! Every path that used to swallow a fault (an unknown synapse reference, a
//! non-finite value, a malformed batch slice) now has a checked entry point
//! that returns a typed error naming the neuron, synapse, lane or slice at
//! fault. The legacy entry points keep their exact pre-Issue #930 behaviour
//! until the registered consumers have migrated, and a differential test pins
//! that the two agree bit-for-bit on a clean creature.
//!
//! The numerical fallbacks (safe-zone collapse, weight² and equal splits, the
//! plank-floor effective weight) are intended maths, not faults: the loop now
//! counts how often each fires so the training journal can report them.
//!
//! The legacy pins in this file call the deprecated entry points on purpose —
//! that is what keeps them pinned until the consumers migrate.
#![allow(deprecated)]

use neat_core::accumulate::{
    AccumulateBatchError, accumulate_bias_batch_4way, accumulate_bias_batch_4way_checked,
    accumulate_bias_batch_8way, accumulate_bias_batch_8way_checked, accumulate_weight_batch_4way,
    accumulate_weight_batch_4way_checked, accumulate_weight_batch_8way,
    accumulate_weight_batch_8way_checked, calculate_bias_batch_4way,
    calculate_bias_batch_4way_checked, calculate_weight_batch_4way,
    calculate_weight_batch_4way_checked,
};
use neat_core::elastic_distribution::{
    ElasticDistributionError, apply_distribute_elastic_error,
    apply_distribute_elastic_error_checked,
};
use neat_core::fused_error::{
    FusedDistributionError, apply_fused_error_distribution, apply_fused_error_distribution_checked,
};
use neat_core::topological_backprop::{
    NeuronInput, PropagateError, PropagateInput, PropagateOutcome, PropagateOutput, SynapseInput,
    propagate_topological_loop, propagate_topological_loop_checked,
};

const NEURON_TYPE_INPUT: u8 = 0;
const NEURON_TYPE_HIDDEN: u8 = 1;
const NEURON_TYPE_OUTPUT: u8 = 2;

fn make_neuron(
    squash: u8,
    neuron_type: u8,
    adjusted_activation: f32,
    adjusted_bias: f32,
) -> NeuronInput {
    NeuronInput {
        squash_type: squash,
        neuron_type,
        propagate_needed: true,
        update_needed: true,
        hint_value: 0.0,
        range_low: -1.0e6,
        range_high: 1.0e6,
        adjusted_activation,
        adjusted_bias,
    }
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

/// A clean 2-input → 1-hidden → 1-output creature with a real error seeded at
/// the output: every structure the loop touches, nothing malformed.
struct CreatureFixture {
    neurons: Vec<NeuronInput>,
    synapses: Vec<SynapseInput>,
    inward_starts: Vec<u32>,
    inward_counts: Vec<u32>,
    inward_indices: Vec<u32>,
    order: Vec<u32>,
}

fn clean_creature() -> CreatureFixture {
    let neurons = vec![
        make_neuron(1, NEURON_TYPE_INPUT, 0.6, 0.0), // ReLU input
        make_neuron(1, NEURON_TYPE_INPUT, 0.4, 0.0), // ReLU input
        make_neuron(1, NEURON_TYPE_HIDDEN, 0.5, 0.0), // ReLU hidden
        make_neuron(1, NEURON_TYPE_OUTPUT, 0.5, 0.0), // ReLU output
    ];
    let synapses = vec![synapse(0, 2, 0.5), synapse(1, 2, 0.5), synapse(2, 3, 1.0)];
    let inward_starts = vec![0u32, 0, 0, 2];
    let inward_counts = vec![0u32, 0, 2, 1];
    let inward_indices = vec![0u32, 1, 2];
    let order = vec![3u32, 2u32];
    CreatureFixture {
        neurons,
        synapses,
        inward_starts,
        inward_counts,
        inward_indices,
        order,
    }
}

fn assemble<'a>(
    neurons: &'a [NeuronInput],
    synapses: &'a [SynapseInput],
    inward_starts: &'a [u32],
    inward_counts: &'a [u32],
    inward_indices: &'a [u32],
    order: &'a [u32],
    expected: &'a [f32],
) -> PropagateInput<'a> {
    PropagateInput {
        neurons,
        synapses,
        inward_starts,
        inward_counts,
        inward_synapse_indices: inward_indices,
        reverse_topo_order: order,
        expected,
        input_count: 2,
        output_count: 1,
        plank_constant: 1e-7,
        normalise_gradients: false,
    }
}

// ---------------------------------------------------------------------------
// The unknown-synapse fault (topological_backprop.rs:387)
// ---------------------------------------------------------------------------

#[test]
fn an_unknown_synapse_reference_errors_naming_the_neuron_and_the_reference() {
    let fixture = clean_creature();
    let (neurons, synapses, order) = (fixture.neurons, fixture.synapses, fixture.order);
    // The output neuron (index 3) declares an inward synapse index 99, past
    // the synapse table (len 3).
    let inward_starts = vec![0u32, 0, 0, 2];
    let inward_counts = vec![0u32, 0, 2, 2];
    let inward_indices = vec![0u32, 1, 99u32];
    let expected = vec![1.0f32];
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );

    let error = propagate_topological_loop_checked(&input)
        .expect_err("an out-of-range synapse reference must be refused");
    assert_eq!(
        error,
        PropagateError::UnknownSynapseReference {
            neuron: 3,
            synapse_ref: 99,
        }
    );
    // The error names both halves in its text.
    let text = error.to_string();
    assert!(
        text.contains("3"),
        "the error text names the neuron: {text}"
    );
    assert!(
        text.contains("99"),
        "the error text names the reference: {text}"
    );
}

#[test]
fn the_legacy_loop_keeps_the_zeroed_self_loop_shape_until_cutover() {
    let fixture = clean_creature();
    let (neurons, synapses, order) = (fixture.neurons, fixture.synapses, fixture.order);
    let inward_starts = vec![0u32, 0, 0, 2];
    let inward_counts = vec![0u32, 0, 2, 2];
    let inward_indices = vec![0u32, 1, 99u32];
    let expected = vec![1.0f32];
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );

    // The legacy entry point still answers the phantom reference as a zeroed
    // self-loop: the output is Standard, and no phantom synapse delta exists.
    let out = propagate_topological_loop(&input);
    assert_eq!(out.neurons.len(), 4);
    assert_eq!(out.synapses.len(), 3);
    match out.neurons[3] {
        PropagateOutcome::Standard(_) => {}
        other => panic!("neuron 3: expected Standard, got {:?}", other),
    }
    // The phantom contributes nothing: every real synapse delta stays zero.
    assert!(out.synapses.iter().all(|s| {
        s.count == 0.0
            && s.total_positive_activation == 0.0
            && s.total_negative_activation == 0.0
            && s.total_positive_adjusted_value == 0.0
            && s.total_negative_adjusted_value == 0.0
    }));
}

#[test]
fn checked_and_legacy_agree_bit_for_bit_on_a_clean_creature() {
    let fixture = clean_creature();
    let (neurons, synapses, inward_starts, inward_counts, inward_indices, order) = (
        fixture.neurons,
        fixture.synapses,
        fixture.inward_starts,
        fixture.inward_counts,
        fixture.inward_indices,
        fixture.order,
    );
    let expected = vec![1.0f32];
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );

    let legacy: PropagateOutput = propagate_topological_loop(&input);
    let (checked, _counts): (PropagateOutput, _) = propagate_topological_loop_checked(&input)
        .expect("a clean creature passes the checked loop");
    assert_eq!(legacy.neurons, checked.neurons);
    assert_eq!(legacy.synapses, checked.synapses);
}

// ---------------------------------------------------------------------------
// Non-finite accumulation faults (accumulate.rs:218, :253, :415)
// ---------------------------------------------------------------------------

#[test]
fn a_non_finite_weight_target_or_activation_errors_naming_the_lane() {
    let weights = [1.0, f64::NAN, 1.0, 1.0];
    let targets = [0.5, 0.5, 0.5, 0.5];
    let activations = [0.5, 0.5, 0.5, 0.5];
    let error =
        accumulate_weight_batch_4way_checked(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a NaN weight must be refused");
    match error {
        AccumulateBatchError::NonFinite { lane, .. } => assert_eq!(lane, 1),
        other => panic!("expected NonFinite, got {:?}", other),
    }
    let text = error.to_string();
    assert!(text.contains("1"), "the error names the lane: {text}");

    let targets = [0.5, 0.5, f64::INFINITY, 0.5];
    let weights = [1.0, 1.0, 1.0, 1.0];
    let error =
        accumulate_weight_batch_4way_checked(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("an infinite target must be refused");
    match error {
        AccumulateBatchError::NonFinite { lane, .. } => assert_eq!(lane, 2),
        other => panic!("expected NonFinite, got {:?}", other),
    }

    let activations = [0.5, 0.5, 0.5, f64::NEG_INFINITY];
    let targets = [0.5, 0.5, 0.5, 0.5];
    let error =
        accumulate_weight_batch_4way_checked(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("an infinite activation must be refused");
    match error {
        AccumulateBatchError::NonFinite { lane, .. } => assert_eq!(lane, 3),
        other => panic!("expected NonFinite, got {:?}", other),
    }
}

#[test]
fn a_computed_non_finite_weight_errors_naming_the_lane() {
    // target 1e308 over the plank-floor activation 1e-7 overflows to +inf,
    // which is the accumulate.rs:253 skip today and a named error now.
    let weights = [1.0, 1.0, 1.0, 1.0];
    let targets = [1e308, 0.5, 0.5, 0.5];
    let activations = [1e-40, 0.5, 0.5, 0.5];
    let error =
        accumulate_weight_batch_4way_checked(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a computed non-finite weight must be refused");
    match error {
        AccumulateBatchError::NonFiniteComputed { lane, .. } => assert_eq!(lane, 0),
        other => panic!("expected NonFiniteComputed, got {:?}", other),
    }
    let text = error.to_string();
    assert!(text.contains("0"), "the error names the lane: {text}");
}

#[test]
fn a_non_finite_bias_input_errors_naming_the_lane() {
    let targets = [0.5, f64::NAN, 0.5, 0.5];
    let pre_acts = [0.5, 0.5, 0.5, 0.5];
    let biases = [0.0, 0.0, 0.0, 0.0];
    let error =
        accumulate_bias_batch_4way_checked(&targets, &pre_acts, &biases, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a NaN bias input must be refused");
    match error {
        AccumulateBatchError::NonFinite { lane, .. } => assert_eq!(lane, 1),
        other => panic!("expected NonFinite, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// Malformed batch slices (Issue #658 sentinels)
// ---------------------------------------------------------------------------

#[test]
fn a_short_slice_errors_naming_the_short_slice() {
    let weights = [1.0, 1.0, 1.0, 1.0];
    let targets = [0.5, 0.5, 0.5];
    let activations = [0.5, 0.5, 0.5, 0.5];
    let error =
        accumulate_weight_batch_4way_checked(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a short target slice must be refused");
    assert!(
        matches!(error, AccumulateBatchError::ShortSlice { .. }),
        "expected ShortSlice, got {:?}",
        error
    );
    let text = error.to_string();
    assert!(
        text.contains("3"),
        "the error names the short length: {text}"
    );

    // The 8-way variant names its short slice too.
    let error =
        accumulate_weight_batch_8way_checked(&[1.0; 8], &[0.5; 4], &[0.5; 8], 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a short target slice must be refused in the 8-way");
    assert!(matches!(error, AccumulateBatchError::ShortSlice { .. }));
}

#[test]
fn the_remaining_checked_entry_points_error_on_short_slices() {
    let error =
        accumulate_bias_batch_8way_checked(&[0.5; 8], &[0.5; 4], &[1.0; 8], 1e-7, 0.1, 1.0, 1.0)
            .expect_err("a short pre-activation slice must be refused in the 8-way bias");
    assert!(matches!(error, AccumulateBatchError::ShortSlice { .. }));

    let error = calculate_weight_batch_4way_checked(&[0.0; 16], 1.0, 1e-7, 0.1, 1.0, 1.0, 0.0, 0.0)
        .expect_err("a short packed_state must be refused");
    assert!(matches!(error, AccumulateBatchError::ShortSlice { .. }));

    let error =
        calculate_bias_batch_4way_checked(&[0.0; 6], &[0u8; 4], 1.0, 1e-7, 0.1, 1.0, 1.0, 0.0, 0.0)
            .expect_err("a short packed_state must be refused");
    assert!(matches!(error, AccumulateBatchError::ShortSlice { .. }));
}

#[test]
fn the_8way_weight_batch_names_a_non_finite_lane() {
    let mut activations = [0.5f64; 8];
    activations[7] = f64::NAN;
    let error = accumulate_weight_batch_8way_checked(
        &[1.0; 8],
        &[0.5; 8],
        &activations,
        1e-7,
        0.1,
        1.0,
        1.0,
    )
    .expect_err("a NaN activation must be refused in the 8-way");
    match error {
        AccumulateBatchError::NonFinite { lane, .. } => assert_eq!(lane, 7),
        other => panic!("expected NonFinite, got {:?}", other),
    }
}

#[test]
fn a_short_elastic_slice_errors_naming_the_short_slice() {
    let error = apply_distribute_elastic_error_checked(
        1.0,
        &[0.5, 0.5, 0.5],
        &[1.0, 1.0],
        &[0.4, 0.4, 0.4],
        1e-7,
    )
    .expect_err("a short safe-zone slice must be refused");
    assert!(matches!(error, ElasticDistributionError::ShortSlice { .. }));
    let text = error.to_string();
    assert!(
        text.contains('2'),
        "the error names the short length: {text}"
    );
}

#[test]
fn a_short_fused_slice_errors_naming_the_short_slice() {
    let error = apply_fused_error_distribution_checked(
        neat_core::squash::SquashType::Relu,
        0.5,
        1.0,
        0.0,
        &[0u8, 0u8],
        &[0.0],
        &[0.5, 0.5],
        &[0.4, 0.4],
    )
    .expect_err("a short upstream-activation slice must be refused");
    assert!(matches!(error, FusedDistributionError::ShortSlice { .. }));
}

// ---------------------------------------------------------------------------
// The legacy sentinels still answer today's shape (differential pin)
// ---------------------------------------------------------------------------

#[test]
fn legacy_batch_entry_points_keep_the_empty_sentinel_until_cutover() {
    let weights = [1.0, 1.0, 1.0, 1.0];
    let targets = [0.5, 0.5, 0.5];
    let activations = [0.5, 0.5, 0.5, 0.5];
    assert!(
        accumulate_weight_batch_4way(&weights, &targets, &activations, 1e-7, 0.1, 1.0, 1.0)
            .is_empty()
    );
    assert!(
        accumulate_weight_batch_8way(&[1.0; 8], &[0.5; 4], &[0.5; 8], 1e-7, 0.1, 1.0, 1.0)
            .is_empty()
    );
    assert!(
        accumulate_bias_batch_4way(&targets, &activations, &weights, 1e-7, 0.1, 1.0, 1.0)
            .is_empty()
    );
    assert!(
        accumulate_bias_batch_8way(&[0.5; 8], &[0.5; 4], &[1.0; 8], 1e-7, 0.1, 1.0, 1.0).is_empty()
    );
    assert!(
        calculate_weight_batch_4way(&[0.0; 16], 1.0, 1e-7, 0.1, 1.0, 1.0, 0.0, 0.0,).is_empty()
    );
    assert!(
        calculate_bias_batch_4way(&[0.0; 6], &[0u8; 4], 1.0, 1e-7, 0.1, 1.0, 1.0, 0.0, 0.0,)
            .is_empty()
    );
    assert!(apply_distribute_elastic_error(1.0, &[0.5, 0.5], &[1.0], &[0.4, 0.4], 1e-7).is_empty());
    assert!(
        apply_fused_error_distribution(
            neat_core::squash::SquashType::Relu,
            0.5,
            1.0,
            0.0,
            &[0u8, 0u8],
            &[0.0],
            &[0.5, 0.5],
            &[0.4, 0.4],
        )
        .is_empty()
    );
}

// ---------------------------------------------------------------------------
// Numerical-fallback counters (intended maths, now reported)
// ---------------------------------------------------------------------------

#[test]
fn a_safe_zone_collapse_is_counted() {
    // Saturated-ReLU hidden upstreams (activation 0.0) with a NEGATIVE output
    // error: their safe zones are 0 (dead and shouldn't wake up), so the
    // output's distribution has no usable safe zone and the collapse fires.
    let mut neurons = vec![
        make_neuron(1, NEURON_TYPE_INPUT, 0.6, 0.0),
        make_neuron(1, NEURON_TYPE_INPUT, 0.4, 0.0),
        make_neuron(1, NEURON_TYPE_HIDDEN, 0.0, 0.0),
        make_neuron(1, NEURON_TYPE_HIDDEN, 0.0, 0.0),
        make_neuron(1, NEURON_TYPE_OUTPUT, 0.5, 0.0),
    ];
    // The output's value-space hint is positive, so the Relu error path takes
    // the raw error (0.0 target vs 0.5 activation => -0.5) instead of the
    // unsquash path, which would zero a negative error at hint 0.0.
    neurons[4].hint_value = 0.5;
    let synapses = vec![
        synapse(0, 2, 0.5),
        synapse(1, 3, 0.5),
        synapse(2, 4, 0.5),
        synapse(3, 4, 0.5),
    ];
    let inward_starts = vec![0u32, 0, 0, 1, 2];
    let inward_counts = vec![0u32, 0, 1, 1, 2];
    let inward_indices = vec![0u32, 1, 2, 3];
    let order = vec![4u32, 2u32, 3u32];
    let expected = vec![0.0f32]; // below the 0.5 activation ⇒ negative error
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );
    let (_out, counts) =
        propagate_topological_loop_checked(&input).expect("a clean creature passes");
    assert!(
        counts.safe_zone_collapses >= 1,
        "a no-safe-zone neuron must count a collapse: {:?}",
        counts
    );
}

#[test]
fn an_equal_split_is_counted() {
    // Zero weights with a collapsed safe zone: weight² sharing has no mass,
    // so the loop takes the equal split and counts it.
    let neurons = vec![
        make_neuron(1, NEURON_TYPE_INPUT, 0.0, 0.0),
        make_neuron(1, NEURON_TYPE_INPUT, 0.0, 0.0),
        make_neuron(1, NEURON_TYPE_OUTPUT, 0.5, 0.0),
    ];
    let synapses = vec![synapse(0, 2, 0.0), synapse(1, 2, 0.0)];
    let inward_starts = vec![0u32, 0, 0];
    let inward_counts = vec![0u32, 0, 2];
    let inward_indices = vec![0u32, 1];
    let order = vec![2u32];
    let expected = vec![1.0f32];
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );
    let (_out, counts) =
        propagate_topological_loop_checked(&input).expect("a clean creature passes");
    assert!(
        counts.equal_splits >= 1,
        "an equal split must be counted: {:?}",
        counts
    );
}

#[test]
fn a_plank_floor_effective_weight_is_counted() {
    // A below-plank weight from a propagating hidden neuron still carries
    // error through the plank-floor effective weight, which is now counted.
    let neurons = vec![
        make_neuron(1, NEURON_TYPE_INPUT, 0.6, 0.0),
        make_neuron(1, NEURON_TYPE_INPUT, 0.4, 0.0),
        make_neuron(1, NEURON_TYPE_HIDDEN, 0.5, 0.0),
        make_neuron(1, NEURON_TYPE_OUTPUT, 0.5, 0.0),
    ];
    let synapses = vec![synapse(0, 2, 0.5), synapse(1, 2, 0.5), synapse(2, 3, 1e-9)];
    let inward_starts = vec![0u32, 0, 0, 2];
    let inward_counts = vec![0u32, 0, 2, 1];
    let inward_indices = vec![0u32, 1, 2];
    let order = vec![3u32, 2u32];
    let expected = vec![1.0f32];
    let input = assemble(
        &neurons,
        &synapses,
        &inward_starts,
        &inward_counts,
        &inward_indices,
        &order,
        &expected,
    );
    let (_out, counts) =
        propagate_topological_loop_checked(&input).expect("a clean creature passes");
    assert!(
        counts.plank_floors >= 1,
        "a below-plank effective weight must count a floor: {:?}",
        counts
    );
}

// ---------------------------------------------------------------------------
// Faults the checked loop still hid after phase 1
//
// Phase 1 gave the loop a checked entry point for the unknown-synapse
// reference only. Inside that same loop a bad neuron index, a missing
// expected value, a non-finite activation, weight, bias or target, and an
// upstream target that overflowed were still skipped or turned into zero.
// The checked entry point now refuses each of them, naming the neuron (and
// the synapse where there is one); the legacy entry point keeps the old
// shape until the consumers migrate.
// ---------------------------------------------------------------------------

use neat_core::accumulate::AccumulateField;

/// Runs the checked loop over `fixture` with `expected` and the fixture's
/// own 2-input, 1-output shape, and returns the refusal it must give.
fn checked_refusal(fixture: &CreatureFixture, expected: &[f32]) -> PropagateError {
    let input = assemble(
        &fixture.neurons,
        &fixture.synapses,
        &fixture.inward_starts,
        &fixture.inward_counts,
        &fixture.inward_indices,
        &fixture.order,
        expected,
    );
    propagate_topological_loop_checked(&input).expect_err("the checked loop must refuse the fault")
}

#[test]
fn a_reverse_topo_entry_past_the_neuron_table_is_refused() {
    let mut fixture = clean_creature();
    fixture.order = vec![3, 7];
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(
        error,
        PropagateError::NeuronIndexOutOfRange {
            position: 1,
            neuron_ref: 7,
        }
    );
    let text = error.to_string();
    assert!(text.contains('7'), "the text names the reference: {text}");
}

#[test]
fn an_output_without_an_expected_value_is_refused() {
    let fixture = clean_creature();
    let error = checked_refusal(&fixture, &[]);
    assert_eq!(
        error,
        PropagateError::MissingExpected {
            output: 0,
            expected_len: 0,
        }
    );
}

#[test]
fn more_outputs_than_neurons_is_refused() {
    let fixture = clean_creature();
    let expected = [1.0f32; 9];
    let input = PropagateInput {
        output_count: 9,
        ..assemble(
            &fixture.neurons,
            &fixture.synapses,
            &fixture.inward_starts,
            &fixture.inward_counts,
            &fixture.inward_indices,
            &fixture.order,
            &expected,
        )
    };
    let error = propagate_topological_loop_checked(&input)
        .expect_err("nine outputs over four neurons must be refused");
    assert_eq!(
        error,
        PropagateError::OutputCountExceedsNeurons {
            output_count: 9,
            neuron_count: 4,
        }
    );
}

#[test]
fn a_non_finite_expected_value_is_refused_at_its_output() {
    let fixture = clean_creature();
    let error = checked_refusal(&fixture, &[f32::NAN]);
    assert_eq!(error, PropagateError::NonFiniteTarget { neuron: 3 });
    let text = error.to_string();
    assert!(text.contains('3'), "the text names the neuron: {text}");
}

#[test]
fn a_non_finite_upstream_activation_is_refused_naming_the_synapse() {
    let mut fixture = clean_creature();
    fixture.neurons[2].adjusted_activation = f32::NAN;
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(
        error,
        PropagateError::NonFiniteValue {
            neuron: 3,
            synapse: Some(2),
            field: AccumulateField::Activation,
        }
    );
}

#[test]
fn a_non_finite_synapse_weight_is_refused_naming_the_synapse() {
    // The adjusted snapshot is clean; only the original weight, which the
    // weight accumulation reads, is not finite.
    let mut fixture = clean_creature();
    fixture.synapses[2].original_weight = f32::INFINITY;
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(
        error,
        PropagateError::NonFiniteValue {
            neuron: 3,
            synapse: Some(2),
            field: AccumulateField::CurrentWeight,
        }
    );
    let text = error.to_string();
    assert!(
        text.contains("synapse 2") && text.contains("neuron 3"),
        "the text names the synapse and the neuron: {text}"
    );
}

#[test]
fn a_non_finite_bias_is_refused_naming_the_neuron() {
    let mut fixture = clean_creature();
    fixture.neurons[3].adjusted_bias = f32::NAN;
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(
        error,
        PropagateError::NonFiniteValue {
            neuron: 3,
            synapse: None,
            field: AccumulateField::CurrentBias,
        }
    );
}

#[test]
fn a_synapse_from_past_the_neuron_table_is_refused() {
    let mut fixture = clean_creature();
    fixture.synapses[2].from = 42;
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(
        error,
        PropagateError::SynapseSourceOutOfRange {
            neuron: 3,
            synapse: 2,
            from: 42,
        }
    );
}

#[test]
fn an_inward_list_past_the_index_table_is_refused() {
    // The output declares five inward links from offset 2, but the index
    // table holds three entries.
    let mut fixture = clean_creature();
    fixture.inward_counts[3] = 5;
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(error, PropagateError::InwardListOutOfRange { neuron: 3 });
}

#[test]
fn a_missing_inward_offset_is_refused() {
    // The offset tables stop before the output neuron.
    let mut fixture = clean_creature();
    fixture.inward_starts.truncate(3);
    fixture.inward_counts.truncate(3);
    let error = checked_refusal(&fixture, &[1.0]);
    assert_eq!(error, PropagateError::InwardListOutOfRange { neuron: 3 });
}

#[test]
fn an_upstream_target_that_overflows_is_refused_naming_the_synapse() {
    // IDENTITY hidden and output with unbounded ranges, a plank below the
    // smallest normal f32 and a weight of 1e-38 just above it: the output's
    // per-link error (about 9.5) divided by that weight is about 9.5e38,
    // past f32::MAX, so the upstream target is infinite. The legacy loop
    // drops it without a word.
    let mut fixture = clean_creature();
    for n in &mut fixture.neurons[2..] {
        n.squash_type = 0; // IDENTITY
        n.range_low = f32::NEG_INFINITY;
        n.range_high = f32::INFINITY;
    }
    fixture.synapses[2] = synapse(2, 3, 1.0e-38);
    let expected = [10.0f32];
    let input = PropagateInput {
        plank_constant: 1.0e-40,
        ..assemble(
            &fixture.neurons,
            &fixture.synapses,
            &fixture.inward_starts,
            &fixture.inward_counts,
            &fixture.inward_indices,
            &fixture.order,
            &expected,
        )
    };
    let error = propagate_topological_loop_checked(&input)
        .expect_err("an overflowing upstream target must be refused");
    assert_eq!(
        error,
        PropagateError::NonFiniteUpstreamTarget {
            neuron: 3,
            synapse: 2,
        }
    );
}

#[test]
fn the_legacy_loop_still_skips_these_faults_until_cutover() {
    // A stray reverse-topo entry and a NaN bias: the legacy loop carries on,
    // as it did before Issue #930.
    let mut fixture = clean_creature();
    fixture.order = vec![3, 7, 2];
    let expected = [1.0f32];
    let input = assemble(
        &fixture.neurons,
        &fixture.synapses,
        &fixture.inward_starts,
        &fixture.inward_counts,
        &fixture.inward_indices,
        &fixture.order,
        &expected,
    );
    let out = propagate_topological_loop(&input);
    assert!(matches!(out.neurons[3], PropagateOutcome::Standard(_)));

    fixture.order = vec![3, 2];
    fixture.neurons[3].adjusted_bias = f32::NAN;
    let input = assemble(
        &fixture.neurons,
        &fixture.synapses,
        &fixture.inward_starts,
        &fixture.inward_counts,
        &fixture.inward_indices,
        &fixture.order,
        &expected,
    );
    let out = propagate_topological_loop(&input);
    match out.neurons[3] {
        PropagateOutcome::Standard(outcome) => {
            // The bias accumulation silently contributes nothing.
            assert_eq!(outcome.bias_count_delta, 0);
        }
        other => panic!("neuron 3: expected Standard, got {:?}", other),
    }
}
