//! Exact observation-fed IDENTITY relay fold (Issue #864). A relay fed straight
//! by an observation input folds only when the rewrite is provably bit-exact
//! (inbound weight +/-1, no parallel edge, and either relay bias -0, or relay
//! bias +0 into a consumer whose only inbound synapse is the relay and whose bias
//! is not -0). Every other input-fed relay stays refused. Outputs are compared
//! bitwise through `compile_creature` + `activate` and the 4-record FMA/NEON
//! batch path, independent routes from the rewrite; expected values are
//! hand-derived literals.

use neat_core::{
    CompactMode, CompactOptions, CreatureExport, compact_creature, compact_creature_json,
    compile_creature, fold_identity_chain,
};
use serde_json::{Value, json};

fn build(input: usize, output: usize, neurons: Value, synapses: Value) -> CreatureExport {
    serde_json::from_value(json!({
        "input": input, "output": output, "forwardOnly": true,
        "neurons": neurons, "synapses": synapses
    }))
    .unwrap()
}

/// `input-0 -> relay -> output-0`, relay IDENTITY.
fn unit_relay(w_in: f64, relay_bias: f64, w_out: f64, out_bias: f64) -> CreatureExport {
    build(
        1,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": relay_bias},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": out_bias}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": w_in},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": w_out}
        ]),
    )
}

fn direct(weight: f64, bias: f64) -> CreatureExport {
    build(
        1,
        1,
        json!([{"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": bias}]),
        json!([{"fromUUID": "input-0", "toUUID": "output-0", "weight": weight}]),
    )
}

fn run(creature: &CreatureExport, inputs: &[f32]) -> Vec<u32> {
    compile_creature(creature)
        .unwrap()
        .activate(inputs, creature.output)
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn one(creature: &CreatureExport, x: f32) -> u32 {
    run(creature, &[x])[0]
}

fn finite_probes() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -3.0,
        0.1,
        1e-8,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        123.456,
        1e30,
        -1e30,
        f32::MAX,
        -f32::MAX,
    ]
}

fn assert_same_outputs(a: &CreatureExport, b: &CreatureExport) {
    for x in finite_probes() {
        assert_eq!(one(a, x), one(b, x), "bitwise outputs differ at {x:e}");
    }
}

fn safe_options() -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop: true,
    }
}

fn via_safe(creature: &CreatureExport) -> CreatureExport {
    compact_creature(creature, &safe_options())
        .unwrap()
        .creature
}

fn via_json(creature: &CreatureExport) -> CreatureExport {
    let request = json!({"creature": creature, "mode": "safe", "feedbackLoop": true});
    let response: Value =
        serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
    assert_eq!(response["ok"], true);
    serde_json::from_value(response["creature"].clone()).unwrap()
}

/// The fold applies; the Safe entry point and the JSON boundary agree with
/// each other and never leave the fold on the table.
///
/// Issue #894: the pipeline now iterates to a fixed point, so the entry
/// points may compose *further* than the single primitive call (a relay
/// chain folds all the way in one call). The parity that matters is
/// entry-point-to-entry-point; the primitive's one-relay result is compared
/// directly by the callers that need it.
fn assert_folds(creature: &CreatureExport, removed: &str) -> CreatureExport {
    let folded = fold_identity_chain(creature);
    assert_eq!(folded.removed_neuron.as_deref(), Some(removed));
    assert_eq!(via_safe(creature), via_json(creature), "entry points agree");
    assert_same_outputs(creature, &via_safe(creature));
    folded.creature
}

/// The fold is refused (fold only).
fn assert_fold_refused(creature: &CreatureExport) {
    let folded = fold_identity_chain(creature);
    assert_eq!(folded.removed_neuron, None);
    assert_eq!(folded.creature, *creature);
}

/// The fold is refused and the Safe entry point and JSON boundary leave the
/// creature unchanged too.
fn assert_refused_everywhere(creature: &CreatureExport) {
    assert_fold_refused(creature);
    assert_eq!(via_safe(creature), *creature, "safe entry point");
    assert_eq!(via_json(creature), *creature, "host JSON boundary");
}

fn rows(creature: &CreatureExport) -> Vec<(&str, &str, f64, Option<&str>)> {
    creature
        .synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.as_str(),
                s.to_uuid.as_str(),
                s.weight,
                s.synapse_type.as_deref(),
            )
        })
        .collect()
}

fn bias_of(creature: &CreatureExport, uuid: &str) -> f64 {
    creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .unwrap()
        .bias
}

#[test]
fn a_unit_input_relay_with_zero_bias_folds_into_one_observation_edge() {
    let original = unit_relay(1.0, 0.0, 3.0, 0.25);
    let folded = assert_folds(&original, "relay");
    assert_eq!(rows(&folded), vec![("input-0", "output-0", 3.0, None)]);
    assert_eq!(bias_of(&folded, "output-0"), 0.25);
    assert_eq!((folded.input, folded.output), (1, 1));
    assert_eq!(folded.neurons.len(), original.neurons.len() - 1);
    assert_eq!(folded.synapses.len(), original.synapses.len() - 1);
    assert_same_outputs(&original, &folded);
}

#[test]
fn a_negated_unit_input_relay_carries_the_sign_on_the_merged_edge() {
    let original = unit_relay(-1.0, 0.0, 2.5, 0.25);
    let folded = assert_folds(&original, "relay");
    assert_eq!(rows(&folded), vec![("input-0", "output-0", -2.5, None)]);
    assert_eq!(bias_of(&folded, "output-0"), 0.25);
    assert_same_outputs(&original, &folded);
}

#[test]
fn the_merged_edge_keeps_the_consumers_summation_slot() {
    // The relay's observation (input-2) has the highest index, so the merged
    // edge sorts after input-0 and input-1 exactly where the relay's edge did:
    // the consumer's term order is the same through the Safe pipeline's sort.
    let original = build(
        3,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.5}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.7},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1e-3},
            {"fromUUID": "input-2", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 0.3}
        ]),
    );
    let folded = assert_folds(&original, "relay");
    assert_eq!(
        rows(&folded),
        vec![
            ("input-0", "output-0", 0.7, None),
            ("input-1", "output-0", 1e-3, None),
            ("input-2", "output-0", 0.3, None),
        ]
    );
    let values = [1.0f32, 1e-8, -1.0, 3e7, 0.1];
    for a in values {
        for b in values {
            for c in values {
                assert_eq!(
                    run(&original, &[a, b, c]),
                    run(&folded, &[a, b, c]),
                    "differs at {a:e}, {b:e}, {c:e}"
                );
            }
        }
    }
}

#[test]
fn the_observation_width_and_index_are_preserved() {
    let original = build(
        3,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5},
            {"fromUUID": "input-2", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 2.0}
        ]),
    );
    let folded = assert_folds(&original, "relay");
    assert_eq!(
        rows(&folded),
        vec![
            ("input-0", "output-0", 0.5, None),
            ("input-2", "output-0", 2.0, None),
        ]
    );
    assert_eq!(folded.input, 3);
    let values = [0.0f32, 1.0, -2.5, 1e-8, 3e7];
    for a in values {
        for b in values {
            for c in values {
                assert_eq!(run(&original, &[a, b, c]), run(&folded, &[a, b, c]));
            }
        }
    }
}

#[test]
fn an_observation_outside_the_declared_width_is_not_folded() {
    for source in ["input-1", "input-01"] {
        let mut original = unit_relay(1.0, 0.0, 3.0, 0.25);
        original.synapses[0].from_uuid = source.to_string();
        assert_fold_refused(&original);
    }
}

#[test]
fn ockham_non_zero_bias_relay_is_refused_because_the_fold_rounds_differently() {
    let original = unit_relay(2.0, 0.5, 3.0, 0.0);
    assert_refused_everywhere(&original);
    // The algebraic candidate: 3 * (0.5 + 2x) = 1.5 + 6x.
    let candidate = direct(6.0, 1.5);
    // At 1e-8 the relay's 2e-8 is under half an ulp of 0.5, so it vanishes and
    // the output is exactly 1.5; 6e-8 exceeds half an ulp of 1.5 (2^-24).
    assert_eq!(one(&original, 1e-8), 1.5f32.to_bits());
    assert_eq!(one(&candidate, 1e-8), 1.5f32.to_bits() + 1);
}

#[test]
fn ockham_zero_bias_doubling_relay_is_refused_because_the_relay_clamps() {
    let original = unit_relay(2.0, 0.0, 1.0, 0.0);
    assert_refused_everywhere(&original);

    let bias = -(f32::MAX as f64);
    let clamped = unit_relay(2.0, 0.0, 1.0, bias);
    assert_refused_everywhere(&clamped);
    // The relay clamps 2 * MAX to MAX, so the original sums -MAX + MAX = 0.
    assert_eq!(one(&clamped, f32::MAX), 0.0f32.to_bits());
    // The direct edge forms -MAX + inf = inf, which clamps to MAX.
    let candidate = direct(2.0, bias);
    assert_eq!(one(&candidate, f32::MAX), f32::MAX.to_bits());
}

#[test]
fn ockham_parallel_direct_edge_is_refused_because_merging_reassociates() {
    let original = build(
        1,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": 0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5}
        ]),
    );
    assert_refused_everywhere(&original);
    let smallest = f32::from_bits(1);
    // 0.5 * 2^-149 rounds to zero (ties to even), then 2^-149 is added.
    assert_eq!(one(&original, smallest), 1);
    // The merged weight 1.5 gives 1.5 * 2^-149, which ties to even 2^-148.
    assert_eq!(one(&direct(1.5, 0.0), smallest), 2);
}

#[test]
fn ockham_recursive_relay_chain_composes_to_one_observation_edge() {
    let original = build(
        1,
        1,
        json!([
            {"type": "hidden", "uuid": "r1", "squash": "IDENTITY", "bias": 0.0},
            {"type": "hidden", "uuid": "r2", "squash": "IDENTITY", "bias": 0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.25}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "r1", "weight": 1.0},
            {"fromUUID": "r1", "toUUID": "r2", "weight": -1.0},
            {"fromUUID": "r2", "toUUID": "output-0", "weight": 2.5}
        ]),
    );
    // Issue #894: one safe call now composes the whole chain, so the
    // one-relay intermediate comes from the primitive itself, not from
    // `assert_folds` (whose entry-point equality holds for a single relay).
    let folded = fold_identity_chain(&original);
    assert_eq!(folded.removed_neuron.as_deref(), Some("r1"));
    let step1 = folded.creature;
    assert_eq!(
        rows(&step1),
        vec![("input-0", "r2", -1.0, None), ("r2", "output-0", 2.5, None)]
    );
    assert_same_outputs(&original, &step1);

    let step2 = assert_folds(&step1, "r2");
    assert_eq!(rows(&step2), vec![("input-0", "output-0", -2.5, None)]);
    assert_eq!(bias_of(&step2, "output-0"), 0.25);
    assert_same_outputs(&original, &step2);

    // Issue #894: the pipeline iterates to a fixed point, so one safe call
    // composes the whole chain — the recursive call of the single-pass era
    // is no longer needed. The JSON boundary agrees, and the composed result
    // is itself a no-op.
    assert_eq!(
        via_safe(&original),
        step2,
        "one safe call reaches the composed form"
    );
    assert_eq!(via_json(&original), step2, "host JSON boundary");
    assert_eq!(via_safe(&step2), step2, "the composed form is stable");
}

#[test]
fn ockham_cost_increasing_fan_in_fan_out_is_refused() {
    let mut neurons =
        vec![json!({"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": 0.0})];
    let mut synapses = Vec::new();
    for i in 0..5 {
        neurons.push(json!({"type": "output", "uuid": format!("output-{i}"), "squash": "IDENTITY", "bias": 0.0}));
        synapses.push(json!({"fromUUID": format!("input-{i}"), "toUUID": "relay", "weight": 1.0}));
    }
    for i in 0..5 {
        synapses.push(json!({"fromUUID": "relay", "toUUID": format!("output-{i}"), "weight": 1.0}));
    }
    let original = build(5, 5, Value::Array(neurons), Value::Array(synapses));
    assert_fold_refused(&original);

    let safe = via_safe(&original);
    assert!(safe.neurons.len() <= original.neurons.len());
    assert!(safe.synapses.len() <= original.synapses.len());
    for record in [
        [1.0f32, 2.0, 3.0, 4.0, 5.0],
        [1e-8, -0.0, 0.1, 3e7, -1.0],
        [f32::MAX, -f32::MAX, 0.0, 1.0, 1e30],
    ] {
        assert_eq!(run(&original, &record), run(&safe, &record));
    }
}

#[test]
fn an_input_relay_listed_after_its_consumer_is_not_folded() {
    let make = |relay_first: bool| {
        let relay = json!({"type": "hidden", "uuid": "r", "squash": "IDENTITY", "bias": 0.0});
        let consumer = json!({"type": "hidden", "uuid": "c", "squash": "IDENTITY", "bias": 0.0});
        let output =
            json!({"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0});
        let neurons = if relay_first {
            json!([relay, consumer, output])
        } else {
            json!([consumer, relay, output])
        };
        let mut creature = build(
            1,
            1,
            neurons,
            json!([
                {"fromUUID": "input-0", "toUUID": "r", "weight": 1.0},
                {"fromUUID": "r", "toUUID": "c", "weight": 2.0},
                {"fromUUID": "c", "toUUID": "output-0", "weight": 1.0}
            ]),
        );
        creature.forward_only = false;
        creature
    };
    assert_fold_refused(&make(false));
    assert_eq!(
        fold_identity_chain(&make(true)).removed_neuron.as_deref(),
        Some("r")
    );
}

#[test]
fn an_input_relay_into_an_aggregate_consumer_is_not_folded() {
    let make = |squash: &str| {
        build(
            2,
            1,
            json!([
                {"type": "hidden", "uuid": "r", "squash": "IDENTITY", "bias": -0.0},
                {"type": "hidden", "uuid": "m", "squash": squash, "bias": 0.0},
                {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
            ]),
            json!([
                {"fromUUID": "input-0", "toUUID": "m", "weight": 1.0},
                {"fromUUID": "input-1", "toUUID": "r", "weight": 1.0},
                {"fromUUID": "r", "toUUID": "m", "weight": 2.0},
                {"fromUUID": "m", "toUUID": "output-0", "weight": 1.0}
            ]),
        )
    };
    // A `MAXIMUM` here since Issue #977 made the `MEAN` name unknown.
    assert_fold_refused(&make("MAXIMUM"));
    assert_eq!(
        fold_identity_chain(&make("IDENTITY"))
            .removed_neuron
            .as_deref(),
        Some("r")
    );
}

#[test]
fn an_input_relay_whose_consumer_reaches_an_if_condition_is_not_folded() {
    let original = build(
        3,
        1,
        json!([
            {"type": "hidden", "uuid": "r", "squash": "IDENTITY", "bias": 0.0},
            {"type": "hidden", "uuid": "c", "squash": "IDENTITY", "bias": 0.0},
            {"type": "hidden", "uuid": "if-0", "squash": "IF", "bias": 0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "r", "weight": 1.0},
            {"fromUUID": "r", "toUUID": "c", "weight": 2.0},
            {"fromUUID": "c", "toUUID": "if-0", "weight": 1.0, "type": "condition"},
            {"fromUUID": "input-1", "toUUID": "if-0", "weight": 1.0, "type": "positive"},
            {"fromUUID": "input-2", "toUUID": "if-0", "weight": -1.0, "type": "negative"},
            {"fromUUID": "if-0", "toUUID": "output-0", "weight": 1.0}
        ]),
    );
    assert_fold_refused(&original);
}

#[test]
fn a_negative_zero_consumer_bias_blocks_the_fold() {
    let original = unit_relay(1.0, 0.0, 1.0, -0.0);
    assert_refused_everywhere(&original);
    // The relay turns an input of -0 into +0, so the original sums -0 + +0 = +0;
    // the direct edge would sum -0 + -0 = -0.
    assert_eq!(one(&original, -0.0), 0);
    assert_eq!(one(&direct(1.0, -0.0), -0.0), 0x8000_0000);

    let control = unit_relay(1.0, 0.0, 1.0, 0.0);
    assert_folds(&control, "relay");
}

#[test]
fn a_typed_observation_edge_into_the_consumer_blocks_the_fold() {
    let original = build(
        1,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": 0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5, "type": "positive"}
        ]),
    );
    assert_fold_refused(&original);
}

/// Run one record through the 4-record batch kernel (FMA on x86-64, NEON on
/// aarch64) and return the first output's bits. All four lanes carry the same
/// record, so the lane that reads it does not matter.
fn batch_one(creature: &CreatureExport, record: &[f32]) -> u32 {
    let mut network = compile_creature(creature).unwrap();
    let packed: Vec<f32> = record
        .iter()
        .cycle()
        .take(record.len() * 4)
        .copied()
        .collect();
    let result = network.activate_and_trace_batch_4way(&packed, record.len(), 1);
    // Header of four record lengths, then record 0, whose first value is the output.
    result[4].to_bits()
}

/// Whether the 4-record batch kernel runs a fused multiply-add here: FMA on
/// x86-64 when the CPU reports it, NEON on aarch64. Anywhere else (or on an
/// x86-64 CPU or hypervisor that masks FMA) it is the scalar loop, which rounds
/// each product before the add.
fn batch_uses_fused_multiply_add() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `input-1 -> relay -> output-0` plus `input-0 -> output-0` as the consumer's
/// **first** term (input-0 sorts before the relay's observation, so the order
/// survives the Safe pipeline's sort). The output bias is 2^-149 and the direct
/// weight -2^-126, so with `input-0 = 2^-23 * (1 + 2^-23)` the exact product is
/// -2^-149 - 2^-172; an FMA adds the bias to it and rounds the exact -2^-172 to
/// -0.
fn fan_in_with_underflowing_first_term(relay_bias: f64) -> CreatureExport {
    build(
        2,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": relay_bias},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY",
             "bias": f32::from_bits(1) as f64}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": -(f32::MIN_POSITIVE as f64)},
            {"fromUUID": "input-1", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0}
        ]),
    )
}

fn underflowing_record() -> [f32; 2] {
    let tiny = 2f32.powi(-23) * (1.0 + 2f32.powi(-23));
    [tiny, -0.0]
}

#[test]
fn a_positive_zero_relay_into_a_fan_in_consumer_is_refused_because_fma_can_reach_negative_zero() {
    let original = fan_in_with_underflowing_first_term(0.0);
    assert_refused_everywhere(&original);

    let record = underflowing_record();
    // The relay turns the input -0 into +0, so the second term is +0. The first
    // FMA leaves -0 and -0 + +0 = +0, on every path.
    assert_eq!(batch_one(&original, &record), 0);
    assert_eq!(run(&original, &record)[0], 0);
    // The rewrite this refusal prevents: the direct term is -0 and -0 + -0 = -0,
    // so the algebraic candidate flips the sign of the output on a fused path.
    let candidate = build(
        2,
        1,
        json!([{"type": "output", "uuid": "output-0", "squash": "IDENTITY",
                "bias": f32::from_bits(1) as f64}]),
        json!([
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": -(f32::MIN_POSITIVE as f64)},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1.0}
        ]),
    );
    // Without a fused multiply-add the product is rounded on its own to -2^-149,
    // the +2^-149 bias then gives +0, and adding the final -0 leaves +0, so the
    // candidate agrees with the original there. Only the candidate's expectation
    // depends on the dispatched path; the refusal above and the original's
    // output do not.
    let expected = if batch_uses_fused_multiply_add() {
        0x8000_0000
    } else {
        0
    };
    assert_eq!(batch_one(&candidate, &record), expected);
}

#[test]
fn a_negative_zero_relay_into_a_fan_in_consumer_folds_bit_exactly_on_the_batch_path() {
    let original = fan_in_with_underflowing_first_term(-0.0);
    let folded = assert_folds(&original, "relay");
    assert_eq!(
        rows(&folded),
        vec![
            ("input-0", "output-0", -(f32::MIN_POSITIVE as f64), None),
            ("input-1", "output-0", 1.0, None),
        ]
    );

    let tiny = 2f32.powi(-23) * (1.0 + 2f32.powi(-23));
    for a in [0.0f32, -0.0, tiny, -tiny, 1e-8, 5.0] {
        for b in [-0.0f32, 0.0, 1.0, -3.0, f32::from_bits(1)] {
            let record = [a, b];
            assert_eq!(
                batch_one(&original, &record),
                batch_one(&folded, &record),
                "batch differs at {a:e}, {b:e}"
            );
            assert_eq!(
                run(&original, &record),
                run(&folded, &record),
                "single differs at {a:e}, {b:e}"
            );
        }
    }
}

/// A -0 relay fed by `input-{relay_source}` and a direct term from
/// `input-{direct_source}` into an output of bias 2^24, every weight 1, listed
/// in canonical (sorted) synapse order when `direct_source < relay_source`.
fn summation_order_fixture(relay_source: usize, direct_source: usize) -> CreatureExport {
    build(
        2,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 16777216.0}
        ]),
        json!([
            {"fromUUID": format!("input-{direct_source}"), "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": format!("input-{relay_source}"), "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0}
        ]),
    )
}

#[test]
fn a_fold_that_cleanup_would_reorder_past_another_term_is_refused_through_safe_and_json() {
    // Cleanup sorts a consumer's synapses by source index, so the merged edge
    // from input-0 would sort ahead of input-1's term and change the f32 sum.
    let original = build(
        2,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 16777216.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0}
        ]),
    );
    assert_refused_everywhere(&original);
    // Hand-derived: (2^24 + -2^24) + 1 = 1, in the single and the batch path.
    let record = [1.0f32, -16777216.0];
    assert_eq!(run(&original, &record)[0], 1.0f32.to_bits());
    assert_eq!(batch_one(&original, &record), 1.0f32.to_bits());
    // The rewrite this refusal prevents, in cleanup's order: (2^24 + 1) - 2^24 = 0.
    let reordered = build(
        2,
        1,
        json!([{"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 16777216.0}]),
        json!([
            {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1.0},
            {"fromUUID": "input-1", "toUUID": "output-0", "weight": 1.0}
        ]),
    );
    assert_eq!(run(&reordered, &record)[0], 0);
    assert_eq!(batch_one(&reordered, &record), 0);
}

#[test]
fn a_fold_that_keeps_the_consumers_term_order_is_exact_through_safe_and_json() {
    // The same shape with the roles of the two inputs swapped: the merged edge
    // from input-1 sorts after input-0's term, where the relay's edge sat.
    let original = summation_order_fixture(1, 0);
    let folded = assert_folds(&original, "relay");
    assert_eq!(
        rows(&folded),
        vec![
            ("input-0", "output-0", 1.0, None),
            ("input-1", "output-0", 1.0, None),
        ]
    );
    for record in [
        [-16777216.0f32, 1.0],
        [1.0, -16777216.0],
        [0.0, -0.0],
        [3.5, 1e-8],
    ] {
        assert_eq!(batch_one(&original, &record), batch_one(&folded, &record));
        assert_eq!(run(&original, &record), run(&folded, &record));
    }
}

#[test]
fn a_later_listed_neuron_term_does_not_block_the_fold() {
    // `late` is a hidden neuron listed after the relay: it sorts after the
    // relay's edge and after the merged edge alike.
    let original = build(
        2,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "hidden", "uuid": "late", "squash": "IDENTITY", "bias": 0.5},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.25}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "input-1", "toUUID": "late", "weight": 2.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 3.0},
            {"fromUUID": "late", "toUUID": "output-0", "weight": 0.5}
        ]),
    );
    // The primitive keeps the relay's slot; the Safe pipeline's sort puts the
    // merged edge in the same place relative to `late`. Compare bitwise.
    let folded = fold_identity_chain(&original);
    assert_eq!(folded.removed_neuron.as_deref(), Some("relay"));
    let safe = via_safe(&original);
    assert!(safe.neurons.iter().all(|n| n.uuid != "relay"));
    for record in [[1.0f32, -1.0], [3.5, 1e-8], [0.0, -0.0], [-0.0, 0.0]] {
        assert_eq!(run(&original, &record), run(&folded.creature, &record));
        assert_eq!(run(&original, &record), run(&safe, &record));
        assert_eq!(
            batch_one(&original, &record),
            batch_one(&folded.creature, &record)
        );
    }
}

#[test]
fn an_earlier_listed_neuron_term_blocks_the_fold() {
    // `early` is listed before the relay, so cleanup keeps its term ahead of
    // the relay's edge but the merged observation edge would sort ahead of it.
    let original = build(
        2,
        1,
        json!([
            {"type": "hidden", "uuid": "early", "squash": "IDENTITY", "bias": 0.5},
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.25}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "input-1", "toUUID": "early", "weight": 2.0},
            {"fromUUID": "early", "toUUID": "output-0", "weight": 0.5},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 3.0}
        ]),
    );
    // Only the observation fold is under test: other Safe rules may still
    // rewrite this creature, so the primitive is asserted on its own.
    assert_fold_refused(&original);
}

/// `input-0 -> relay -> output-0` with a **-0** relay bias, so the observation
/// admission passes, plus a direct `input-0 -> output-0` edge of the given role.
/// Only the existing-edge guard can refuse it.
fn relay_with_direct_edge(direct_type: Option<&str>) -> CreatureExport {
    let mut direct = json!({"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5});
    if let Some(role) = direct_type {
        direct["type"] = json!(role);
    }
    build(
        1,
        1,
        json!([
            {"type": "hidden", "uuid": "relay", "squash": "IDENTITY", "bias": -0.0},
            {"type": "output", "uuid": "output-0", "squash": "IDENTITY", "bias": 0.0}
        ]),
        json!([
            {"fromUUID": "input-0", "toUUID": "relay", "weight": 1.0},
            {"fromUUID": "relay", "toUUID": "output-0", "weight": 1.0},
            direct
        ]),
    )
}

#[test]
fn a_negative_zero_relay_with_an_untyped_direct_edge_is_refused_by_the_existing_edge_guard() {
    assert_fold_refused(&relay_with_direct_edge(None));
}

#[test]
fn a_negative_zero_relay_with_a_typed_direct_edge_is_refused_by_the_existing_edge_guard() {
    assert_fold_refused(&relay_with_direct_edge(Some("positive")));
}

#[test]
fn the_same_negative_zero_relay_without_a_direct_edge_folds() {
    // The control for the two refusals above: only the direct edge differs.
    let control = unit_relay(1.0, -0.0, 1.0, 0.0);
    assert_folds(&control, "relay");
}

#[test]
fn a_positive_zero_relay_into_a_sole_inbound_consumer_folds_bit_exactly_on_the_batch_path() {
    for bias in [
        0.25,
        0.0,
        f32::from_bits(1) as f64,
        -(f32::from_bits(1) as f64),
    ] {
        for w_out in [1.0, -2.5, f32::MIN_POSITIVE as f64] {
            for w_in in [1.0, -1.0] {
                let original = unit_relay(w_in, 0.0, w_out, bias);
                let folded = assert_folds(&original, "relay");
                for x in finite_probes() {
                    assert_eq!(
                        batch_one(&original, &[x]),
                        batch_one(&folded, &[x]),
                        "batch differs at {x:e} (bias {bias:e}, w_in {w_in}, w_out {w_out:e})"
                    );
                }
            }
        }
    }
}
