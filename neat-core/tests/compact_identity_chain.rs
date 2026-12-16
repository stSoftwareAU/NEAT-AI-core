//! `fold_identity_chain` (Issue #779): behaviour against the frozen TypeScript
//! `identity_chain` capture and the stated refusals. Outputs are checked through
//! `compile_creature` + `activate`, an independent route from the rewrite.

use neat_core::{
    CreatureExport, NeuronExport, SynapseExport, compile_creature, fold_identity_chain,
    parse_creature_json,
};

fn neuron(kind: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn edge(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn typed(from: &str, to: &str, weight: f64, role: &str) -> SynapseExport {
    SynapseExport {
        synapse_type: Some(role.to_string()),
        ..edge(from, to, weight)
    }
}

fn creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 1,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

fn rows(creature: &CreatureExport) -> Vec<(&str, &str, f64)> {
    creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str(), s.weight))
        .collect()
}

fn output(creature: &CreatureExport, x: f32) -> f32 {
    compile_creature(creature).unwrap().activate(&[x], 1)[0]
}

/// `input-0 -> a -> b -> output-0`, all IDENTITY, with `a` and `b` listed first.
/// `b` is the foldable relay: its source `a` is listed.
fn chain(relay_bias: f64, relay_squash: &str, w_out: f64) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", relay_bias, relay_squash),
            neuron("output", "output-0", 0.25, "IDENTITY"),
        ],
        vec![
            edge("input-0", "a", 1.5),
            edge("a", "b", 2.0),
            edge("b", "output-0", w_out),
        ],
    )
}

fn golden_identity_chain() -> CreatureExport {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy_behaviour.json"
    );
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = cases
        .iter()
        .find(|c| c["name"] == "identity_chain")
        .unwrap();
    parse_creature_json(&case["before"].to_string()).unwrap()
}

#[test]
fn the_frozen_identity_chain_capture_folds_to_the_typescript_candidate() {
    let input = golden_identity_chain();
    let folded = fold_identity_chain(&input);
    assert_eq!(folded.removed_neuron.as_deref(), Some("id-b"));
    assert!(folded.changed());
    let uuids: Vec<&str> = folded
        .creature
        .neurons
        .iter()
        .map(|n| n.uuid.as_str())
        .collect();
    assert_eq!(uuids, vec!["id-a", "output-0"]);
    // id-a -> id-b (2) then id-b -> output-0 (0.5): 2 * 0.5 = 1.
    assert_eq!(
        rows(&folded.creature),
        vec![("input-0", "id-a", 1.5), ("id-a", "output-0", 1.0)]
    );
    assert_eq!(folded.creature.neurons[1].bias, 0.25);
    // x = 0.5: 0.25 + 1 * (1.5 * 0.5) = 1.0 after; before 0.25 + 0.5 * 2 * 0.75 = 1.0.
    assert_eq!(output(&input, 0.5), 1.0);
    assert_eq!(output(&folded.creature, 0.5), 1.0);
}

#[test]
fn a_relay_bias_lands_on_the_consumer() {
    // The TypeScript #3840 case: relay bias -0.1, outbound weight 1.1.
    let input = chain(-0.1, "IDENTITY", 1.1);
    let folded = fold_identity_chain(&input);
    assert!(folded.changed());
    // Consumer bias 0.25 + 1.1 * -0.1 = 0.14.
    assert!((folded.creature.neurons[1].bias - 0.14).abs() < 1e-12);
    // Merged weight 2 * 1.1 = 2.2.
    assert!((folded.creature.synapses[1].weight - 2.2).abs() < 1e-12);
    // x = 1: a = 1.5; before relay = -0.1 + 3 = 2.9, out = 0.25 + 1.1 * 2.9 = 3.44;
    // after 0.14 + 2.2 * 1.5 = 3.44.
    assert!((output(&input, 1.0) - 3.44).abs() < 1e-5);
    assert!((output(&folded.creature, 1.0) - 3.44).abs() < 1e-5);
}

#[test]
fn only_one_relay_folds_per_call() {
    // The 1.5 on input-0 -> a keeps `a` outside the Issue #864 observation-relay
    // subset (exact +-1 weight), so `b` is the first relay to fold.
    // input -> a -> b -> c -> output: both b and c are foldable relays.
    let input = creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.0, "IDENTITY"),
            neuron("hidden", "c", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "a", 1.5),
            edge("a", "b", 2.0),
            edge("b", "c", 3.0),
            edge("c", "output-0", 4.0),
        ],
    );
    let first = fold_identity_chain(&input);
    assert_eq!(first.removed_neuron.as_deref(), Some("b"));
    assert_eq!(first.creature.neurons.len(), 3);
    assert_eq!(
        rows(&first.creature),
        vec![
            ("input-0", "a", 1.5),
            ("c", "output-0", 4.0),
            ("a", "c", 6.0)
        ]
    );
    let second = fold_identity_chain(&first.creature);
    assert_eq!(second.removed_neuron.as_deref(), Some("c"));
    // 6 * 4 = 24.
    assert_eq!(
        rows(&second.creature),
        vec![("input-0", "a", 1.5), ("a", "output-0", 24.0)]
    );
    assert!(!fold_identity_chain(&second.creature).changed());
}

#[test]
fn a_no_op_returns_the_input_unchanged() {
    let input = chain(0.0, "LOGISTIC", 0.5);
    let result = fold_identity_chain(&input);
    assert!(!result.changed());
    assert_eq!(result.removed_neuron, None);
    assert_eq!(result.creature, input);
}

fn assert_refused(input: &CreatureExport, why: &str) {
    let result = fold_identity_chain(input);
    assert!(!result.changed(), "{why}");
    assert_eq!(&result.creature, input, "{why}");
}

#[test]
fn a_logistic_relay_is_not_folded() {
    assert!(
        fold_identity_chain(&chain(0.0, "IDENTITY", 0.5)).changed(),
        "control"
    );
    assert_refused(&chain(0.0, "LOGISTIC", 0.5), "sigma(b + w*x) is not linear");
}

#[test]
fn a_typed_outbound_edge_is_not_folded() {
    let mut input = chain(0.0, "IDENTITY", 0.5);
    assert!(fold_identity_chain(&input).changed(), "control");
    input.synapses[2].synapse_type = Some("positive".to_string());
    assert_refused(&input, "the merged edge would strip the role");
}

#[test]
fn an_aggregate_consumer_is_not_folded() {
    let mut input = chain(0.0, "IDENTITY", 0.5);
    input.neurons[2].squash = Some("MAXIMUM".to_string());
    assert_refused(&input, "an aggregate reads each input on its own");
    input.neurons[2].squash = Some("IDENTITY".to_string());
    assert!(fold_identity_chain(&input).changed(), "control");
}

#[test]
fn a_relay_fed_directly_by_an_input_is_not_folded() {
    // `a` is fed by `input-0` with weight 1.5. An observation-fed relay folds only
    // for an inbound weight of exactly +/-1 (Issue #864), so this one is refused.
    let input = chain(0.0, "IDENTITY", 0.5);
    let result = fold_identity_chain(&input);
    assert_eq!(
        result.removed_neuron.as_deref(),
        Some("b"),
        "b folds, a never"
    );
    let only_a = creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
        ],
        vec![edge("input-0", "a", 1.5), edge("a", "output-0", 2.0)],
    );
    assert_refused(
        &only_a,
        "inbound weight 1.5 is not +/-1 (Issue #864 exact subset)",
    );
}

#[test]
fn an_existing_untyped_edge_from_source_to_consumer_blocks_the_fold() {
    let mut input = chain(0.0, "IDENTITY", 0.5);
    assert!(fold_identity_chain(&input).changed(), "control");
    input.synapses.push(edge("a", "output-0", 9.0));
    assert_refused(&input, "folding would create a duplicate a -> output-0");
}

#[test]
fn a_relay_listed_after_its_consumer_is_not_folded() {
    // b is listed after the output it feeds, so its edge is a back edge.
    let input = creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.0, "IDENTITY"),
        ],
        vec![
            edge("input-0", "a", 1.5),
            edge("a", "b", 2.0),
            edge("b", "output-0", 0.5),
        ],
    );
    assert_refused(&input, "the edge b -> output-0 reads one tick late");
    // Control: the same creature with the relay listed before the output folds.
    assert!(fold_identity_chain(&chain(0.0, "IDENTITY", 0.5)).changed());
}

#[test]
fn a_consumer_that_feeds_an_if_condition_is_not_folded() {
    // chain a -> b -> c, and c is the condition source of an IF neuron.
    let build = |condition_source: &str| {
        creature(
            vec![
                neuron("hidden", "a", 0.0, "IDENTITY"),
                neuron("hidden", "b", 0.0, "IDENTITY"),
                neuron("hidden", "c", 0.0, "IDENTITY"),
                neuron("hidden", "if-0", 0.0, "IF"),
                neuron("output", "output-0", 0.0, "IDENTITY"),
            ],
            vec![
                edge("input-0", "a", 1.5),
                edge("a", "b", 2.0),
                edge("b", "c", 3.0),
                typed(condition_source, "if-0", 1.0, "condition"),
                typed("input-0", "if-0", 1.0, "positive"),
                typed("input-0", "if-0", -1.0, "negative"),
                edge("if-0", "output-0", 1.0),
                edge("c", "output-0", 1.0),
            ],
        )
    };
    assert_refused(&build("c"), "c reaches an IF condition");
    // Control: the condition reads the input directly, so b -> c folds.
    let control = fold_identity_chain(&build("input-0"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

#[test]
fn a_non_finite_merged_weight_leaves_the_creature_unchanged() {
    let mut input = chain(0.0, "IDENTITY", 0.5);
    input.synapses[1].weight = 1e200;
    let finite = fold_identity_chain(&input);
    assert!(finite.changed(), "1e200 * 0.5 is finite");
    input.synapses[1].weight = 1e200;
    input.synapses[2].weight = 1e200;
    assert_refused(&input, "1e200 * 1e200 overflows to infinity");
}

/// `input-0 -> a -> b -> output-0` with relay bias 0.1, weights 1.5, 2, 3 and the
/// output bias -0.3. The 1.5 keeps `a` outside the Issue #864 observation-relay
/// subset. In `f32` the output sum at `x = 0` is exactly 0, while the
/// folded bias `-0.3 + 3 * 0.1` is about `5.55e-17` in `f64`.
fn threshold_consumer(output_squash: &str) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", 0.1, "IDENTITY"),
            neuron("output", "output-0", -0.3, output_squash),
        ],
        vec![
            edge("input-0", "a", 1.5),
            edge("a", "b", 2.0),
            edge("b", "output-0", 3.0),
        ],
    )
}

#[test]
fn a_threshold_consumer_is_not_folded_so_its_output_at_zero_is_kept() {
    for squash in ["STEP", "BIPOLAR"] {
        let input = threshold_consumer(squash);
        assert_refused(&input, "a threshold squash flips on one ulp at zero");
    }
    assert_eq!(output(&threshold_consumer("STEP"), 0.0), 0.0);
    // Controls: a summing consumer without a threshold still folds.
    for squash in ["IDENTITY", "TANH"] {
        let folded = fold_identity_chain(&threshold_consumer(squash));
        assert_eq!(folded.removed_neuron.as_deref(), Some("b"), "{squash}");
    }
}

#[test]
fn a_consumer_that_feeds_a_threshold_neuron_is_not_folded() {
    // a -> b -> c -> output-0 (STEP): c reaches the threshold through one more edge.
    let build = |output_squash: &str| {
        creature(
            vec![
                neuron("hidden", "a", 0.0, "IDENTITY"),
                neuron("hidden", "b", 0.1, "IDENTITY"),
                neuron("hidden", "c", -0.3, "IDENTITY"),
                neuron("output", "output-0", 0.0, output_squash),
            ],
            vec![
                edge("input-0", "a", 1.5),
                edge("a", "b", 2.0),
                edge("b", "c", 3.0),
                edge("c", "output-0", 1.0),
            ],
        )
    };
    assert_refused(&build("STEP"), "c reaches a STEP neuron");
    assert_refused(&build("BIPOLAR"), "c reaches a BIPOLAR neuron");
    let control = fold_identity_chain(&build("IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

/// `input-0 -> a -> b -> output-0` with weights 1.5 (keeping `a` outside the Issue
/// #864 observation-relay subset), 2, `w_out`, relay bias
/// `relay_bias` and output bias `output_bias`. The pair is chosen so the `f32`
/// pre-activation of `output-0` at `x = 0` sits exactly on the squash's jump,
/// while the folded `f64` bias `output_bias + w_out * relay_bias` lands an ulp to
/// one side of it.
fn jump_consumer(
    relay_bias: f64,
    output_bias: f64,
    w_out: f64,
    output_squash: &str,
) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "a", 0.0, "IDENTITY"),
            neuron("hidden", "b", relay_bias, "IDENTITY"),
            neuron("output", "output-0", output_bias, output_squash),
        ],
        vec![
            edge("input-0", "a", 1.5),
            edge("a", "b", 2.0),
            edge("b", "output-0", w_out),
        ],
    )
}

#[test]
fn a_std_inverse_consumer_is_not_folded_so_its_output_at_zero_is_kept() {
    // f32 sum at x = 0 is f32(0.3) + f32(f32(-0.1) * 3) = 0, so StdInverse gives
    // +1e10; the folded bias 0.3 + 3 * -0.1 = -5.55e-17 would give -1e10.
    let input = jump_consumer(-0.1, 0.3, 3.0, "StdInverse");
    assert_refused(&input, "StdInverse jumps from +1e10 to -1e10 at zero");
    assert_eq!(output(&input, 0.0), 1e10);
    let control = fold_identity_chain(&jump_consumer(-0.1, 0.3, 3.0, "IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

#[test]
fn an_exponential_consumer_is_not_folded_so_its_cap_is_not_crossed() {
    // The f32 sum at x = 0 is 35.999996, below the cap at 36; the folded bias
    // reaches 36 and Exponential jumps from about 4.3e15 to 9.007e15.
    let input = jump_consumer(3.6, 3.6, 9.0, "Exponential");
    assert_refused(&input, "Exponential jumps to its cap at 36");
    let control = fold_identity_chain(&jump_consumer(3.6, 3.6, 9.0, "IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

#[test]
fn a_log_sigmoid_consumer_is_not_folded_so_its_cap_is_not_crossed() {
    // The f32 sum at x = 0 is -708.99994, above the cap at -709; the folded bias
    // reaches -709 and LogSigmoid jumps from about -709 to -9.007e15.
    let input = jump_consumer(-64.6, -127.6, 9.0, "LogSigmoid");
    assert_refused(&input, "LogSigmoid jumps to its cap at -709");
    let control = fold_identity_chain(&jump_consumer(-64.6, -127.6, 9.0, "IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

#[test]
fn a_tan_consumer_is_not_folded_so_it_stays_on_its_side_of_the_asymptote() {
    // TAN swings between its two clamp values either side of pi / 2, so an ulp
    // in the pre-activation can move the output by 2000.
    let input = jump_consumer(0.1, -0.3, 3.0, "TAN");
    assert_refused(&input, "TAN swings across its asymptote");
    let control = fold_identity_chain(&jump_consumer(0.1, -0.3, 3.0, "IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}

#[test]
fn a_consumer_that_feeds_a_std_inverse_neuron_is_not_folded() {
    // a -> b -> c -> output-0 (StdInverse): c reaches the jump through one edge.
    let build = |output_squash: &str| {
        creature(
            vec![
                neuron("hidden", "a", 0.0, "IDENTITY"),
                neuron("hidden", "b", 0.1, "IDENTITY"),
                neuron("hidden", "c", -0.3, "IDENTITY"),
                neuron("output", "output-0", 0.0, output_squash),
            ],
            vec![
                edge("input-0", "a", 1.5),
                edge("a", "b", 2.0),
                edge("b", "c", 3.0),
                edge("c", "output-0", 1.0),
            ],
        )
    };
    for squash in ["StdInverse", "Exponential", "LogSigmoid", "TAN"] {
        assert_refused(&build(squash), &format!("c reaches a {squash} neuron"));
    }
    let control = fold_identity_chain(&build("IDENTITY"));
    assert_eq!(control.removed_neuron.as_deref(), Some("b"));
}
