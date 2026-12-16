//! `remove_backward_synapses` (Issue #779): the frozen TypeScript helper captures,
//! stateless-activation equivalence, and the three guards.

use neat_core::{
    CreatureExport, NeuronExport, SynapseExport, compile_creature, parse_creature_json,
    remove_backward_synapses,
};
use serde_json::Value;

fn neuron(kind: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias: 0.0,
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

fn helper_case(name: &str) -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy_helpers.json"
    );
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    cases
        .into_iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("missing helper capture {name}"))
}

fn recorded_rows(after: &Value) -> Vec<(String, String, f64)> {
    after["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["fromUUID"].as_str().unwrap().to_string(),
                s["toUUID"].as_str().unwrap().to_string(),
                s["weight"].as_f64().unwrap(),
            )
        })
        .collect()
}

fn rows(creature: &CreatureExport) -> Vec<(String, String, f64)> {
    creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.clone(), s.to_uuid.clone(), s.weight))
        .collect()
}

/// Stateless output: a fresh network per record, the declared contract.
fn stateless(creature: &CreatureExport, x: f32) -> f32 {
    compile_creature(creature).unwrap().activate(&[x], 1)[0]
}

#[test]
fn the_frozen_backward_repair_capture_loses_exactly_its_back_edge() {
    let case = helper_case("backward_repair");
    let input = parse_creature_json(&case["input"].to_string()).unwrap();
    let result = remove_backward_synapses(&input);
    assert_eq!(
        result.removed_synapses,
        case["result"]["removedSynapses"].as_u64().unwrap() as usize
    );
    assert_eq!(result.removed_synapses, 1);
    assert!(result.changed());
    assert_eq!(rows(&result.creature), recorded_rows(&case["after"]));
}

#[test]
fn the_frozen_forward_noop_capture_is_unchanged() {
    let case = helper_case("forward_noop");
    let input = parse_creature_json(&case["input"].to_string()).unwrap();
    let result = remove_backward_synapses(&input);
    assert_eq!(result.removed_synapses, 0);
    assert!(!result.changed());
    assert_eq!(result.creature, input);
    assert_eq!(rows(&result.creature), recorded_rows(&case["after"]));
}

/// `input -> h0 -> h1 -> out`, plus a back edge `h1 -> h0` of weight `back`.
fn summing_with_back_edge(back: f64) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "h0", "IDENTITY"),
            neuron("hidden", "h1", "IDENTITY"),
            neuron("output", "output-0", "IDENTITY"),
        ],
        vec![
            edge("input-0", "h0", 1.0),
            edge("h0", "h1", 0.5),
            edge("h1", "h0", back),
            edge("h1", "output-0", 1.0),
        ],
    )
}

#[test]
fn stateless_outputs_are_unchanged_for_a_summing_target() {
    let input = summing_with_back_edge(0.25);
    let result = remove_backward_synapses(&input);
    assert_eq!(result.removed_synapses, 1);
    // x = 2: h0 = 2 (the back edge reads 0 on a reset network), h1 = 1, out = 1.
    assert_eq!(stateless(&input, 2.0), 1.0);
    assert_eq!(stateless(&result.creature, 2.0), 1.0);
    // x = -4: h0 = -4, h1 = -2, out = -2.
    assert_eq!(stateless(&input, -4.0), -2.0);
    assert_eq!(stateless(&result.creature, -4.0), -2.0);
}

#[test]
fn survivors_keep_their_order() {
    let mut input = summing_with_back_edge(0.25);
    input.synapses.push(edge("input-0", "h1", 3.0));
    let result = remove_backward_synapses(&input);
    assert_eq!(
        rows(&result.creature),
        vec![
            ("input-0".to_string(), "h0".to_string(), 1.0),
            ("h0".to_string(), "h1".to_string(), 0.5),
            ("h1".to_string(), "output-0".to_string(), 1.0),
            ("input-0".to_string(), "h1".to_string(), 3.0),
        ]
    );
}

#[test]
fn a_back_edge_into_an_aggregate_target_is_kept() {
    // h0 = MAXIMUM(input * -1, h1 * 0.25). With the back edge reading 0 the
    // stateless output for x = 1 is MAXIMUM(-1, 0) = 0; dropping the edge would
    // give MAXIMUM(-1) = -1.
    let build = |squash: &str| {
        creature(
            vec![
                neuron("hidden", "h0", squash),
                neuron("hidden", "h1", "IDENTITY"),
                neuron("output", "output-0", "IDENTITY"),
            ],
            vec![
                edge("input-0", "h0", -1.0),
                edge("h0", "h1", 1.0),
                edge("h1", "h0", 0.25),
                edge("h1", "output-0", 1.0),
            ],
        )
    };
    let aggregate = build("MAXIMUM");
    let kept = remove_backward_synapses(&aggregate);
    assert_eq!(kept.removed_synapses, 0);
    assert_eq!(kept.creature, aggregate);
    assert_eq!(stateless(&aggregate, 1.0), 0.0);
    // Control: the same shape with a summing target is removed.
    assert_eq!(
        remove_backward_synapses(&build("IDENTITY")).removed_synapses,
        1
    );
}

#[test]
fn a_back_edge_into_an_unparsable_squash_is_kept() {
    let mut input = summing_with_back_edge(0.25);
    input.neurons[0].squash = Some("NOT_A_SQUASH".to_string());
    assert_eq!(remove_backward_synapses(&input).removed_synapses, 0);
    input.neurons[0].squash = None;
    assert_eq!(remove_backward_synapses(&input).removed_synapses, 0);
}

#[test]
fn a_back_edge_with_a_non_finite_weight_is_kept() {
    // inf * 0 is NaN, so the term is not a zero contribution.
    let input = summing_with_back_edge(f64::INFINITY);
    let result = remove_backward_synapses(&input);
    assert_eq!(result.removed_synapses, 0);
    assert_eq!(result.creature, input);
    assert_eq!(
        remove_backward_synapses(&summing_with_back_edge(0.25)).removed_synapses,
        1,
        "control: the finite weight is removed"
    );
}

#[test]
fn the_last_inbound_of_an_output_is_kept() {
    // `output-0` is listed before `h0`, so h0 -> output-0 is backward and is the
    // output's only inbound.
    let only = creature(
        vec![
            neuron("output", "output-0", "IDENTITY"),
            neuron("hidden", "h0", "IDENTITY"),
        ],
        vec![edge("input-0", "h0", 1.0), edge("h0", "output-0", 1.0)],
    );
    let result = remove_backward_synapses(&only);
    assert_eq!(result.removed_synapses, 0);
    assert_eq!(result.creature, only);

    // Control: with a second, forward inbound the backward one goes.
    let mut with_forward = only.clone();
    with_forward.synapses.push(edge("input-0", "output-0", 2.0));
    let removed = remove_backward_synapses(&with_forward);
    assert_eq!(removed.removed_synapses, 1);
    assert_eq!(
        rows(&removed.creature),
        vec![
            ("input-0".to_string(), "h0".to_string(), 1.0),
            ("input-0".to_string(), "output-0".to_string(), 2.0),
        ]
    );
}

#[test]
fn of_several_backward_inbounds_only_the_first_is_kept_for_an_output() {
    let input = creature(
        vec![
            neuron("output", "output-0", "IDENTITY"),
            neuron("hidden", "h0", "IDENTITY"),
            neuron("hidden", "h1", "IDENTITY"),
        ],
        vec![
            edge("input-0", "h0", 1.0),
            edge("input-0", "h1", 1.0),
            edge("h0", "output-0", 1.0),
            edge("h1", "output-0", 2.0),
        ],
    );
    let result = remove_backward_synapses(&input);
    assert_eq!(result.removed_synapses, 1);
    assert_eq!(
        rows(&result.creature)[2],
        ("h0".to_string(), "output-0".to_string(), 1.0)
    );
}

#[test]
fn a_self_loop_and_an_input_source_are_never_backward() {
    let mut input = summing_with_back_edge(0.25);
    input
        .synapses
        .retain(|s| !(s.from_uuid == "h1" && s.to_uuid == "h0"));
    input.synapses.push(edge("h0", "h0", 0.1));
    let result = remove_backward_synapses(&input);
    assert_eq!(result.removed_synapses, 0);
    assert_eq!(result.creature, input);
}
