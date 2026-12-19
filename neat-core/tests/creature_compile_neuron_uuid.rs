//! `compile_creature` refuses a listed neuron whose `uuid` is already taken
//! (Issue #1038).
//!
//! The UUID-to-index map used to take each listed neuron's `uuid` without
//! looking: a repeat silently moved the mapping onto the later neuron, so every
//! synapse naming that UUID was wired to it while both neurons stayed listed,
//! and `compile_creature` returned `Ok`. Every edit that walks `neurons` by UUID
//! then saw those synapses twice (`drop_saturated_inputs` reported one removed
//! synapse once per listed neuron). These tests pin the typed refusal and, as
//! the oracle against over-refusal, that the same creature with distinct UUIDs
//! still compiles every edge it declares.

use std::error::Error;

use neat_core::{CreatureError, compile_creature, parse_creature_json};

/// One input, two hidden neurons with the given UUIDs, and one output fed by
/// both hidden neurons. Each hidden neuron reads `input-0`.
fn creature_json(first: &str, second: &str) -> String {
    format!(
        r#"{{
            "input": 1,
            "output": 1,
            "neurons": [
                {{"type": "hidden", "uuid": "{first}", "bias": 0.0, "squash": "IDENTITY"}},
                {{"type": "hidden", "uuid": "{second}", "bias": 0.5, "squash": "IDENTITY"}},
                {{"type": "output", "uuid": "out-0", "bias": 0.0, "squash": "IDENTITY"}}
            ],
            "synapses": [
                {{"fromUUID": "input-0", "toUUID": "{first}", "weight": 1.0}},
                {{"fromUUID": "{first}", "toUUID": "out-0", "weight": 1.0}},
                {{"fromUUID": "{second}", "toUUID": "out-0", "weight": 2.0}}
            ]
        }}"#
    )
}

fn compile_error(json: &str) -> CreatureError {
    let creature = parse_creature_json(json).expect("fixture parses");
    compile_creature(&creature)
        .err()
        .expect("a repeated neuron UUID must be refused")
}

#[test]
fn distinct_neuron_uuids_compile_every_edge_they_declare() {
    let creature = parse_creature_json(&creature_json("h-1", "h-2")).expect("fixture parses");
    let network = compile_creature(&creature).expect("every uuid is distinct");
    // Three declared edges, three compiled synapses.
    assert_eq!(network.synapses().len(), 3);
}

#[test]
fn two_listed_neurons_sharing_a_uuid_are_refused() {
    // Sharing `h` also makes the two `h -> out-0` rows one repeated pair. The
    // repeated neuron is the cause, so it is what the refusal names, not
    // `DuplicateSynapse`.
    match compile_error(&creature_json("h", "h")) {
        CreatureError::DuplicateNeuronUuid { uuid } => assert_eq!(uuid, "h"),
        other => panic!("expected DuplicateNeuronUuid, got {other:?}"),
    }
}

#[test]
fn a_listed_neuron_reusing_an_input_wire_uuid_is_refused() {
    // `input-0` is observation 0's wire UUID. A listed neuron taking it would
    // rewire every `fromUUID: "input-0"` edge away from the observation.
    match compile_error(&creature_json("input-0", "h-2")) {
        CreatureError::DuplicateNeuronUuid { uuid } => assert_eq!(uuid, "input-0"),
        other => panic!("expected DuplicateNeuronUuid, got {other:?}"),
    }
}

#[test]
fn an_input_shaped_uuid_past_the_declared_width_is_not_a_repeat() {
    // The creature declares one input, so `input-1` names no observation and
    // nothing else uses it: a plain (if odd) listed UUID, which still compiles.
    let creature = parse_creature_json(&creature_json("input-1", "h-2")).expect("fixture parses");
    let network = compile_creature(&creature).expect("input-1 is not an input of this creature");
    assert_eq!(network.synapses().len(), 3);
}

#[test]
fn the_refusal_names_the_first_repeat_in_declaration_order() {
    // Listed as b, a, b, a: `b` repeats first (third entry), `a` second
    // (fourth entry). The answer is `b`. Read from the end, or in whatever order
    // a hash map yields, the first repeat would be `a`.
    let json = r#"{
        "input": 1,
        "output": 1,
        "neurons": [
            {"type": "hidden", "uuid": "b", "bias": 0.0, "squash": "IDENTITY"},
            {"type": "hidden", "uuid": "a", "bias": 0.0, "squash": "IDENTITY"},
            {"type": "hidden", "uuid": "b", "bias": 0.0, "squash": "IDENTITY"},
            {"type": "hidden", "uuid": "a", "bias": 0.0, "squash": "IDENTITY"},
            {"type": "output", "uuid": "out-0", "bias": 0.0, "squash": "IDENTITY"}
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "a", "weight": 1.0},
            {"fromUUID": "a", "toUUID": "out-0", "weight": 1.0},
            {"fromUUID": "b", "toUUID": "out-0", "weight": 1.0}
        ]
    }"#;
    match compile_error(json) {
        CreatureError::DuplicateNeuronUuid { uuid } => assert_eq!(uuid, "b"),
        other => panic!("expected DuplicateNeuronUuid, got {other:?}"),
    }
}

#[test]
fn a_repeated_output_uuid_is_refused() {
    // Two outputs under one UUID: the output count matches the declaration, so
    // only the UUID rule can speak.
    let json = r#"{
        "input": 1,
        "output": 2,
        "neurons": [
            {"type": "output", "uuid": "out", "bias": 0.0, "squash": "IDENTITY"},
            {"type": "output", "uuid": "out", "bias": 1.0, "squash": "IDENTITY"}
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "out", "weight": 1.0}
        ]
    }"#;
    match compile_error(json) {
        CreatureError::DuplicateNeuronUuid { uuid } => assert_eq!(uuid, "out"),
        other => panic!("expected DuplicateNeuronUuid, got {other:?}"),
    }
}

#[test]
fn the_refusal_reads_as_a_std_error_naming_the_uuid() {
    let err = CreatureError::DuplicateNeuronUuid {
        uuid: "h".to_string(),
    };
    assert_eq!(err.to_string(), "Duplicate neuron UUID: h");
    // A structural failure, not a JSON one: no source chain.
    assert!(err.source().is_none());
}
