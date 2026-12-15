//! The standalone narrow JSON modes refuse a rewrite that breaks the
//! frozen-topology rule (Issue #964). Each mode has an identical unfrozen
//! control that succeeds and changes the creature, and a positive control: a
//! frozen row the operation does not touch never causes a refusal.

use neat_core::compact_creature_json;
use serde_json::{Value, json};

fn call(request: Value) -> Value {
    serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
}

fn assert_refused(response: &Value) {
    assert_eq!(response["ok"], false, "{response}");
    assert_eq!(
        response["failure"]["reason"], "FROZEN_TOPOLOGY",
        "{response}"
    );
}

fn mark(frozen: bool) -> Value {
    if frozen { json!(true) } else { Value::Null }
}

fn with_frozen(mut value: Value, frozen: bool) -> Value {
    if frozen {
        value["frozen"] = mark(true);
    }
    value
}

/// Hidden `h` (optionally frozen) and hidden `k` (always frozen, untouched by
/// every operation below) both feed the output; `k` is fed by the input.
fn two_hidden(h_frozen: bool) -> Value {
    json!({"input":1,"output":1,"neurons":[
        with_frozen(json!({"type":"hidden","uuid":"h","bias":-0.58,"squash":"IDENTITY"}), h_frozen),
        {"type":"hidden","uuid":"k","bias":0.1,"squash":"IDENTITY","frozen":true},
        {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"k","weight":0.5},
            {"fromUUID":"h","toUUID":"output-0","weight":1.5},
            {"fromUUID":"k","toUUID":"output-0","weight":2.0}]})
}

#[test]
fn remove_hidden_refuses_a_frozen_neuron_but_not_an_untouched_one() {
    let refused = call(json!({"mode":"removeHidden","neuronUUID":"h","creature":two_hidden(true)}));
    assert_refused(&refused);

    let control =
        call(json!({"mode":"removeHidden","neuronUUID":"h","creature":two_hidden(false)}));
    assert_eq!(control["ok"], true, "{control}");
    assert_eq!(control["outcome"], "changed");
    assert_eq!(control["creature"]["neurons"].as_array().unwrap().len(), 2);
}

#[test]
fn cleanup_orphans_refuses_converting_a_frozen_orphan() {
    let refused = call(json!({"mode":"cleanupOrphans","creature":two_hidden(true)}));
    assert_refused(&refused);

    let control = call(json!({"mode":"cleanupOrphans","creature":two_hidden(false)}));
    assert_eq!(control["ok"], true, "{control}");
    assert_eq!(control["converted"], 1);
    assert_eq!(control["creature"]["neurons"][0]["type"], "constant");
    // The frozen, fed `k` is untouched and did not cause a refusal.
    assert_eq!(control["creature"]["neurons"][1]["frozen"], true);
}

fn role_creature(frozen: bool) -> Value {
    json!({"input":2,"output":1,"neurons":[
        {"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"g","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            with_frozen(json!({"fromUUID":"input-0","toUUID":"h","weight":0.5,"type":"positive"}), frozen),
            {"fromUUID":"input-1","toUUID":"g","weight":0.5,"type":"positive","frozen":true},
            {"fromUUID":"h","toUUID":"output-0","weight":1.0},
            {"fromUUID":"g","toUUID":"output-0","weight":1.0}]})
}

#[test]
fn repair_inward_refuses_clearing_a_frozen_synapse_role() {
    let refused = call(
        json!({"mode":"repairInward","neuronUUID":"h","clearRoles":true,
        "creature":role_creature(true)}),
    );
    assert_refused(&refused);

    let control = call(
        json!({"mode":"repairInward","neuronUUID":"h","clearRoles":true,
        "creature":role_creature(false)}),
    );
    assert_eq!(control["ok"], true, "{control}");
    assert_eq!(control["cleared"], 1, "{control}");
    assert_eq!(control["outcome"], "changed");
}

fn duplicate_creature(frozen: bool) -> Value {
    json!({"input":2,"output":1,"neurons":[
        {"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"fromUUID":"input-1","toUUID":"output-0","weight":0.7,"frozen":true},
            {"fromUUID":"input-0","toUUID":"h","weight":0.25},
            with_frozen(json!({"fromUUID":"input-0","toUUID":"h","weight":0.5}), frozen),
            {"fromUUID":"h","toUUID":"output-0","weight":1.0}]})
}

#[test]
fn merge_duplicates_refuses_merging_a_frozen_row() {
    let refused = call(json!({"mode":"mergeDuplicates","creature":duplicate_creature(true)}));
    assert_refused(&refused);

    let control = call(json!({"mode":"mergeDuplicates","creature":duplicate_creature(false)}));
    assert_eq!(control["ok"], true, "{control}");
    assert_eq!(control["merged"], 1);
    assert_eq!(control["creature"]["synapses"].as_array().unwrap().len(), 3);
}

fn traced_creature(frozen: bool) -> Value {
    json!({"input":1,"output":1,"neurons":[
        with_frozen(json!({"type":"hidden","uuid":"h","bias":0.0,"squash":"TANH"}), frozen),
        {"type":"hidden","uuid":"k","bias":0.0,"squash":"TANH","frozen":true},
        {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"h","weight":1.0},
            {"fromUUID":"input-0","toUUID":"k","weight":1.0},
            {"fromUUID":"h","toUUID":"output-0","weight":2.0},
            {"fromUUID":"k","toUUID":"output-0","weight":2.0}]})
}

#[test]
fn traced_constants_refuses_folding_a_frozen_neuron() {
    let constants = json!([{"uuid":"h","constantOutput":0.5}]);
    let refused = call(json!({"mode":"tracedConstants","constants":constants,
        "creature":traced_creature(true)}));
    assert_refused(&refused);

    let control = call(json!({"mode":"tracedConstants","constants":constants,
        "creature":traced_creature(false)}));
    assert_eq!(control["ok"], true, "{control}");
    assert_eq!(control["outcome"], "changed");
}

#[test]
fn simplify_never_rewrites_a_frozen_neuron_it_would_otherwise_change() {
    // An identity relay `h` between the input and the output is what simplify
    // folds away; freezing it must stop that, whichever gate answers first.
    let creature = |frozen: bool| {
        json!({"input":1,"output":1,"neurons":[
            with_frozen(json!({"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY"}), frozen),
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],
            "synapses":[
                {"fromUUID":"input-0","toUUID":"h","weight":1.0},
                {"fromUUID":"h","toUUID":"output-0","weight":1.0}]})
    };
    let control = call(json!({"mode":"simplify","creature":creature(false)}));
    assert_eq!(control["ok"], true, "{control}");
    let frozen = call(json!({"mode":"simplify","creature":creature(true)}));
    assert_eq!(frozen["ok"], false, "{frozen}");
    assert_eq!(frozen["failure"]["reason"], "FROZEN_TOPOLOGY", "{frozen}");
    assert_eq!(control["outcome"], "changed", "{control}");
}
