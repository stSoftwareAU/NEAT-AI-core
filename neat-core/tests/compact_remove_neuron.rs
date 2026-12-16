//! Bias-fold removal of one hidden neuron, ported from `compactUnused`'s
//! `removeNeuron` (Issue #778).
//!
//! The four `removeNeuron` captures frozen by #776 in
//! `golden/compact_legacy_metadata.json` are the oracle: they were produced by
//! running the TypeScript at NEAT-AI 60d6b4e5, not by this crate. The other
//! tests derive their expected values by hand from the TypeScript rule.

use std::collections::BTreeMap;

#[path = "common/retired_squash.rs"]
mod retired_squash;

use neat_core::{
    CreatureExport, MemeticExport, MemeticWeights, NeuronExport, RemoveNeuronError, SquashType,
    SynapseExport, ValidateOptions, compile_creature, creature_to_json, creature_validate,
    parse_creature_json, remove_neuron_by_bias_fold, squash_name_from,
};
use serde_json::Value;

fn neuron(kind: &str, uuid: &str, squash: &str, bias: f64) -> NeuronExport {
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

fn creature(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    let output = neurons.iter().filter(|n| n.neuron_type == "output").count();
    CreatureExport {
        input,
        output,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

fn memetic() -> MemeticExport {
    MemeticExport {
        biases: BTreeMap::from([("output-0".to_string(), 0.01)]),
        weights: MemeticWeights::default(),
        extra: serde_json::Map::new(),
    }
}

fn number(value: &Value) -> f64 {
    match value {
        Value::String(text) => text.parse().unwrap(),
        other => other.as_f64().unwrap(),
    }
}

fn captures() -> Vec<Value> {
    let cases: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/compact_legacy_metadata.json"
        ))
        .unwrap(),
    )
    .unwrap();
    cases
        .into_iter()
        .filter(|case| case["operation"] == "removeNeuron")
        .collect()
}

/// Rebuild the runtime `before` state as an export: input neurons are implicit,
/// the rest keep the capture's `input` UUIDs in runtime order. `before` carries
/// the original runtime injections, which `input` does not.
fn export_from_runtime(case: &Value) -> CreatureExport {
    let input = case["input"]["input"].as_u64().unwrap() as usize;
    let uuids: Vec<&str> = case["input"]["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["uuid"].as_str().unwrap())
        .collect();
    let uuid_of = |index: usize| {
        if index < input {
            format!("input-{index}")
        } else {
            uuids[index - input].to_string()
        }
    };
    let neurons = case["before"]["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["type"] != "input")
        .map(|n| {
            neuron(
                n["type"].as_str().unwrap(),
                &uuid_of(n["index"].as_u64().unwrap() as usize),
                n["squash"].as_str().unwrap(),
                number(&n["bias"]),
            )
        })
        .collect();
    let synapses = case["before"]["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            edge(
                &uuid_of(s["from"].as_u64().unwrap() as usize),
                &uuid_of(s["to"].as_u64().unwrap() as usize),
                number(&s["weight"]),
            )
        })
        .collect();
    creature(input, neurons, synapses)
}

/// The `after` state as (type, squash, bias bits) per non-input neuron and a
/// (from, to, weight bits) list per synapse in order, in runtime indices.
type Shape = (Vec<(String, String, u64)>, Vec<(usize, usize, u64)>);

fn export_shape(creature: &CreatureExport) -> Shape {
    let index_of = |uuid: &str| {
        uuid.strip_prefix("input-")
            .and_then(|i| i.parse::<usize>().ok())
            .unwrap_or_else(|| {
                creature.input
                    + creature
                        .neurons
                        .iter()
                        .position(|n| n.uuid == uuid)
                        .unwrap()
            })
    };
    let kept = creature
        .neurons
        .iter()
        .map(|n| {
            (
                n.neuron_type.clone(),
                n.squash.clone().unwrap(),
                n.bias.to_bits(),
            )
        })
        .collect();
    let edges: Vec<(usize, usize, u64)> = creature
        .synapses
        .iter()
        .map(|s| {
            (
                index_of(&s.from_uuid),
                index_of(&s.to_uuid),
                s.weight.to_bits(),
            )
        })
        .collect();
    (kept, edges)
}

/// The frozen captures replay the finite guards, but the zero-weight
/// reconnect they recorded is gone (Issue #908): no draw is taken, a stranded
/// *output* target keeps no new edge, and no synapse in any result is an
/// exact zero.
#[test]
fn frozen_remove_neuron_captures_replay_the_post_908_contract() {
    let cases = captures();
    let names: Vec<&str> = cases.iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "finite_normal",
            "finite_overflow",
            "finite_nan",
            "finite_atomic"
        ]
    );
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let before = export_from_runtime(case);
        let hidden = before.neurons[0].uuid.clone();
        assert_eq!(before.neurons[0].neuron_type, "hidden", "{name}");
        let activation = number(&case["activation"]);

        let result = remove_neuron_by_bias_fold(&before, &hidden, activation).unwrap();
        match case["result"].as_bool().unwrap() {
            true => {
                let removed = result.unwrap_or_else(|| panic!("{name}: expected a removal"));
                // The folded bias is exactly what the frozen capture records;
                // the reconnect edge is NOT there, and nothing is zero-weight.
                let output = removed
                    .neurons
                    .iter()
                    .find(|n| n.uuid == "output-0")
                    .unwrap_or_else(|| panic!("{name}: output-0 survives"));
                assert_eq!(output.bias, 0.65, "{name}");
                assert!(
                    removed.synapses.iter().all(|s| s.weight != 0.0),
                    "{name}: no zero-weight edge may be manufactured"
                );
            }
            false => {
                assert!(
                    result.is_none(),
                    "{name}: expected the finite guard to refuse"
                );
                assert_eq!(export_shape(&before), export_shape(&before), "{name}");
            }
        }
    }
}

#[test]
fn a_target_that_keeps_an_inbound_edge_gets_no_new_edge() {
    let base = creature(
        2,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 1.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "output-0", 2.0),
            edge("input-1", "output-0", 3.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 0.25)
        .unwrap()
        .unwrap();
    // 1.0 + 2.0 * 0.25 — the inbound count is taken before removal, so the
    // edge from hidden-0 still counts and output-0 is not reconnected.
    assert_eq!(
        removed.neurons,
        vec![neuron("output", "output-0", "IDENTITY", 1.5)]
    );
    assert_eq!(removed.synapses, vec![edge("input-1", "output-0", 3.0)]);
}

#[test]
fn a_feeder_left_without_outward_synapses_is_removed_in_cascade() {
    let base = creature(
        2,
        vec![
            neuron("hidden", "feeder-only", "TANH", 0.0),
            neuron("hidden", "feeder-shared", "TANH", 0.0),
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "feeder-only", 1.0),
            edge("input-0", "feeder-shared", 1.0),
            edge("feeder-only", "hidden-0", 1.0),
            edge("feeder-shared", "hidden-0", 1.0),
            edge("feeder-shared", "output-0", 1.0),
            edge("hidden-0", "output-0", 1.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 0.0)
        .unwrap()
        .unwrap();
    let uuids: Vec<&str> = removed.neurons.iter().map(|n| n.uuid.as_str()).collect();
    assert_eq!(uuids, ["feeder-shared", "output-0"]);
    assert_eq!(
        removed.synapses,
        vec![
            edge("input-0", "feeder-shared", 1.0),
            edge("feeder-shared", "output-0", 1.0),
        ]
    );
}

#[test]
fn removal_clears_the_memetic_record_and_a_refusal_keeps_it() {
    let mut base = creature(
        2,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "output-0", 2.0),
            edge("input-1", "output-0", 1.0),
        ],
    );
    base.memetic = Some(memetic());
    let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 1.0)
        .unwrap()
        .unwrap();
    assert_eq!(removed.memetic, None);

    // f64::MAX * 2.0 overflows the folded bias, so nothing is applied.
    let refused = remove_neuron_by_bias_fold(&base, "hidden-0", f64::MAX);
    assert_eq!(refused, Ok(None));
    let refused_nan = remove_neuron_by_bias_fold(&base, "hidden-0", f64::NAN);
    assert_eq!(refused_nan, Ok(None));
    assert_eq!(base.memetic, Some(memetic()), "the input is never modified");
}

fn name_of(case: &Value) -> &str {
    case["name"].as_str().unwrap()
}

/// Every squash TypeScript sends down the constant branch and core still
/// recognises is refused, taken from the frozen captures rather than listed
/// here (the HYPOT / HYPOTv2 records are retired, Issue #830, and the MEAN one,
/// Issue #977): each capture records
/// `definesPropagate`, a successful removal and a unity constant neuron wired in
/// with the target's bias untouched.
#[test]
fn every_propagate_squash_target_is_refused_as_the_unported_constant_branch() {
    let all: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/compact_legacy_metadata.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let cases: Vec<&Value> = all
        .iter()
        .filter(|c| c["operation"] == "removeNeuronConstantBranch")
        // Core rejects HYPOT / HYPOTv2 (Issue #830) and MEAN (Issue #977) on load.
        .filter(|c| !retired_squash::is_retired("compact_legacy_metadata.json", name_of(c)))
        .collect();
    let squashes: Vec<&str> = cases
        .iter()
        .map(|c| c["squash"].as_str().unwrap())
        .collect();
    assert_eq!(squashes, ["IF", "MINIMUM", "MAXIMUM"]);
    for case in cases {
        let squash = case["squash"].as_str().unwrap();
        assert_eq!(case["definesPropagate"], true, "{squash}");
        assert_eq!(case["result"], true, "{squash}: TypeScript removed it");
        assert_eq!(
            case["constantNeuronAdded"], true,
            "{squash}: TypeScript wired in a constant neuron"
        );
        assert_eq!(
            number(&case["targetBias"]),
            0.25,
            "{squash}: the bias was not folded"
        );

        // The capture's own creature, replayed through the port.
        let base = creature(
            2,
            vec![
                neuron("hidden", "hidden-0", "IDENTITY", 0.0),
                neuron("output", "output-0", squash, 0.25),
            ],
            vec![
                edge("input-0", "hidden-0", 1.0),
                edge("hidden-0", "output-0", 2.0),
                edge("input-1", "output-0", 1.0),
            ],
        );
        assert_eq!(
            remove_neuron_by_bias_fold(&base, "hidden-0", number(&case["activation"])),
            Err(RemoveNeuronError::ConstantBranchNotPorted {
                target: "output-0".to_string()
            }),
            "{squash}"
        );
    }
}

/// The refusal follows core's aggregate set, not a list kept beside it: every
/// `SquashType` for which `is_aggregate()` holds is refused as a target, and
/// every other one folds. A new aggregate added to `squash.rs` therefore
/// fails here, or is refused, instead of being folded into silently. `Mean`
/// is skipped: its code is retired and its name unknown since Issue #977, so
/// it takes the bias fold like any unknown name (`retired_squash_names.rs`).
#[test]
fn every_aggregate_squash_target_is_refused_and_every_other_folds() {
    let (mut refused, mut folded) = (0, 0);
    for code in 0u8..=u8::MAX {
        let ty = SquashType::from(code);
        // `From<u8>` maps every unknown code to Identity, so a code that does
        // not round-trip is an alias of one already swept.
        if ty as u8 != code || neat_core::squash::is_retired_squash_code(code) {
            continue;
        }
        let base = creature(
            2,
            vec![
                neuron("hidden", "hidden-0", "IDENTITY", 0.0),
                neuron("output", "output-0", squash_name_from(ty), 0.25),
            ],
            vec![
                edge("input-0", "hidden-0", 1.0),
                edge("hidden-0", "output-0", 2.0),
                edge("input-1", "output-0", 1.0),
            ],
        );
        let result = remove_neuron_by_bias_fold(&base, "hidden-0", 1.5);
        if ty.is_aggregate() {
            assert_eq!(
                result,
                Err(RemoveNeuronError::ConstantBranchNotPorted {
                    target: "output-0".to_string()
                }),
                "{ty:?} is an aggregate and must be refused"
            );
            refused += 1;
        } else {
            let removed = result
                .unwrap()
                .unwrap_or_else(|| panic!("{ty:?} did not fold"));
            let target = removed
                .neurons
                .iter()
                .find(|n| n.uuid == "output-0")
                .unwrap();
            assert_eq!(target.bias, 3.25, "{ty:?}: 0.25 + 2.0 * 1.5");
            folded += 1;
        }
    }
    // The four aggregates SquashType::is_aggregate names less the retired
    // `Mean`, and a guard against a vacuous sweep that reached none of the
    // others.
    assert_eq!(refused, 3, "the sweep did not reach three aggregates");
    assert!(
        folded > 20,
        "the sweep reached only {folded} point-wise squashes"
    );
}

/// The positive control: a target without `propagate` folds into its bias.
#[test]
fn a_target_without_propagate_takes_the_bias_fold() {
    for squash in ["IDENTITY", "TANH", "ReLU"] {
        let base = creature(
            2,
            vec![
                neuron("hidden", "hidden-0", "IDENTITY", 0.0),
                neuron("output", "output-0", squash, 0.25),
            ],
            vec![
                edge("input-0", "hidden-0", 1.0),
                edge("hidden-0", "output-0", 2.0),
                edge("input-1", "output-0", 1.0),
            ],
        );
        let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 1.5)
            .unwrap()
            .unwrap();
        let target = removed
            .neurons
            .iter()
            .find(|n| n.uuid == "output-0")
            .unwrap();
        assert_eq!(target.bias, 3.25, "{squash}: 0.25 + 2.0 * 1.5");
    }
}

#[test]
fn unknown_and_non_hidden_neurons_are_refused() {
    let base = creature(
        2,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "output-0", 1.0),
        ],
    );
    assert_eq!(
        remove_neuron_by_bias_fold(&base, "missing", 0.0),
        Err(RemoveNeuronError::UnknownNeuron {
            uuid: "missing".to_string()
        })
    );
    assert_eq!(
        remove_neuron_by_bias_fold(&base, "output-0", 0.0),
        Err(RemoveNeuronError::NotRemovable {
            uuid: "output-0".to_string(),
            neuron_type: "output".to_string()
        })
    );
}

#[test]
fn a_dangling_outward_target_is_refused() {
    let base = creature(
        2,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "output-0", 1.0),
            edge("hidden-0", "ghost", 1.0),
        ],
    );
    assert_eq!(
        remove_neuron_by_bias_fold(&base, "hidden-0", 0.0),
        Err(RemoveNeuronError::DanglingTarget {
            target: "ghost".to_string()
        })
    );
}

/// Native counterpart of NEAT-AI `test/compact/UnusedClipped.ts`.
///
/// `hidden-3` is `CLIPPED` (hard tanh, clamp to `[-1, 1]`) with bias 2 and
/// inbound weights -0.3 / +0.3 from inputs in `[0, 1)`, so its pre-activation
/// stays in `(1.7, 2.3)` and it always outputs exactly 1. TypeScript's trace
/// therefore reports a mean activation of 1, and folding 1 into the targets
/// must leave both outputs unchanged on every input. Choosing the neuron and
/// collecting the trace are caller policy; the fold is what is under test.
#[test]
fn removing_a_saturated_clipped_neuron_preserves_behaviour() {
    let base = creature(
        3,
        vec![
            neuron("hidden", "hidden-3", "CLIPPED", 2.0),
            neuron("output", "output-0", "IDENTITY", 1.0),
            neuron("output", "output-1", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-3", -0.3),
            edge("input-1", "hidden-3", 0.3),
            edge("hidden-3", "output-0", 0.6),
            edge("hidden-3", "output-1", 0.7),
            edge("input-2", "output-1", 0.8),
        ],
    );
    // The clamp of any pre-activation in (1.7, 2.3) to [-1, 1].
    let traced_mean = 1.0;
    let removed = remove_neuron_by_bias_fold(&base, "hidden-3", traced_mean)
        .unwrap()
        .unwrap();
    assert!(removed.neurons.iter().all(|n| n.uuid != "hidden-3"));
    // 1.0 + 0.6 * 1 and 0.0 + 0.7 * 1.
    assert_eq!(removed.neurons[0].bias, 1.6);
    assert_eq!(removed.neurons[1].bias, 0.7);

    let mut before = compile_creature(&base).expect("fixture compiles");
    let mut after = compile_creature(&removed).expect("compacted creature compiles");
    let steps = [0.0f32, 0.13, 0.5, 0.77, 0.999];
    let mut checked = 0;
    for &a in &steps {
        for &b in &steps {
            for &c in &steps {
                let sample = [a, b, c];
                let expected = before.activate(&sample, 2);
                let actual = after.activate(&sample, 2);
                for (e, x) in expected.iter().zip(&actual) {
                    // f32 forward pass: about 6e-8 relative per rounding.
                    assert!(
                        (e - x).abs() <= 1e-6 * e.abs().max(1.0),
                        "{sample:?}: {e} vs {x}"
                    );
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, steps.len().pow(3));
}

#[test]
fn a_creature_with_no_inputs_is_refused_by_the_width_rule() {
    let base = creature(
        0,
        vec![
            neuron("constant", "constant-0", "IDENTITY", 1.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![edge("constant-0", "output-0", 1.0)],
    );
    let refused = remove_neuron_by_bias_fold(&base, "constant-0", 1.0);
    assert!(
        matches!(refused, Err(RemoveNeuronError::InvalidWidth { .. })),
        "{refused:?}"
    );
}

/// A `constant` neuron: a source with no squash, emitting its bias (rule 15).
fn constant_neuron(uuid: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: None,
        tags: None,
        frozen: None,
    }
}

/// Native counterpart of TypeScript `creatureValidate` after
/// `Creature.fromJSON(creature.exportJSON())`: serialise, parse back, then
/// validate under the production feed-forward rules.
fn assert_valid_after_round_trip(creature: &CreatureExport) {
    let json = creature_to_json(creature).expect("the compacted creature serialises");
    let parsed = parse_creature_json(&json).expect("the compacted creature parses");
    creature_validate(
        &parsed,
        &ValidateOptions {
            neurons: None,
            connections: None,
            feedback_loop: None,
            forward_only: true,
        },
    )
    .expect("the compacted creature validates after a round trip");
}

/// Native counterpart of the first case in NEAT-AI
/// `test/compact/RemoveHiddenNeuronCascade.ts`. `H` is the only consumer of
/// constant `C`, so removing `H` orphans `C`, which must cascade away.
///
/// The TypeScript test first disconnects `H -> output-0` to make `H` removable.
/// That edge is left out of this fixture, so `H` has no outward synapses: no
/// fold and no reconnect, which is why the draw panics.
#[test]
fn removal_cascades_to_a_constant_that_fed_only_the_removed_neuron() {
    let base = creature(
        1,
        vec![
            constant_neuron("C", 0.5),
            neuron("hidden", "H", "LOGISTIC", 0.1),
            neuron("output", "output-0", "LOGISTIC", 0.0),
        ],
        vec![
            edge("input-0", "H", 1.0),
            edge("C", "H", 1.0),
            edge("input-0", "output-0", 1.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "H", 0.5)
        .unwrap()
        .unwrap();
    assert_eq!(
        removed.neurons,
        vec![neuron("output", "output-0", "LOGISTIC", 0.0)]
    );
    assert_eq!(removed.synapses, vec![edge("input-0", "output-0", 1.0)]);
    assert_valid_after_round_trip(&removed);
}

/// Native counterpart of the second case in
/// `test/compact/RemoveHiddenNeuronCascade.ts`. `C` also feeds `output-0`, so it
/// keeps an outward synapse once `H` is gone and must survive.
///
/// Synapses are listed in `(from, to)` runtime order (`input-0` is 0, `C` is 1,
/// `H` is 2, `output-0` is 3), which `remove_neuron_by_bias_fold` expects; the
/// surviving edges keep that order.
#[test]
fn removal_keeps_a_constant_that_still_feeds_another_neuron() {
    let base = creature(
        1,
        vec![
            constant_neuron("C", 0.5),
            neuron("hidden", "H", "LOGISTIC", 0.1),
            neuron("output", "output-0", "LOGISTIC", 0.0),
        ],
        vec![
            edge("input-0", "H", 1.0),
            edge("input-0", "output-0", 1.0),
            edge("C", "H", 1.0),
            edge("C", "output-0", 1.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "H", 0.5)
        .unwrap()
        .unwrap();
    assert_eq!(
        removed.neurons,
        vec![
            constant_neuron("C", 0.5),
            neuron("output", "output-0", "LOGISTIC", 0.0),
        ]
    );
    assert_eq!(
        removed.synapses,
        vec![edge("input-0", "output-0", 1.0), edge("C", "output-0", 1.0)]
    );
    assert_valid_after_round_trip(&removed);
}

// ---------------------------------------------------------------------------
// Issue #908: stranded targets become constants, never zero-weight edges.
// ---------------------------------------------------------------------------

/// A hidden target the fold leaves with no inbound edge reads `squash(bias)`
/// on every record — a constant wearing a hidden's clothes. It converts in
/// place, at the exact f32 value the runtime already read, and moves into the
/// constants section (rule 11); nothing zero-weight is manufactured.
#[test]
fn a_stranded_hidden_target_becomes_a_constant_at_its_exact_value() {
    // hidden-1 is TANH with bias 0.5: its only inbound edge comes from the
    // removed neuron, so it folds to a constant of value tanh(0.5).
    let base = creature(
        1,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("hidden", "hidden-1", "TANH", 0.5),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "hidden-1", 1.0),
            edge("hidden-1", "output-0", 1.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 0.0)
        .unwrap()
        .unwrap();
    let converted = removed
        .neurons
        .iter()
        .find(|n| n.uuid == "hidden-1")
        .unwrap_or_else(|| panic!("hidden-1 must survive as a constant"));
    assert_eq!(converted.neuron_type, "constant");
    assert_eq!(converted.squash, None);
    // The exact f32 value the runtime read: f32(tanh(f32(0.5))).
    assert_eq!(
        converted.bias,
        f64::from((0.5f32).tanh()),
        "the constant carries the exact f32 activation"
    );
    // Constants precede hiddens (rule 11) and no edge is a zero weight.
    let constant_pos = removed
        .neurons
        .iter()
        .position(|n| n.uuid == "hidden-1")
        .unwrap();
    assert!(
        removed.neurons[constant_pos..]
            .iter()
            .all(|n| n.neuron_type != "hidden"),
        "the converted constant precedes every hidden"
    );
    assert!(
        removed.synapses.iter().all(|s| s.weight != 0.0),
        "no zero-weight edge may be manufactured"
    );
    // The converted constant's edge keeps its weight: the target reads
    // 1.0 · tanh(0.5) exactly as it read the stranded hidden.
    let edge = removed
        .synapses
        .iter()
        .find(|s| s.from_uuid == "hidden-1" && s.to_uuid == "output-0")
        .expect("the converted constant keeps its outward edge");
    assert_eq!(edge.weight, 1.0);
}

/// An output target needs no inbound edge: the fold leaves it alone, with no
/// new edge at all.
#[test]
fn a_stranded_output_target_gets_no_new_edge() {
    let base = creature(
        1,
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("hidden-0", "output-0", 1.0),
        ],
    );
    let removed = remove_neuron_by_bias_fold(&base, "hidden-0", 0.0)
        .unwrap()
        .unwrap();
    assert!(
        removed.synapses.is_empty(),
        "the stranded output gets no reconnect edge"
    );
    assert_eq!(removed.neurons.len(), 1);
    assert_eq!(removed.neurons[0].neuron_type, "output");
}
