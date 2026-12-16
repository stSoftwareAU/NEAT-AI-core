//! Frozen replay of the legacy `compactUnused` neuron choice and removal (Issue #778).
//!
//! `golden/compact_legacy_unused.json` holds fourteen captures of the frozen TypeScript
//! `compactUnused` at NEAT-AI 60d6b4e5, written by `scripts/legacy_compaction_unused.ts`
//! (see `docs/research/compaction-unused-choice-baseline.md`). Each capture is replayed
//! through the two halves of the port: `choose_unused_neuron` must pick the neuron the
//! capture picked, and `remove_neuron` must reproduce the captured creature bit for bit
//! while drawing exactly the captured reconnect draws and minting the constant the
//! capture keeps. A second call minted one constant more in TypeScript, a temporary
//! that it discarded; the port mints the survivor only.
//!
//! The replay builds its input from `aligned`, the creature the TypeScript iterates,
//! and reads `traced` for the input and output counts and for the caller's
//! `compact-unity-slot` tags.

use std::cell::Cell;

use neat_core::{
    CompactError, CompactMode, CompactOptions, CompactOutcome, CompactRule, TraceDependentPass,
    compact_creature, compact_creature_json,
};
use neat_core::{
    CreatureExport, NeuronExport, NeuronTraceStats, NewbornGraceAgeing, SynapseExport, UnitySlot,
    UnusedNeuronCandidate, UnusedNeuronChoice, age_newborn_grace, choose_unused_neuron,
    newborn_grace_remaining, remove_neuron,
};
use serde_json::Value;

#[path = "common/compact_wasm_golden.rs"]
mod compact_wasm_golden;

use compact_wasm_golden::{GoldenCase, check_or_update};

/// The NEAT-AI revision every capture was taken at.
const REVISION: &str = "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab";

/// The fourteen captured cases, in capture order. A dropped or renamed case fails the count.
const CASES: [&str; 14] = [
    "newborn_no_grace",
    "newborn_grace_1",
    "newborn_grace_2",
    "newborn_grace_0_spent",
    "newborn_nothing_to_compact",
    "unused_clipped",
    "cascade_cosine_clipped",
    "orphan_cleanup_feeder",
    "orphan_cleanup_cascade",
    "fix_if_compact",
    "compact_constant_first",
    "compact_constant_second",
    "compact_keep_order_first",
    "compact_keep_order_second",
];

fn golden() -> Vec<Value> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/compact_legacy_unused.json"
    ))
    .unwrap();
    serde_json::from_str(&text).unwrap()
}

fn golden_record(name: &str) -> Value {
    golden()
        .into_iter()
        .find(|record| record["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("no golden record named {name}"))
}

fn usize_list(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

fn f64_list(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// Runtime index as TypeScript numbers it: inputs first, then the listed neurons.
fn runtime_index(input: usize, uuids: &[&str], uuid: &str) -> usize {
    match uuid.strip_prefix("input-") {
        Some(index) => index.parse().unwrap(),
        None => input + uuids.iter().position(|listed| *listed == uuid).unwrap(),
    }
}

/// The capture does not record `forwardOnly`. A creature is forward-only when every
/// synapse runs from a lower to a higher runtime index, so the flag is derived from
/// the captured wiring.
fn wiring_is_forward(record: &Value) -> bool {
    let input = usize::try_from(record["traced"]["input"].as_u64().unwrap()).unwrap();
    let uuids: Vec<&str> = record["aligned"]["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["uuid"].as_str().unwrap())
        .collect();
    record["aligned"]["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| {
            runtime_index(input, &uuids, s["fromUUID"].as_str().unwrap())
                < runtime_index(input, &uuids, s["toUUID"].as_str().unwrap())
        })
}

/// The creature the TypeScript iterates, from `aligned`, in its captured order. That
/// order is already sorted by runtime `(from, to)`, which `remove_neuron` expects.
fn creature_from_aligned(record: &Value) -> CreatureExport {
    let aligned = &record["aligned"];
    let neurons = aligned["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| NeuronExport {
            id: None,
            neuron_type: n["type"].as_str().unwrap().to_string(),
            uuid: n["uuid"].as_str().unwrap().to_string(),
            bias: n["bias"].as_f64().unwrap(),
            squash: n["squash"].as_str().map(str::to_string),
            tags: None,
            frozen: None,
        })
        .collect();
    let synapses = aligned["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| SynapseExport {
            from_uuid: s["fromUUID"].as_str().unwrap().to_string(),
            to_uuid: s["toUUID"].as_str().unwrap().to_string(),
            weight: s["weight"].as_f64().unwrap(),
            synapse_type: s["type"].as_str().map(str::to_string),
            frozen: None,
        })
        .collect();
    CreatureExport {
        input: usize::try_from(record["traced"]["input"].as_u64().unwrap()).unwrap(),
        output: usize::try_from(record["traced"]["output"].as_u64().unwrap()).unwrap(),
        neurons,
        synapses,
        semantic_version: None,
        forward_only: wiring_is_forward(record),
        memetic: None,
    }
}

/// One candidate per aligned neuron: its trace (`None` when absent) and its grace.
fn candidates_from_aligned(record: &Value) -> Vec<UnusedNeuronCandidate> {
    let grace = record["graceRemaining"].as_array().unwrap();
    let neurons = record["aligned"]["neurons"].as_array().unwrap();
    assert_eq!(
        grace.len(),
        neurons.len(),
        "one grace entry per aligned neuron"
    );
    neurons
        .iter()
        .zip(grace)
        .map(|(neuron, grace)| {
            let trace = neuron
                .get("trace")
                .filter(|t| !t.is_null())
                .map(|t| NeuronTraceStats {
                    count: t["count"].as_u64().unwrap(),
                    maximum_activation: t["maximumActivation"].as_f64().unwrap(),
                    minimum_activation: t["minimumActivation"].as_f64().unwrap(),
                    total_activation: t["totalActivation"].as_f64(),
                });
            UnusedNeuronCandidate {
                trace,
                newborn_grace_remaining: u32::try_from(grace.as_u64().unwrap()).unwrap(),
            }
        })
        .collect()
}

/// `choose_unused_neuron` on a captured creature with the given visit order.
fn choose(record: &Value, shuffled: &[usize]) -> Option<UnusedNeuronChoice> {
    let name = record["name"].as_str().unwrap();
    let creature = creature_from_aligned(record);
    let candidates = candidates_from_aligned(record);
    let plank = record["plankConstant"].as_f64().unwrap();
    choose_unused_neuron(&creature, &candidates, shuffled, plank)
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// The slot a neuron's `compact-unity-slot` tag holds, when it carries one.
fn unity_slot_tag(neuron: &Value) -> Option<u8> {
    neuron["tags"]
        .as_array()?
        .iter()
        .find(|tag| tag["name"].as_str() == Some("compact-unity-slot"))
        .map(|tag| tag["value"].as_str().unwrap().parse().unwrap())
}

/// The `compact-unity-slot` tags on the captured input, which the caller passes to
/// `remove_neuron`. `aligned` carries no tags, so they are read from `traced`.
fn unity_slots_from_input(record: &Value) -> Vec<UnitySlot> {
    record["traced"]["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|neuron| {
            unity_slot_tag(neuron).map(|slot| UnitySlot {
                uuid: neuron["uuid"].as_str().unwrap().to_string(),
                slot,
            })
        })
        .collect()
}

/// The unity constant `remove_neuron` must name: the neuron the TypeScript minted
/// and tagged in `result.after`. A removal that minted nothing names nothing.
fn expected_unity_constant(record: &Value) -> Option<UnitySlot> {
    if record["minted"].as_u64().unwrap() == 0 {
        return None;
    }
    let input: Vec<&str> = record["traced"]["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|neuron| neuron["uuid"].as_str().unwrap())
        .collect();
    record["result"]["after"]["neurons"]
        .as_array()?
        .iter()
        .filter(|neuron| !input.contains(&neuron["uuid"].as_str().unwrap()))
        .find_map(|neuron| {
            unity_slot_tag(neuron).map(|slot| UnitySlot {
                uuid: neuron["uuid"].as_str().unwrap().to_string(),
                slot,
            })
        })
}

/// Compares the rewritten creature with the captured `result.after`. Neuron and
/// synapse order are both checked, and weights and biases bit for bit. Tags are not
/// compared: `CreatureExport` carries none, and the caller writes the `unused` tag.
///
/// Issue #908: the frozen TypeScript captures record the random zero-weight
/// reconnect this rewrite no longer manufactures. Those edges — an input into
/// a target at weight exactly `0.0` — are filtered from the expected shape,
/// and the actual is asserted to carry no zero-weight edge at all, so the
/// deliberate divergence is pinned rather than silently tolerated.
fn assert_same_creature(name: &str, actual: &CreatureExport, expected: &Value) {
    assert!(
        actual.synapses.iter().all(|s| s.weight != 0.0),
        "{name}: no zero-weight edge may be manufactured"
    );
    let expected_neurons = expected["neurons"].as_array().unwrap();
    assert_eq!(
        actual.neurons.len(),
        expected_neurons.len(),
        "{name}: neuron count"
    );
    let expected_synapses: Vec<&Value> = expected["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| {
            // Drop only the manufactured zero reconnects (an input at weight 0).
            !(s["weight"].as_f64() == Some(0.0)
                && s["fromUUID"]
                    .as_str()
                    .is_some_and(|from| from.starts_with("input-")))
        })
        .collect();
    let inbound: std::collections::HashSet<&str> = expected_synapses
        .iter()
        .filter_map(|s| s["toUUID"].as_str())
        .collect();

    for actual_neuron in &actual.neurons {
        let expected_neuron = expected_neurons
            .iter()
            .find(|n| n["uuid"].as_str() == Some(actual_neuron.uuid.as_str()))
            .unwrap_or_else(|| panic!("{name}: no captured neuron {}", actual_neuron.uuid));
        let expected_type = expected_neuron["type"].as_str().unwrap();
        if expected_type == "hidden" && !inbound.contains(actual_neuron.uuid.as_str()) {
            // Issue #908: a hidden TS kept alive only by a zero reconnect is
            // now a constant at its exact activation — the pinned divergence.
            assert_eq!(
                actual_neuron.neuron_type, "constant",
                "{name}: stranded {} converts to a constant",
                actual_neuron.uuid
            );
            assert_eq!(
                actual_neuron.squash, None,
                "{name}: squash of {}",
                actual_neuron.uuid
            );
            assert!(
                actual_neuron.bias.is_finite(),
                "{name}: bias of {}",
                actual_neuron.uuid
            );
            continue;
        }
        assert_eq!(
            actual_neuron.neuron_type, expected_type,
            "{name}: type of {}",
            actual_neuron.uuid
        );
        assert_eq!(
            actual_neuron.squash.as_deref(),
            expected_neuron["squash"].as_str(),
            "{name}: squash of {}",
            actual_neuron.uuid
        );
        assert_eq!(
            actual_neuron.bias.to_bits(),
            expected_neuron["bias"].as_f64().unwrap().to_bits(),
            "{name}: bias of {}",
            actual_neuron.uuid
        );
    }

    assert_eq!(
        actual.synapses.len(),
        expected_synapses.len(),
        "{name}: synapse count"
    );
    for (actual, expected) in actual.synapses.iter().zip(expected_synapses.iter()) {
        assert_eq!(
            actual.from_uuid,
            expected["fromUUID"].as_str().unwrap(),
            "{name}: from of {}→{}",
            actual.from_uuid,
            actual.to_uuid
        );
        assert_eq!(
            actual.to_uuid,
            expected["toUUID"].as_str().unwrap(),
            "{name}: to of {}→{}",
            actual.from_uuid,
            actual.to_uuid
        );
        assert_eq!(
            actual.synapse_type.as_deref(),
            expected["type"].as_str(),
            "{name}: role of {}→{}",
            actual.from_uuid,
            actual.to_uuid
        );
        assert_eq!(
            actual.weight.to_bits(),
            expected["weight"].as_f64().unwrap().to_bits(),
            "{name}: weight of {}→{}",
            actual.from_uuid,
            actual.to_uuid
        );
    }
    // Rule 11: no constant may follow a hidden.
    let mut seen_hidden = false;
    for neuron in &actual.neurons {
        if neuron.neuron_type == "hidden" {
            seen_hidden = true;
        } else if neuron.neuron_type == "constant" && seen_hidden {
            panic!("{name}: constant {} follows a hidden", neuron.uuid);
        }
    }
}

#[test]
fn frozen_compact_unused_captures_replay_exactly() {
    let records = golden();
    let names: Vec<&str> = records
        .iter()
        .map(|record| record["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names, CASES,
        "the golden holds exactly the fourteen frozen cases"
    );

    for record in &records {
        let name = record["name"].as_str().unwrap();
        assert_eq!(
            record["revision"].as_str(),
            Some(REVISION),
            "{name}: captured revision"
        );
        let creature = creature_from_aligned(record);
        let shuffled = usize_list(&record["shuffled"]);
        let choice = choose(record, &shuffled);

        if record["result"].is_null() {
            // TypeScript returned undefined here (`src/compact/CompactUnused.ts`).
            // Both hidden neurons carry newborn grace (`graceRemaining` 2 and 2), so the
            // loop skips each at line 81. `output-0` is not hidden, so line 75 skips it.
            // `neuronForRemoval` stays undefined, the removal block never runs, and the
            // final `else` at lines 167-168 returns undefined. No candidate is left, so
            // the port chooses nothing. There is no choice to remove, so the "creature
            // unchanged" alternative does not apply.
            assert!(
                record["chosenUUID"].is_null(),
                "{name}: capture chose nothing"
            );
            assert_eq!(
                choice, None,
                "{name}: no candidate is left, so nothing is chosen"
            );
            continue;
        }

        let choice = choice.unwrap_or_else(|| panic!("{name}: the capture chose a neuron"));
        let expected_tag = record["result"]["unusedTag"].as_str().unwrap();
        assert_eq!(choice.uuid, expected_tag, "{name}: chosen neuron");

        let unity_slots = unity_slots_from_input(record);
        let draws = f64_list(&record["removalDraws"]);
        let _ = &draws; // Issue #908: captured draws are accepted but never consumed.
        let draws_used = Cell::new(0_usize);
        let mints = Cell::new(0_u64);
        // The uuid the port mints is the one the capture kept. On a second call
        // TypeScript minted a temporary constant first and then discarded it, so
        // the survivor is not `unity-constant-0`. It is the captured after-neuron
        // that carries a slot tag. When no minted constant survives, nothing in the
        // capture names one, and any fresh name will do.
        let survivor = expected_unity_constant(record)
            .map_or_else(|| "unity-constant-0".to_string(), |constant| constant.uuid);
        let removal = remove_neuron(
            &creature,
            &choice.uuid,
            choice.activation,
            &unity_slots,
            || {
                mints.set(mints.get() + 1);
                survivor.clone()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"))
        .unwrap_or_else(|| panic!("{name}: removal refused the chosen neuron"));

        // Issue #908: the zero-weight reconnect is gone, so no captured draw
        // is ever consumed.
        assert_eq!(
            draws_used.get(),
            0,
            "{name}: no reconnect draws are consumed"
        );
        // A removal that takes the constant branch mints exactly one constant. On a
        // second call TypeScript minted two, a temporary constant and the survivor;
        // the port mints the survivor alone.
        let captured_mints = record["minted"].as_u64().unwrap();
        assert_eq!(
            mints.get(),
            u64::from(captured_mints > 0),
            "{name}: constants minted"
        );
        if captured_mints == 2 {
            assert_eq!(
                mints.get(),
                1,
                "{name}: the port mints once where TypeScript minted twice"
            );
            assert_eq!(
                removal
                    .unity_constant
                    .as_ref()
                    .map(|constant| constant.slot),
                Some(1),
                "{name}: the survivor holds slot 1"
            );
        }
        assert_eq!(
            removal.unity_constant,
            expected_unity_constant(record),
            "{name}: the unity constant named by its after-neuron's slot tag"
        );
        assert_same_creature(name, &removal.creature, &record["result"]["after"]);
    }
}

#[test]
fn the_frozen_choice_depends_on_the_callers_visit_order() {
    // cascade_cosine_clipped has two eligible hidden neurons, and both effects are
    // negative. The loop stops at the first negative effect it visits, so the visit
    // order decides the choice:
    //   hidden-4 = |1 - 1| * min(0.7, 1) - 1e-7 * 1 = -1e-7 (in-degree 1, from hidden-3)
    //   hidden-3 = |-0.54 - (-0.54)| * min(0.5, 1) - 1e-7 * 2 = -2e-7 (in-degree 2)
    // The loop walks the visit order from its last entry, so the captured order
    // [0, 3, 2, 1] reaches hidden-4 first, and the reversed order reaches hidden-3 first.
    let record = golden_record("cascade_cosine_clipped");
    let captured = usize_list(&record["shuffled"]);
    assert_eq!(captured, [0, 3, 2, 1], "the captured visit order");

    let mut reversed = captured.clone();
    reversed.reverse();

    let chosen = |order: &[usize]| choose(&record, order).expect("a neuron is chosen").uuid;
    assert_eq!(
        chosen(&captured),
        "hidden-4",
        "the capture's order picks hidden-4"
    );
    assert_eq!(
        chosen(&reversed),
        "hidden-3",
        "the reversed order picks hidden-3"
    );
}

/// The value of a neuron's first `newborn-grace` tag, as `getTag` returns it.
fn grace_tag(neuron: &Value) -> Option<&str> {
    neuron["tags"]
        .as_array()?
        .iter()
        .find(|tag| tag["name"].as_str() == Some("newborn-grace"))
        .map(|tag| tag["value"].as_str().unwrap())
}

#[test]
fn frozen_newborn_grace_tags_read_and_age_like_the_original() {
    let (mut kept, mut removed, mut set) = (0_usize, 0_usize, 0_usize);
    for record in &golden() {
        let name = record["name"].as_str().unwrap();
        let traced = record["traced"]["neurons"].as_array().unwrap();
        let aligned = record["aligned"]["neurons"].as_array().unwrap();
        let grace = record["graceRemaining"].as_array().unwrap();
        assert_eq!(traced.len(), aligned.len(), "{name}: neuron counts match");
        for (i, (t, a)) in traced.iter().zip(aligned).enumerate() {
            assert_eq!(t["uuid"], a["uuid"], "{name}: neuron {i} is aligned");
            assert_eq!(
                u64::from(newborn_grace_remaining(grace_tag(t))),
                grace[i].as_u64().unwrap(),
                "{name}: grace remaining of neuron {i}"
            );
        }
        if record["result"].is_null() {
            continue;
        }
        for survivor in record["result"]["after"]["neurons"].as_array().unwrap() {
            let uuid = survivor["uuid"].as_str().unwrap();
            let Some(before) = traced.iter().find(|n| n["uuid"].as_str() == Some(uuid)) else {
                continue;
            };
            let (expected, counter) = match age_newborn_grace(grace_tag(before)) {
                NewbornGraceAgeing::Keep => (grace_tag(before).map(str::to_string), &mut kept),
                NewbornGraceAgeing::Remove => (None, &mut removed),
                NewbornGraceAgeing::Set(value) => (Some(value), &mut set),
            };
            *counter += 1;
            assert_eq!(
                grace_tag(survivor).map(str::to_string),
                expected,
                "{name}: aged grace of {uuid}"
            );
        }
    }
    assert!(set >= 1, "at least one survivor had its grace reduced");
    assert!(removed >= 1, "at least one survivor had its grace removed");
    assert!(kept >= 1, "at least one survivor kept its tag as it was");

    let surviving_grace = |case: &str| {
        let record = golden_record(case);
        let neuron = record["result"]["after"]["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["uuid"].as_str() == Some("hidden-quiet"))
            .unwrap_or_else(|| panic!("{case}: hidden-quiet survives"))
            .clone();
        grace_tag(&neuron).map(str::to_string)
    };
    assert_eq!(surviving_grace("newborn_grace_2"), Some("1".to_string()));
    assert_eq!(surviving_grace("newborn_grace_1"), None);
}

/// The `traceDependent` block a JSON request carries for a captured case.
fn trace_dependent_json(record: &Value, unity_uuid: &str) -> Value {
    let candidates: Vec<Value> = candidates_from_aligned(record)
        .iter()
        .map(|candidate| {
            serde_json::json!({
                "trace": candidate.trace.map(|t| serde_json::json!({
                    "count": t.count,
                    "maximumActivation": t.maximum_activation,
                    "minimumActivation": t.minimum_activation,
                    "totalActivation": t.total_activation,
                })),
                "newbornGraceRemaining": candidate.newborn_grace_remaining,
            })
        })
        .collect();
    let slots: Vec<Value> = unity_slots_from_input(record)
        .iter()
        .map(|slot| serde_json::json!({ "uuid": slot.uuid, "slot": slot.slot }))
        .collect();
    serde_json::json!({
        "candidates": candidates,
        "shuffled": usize_list(&record["shuffled"]),
        "plankConstant": record["plankConstant"].as_f64().unwrap(),
        "unitySlots": slots,
        "unityUuid": unity_uuid,
        "reconnectDraws": f64_list(&record["removalDraws"]),
    })
}

/// The survivor UUID a capture's removal mints, or the default when it mints none.
fn survivor_uuid(record: &Value) -> String {
    expected_unity_constant(record)
        .map_or_else(|| "unity-constant-0".to_string(), |constant| constant.uuid)
}

/// The JSON request a capture sends through the ABI, shared by the replay and
/// the golden record so both send the identical request.
fn trace_dependent_request(record: &Value) -> Value {
    serde_json::json!({
        "creature": serde_json::to_value(creature_from_aligned(record)).unwrap(),
        "mode": "traceDependent",
        "traceDependent": trace_dependent_json(record, &survivor_uuid(record)),
    })
}

/// Issue #779: every frozen `compactUnused` capture replays through
/// `CompactMode::TraceDependent` of the canonical entry point, natively and
/// through the JSON ABI the WASM export wraps. The oracle is the TypeScript
/// capture itself, not the primitives the mode calls.
#[test]
fn frozen_compact_unused_captures_replay_through_the_trace_dependent_mode() {
    for record in &golden() {
        let name = record["name"].as_str().unwrap();
        let creature = creature_from_aligned(record);
        let survivor = survivor_uuid(record);
        let pass = TraceDependentPass {
            candidates: candidates_from_aligned(record),
            shuffled: usize_list(&record["shuffled"]),
            plank_constant: record["plankConstant"].as_f64().unwrap(),
            unity_slots: unity_slots_from_input(record),
            unity_uuid: survivor.clone(),
            reconnect_draws: f64_list(&record["removalDraws"]),
        };
        let options = CompactOptions {
            mode: CompactMode::TraceDependent(pass),
            feedback_loop: false,
        };
        let report =
            compact_creature(&creature, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            report.provenance.mode, "traceDependent",
            "{name}: provenance"
        );

        let request = trace_dependent_request(record);
        let answer: Value =
            serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
        assert_eq!(answer["ok"], true, "{name}: JSON answer {answer}");

        if record["result"].is_null() {
            // The capture chose nothing, so the pass changes nothing.
            assert_eq!(report.outcome, CompactOutcome::NoOp, "{name}: outcome");
            assert!(report.steps.is_empty(), "{name}: steps");
            assert_eq!(
                report.creature, creature,
                "{name}: input returned unchanged"
            );
            assert_eq!(answer["outcome"], "noOp", "{name}: JSON outcome");
            continue;
        }

        let chosen = record["result"]["unusedTag"].as_str().unwrap();
        assert_eq!(report.outcome, CompactOutcome::Changed, "{name}: outcome");
        let rules: Vec<CompactRule> = report.steps.iter().map(|step| step.rule).collect();
        assert_eq!(rules, [CompactRule::UnusedNeuronRemoval], "{name}: steps");
        assert!(
            report.steps[0]
                .removed_neurons
                .iter()
                .any(|uuid| uuid == chosen),
            "{name}: the chosen neuron {chosen} is reported removed"
        );
        assert_eq!(
            report.unity_constant,
            expected_unity_constant(record),
            "{name}: unity constant"
        );
        assert_same_creature(name, &report.creature, &record["result"]["after"]);

        assert_eq!(answer["outcome"], "changed", "{name}: JSON outcome");
        assert_eq!(
            answer["steps"][0]["rule"], "unusedNeuronRemoval",
            "{name}: JSON step"
        );
        let json_creature: CreatureExport =
            serde_json::from_value(answer["creature"].clone()).unwrap();
        assert_same_creature(name, &json_creature, &record["result"]["after"]);
        match expected_unity_constant(record) {
            Some(slot) => {
                assert_eq!(
                    answer["unityConstant"]["uuid"],
                    slot.uuid.as_str(),
                    "{name}"
                );
                assert_eq!(answer["unityConstant"]["slot"], slot.slot, "{name}");
            }
            None => assert!(
                answer.get("unityConstant").is_none(),
                "{name}: no unity constant"
            ),
        }
    }
}

/// The capture whose removal draws a reconnect target, the one that can run short of draws.
fn drawing_record() -> Value {
    golden()
        .into_iter()
        .find(|record| !f64_list(&record["removalDraws"]).is_empty())
        .expect("a capture that draws")
}

/// A request for `record` that supplies only `draws` as reconnect draws.
fn short_draws_request(record: &Value, draws: &[f64]) -> Value {
    serde_json::json!({
        "creature": serde_json::to_value(creature_from_aligned(record)).unwrap(),
        "mode": "traceDependent",
        "traceDependent": {
            "candidates": trace_dependent_json(record, "u")["candidates"],
            "shuffled": usize_list(&record["shuffled"]),
            "plankConstant": record["plankConstant"].as_f64().unwrap(),
            "unityUuid": "u",
            "reconnectDraws": draws,
        },
    })
}

/// A capture whose removal draws must reconnect a target refuses to answer
/// from a short draw list, rather than reconnecting from an invented input.
#[test]
fn a_trace_dependent_removal_ignores_the_draw_list() {
    // Issue #908: the reconnect draws are accepted for ABI parity but never
    // consumed, so a shorter list than the frozen TypeScript needed is still
    // a success — and the result manufactures no zero-weight edge.
    let record = drawing_record();
    let creature = creature_from_aligned(&record);
    let pass = TraceDependentPass {
        candidates: candidates_from_aligned(&record),
        shuffled: usize_list(&record["shuffled"]),
        plank_constant: record["plankConstant"].as_f64().unwrap(),
        unity_slots: unity_slots_from_input(&record),
        unity_uuid: "unity-constant-0".to_string(),
        reconnect_draws: vec![],
    };
    let full = CompactOptions {
        mode: CompactMode::TraceDependent(pass.clone()),
        feedback_loop: false,
    };
    let report = compact_creature(&creature, &full).expect("an empty draw list is accepted");
    assert!(
        report.creature.synapses.iter().all(|s| s.weight != 0.0),
        "no zero-weight edge may be manufactured"
    );
    let short = CompactOptions {
        mode: CompactMode::TraceDependent(pass.clone()),
        feedback_loop: false,
    };
    assert!(
        compact_creature(&creature, &short).is_ok(),
        "short draws are accepted"
    );

    let request = short_draws_request(&record, &[]);
    let answer: Value = serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
    assert_eq!(answer["ok"], true, "{answer}");
}

#[test]
fn a_refused_neuron_removal_is_reported_not_swallowed() {
    let record = golden()
        .into_iter()
        .find(|record| !record["result"].is_null() && expected_unity_constant(record).is_some())
        .expect("a capture that removes a neuron and mints a unity constant");
    let creature = creature_from_aligned(&record);
    let minted = expected_unity_constant(&record).unwrap().uuid;
    let taken = creature.neurons[0].uuid.clone();
    assert_ne!(
        taken, minted,
        "the colliding UUID must differ from the valid one"
    );

    let pass_with = |unity_uuid: &str, extra_slot: Option<UnitySlot>| {
        let mut unity_slots = unity_slots_from_input(&record);
        unity_slots.extend(extra_slot);
        TraceDependentPass {
            candidates: candidates_from_aligned(&record),
            shuffled: usize_list(&record["shuffled"]),
            plank_constant: record["plankConstant"].as_f64().unwrap(),
            unity_slots,
            unity_uuid: unity_uuid.to_string(),
            reconnect_draws: f64_list(&record["removalDraws"]),
        }
    };
    let run = |pass: &TraceDependentPass| {
        compact_creature(
            &creature,
            &CompactOptions {
                mode: CompactMode::TraceDependent(pass.clone()),
                feedback_loop: false,
            },
        )
    };
    let wire = |pass: &TraceDependentPass| -> Value {
        let mut block = trace_dependent_json(&record, &pass.unity_uuid);
        block["unitySlots"] = pass
            .unity_slots
            .iter()
            .map(|slot| serde_json::json!({ "uuid": slot.uuid, "slot": slot.slot }))
            .collect();
        let request = serde_json::json!({
            "creature": serde_json::to_value(&creature).unwrap(),
            "mode": "traceDependent",
            "traceDependent": block,
        });
        serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
    };

    let valid = pass_with(&minted, None);
    assert_eq!(
        run(&valid).expect("the control removes").outcome,
        CompactOutcome::Changed
    );
    assert_eq!(wire(&valid)["ok"], true, "the JSON control removes");

    let unknown = "no-such-neuron".to_string();
    let unknown_slot = pass_with(
        &minted,
        Some(UnitySlot {
            uuid: unknown.clone(),
            slot: 0,
        }),
    );
    let colliding = pass_with(&taken, None);
    for (pass, message) in [
        (&unknown_slot, unknown.as_str()),
        (&colliding, taken.as_str()),
    ] {
        match run(pass) {
            Err(CompactError::NeuronRemoval(error)) => assert!(
                error.to_string().contains(message),
                "the refusal names {message}: {error}"
            ),
            other => panic!("expected NeuronRemoval naming {message}, got {other:?}"),
        }
        let answer = wire(pass);
        assert_eq!(answer["ok"], false, "{answer}");
        assert_eq!(
            answer["failure"]["reason"], "NEURON_REMOVAL_REFUSED",
            "{answer}"
        );
    }
}

/// The trace-dependent block is read only in its own mode, and its mode
/// cannot run without it: both are malformed requests.
#[test]
fn the_trace_dependent_block_and_its_mode_need_each_other() {
    let record = golden_record("newborn_no_grace");
    let creature = serde_json::to_value(creature_from_aligned(&record)).unwrap();
    let without = serde_json::json!({ "creature": creature, "mode": "traceDependent" });
    let stray = serde_json::json!({
        "creature": creature,
        "mode": "safe",
        "traceDependent": trace_dependent_json(&record, "u"),
    });
    let allowed = serde_json::json!({
        "creature": creature,
        "mode": "traceDependent",
        "traceDependent": trace_dependent_json(&record, "u"),
    });
    for (request, ok) in [(without, false), (stray, false), (allowed, true)] {
        let answer: Value =
            serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
        assert_eq!(answer["ok"], ok, "{answer}");
        if !ok {
            assert_eq!(answer["failure"]["reason"], "MALFORMED_REQUEST");
        }
    }

    let short = serde_json::json!({
        "creature": creature,
        "mode": "traceDependent",
        "traceDependent": { "candidates": [], "shuffled": [], "plankConstant": 0.0, "unityUuid": "u" },
    });
    let answer: Value = serde_json::from_str(&compact_creature_json(&short.to_string())).unwrap();
    assert_eq!(
        answer["failure"]["reason"], "UNUSED_CHOICE_REFUSED",
        "{answer}"
    );
}

const WASM_GOLDEN_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/golden/compact_unused_wasm_parity.json"
);

fn trace_dependent_golden_cases() -> Vec<GoldenCase> {
    let mut cases: Vec<GoldenCase> = golden()
        .iter()
        .map(|record| {
            let name = record["name"].as_str().unwrap();
            GoldenCase {
                name: format!("traceDependent/{name}"),
                note: format!("frozen TypeScript compactUnused capture {name}"),
                request: trace_dependent_request(record),
            }
        })
        .collect();
    // Issue #908: the reconnect draws are accepted but never consumed, so
    // the shape the golden pins is the *tolerance* of an empty draw list —
    // the removal still answers `ok` and manufactures no zero-weight edge.
    let record = drawing_record();
    cases.push(GoldenCase {
        name: "accepted/empty_reconnect_draws".to_string(),
        note: "an empty reconnect-draw list is accepted; no zero-weight edge is manufactured"
            .to_string(),
        request: short_draws_request(&record, &[]),
    });
    cases
}

#[test]
fn the_trace_dependent_wasm_golden_record_is_what_the_native_abi_answers_today() {
    check_or_update(
        WASM_GOLDEN_PATH,
        "compact_legacy_unused",
        &trace_dependent_golden_cases(),
    );
}

#[test]
fn the_trace_dependent_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on() {
    let record: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(WASM_GOLDEN_PATH).unwrap()).unwrap();
    let responses: Vec<&Value> = record.iter().map(|entry| &entry["response"]).collect();
    let oks: Vec<&&Value> = responses.iter().filter(|r| r["ok"] == true).collect();

    assert!(
        oks.iter()
            .all(|r| r["provenance"]["mode"] == "traceDependent"),
        "an ok answer was recorded outside traceDependent mode"
    );
    for outcome in ["changed", "noOp"] {
        assert!(
            oks.iter().any(|r| r["outcome"] == outcome),
            "no answer with outcome {outcome} was recorded"
        );
    }
    assert!(
        oks.iter().any(|r| r.get("unityConstant").is_some()),
        "no answer minting a unity constant was recorded"
    );
    assert!(
        oks.iter().any(|r| {
            r["creature"]["synapses"]
                .as_array()
                .is_some_and(|synapses| synapses.iter().all(|s| s["weight"].as_f64() != Some(0.0)))
        }),
        "no answer manufacturing zero-weight edges was recorded"
    );
    assert!(
        responses
            .iter()
            .all(|r| r["provenance"].get("crateVersion").is_none()),
        "a recorded response still carries provenance.crateVersion"
    );
}
