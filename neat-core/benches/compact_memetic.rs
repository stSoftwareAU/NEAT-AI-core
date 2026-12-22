//! End-to-end compaction JSON cost, including parsing, serialisation and drops.
//! Run with `cargo bench -p neat-core --bench compact_memetic`.
use neat_core::{compact_creature_json, sort_synapses_canonically};
use serde_json::{Value, json};
use std::hint::black_box;
use std::time::Instant;
#[path = "../tests/common/allocation_counter.rs"]
mod allocation_counter;
#[global_allocator]
static ALLOCATOR: allocation_counter::Counter = allocation_counter::Counter;

#[allow(dead_code)]
#[path = "../tests/common/if_heavy_scale.rs"]
mod if_heavy_scale;

fn main() {
    let spec = if_heavy_scale::IfHeavySpec {
        inputs: 200,
        hidden: 5_784,
        ifs: 7_490,
        outputs: 10,
        extra_arms: 26_184,
        broken_stride: 0,
        decided_stride: 0,
        seed: 0x1065,
    };
    let mut creature = if_heavy_scale::build(&spec);
    sort_synapses_canonically(&mut creature);
    assert_eq!(creature.neurons.len(), 13_284);
    assert_eq!(creature.synapses.len(), 79_280);
    let mut with_memetic = serde_json::to_value(&creature).unwrap();
    let weights: Vec<Value> = creature
        .synapses
        .iter()
        .map(|s| {
            json!({
                "fromUUID":s.from_uuid,"toUUID":s.to_uuid,"weight":s.weight
            })
        })
        .collect();
    let snapshot = json!({"generation":2,"biases":{},"weights":weights});
    with_memetic["memetic"] = json!({"generation":3,"biases":{},"weights":weights,
        "ancestry":[snapshot.clone(),snapshot.clone(),snapshot]});
    let legacy_only = std::env::args().any(|arg| arg == "--legacy-only");
    for omit in [false, true]
        .into_iter()
        .filter(|omit| !legacy_only || !omit)
    {
        for mode in ["exactZero", "variants"] {
            let requests = [
                serde_json::to_value(&creature).unwrap(),
                with_memetic.clone(),
            ]
            .map(|value| {
                let mut request = json!({"mode":mode,"creature":value});
                if omit {
                    request["omitNoOpCreature"] = json!(true);
                }
                request.to_string()
            });
            for (index, request) in requests.iter().enumerate() {
                let (answer, (allocations, bytes)) =
                    allocation_counter::measure(|| compact_creature_json(request));
                eprintln!(
                    "{mode} omit={omit} {} allocations: {allocations}; allocated bytes: {bytes}",
                    ["plain", "memetic"][index]
                );
                let answer: Value = serde_json::from_str(&answer).unwrap();
                assert_eq!(answer["ok"], true, "{answer}");
                if mode == "variants" {
                    assert_eq!(answer["safe"]["outcome"], "noOp");
                    assert_eq!(answer["aggressive"]["outcome"], "noOp");
                } else {
                    assert_eq!(answer["outcome"], "noOp");
                }
            }
            let mut samples = [Vec::new(), Vec::new()];
            let mut ratios = Vec::new();
            // Pair adjacent samples and alternate their order to reduce host-load drift.
            for round in 0..7 {
                for index in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let start = Instant::now();
                    let answer = compact_creature_json(black_box(&requests[index]));
                    black_box(&answer);
                    drop(answer);
                    samples[index].push(start.elapsed().as_secs_f64());
                }
                ratios.push(samples[1][round] / samples[0][round]);
            }
            for (index, samples) in samples.iter_mut().enumerate() {
                samples.sort_by(f64::total_cmp);
                eprintln!(
                    "{mode} omit={omit} {}: {:.6}s ({} request bytes)",
                    ["plain", "memetic"][index],
                    samples[samples.len() / 2],
                    requests[index].len()
                );
            }
            ratios.sort_by(f64::total_cmp);
            eprintln!(
                "{mode} omit={omit} median paired memetic/plain: {:.3}x",
                ratios[ratios.len() / 2]
            );
        }
    }
}
