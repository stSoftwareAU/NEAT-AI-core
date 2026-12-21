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
            let mut times = Vec::new();
            for (label, value) in [
                ("plain", serde_json::to_value(&creature).unwrap()),
                ("memetic", with_memetic.clone()),
            ] {
                let mut request = json!({"mode":mode,"creature":value});
                if omit {
                    request["omitNoOpCreature"] = json!(true);
                }
                let request = request.to_string();
                let (answer, (allocations, bytes)) =
                    allocation_counter::measure(|| compact_creature_json(&request));
                eprintln!("allocations: {allocations}; allocated bytes: {bytes}");
                let answer: Value = serde_json::from_str(&answer).unwrap();
                assert_eq!(answer["ok"], true, "{answer}");
                if mode == "variants" {
                    assert_eq!(answer["safe"]["outcome"], "noOp");
                    assert_eq!(answer["aggressive"]["outcome"], "noOp");
                } else {
                    assert_eq!(answer["outcome"], "noOp");
                }
                let mut samples = Vec::new();
                for _ in 0..7 {
                    let start = Instant::now();
                    let answer = compact_creature_json(black_box(&request));
                    black_box(&answer);
                    drop(answer);
                    samples.push(start.elapsed().as_secs_f64());
                }
                samples.sort_by(f64::total_cmp);
                times.push(samples[samples.len() / 2]);
                eprintln!(
                    "{mode} omit={omit} {label}: {:.6}s ({} request bytes)",
                    samples[samples.len() / 2],
                    request.len()
                );
            }
            eprintln!(
                "{mode} omit={omit} memetic/plain: {:.3}x",
                times[1] / times[0]
            );
        }
    }
}
