//! Growing opaque history costs one copy per returned native creature.
use neat_core::compact_tags::CompactionTags;
use neat_core::{
    CompactOutcome, CreatureExport, cleanup_creature, compact_creature_json,
    compact_creature_variants_until, finalise_exact_zero,
};
use serde_json::json;
#[path = "common/allocation_counter.rs"]
mod allocation_counter;
#[global_allocator]
static ALLOCATOR: allocation_counter::Counter = allocation_counter::Counter;

fn fixture(rows: usize) -> CreatureExport {
    serde_json::from_value(json!({"input":1,"output":1,"forwardOnly":true,
        "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1.0}],
        "memetic":{"biases":{},"weights":[{"fromUUID":"input-0","toUUID":"output-0","weight":0.25}],
            "ancestry":[{"weights":(0..rows).map(|i| json!({"fromUUID":format!("old-{i}"),"toUUID":"gone","weight":0.5})).collect::<Vec<_>>()}]}
    })).unwrap()
}
#[test]
fn opaque_history_is_allocated_only_for_the_returned_native_records() {
    let small = fixture(64);
    let large = fixture(256);
    let measure = |c: &CreatureExport, mode| {
        let (results, counts) = allocation_counter::measure(|| match mode {
            0 => vec![c.clone()],
            1 => {
                let result = finalise_exact_zero(c, &[], &mut CompactionTags::default()).unwrap();
                assert!(!result.changed);
                vec![result.creature]
            }
            2 => {
                let result = compact_creature_variants_until(
                    c,
                    false,
                    0.001,
                    &[],
                    None,
                    &CompactionTags::default(),
                    || false,
                )
                .unwrap();
                assert_eq!(result.safe.outcome, CompactOutcome::NoOp);
                let aggressive = result.aggressive.unwrap();
                assert_eq!(aggressive.outcome, CompactOutcome::NoOp);
                vec![result.safe.creature, aggressive.creature]
            }
            _ => {
                let result = cleanup_creature(c).unwrap();
                assert!(!result.changed);
                vec![result.creature]
            }
        });
        for result in results {
            assert_eq!(result, *c);
        }
        counts
    };
    let clone_small = measure(&small, 0);
    let clone_large = measure(&large, 0);
    let clone_growth = clone_large.1 - clone_small.1;
    assert!(clone_growth > 0, "the history must grow");
    for (mode, returned) in [(1, 1), (2, 2), (3, 1)] {
        let baseline = measure(&small, mode);
        let actual = measure(&large, mode);
        assert!(
            actual.1 - baseline.1 <= returned * clone_growth,
            "mode {mode}: history growth {} exceeds the returned-record budget {}",
            actual.1 - baseline.1,
            returned * clone_growth,
        );
    }
}

#[test]
fn omitted_json_responses_allocate_no_value_tree_for_growing_ancestry() {
    for mode in ["exactZero", "variants"] {
        let request = |rows| {
            json!({"creature":fixture(rows),"mode":mode,"omitNoOpCreature":true}).to_string()
        };
        let small = request(64);
        let large = request(256);
        let (small_answer, small_counts) =
            allocation_counter::measure(|| compact_creature_json(&small));
        let (large_answer, large_counts) =
            allocation_counter::measure(|| compact_creature_json(&large));
        assert_eq!(large_answer, small_answer);
        let answer: serde_json::Value = serde_json::from_str(&large_answer).unwrap();
        let reports = if mode == "variants" {
            vec![&answer["safe"], &answer["aggressive"]]
        } else {
            vec![&answer]
        };
        for report in reports {
            assert_eq!(report["outcome"], "noOp");
            assert!(report.get("creature").is_none());
        }
        assert_eq!(
            large_counts, small_counts,
            "history length must not allocate a value tree: {mode}"
        );
    }
}

#[test]
fn exact_zero_copies_current_weight_rows_only_into_its_returned_record() {
    let fixture = |rows| {
        let mut creature = fixture(0);
        let weights = creature.memetic.as_mut().unwrap().weights.rows().unwrap();
        let row = weights[0].clone();
        creature.memetic.as_mut().unwrap().weights =
            neat_core::MemeticWeights::Rows(vec![row; rows]);
        creature
    };
    let small = fixture(64);
    let large = fixture(256);
    let clone_bytes =
        |creature: &CreatureExport| allocation_counter::measure(|| creature.clone()).1.1;
    let returned_record_growth = clone_bytes(&large) - clone_bytes(&small);
    assert!(returned_record_growth > 0, "current rows must grow");
    let finalise_bytes = |creature: &CreatureExport| {
        let (result, counts) = allocation_counter::measure(|| {
            finalise_exact_zero(creature, &[], &mut CompactionTags::default()).unwrap()
        });
        assert!(!result.changed);
        assert_eq!(result.creature, *creature);
        counts.1
    };
    let actual_growth = finalise_bytes(&large) - finalise_bytes(&small);
    assert!(
        actual_growth <= returned_record_growth,
        "current rows grew by {actual_growth} bytes for a {returned_record_growth}-byte returned-record budget"
    );
}

#[test]
fn pruning_full_live_weight_rows_uses_memory_bounded_by_listed_neurons() {
    let measure = |edges| {
        let synapses: Vec<_> = (0..edges)
            .map(|index| json!({"fromUUID":format!("input-{index}"),"toUUID":"output-0","weight":0.25}))
            .collect();
        let mut creature: CreatureExport = serde_json::from_value(json!({
            "input":edges,"output":1,"forwardOnly":true,
            "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
            "synapses":synapses,
            "memetic":{"biases":{},"weights":synapses}
        }))
        .unwrap();
        let expected = creature.memetic.clone();
        let (_, counts) = allocation_counter::measure(|| creature.prune_memetic());
        assert_eq!(creature.memetic, expected);
        counts
    };
    assert_eq!(
        measure(256),
        measure(64),
        "complete live rows need no memory growing with their synapse count"
    );
}

#[test]
fn validation_of_full_live_rows_adds_no_memory_growing_with_synapse_count() {
    let overhead = |edges| {
        let synapses: Vec<_> = (0..edges)
            .map(|index| json!({"fromUUID":format!("input-{index}"),"toUUID":"output-0","weight":0.25}))
            .collect();
        let creature: CreatureExport = serde_json::from_value(json!({
            "input":256,"output":1,"forwardOnly":true,
            "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
            "synapses":synapses,
            "memetic":{"biases":{},"weights":synapses}
        }))
        .unwrap();
        let mut plain = creature.clone();
        plain.memetic = None;
        let validate = |creature| {
            allocation_counter::measure(|| {
                neat_core::creature_validate(creature, &neat_core::ValidateOptions::default())
                    .unwrap()
            })
        };
        let (plain_stats, plain_counts) = validate(&plain);
        let (memetic_stats, memetic_counts) = validate(&creature);
        assert_eq!(memetic_stats, plain_stats);
        assert_eq!(
            memetic_counts, plain_counts,
            "full live wire rows require no extra validation allocation"
        );
        memetic_counts.1 - plain_counts.1
    };
    assert_eq!(
        overhead(256),
        overhead(64),
        "matching live rows must not add a second edge-sized allocation"
    );
}
