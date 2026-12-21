//! Growing opaque history costs one copy per returned native creature.
use neat_core::compact_tags::CompactionTags;
use neat_core::{CreatureExport, CompactOutcome, cleanup_creature, compact_creature_variants_until, finalise_exact_zero};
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
        let (_, counts) = allocation_counter::measure(|| match mode {
            0 => vec![c.clone()],
            1 => {
                let result = finalise_exact_zero(c,&[],&mut CompactionTags::default()).unwrap();
                assert!(!result.changed);
                vec![result.creature]
            }
            2 => {
                let result = compact_creature_variants_until(c,false,0.001,&[],None,&CompactionTags::default(),||false).unwrap();
                assert_eq!(result.safe.outcome, CompactOutcome::NoOp);
                let aggressive = result.aggressive.unwrap();
                assert_eq!(aggressive.outcome, CompactOutcome::NoOp);
                vec![result.safe.creature,aggressive.creature]
            }
            _ => {
                let result = cleanup_creature(c).unwrap();
                assert!(!result.changed);
                vec![result.creature]
            }
        });
        counts
    };
    let clone_small = measure(&small,0);
    let clone_large = measure(&large,0);
    let clone_growth = clone_large.1 - clone_small.1;
    assert!(clone_growth > 0, "the history must grow");
    for (mode, returned) in [(1,1),(2,2),(3,1)] {
        let baseline = measure(&small,mode);
        let actual = measure(&large,mode);
        assert_eq!(actual.1-baseline.1, returned*clone_growth, "mode {mode}: one history copy per returned record");
    }
}
