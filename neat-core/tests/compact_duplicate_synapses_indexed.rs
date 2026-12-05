//! The indexed preflight is exactly the canonical ingestion merge predicate.
use neat_core::compact_duplicate_synapses::{
    has_duplicate_synapses_indexed, merge_duplicate_synapses,
};
use serde_json::json;

#[test]
fn indexed_predicate_matches_canonical_merge_across_roles_targets_and_dangling_ids() {
    let roles = [
        None,
        Some("condition"),
        Some("negative"),
        Some("positive"),
        Some("unknown"),
    ];
    for squash in ["IF", "IDENTITY", "MAXIMUM", "unknown"] {
        for (first, a) in roles.iter().enumerate() {
            for (second, b) in roles.iter().enumerate() {
                for target in [1_u32, u32::MAX] {
                    let mut edges = vec![];
                    for role in [a, b] {
                        let mut edge = json!({"fromUUID":"missing","toUUID":format!("node-{target}"),"weight":0.5});
                        if let Some(role) = role {
                            edge["type"] = json!(role);
                        }
                        edges.push(edge);
                    }
                    let creature = serde_json::from_value(json!({"input":1,"output":1,
                        "neurons":[{"type":"output","uuid":"node-1","squash":squash,"bias":0}],
                        "synapses":edges}))
                    .unwrap();
                    let expected = merge_duplicate_synapses(&creature).unwrap().merged > 0;
                    let if_targets: &[u32] = if squash == "IF" { &[1] } else { &[] };
                    let actual = has_duplicate_synapses_indexed(
                        &[9, 9],
                        &[target, target],
                        &[first as u8, second as u8],
                        if_targets,
                    )
                    .unwrap();
                    assert_eq!(actual, expected, "{squash} {a:?} {b:?} {target}");
                }
            }
        }
    }
}

#[test]
fn preflight_handles_empty_distinct_and_interleaved_rows_and_refuses_bad_lengths() {
    assert!(!has_duplicate_synapses_indexed(&[], &[], &[], &[]).unwrap());
    assert!(!has_duplicate_synapses_indexed(&[0, 1, 0], &[1, 2, 2], &[0, 0, 0], &[]).unwrap());
    assert!(has_duplicate_synapses_indexed(&[0, 1, 0], &[2, 2, 2], &[0, 0, 3], &[]).unwrap());
    assert!(!has_duplicate_synapses_indexed(&[0, 1, 0], &[2, 2, 2], &[0, 0, 3], &[2]).unwrap());
    assert!(has_duplicate_synapses_indexed(&[0], &[], &[0], &[]).is_err());
    assert!(has_duplicate_synapses_indexed(&[0], &[1], &[], &[]).is_err());
}
