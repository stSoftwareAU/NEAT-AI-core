//! The squash names core no longer recognises, and the frozen-capture records
//! that name them (Issue #830).
//!
//! Included by path (`#[path = "common/retired_squash.rs"] mod retired_squash;`),
//! like `golden_fixture.rs`, so no target compiles a helper it does not use.

use serde_json::Value;

/// Squash names core rejects on load since Issue #830.
#[allow(dead_code)]
pub const RETIRED_SQUASH_NAMES: [&str; 2] = ["HYPOT", "HYPOTv2"];

/// Squash codes retired with HYPOT and HYPOTv2 (Issue #832): never reused,
/// refused on load since Issue #831, and decoded by `SquashType::from` to
/// `Identity` like any unassigned code, so a sweep over codes must skip them by
/// code, not by name.
#[allow(dead_code)]
pub const RETIRED_SQUASH_CODES: [u8; 2] = [35, 36];

/// The one named list of frozen-capture records that name a retired squash and
/// so are no longer replayed, as `(capture file, record names)`.
///
/// The captures under `neat-core/tests/golden/` record the frozen TypeScript
/// implementation and stay byte-identical. Core rejects `HYPOT` / `HYPOTv2` on
/// load since Issue #830 (the migration is NEAT-AI's `upgradeTwo`), so a record
/// naming either cannot be replayed through core.
#[allow(dead_code)]
pub const RETIRED_RECORDS: &[(&str, &[&str])] = &[
    (
        "compact_legacy_simplify.json",
        &["mean_hypot", "supported_HYPOT", "supported_HYPOTv2"],
    ),
    (
        "compact_legacy_metadata.json",
        &["constant_branch_HYPOT", "constant_branch_HYPOTv2"],
    ),
    ("compact_legacy_unity.json", &["unity_overflow"]),
];

/// Is `record_name` in `capture` one of the retired records?
#[allow(dead_code)]
pub fn is_retired(capture: &str, record_name: &str) -> bool {
    RETIRED_RECORDS
        .iter()
        .any(|(file, names)| *file == capture && names.contains(&record_name))
}

/// Does any `squash` key anywhere in `record` hold a retired name (exact match)?
///
/// Only a `squash` key counts: a record's own `name` such as `supported_HYPOT`
/// does not.
#[allow(dead_code)]
pub fn names_retired_squash(record: &Value) -> bool {
    match record {
        Value::Object(map) => map.iter().any(|(key, value)| {
            let direct = key == "squash"
                && value
                    .as_str()
                    .is_some_and(|name| RETIRED_SQUASH_NAMES.contains(&name));
            direct || names_retired_squash(value)
        }),
        Value::Array(items) => items.iter().any(names_retired_squash),
        _ => false,
    }
}
