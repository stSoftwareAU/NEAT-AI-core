//! Squash (activation) functions for neural network neurons.
//!
//! The squash maths lives in the dependency-free `neat-compact-f32` crate so
//! other consumers can share the canonical formulas without pulling in
//! `neat-core`; this module re-exports it, keeping every existing path stable.

pub use neat_compact_f32::squash::*;

/// Squash codes a compiled network may no longer declare: 35 (`HYPOT`) and
/// 36 (`HYPOTv2`) since Issue #831, and 37 (`MEAN`) since Issue #977.
///
/// The single home of the retired set (Issue #944): the loader
/// ([`crate::network::CompiledNetwork::from_parts`]) and packed validation both
/// ask [`is_retired_squash_code`], so retiring another code is a one-line
/// change that neither can miss. A retired code is never reused.
pub const RETIRED_SQUASH_CODES: [u8; 3] = [35, 36, 37];

/// Is `code` one of the [`RETIRED_SQUASH_CODES`]?
///
/// ```
/// use neat_core::squash::is_retired_squash_code;
/// assert!(is_retired_squash_code(37));
/// assert!(!is_retired_squash_code(34));
/// ```
#[must_use]
pub fn is_retired_squash_code(code: u8) -> bool {
    RETIRED_SQUASH_CODES.contains(&code)
}

/// The aggregate squash variants as an or-pattern (Issue #446).
///
/// Re-exported from `neat-compact-f32`, which owns the single membership list
/// behind [`SquashType::is_aggregate`]; neat-core's pattern sites import this
/// same macro rather than keeping a second copy.
pub(crate) use neat_compact_f32::aggregate_squash_patterns;
