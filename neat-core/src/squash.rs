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

/// The aggregate squash variants as an or-pattern — the single home of the
/// membership list behind [`SquashType::is_aggregate`] (Issue #446).
///
/// Prefer `is_aggregate()`; reach for this macro only where an exhaustive
/// `match` over `SquashType` needs the set as a *pattern* (a guard arm would
/// forfeit the compiler's exhaustiveness check).
macro_rules! aggregate_squash_patterns {
    () => {
        $crate::squash::SquashType::Minimum
            | $crate::squash::SquashType::Maximum
            | $crate::squash::SquashType::If
    };
}
pub(crate) use aggregate_squash_patterns;
