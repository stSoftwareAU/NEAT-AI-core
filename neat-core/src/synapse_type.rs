//! Synapse type definitions for aggregate functions.
//!
//! This module provides the synapse type enum used by IF squash function
//! to categorise inputs (Issue #1125).

/// Synapse type identifiers for aggregate functions (Issue #1125)
/// These are used by IF squash function to categorise inputs
///
/// The role is part of a synapse's identity: a creature keys its synapses by
/// `(from, to, type)` and sorts them the same way (Issue #577), so the enum is
/// hashable and totally ordered by its discriminant.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SynapseType {
    /// Standard synapse (no special type) - also used as "positive" for IF
    Standard = 0,
    /// Condition synapse for IF activation
    Condition = 1,
    /// Negative synapse for IF activation
    Negative = 2,
    /// Positive synapse for IF activation (explicit)
    Positive = 3,
}

impl SynapseType {
    /// The role this synapse plays in an `IF` neuron, as the forward pass reads
    /// it: a [`SynapseType::Standard`] synapse feeds the positive sum, so it is
    /// [`SynapseType::Positive`]; every other type is its own role.
    pub(crate) fn if_role(self) -> Self {
        match self {
            Self::Standard => Self::Positive,
            other => other,
        }
    }
}

impl From<u8> for SynapseType {
    fn from(v: u8) -> Self {
        match v {
            1 => SynapseType::Condition,
            2 => SynapseType::Negative,
            3 => SynapseType::Positive,
            _ => SynapseType::Standard,
        }
    }
}
