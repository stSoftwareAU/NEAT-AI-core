//! Serial runs: the hidden neurons of a [`SerialChain`].

use crate::depth::{SerialChain, Wiring};

pub(super) struct SerialRun {
    /// The run's hidden neurons, shallowest first. The output it ends at, if it
    /// ends at one, is what the run feeds, and not part of it.
    pub(super) members: Vec<usize>,
    /// The depth of the last of them.
    pub(super) end_depth: usize,
}

/// Every serial run, shallowest first.
pub(super) fn serial_runs(wiring: &Wiring) -> impl Iterator<Item = SerialRun> + '_ {
    let hidden_part = |chain: SerialChain| {
        let mut end_depth = chain.end_depth();
        let mut members = chain.members;
        // Outputs share the greatest depth, so only the last member can be one.
        if members.last().is_some_and(|&last| wiring.is_output(last)) {
            members.pop();
            end_depth -= 1;
        }
        SerialRun { members, end_depth }
    };
    wiring.serial_chains().into_iter().map(hidden_part)
}
