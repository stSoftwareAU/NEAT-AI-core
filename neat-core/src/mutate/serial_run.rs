//! Serial runs: hidden neurons in single file, with no route around them.
//!
//! A neuron's depth is its longest path from an input. Where a depth holds one
//! neuron, and it feeds the only one at the next depth, a zero gradient there
//! reaches nothing before it (NEAT-AI#3972).

use super::graph::Graph;

/// A maximal run of at least two depths that hold one neuron each, every one
/// feeding the next.
pub(super) struct SerialRun {
    /// The run's hidden neurons, shallowest first. The output it ends at, if it
    /// ends at one, is what the run feeds, and not part of it.
    pub(super) members: Vec<usize>,
    /// The depth of the last of them.
    pub(super) end_depth: usize,
}

/// Every serial run, shallowest first.
pub(super) fn serial_runs(graph: &Graph<'_>) -> Vec<SerialRun> {
    let depths = depths(graph);
    let deepest = depths.iter().copied().max().unwrap_or(0);
    let mut occupants = vec![Vec::new(); deepest + 1];
    for (index, &depth) in depths.iter().enumerate() {
        occupants[depth].push(index);
    }
    // Depth 0 is the inputs and constants, which nothing feeds.
    let alone = |depth: usize| match occupants[depth][..] {
        [index] if depth > 0 => Some(index),
        _ => None,
    };

    let mut runs = Vec::new();
    let mut members: Vec<usize> = Vec::new();
    for depth in 1..=deepest + 1 {
        let here = if depth > deepest { None } else { alone(depth) };
        let follows = matches!((members.last(), here), (Some(&last), Some(here)) if graph.connects(last, here));
        if !follows {
            let run = std::mem::take(&mut members);
            if run.len() > 1 {
                runs.push(hidden_part(graph, run, depth - 1));
            }
        }
        members.extend(here);
    }
    runs
}

fn hidden_part(graph: &Graph<'_>, mut members: Vec<usize>, mut end_depth: usize) -> SerialRun {
    // Outputs share the greatest depth, so only the last member can be one.
    if members.last().is_some_and(|&last| graph.is_output(last)) {
        members.pop();
        end_depth -= 1;
    }
    SerialRun { members, end_depth }
}

/// How deep each neuron is: 0 for an input or a constant, and one more than the
/// deepest hidden neuron for every output. Self-connections, and what an output
/// feeds, do not count.
pub(super) fn depths(graph: &Graph<'_>) -> Vec<usize> {
    let hidden = |index: usize| !graph.is_source_only(index) && !graph.is_output(index);
    let counts = |from: usize, to: usize| from != to && !graph.is_output(from);
    let mut waiting = vec![0_usize; graph.size];
    for &(from, to) in &graph.edges {
        waiting[to] += usize::from(counts(from, to));
    }
    let mut depths: Vec<Option<usize>> = (0..graph.size)
        .map(|index| match () {
            () if graph.is_source_only(index) => Some(0),
            () if hidden(index) && waiting[index] == 0 => Some(1),
            () => None,
        })
        .collect();

    let mut ready: Vec<usize> = (0..graph.size).filter(|&i| depths[i].is_some()).collect();
    while let Some(from) = ready.pop() {
        let next = depths[from].map(|depth| depth + 1);
        for to in graph.fed_by(from).filter(|&to| counts(from, to)) {
            depths[to] = depths[to].max(next);
            waiting[to] -= 1;
            if waiting[to] == 0 {
                ready.push(to);
            }
        }
    }

    // A neuron on a loop, that nothing outside it feeds: one more than what is
    // known of its sources.
    for index in (0..graph.size).filter(|&index| hidden(index)) {
        if depths[index].is_none() {
            let sources = graph.heard_by(index).iter().filter(|&&from| from != index);
            let deepest = sources.filter_map(|&from| depths[from]).max();
            depths[index] = Some(deepest.unwrap_or(0) + 1);
        }
    }
    let deepest = (0..graph.size).filter(|&index| hidden(index));
    let last = deepest.filter_map(|index| depths[index]).max().unwrap_or(0) + 1;
    (0..graph.size)
        .map(|index| match depths[index] {
            Some(depth) if !graph.is_output(index) => depth,
            _ => last,
        })
        .collect()
}
