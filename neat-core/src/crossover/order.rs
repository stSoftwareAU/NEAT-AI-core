//! The order of a child's neurons.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use super::neuron_by_neuron::Chosen;
use super::parent::Parent;

/// The numbers of a child's hidden and constant neurons in the order it lists
/// them, or `None` when they feed each other in a ring.
///
/// Constants come first. Each neuron comes after those that it hears, and
/// otherwise where the larger parent has it, or the smaller where the larger
/// does not have it.
pub(super) fn order(
    [mother, father]: [&Parent<'_>; 2],
    chosen: &Chosen<'_>,
    mut listed: Vec<usize>,
) -> Option<Vec<usize>> {
    let parents = if mother.size() < father.size() {
        [father, mother]
    } else {
        [mother, father]
    };
    let place = |number: usize| {
        let mut places = parents.iter().enumerate();
        places
            .find_map(|(second, parent)| Some((parent.place(number)?, second)))
            .expect("a parent has every neuron of the child")
    };
    let constant = |number: usize| chosen.neuron(number).neuron_type == "constant";
    listed.sort_by_cached_key(|&number| (!constant(number), place(number)));

    let row: HashMap<usize, usize> = listed.iter().copied().zip(0..).collect();
    let mut feeds = vec![Vec::new(); listed.len()];
    let mut waiting = vec![0_usize; listed.len()];
    for (to, &number) in listed.iter().enumerate() {
        let mut sources: Vec<usize> = chosen
            .sources(number)
            .filter_map(|from| row.get(&from).copied())
            .collect();
        sources.sort_unstable();
        sources.dedup();
        waiting[to] = sources.len();
        for from in sources {
            feeds[from].push(to);
        }
    }

    // Two neurons can have one place, one in each parent. The first to be ready
    // goes first.
    let mut turns = 0..;
    let mut ready = BinaryHeap::new();
    let mut now_ready = |row: usize, ready: &mut BinaryHeap<_>| {
        ready.push(Reverse((place(listed[row]).0, turns.next(), row)));
    };
    for (row, _) in waiting.iter().enumerate().filter(|(_, count)| **count == 0) {
        now_ready(row, &mut ready);
    }
    let mut ordered = Vec::with_capacity(listed.len());
    while let Some(Reverse((_, _, from))) = ready.pop() {
        ordered.push(listed[from]);
        for &to in &feeds[from] {
            waiting[to] -= 1;
            if waiting[to] == 0 {
                now_ready(to, &mut ready);
            }
        }
    }
    if ordered.len() < listed.len() {
        return None;
    }
    ordered.sort_by_key(|&number| !constant(number));
    Some(ordered)
}
