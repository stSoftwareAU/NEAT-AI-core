//! Removal-only lookup state for constant folding. The canonical CSR builder
//! owns adjacency order; stable original edge IDs survive export row compaction.
use std::collections::HashMap;

use crate::creature::{CreatureExport, canonical_input_index};
use crate::topology_invariants::ConnectionIndex;

const REMOVED: usize = usize::MAX;
const INPUT: u32 = u32::MAX;

pub(crate) enum EdgeRows<'a> {
    Current(std::slice::Iter<'a, usize>),
    Stable {
        edges: std::slice::Iter<'a, u32>,
        rows: &'a [usize],
    },
}
impl Iterator for EdgeRows<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Current(rows) => rows.next().copied(),
            Self::Stable { edges, rows } => {
                for &edge in edges {
                    let row = rows[edge as usize];
                    if row != REMOVED {
                        return Some(row);
                    }
                }
                None
            }
        }
    }
}

pub(crate) struct FoldIndex {
    pub(crate) positions: HashMap<String, usize>,
    inward: ConnectionIndex,
    outward: ConnectionIndex,
    from: Vec<u32>,
    to: Vec<u32>,
    current_edges: Vec<usize>,
    current_rows: Vec<usize>,
    current_nodes: Vec<usize>,
    inward_counts: Vec<usize>,
    read_late_counts: Vec<usize>,
}
impl FoldIndex {
    /// Called only after a successful full compilation. Ambiguous UUIDs still
    /// use the original lookup path: the public compiler accepts some aliases.
    pub(crate) fn new(creature: &CreatureExport) -> Option<Self> {
        let count = creature.neurons.len();
        if count >= INPUT as usize || creature.synapses.len() > u32::MAX as usize {
            return None;
        }
        let mut positions = HashMap::with_capacity(count);
        for (id, neuron) in creature.neurons.iter().enumerate() {
            if neuron.uuid.starts_with("input-")
                || positions.insert(neuron.uuid.clone(), id).is_some()
            {
                return None;
            }
        }
        let mut from = Vec::with_capacity(creature.synapses.len());
        let mut to = Vec::with_capacity(creature.synapses.len());
        let mut read_late_counts = vec![0; count];
        for edge in &creature.synapses {
            let source = match positions.get(&edge.from_uuid) {
                Some(&id) => id as u32,
                None if canonical_input_index(&edge.from_uuid)
                    .is_some_and(|id| id < creature.input) =>
                {
                    INPUT
                }
                None => return None,
            };
            let target = *positions.get(&edge.to_uuid)? as u32;
            if source != INPUT && source >= target {
                read_late_counts[source as usize] += 1;
            }
            from.push(source);
            to.push(target);
        }
        let inward = ConnectionIndex::build(&from, &to, count);
        let outward = ConnectionIndex::build(&to, &from, count);
        let inward_counts = (0..count).map(|id| inward.inward_count(id)).collect();
        let rows: Vec<_> = (0..creature.synapses.len()).collect();
        Some(Self {
            positions,
            inward,
            outward,
            from,
            to,
            current_edges: rows.clone(),
            current_rows: rows,
            current_nodes: (0..count).collect(),
            inward_counts,
            read_late_counts,
        })
    }
    pub(crate) fn node_count(&self) -> usize {
        self.inward_counts.len()
    }
    pub(crate) fn nodes(&self) -> &[usize] {
        &self.current_nodes
    }
    pub(crate) fn endpoints(&self, row: usize) -> (usize, usize) {
        let edge = self.current_edges[row];
        (self.from[edge] as usize, self.to[edge] as usize)
    }
    pub(crate) fn inward_id(&self, id: usize) -> EdgeRows<'_> {
        EdgeRows::Stable {
            edges: self.inward.inward_synapses(id).iter(),
            rows: &self.current_rows,
        }
    }
    pub(crate) fn inward(&self, uuid: &str) -> EdgeRows<'_> {
        self.positions
            .get(uuid)
            .map_or(EdgeRows::Current([].iter()), |&id| self.inward_id(id))
    }
    pub(crate) fn outward(&self, uuid: &str) -> EdgeRows<'_> {
        self.positions
            .get(uuid)
            .map_or(EdgeRows::Current([].iter()), |&id| EdgeRows::Stable {
                edges: self.outward.inward_synapses(id).iter(),
                rows: &self.current_rows,
            })
    }
    pub(crate) fn inward_count(&self, uuid: &str) -> usize {
        self.positions
            .get(uuid)
            .map_or(0, |&id| self.inward_counts[id])
    }
    pub(crate) fn read_late(&self, uuid: &str) -> bool {
        self.positions
            .get(uuid)
            .is_some_and(|&id| self.read_late_counts[id] > 0)
    }
    /// Sorted, unique current row indices, identical to the export's removal.
    pub(crate) fn remove_rows(&mut self, removed: &[usize]) {
        if removed.is_empty() {
            return;
        }
        let mut removals = removed.iter().copied().peekable();
        let mut old_row = 0;
        let mut new_row = 0;
        self.current_edges.retain(|&edge| {
            let remove = removals.peek() == Some(&old_row);
            old_row += 1;
            if remove {
                removals.next();
                self.current_rows[edge] = REMOVED;
                let (source, target) = (self.from[edge], self.to[edge]);
                self.inward_counts[target as usize] -= 1;
                if source != INPUT && source >= target {
                    self.read_late_counts[source as usize] -= 1;
                }
            } else {
                self.current_rows[edge] = new_row;
                new_row += 1;
            }
            !remove
        });
        debug_assert!(removals.next().is_none());
    }
    pub(crate) fn incident_rows(&self, uuid: &str) -> Vec<usize> {
        let mut rows: Vec<_> = self.inward(uuid).chain(self.outward(uuid)).collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }
    pub(crate) fn remove_neuron(&mut self, uuid: &str) {
        let id = self.positions[uuid];
        self.current_nodes.retain(|&node| node != id);
    }
}

/// In-place export row removal in declaration order, shared by both lookup paths.
pub(crate) fn retain_rows<T>(rows: &mut Vec<T>, removed: &[usize]) {
    if removed.is_empty() {
        return;
    }
    let mut removals = removed.iter().copied().peekable();
    let mut index = 0;
    rows.retain(|_| {
        let remove = removals.peek() == Some(&index);
        if remove {
            removals.next();
        }
        index += 1;
        !remove
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn assert_rows(index: &FoldIndex, creature: &CreatureExport) {
        for neuron in &creature.neurons {
            let inward: Vec<_> = creature
                .synapses
                .iter()
                .enumerate()
                .filter_map(|(row, edge)| (edge.to_uuid == neuron.uuid).then_some(row))
                .collect();
            let outward: Vec<_> = creature
                .synapses
                .iter()
                .enumerate()
                .filter_map(|(row, edge)| (edge.from_uuid == neuron.uuid).then_some(row))
                .collect();
            assert_eq!(index.inward(&neuron.uuid).collect::<Vec<_>>(), inward);
            assert_eq!(index.outward(&neuron.uuid).collect::<Vec<_>>(), outward);
            assert_eq!(index.inward_count(&neuron.uuid), inward.len());
            let late = outward.iter().any(|&row| {
                let edge = &creature.synapses[row];
                match (
                    index.positions.get(&edge.from_uuid),
                    index.positions.get(&edge.to_uuid),
                ) {
                    (Some(from), Some(to)) => from >= to,
                    _ => true,
                }
            });
            assert_eq!(index.read_late(&neuron.uuid), late);
        }
        for (row, edge) in creature.synapses.iter().enumerate() {
            let (from, to) = index.endpoints(row);
            assert_eq!(
                index
                    .positions
                    .get(&edge.from_uuid)
                    .copied()
                    .unwrap_or(INPUT as usize),
                from
            );
            assert_eq!(index.positions[&edge.to_uuid], to);
        }
        assert_eq!(index.nodes().len(), creature.neurons.len());
    }
    #[test]
    fn stable_rows_follow_interleaved_removals_and_neuron_gaps() {
        let mut creature: CreatureExport =
            serde_json::from_value(serde_json::json!({"input":1,"output":1,
          "neurons":[{"uuid":"a","type":"hidden","bias":0.0,"squash":"IDENTITY"},
           {"uuid":"b","type":"hidden","bias":0.0,"squash":"IDENTITY"},
           {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"input-0","toUUID":"a","weight":1.0},
           {"fromUUID":"a","toUUID":"b","weight":2.0,"type":"positive"},
           {"fromUUID":"b","toUUID":"a","weight":3.0},
           {"fromUUID":"a","toUUID":"b","weight":4.0,"type":"negative"},
           {"fromUUID":"b","toUUID":"b","weight":5.0},
           {"fromUUID":"b","toUUID":"output-0","weight":6.0},
           {"fromUUID":"input-0","toUUID":"output-0","weight":7.0}]}))
            .unwrap();
        let mut index = FoldIndex::new(&creature).unwrap();
        assert_rows(&index, &creature);
        for rows in [&[0, 3][..], &[1][..], &[][..]] {
            index.remove_rows(rows);
            retain_rows(&mut creature.synapses, rows);
            assert_rows(&index, &creature);
        }
        let rows = index.incident_rows("b");
        index.remove_rows(&rows);
        retain_rows(&mut creature.synapses, &rows);
        index.remove_neuron("b");
        creature.neurons.retain(|n| n.uuid != "b");
        assert_rows(&index, &creature);
        assert_eq!(index.nodes(), &[0, 2]);
    }
}
