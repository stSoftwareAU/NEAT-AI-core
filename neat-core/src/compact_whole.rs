//! Compaction of a whole [`Creature`], its tags and history included (NEAT-AI#4491).
//!
//! No rule is here. [`crate::compact_creature_variants_until`] and
//! [`crate::finalise_exact_zero`] work on the structure and answer the tags apart;
//! this gives them both and puts what they answer back together.

use crate::compact_aggressive_prune::AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD;
use crate::compact_creature::{
    CompactError, CompactOutcome, CompactReport, compact_creature_variants_until,
};
use crate::compact_exact_zero::finalise_exact_zero;
use crate::compact_tags::{CompactTag, CompactionTags};
use crate::creature::parse_synapse_type;
use crate::creature_type::{Creature, Tags};
use crate::prune_cleanup::{CleanupError, SynapseKey};

/// The two smaller creatures that [`Creature::compact_variants`] can make.
#[derive(Debug)]
pub struct SmallerCreatures {
    /// One that computes what the original does. `None` when there is nothing to
    /// take out.
    pub safe: Option<Creature>,
    /// One that also lost its weakest connections. `None` when that takes nothing
    /// out either. An error here leaves `safe` as good as it is.
    pub aggressive: Result<Option<Creature>, CompactError>,
}

impl Creature {
    /// Make this creature smaller in both ways, with the default threshold.
    ///
    /// What is frozen stays. Tags of what goes are merged into what takes its place.
    /// Neither creature has a memetic record, since what it says of old values no
    /// longer fits.
    ///
    /// `expired` is asked between steps; once it says yes the work ends, with an
    /// error in `aggressive` alone when the safe creature was already made.
    ///
    /// # Errors
    /// The creature can't be compacted, or `expired` said yes before there was a
    /// safe creature.
    pub fn compact_variants(
        &self,
        feedback_loop: bool,
        expired: impl FnMut() -> bool,
    ) -> Result<SmallerCreatures, CompactError> {
        let structure = self.structure();
        let frozen = structure.synapses.iter().filter(|s| s.is_frozen());
        let frozen: Vec<SynapseKey> = frozen
            .map(|synapse| SynapseKey {
                from_uuid: synapse.from_uuid.clone(),
                to_uuid: synapse.to_uuid.clone(),
                role: parse_synapse_type(synapse.synapse_type.as_deref()),
            })
            .collect();
        let variants = compact_creature_variants_until(
            structure,
            feedback_loop,
            AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            &frozen,
            None,
            &self.compaction_tags(),
            expired,
        )?;
        let smaller = |report: CompactReport, tags: &CompactionTags| {
            (report.outcome == CompactOutcome::Changed).then(|| {
                let mut creature = self.clone();
                creature.clear_memetic();
                creature.replace_structure(report.creature);
                creature.add_compaction_tags(tags);
                creature
            })
        };
        let aggressive_tags = &variants.aggressive_tags;
        Ok(SmallerCreatures {
            safe: smaller(variants.safe, &variants.safe_tags),
            aggressive: variants
                .aggressive
                .map(|report| smaller(report, aggressive_tags)),
        })
    }

    /// Take out every connection of weight zero that does nothing, and each neuron
    /// that this leaves without use. Answers whether anything went.
    ///
    /// A zero that a neuron needs to be computed stays, unless `probes` names it: a
    /// connection that was only added to try something. The memetic record stays, less
    /// what it says of structure that went.
    ///
    /// # Errors
    /// What is left can't be made whole. The creature is then unchanged.
    pub fn drop_zero_weights(&mut self, probes: &[SynapseKey]) -> Result<bool, CleanupError> {
        let mut tags = self.compaction_tags();
        let finished = finalise_exact_zero(self.structure(), probes, &mut tags)?;
        if finished.changed {
            self.replace_structure(finished.creature);
            self.add_compaction_tags(&tags);
        }
        Ok(finished.changed)
    }

    /// What the neurons and synapses carry, as compaction reads it.
    fn compaction_tags(&self) -> CompactionTags {
        let listed = |tags: &Tags| -> Vec<CompactTag> {
            tags.as_slice()
                .iter()
                .filter_map(|tag| {
                    let text = |key| Some(tag.as_object()?.get(key)?.as_str()?.to_owned());
                    Some(CompactTag {
                        name: text("name")?,
                        value: text("value")?,
                    })
                })
                .collect()
        };
        let structure = self.structure();
        let neurons = structure.neurons.iter().zip(&self.neuron_extras);
        let synapses = structure.synapses.iter().zip(&self.synapse_extras);
        CompactionTags {
            neurons: neurons
                .filter(|(_, extras)| !extras.tags.is_empty())
                .map(|(neuron, extras)| (neuron.uuid.clone(), listed(&extras.tags)))
                .collect(),
            synapses: synapses
                .filter(|(_, extras)| !extras.tags.is_empty())
                .map(|(synapse, extras)| {
                    (CompactionTags::synapse_key(synapse), listed(&extras.tags))
                })
                .collect(),
            ..CompactionTags::default()
        }
    }

    /// Add what compaction moved here from structure that is gone.
    fn add_compaction_tags(&mut self, moved: &CompactionTags) {
        let add = |tags: &mut Tags, moved: Option<&Vec<CompactTag>>| {
            for tag in moved.into_iter().flatten() {
                tags.add(&tag.name, &tag.value);
            }
        };
        for (neuron, extras) in self.structure.neurons.iter().zip(&mut self.neuron_extras) {
            add(&mut extras.tags, moved.neurons.get(&neuron.uuid));
        }
        for (synapse, extras) in self.structure.synapses.iter().zip(&mut self.synapse_extras) {
            let key = CompactionTags::synapse_key(synapse);
            add(&mut extras.tags, moved.synapses.get(&key));
        }
    }
}
