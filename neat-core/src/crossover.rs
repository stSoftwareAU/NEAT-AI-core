//! Making a child of two parents (NEAT-AI#4479).
//!
//! The parents' neurons are paired by UUID, so a father should first be
//! [given his mother's names](crate::father_alignment). There are three ways to
//! cross them:
//!
//! - **Neuron by neuron.** The child has each neuron from the mother or the
//!   father, with all that the neuron hears, and of these the ones that reach an
//!   output.
//! - **Graft.** When the parents share too little, the father's hidden neurons
//!   first take the places of those of the mother's that they are most like.
//!   Then the parents are crossed as above, and each neuron of the father's gets
//!   its own name back.
//! - **Between species.** When they share less still, the child is the mother
//!   with a piece of the father planted in her, or with some of his weights
//!   blended into hers. When neither makes a child, they are grafted.
//!
//! What a parent has frozen is not lost on the way: the child has all of the
//! mother's, and any of the father's that it has is as he has it. A child that
//! breaks this is dropped, as is a copy of a parent.
//!
//! A [placeholder](is_placeholder_uuid) is not a name two parents can share, so
//! two neurons with the same one are crossed as strangers, and in a child that
//! has both the second gets a new UUID. NEAT-AI's TypeScript took them for one
//! neuron.
//!
//! ```
//! use neat_core::Creature;
//! use neat_core::crossover::BreedOptions;
//!
//! let parent = |bias: f64| {
//!     Creature::from_json(&format!(
//!         r#"{{"input":1,"output":1,"neurons":[
//!             {{"type":"hidden","uuid":"h","bias":{bias},"squash":"TANH"}},
//!             {{"type":"output","uuid":"output-0","bias":{bias},"squash":"TANH"}}],
//!             "synapses":[{{"fromUUID":"input-0","toUUID":"h","weight":1}},
//!             {{"fromUUID":"h","toUUID":"output-0","weight":1}}]}}"#
//!     ))
//! };
//! let (mother, father) = (parent(1.0)?, parent(2.0)?);
//! let mut draws = [0.9, 0.1, 0.0].into_iter();
//! let child = mother
//!     .breed(
//!         &father,
//!         &BreedOptions::default(),
//!         &mut || draws.next().unwrap(),
//!         &mut || unreachable!("no neuron is new"),
//!     )?
//!     .unwrap();
//! let biases: Vec<f64> = child.structure().neurons.iter().map(|n| n.bias).collect();
//! assert_eq!(biases, [2.0, 1.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fmt;

use serde::Deserialize;

use crate::creature_type::Creature;
use crate::creature_validate::{ValidateOptions, ValidationFailure};
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::mutate::{MutationError, draw};
use crate::prune_cleanup::CleanupError;
use parent::Parent;

#[cfg(doc)]
use crate::creature_load::is_placeholder_uuid;

mod between_species;
mod child;
mod neuron_by_neuron;
mod order;
mod pairing;
mod parent;

/// How [`Creature::breed`] crosses two parents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
pub struct BreedOptions {
    /// Parents less [alike](Creature::genetic_compatibility) than this are
    /// grafted. At 0 none are.
    pub genetic_compatibility_threshold: f64,
    /// Parents less alike than this and the threshold above are crossed as two
    /// species. At 0 none are.
    pub inter_species_crossover_threshold: f64,
    /// Whether the child is forward-only. `None`: it is when either parent is.
    pub forward_only: Option<bool>,
}

/// Why two creatures could not be crossed. Parents that merely have no child
/// this time are no error.
#[derive(Debug)]
#[non_exhaustive]
pub enum CrossoverError {
    /// The parents do not have the same number of inputs, or of outputs.
    NotOneShape,
    /// The source of UUIDs answered an empty one, or only ones that are taken.
    BadUuid(String),
    /// The random source gave a bad draw, or the child could not be made whole.
    Repair(MutationError),
    /// The child came out as no creature may be.
    Invalid(ValidationFailure),
}

impl fmt::Display for CrossoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotOneShape => {
                f.write_str("The parents do not have the same number of inputs and outputs")
            }
            Self::BadUuid(uuid) => write!(f, "A new neuron cannot have the UUID '{uuid}'"),
            Self::Repair(error) => error.fmt(f),
            Self::Invalid(failure) => failure.fmt(f),
        }
    }
}

impl std::error::Error for CrossoverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Repair(error) => Some(error),
            Self::Invalid(failure) => Some(failure),
            Self::NotOneShape | Self::BadUuid(_) => None,
        }
    }
}

impl From<MutationError> for CrossoverError {
    fn from(error: MutationError) -> Self {
        Self::Repair(error)
    }
}

/// Where the random answers come from.
struct Source<'a> {
    random: &'a mut dyn FnMut() -> f64,
    uuid: &'a mut dyn FnMut() -> String,
}

impl Source<'_> {
    fn draw(&mut self) -> Result<f64, CrossoverError> {
        Ok(draw(self.random)?)
    }

    /// One of two, with even odds.
    fn second_of_two(&mut self) -> Result<bool, CrossoverError> {
        Ok(self.draw()? >= 0.5)
    }
}

type MaybeChild = Result<Option<Creature>, CrossoverError>;

impl Creature {
    /// The child of this mother and `father`, or `None` when they have none this
    /// time. The next try may go otherwise.
    ///
    /// `random` answers a number in `[0, 1)` each time it is called, and
    /// `fresh_uuid` a UUID for a new neuron. It is asked again when the mother or
    /// the child has that one.
    ///
    /// Neurons and synapses keep their tags. The child has no tag of its own and
    /// no memetic record.
    ///
    /// # Errors
    /// See [`CrossoverError`].
    pub fn breed(
        &self,
        father: &Self,
        options: &BreedOptions,
        random: &mut dyn FnMut() -> f64,
        fresh_uuid: &mut dyn FnMut() -> String,
    ) -> MaybeChild {
        let shape = |creature: &Self| (creature.structure.input, creature.structure.output);
        if shape(self) != shape(father) {
            return Err(CrossoverError::NotOneShape);
        }
        let mut source = Source {
            random,
            uuid: fresh_uuid,
        };
        let whole =
            |child: Option<Self>, source: &mut Source<'_>| finish(child, self, father, source);
        let forward_only = options
            .forward_only
            .unwrap_or(self.structure.forward_only || father.structure.forward_only);
        let alike = self.genetic_compatibility(father);
        let graft = alike < options.genetic_compatibility_threshold;
        let [hers, mut his] = Parent::both(self, father);

        if graft && alike < options.inter_species_crossover_threshold {
            let mut ways = [between_species::plant, between_species::blend];
            if source.second_of_two()? {
                ways.reverse();
            }
            for way in ways {
                let child = way(&hers, &his, &mut source)?;
                if let Some(child) = whole(child, &mut source)? {
                    return Ok(Some(child));
                }
            }
        }
        if graft {
            his.graft_onto(&hers);
        }
        let child = neuron_by_neuron::cross(&hers, &his, forward_only, &mut source)?;
        whole(child, &mut source)
    }
}

/// Make `child` whole, unless it does not have what its parents froze.
fn finish(
    child: Option<Creature>,
    mother: &Creature,
    father: &Creature,
    source: &mut Source<'_>,
) -> MaybeChild {
    let Some(mut child) = child else {
        return Ok(None);
    };
    match child.repair(child.structure.forward_only, source.random) {
        Err(MutationError::Repair(CleanupError::FrozenTopology(_))) => return Ok(None),
        repaired => repaired?,
    };
    let keeps = |parent: &Creature, require_present| {
        let check = FrozenCheck { require_present };
        check_frozen_structure(&parent.structure, &child.structure, check).is_ok()
    };
    if !keeps(mother, true) || !keeps(father, false) {
        return Ok(None);
    }
    let options = ValidateOptions {
        forward_only: child.structure.forward_only,
        ..ValidateOptions::default()
    };
    child.validate(&options).map_err(CrossoverError::Invalid)?;
    Ok(Some(child))
}
