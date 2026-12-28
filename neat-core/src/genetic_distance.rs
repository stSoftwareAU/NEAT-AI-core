//! How alike two parents are (NEAT-AI#4477).
//!
//! Two parents have a hidden neuron in common when it has the same UUID in
//! both: it came from the same ancestor. NEAT-AI reads the answer to choose a
//! father, to call a pair two species, and to choose how to cross them.
//!
//! ```
//! use neat_core::genetic_distance::genetic_compatibility;
//!
//! assert_eq!(genetic_compatibility(["a", "b"], ["b", "c", "d"]), 0.5);
//! ```

use std::borrow::Cow;
use std::collections::HashSet;

use serde::Deserialize;

use crate::creature_load::is_placeholder_uuid;
use crate::creature_type::Creature;

/// The share of the smaller parent's hidden neurons that the other one has too,
/// from 0 to 1. A parent with no hidden neuron is compatible with any other.
///
/// Which parent comes first makes no difference, and a UUID given twice counts
/// once. A [placeholder](is_placeholder_uuid) matches nothing: two files that
/// have nothing to do with each other can both hold it. NEAT-AI's TypeScript
/// took it as shared.
#[must_use]
pub fn genetic_compatibility<'a>(
    mother: impl IntoIterator<Item = &'a str>,
    father: impl IntoIterator<Item = &'a str>,
) -> f64 {
    let mother: HashSet<&str> = mother.into_iter().collect();
    let father: HashSet<&str> = father.into_iter().collect();
    let smaller = mother.len().min(father.len());
    if smaller == 0 {
        return 1.0;
    }
    let shared = mother
        .intersection(&father)
        .filter(|uuid| !is_placeholder_uuid(uuid))
        .count();
    shared as f64 / smaller as f64
}

/// [`genetic_compatibility`] of two JSON arrays of hidden neurons' UUIDs.
///
/// # Errors
/// Which parent is not an array of strings, and where.
pub fn genetic_compatibility_json(mother: &str, father: &str) -> Result<f64, String> {
    let (mother, father) = (read("mother", mother)?, read("father", father)?);
    Ok(genetic_compatibility(
        mother.iter().map(|uuid| &*uuid.0),
        father.iter().map(|uuid| &*uuid.0),
    ))
}

/// A UUID, copied out of the JSON only when it has an escape in it.
#[derive(Deserialize)]
struct Uuid<'a>(#[serde(borrow)] Cow<'a, str>);

fn read<'a>(parent: &str, json: &'a str) -> Result<Vec<Uuid<'a>>, String> {
    serde_json::from_str(json).map_err(|error| format!("the {parent}'s hidden neurons: {error}"))
}

impl Creature {
    /// How alike this creature and `other` are, as [`genetic_compatibility`]
    /// measures it.
    #[must_use]
    pub fn genetic_compatibility(&self, other: &Self) -> f64 {
        genetic_compatibility(self.hidden_uuids(), other.hidden_uuids())
    }

    fn hidden_uuids(&self) -> impl Iterator<Item = &str> {
        let neurons = self.structure().neurons.iter();
        neurons
            .filter(|neuron| neuron.neuron_type == "hidden")
            .map(|neuron| neuron.uuid.as_str())
    }
}
