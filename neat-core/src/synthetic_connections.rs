//! Zero-weight connections for a trainer to try, and which of them it left
//! untrained (NEAT-AI#4488).
//!
//! Evolution may never have connected two neighbouring depths fully. Before
//! training, each neuron can be given the connections it lacks from the depth
//! before it, at weight 0, so that the creature still answers the same. After it,
//! the ones still at about 0 go again and the rest stay.
//!
//! [`synthetic_connections_json`] is the same choice across the WASM boundary:
//!
//! ```json
//! { "creature": { "input": 1 }, "maxPerTarget": 50 }
//! { "ok": true, "connections": [[0, 3], [1, 3]], "skipped": 0 }
//! { "ok": false, "failure": { "class": "AssertionError", "reason": "", "message": "…",
//!     "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```
//!
//! `creature` is what [`Creature`] reads, and `maxPerTarget` may be absent, for
//! [`DEFAULT_MAX_PER_TARGET`]. A creature that cannot be read fails as in
//! [`crate::creature_round_trip_json()`].

use serde::{Deserialize, Serialize};

use crate::creature::{NeuronExport, parse_squash_name};
use crate::creature_load::{CreatureLoadError, LoadOptions};
use crate::creature_round_trip_json::failure;
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::depth::{Edge, Wiring, by_depth};
use crate::js_json::JsonValue;

/// How many connections each neuron is given at most, unless the caller says.
pub const DEFAULT_MAX_PER_TARGET: usize = 50;

/// How far from 0 a weight has to be to count as trained, unless the caller says.
/// It is the trainer's plank constant.
pub const UNTRAINED_THRESHOLD: f64 = 1e-7;

/// The connections [`synthetic_connections`] chose.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyntheticConnections {
    /// By index, inputs first: the shallowest targets first, each with its
    /// sources in order.
    pub edges: Vec<Edge>,
    /// How many more there were than `max_per_target` let in.
    pub skipped: usize,
}

/// The connections `creature` lacks between each depth and the next.
///
/// Not into a frozen neuron, nor into an `IF`, `MINIMUM` or `MAXIMUM`, nor one a
/// forward-only creature forbids: it goes by the order of its neurons, which
/// need not be the order of their depths. A neuron that lacks more than
/// `max_per_target` is given that many, spread evenly over them; 0 is no limit.
#[must_use]
pub fn synthetic_connections(creature: &Creature, max_per_target: usize) -> SyntheticConnections {
    let structure = creature.structure();
    let wiring = Wiring::from(creature);
    let mut chosen = SyntheticConnections::default();
    for depths in by_depth(&wiring.depths()).windows(2) {
        let targets = depths[1].iter().filter(|&&to| {
            let neuron = to
                .checked_sub(structure.input)
                .map(|i| &structure.neurons[i]);
            neuron.is_some_and(takes_any_source)
        });
        for &to in targets {
            let lacking = depths[0].iter().filter(|&&from| {
                let allowed = !structure.forward_only || from < to;
                allowed && !wiring.connects(from, to)
            });
            let lacking: Vec<Edge> = lacking.map(|&from| (from, to)).collect();
            if max_per_target == 0 || lacking.len() <= max_per_target {
                chosen.edges.extend(lacking);
                continue;
            }
            // The same floating-point steps as NEAT-AI has always taken.
            let step = lacking.len() as f64 / max_per_target as f64;
            let spread = (0..max_per_target).map(|n| lacking[(n as f64 * step) as usize]);
            chosen.edges.extend(spread);
            chosen.skipped += lacking.len() - max_per_target;
        }
    }
    chosen
}

/// Whether a neuron that is not an input or a constant can be trained on any
/// source it is given.
fn takes_any_source(neuron: &NeuronExport) -> bool {
    let squash = neuron.squash.as_deref().map(parse_squash_name);
    !neuron.is_frozen()
        && !squash.is_some_and(|squash| squash.is_ok_and(|squash| squash.is_aggregate()))
}

/// Which synthetic connections training left within `threshold` of 0, as indices
/// into `weights`, the weight of each. A `NaN` is untrained.
#[must_use]
pub fn untrained_connections(weights: &[f64], threshold: f64) -> Vec<usize> {
    let trained = |index: &usize| weights[*index].abs() > threshold;
    (0..weights.len()).filter(|index| !trained(index)).collect()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Request {
    creature: JsonValue,
    #[serde(default = "default_max_per_target")]
    max_per_target: usize,
}

const fn default_max_per_target() -> usize {
    DEFAULT_MAX_PER_TARGET
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    Chosen {
        ok: bool,
        connections: Vec<Edge>,
        skipped: usize,
    },
    Failed {
        ok: bool,
        failure: ValidationFailureJson,
    },
}

/// [`synthetic_connections`], as the module says it. This never panics.
#[must_use]
pub fn synthetic_connections_json(request: &str) -> String {
    let response = match choose(request) {
        Ok(SyntheticConnections { edges, skipped }) => Response::Chosen {
            ok: true,
            connections: edges,
            skipped,
        },
        Err(error) => Response::Failed {
            ok: false,
            failure: failure(error),
        },
    };
    serde_json::to_string(&response).expect("a response holds nothing JSON cannot")
}

fn choose(request: &str) -> Result<SyntheticConnections, CreatureLoadError> {
    let malformed = |error: serde_json::Error| CreatureLoadError::Malformed(error.to_string());
    let request: Request = serde_json::from_str(request).map_err(malformed)?;
    let (creature, _) = Creature::load_value(&request.creature, &LoadOptions::default())?;
    Ok(synthetic_connections(&creature, request.max_per_target))
}
