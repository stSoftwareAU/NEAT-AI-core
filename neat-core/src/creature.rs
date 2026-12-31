//! Creature JSON (de)serialisation for NEAT-AI neural networks.
//!
//! This module provides Rust structs matching the TypeScript `CreatureExport`,
//! `NeuronExport`, and `SynapseExport` interfaces, along with conversion to
//! `CompiledNetwork` for efficient activation.
//!
//! The structs derive both [`serde::Deserialize`] and [`serde::Serialize`], so
//! a parsed creature can be written back out to the same JSON shape. Round
//! tripping — `parse -> serialise -> parse` — preserves every field, and two
//! serialisations of the same `CreatureExport` produce byte-identical JSON
//! (serde emits fields in declaration order).
//!
//! **Exact float parsing.** "Preserves every field" includes the last bit of
//! every `f64`. `serde_json`'s *default* number parser is a fast approximation
//! that can land 1 ULP from the value the literal names, so a
//! weight such as `2.2985736498644322e-8` loaded as its neighbour
//! `2.298573649864432e-8` and the round trip above was not an identity. That
//! is also a cross-engine parity gap: JavaScript `JSON.parse` is exact, so the
//! Rust engines trained and scored a *slightly different network* from the one
//! NEAT-AI's TypeScript loaded, silently. `neat-core` therefore builds
//! `serde_json` with its `float_roundtrip` feature — the exact algorithm,
//! agreeing with `f64::from_str` on every input. The feature is **not
//! optional**: dropping it reintroduces the drift with nothing failing loudly.
//! `neat-core/tests/creature_float_roundtrip.rs` is the gate.
//!
//! The `#[serde(rename = "...")]` attributes (`semanticVersion`, `forwardOnly`,
//! `fromUUID`, `toUUID`, `type`) apply symmetrically on both input and output,
//! so the canonical TypeScript camelCase shape is preserved.
//!
//! Optional string fields are skipped when `None` to match the TypeScript
//! "optional field" convention (absent key rather than explicit `null`).
//!
//! The inverse helpers [`squash_name_from`] and [`synapse_type_name_from`]
//! provide a 1:1 inverse of [`parse_squash_name`] and [`parse_synapse_type`]
//! respectively, for callers constructing `NeuronExport` / `SynapseExport`
//! values in Rust from enum variants.
//!
//! **Observation-width contract (Issue #550).** The top-level `input` /
//! `output` counts are the width contract for the whole fleet: `input` is the
//! observation count and `output` the target count. `neurons` deliberately
//! lists only *non-input* neurons, so `input` can never be re-derived once it
//! is lost. [`validate_creature_width`] is the single home of the rule that
//! `input < 1` or `output < 1` is never accepted — [`parse_creature_json`],
//! [`compile_creature`], [`creature_to_json`] and [`creature_to_json_pretty`]
//! all call it and fail with [`CreatureError::InvalidInputCount`] /
//! [`CreatureError::InvalidOutputCount`];
//! [`crate::score::compute_score_components`] calls it too and carries the same
//! error inside `ScoreError::InvalidObservationWidth`. There is no default and
//! no fallback:
//! a missing key is a serde error, a zero is a typed error, and neither is
//! ever written back out. The rule is bounded at the top as well (Issue #622):
//! a declared `input` past [`crate::network::MAX_NODE_COUNT`] is
//! [`CreatureError::TooManyNodes`], refused before any caller sizes an
//! allocation by a count the payload never backed.
//!
//! **Duplicate-synapse rule (Issues #556, #577).** NEAT-AI's TypeScript loader
//! keys synapses by `(fromUUID, toUUID, type)` and keeps only one copy of a
//! repeated triple, so a creature carrying the same triple twice scored
//! differently under the two engines — this crate applied and summed every
//! copy. [`validate_no_duplicate_synapses`] is the single home of that rule and
//! [`compile_creature`] calls it, failing closed with
//! [`CreatureError::DuplicateSynapse`] rather than producing a number
//! TypeScript would never agree with. The role only widens the key for an `IF`
//! target, which keeps a sum per role; anywhere else a repeated pair is
//! [`CreatureError::TypedDuplicateSynapse`].
//!
//! **One neuron per UUID (Issue #1038).** [`compile_creature`] maps every UUID
//! to one node index, so a listed neuron reusing a UUID that is already taken —
//! by an earlier listed neuron, or as one of the creature's own `input-N` wire
//! UUIDs — is [`CreatureError::DuplicateNeuronUuid`]. It is checked right after
//! the width rule and before the synapse rules, because it is the cause a
//! repeated synapse would otherwise be blamed for. Until #1038 the later neuron
//! silently took the mapping and the creature compiled.
//!
//! **Validator extension (Issue #559).** [`NeuronExport::id`] and
//! [`CreatureExport::memetic`] carry metadata for validation and compaction.
//! Both are optional and skipped when absent, so a creature
//! written before they existed parses and round trips byte-identically.
//!
//! **Two memetic weight forms.** `memetic.weights` is written by NEAT-AI in
//! either the UUID-keyed row array
//! `[{fromUUID, toUUID, weight}, …]` (its wire exporter) or the id-keyed map
//! `{"<fromId>": [{toId, weight}, …]}` (its in-memory record). Both are
//! current, so [`MemeticWeights`] is the single home of that either/or:
//! it dispatches on the JSON shape, and serialises back in whichever form was
//! read.
//!
//! Issues: #1965 (initial deserialisation), #30 (symmetric serialisation),
//! #550 (observation-width contract), #556 (duplicate-synapse rule),
//! #559 (validation contract input format). Two further contracts came from
//! downstream production defects rather than issues here: both memetic weight
//! forms, and exact float parsing.

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::compact_tags::CompactTag;
use crate::network::{CompiledNetwork, MAX_NODE_COUNT, NeuronData, SynapseData};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// Top-level creature export format matching the TypeScript `CreatureExport` interface.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct CreatureExport {
    /// Number of input neurons — the **authoritative observation count**.
    ///
    /// Not derivable from [`neurons`](Self::neurons): input neurons are not
    /// listed there, so if this value is lost the width is gone for good.
    /// Must be `>= 1` (Issue #550); there is deliberately no `#[serde(default)]`
    /// — an absent key fails deserialisation and a zero fails
    /// [`validate_creature_width`] on parse, compile and serialise.
    pub input: usize,
    /// Number of output neurons — the **authoritative target count**.
    ///
    /// Must be `>= 1` (Issue #550). Although output neurons *are* listed in
    /// [`neurons`](Self::neurons), this declared value is the contract, and
    /// [`compile_creature`] additionally checks it against the typed neurons
    /// ([`CreatureError::OutputCountMismatch`]). No `#[serde(default)]`.
    pub output: usize,
    /// List of non-input neurons (hidden, output, constant).
    pub neurons: Vec<NeuronExport>,
    /// List of synapses connecting neurons.
    pub synapses: Vec<SynapseExport>,
    /// Optional semantic version string.
    #[serde(rename = "semanticVersion", skip_serializing_if = "Option::is_none")]
    pub semantic_version: Option<String>,
    /// When true, training rows are independent (no recurrent / feedback state).
    #[serde(rename = "forwardOnly", default)]
    pub forward_only: bool,
    /// Optional memetic (local fine-tuning) record — Issue #559.
    ///
    /// Read by the `MEMETIC` rule of
    /// [`crate::creature_validate::creature_validate`]; compaction preserves or
    /// prunes its references according to the mode. Absent by default, and
    /// skipped on output, so
    /// creatures written before the field existed round trip byte-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memetic: Option<MemeticExport>,
}

impl CreatureExport {
    /// Copy topology and parameters for a check that does not read memetic data.
    pub(crate) fn clone_structure(&self) -> Self {
        Self {
            input: self.input,
            output: self.output,
            neurons: self.neurons.clone(),
            synapses: self.synapses.clone(),
            semantic_version: self.semantic_version.clone(),
            forward_only: self.forward_only,
            memetic: None,
        }
    }

    /// Keep pruning/validation references in the working graph, borrowing opaque history.
    pub(crate) fn without_memetic_history(&self) -> std::borrow::Cow<'_, Self> {
        let Some(memetic) = self.memetic.as_ref().filter(|m| !m.extra.is_empty()) else {
            return std::borrow::Cow::Borrowed(self);
        };
        let mut working = self.clone_structure();
        working.memetic = Some(MemeticExport {
            biases: memetic.biases.clone(),
            weights: memetic.weights.clone(),
            extra: serde_json::Map::new(),
        });
        std::borrow::Cow::Owned(working)
    }

    /// Restore history only when the operation retained the memetic record.
    pub(crate) fn restore_memetic_history(&mut self, original: &Self) {
        if let (Some(record), Some(source)) = (&mut self.memetic, &original.memetic) {
            record.extra.clone_from(&source.extra);
        }
    }
}

/// Neuron export format matching the TypeScript `NeuronExport` interface.
///
/// `Default` is the phase-1 half of the three-phase flow for the `frozen`
/// field (Issue #964): a registered consumer constructs these structs with
/// literals, and `..Default::default()` in those literals compiles against
/// both a core without the field and a core with it. Each consumer migrates
/// in its own PR (phase 2) before the field lands (phase 3).
#[derive(Debug, Default, Clone, PartialEq, Deserialize, Serialize)]
pub struct NeuronExport {
    /// Runtime integer neuron id — Issue #559 (NEAT-AI #1958).
    ///
    /// Optional, because NEAT-AI omits it from new exports in favour of
    /// [`uuid`](Self::uuid); absent by default and skipped on output, so a
    /// creature written without it round trips byte-identically. Signed:
    /// output neurons carry **negative** ids (`-(outputIndex + 1)`). Read by
    /// [`crate::creature_validate::creature_validate`], which needs it for the
    /// neuron-id rules and to resolve the memetic keys; a non-integer id fails
    /// in serde rather than reaching the validator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<i64>,
    /// Neuron type: "hidden", "output", or "constant".
    #[serde(rename = "type")]
    pub neuron_type: String,
    /// Unique identifier for the neuron.
    pub uuid: String,
    /// Bias value for the neuron.
    pub bias: f64,
    /// Activation function name (e.g. "TANH", "ReLU"). Defaults to IDENTITY.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub squash: Option<String>,
    /// Neuron tags (Issue #997). `None` when the key is absent and it stays
    /// absent on output; `Some(vec![])` round trips as `[]`. Read tolerantly,
    /// as the family sidecars read them: a non-array `tags` is absent; each
    /// object entry with a string `name` is kept, a non-string `value` becomes
    /// its JSON text and a missing one `""`; other entries are dropped.
    /// Core never interprets tags. Within the compaction JSON ABI the request's
    /// tag sidecar ([`crate::compact_tags::CompactionTags`]) remains the
    /// authority (see `creature_value`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::compact_tags::deserialize_wire_tags"
    )]
    pub tags: Option<Vec<CompactTag>>,
    /// Frozen mark (Issue #964). NEAT-AI's weight and bias mutation skip it, and
    /// core treats a frozen neuron or synapse as topology-fixed (see
    /// `crate::frozen_topology`). `None` when the key is absent: it stays absent
    /// on output, so a creature written before the field existed round trips
    /// byte-identically; an explicit `false` round trips as `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen: Option<bool>,
}

impl NeuronExport {
    /// Whether this neuron carries `frozen: true` (Issue #964).
    pub fn is_frozen(&self) -> bool {
        self.frozen == Some(true)
    }
}

/// Synapse export format matching the TypeScript `SynapseExport` interface.
///
/// Both endpoints stay plain `String`, deliberately (Issue #672). A newtype
/// over one of them catches no transposition, because both ends would take the
/// same type; two *different* newtypes would, but every target UUID is some
/// other edge's source UUID — `h-1` is the `toUUID` of `input-0 -> h-1` and the
/// `fromUUID` of `h-1 -> out-0` — so the pair resolves against one table here
/// and in `creature_validate`, and distinct types would only move the swap into
/// the conversion. The analysis, the twelve public items that carry the pair,
/// and the fail-loud gap it did uncover are recorded in
/// `docs/research/uuid-endpoint-newtypes.md`.
#[derive(Debug, Default, Clone, PartialEq, Deserialize, Serialize)]
pub struct SynapseExport {
    /// UUID of the source neuron (e.g. "input-0" for input neurons).
    #[serde(rename = "fromUUID")]
    pub from_uuid: String,
    /// UUID of the destination neuron.
    #[serde(rename = "toUUID")]
    pub to_uuid: String,
    /// Connection weight.
    pub weight: f64,
    /// Optional synapse type: "positive", "negative", or "condition".
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub synapse_type: Option<String>,
    /// Frozen mark (Issue #964). NEAT-AI's weight and bias mutation skip it, and
    /// core treats a frozen neuron or synapse as topology-fixed (see
    /// `crate::frozen_topology`). `None` when the key is absent: it stays absent
    /// on output, so a creature written before the field existed round trips
    /// byte-identically; an explicit `false` round trips as `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen: Option<bool>,
}

impl SynapseExport {
    /// Whether this synapse carries `frozen: true` (Issue #964).
    pub fn is_frozen(&self) -> bool {
        self.frozen == Some(true)
    }
}

/// Memetic (local fine-tuning) record carried on a creature — Issue #559.
///
/// Mirrors NEAT-AI's `MemeticInterface` (`src/blackbox/MemeticInterface.ts`),
/// but names only the two members
/// [`crate::creature_validate::creature_validate`] reads. Everything else the
/// record carries (`generation`, `score`, `ancestry`) is kept verbatim in
/// [`extra`](Self::extra) rather than dropped, so a creature round trips
/// through this crate without losing its fine-tuning history.
///
/// `biases` is keyed by the **JSON key text**, not by a parsed value: a key is
/// either a neuron id written as a string (TypeScript does `Number(neuronId)`
/// when it reads them) or the neuron's wire UUID, which is what NEAT-AI's wire
/// exporter writes. A key that is neither is a `MEMETIC` validation failure
/// rather than a parse error.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct MemeticExport {
    /// Bias delta per neuron, keyed by runtime id or by wire UUID.
    #[serde(default)]
    pub biases: BTreeMap<String, f64>,
    /// Weight deltas, in either of the two valid forms — see [`MemeticWeights`].
    #[serde(default)]
    pub weights: MemeticWeights,
    /// Every other key on the TypeScript record, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The two valid shapes of `memetic.weights`.
///
/// NEAT-AI writes memetic weights in **two** forms and considers both current:
///
/// - [`Rows`](Self::Rows) — the UUID-keyed array
///   `[{ "fromUUID": …, "toUUID": …, "weight": … }, …]` produced by
///   `src/creature/MemeticWireExport.ts` for any JSON that leaves the process.
///   The UUIDs are the same wire labels the synapses use: `input-N` for an
///   implicit input neuron, `output-N` for an output, the stable `uuid`
///   otherwise.
/// - [`ById`](Self::ById) — the id-keyed map
///   `{ "<fromId>": [{ "toId": …, "weight": … }, …] }` of NEAT-AI's in-memory
///   `MemeticWeightsInterface`, which is what `creatureValidate` sees host-side.
///
/// Modelling only the map cost the fleet a whole Backprop stage: a production
/// sampler fixture's fittest creature carries the row form, and
/// `neat_ai_backpropagation` exited 1 with
/// `Creature JSON error: invalid type: sequence, expected a map`.
///
/// Whichever form was read is the form written back — the variant *is* the
/// record of which shape the file used, so a creature still round trips
/// byte-identically. An absent `weights` key defaults to an empty
/// [`ById`](Self::ById) map, matching the shape this crate has always emitted
/// for it.
#[derive(Debug, Clone, PartialEq)]
pub enum MemeticWeights {
    /// The UUID-keyed row array — NEAT-AI's `MemeticWeightWireRow[]`.
    Rows(Vec<MemeticWeightRowExport>),
    /// The id-keyed map — NEAT-AI's `MemeticWeightsInterface`.
    ById(BTreeMap<String, Vec<MemeticWeightExport>>),
}

impl Default for MemeticWeights {
    fn default() -> Self {
        Self::ById(BTreeMap::new())
    }
}

impl MemeticWeights {
    /// The rows, when the creature carries the UUID-keyed array form.
    #[must_use]
    pub fn rows(&self) -> Option<&[MemeticWeightRowExport]> {
        match self {
            Self::Rows(rows) => Some(rows.as_slice()),
            Self::ById(_) => None,
        }
    }

    /// The map, when the creature carries the id-keyed form.
    #[must_use]
    pub const fn by_id(&self) -> Option<&BTreeMap<String, Vec<MemeticWeightExport>>> {
        match self {
            Self::ById(map) => Some(map),
            Self::Rows(_) => None,
        }
    }
}

/// What a `weights` value must look like, in one sentence — the text serde
/// puts after `expected` when it is neither form.
const MEMETIC_WEIGHTS_EXPECTING: &str = "memetic weights as an array of {fromUUID, toUUID, weight} rows, or as a map of neuron id to \
     [{toId, weight}] entries";

impl Serialize for MemeticWeights {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Rows(rows) => rows.serialize(serializer),
            Self::ById(map) => map.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for MemeticWeights {
    /// Dispatch on the JSON shape rather than on an untagged enum, so a value
    /// that is *neither* form reports both shapes it could have been instead of
    /// serde's "did not match any variant".
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FormVisitor;

        impl<'de> Visitor<'de> for FormVisitor {
            type Value = MemeticWeights;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(MEMETIC_WEIGHTS_EXPECTING)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut rows = Vec::with_capacity(seq.size_hint().unwrap_or_default());
                while let Some(row) = seq.next_element::<MemeticWeightRowExport>()? {
                    rows.push(row);
                }
                Ok(MemeticWeights::Rows(rows))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = BTreeMap::new();
                while let Some((key, value)) =
                    map.next_entry::<String, Vec<MemeticWeightExport>>()?
                {
                    entries.insert(key, value);
                }
                Ok(MemeticWeights::ById(entries))
            }
        }

        deserializer.deserialize_any(FormVisitor)
    }
}

/// One memetic weight delta — NEAT-AI's `MemeticWeightInterface`.
///
/// Both fields are optional because the `MEMETIC` rule must be able to
/// *report* an entry missing `toId` or `weight`; making them required would
/// turn that validation failure into a serde error at the parse boundary.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct MemeticWeightExport {
    /// Destination neuron id.
    #[serde(rename = "toId", default, skip_serializing_if = "Option::is_none")]
    pub to_id: Option<i64>,
    /// The fine-tuned weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// One row of the UUID-keyed weight form — NEAT-AI's `MemeticWeightWireRow`
/// (`src/creature/MemeticWireExport.ts`).
///
/// Every field is optional for the same reason [`MemeticWeightExport`]'s are:
/// the `MEMETIC` rule must be able to *report* a row missing an endpoint or a
/// weight, and a serde error at the parse boundary never reaches a rule.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct MemeticWeightRowExport {
    /// Wire UUID of the source neuron — `input-N`, `output-N`, or a `uuid`.
    #[serde(rename = "fromUUID", default, skip_serializing_if = "Option::is_none")]
    pub from_uuid: Option<String>,
    /// Wire UUID of the destination neuron.
    #[serde(rename = "toUUID", default, skip_serializing_if = "Option::is_none")]
    pub to_uuid: Option<String>,
    /// The fine-tuned weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// Errors that can occur when parsing, serialising, or compiling a creature.
///
/// Replaces the previous `Result<_, String>` returns on the public creature
/// API (Issue #115). Mirrors the existing [`crate::training_data::TrainingDataError`]
/// idiom: implements [`std::error::Error`], can be matched on by variant, and
/// preserves the underlying [`serde_json::Error`] as the error `source()` so
/// callers can `?`-propagate into their own error type and programmatically
/// distinguish a JSON failure from a structural compile failure.
#[derive(Debug)]
pub enum CreatureError {
    /// JSON (de)serialisation failed. Exposes the underlying
    /// [`serde_json::Error`] via [`std::error::Error::source`].
    Json(serde_json::Error),
    /// An activation/squash function name was not recognised.
    UnknownSquash(String),
    /// A synapse referenced a source neuron UUID that does not exist.
    UnknownSourceUuid(String),
    /// A synapse's `toUUID` named no neuron in [`CreatureExport::neurons`]
    /// (Issue #682).
    ///
    /// [`compile_creature`] reads its grouped synapses back **per listed
    /// neuron**, so a destination the creature does not carry was never looked
    /// up: the edge was silently dropped and the compiled network was one
    /// synapse smaller than the creature declared, with `Ok` returned. This is
    /// the mirror of [`CreatureError::UnknownSourceUuid`] and covers a typo, a
    /// transposed `fromUUID`/`toUUID` pair, and an edge pointing at an **input**
    /// neuron — `input-N` resolves as a *source* but is never a listed neuron,
    /// so it can never be a destination.
    UnknownTargetUuid(String),
    /// The declared output count did not match the number of output neurons found.
    OutputCountMismatch {
        /// Output count declared by `CreatureExport::output`.
        expected: usize,
        /// Number of neurons of type `"output"` actually present.
        found: usize,
    },
    /// The creature declares more nodes than the `u16` source-index field can address.
    ///
    /// Issue #177 - mirrors [`crate::network::NetworkError::TooManyNodes`]; a creature
    /// may contain at most [`crate::network::MAX_NODE_COUNT`] nodes.
    ///
    /// Issue #622 - also raised by [`validate_creature_width`] when the
    /// *declared* observation width alone exceeds that ceiling, so the creature
    /// is refused before anything allocates one entry per declared input.
    /// `count` carries the same meaning on both paths — the creature's declared
    /// node count, inputs plus listed neurons — so the [`std::fmt::Display`]
    /// text stays true whichever check spoke.
    TooManyNodes {
        /// The node count that exceeded [`crate::network::MAX_NODE_COUNT`].
        count: usize,
    },
    /// Assembling the compiled network from the creature's topology was refused.
    ///
    /// Issue #625 - `compile_creature` builds every source index from
    /// `uuid_to_index` and grows each neuron's span from the synapse table, so
    /// this is unreachable while those two rules hold. It exists so that
    /// **every** construction path runs the same
    /// [`crate::network::CompiledNetwork::from_parts`] validation rather than
    /// resting on a prose argument: if the mapping ever regresses, the caller
    /// gets a typed error instead of a network the `simd::*_unchecked` kernels
    /// would read out of bounds.
    InvalidNetwork(crate::network::NetworkError),
    /// `CreatureExport::input` was below the minimum of one (Issue #550).
    ///
    /// `input` is the authoritative observation width and cannot be re-derived
    /// from `neurons` (input neurons are not listed there), so a widthless
    /// creature is rejected on parse, compile *and* serialise. Display text
    /// mirrors NEAT-AI `CreatureValidate.ts` so logs line up across stacks.
    InvalidInputCount {
        /// The `input` value that was found (always `0` today; `usize` cannot
        /// go negative, and a negative JSON literal fails in serde first).
        found: usize,
    },
    /// `CreatureExport::output` was below the minimum of one (Issue #550).
    ///
    /// Same rule and same three enforcement points as
    /// [`CreatureError::InvalidInputCount`].
    InvalidOutputCount {
        /// The `output` value that was found.
        found: usize,
    },
    /// Two or more synapses shared the same `(fromUUID, toUUID, type)` triple
    /// (Issues #556, #577).
    ///
    /// NEAT-AI's TypeScript loader keys synapses by that triple and keeps only
    /// one, while this crate would apply every copy — the same JSON then
    /// scores differently under the two engines. Which copy TypeScript keeps
    /// depends on its map insertion order, so there is no value Rust could
    /// safely reproduce: [`validate_no_duplicate_synapses`] fails closed
    /// instead.
    DuplicateSynapse {
        /// `fromUUID` of the repeated triple.
        from_uuid: String,
        /// `toUUID` of the repeated triple.
        to_uuid: String,
    },
    /// One source fed one target through **two different roles**, and that
    /// target is not an `IF` neuron (Issue #577).
    ///
    /// Only an `IF` neuron keeps a sum per role; every other squash sums its
    /// inward synapses regardless of role, so two synapses from one source are
    /// exactly one with the summed weight. The pair therefore says nothing the
    /// creature could not say with one synapse, and is rejected under its own
    /// variant so a caller can tell it from a plain repeat
    /// ([`CreatureError::DuplicateSynapse`]).
    TypedDuplicateSynapse {
        /// `fromUUID` of the repeated pair.
        from_uuid: String,
        /// `toUUID` of the repeated pair — the non-`IF` target.
        to_uuid: String,
    },
    /// A listed neuron's `uuid` was already taken (Issue #1038): by an earlier
    /// entry in [`CreatureExport::neurons`], or by an input wire UUID
    /// (`input-N` for `N` below the declared `input`).
    ///
    /// [`compile_creature`] maps each UUID to one node index, so a repeated
    /// UUID used to let the later neuron silently take the mapping: every
    /// synapse naming it was wired to that one neuron while both were still
    /// listed. Every edit that walks `neurons` by UUID then saw the same
    /// synapses twice. The creature is refused instead, in the same
    /// fail-closed style as [`CreatureError::DuplicateSynapse`], naming the
    /// first repeat in declaration order.
    DuplicateNeuronUuid {
        /// The UUID that was already in use.
        uuid: String,
    },
    /// A creature was asked about a record with another number of inputs than it has.
    WrongRecordWidth {
        /// How many inputs the creature has.
        expected: usize,
        /// How many values the record has.
        found: usize,
    },
}

impl std::fmt::Display for CreatureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CreatureError::Json(e) => write!(f, "Creature JSON error: {e}"),
            CreatureError::UnknownSquash(name) => write!(f, "Unknown squash function: {name}"),
            CreatureError::UnknownSourceUuid(uuid) => {
                write!(f, "Unknown source neuron UUID: {uuid}")
            }
            CreatureError::UnknownTargetUuid(uuid) => {
                write!(f, "Unknown target neuron UUID: {uuid}")
            }
            CreatureError::OutputCountMismatch { expected, found } => {
                write!(f, "Expected {expected} output neurons, found {found}")
            }
            CreatureError::TooManyNodes { count } => {
                write!(
                    f,
                    "Creature has {count} nodes, exceeding the maximum of {} \
                     addressable by a u16 source index",
                    crate::network::MAX_NODE_COUNT
                )
            }
            CreatureError::InvalidNetwork(e) => {
                write!(f, "Creature does not assemble into a valid network: {e}")
            }
            CreatureError::InvalidInputCount { found } => {
                write!(f, "Must have at least one input neurons was: {found}")
            }
            CreatureError::InvalidOutputCount { found } => {
                write!(f, "Must have at least one output neurons was: {found}")
            }
            CreatureError::DuplicateSynapse { from_uuid, to_uuid } => {
                write!(f, "Duplicate synapse from {from_uuid} to {to_uuid}")
            }
            CreatureError::TypedDuplicateSynapse { from_uuid, to_uuid } => {
                write!(
                    f,
                    "Synapses from {from_uuid} to {to_uuid} carry different roles, \
                     but {to_uuid} is not an 'IF' neuron"
                )
            }
            CreatureError::DuplicateNeuronUuid { uuid } => {
                write!(f, "Duplicate neuron UUID: {uuid}")
            }
            CreatureError::WrongRecordWidth { expected, found } => {
                write!(
                    f,
                    "The creature has {expected} inputs, and the record {found}"
                )
            }
        }
    }
}

impl std::error::Error for CreatureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CreatureError::Json(e) => Some(e),
            CreatureError::InvalidNetwork(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for CreatureError {
    fn from(e: serde_json::Error) -> Self {
        CreatureError::Json(e)
    }
}

/// The wire UUID of observation `index`: `input-0`, `input-1`, never `input-00`.
pub(crate) fn input_wire_uuid(index: usize) -> String {
    format!("input-{index}")
}

/// The observation index a wire UUID names, only for the spelling
/// [`input_wire_uuid`] writes.
///
/// ASCII digits, no sign, and no leading zero unless the index is `0`.
/// `input-+0`, `input-00`, `input-007` and `input-` name nothing. The caller
/// still checks the index against the declared width.
pub(crate) fn canonical_input_index(uuid: &str) -> Option<usize> {
    let digits = uuid.strip_prefix("input-")?;
    let canonical = !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'));
    if !canonical {
        return None;
    }
    digits.parse().ok()
}

/// Parse a squash function name string into a `SquashType` enum value.
///
/// Handles all activation function names from the TypeScript codebase,
/// including aliases (CLIPPED, RELU, INVERSE, SINUSOID, SOFTMAX).
///
/// `HYPOT` and `HYPOTv2` are rejected as unknown since Issue #830; a stored
/// creature naming either is migrated by NEAT-AI's `upgradeTwo` (SQUARE + SQRT
/// + IDENTITY neurons), not by core.
///
/// `MEAN` is rejected the same way since Issue #977 (part of #975), and its
/// variant is gone since Issue #978; NEAT-AI no longer offers it.
pub fn parse_squash_name(name: &str) -> Result<SquashType, CreatureError> {
    neat_compact_f32::squash::squash_type_from_name(name)
        .ok_or_else(|| CreatureError::UnknownSquash(name.to_string()))
}

/// Parse a synapse type string into a `SynapseType` enum value.
///
/// Maps the TypeScript synapse type strings ("positive", "negative", "condition")
/// to the Rust `SynapseType` enum. When no type is specified, returns `Standard`.
pub fn parse_synapse_type(type_str: Option<&str>) -> SynapseType {
    match type_str {
        Some("condition") => SynapseType::Condition,
        Some("negative") => SynapseType::Negative,
        Some("positive") => SynapseType::Positive,
        _ => SynapseType::Standard,
    }
}

/// Canonical activation name for a [`SquashType`].
///
/// This is the 1:1 inverse of [`parse_squash_name`]:
/// `parse_squash_name(squash_name_from(v)) == Ok(v)` holds for every variant.
/// Where [`parse_squash_name`] accepts aliases (e.g. `"ReLU"` and `"RELU"`
/// both map to [`SquashType::Relu`]), this function returns the canonical
/// variant used by the TypeScript emitter.
///
/// Use this when populating [`NeuronExport::squash`] from a Rust
/// [`SquashType`] before serialising back to JSON.
pub fn squash_name_from(ty: SquashType) -> &'static str {
    neat_compact_f32::squash::squash_name(ty)
}

/// Canonical JSON type string for a [`SynapseType`].
///
/// Inverse of [`parse_synapse_type`]: returns `None` for
/// [`SynapseType::Standard`] (omitted in the JSON export by convention) and
/// the canonical lowercase TypeScript names for the other variants.
/// For every variant `v`, `parse_synapse_type(synapse_type_name_from(v)) == v`
/// holds.
pub fn synapse_type_name_from(ty: SynapseType) -> Option<&'static str> {
    match ty {
        SynapseType::Standard => None,
        SynapseType::Condition => Some("condition"),
        SynapseType::Negative => Some("negative"),
        SynapseType::Positive => Some("positive"),
    }
}

/// The node count a creature **declares**: its observation width plus the
/// neurons it lists.
///
/// The one derivation every ceiling reads, so `TooManyNodes`
/// ([`validate_creature_width`]), the JSON boundaries
/// ([`crate::creature_validate_json::oversized_detail`]) and
/// [`crate::creature_validate`]'s own rule all mean the same number by it.
///
/// Saturating on purpose: `input` is untrusted and backs no data, so the sum
/// must not be able to wrap a hundred million inputs back around to a count
/// the ceiling accepts (Issues #622, #639). Counting the listed neurons costs
/// nothing — they are a real vector, already in memory.
#[must_use]
pub(crate) fn declared_node_count(creature: &CreatureExport) -> usize {
    creature.input.saturating_add(creature.neurons.len())
}

/// Enforce the observation-width contract: `1 <= input <= MAX_NODE_COUNT` and
/// `output >= 1`.
///
/// Single home of the rule (Issue #550) called by [`parse_creature_json`],
/// [`compile_creature`], [`creature_to_json`] and [`creature_to_json_pretty`].
/// `input` is checked first because it is the value that can never be
/// recovered from the rest of the export. Consumers that build a
/// [`CreatureExport`] by hand, or deserialise one through their own serde
/// path, should call this at their own boundary before trusting the widths.
///
/// # The upper bound is load-bearing (Issue #622)
///
/// `input` is a **declared** count with no backing data in the JSON — input
/// neurons are not listed in `neurons` — so a payload under 100 bytes can say
/// `"input": 100000000`. Three of the callers that trust this helper then turn
/// that count into one owned `String` UUID per declared input
/// ([`compile_creature`], [`crate::if_graft::validate_creature_topology`] and so
/// every `graft_*` helper, and
/// [`crate::prune_cleanup::cleanup_creature_with`]) — the other three
/// ([`parse_creature_json`] and the two serialisers) allocate nothing per input
/// and take the ceiling so a width no site can honour is never read in or
/// written back out. The three that walk it are why
/// the ceiling belongs *here*, ahead of them all: bounding the width afterwards
/// means the declared count, not the payload, decides the memory spent, and a
/// large enough literal aborts the process on the allocation instead of
/// returning.
///
/// [`crate::creature_validate()`] walks the declared width the same way and is
/// deliberately **not** a caller — it must report the rule violations in
/// NEAT-AI's wording rather than a typed width error — so it carries the same
/// ceiling as a rule of its own, read from
/// [`crate::creature_validate_json::oversized_detail`] rather than restated
/// (Issue #639). Native Rust callers reach it there whether or not they came
/// through a JSON boundary.
///
/// The ceiling is [`crate::network::MAX_NODE_COUNT`] — inclusive, since that is
/// the widest network the `u16` source index can address — and a width past it
/// is [`CreatureError::TooManyNodes`], the same typed error a creature whose
/// *total* node count overflows the index space already earns (Issue #177),
/// carrying the same declared node count (`input` plus the listed neurons).
/// `output` needs no companion bound: it sizes no allocation, and the output
/// neurons it declares are counted from `neurons`, so an unreachable value is
/// already refused by [`CreatureError::OutputCountMismatch`].
///
/// Mirrors NEAT-AI (TS) `src/architecture/CreatureValidate.ts`.
pub fn validate_creature_width(creature: &CreatureExport) -> Result<(), CreatureError> {
    if creature.input < 1 {
        return Err(CreatureError::InvalidInputCount {
            found: creature.input,
        });
    }
    if creature.input > MAX_NODE_COUNT {
        // Report the whole declared node count, so `TooManyNodes` means the
        // same thing here as it does after compilation. Saturating because the
        // declaration is untrusted and the sum is not what is being bounded.
        return Err(CreatureError::TooManyNodes {
            count: declared_node_count(creature),
        });
    }
    if creature.output < 1 {
        return Err(CreatureError::InvalidOutputCount {
            found: creature.output,
        });
    }
    Ok(())
}

/// Whether a declared squash name is the `IF` activation — the one squash that
/// keeps a separate sum per synapse role, and so the one target a source may
/// feed through more than one role (Issue #577).
///
/// Reads the name through [`parse_squash_name`] rather than comparing it to a
/// literal, so it answers for every spelling that parser accepts and cannot
/// drift from it. An unknown name is not `IF`.
pub(crate) fn is_if_squash(squash: Option<&str>) -> bool {
    squash.is_some_and(|name| matches!(parse_squash_name(name), Ok(SquashType::If)))
}

/// Reject a creature carrying the same `(fromUUID, toUUID, type)` triple twice,
/// and a repeated pair whose target cannot read more than one role.
///
/// NEAT-AI's TypeScript loader keys synapses by that triple, so only one copy
/// survives the load; this crate resolves each synapse independently and would
/// apply — and sum — all of them. The same JSON then scores differently under
/// the two engines (Issue #556: `rust_scorer` 0.356183 against
/// `Creature.scoreDir` 0.353147 on a production-shaped creature).
///
/// Which copy TypeScript keeps falls out of its map insertion order, so there
/// is no value this crate could reproduce and no safe way to dedupe. The rule
/// is therefore to fail closed with [`CreatureError::DuplicateSynapse`],
/// naming the first triple that repeats in declaration order.
///
/// **The role is part of the key, and only an `IF` target may use it**
/// (Issue #577). An `IF` neuron keeps a sum per role, so one source may feed
/// two of its branches — the contribution that must apply whichever way the
/// node branches, which used to need an IDENTITY relay purely to be a second
/// distinct source. Every other squash sums its inward synapses regardless of
/// role, so two synapses from one source there are exactly one with the summed
/// weight: that is [`CreatureError::TypedDuplicateSynapse`], a distinct
/// variant so a caller can tell "you repeated yourself" from "that target
/// cannot mean what you wrote". A target naming no listed neuron is not an
/// `IF` neuron and is read as such — [`compile_creature`] reports the dangling
/// reference itself.
///
/// Many synapses may still carry the same role into one neuron as long as
/// their sources differ (Issue #572).
///
/// [`compile_creature`] calls this before building the network. Consumers that
/// assemble a [`CreatureExport`] in Rust, or feed one straight into their own
/// scorer, should call it at their own boundary.
pub fn validate_no_duplicate_synapses(creature: &CreatureExport) -> Result<(), CreatureError> {
    let if_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| is_if_squash(neuron.squash.as_deref()))
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    let mut seen: HashSet<(&str, &str, SynapseType)> =
        HashSet::with_capacity(creature.synapses.len());
    let mut pairs: HashSet<(&str, &str)> = HashSet::with_capacity(creature.synapses.len());

    for synapse in &creature.synapses {
        let from = synapse.from_uuid.as_str();
        let to = synapse.to_uuid.as_str();
        let role = parse_synapse_type(synapse.synapse_type.as_deref());

        if !seen.insert((from, to, role)) {
            return Err(CreatureError::DuplicateSynapse {
                from_uuid: synapse.from_uuid.clone(),
                to_uuid: synapse.to_uuid.clone(),
            });
        }
        if !pairs.insert((from, to)) && !if_targets.contains(to) {
            return Err(CreatureError::TypedDuplicateSynapse {
                from_uuid: synapse.from_uuid.clone(),
                to_uuid: synapse.to_uuid.clone(),
            });
        }
    }
    Ok(())
}

/// Parse a creature JSON string into a `CreatureExport` struct.
///
/// After serde deserialisation the result is passed through
/// [`validate_creature_width`], so `input: 0` / `output: 0` return
/// [`CreatureError::InvalidInputCount`] / [`CreatureError::InvalidOutputCount`]
/// rather than a struct with a zero width. A missing `input` / `output` key or
/// a negative literal is a [`CreatureError::Json`] error (Issue #550).
///
/// Every weight and bias parses to **exactly** the `f64` its literal names —
/// the same value `f64::from_str` and JavaScript `JSON.parse` produce — via
/// `serde_json`'s `float_roundtrip` feature (module docs above).
pub fn parse_creature_json(json: &str) -> Result<CreatureExport, CreatureError> {
    let creature: CreatureExport = serde_json::from_str(json)?;
    validate_creature_width(&creature)?;
    Ok(creature)
}

/// Serialise a [`CreatureExport`] to canonical JSON text.
///
/// Output is deterministic: fields are emitted in struct declaration order,
/// so two calls with the same input produce byte-identical output. This is
/// the symmetric counterpart to [`parse_creature_json`].
///
/// Refuses to write a widthless creature: `input < 1` / `output < 1` return
/// [`CreatureError::InvalidInputCount`] / [`CreatureError::InvalidOutputCount`]
/// (Issue #550).
pub fn creature_to_json(creature: &CreatureExport) -> Result<String, CreatureError> {
    validate_creature_width(creature)?;
    Ok(serde_json::to_string(creature)?)
}

/// Pretty-printed variant of [`creature_to_json`]; applies the same width check.
pub fn creature_to_json_pretty(creature: &CreatureExport) -> Result<String, CreatureError> {
    validate_creature_width(creature)?;
    Ok(serde_json::to_string_pretty(creature)?)
}

/// Convert a `CreatureExport` into a `CompiledNetwork` for activation.
///
/// This performs the following steps:
/// 1. Assigns integer indices to all neurons (inputs first, then non-inputs in order)
/// 2. Maps neuron UUIDs to their indices
/// 3. Resolves synapse UUID references to index-based connections
/// 4. Maps squash function names and synapse type strings to enum values
///
/// The observation-width contract ([`validate_creature_width`]) is checked
/// before anything else, so a hand-built `CreatureExport { input: 0, .. }`
/// fails exactly as loudly as one that came through [`parse_creature_json`]
/// (Issue #550). That check is also what bounds the declared width before the
/// UUID map below is sized by it: `input` names no data in the export, so
/// without it a hundred-million-wide declaration would cost a hundred million
/// owned `String` keys on the way to the node-count check further down
/// (Issue #622). A repeated `(fromUUID, toUUID, type)` triple is then rejected
/// by [`validate_no_duplicate_synapses`] rather than summed, because TypeScript
/// keeps only one copy of it (Issues #556, #577).
///
/// **Both endpoints of every synapse must resolve.** A `fromUUID` naming no
/// neuron is [`CreatureError::UnknownSourceUuid`] and a `toUUID` naming no
/// neuron in [`CreatureExport::neurons`] is
/// [`CreatureError::UnknownTargetUuid`] (Issue #682) — the destination check
/// runs over the whole synapse list before the neuron walk, so it is what
/// speaks when both endpoints of a row dangle. A destination is a *listed*
/// neuron and never an input: `input-N` resolves as a source only. Until #682
/// the destination had no check at all, and an edge naming one the creature did
/// not carry was silently dropped from the compiled network.
///
/// **Every listed neuron has its own UUID.** A listed `uuid` already taken by an
/// earlier listed neuron, or equal to one of the creature's own input wire
/// UUIDs (`input-N`, `N < input`), is [`CreatureError::DuplicateNeuronUuid`],
/// naming the first repeat in declaration order (Issue #1038). It runs before
/// the duplicate-synapse rule, so two neurons sharing a UUID are reported as
/// that rather than as the repeated synapse the shared name makes of their
/// edges. Until #1038 the later neuron silently took the UUID's index.
pub fn compile_creature(creature: &CreatureExport) -> Result<CompiledNetwork, CreatureError> {
    compile_creature_impl(creature, true)
}

/// Recompile a successfully compiled graph after only removing edges/neurons
/// and changing biases. Those edits cannot introduce a duplicate edge. The
/// caller must retain that proof; every other compiler check still runs.
pub(crate) fn compile_creature_after_edge_removal(
    creature: &CreatureExport,
) -> Result<CompiledNetwork, CreatureError> {
    compile_creature_impl(creature, false)
}

/// The UUIDs of [`CreatureExport::neurons`], refusing one already taken
/// (Issue #1038).
///
/// A listed UUID is taken when an earlier listed neuron carries it, or when it
/// is the wire UUID of one of the creature's own inputs (`input-N`, `N` below
/// `input`, spelled as [`input_wire_uuid`] writes it). Either way the
/// UUID-to-index map would give it one node, so the later neuron silently took
/// every synapse naming it. The first repeat in declaration order is named.
fn unique_listed_uuids(creature: &CreatureExport) -> Result<HashSet<&str>, CreatureError> {
    let mut listed: HashSet<&str> = HashSet::with_capacity(creature.neurons.len());
    for neuron in &creature.neurons {
        let uuid = neuron.uuid.as_str();
        let names_an_input =
            canonical_input_index(uuid).is_some_and(|index| index < creature.input);
        if names_an_input || !listed.insert(uuid) {
            return Err(CreatureError::DuplicateNeuronUuid {
                uuid: neuron.uuid.clone(),
            });
        }
    }
    Ok(listed)
}

fn compile_creature_impl(
    creature: &CreatureExport,
    check_duplicates: bool,
) -> Result<CompiledNetwork, CreatureError> {
    validate_creature_width(creature)?;
    // Issue #1038 - before the synapse rules: a repeated neuron UUID is what
    // makes two edges look like one, so it is the refusal that names the cause.
    let listed_neurons = unique_listed_uuids(creature)?;
    if check_duplicates {
        validate_no_duplicate_synapses(creature)?;
    }

    let num_inputs = creature.input;
    let num_outputs = creature.output;

    // Build UUID-to-index mapping using owned Strings.
    // Input neurons use "input-N" UUIDs.
    let mut uuid_to_index: HashMap<String, usize> =
        HashMap::with_capacity(num_inputs + creature.neurons.len());
    for i in 0..num_inputs {
        uuid_to_index.insert(input_wire_uuid(i), i);
    }

    // Validate neuron counts
    let mut output_count = 0;
    for neuron in &creature.neurons {
        if neuron.neuron_type == "output" {
            output_count += 1;
        }
    }
    if output_count != num_outputs {
        return Err(CreatureError::OutputCountMismatch {
            expected: num_outputs,
            found: output_count,
        });
    }

    // Assign indices to non-input neurons (they follow input neurons)
    for (i, neuron) in creature.neurons.iter().enumerate() {
        let index = num_inputs + i;
        uuid_to_index.insert(neuron.uuid.clone(), index);
    }

    let num_neurons = num_inputs + creature.neurons.len();

    // Issue #177 - source indices are stored as u16 in SynapseData, so reject
    // creatures whose node count would overflow the index space rather than
    // silently truncating `from_index` during compilation.
    if num_neurons > MAX_NODE_COUNT {
        return Err(CreatureError::TooManyNodes { count: num_neurons });
    }

    // Issue #682 - give the destination the same typed refusal the source gets
    // below. The groups built next are read back *per listed neuron*, so a
    // `toUUID` naming none of them is never looked up: the edge used to vanish
    // from the compiled network while this function returned `Ok`. Walk
    // `creature.synapses` in declaration order rather than the map, so the UUID
    // reported is the first offending row and not whichever a hash map yielded.
    for synapse in &creature.synapses {
        if !listed_neurons.contains(synapse.to_uuid.as_str()) {
            return Err(CreatureError::UnknownTargetUuid(synapse.to_uuid.clone()));
        }
    }

    // Group synapses by destination neuron UUID for ordered construction
    let mut synapses_by_target: HashMap<&str, Vec<&SynapseExport>> = HashMap::new();
    for synapse in &creature.synapses {
        synapses_by_target
            .entry(synapse.to_uuid.as_str())
            .or_default()
            .push(synapse);
    }

    // Build neuron and synapse data arrays
    let mut neurons: Vec<NeuronData> = Vec::with_capacity(creature.neurons.len());
    let mut synapses: Vec<SynapseData> = Vec::new();

    for neuron in &creature.neurons {
        let is_constant = neuron.neuron_type == "constant";
        let squash_name = neuron.squash.as_deref().unwrap_or("IDENTITY");
        let squash_type = parse_squash_name(squash_name)?;

        let start_synapse = synapses.len() as u32;
        let neuron_synapses = synapses_by_target.get(neuron.uuid.as_str());

        let mut num_synapses: u16 = 0;
        if let Some(neuron_syn) = neuron_synapses {
            for syn in neuron_syn {
                let from_index = *uuid_to_index
                    .get(syn.from_uuid.as_str())
                    .ok_or_else(|| CreatureError::UnknownSourceUuid(syn.from_uuid.clone()))?;
                let synapse_type = parse_synapse_type(syn.synapse_type.as_deref());

                synapses.push(SynapseData {
                    weight: syn.weight as f32,
                    // Issue #177 - source indices are u16; the node-count guard above
                    // guarantees every index fits, so this cast cannot truncate.
                    from_index: from_index as u16,
                    synapse_type: synapse_type as u8,
                });
                num_synapses += 1;
            }
        }

        neurons.push(NeuronData {
            bias: neuron.bias as f32,
            start_synapse,
            num_synapses,
            squash_type: squash_type as u8,
            is_constant,
        });
    }

    // Issue #625 - `from_parts` is the one validated construction path, shared
    // with `CompiledNetwork::new`. Every source index above came from
    // `uuid_to_index` and each neuron's span was grown from the synapse table, so
    // the checks inside it hold by construction here; routing through them anyway
    // is what makes "the load-time validation is the only way in" true of every
    // path rather than of two out of three.
    CompiledNetwork::from_parts(num_inputs, neurons, synapses)
        .map_err(CreatureError::InvalidNetwork)
}

#[cfg(test)]
mod edge_removal_compile_tests {
    use super::*;

    fn fixture() -> CreatureExport {
        parse_creature_json(
            r#"{"input":2,"output":1,"neurons":[
          {"uuid":"a","type":"constant","bias":0.125},
          {"uuid":"h","type":"hidden","bias":-0.58,"squash":"TANH"},
          {"uuid":"o","type":"output","bias":0.25,"squash":"IDENTITY"}],
          "synapses":[{"fromUUID":"a","toUUID":"h","weight":0.5},
          {"fromUUID":"input-0","toUUID":"h","weight":1.5},
          {"fromUUID":"h","toUUID":"o","weight":-0.75},
          {"fromUUID":"input-1","toUUID":"o","weight":0.25}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn edge_removal_compilation_matches_public_compilation_bit_for_bit() {
        let original = fixture();
        compile_creature(&original).unwrap();
        for removed in 0..16 {
            let mut next = original.clone();
            next.synapses = next
                .synapses
                .into_iter()
                .enumerate()
                .filter(|(i, _)| removed & (1 << i) == 0)
                .map(|(_, s)| s)
                .collect();
            next.neurons[1].bias += 0.125;
            let mut checked = compile_creature(&next).unwrap();
            let mut reused = compile_creature_after_edge_removal(&next).unwrap();
            for input in [[0., -0.], [0.1, -0.8], [2., -3.]] {
                assert_eq!(
                    checked
                        .activate(&input, 1)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    reused
                        .activate(&input, 1)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    checked
                        .activations()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    reused
                        .activations()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn edge_removal_compilation_keeps_other_checks_and_public_duplicate_refusal() {
        let original = fixture();
        compile_creature(&original).unwrap();
        let mut invalid = original.clone();
        invalid.input = 0;
        assert_eq!(
            compile_creature(&invalid).err().unwrap().to_string(),
            compile_creature_after_edge_removal(&invalid)
                .err()
                .unwrap()
                .to_string()
        );
        invalid = original.clone();
        invalid.synapses[0].to_uuid = "absent".into();
        assert_eq!(
            compile_creature(&invalid).err().unwrap().to_string(),
            compile_creature_after_edge_removal(&invalid)
                .err()
                .unwrap()
                .to_string()
        );
        invalid = original.clone();
        invalid.synapses[0].from_uuid = "absent".into();
        assert_eq!(
            compile_creature(&invalid).err().unwrap().to_string(),
            compile_creature_after_edge_removal(&invalid)
                .err()
                .unwrap()
                .to_string()
        );
        invalid = original;
        invalid.synapses.push(invalid.synapses[0].clone());
        assert!(matches!(
            compile_creature(&invalid),
            Err(CreatureError::DuplicateSynapse { .. })
        ));
    }
}
