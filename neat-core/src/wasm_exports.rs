//! Issue #36 — WASM-only `#[wasm_bindgen]` shims.
//!
//! Native modules expose their public API with idiomatic Rust signatures
//! (`SquashType` enums, tuple returns, `[f32; N]` array refs). `wasm-bindgen`
//! cannot bind those directly, so this module wraps them in thin shims that:
//!
//! - take `u8` activation codes and convert to `SquashType`,
//! - return `Vec<f32>` / `Vec<f64>` / `Vec<i32>` instead of tuples.
//!
//! All exports use `js_name` to match the canonical
//! `wasm_activation/pkg/wasm_activation.d.ts` surface that NEAT-AI consumes.
//! This module is gated entirely behind `cfg(target_family = "wasm")` so
//! native consumers (`rust_scorer`, CLI, native tests) never see it.

#![cfg(target_family = "wasm")]

use std::cell::RefCell;

use wasm_bindgen::prelude::*;

use crate::breed_json::{BredChild, breed_json};
use crate::compact_creature_json::compact_creature_json;
use crate::cost::{
    cost_facts_json, cost_record_error, finalise_mean, is_better_champion, output_squash_for_cost,
    should_stop_early,
};
use crate::creature_round_trip_json::creature_round_trip_json;
use crate::creature_validate_json::creature_validate_json;
use crate::creature_validate_packed::creature_validate_packed;
use crate::depth::Wiring;
use crate::derivative::apply_derivative;
use crate::error::apply_calculate_error;
use crate::father_alignment::father_renames_indexed;
use crate::frozen_json::{check_frozen_structure_json, refit_frozen_json};
use crate::fused_error::apply_fused_error_distribution;
use crate::genetic_distance::genetic_compatibility_json;
use crate::gradient_depth::gradient_depth_json;
use crate::memetic_json::{memetic_history_json, restore_memetic_json};
use crate::mutate_turn_json::mutate_turn_json;
use crate::parent_choice::{
    AdvantageOptions, AdvantageShaping, FitnessRanking, ParentChoiceError, TournamentBounds,
    group_relative_advantages, most_diverse, shared_fitness, soft_compatibility_gate,
    tournament_size,
};
use crate::prune_json::{prune_neuron_json, prune_synapse_json};
use crate::range::{apply_get_range, apply_limit_range, apply_validate_range};
use crate::record_attribution::{RecordTopology, RecordTopologyInput};
use crate::safe_zone::{apply_safe_zone_adjustment, apply_safe_zone_adjustment_batch};
use crate::score_scan::{compute_score_components, scan_max_bias, scan_max_weight};
use crate::squash::{SquashType, apply_squash};
use crate::synthetic_connections::{
    UNTRAINED_THRESHOLD, synthetic_connections_json, untrained_connections,
};
use crate::training_config::training_config_json;
use crate::unsquash::apply_unsquash;
use crate::weighted_mse::validate_output_weights_json;

// ---------------------------------------------------------------------------
// Activation-function scalar shims — apply_* in Rust, no `apply_` in JS.
// ---------------------------------------------------------------------------

/// JS `squash(squash_type, value)` → `apply_squash(SquashType, f32)`.
#[wasm_bindgen(js_name = squash)]
pub fn wasm_squash(squash_type: u8, value: f32) -> f32 {
    apply_squash(SquashType::from(squash_type), value)
}

/// JS `unsquash(squash_type, activation, hint)`.
#[wasm_bindgen(js_name = unsquash)]
pub fn wasm_unsquash(squash_type: u8, activation: f32, hint: f32) -> f32 {
    apply_unsquash(SquashType::from(squash_type), activation, hint)
}

/// JS `derivative(squash_type, value)`.
#[wasm_bindgen(js_name = derivative)]
pub fn wasm_derivative(squash_type: u8, value: f32) -> f32 {
    apply_derivative(SquashType::from(squash_type), value)
}

/// JS `calculate_error(squash_type, current_activation, target_activation, current_value)`.
#[wasm_bindgen(js_name = calculate_error)]
pub fn wasm_calculate_error(
    squash_type: u8,
    current_activation: f32,
    target_activation: f32,
    current_value: f32,
) -> f32 {
    apply_calculate_error(
        SquashType::from(squash_type),
        current_activation,
        target_activation,
        current_value,
    )
}

/// JS `safe_zone_adjustment(squash_type, raw_input, error, weight)`.
#[wasm_bindgen(js_name = safe_zone_adjustment)]
pub fn wasm_safe_zone_adjustment(squash_type: u8, raw_input: f32, error: f32, weight: f32) -> f32 {
    apply_safe_zone_adjustment(SquashType::from(squash_type), raw_input, error, weight)
}

/// JS `safe_zone_adjustment_batch(squash_types, raw_inputs, error, weights)`.
#[wasm_bindgen(js_name = safe_zone_adjustment_batch)]
pub fn wasm_safe_zone_adjustment_batch(
    squash_types: &[u8],
    raw_inputs: &[f32],
    error: f32,
    weights: &[f32],
) -> Vec<f32> {
    apply_safe_zone_adjustment_batch(squash_types, raw_inputs, error, weights)
}

/// JS `fused_error_distribution(...)`.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = fused_error_distribution)]
pub fn wasm_fused_error_distribution(
    neuron_squash_type: u8,
    neuron_activation: f32,
    neuron_target_activation: f32,
    neuron_hint_value: f32,
    upstream_squash_types: &[u8],
    upstream_hint_values: &[f32],
    upstream_activations: &[f32],
    synapse_weights: &[f32],
) -> Vec<f32> {
    apply_fused_error_distribution(
        SquashType::from(neuron_squash_type),
        neuron_activation,
        neuron_target_activation,
        neuron_hint_value,
        upstream_squash_types,
        upstream_hint_values,
        upstream_activations,
        synapse_weights,
    )
}

// ---------------------------------------------------------------------------
// Range helpers — apply_* in Rust, no `apply_` in JS.
// ---------------------------------------------------------------------------

/// JS `get_range(squash_type) -> Float32Array of [low, high]`.
#[wasm_bindgen(js_name = get_range)]
pub fn wasm_get_range(squash_type: u8) -> Vec<f32> {
    let (low, high) = apply_get_range(SquashType::from(squash_type));
    vec![low, high]
}

/// JS `validate_range(squash_type, activation) -> boolean`.
#[wasm_bindgen(js_name = validate_range)]
pub fn wasm_validate_range(squash_type: u8, activation: f32) -> bool {
    apply_validate_range(SquashType::from(squash_type), activation)
}

/// JS `limit_range(squash_type, value) -> number`.
#[wasm_bindgen(js_name = limit_range)]
pub fn wasm_limit_range(squash_type: u8, value: f32) -> f32 {
    apply_limit_range(SquashType::from(squash_type), value)
}

// ---------------------------------------------------------------------------
// Score-scan tuple shims — return Float64Array.
// ---------------------------------------------------------------------------

/// JS `compute_score_components(weights, biases) -> Float64Array of length 4`.
#[wasm_bindgen(js_name = compute_score_components)]
pub fn wasm_compute_score_components(weights: &[f64], biases: &[f64]) -> Vec<f64> {
    let (total, count, max, second_max) = compute_score_components(weights, biases);
    vec![total, count as f64, max, second_max]
}

/// JS `scan_max_weight(weights, biases, exclude_idx, new_weight) -> Float64Array of [max, second_max]`.
#[wasm_bindgen(js_name = scan_max_weight)]
pub fn wasm_scan_max_weight(
    weights: &[f64],
    biases: &[f64],
    exclude_idx: usize,
    new_weight: f64,
) -> Vec<f64> {
    let (max, second_max) = scan_max_weight(weights, biases, exclude_idx, new_weight);
    vec![max, second_max]
}

/// JS `scan_max_bias(weights, biases, exclude_idx, new_bias) -> Float64Array of [max, second_max]`.
#[wasm_bindgen(js_name = scan_max_bias)]
pub fn wasm_scan_max_bias(
    weights: &[f64],
    biases: &[f64],
    exclude_idx: usize,
    new_bias: f64,
) -> Vec<f64> {
    let (max, second_max) = scan_max_bias(weights, biases, exclude_idx, new_bias);
    vec![max, second_max]
}

// ---------------------------------------------------------------------------
// The score formula (NEAT-AI#4303).
//
// `crate::score` owns the per-value magnitude penalty, its sum and the score
// formula; `crate::score_wire` takes the score's cached parts as a JS host
// holds them. Each shim renames one of them for JS and turns a refusal into a
// thrown `Error` carrying core's message, so NEAT-AI's `Score.ts` keeps no copy
// of the maths and no fallback: there is no sentinel value to check for.
// `neat-core/tests/score_wasm_abi.rs` drives the native functions behind these.
// ---------------------------------------------------------------------------

fn score_js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// JS `value_penalty(value) -> number`; throws on a negative or non-finite value.
#[wasm_bindgen(js_name = value_penalty)]
pub fn wasm_value_penalty(value: f64) -> Result<f64, JsError> {
    crate::score::value_penalty(value).map_err(score_js_error)
}

/// JS `magnitude_penalty(value) -> number`; the sign is ignored and infinities
/// are clamped, so it throws only on NaN.
#[wasm_bindgen(js_name = magnitude_penalty)]
pub fn wasm_magnitude_penalty(value: f64) -> Result<f64, JsError> {
    crate::score::magnitude_penalty(value).map_err(score_js_error)
}

/// JS `mean_magnitude_penalty(values: Float64Array) -> number`; non-finite
/// values are skipped, and no finite value answers 0. Never throws.
#[wasm_bindgen(js_name = mean_magnitude_penalty)]
pub fn wasm_mean_magnitude_penalty(values: &[f64]) -> f64 {
    crate::magnitude_penalty::mean_magnitude_penalty(values.iter().copied())
}

/// JS `sum_magnitude_penalties(weights: Float64Array, biases: Float64Array)
/// -> number`; weights then biases, left to right. Throws on NaN.
#[wasm_bindgen(js_name = sum_magnitude_penalties)]
pub fn wasm_sum_magnitude_penalties(weights: &[f64], biases: &[f64]) -> Result<f64, JsError> {
    crate::score::sum_magnitude_penalties(weights, biases).map_err(score_js_error)
}

/// JS `calculate_score(error, hidden_neuron_count, synapse_count,
/// squash_complexity_penalty, mean_value_penalty, growth_cost,
/// semantic_version?) -> number`; throws on an invalid error, count or cost term.
#[wasm_bindgen(js_name = calculate_score)]
pub fn wasm_calculate_score(
    error: f64,
    hidden_neuron_count: f64,
    synapse_count: f64,
    squash_complexity_penalty: f64,
    mean_value_penalty: f64,
    growth_cost: f64,
    semantic_version: Option<String>,
) -> Result<f64, JsError> {
    crate::score_wire::calculate_score_from_parts(
        error,
        hidden_neuron_count,
        synapse_count,
        squash_complexity_penalty,
        mean_value_penalty,
        growth_cost,
        semantic_version.as_deref(),
    )
    .map_err(score_js_error)
}

/// JS `magnitude_cost() -> number`: the multiplier of the mean magnitude
/// penalty in the complexity penalty.
#[wasm_bindgen(js_name = magnitude_cost)]
pub fn wasm_magnitude_cost() -> f64 {
    crate::score::MAGNITUDE_COST
}

// ---------------------------------------------------------------------------
// creature_validate — JSON in, JSON out (Issue #562).
//
// The whole ABI, and why it is JSON rather than a packed buffer, is documented
// on `crate::creature_validate_json`; this shim only renames it for JS. Both
// halves of the contract live in that native module so the boundary is covered
// by `cargo test` rather than only in a browser:
//
//   In:  { "creature": <CreatureExport>, "options"?: { neurons?, connections?,
//         feedbackLoop?, forwardOnly? } }
//        { "runtimeCreature": <RuntimeCreature>, "options"?: ... } — the
//        in-memory shape a host holds (NEAT-AI#3803); a request names exactly
//        one of the two creature keys
//   Out: { "ok": true,  "stats": { input, constant, hidden, output, connections } }
//        { "ok": false, "failure": { class, reason, message, neuronIndex,
//                                    synapseIndex, malformed } }
//
// Malformed input answers with `malformed: true` and a `MALFORMED_REQUEST:`
// message — the JSON twin of `topology_ops`' `MALFORMED_BUFFER` — because a
// panic here aborts the module and `catch_unwind` is unavailable on wasm.
// ---------------------------------------------------------------------------

/// JS `creature_validate(request: string) -> string`.
#[wasm_bindgen(js_name = creature_validate)]
pub fn wasm_creature_validate(request: &str) -> String {
    creature_validate_json(request)
}

// ---------------------------------------------------------------------------
// Whole-creature load and save (NEAT-AI#4452). The request, the response and
// why it cannot panic are in `creature_round_trip_json`.
// ---------------------------------------------------------------------------

/// JS `creature_round_trip(request: string) -> string`.
#[wasm_bindgen(js_name = creature_round_trip)]
pub fn wasm_creature_round_trip(request: &str) -> String {
    creature_round_trip_json(request)
}

// ---------------------------------------------------------------------------
// creature_validate_packed — packed buffer in, JSON out (NEAT-AI#3832).
//
// The same rules over the typed arrays a host already holds, because the JSON
// wire form costs more than the rules on a large creature: 850 KB and 3.5 ms
// of `JSON.stringify` before a rule has looked at anything, on a creature
// validated after every mutation, breed and discovery step. The layout, and
// why the buffer carries no strings, are documented on
// `crate::creature_validate_packed`; this shim only renames it for JS.
//
//   In:  the packed request buffer, and the memetic record as JSON ("" for a
//        creature carrying none)
//   Out: { "ok": true,  "stats": { input, constant, hidden, output, connections } }
//        { "ok": false, "detailRequired": true } — a rule was broken; ask
//        `creature_validate` for the class, reason and message
//        { "ok": false, "failure": { …, "malformed": true } } — the buffer was
//        never a request, which is never a verdict on the creature
// ---------------------------------------------------------------------------

/// JS `creature_validate_packed(request: Uint8Array, memetic: string) -> string`.
#[wasm_bindgen(js_name = creature_validate_packed)]
pub fn wasm_creature_validate_packed(request: &[u8], memetic: &str) -> String {
    creature_validate_packed(request, memetic)
}

// ---------------------------------------------------------------------------
// prune_neuron / prune_synapse — JSON in, JSON out (Issue #592).
//
// One Rust implementation, two entry surfaces. The rewrites themselves are
// `crate::prune_neuron` and `crate::prune_synapse`; `crate::prune_json` is the
// only wire form, and these shims rename it for JS — so nothing about pruning
// is decided on this side of the boundary and there is no second
// implementation to drift.
//
//   In:  { "creature": <CreatureExport>, "uuid": "h-1", "stats"?: { … } }
//        { "creature": <CreatureExport>,
//          "synapse": { "fromUUID": …, "toUUID": …, "type"?: … },
//          "stats"?: { … } }
//   Out: { "ok": true,  "creature": <CreatureExport>, "transform": "exact",
//          "passes": 2, "biasFolds": [ … ], "uncompensated": [ … ] }
//        { "ok": false, "failure": { "reason", "message", "malformed" } }
//
// `malformed: true` marks a payload that never reached the rewrite, led by
// `MALFORMED_REQUEST:` — the same convention `creature_validate` uses, and for
// the same reason: a panic here aborts the module and `catch_unwind` is
// unavailable on wasm.
//
// No scorer and no acceptance policy live here or in the native crate: a
// successful call answers with a valid creature and an honest `transform`
// label, and what to do with it is the caller's decision (Issue #587).
// ---------------------------------------------------------------------------

/// JS `prune_neuron(request: string) -> string`.
#[wasm_bindgen(js_name = prune_neuron)]
pub fn wasm_prune_neuron(request: &str) -> String {
    prune_neuron_json(request)
}

/// JS `prune_synapse(request: string) -> string`.
#[wasm_bindgen(js_name = prune_synapse)]
pub fn wasm_prune_synapse(request: &str) -> String {
    prune_synapse_json(request)
}

// ---------------------------------------------------------------------------
// check_frozen_structure / refit_frozen — JSON in, JSON out (NEAT-AI#4338).
//
// NEAT-AI's frozen-structure check and its refit lever live in
// `crate::frozen_topology`; `crate::frozen_json` is the wire form and these
// shims only rename it for JS. The request and answer shapes are documented
// on that module.
// ---------------------------------------------------------------------------

/// JS `check_frozen_structure(request: string) -> string`.
#[wasm_bindgen(js_name = check_frozen_structure)]
pub fn wasm_check_frozen_structure(request: &str) -> String {
    check_frozen_structure_json(request)
}

/// JS `refit_frozen(request: string) -> string`.
#[wasm_bindgen(js_name = refit_frozen)]
pub fn wasm_refit_frozen(request: &str) -> String {
    refit_frozen_json(request)
}

// Issue #779 — the canonical compaction pass, JSON in and JSON out. A translation
// over `crate::compact_creature`; the rules are the native primitives, not a second copy.
/// JS `compact_creature(request: string) -> string`.
#[wasm_bindgen(js_name = compact_creature)]
pub fn wasm_compact_creature(request: &str) -> String {
    compact_creature_json(request)
}

#[wasm_bindgen]
extern "C" {
    /// A JS `(creature: string) => string` scorer.
    #[wasm_bindgen(typescript_type = "(creature: string) => string")]
    pub type ScoreCallback;
    #[wasm_bindgen(method, structural, catch, js_name = call)]
    fn call_scorer(
        this: &ScoreCallback,
        this_arg: &JsValue,
        creature: &str,
    ) -> Result<JsValue, JsValue>;

    /// A JS `() => boolean` deadline poll.
    #[wasm_bindgen(typescript_type = "() => boolean")]
    pub type DeadlineCallback;
    #[wasm_bindgen(method, structural, catch, js_name = call)]
    fn call_deadline(this: &DeadlineCallback, this_arg: &JsValue) -> Result<JsValue, JsValue>;

    /// A JS `() => number` random source.
    #[wasm_bindgen(typescript_type = "() => number")]
    pub type RandomCallback;
    #[wasm_bindgen(method, structural, catch, js_name = call)]
    fn call_random(this: &RandomCallback, this_arg: &JsValue) -> Result<JsValue, JsValue>;

    /// A JS `() => string` source of UUIDs.
    #[wasm_bindgen(typescript_type = "() => string")]
    pub type UuidCallback;
    #[wasm_bindgen(method, structural, catch, js_name = call)]
    fn call_uuid(this: &UuidCallback, this_arg: &JsValue) -> Result<JsValue, JsValue>;

    /// A JS `(position: number) => number`: how alike a candidate and the mother are.
    #[wasm_bindgen(typescript_type = "(position: number) => number")]
    pub type CompatibilityCallback;
    #[wasm_bindgen(method, structural, catch, js_name = call)]
    fn call_compatibility(
        this: &CompatibilityCallback,
        this_arg: &JsValue,
        position: u32,
    ) -> Result<JsValue, JsValue>;

    /// Whatever a callback threw, read for its `message`.
    type ThrownError;
    ///
    /// `catch`: reading a property can run a getter or a Proxy trap, and either
    /// may throw. An uncaught throw here would escape the WASM call instead of
    /// answering the structured `SCORER_FAILED`.
    #[wasm_bindgen(method, structural, getter, catch)]
    fn message(this: &ThrownError) -> Result<JsValue, JsValue>;
}

/// The text of a thrown value: the string itself, else an `Error`'s `message`.
/// A value whose `message` read itself throws is named as such, never rethrown.
fn thrown_text(thrown: &JsValue) -> String {
    if let Some(text) = thrown.as_string() {
        return text;
    }
    if thrown.is_object() {
        match thrown.unchecked_ref::<ThrownError>().message() {
            Ok(message) => {
                if let Some(text) = message.as_string() {
                    return text;
                }
            }
            Err(_) => return UNREADABLE_MESSAGE.to_string(),
        }
    }
    NOT_A_STRING_OR_ERROR.to_string()
}

/// The `SCORER_FAILED` text for a thrown value that is neither a string nor an
/// `Error`. Pinned verbatim by the golden record.
const NOT_A_STRING_OR_ERROR: &str =
    "the scorer threw a value that is neither a string nor an Error";

/// The `SCORER_FAILED` text for a thrown object whose `message` accessor itself
/// throws. Pinned verbatim by the golden record.
const UNREADABLE_MESSAGE: &str = "the scorer threw an object whose message could not be read";

// Issue #895 — score-verified pruning, JSON in and JSON out, with the caller's scorer
// and deadline as JS callbacks. A translation over `crate::score_verified_prune_json_until`.
/// JS `score_verified_prune(request: string, scorer: (creature: string) => string,
/// expired: () => boolean) -> string`.
///
/// The scorer must return a JSON string. A scorer that throws answers
/// `SCORER_FAILED` carrying the thrown string or `Error.message` (an object whose
/// `message` accessor throws answers `SCORER_FAILED` too); one that
/// returns a non-string answers `SCORER_FAILED` too. A deadline callback that
/// throws, or answers a non-boolean, stops the search exactly as an expired
/// deadline does (`DEADLINE_EXCEEDED`, no creature, the caller keeps its own),
/// so it can never promote a result. Nothing here panics.
#[wasm_bindgen(js_name = score_verified_prune)]
pub fn wasm_score_verified_prune(
    request: &str,
    scorer: &ScoreCallback,
    expired: &DeadlineCallback,
) -> String {
    crate::compact_score_verified_json::score_verified_prune_json_until(
        request,
        |creature: &str| -> Result<String, String> {
            match scorer.call_scorer(&JsValue::UNDEFINED, creature) {
                Ok(value) => value.as_string().ok_or_else(|| {
                    "the scorer returned a non-string value; it must return a JSON string"
                        .to_string()
                }),
                Err(thrown) => Err(thrown_text(&thrown)),
            }
        },
        || match expired.call_deadline(&JsValue::UNDEFINED) {
            Ok(value) => value.as_bool().unwrap_or(true),
            Err(_) => true,
        },
    )
}

// ---------------------------------------------------------------------------
// A creature's turn to mutate, repair included (NEAT-AI#4453). The request, the
// response and why it cannot panic are in `mutate_turn_json`.
// ---------------------------------------------------------------------------

/// JS `mutate_creature_turn(request: string, random: () => number) -> string`: every
/// mutation of a creature's turn, and the repair after them, in one copy of it.
#[wasm_bindgen(js_name = mutate_creature_turn)]
pub fn wasm_mutate_creature_turn(request: &str, random: &RandomCallback) -> String {
    mutate_turn_json(request, || next_random(random))
}

fn next_random(random: &RandomCallback) -> Result<f64, String> {
    match random.call_random(&JsValue::UNDEFINED) {
        Ok(value) => value
            .as_f64()
            .ok_or_else(|| "the random source did not return a number".to_owned()),
        Err(thrown) => Err(thrown_text(&thrown)),
    }
}

/// What `breed` answers. JS reads `json` first: `synapses()` gives the numbers
/// away, and this with them. A caller that does not want these calls `free()`.
#[wasm_bindgen(js_name = BredChild)]
pub struct WasmBredChild(BredChild);

#[wasm_bindgen(js_class = BredChild)]
impl WasmBredChild {
    #[wasm_bindgen(getter)]
    pub fn json(&self) -> String {
        self.0.json.clone()
    }

    pub fn synapses(self) -> Vec<f64> {
        self.0.synapses
    }
}

/// JS `breed(request: string, mother_synapses: Float64Array, father_synapses:
/// Float64Array, random: () => number, uuid: () => string) -> BredChild`: the child
/// of two parents (NEAT-AI#4479). The request, the numbers, the response and why it
/// cannot panic are in `breed_json`.
#[wasm_bindgen(js_name = breed)]
pub fn wasm_breed(
    request: &str,
    mother_synapses: &[f64],
    father_synapses: &[f64],
    random: &RandomCallback,
    uuid: &UuidCallback,
) -> WasmBredChild {
    WasmBredChild(breed_json(
        request,
        mother_synapses,
        father_synapses,
        || next_random(random),
        || match uuid.call_uuid(&JsValue::UNDEFINED) {
            Ok(value) => value
                .as_string()
                .ok_or_else(|| "the source of UUIDs did not return a string".to_owned()),
            Err(thrown) => Err(thrown_text(&thrown)),
        },
    ))
}

// ---------------------------------------------------------------------------
// What a creature remembers of its changes (NEAT-AI#4490). Breeding and mutating
// keep the record themselves; these are the two uses of it outside them. The
// requests and responses are in `memetic_json`.
// ---------------------------------------------------------------------------

/// JS `restore_memetic(request: string) -> string`: the creature a memetic record
/// describes.
#[wasm_bindgen(js_name = restore_memetic)]
pub fn wasm_restore_memetic(request: &str) -> String {
    restore_memetic_json(request)
}

/// JS `memetic_history(record: string) -> string`: where a record's biases and
/// weights have been heading, and the ancestry of the generation after it.
#[wasm_bindgen(js_name = memetic_history)]
pub fn wasm_memetic_history(record: &str) -> String {
    memetic_history_json(record)
}

// ---------------------------------------------------------------------------
// Depth and training setup (NEAT-AI#4488).
//
// The three on depth run once a mutation, so they take columns, not a creature:
// `source_only`, 1 for an input or a constant; how many of the last neurons are
// outputs; and the ends of each connection. They throw when these do not make a
// `crate::depth::Wiring`.
// ---------------------------------------------------------------------------

fn wiring(source_only: &[u8], outputs: u32, from: &[u32], to: &[u32]) -> Result<Wiring, JsError> {
    Wiring::from_columns(source_only, outputs, from, to).map_err(|e| JsError::new(&e.to_string()))
}

/// JS `neuron_depths(source_only: Uint8Array, outputs, from: Uint32Array,
/// to: Uint32Array) -> Uint32Array`.
#[wasm_bindgen(js_name = neuron_depths)]
pub fn wasm_neuron_depths(
    source_only: &[u8],
    outputs: u32,
    from: &[u32],
    to: &[u32],
) -> Result<Vec<u32>, JsError> {
    let depths = wiring(source_only, outputs, from, to)?.depths();
    Ok(depths.into_iter().map(|depth| depth as u32).collect())
}

/// JS `serial_chains(source_only: Uint8Array, outputs, from: Uint32Array,
/// to: Uint32Array) -> Uint32Array`: for each chain, its first depth, how many
/// members it has, and those.
#[wasm_bindgen(js_name = serial_chains)]
pub fn wasm_serial_chains(
    source_only: &[u8],
    outputs: u32,
    from: &[u32],
    to: &[u32],
) -> Result<Vec<u32>, JsError> {
    let chains = wiring(source_only, outputs, from, to)?.serial_chains();
    let flat = chains
        .into_iter()
        .flat_map(|chain| [vec![chain.start_depth, chain.members.len()], chain.members].concat());
    Ok(flat.map(|number| number as u32).collect())
}

/// JS `layer_bucket(source_only: Uint8Array, outputs, from: Uint32Array,
/// to: Uint32Array, index) -> string`; throws when there is no such neuron.
#[wasm_bindgen(js_name = layer_bucket)]
pub fn wasm_layer_bucket(
    source_only: &[u8],
    outputs: u32,
    from: &[u32],
    to: &[u32],
    index: u32,
) -> Result<String, JsError> {
    let wiring = wiring(source_only, outputs, from, to)?;
    let index = index as usize;
    if index >= wiring.neurons() {
        return Err(JsError::new(&format!("there is no neuron {index}")));
    }
    Ok(wiring.layer_bucket(index).name().to_owned())
}

/// JS `synthetic_connections(request: string) -> string`.
#[wasm_bindgen(js_name = synthetic_connections)]
pub fn wasm_synthetic_connections(request: &str) -> String {
    synthetic_connections_json(request)
}

/// JS `untrained_connections(weights: Float64Array, threshold?) -> Uint32Array`.
#[wasm_bindgen(js_name = untrained_connections)]
pub fn wasm_untrained_connections(weights: &[f64], threshold: Option<f64>) -> Vec<u32> {
    let untrained = untrained_connections(weights, threshold.unwrap_or(UNTRAINED_THRESHOLD));
    untrained.into_iter().map(|index| index as u32).collect()
}

/// JS `gradient_depth(creature: string, samples: Float32Array, limit?) -> string`.
#[wasm_bindgen(js_name = gradient_depth)]
pub fn wasm_gradient_depth(creature: &str, samples: &[f32], limit: Option<u32>) -> String {
    gradient_depth_json(creature, samples, limit.map(|limit| limit as usize))
}

/// JS `training_config(options: string, random: () => number) -> string`.
#[wasm_bindgen(js_name = training_config)]
pub fn wasm_training_config(options: &str, random: &RandomCallback) -> String {
    training_config_json(options, || next_random(random))
}

/// JS `genetic_compatibility(mother: string, father: string) -> number`, each a
/// JSON array of hidden neurons' UUIDs; throws when one is not.
#[wasm_bindgen(js_name = genetic_compatibility)]
pub fn wasm_genetic_compatibility(mother: &str, father: &str) -> Result<f64, JsValue> {
    genetic_compatibility_json(mother, father).map_err(|error| JsValue::from_str(&error))
}

/// JS `father_renames(mother: string, mother_synapses: Float64Array, father:
/// string, father_synapses: Float64Array, location_threshold: number) -> string`,
/// each parent as [`father_renames_indexed`] has it; throws when one cannot be
/// read.
#[wasm_bindgen(js_name = father_renames)]
pub fn wasm_father_renames(
    mother: &str,
    mother_synapses: &[f64],
    father: &str,
    father_synapses: &[f64],
    location_threshold: f64,
) -> Result<String, JsValue> {
    father_renames_indexed(
        mother,
        mother_synapses,
        father,
        father_synapses,
        location_threshold,
    )
    .map_err(|error| JsValue::from_str(&error))
}

// ---------------------------------------------------------------------------
// Choosing parents (NEAT-AI#4480), as `parent_choice` has it. A candidate is its
// position, a missing score or answer is NaN, and no species is negative. What a
// callback throws is thrown again as it was; any other error is a string.
// ---------------------------------------------------------------------------

/// What a callback threw, kept until the choice that asked has stopped.
#[derive(Default)]
struct Thrown(RefCell<Option<JsValue>>);

impl Thrown {
    /// A callback's number. Without one it is NaN, which no choice goes on with.
    fn number(&self, answer: Result<JsValue, JsValue>) -> f64 {
        match answer {
            Ok(value) => value.as_f64().unwrap_or(f64::NAN),
            Err(thrown) => {
                self.0.replace(Some(thrown));
                f64::NAN
            }
        }
    }

    fn draw(&self, random: &RandomCallback) -> f64 {
        self.number(random.call_random(&JsValue::UNDEFINED))
    }

    fn compatibility(&self, compatibility: &CompatibilityCallback, position: usize) -> f64 {
        self.number(compatibility.call_compatibility(&JsValue::UNDEFINED, position as u32))
    }

    fn position(self, chosen: Result<usize, ParentChoiceError>) -> Result<u32, JsValue> {
        chosen.map(|position| position as u32).map_err(|error| {
            let thrown = self.0.into_inner();
            thrown.unwrap_or_else(|| JsValue::from_str(&error.to_string()))
        })
    }
}

/// JS `new FitnessRanking(scores: Float64Array)`: candidates ranked once, to
/// choose many parents from.
#[wasm_bindgen(js_name = FitnessRanking)]
pub struct WasmFitnessRanking(FitnessRanking);

#[wasm_bindgen(js_class = FitnessRanking)]
impl WasmFitnessRanking {
    /// Rank them; throws when there are none.
    #[wasm_bindgen(constructor)]
    pub fn new(scores: &[f64]) -> Result<WasmFitnessRanking, JsValue> {
        let ranking =
            FitnessRanking::new(scores).map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self(ranking))
    }

    /// The candidates, best first.
    pub fn order(&self) -> Vec<u32> {
        let order = self.0.order().iter();
        order.map(|&position| position as u32).collect()
    }

    /// See [`FitnessRanking::total`].
    pub fn total(&self) -> f64 {
        self.0.total()
    }

    /// See [`FitnessRanking::min`].
    pub fn min(&self) -> f64 {
        self.0.min()
    }

    /// See [`FitnessRanking::adjusted_total`].
    pub fn adjusted_total(&self) -> f64 {
        self.0.adjusted_total()
    }

    /// See [`FitnessRanking::power`].
    pub fn power(&self, power: f64, random: &RandomCallback) -> Result<u32, JsValue> {
        let thrown = Thrown::default();
        let chosen = self.0.power(power, &mut || thrown.draw(random));
        thrown.position(chosen)
    }

    /// See [`FitnessRanking::fitness_proportionate`].
    pub fn fitness_proportionate(&self, random: &RandomCallback) -> Result<u32, JsValue> {
        let thrown = Thrown::default();
        let chosen = self.0.fitness_proportionate(&mut || thrown.draw(random));
        thrown.position(chosen)
    }

    /// See [`FitnessRanking::tournament`].
    pub fn tournament(
        &self,
        size: u32,
        probability: f64,
        random: &RandomCallback,
    ) -> Result<u32, JsValue> {
        let thrown = Thrown::default();
        let mut draw = || thrown.draw(random);
        let chosen = self.0.tournament(size as usize, probability, &mut draw);
        thrown.position(chosen)
    }
}

/// JS `tournament_size(population, min_size?, exponent?, cap_fraction?) -> number`.
#[wasm_bindgen(js_name = tournament_size)]
pub fn wasm_tournament_size(
    population: u32,
    min_size: Option<u32>,
    exponent: Option<f64>,
    cap_fraction: Option<f64>,
) -> u32 {
    let default = TournamentBounds::default();
    let bounds = TournamentBounds {
        min_size: min_size.map_or(default.min_size, |size| size as usize),
        exponent: exponent.unwrap_or(default.exponent),
        cap_fraction: cap_fraction.unwrap_or(default.cap_fraction),
    };
    tournament_size(population as usize, &bounds) as u32
}

/// JS `shared_fitness(scores: Float64Array, species: Int32Array) -> Float64Array`;
/// throws when one is longer.
#[wasm_bindgen(js_name = shared_fitness)]
pub fn wasm_shared_fitness(scores: &[f64], species: &[i32]) -> Result<Vec<f64>, JsValue> {
    or_nan(shared_fitness(scores, &species_or_none(species)))
}

/// JS `group_relative_advantages(scores: Float64Array, species: Int32Array,
/// centred_rank: boolean, min_cohort_size?, eps?, clip?) -> Float64Array`; throws
/// when one array is longer. A centred rank has no `eps` or `clip`.
#[wasm_bindgen(js_name = group_relative_advantages)]
pub fn wasm_group_relative_advantages(
    scores: &[f64],
    species: &[i32],
    centred_rank: bool,
    min_cohort_size: Option<u32>,
    eps: Option<f64>,
    clip: Option<f64>,
) -> Result<Vec<f64>, JsValue> {
    let mut options = AdvantageOptions::default();
    if let Some(size) = min_cohort_size {
        options.min_cohort_size = size as usize;
    }
    if centred_rank {
        options.shaping = AdvantageShaping::CentredRank;
    } else if let AdvantageShaping::ZScore { eps: e, clip: c } = &mut options.shaping {
        *e = eps.unwrap_or(*e);
        *c = clip.unwrap_or(*c);
    }
    let species = species_or_none(species);
    or_nan(group_relative_advantages(scores, &species, &options))
}

fn species_or_none(species: &[i32]) -> Vec<Option<usize>> {
    species
        .iter()
        .map(|&key| usize::try_from(key).ok())
        .collect()
}

fn or_nan(answers: Result<Vec<Option<f64>>, ParentChoiceError>) -> Result<Vec<f64>, JsValue> {
    match answers {
        Ok(answers) => Ok(answers.iter().map(|a| a.unwrap_or(f64::NAN)).collect()),
        Err(error) => Err(JsValue::from_str(&error.to_string())),
    }
}

/// JS `soft_compatibility_gate(count, power, max_draws, random, compatibility) ->
/// number`.
#[wasm_bindgen(js_name = soft_compatibility_gate)]
pub fn wasm_soft_compatibility_gate(
    count: u32,
    power: f64,
    max_draws: u32,
    random: &RandomCallback,
    compatibility: &CompatibilityCallback,
) -> Result<u32, JsValue> {
    let thrown = Thrown::default();
    let chosen = soft_compatibility_gate(
        count as usize,
        power,
        max_draws as usize,
        &mut || thrown.draw(random),
        &mut |position| thrown.compatibility(compatibility, position),
    );
    thrown.position(chosen)
}

/// JS `most_diverse(count, compatibility) -> number`.
#[wasm_bindgen(js_name = most_diverse)]
pub fn wasm_most_diverse(
    count: u32,
    compatibility: &CompatibilityCallback,
) -> Result<u32, JsValue> {
    let thrown = Thrown::default();
    let mut compare = |position| thrown.compatibility(compatibility, position);
    let chosen = most_diverse(count as usize, &mut compare);
    thrown.position(chosen)
}

/// Check duplicate endpoint keys with the canonical ingestion grouping policy.
/// The host may skip JSON coalescing only when this answers false.
#[wasm_bindgen(js_name = has_duplicate_synapses_indexed)]
pub fn wasm_has_duplicate_synapses_indexed(
    from: &[u32],
    to: &[u32],
    roles: &[u8],
    if_targets: &[u32],
) -> Result<bool, JsValue> {
    crate::compact_duplicate_synapses::has_duplicate_synapses_indexed(from, to, roles, if_targets)
        .map_err(JsValue::from_str)
}

/// Fold observed constants through the canonical indexed batch implementation.
/// Arrays retain f64 values and avoid serialising a creature graph to JSON.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = fold_traced_constants_indexed)]
pub fn wasm_fold_traced_constants_indexed(
    input: u32,
    output: u32,
    biases: &[f64],
    squashes: &[u8],
    from: &[u32],
    to: &[u32],
    weights: &[f64],
    indices: &[u32],
    values: &[f64],
) -> Result<Vec<f64>, JsValue> {
    crate::compact_traced_constants::fold_traced_constants_indexed(
        input, output, biases, squashes, from, to, weights, indices, values,
    )
    .map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Apply discovery removal compensation to row views without graph cleanup.
/// Numeric buffers preserve NaN, infinities and signed zero; JSON holds labels.
#[wasm_bindgen(js_name = apply_remove_neuron_compensation_rows)]
pub fn wasm_apply_remove_neuron_compensation_rows(
    descriptor_json: &str,
    biases: &[f64],
    weights: &[f64],
    constant_deltas: &[f64],
    mean_activation: f64,
    delta_weight: f64,
) -> Result<Vec<f64>, JsValue> {
    crate::discovery_compensation_wire::apply_remove_neuron_compensation_rows_wire(
        descriptor_json,
        biases,
        weights,
        constant_deltas,
        mean_activation,
        delta_weight,
    )
    .map_err(|error| JsValue::from_str(&error))
}

// ---------------------------------------------------------------------------
// validate_output_weights — typed array in, JSON out (NEAT-AI#4339).
//
// The one output-weights rule (one weight per output, each finite and greater
// than zero) is `crate::weighted_mse::validate_output_weights`; this shim only
// renames its JSON twin for JS, so NEAT-AI keeps no numeric copy of the rule.
//
//   In:  the weights as a Float32Array, and the creature's output count
//   Out: { "ok": true }
//        { "ok": false, "kind": "wrongCount", "weights", "outputs", "message" }
//        { "ok": false, "kind": "notPositive", "index", "message" }
// ---------------------------------------------------------------------------

/// JS `validate_output_weights(weights: Float32Array, outputs: number) -> string`.
#[wasm_bindgen(js_name = validate_output_weights)]
pub fn wasm_validate_output_weights(weights: &[f32], outputs: u32) -> String {
    validate_output_weights_json(weights, outputs as usize)
}

// ---------------------------------------------------------------------------
// The cost contract (NEAT-AI#4487): `crate::cost`, renamed for JS.
//
// Every one takes the cost's name. Only `cost_record_error` needs a cost core
// knows; the others answer for a caller's own cost too.
// ---------------------------------------------------------------------------

/// JS `cost_facts(cost_name: string) -> string`: [`cost_facts_json`].
#[wasm_bindgen(js_name = cost_facts)]
pub fn wasm_cost_facts(cost_name: &str) -> String {
    cost_facts_json(cost_name)
}

/// JS `cost_record_error(cost_name, targets: Float32Array, outputs: Float32Array)
/// -> number`; throws when core cannot score the record.
#[wasm_bindgen(js_name = cost_record_error)]
pub fn wasm_cost_record_error(
    cost_name: &str,
    targets: &[f32],
    outputs: &[f32],
) -> Result<f64, JsError> {
    cost_record_error(cost_name, targets, outputs).map_err(|error| JsError::new(&error.to_string()))
}

/// JS `cost_finalise_mean(cost_name, error_sum, record_count) -> number`.
#[wasm_bindgen(js_name = cost_finalise_mean)]
pub fn wasm_cost_finalise_mean(cost_name: &str, error_sum: f64, record_count: f64) -> f64 {
    finalise_mean(cost_name, error_sum, record_count)
}

/// JS `cost_output_squash(cost_name, outputs) -> string | undefined`.
#[wasm_bindgen(js_name = cost_output_squash)]
pub fn wasm_cost_output_squash(cost_name: &str, outputs: f64) -> Option<String> {
    output_squash_for_cost(cost_name, outputs).map(str::to_string)
}

/// JS `cost_should_stop_early(error, target_error, cost_name) -> boolean`.
#[wasm_bindgen(js_name = cost_should_stop_early)]
pub fn wasm_cost_should_stop_early(error: f64, target_error: f64, cost_name: &str) -> bool {
    should_stop_early(error, target_error, cost_name)
}

/// JS `is_better_champion(candidate_score, best_score) -> boolean`.
#[wasm_bindgen(js_name = is_better_champion)]
pub fn wasm_is_better_champion(candidate_score: f64, best_score: f64) -> bool {
    is_better_champion(candidate_score, best_score)
}

// ---------------------------------------------------------------------------
// ErrorRecorder — typed arrays in, one flat table out (NEAT-AI#4417).
//
// Discovery records thousands of samples of one creature, so the topology
// crosses once, in the constructor, and each sample sends only its activations
// and targets. The walk is `crate::record_attribution`.
//
//   Out: four numbers per recorded neuron, in the order the walk met them:
//        index, value, 1 if it has an error (else 0), error
// ---------------------------------------------------------------------------

/// JS `new ErrorRecorder(...)`: one creature, ready to record samples.
#[wasm_bindgen(js_name = ErrorRecorder)]
pub struct WasmErrorRecorder {
    topology: RecordTopology,
}

#[wasm_bindgen(js_class = ErrorRecorder)]
impl WasmErrorRecorder {
    /// Pack a creature. The arrays are [`RecordTopologyInput`]'s fields.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        neuron_types: &[u8],
        squash_types: &[u8],
        biases: &[f64],
        range_low: &[f64],
        range_high: &[f64],
        inward_counts: &[u32],
        from: &[u32],
        weights: &[f64],
        roles: &[u8],
        output_count: u32,
    ) -> Result<WasmErrorRecorder, JsValue> {
        let topology = RecordTopology::new(&RecordTopologyInput {
            neuron_types,
            squash_types,
            biases,
            range_low,
            range_high,
            inward_counts,
            from,
            weights,
            roles,
            output_count: output_count as usize,
        })
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self { topology })
    }

    /// Record one sample.
    pub fn record(&self, activations: &[f32], expected: &[f32]) -> Result<Vec<f64>, JsValue> {
        let recorded = self
            .topology
            .record(activations, expected)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(recorded
            .iter()
            .flat_map(|entry| {
                [
                    entry.neuron as f64,
                    entry.value,
                    f64::from(u8::from(entry.error.is_some())),
                    entry.error.unwrap_or(0.0),
                ]
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Crate version shim.
// ---------------------------------------------------------------------------

/// JS `version() -> string` — returns the `neat-core` Cargo package version.
#[wasm_bindgen(js_name = version)]
pub fn wasm_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
