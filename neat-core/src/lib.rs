//! Shared computation library for NEAT-AI neural network operations.
//!
//! This crate contains the core neural network logic extracted from the
//! `wasm_activation` crate. Native targets omit `wasm-bindgen`; on the
//! **wasm target family** (`wasm32-unknown-unknown` *and*
//! `wasm64-unknown-unknown`, Issue #541), `accumulate` exports use
//! `wasm-bindgen` behind `cfg_attr` so the same sources build for CLI tools and
//! both WASM address sizes.
//!
//! Issue #1964 - Extract shared Rust library crate from wasm_activation.

// Issue #541 - `core::arch::wasm64` is unstable (`simd_wasm64`,
// rust-lang/rust#90599). `wasm64-unknown-unknown` is a Tier 3 target that
// already requires nightly + `-Z build-std`, so enabling the feature there
// costs the stable wasm32 and native builds nothing: the attribute is inert
// unless `target_arch = "wasm64"`.
#![cfg_attr(target_arch = "wasm64", feature(simd_wasm64))]

// Core computation modules
pub mod accumulate;
pub mod backprop_signal;
pub mod batch_scoring;
pub mod breed_json;
pub mod compact_aggregate_dominance;
pub mod compact_aggressive_prune;
pub mod compact_backward_synapse;
// Issue #814 - the role-typed IF exactness probe; crate-internal, reached through
// `compact_creature` and `merge_shared_signature_neurons`.
pub mod compact_affine_squash;
pub mod compact_aggregate_bypass;
mod compact_behaviour_guard;
pub mod compact_complement_bypass;
pub mod compact_constant_fold;
pub mod compact_constant_merge;
pub mod compact_creature;
pub mod compact_creature_json;
pub mod compact_dead_subgraphs;
pub mod compact_duplicate_synapses;
pub mod compact_exact_zero;
pub mod compact_flat_squash;
mod compact_fold_index;
pub mod compact_identity_chain;
pub mod compact_identity_target;
pub mod compact_if_collapse;
mod compact_memetic_json;
pub mod compact_observed_constants;
pub mod compact_observed_range;
mod compact_orphan_activation;
pub mod compact_parallel_bridge;
pub mod compact_recorded_f32;
pub mod compact_remove_neuron;
pub mod compact_saturated_input;
#[cfg(test)]
mod compact_saturated_input_differential;
pub mod compact_score_verified;
pub mod compact_score_verified_json;
pub mod compact_signature_merge;
pub mod compact_simplify;
pub mod compact_simplify_large_weights;
pub mod compact_smooth_deletion;
pub mod compact_tags;
pub mod compact_target_transforms;
pub mod compact_traced_constants;
pub mod compact_unity_constant;
pub mod compact_unused_choice;
pub mod compact_unused_tags;
mod compact_whole;
pub mod compact_zero_weight;
pub mod condition_quantise;
// Issue #996 — the family corpus identity and streaming reader; file IO, so native only.
#[cfg(not(target_family = "wasm"))]
pub mod corpus;
pub mod cost;
pub mod creature;
pub mod creature_load;
mod creature_memetic_wire;
pub mod creature_round_trip_json;
pub mod creature_type;
pub mod creature_validate;
pub mod creature_validate_json;
pub mod creature_validate_packed;
pub mod creature_validate_runtime;
pub mod crossover;
pub mod decision_tree;
pub mod depth;
pub mod derivative;
pub mod discovery_compensation;
pub mod discovery_compensation_wire;
pub mod elastic_distribution;
pub mod error;
// stSoftwareAU/NEAT-AI#4296 — exact value-space error past the minimum of Swish, Mish and GELU.
mod falling_branch;
pub mod father_alignment;
pub mod first_creature;
pub mod float_format;
// Issue #999 — shared creature-JSON test builders, behind `test-fixtures`.
#[cfg(any(test, feature = "test-fixtures"))]
pub mod fixtures;
pub mod frozen_json;
pub mod frozen_topology;
pub mod fused_error;
pub mod genetic_distance;
pub mod gradient_depth;
pub mod if_graft;
// Issue #999 — incumbent loading, checksum and creature equivalence; file IO, so native only.
#[cfg(not(target_family = "wasm"))]
pub mod incumbent;
pub mod js_json;
pub mod loss;
pub mod magnitude_outlier_repair;
pub mod magnitude_penalty;
pub mod memetic;
pub mod memetic_json;
pub mod mutate;
pub mod mutate_turn_json;
pub mod network;
pub mod parallel_scoring;
pub mod parent_choice;
pub mod propagate_layout;
pub mod prune_cleanup;
pub mod prune_corpus_if;
pub mod prune_fixtures;
pub mod prune_json;
pub mod prune_neuron;
pub mod prune_rewrite;
pub mod prune_synapse;
pub mod range;
pub mod reachability;
pub mod record_attribution;
pub mod safe_zone;
pub mod score;
pub mod score_scan;
pub mod score_wire;
pub mod simd;
pub mod squash;
// Issue #673 — crate-internal: the one declarative per-variant data list behind
// `range` and `safe_zone`. Not part of the published surface.
mod squash_profile;
pub mod squash_simd;
pub mod squash_trial;
pub mod synapse_type;
pub mod synthetic_connections;
pub mod target_removal;
pub mod topological_backprop;
pub mod topology_export;
pub mod topology_invariants;
pub mod topology_ops;
pub mod training_bin_stream;
pub mod training_config;
pub mod training_data;
pub mod training_state;
pub mod unsquash;
pub mod weighted_mse;

// Issue #36 — WASM-only `#[wasm_bindgen]` shims that wrap apply_* helpers
// and tuple returns. Native targets do not see this module.
#[cfg(target_family = "wasm")]
pub mod wasm_exports;

// Issue #541 — one home for the `core::arch::wasm32` / `core::arch::wasm64`
// split, so both wasm SIMD kernels reach the SIMD128 intrinsics by one path.
#[cfg(target_family = "wasm")]
pub mod wasm_arch;

// Re-export key types for convenience
pub use breed_json::{BredChild, breed_json};
pub use creature::{
    CreatureError, CreatureExport, MemeticExport, MemeticWeightExport, MemeticWeightRowExport,
    MemeticWeights, NeuronExport, SynapseExport, compile_creature, creature_to_json,
    creature_to_json_pretty, parse_creature_json, parse_squash_name, parse_synapse_type,
    squash_name_from, synapse_type_name_from, validate_creature_width,
    validate_no_duplicate_synapses,
};
// NEAT-AI#4452 — the whole creature: load, check, change and save with nothing lost.
pub use creature_load::{CreatureLoadError, LoadOptions, LoadReport};
pub use creature_round_trip_json::creature_round_trip_json;
pub use creature_type::{Creature, Tags};
pub use js_json::{JsonObject, JsonValue};
// NEAT-AI#4488 — how deep each neuron is, and what a training run is set up with.
pub use depth::{LayerBucket, SerialChain, Wiring, WiringError};
pub use gradient_depth::{
    GradientDepthBucket, GradientDepthError, GradientDepthProfile, SerialChainProfile,
    ZeroGradientCause, gradient_depth_json, probe_gradient_depth,
};
pub use synthetic_connections::{
    SyntheticConnections, synthetic_connections, synthetic_connections_json, untrained_connections,
};
pub use training_config::{
    GradientOrthogonalisation, TrainingConfig, TrainingConfigError, TrainingOptions,
    training_config_json,
};
// NEAT-AI#4478 — the father neurons that take a mother neuron's name.
pub use father_alignment::father_renames;
// NEAT-AI#4477 — how alike two parents are.
pub use genetic_distance::genetic_compatibility;
// NEAT-AI#4490 — what a creature remembers of the changes that made it better.
pub use memetic::{MemeticMomentum, Momentum, RestoreError, memetic_momentum, next_ancestry};
pub use memetic_json::{memetic_history_json, restore_memetic_json};
// Issue #1148 — the first creature of a run, with the caller's random numbers.
pub use first_creature::{Layer, Layers, ProblemHints};
// NEAT-AI#4453 — one random change to a creature, with the caller's random numbers.
pub use mutate::{
    FanIn, Mutation, MutationError, MutationOperator, MutationOptions, NeuronRole, Regularisation,
    Resquash, RoleEffect, SquashEffect,
};
pub use mutate_turn_json::mutate_turn_json;

// Issue #559 — the shared creature-validation contract.
pub use creature_validate::{
    FailureClass, ValidateOptions, ValidationFailure, ValidationStats, creature_validate,
    validate_synapse_and_memetic_rules,
};
// Issue #562 — the JSON ABI the same rules cross the WASM boundary on.
pub use creature_validate_json::{
    MALFORMED_REQUEST, MAX_REQUEST_NEURONS, ValidateResponse, ValidationFailureJson,
    ValidationStatsJson, creature_validate_json,
};
// NEAT-AI#3832 — the packed ABI the same rules cross the boundary on when the
// creature is large enough for the JSON wire form to dominate the rules.
pub use creature_validate_packed::{
    ENDPOINT_NONE, KIND_OTHER, PACKED_HEADER_BYTES, PACKED_MAGIC, PACKED_VERSION,
    PackedValidateResponse, SQUASH_UNKNOWN, creature_validate_packed, encode_packed_request,
    packed_request_len, squash_code_for,
};
// NEAT-AI#3803 — the runtime creature shape a host holds in memory.
pub use creature_validate_runtime::{
    RuntimeCreature, RuntimeNeuron, RuntimeSynapse, creature_validate_runtime,
};
// NEAT-AI-Lamarck #320 — shared IF-condition quantisation convention.
pub use condition_quantise::{
    CONDITION_QUANTISE_FACTORS, CONDITION_QUANTISE_SCHEME, condition_terms, normalised_condition,
    on_condition_grid, round_to_condition_grid, validate_condition_factor,
};
// Issue #555 — canonical IF decision-tree fixtures and the graft helper.
pub use decision_tree::{
    DecisionCase, depth2_tree_creature, linear_base_creature, residual_correction_creature,
    stump_creature,
};
pub use if_graft::{
    GraftEdge, GraftError, IfCorrectionSpec, IfNodeSpec, RelaySpec, graft_if_correction,
    graft_if_node, graft_if_nodes, graft_if_tree, graft_relay_node, sort_synapses_canonically,
    validate_creature_topology,
};
pub use network::{CompiledNetwork, NetworkError, NeuronData, SynapseData, hot_synapse_soa};
// Issue #779 — IDENTITY relay fold and backward-synapse removal from the safe compact pass.
pub use compact_backward_synapse::{BackwardSynapseRemoval, remove_backward_synapses};
pub use compact_identity_chain::{IdentityChainFold, fold_identity_chain};
pub use compact_identity_target::{
    IdentityBypass, IdentityTargetCollapse, IdentityTargetError, collapse_identity_target,
};
pub use compact_target_transforms::{
    AffineAbsorption, AffineTargetMerge, TargetTransformError, ablate_mean_target,
    merge_affine_target, substitute_constant_target,
};
pub use target_removal::{
    IdentityRemoval, TargetRemoval, TargetRemovalError, remove_by_identity_collapse,
    remove_by_mean_ablation,
};
// Issue #777 — exact parallel-bridge merging from the safe compact pass.
pub use compact_parallel_bridge::{
    ParallelBridgeMerge, ParallelBridgeMergeError, merge_parallel_bridges,
};
// Issue #847 — signature merge of hidden neurons sharing inward sources (part of #811).
pub use compact_signature_merge::{
    SignatureMerge, SignatureMergeError, merge_shared_signature_neurons,
};
// Issue #778 — speculative low-weight pruning (the aggressive compact pass).
pub use compact_aggressive_prune::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, AggressivePrune, AggressivePruneError, aggressive_prune,
};
// Issue #778 — bias-fold removal of one hidden neuron (the tag-free branch of `compactUnused`).
pub use compact_remove_neuron::{RemoveNeuronError, remove_neuron_by_bias_fold};
// Issue #778 — constant-branch removal (the `useConstant` arm of `removeNeuron`), over the bias fold.
pub use compact_unity_constant::{NeuronRemoval, NeuronRemovalError, UnitySlot, remove_neuron};
// Issue #778 — neuron choice for `compactUnused`: the selection loop over the trace statistics.
pub use compact_unused_choice::{
    NeuronTraceStats, UnusedChoiceError, UnusedNeuronCandidate, UnusedNeuronChoice,
    VisitOrderFault, choose_unused_neuron,
};
pub use compact_unused_tags::{
    CompactUnusedPassTags, NEWBORN_GRACE_TAG, NewbornGraceAgeing, age_newborn_grace,
    compact_unused_pass_tags, newborn_grace_remaining,
};
// Issue #778 — large-weight rescaling for homogeneous squashes, and the magnitude penalty it uses.
pub use compact_simplify_large_weights::{
    McmcAcceptance, SimplifiedLargeWeights, simplify_large_weights, weight_bias_penalty,
};
pub use magnitude_outlier_repair::{OutlierRepairError, pick_outlier, shrink_outlier};
pub use magnitude_penalty::{
    MAGNITUDE_DECADE_CAP, MAX_SAFE_MAGNITUDE, MagnitudePenaltyError, magnitude_penalty,
    mean_magnitude_penalty,
};
// Issue #777 — exact zero-weight synapse pruning from the safe compact pass;
// Issue #893 — the role-aware exact-zero rule and its producer decision.
pub use compact_zero_weight::{
    NarrowZeroWeightOptions, ZeroEdgeSource, ZeroWeightPrune, prune_zero_weight_synapses,
    prune_zero_weight_synapses_with, redundant_zero_role_edges, redundant_zero_role_edges_with,
};
// Issue #967 — the narrow exact-zero finalisation mode behind the `exactZero`
// compact ABI mode (NEAT-AI #4266).
pub use compact_exact_zero::{ExactZeroFinalise, finalise_exact_zero};
// NEAT-AI#4491 — both of the above on a whole creature.
pub use compact_whole::SmallerCreatures;
// Issue #777 — exact COMPLEMENT bypass from the safe compact pass.
pub use compact_complement_bypass::{ComplementBypass, bypass_complement};
// Issue #777 — exact transitive constant folding from the safe compact pass.
pub use compact_constant_fold::{ConstantFold, fold_constants};
pub use compact_observed_constants::{
    ObservedConstant, ObservedConstantError, ObservedFoldReport, ObservedFoldScoreError,
    fold_observed_constants, score_observed_constants,
};
// Issue #902 — drop a MINIMUM/MAXIMUM input that never changes the aggregate,
// and the caller range evidence other corpus-dependent rewrites can reuse.
pub use compact_aggregate_bypass::{
    AffineComposition, AggregateBypass, AggregateBypassError, AggregateBypassScope,
    BypassedAggregate, bypass_single_input_aggregates, compose_affine,
};
// Issue #906 — bypass squashes proven affine on caller-supplied ranges.
pub use compact_affine_squash::{
    AffineSquashBypass, AffineSquashError, BypassedAffineSquash, bypass_affine_squashes,
};
pub use compact_aggregate_dominance::{
    AggregateDominanceDrop, AggregateDominanceError, AggregateDominanceReport,
    AggregateDominanceScoreError, AggregateTrace, DroppedAggregateInput,
    drop_dominated_aggregate_inputs, score_dominated_aggregate_inputs,
};
pub use compact_flat_squash::{FlatSquashError, fold_flat_squashes};
pub use compact_observed_range::{ObservedRange, ObservedRangeError, validate_observed_ranges};
pub use compact_saturated_input::{
    DroppedSaturatedInput, SaturatedInputDrop, SaturatedInputError, drop_saturated_inputs,
};
// Issue #779 — exact constant-condition IF collapse from the safe compact pass.
pub use compact_if_collapse::{IfCollapse, collapse_constant_if};
// Issue #779 — exact redundant-constant merge from the safe compact pass.
pub use compact_constant_merge::{
    CANONICAL_CONSTANT_BIAS, CANONICAL_CONSTANT_UUIDS, ConstantMerge, merge_redundant_constants,
};
// Issue #779 — the one canonical compaction entry point over the ported primitives.
pub use compact_creature::{
    COMPACT_SOURCE_REVISION, CompactError, CompactMode, CompactOptions, CompactOutcome,
    CompactProvenance, CompactReport, CompactRule, CompactStep, CompactVariants,
    TraceDependentPass, compact_creature, compact_creature_until, compact_creature_variants_until,
    compact_creature_with_mcmc_until, compact_creature_with_tags_until,
};
pub use compact_creature_json::compact_creature_json;
// Issue #895 — score-verified speculative pruning driven by a caller-owned scorer.
pub use compact_score_verified::{
    CandidateScore, ScoreVerifiedError, ScoreVerifiedOptions, ScoreVerifiedReport,
    SynapseContribution, score_verified_prune, score_verified_prune_ranked,
};
pub use compact_score_verified_json::{score_verified_prune_json, score_verified_prune_json_until};
// Issue #917 — one uncompensated smooth-synapse deletion per candidate.
pub use compact_smooth_deletion::{
    SKIPPED_WEIGHT_BAND_HIGH, SKIPPED_WEIGHT_BAND_LOW, SmoothDeletionError, SmoothDeletionReport,
    SmoothDeletionScoreError, SmoothSynapseDeletion, SourceRange, delete_smooth_synapse,
    propose_smooth_synapse_deletions, score_smooth_synapse_deletions,
};
// Issue #589 — the canonical fixed-point cleanup every prune operation reuses.
pub use prune_cleanup::{
    CleanupError, CleanupOptions, CleanupOutcome, IfRepair, MAX_NET_NEW_SYNAPSES_PER_SPLICE,
    MAX_SUPPORT_CONSTANTS, SUPPORT_CONSTANT_BIAS, StaticIfRewrite, SynapseKey, cleanup_creature,
    cleanup_creature_with,
};
// Issue #898 — flatten an `IF` whose condition the corpus decides.
pub use prune_corpus_if::{CorpusIfError, flatten_corpus_decided_ifs};
// Issue #588 — the TypeScript pruning behaviour, captured as parity fixtures.
pub use prune_fixtures::{PRUNE_PARITY_CASES, PruneCase, PruneRequest};
// Issue #590 — hidden-neuron pruning with optional statistical compensation.
pub use prune_neuron::{
    BiasFold, ProtectedKind, ProxyStats, PruneError, PruneResult, PruneStats, TransformClass,
    UncompensatedReason, UncompensatedTarget, WeightShare, prune_neuron,
};
// Issue #964 — frozen topology.
pub use frozen_topology::{
    FrozenCheck, FrozenRefitError, FrozenRefitTarget, FrozenTopologyError, check_frozen_structure,
    check_frozen_topology, has_frozen, refit_frozen, refit_frozen_synapse,
};
// NEAT-AI#4338 — the frozen structure rule's JSON ABI.
pub use frozen_json::{check_frozen_structure_json, refit_frozen_json};
// Issue #918 — Intelligent Design squash trial and paired-error verdict.
pub use squash_trial::{
    NotComparable, ScoreContext, ScoredError, SquashTrial, SquashTrialError, TrialEvidence,
    TrialVerdict, classify_trial, squash_trial,
};
// Ockham #197 — the point-wise rewrite of an aggregate a cut left with one edge.
pub use prune_rewrite::SquashConversion;
// Issue #591 — synapse pruning with typed-role and `IF`-aware rewrites.
pub use prune_synapse::prune_synapse;
// Issue #592 — the JSON ABI both the native and the WASM surface answer on.
pub use prune_json::{
    BiasFoldJson, PruneFailureJson, PruneResponse, SquashConversionJson, StaticIfJson,
    SynapseKeyJson, UncompensatedJson, WeightShareJson, prune_neuron_json, prune_synapse_json,
};
// The parity record is native-only test scaffolding, so it is not part of the
// surface the published wasm bundle carries.
#[cfg(not(target_family = "wasm"))]
pub use prune_json::{GOLDEN_PATH, PruneGoldenCase, PruneOp, prune_golden_cases, run_golden_case};
pub use squash::SquashType;
pub use synapse_type::SynapseType;
pub use training_data::{
    SeekingRecordReader, TrainingDataConfig, TrainingDataError, TrainingDataIterator,
    TrainingRecord, find_bin_files, read_dir as read_training_dir, read_file as read_training_file,
    write_dir as write_training_dir,
};

// Re-export core functions
#[allow(deprecated)]
// Issue #930 phase 1: the legacy sentinel entry points stay re-exported until the consumers migrate.
pub use accumulate::{
    AccumulateBatchError, AccumulateField, accumulate_bias_batch_4way,
    accumulate_bias_batch_4way_checked, accumulate_bias_batch_8way,
    accumulate_bias_batch_8way_checked, accumulate_weight_batch_4way,
    accumulate_weight_batch_4way_checked, accumulate_weight_batch_8way,
    accumulate_weight_batch_8way_checked, calculate_bias, calculate_bias_batch_4way_checked,
    calculate_weight, calculate_weight_batch_4way_checked,
};
pub use backprop_signal::{
    BackpropConfig, BiasSignal, LearningRateStrategy, LearningSignal, WeightSignal,
};
// NEAT-AI#4487 — the one cost contract: names, tasks, dataset figures, stopping.
pub use cost::{CostError, CostKind, TaskDescriptor};
pub use derivative::apply_derivative;
#[allow(deprecated)]
// Issue #930 phase 1: the legacy sentinel entry point stays re-exported until the consumers migrate.
pub use elastic_distribution::distribute_elastic_error;
pub use elastic_distribution::{
    ElasticDistributionError, ElasticFallback, apply_distribute_elastic_error_checked,
    apply_distribute_elastic_error_counted,
};
pub use error::apply_calculate_error;
pub use float_format::{format_g, trim_trailing_zeros_and_dot};
#[allow(deprecated)]
// Issue #930 phase 1: the legacy sentinel entry point stays re-exported until the consumers migrate.
pub use fused_error::apply_fused_error_distribution;
pub use fused_error::{
    FusedDistributionError, apply_fused_error_distribution_checked,
    apply_fused_error_distribution_counted,
};
pub use loss::{
    categorical_error_sum_batch_packed, cross_entropy_record, cross_entropy_sum_batch_packed,
    hinge_record, hinge_sum_batch_packed, mae_record, mae_sum_batch_packed, mape_record,
    mape_sum_batch_packed, mse_mean_record, mse_mean_streaming, mse_record, mse_sum_batch_packed,
    msle_record, msle_sum_batch_packed,
};
pub use propagate_layout::{
    NeuronTemplate, PropagateLayout, SparseSelection, SynapseTemplate, select_sparse,
};
pub use range::{
    apply_get_range, apply_limit_range, apply_limit_range_bounds, apply_validate_range,
};
pub use safe_zone::{apply_safe_zone_adjustment, apply_safe_zone_adjustment_batch};
pub use score_scan::{compute_score_components, scan_max_bias, scan_max_weight};
pub use squash::apply_squash;
pub use topological_backprop::{
    NEURON_TYPE_CONSTANT, NEURON_TYPE_HIDDEN, NEURON_TYPE_INPUT, NEURON_TYPE_OUTPUT, NeuronInput,
    NeuronType, PropagateError, PropagateFallbackCounts, PropagateInput, PropagateOutcome,
    PropagateOutput, StandardOutcome, SynapseDelta, SynapseInput,
    propagate_topological_loop_with_roles,
};
pub use topology_export::{NodeKind, squash_name, synapse_type_name, to_dot, to_topology_json};
pub use topology_ops::{
    BACKWARD_CONNECTION, DUPLICATE_CONNECTION, SELF_CONNECTION, SORT_ERROR_FROM, SORT_ERROR_TO,
    SORT_ERROR_TYPE, STRUCTURAL_BIAS_NOT_FINITE, STRUCTURAL_CONSTANT_HAS_INWARD,
    STRUCTURAL_HIDDEN_NO_INWARD, STRUCTURAL_HIDDEN_NO_OUTWARD, STRUCTURAL_IF_MISSING_CONDITION,
    STRUCTURAL_IF_MISSING_NEGATIVE, STRUCTURAL_IF_MISSING_POSITIVE, STRUCTURAL_IF_TOO_FEW_INWARD,
    STRUCTURAL_SYNAPSE_TARGETS_INPUT, STRUCTURAL_VALID, VALID, compute_reverse_topological_order,
    detect_cycles, scan_available_connections, structural_error_message, topology_error_message,
    validate_structural_integrity, validate_topology, validate_topology_batch,
    validate_topology_typed,
};
pub use training_state::{
    accumulate_bias_persistent_4way, accumulate_bias_persistent_8way,
    accumulate_weight_persistent_4way, accumulate_weight_persistent_8way, free_training_state,
    init_training_state, read_all_neuron_state, read_all_synapse_state, read_neuron_state,
    read_synapse_state, reset_training_state,
};
pub use unsquash::apply_unsquash;
pub use weighted_mse::{
    OutputWeightsError, validate_output_weights, validate_output_weights_json, weighted_mse_record,
    weighted_mse_sum_batch_packed,
};
