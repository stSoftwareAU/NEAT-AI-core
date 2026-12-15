# PR summary: remove `SquashType::Mean` (Issue #978)

Phase 3 of #975, the removal of the `MEAN` squash. Same shape as #832 and #833
for `HYPOT`, taken together for `MEAN`.

## What changed

- `SquashType::Mean` is deleted, with every arm that named it: `From<u8>`,
  `squash_name_from`, `squash_name`, `apply_squash`, derivative, error,
  `squash_profile`, the forward-pass arms in `network.rs` (including
  `process_mean_4way`) and the batch-scoring arm.
- Code 37 stays retired beside 35 and 36 in `RETIRED_SQUASH_CODES`. It now
  falls through `From<u8>` to `Identity` like them, and a network declaring it
  is still refused at load. `squash_name_for` reads it back as
  `UNKNOWN_SQUASH`.
- `is_aggregate` names three aggregates: `Minimum`, `Maximum`, `If`.
- `prune_cleanup` loses the `MEAN`-only rules: `MergeRule::Never`,
  `MeanCollision`, and the constant cap's `(n - 1) / n` rescale
  (`merge_onto_mean_rescaled`, #810). `prune_rewrite` and
  `zero_inward_activation` lose their `MEAN` rows.
- `weighted_sum_no_bias_simd`, its `_unchecked` form (wasm and native) and
  `scalar::weighted_sum_no_bias` are deleted. Only the `MEAN` arms called
  them, in core and in every family consumer's Develop.
- Every `#[allow(deprecated)] // #978` is gone.
- The `SquashType` doctests gain a retired-variant pair for `Mean`
  (`compile_fail` naming it, passing half naming `If`), and the `simd` module
  gains one for `weighted_sum_no_bias_simd` (passing half naming
  `weighted_sum_simd`).
- README, AGENTS.md, RELEASING.md (`0.44.0` entry) and the module docs no
  longer describe `MEAN` as live.

## Tests

Deleted, each about `MEAN` or its kernel alone:

- `backprop_aggregates::mean_trains_every_inward_link`: the rule that a
  `MEAN` trains every inward link has no subject left.
- `creature::roundtrip::the_mean_variant_no_longer_roundtrips_through_name_helpers`:
  it pinned the one exception to the name round trip, which the variant's
  removal closes. `retired_squash_names_are_rejected` still proves `"MEAN"`
  is refused.
- `simd_weighted_sums::test_weighted_sum_no_bias_empty` and
  `test_weighted_sum_no_bias_basic`: they tested the deleted kernel.
- `simd_native::tests::weighted_sum_no_bias_simd_matches_scalar`: the same.

Moved off `Mean` onto a live aggregate, meaning unchanged:

- `backprop_aggregates`: `aggregate_chain` hidden 4 is `MINIMUM(1,2)` (0.1,
  so hidden 3 still wins the output); `mixed_creature` neuron 6 is `MAXIMUM`.
- `prune_rewrite::tests::a_replacement_whose_clamp_moved_is_refused` uses
  `MAXIMUM`.

Narrowed to the live set:

- `prune_rewrite` rule table and sweep (three aggregates), `prune_synapse`'s
  two clamp tests, `aggregate_squash_set` (sweep stops at 34, three
  aggregates), `squash_profile_parity` (sweep of 35 codes).
- The SIMD tests (`simd_scalar_layer`, `simd_public_bounds`,
  `simd_chunk_walk_scaffold`, `simd_weighted_sums`) drop their no-bias halves
  and keep the `weighted_sum` ones. The chunk-walk tail test reads the tail
  through `scalar::weighted_sum` at bias `0.0`, which is the same sum.

The refusal tests are unchanged: `common/retired_squash.rs`, the
`RETIRED_RECORDS` fixtures, `the_loaders_refuse_retired_squash_codes_35_to_37`
and `retired_squash_codes_read_back_as_the_unknown_name` still prove `MEAN`
and code 37 are refused.

## Consumers

No registered consumer calls the no-bias kernels. NEAT-AI-Ockham names
`SquashType::Mean` in `ockham/src/scan.rs` on Develop and must move off it
(its PR 332) before this lands; the downstream gate fails on Ockham until
then.
