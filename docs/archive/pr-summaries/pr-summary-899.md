# Fold synapses from caller-observed constant inputs (Issue #899)

## Summary

This PR adds `fold_observed_constants`
(`neat-core/src/compact_observed_constants.rs`). It folds synapses from
observation inputs that the caller has proven take one value on every record of
the corpus it scores. The work runs through the existing structural constant
fold in `neat-core/src/compact_constant_fold.rs`, not a second implementation:

- A nonzero value is folded as `weight · value` into the bias of a non-aggregate
  consumer, and the edge is dropped.
- A zero value drops the edge.
- A zero value also drops surplus role edges into an `IF`.
- `MINIMUM`, `MAXIMUM` and `MEAN` targets keep every observed edge.
- A hidden neuron whose remaining sources are observed inputs and constants
  becomes constant at its forward-pass f32 value and folds onward. This is the
  upstream cascade from the first owner comment.

Plain `fold_constants` is unchanged and still never treats an observation as
constant.

Three rewrites from the issue's production evidence and comments are not
delivered. They are listed under Acceptance Criteria. Part of #899.

## Spec

### Intent and Rationale

- The caller measures the corpus, and core folds only the values it is given.
  Core never scans a corpus, and an observation is constant only for the call
  that receives it, so a creature is never rewritten as if an input were
  globally constant.
- Observed inputs are added to the existing fold's value map and producer list.
  This means the same consumer rules apply unchanged: untyped edges only, no
  aggregate targets, the back-edge boundary, and the IF-condition and
  discontinuous-squash decision guard. The forward-pass value read and producer
  removal are reused too, as the issue asks.
- For the forward-pass read and the exactness guard, the fold now activates the
  creature on the observed input vector instead of an all-zero vector. A neuron
  fed by observed inputs therefore gets the f32 value the network actually
  computes on every corpus record.

### Essential Design Decisions

- An observed producer always leaves its consumer one inward edge ("leaving the
  neuron with an inward edge"). It is never removed as a neuron. It refuses a
  consumer whose new bias would not be finite in f64 or f32, so no zero
  placeholder edge is ever created (#908).
- The IF zero drop removes edges one at a time while the `IF` keeps a condition,
  a positive (`Positive` or `Standard`), a negative and at least three inward
  edges. It is bit-exact on every record: every IF kernel (`batch_scoring.rs`
  and the three `network.rs` copies) sums each role in order starting from
  `+0.0`, and adding `±0` never changes such a sum. For that reason it bypasses
  the decision guard.
- A nonzero observed value never folds into an `IF`. A consumer that reaches a
  decision folds only when it is itself constant and its f32 activation stays
  bit-identical. The second owner comment reports the same thing: "Threshold
  squashes kept a nonzero constant edge".
- Observed folds use the uncached reference path, which recompiles the creature
  on each step. This is marked `SIMPLE-ON-PURPOSE` in `fold_observed`. The
  result is a corpus-specific candidate, and the caller accepts it only on a
  strictly higher paired authoritative score. Core does not score.

### Undiscoverable Facts

- The intent revalidation record reads: "Intent revalidation: clear — reviewed
  Develop@d32db5fd545e — since 2026-12-04T06:51:43Z (issue opened) — 0
  overlapping, 0 cited by an owner, 0 delivered by this issue". Classification:
  **actionable**.
- The dependency #908 was closed on 2026-12-12. #900 (the flat-squash fold) is
  still open and is not part of this change.
- The production scores quoted in the issue and its comments are GRQ-sampler
  runs (`rust_scorer --gpu=off`, 2,309,422 records). No such corpus or scorer
  run was available in this run.

## Evidence

Backend and library only. The 12 behaviour tests in
`neat-core/tests/observed_constant_fold.rs` use hand-derived expected values.
Where a value comes from the forward pass, the test compares against the
original creature's own forward pass at several probes, which is an independent
route.

```mermaid
flowchart LR
    C["caller: input i is v on every corpus record"] --> A["fold_observed_constants<br/>validate index, finite value, no duplicate; compile"]
    A --> F["existing constant fold<br/>values seeded with input-i = v<br/>forward pass on the observed input vector"]
    F --> L["listed constant producers first<br/>(the cascade, at forward-pass f32 values)"]
    F --> O["observed producers<br/>sum consumer: bias += w·v, keep last inbound<br/>v = 0 into IF: drop surplus role edge"]
    L --> R["candidate ConstantFold"]
    O --> R
    R --> S["caller scores; accepts only a strictly higher paired score"]
```

## Acceptance Criteria

The issue has no Acceptance Criteria heading, so no reviewer ran. These entries
record the parts of the issue's text and its owner comments that this PR leaves
undone.

- **missing** — "A source that is a nonzero constant was folded as
  `weight * value` ... into an existing constant edge of the same IF role, and
  then dropped." — reason: not implemented. A nonzero observed edge into an `IF`
  is always kept. Re-weighting another role edge needs `w·v / c` against an
  existing constant source, which is approximate and decision-sensitive on the
  condition role, so it is deferred to a later run of this issue.
- **missing** — "One smooth neuron fed an IF condition; its constant activation
  replaced that condition edge from a constant neuron." — reason: the cascade
  folds a newly constant neuron only into untyped, non-aggregate consumers. Its
  typed `condition` edge into an `IF` stays, and so does the neuron.
- **missing** — "A hidden neuron whose every inbound weight is zero has
  activation `squash(bias)` ... the neuron and the edges that only fed it were
  removed." — reason: not implemented here. Such a neuron still has varying
  sources, so the constant fold does not treat it as constant.
- **missing** — "Corpus-specific candidates require a strictly higher paired
  authoritative score" — reason: external. The caller (GRQ-sampler or
  NEAT-AI-scorer) must score the candidate from `fold_observed_constants` with
  `rust_scorer --gpu=off` against the original on the same corpus, and keep it
  only when the score is strictly higher. Core returns the candidate and scores
  nothing.

## Test Plan

- Added `neat-core/tests/observed_constant_fold.rs`. Every test asserts the
  folded synapse list or bias against hand-derived values. The tests:
  - `a_nonzero_observation_folds_into_the_bias_of_a_sum_consumer`: bias 0.5 +
    2·1.5 = 3.5. Synapse order is kept, and the output matches the original's
    forward pass.
  - `a_zero_observation_drops_the_edge_and_leaves_the_bias`
  - `plain_fold_never_treats_an_observation_as_constant`: `fold_constants` keeps
    the edge, and an empty observation list gives the same result as
    `fold_constants`.
  - `aggregate_targets_keep_every_observed_edge`: `MINIMUM` and `MAXIMUM`, with
    both zero and nonzero values.
  - `a_zero_observation_drops_a_surplus_positive_edge_into_an_if`: the outputs
    are bit-identical to the original.
  - `an_if_with_exactly_three_edges_keeps_them_all` and
    `a_nonzero_observation_never_leaves_an_if_edge`
  - `a_consumer_keeps_its_last_inbound_edge`
  - `a_neuron_made_constant_by_an_observation_folds_onward`: the output bias is
    tanh(0.85) = 0.6910694698…, and the neuron and its edges are removed.
  - `a_consumer_that_reaches_a_discontinuity_is_not_folded_into`: a STEP
    consumer keeps its edge. As a control, the same fixture with an IDENTITY
    consumer does fold.
  - `a_fold_that_would_overflow_f32_is_refused`: 3e38·10 is refused. As a
    control, 3·10 folds to bias 30.
  - `invalid_observations_and_creatures_are_refused_with_their_own_variant`:
    covers an out-of-range index, NaN, infinity, a duplicate, and an
    uncompilable creature, with a valid control.
- Red run: the test file was written first and failed to compile (E0432, the API
  did not exist).
- No existing test was edited. The existing `compact_constant_fold` and
  `compact_if_collapse` test targets, and the `--lib compact_constant_fold`
  cache tests, still pass. The cache tests compare the cached path with the
  reference path, which this change now threads the observed context through.
- `./quality.sh < /dev/null` exited 0 on the final tree (`dea5c8c`). It covers
  fmt, clippy `-D warnings`, the workspace tests, doc with `-D warnings`, and
  the release build. Not run: the `wasm32` check, because no wasm-specific code
  changed, and `scripts/check-downstream-consumers.sh`, because the change is an
  additive public API.
