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
- A nonzero term into an `IF` is merged into an existing edge of the same role
  from a `constant` neuron (weight `w + t / c`), and the producer edge is
  dropped. On the condition role, or into an `IF` that reaches a decision, the
  merge is taken only when it is bit-exact. A merge that cancels to zero is
  declined.
- `MINIMUM`, `MAXIMUM` and `MEAN` targets keep every observed edge.
- A hidden neuron whose remaining sources are observed inputs and constants
  becomes constant at its forward-pass f32 value and folds onward. This is the
  upstream cascade from the first owner comment. When such a neuron feeds an
  `IF` role with no constant anchor, its edge is rewired in place onto a
  `constant` neuron, but only when the term stays bit-identical. The neuron and
  the edges that only fed it are then removed.
- A hidden neuron whose every inbound weight is zero is constant at
  `squash(bias)`. It folds onward and is removed in the same way.
- A neuron removed on this path takes every feeder left with no outward edge
  with it, through the canonical `remove_with_orphan_cascade`.

`score_observed_constants` is the paired score gate. It scores the creature as
given, then the candidate, with the caller's scorer, and keeps the candidate
only when its score is strictly higher and its held-out score is no lower.

Plain `fold_constants` is unchanged. It still never treats an observation as
constant, and it does none of the corpus-path rewrites. Part of #899.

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

- The finite-bias refusal applies to every producer folded on the corpus path,
  including a hidden neuron an observation made constant and a zero-weight
  hidden neuron, not only to observed inputs. An overflowing rewrite is declined
  on its own and the original edge and topology are kept.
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
- A nonzero term reaches an `IF` only through a `constant` neuron
  (`route_into_if`). The `IF` kernel sums each role in synapse order from `+0.0`
  (`batch_scoring.rs:307`), and compilation keeps each target's inbound order
  (`creature.rs:988`).
  - **Merge:** the anchor's weight becomes `w + t / c`. This re-associates the
    role sum, so it is approximate. It is exact only when the anchor and the
    producer are the role's first two terms and `0 + t' == (0 + t_k) + t` holds
    bit for bit. That exactness is required on the condition role and into an
    `IF` that reaches a decision, which keeps the owner's "refuse an ulp that
    would change an IF branch" guard.
  - **Rewire:** this applies to a listed producer only. It moves the edge, in
    place, onto a `constant` neuron listed before the `IF`, and is taken only
    when `f32(t / c) · f32(c) == t`, so every role sum is unchanged.
  - Neither creates a zero-weight edge.
- A consumer that reaches a decision folds into its bias only when it is itself
  constant and its f32 activation stays bit-identical. The second owner comment
  reports the same thing: "Threshold squashes kept a nonzero constant edge".
- The zero-weight rule, the `IF` routing and the orphan cascade run only on the
  corpus path (`Observed::corpus`). Plain `fold_constants` and the cached path
  used by `compact_creature` are left byte-for-byte as they were.
- Observed folds use the uncached reference path, which recompiles the creature
  on each step. This is marked `SIMPLE-ON-PURPOSE` in `fold_observed`. The
  result is a corpus-specific candidate. `score_observed_constants` reuses
  `score_trial` and `improves` from `compact_score_verified` (the
  `score_verified_prune` rule), so core owns the strictly-higher gate and the
  caller owns the scoring.

### Undiscoverable Facts

- The intent revalidation record reads: "Intent revalidation: clear — reviewed
  Develop@d32db5fd545e — since 2026-12-04T06:51:43Z (issue opened) — 0
  overlapping, 0 cited by an owner, 0 delivered by this issue". Classification:
  **actionable**.
- The dependency #908 was closed on 2026-12-12. #900 (the flat-squash fold) is
  still open and is not part of this change.
- The production scores quoted in the issue and its comments are
  private-trainer sampler runs (`rust_scorer --gpu=off`, 2,309,422 records).
  No such corpus or scorer run was available in this run.

## Evidence

Backend and library only. The 20 behaviour tests in
`neat-core/tests/observed_constant_fold.rs` and the 5 in
`neat-core/tests/observed_constant_score.rs` use hand-derived expected values.
Where a value comes from the forward pass, the test compares against the
original creature's own forward pass at several probes, which is an independent
route.

```mermaid
flowchart LR
    C["caller: input i is v on every corpus record"] --> A["fold_observed_constants<br/>validate index, finite value, no duplicate; compile"]
    A --> F["existing constant fold<br/>values seeded with input-i = v<br/>forward pass on the observed input vector"]
    F --> L["listed constant producers first<br/>(the cascade, at forward-pass f32 values)"]
    F --> O["observed producers<br/>sum consumer: bias += w·v, keep last inbound<br/>v = 0 into IF: drop surplus role edge"]
    F --> I["route_into_if<br/>merge into a constant edge of the same role<br/>or rewire onto a constant neuron"]
    L --> R["candidate ConstantFold"]
    O --> R
    I --> R
    R --> S["score_observed_constants<br/>keeps it only on a strictly higher paired score"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — "A source that is a nonzero constant was folded as `weight * value`
  ... into an existing constant edge of the same IF role, and then dropped." —
  evidence:
  `neat-core/tests/observed_constant_fold.rs::a_nonzero_observation_merges_into_a_constant_edge_of_the_same_if_role`,
  `::a_condition_merge_is_refused_unless_it_is_exact`,
  `::a_merge_that_cancels_to_zero_is_declined` — reviewer: met
- **met** — "One smooth neuron fed an IF condition; its constant activation
  replaced that condition edge from a constant neuron." — evidence:
  `neat-core/tests/observed_constant_fold.rs::a_constant_smooth_neuron_feeding_an_if_condition_is_rewired_to_a_constant_neuron`
  — reviewer: met. The reviewer notes that a two-neuron chain is handled by the
  same orphan cascade but has no test of its own.
- **met** — "A hidden neuron whose every inbound weight is zero has activation
  `squash(bias)` ... the neuron and the edges that only fed it were removed." —
  evidence:
  `neat-core/tests/observed_constant_fold.rs::a_hidden_neuron_whose_every_inbound_weight_is_zero_is_folded_and_removed`,
  `::a_hidden_neuron_with_one_nonzero_weight_stays`,
  `::a_feeder_left_with_no_outward_edge_is_removed_with_the_neuron` — reviewer:
  met
- **met** — "Corpus-specific candidates require a strictly higher paired
  authoritative score" — evidence: `neat-core/tests/observed_constant_score.rs`
  (5 tests, covering a strictly higher score, an equal or lower score, a worse
  held-out score, no candidate, and errors) — reviewer: met for what core can
  own. The `rust_scorer --gpu=off` run on the production corpus is the caller's,
  supplied through the scorer closure.

## Test Plan

- `neat-core/tests/observed_constant_fold.rs`. Every test asserts the folded
  synapse list, weight or bias against hand-derived values. The tests:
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
    `a_nonzero_observation_with_no_constant_anchor_keeps_its_if_edge`. The
    second was renamed from `a_nonzero_observation_never_leaves_an_if_edge`. Its
    fixture and its assertion are unchanged; it has no `constant` neuron, so
    nothing can be routed.
  - `a_consumer_keeps_its_last_inbound_edge`
  - `a_neuron_made_constant_by_an_observation_folds_onward`: the output bias is
    tanh(0.85) = 0.6910694698…, and the neuron and its edges are removed.
  - `a_consumer_that_reaches_a_discontinuity_is_not_folded_into`: a STEP
    consumer keeps its edge. As a control, the same fixture with an IDENTITY
    consumer does fold.
  - `a_fold_that_would_overflow_f32_is_refused`: 3e38·10 is refused. As a
    control, 3·10 folds to bias 30.
  - `a_hidden_producer_made_constant_by_an_observation_is_refused_when_its_fold_would_overflow_f32`:
    h = IDENTITY(input-0) is 1.0 on every record. Output bias 3e38 with inward
    edges input-1 at −3e38, h at 1e38 and input-2 at −1e38 sums to 0 on the
    forward pass, but folding h would write bias 4e38, past `f32::MAX`. The fold
    is declined, h and its edge stay, the bias stays 3e38 and the output stays
    0. As a control, the same fixture scaled to 3, −3, 1, −1 folds h into bias
    4.0 and the output stays 0.
  - `invalid_observations_and_creatures_are_refused_with_their_own_variant`:
    covers an out-of-range index, NaN, infinity, a duplicate, and an
    uncompilable creature, with a valid control.
  - **Criterion 1:**
    `a_nonzero_observation_merges_into_a_constant_edge_of_the_same_if_role`. k
    has c = 2 and w = 0.5; input-0 has w = 3 and is observed at 1.5. The k
    weight becomes 0.5 + 4.5 / 2 = 2.75, one edge is dropped, and both branches
    give 5.5 or x2.
  - **Criterion 1 (guard):** `a_condition_merge_is_refused_unless_it_is_exact`.
    In the first case a varying condition term sits between the anchor and the
    producer, and the merge is refused. In the second, the same layout on the
    positive role merges to 0.17. In the third, an exact head-of-role merge on
    the condition role gives weight 2.0, with bit-identical outputs at the
    switch point x1 = -4 ± 1 ulp.
  - `a_merge_that_cancels_to_zero_is_declined`: 0.5 + (−1·1) / 2 = 0, so the
    merge is declined and no zero-weight edge is created.
  - **Criterion 2:**
    `a_constant_smooth_neuron_feeding_an_if_condition_is_rewired_to_a_constant_neuron`.
    h = TANH(0.25 + 2·0.3) feeds the condition. The edge now comes from k, in
    the same place, with weight 1.5·tanh(0.85). h and input-0→h are removed, and
    the outputs are bit-identical to the original, including at the switch
    point.
  - **Criterion 3:**
    `a_hidden_neuron_whose_every_inbound_weight_is_zero_is_folded_and_removed`.
    GELU(0) = 0 and LOGISTIC(1) = 0.7310585786. The output bias is 0.1 + 2g, and
    the neuron and its three edges are removed. The control
    `a_hidden_neuron_with_one_nonzero_weight_stays` checks a neuron with one
    nonzero weight.
  - `a_feeder_left_with_no_outward_edge_is_removed_with_the_neuron`: a varying
    TANH feeder that only fed the zero-weight neuron is removed with it (2
    neurons, 4 synapses), so no hidden neuron is left without an outward edge.
- **Criterion 4:** `neat-core/tests/observed_constant_score.rs`, against a
  scorer closure:
  - A strictly higher candidate score is kept, scored baseline first, then the
    candidate.
  - An equal or lower score keeps the original.
  - A worse held-out score keeps the original.
  - No candidate means one baseline score and no change.
  - An invalid observation or a failing scorer returns no creature.
- Red runs:
  - The first test file was written first and failed to compile (E0432, the API
    did not exist).
  - The four criterion tests in `observed_constant_fold.rs` failed before the
    rewrites existed.
  - `observed_constant_score.rs` failed to compile (E0432) before
    `score_observed_constants` existed.
  - The zero-cancel and orphan-feeder tests failed with the two fixes reverted.
  - The hidden-producer overflow test failed (`removed_neurons` 1, expected 0)
    with the finite-bias guard limited to observed inputs again.
- Mutation evidence. Each mutation was reverted before commit.

  | Mutation                                               | Tests that went red |
  | ------------------------------------------------------ | ------------------- |
  | Drop the exactness requirement (`needs_exact = false`) | 1                   |
  | Disable the zero-weight rule                           | 1                   |
  | Disable rewiring                                       | 1                   |
  | Keep the anchor's old weight on a merge                | 2                   |
  | Score gate `>=` instead of strictly higher             | 2                   |
  | Finite-bias guard only for observed inputs (`is_observed`) | 1               |

- The existing `compact_constant_fold` and `compact_if_collapse` test targets,
  and the `--lib compact_constant_fold` cache tests, still pass.
- Checks run on the final tree with stdin from `/dev/null`:
  `cargo test
  --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`, and
  `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core`. The worker re-runs
  `./quality.sh`.
- Not run:
  - The `wasm32` check, because no wasm-specific code changed.
  - `scripts/check-downstream-consumers.sh`, because the change is an additive
    public API.
  - A paired `rust_scorer --gpu=off` run on the production corpus. No corpus was
    available here, so that authoritative run remains with the caller.
