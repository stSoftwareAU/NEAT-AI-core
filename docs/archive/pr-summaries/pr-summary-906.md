# PR summary — Issue #906: bypass squashes proven affine on caller ranges

## Summary

The new host-driven rewrite `bypass_affine_squashes(creature, ranges)` lives in
`neat-core/src/compact_affine_squash.rs`. It removes a hidden squash that is a
fixed scale `k` of its preactivation on the caller's ranges, and pushes its
inward terms into each consumer.

- **Linear regions:** ABSOLUTE strictly positive (`k = 1`) or strictly negative
  (`k = -1`), RELU strictly positive (`1`), SELU strictly positive
  and at or below the scorer's 709 input cap (`SELU_LAMBDA`), LeakyReLU strictly negative (`LEAKY_RELU_ALPHA`) and
  HARD_TANH inside `[-1, 1]` (`1`). `k` comes from the canonical constants in
  `squash.rs`. The scaled interval must also stay inside the squash's limit
  range.
- **Proof:** the preactivation interval is the #900 flat proof's interval, with
  the same f32 rounding margin and overflow guard. It was extracted from
  `flat_constant` into `preactivation_bounds` (`compact_flat_squash.rs`), so
  both rewrites share one proof.
- **Composition:** each inward source gets an edge into the consumer with weight
  `f32(f32(o·k)·w)`, and the consumer bias gains `f32(f32(o·k)·bias)`. Both go
  through #905's `compose_affine`, so there is no second composition helper.
  When `k = ±1` this is the issue's `f32(out-weight · sign · inWeight)`. Several
  inward terms are supported.
- **Guards:** consumers must be untyped, forward, hidden or output, and must not
  be IF, MINIMUM, MAXIMUM or discontinuous (STEP, BIPOLAR and the rest). A hard
  tanh consumer is allowed. The rewrite declines:
  - any back edge;
  - any frozen neuron or synapse;
  - a source with no caller range;
  - any bypass that would add more synapses than it removes.

  A collision with an existing edge is merged. An exact cancellation drops the
  edge (#908), unless that would leave a hidden consumer with no inward synapse,
  in which case the bypass is declined. The neuron and its inward synapses go
  through the #894 orphan cascade, and `check_frozen_topology` is the backstop.

Core scores nothing. A changed result is a candidate that the caller keeps only
on a strictly higher paired authoritative score.

Closes #906.

## Spec

### Intent and Rationale

- The owner's paired full-corpus runs (issue comments) kept every one of these
  folds: ABSOLUTE on either side, ReLU and SELU positive, leaky ReLU negative
  and hard tanh inside `[-1, 1]`. Each one saved more in complexity than it cost
  in error.
- It reuses the existing pieces rather than restating them: `compose_affine`
  (#905), the #900 preactivation interval, `Lookup` and `squash_of` from
  `compact_aggregate_bypass.rs` (now `pub(crate)`), and the #894 cascade.

### Essential Design Decisions

- **`k` is applied to the out weight first, as `f32(o·k)`, then composed with
  each inward weight.** When `k = ±1` this matches the issue's formula exactly.
  For SELU and leaky ReLU it rounds twice, which is acceptable because every
  result is rounding-changing and the caller scores it anyway.
- **Regions are strict on the widened interval** (`> 0` and `< 0`, `[-1, 1]`
  for hard tanh, and `<= 709` above for SELU), so an interval that touches zero, even within the margin, is
  never bypassed.
- **Structural cost:** new edges must not outnumber the neuron's inward plus
  outward edges, so the synapse count never grows while one neuron goes.
- **Listing order, re-proved on the updated creature.** A chain is bypassed in
  one call, and each later proof reads the current sources. The lookup is
  rebuilt only after a bypass. Not wired into `compact_creature`, following the
  host-driven pattern of #900, #904 and #905.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@b63daf4e888c — since
  2026-12-04T13:47:16Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **actionable**. The dependencies #905
  (merged as a89b0c1) and #908 are closed.
- The owner's check-in hashes (`1def6ab5bd`, `67d81f5fe9`, `5221ad78d9` and the
  private sampler commits) belong to the owner's own experiments, not to this
  repository.
- SELU's positive side is `f32(λ·x)` up to a preactivation of 709 on
  both the scalar path (`squash.rs`) and the lane path (`squash_simd.rs`), which
  both read the cap from `SELU_PREACTIVATION_CAP`. Leaky ReLU's negative side is `f32(α·x)` on
  both.

## Evidence

Library change, additive public API (`AffineSquashBypass`, `AffineSquashError`,
`BypassedAffineSquash`, `bypass_affine_squashes`), no UI files. The README gains
a "Squashes proven affine on caller ranges (Issue #906)" paragraph. AGENTS.md's
**Host-driven rewrites** list names the new function and its frozen-topology
error.

```mermaid
flowchart LR
    N["hidden ABS / RELU / SELU / LeakyReLU / HARD_TANH"] --> B["preactivation_bounds<br/>(caller ranges + f32 margin)"]
    B --> R{"one linear region,<br/>inside limit range?"}
    R -- no --> K["kept"]
    R -- yes --> C{"forward untyped sum consumers,<br/>nothing frozen, no extra synapses?"}
    C -- no --> K
    C -- yes --> P["compose_affine(f32(o·k), w, bias)<br/>merge / cancel collisions"]
    P --> O["#894 orphan cascade"]
    O --> F["check_frozen_topology vs input"]
```

## Test Plan

`neat-core/tests/affine_squash_bypass.rs` adds 19 tests. Expected weights and
biases are hand-derived literals. Each changed result passes
`creature_validate`, and its outputs are compared with the original creature,
compiled and activated, on inputs inside the ranges (a relative tolerance,
because the rewrite changes rounding).

- **Regions:** `absolute_positive_single_input_is_pushed_into_the_consumer`,
  `absolute_negative_with_several_inputs_is_negated`,
  `relu_positive_is_the_identity`, `selu_positive_uses_the_scorer_lambda`,
  `selu_below_the_scorer_cap_is_bypassed_and_matches_the_original`,
  `leaky_relu_negative_uses_the_scorer_alpha` and
  `hard_tanh_inside_its_linear_range_feeds_a_hard_tanh_consumer`.
- **Declines:**
  - `regions_that_are_not_linear_are_left_alone`: straddling zero, touching
    zero, RELU negative, leaky positive, hard tanh past 1, SELU straddling.
  - `selu_ranges_reaching_the_scorer_cap_are_declined`: ranges entirely above
    and crossing the 709 cap.
  - `an_unmeasured_source_is_not_bypassed`.
  - `consumers_that_an_ulp_could_flip_are_left_alone`: MINIMUM, MAXIMUM, STEP
    and BIPOLAR.
  - `frozen_neurons_are_never_bypassed`.
- **Collisions and cost:**
  - `a_collision_merges_the_weights`.
  - `an_exact_cancellation_drops_the_edge`.
  - `a_cancellation_that_would_empty_a_hidden_consumer_is_declined`.
  - `a_bypass_that_would_add_synapses_is_declined`, which also has a 2×2
    positive control that is bypassed.
- **Chain:** `a_chain_is_bypassed_in_listing_order`.
- **Errors:** `an_invalid_range_is_refused` and
  `an_invalid_creature_is_refused`.
- **Red run:** the test file was written first and failed to compile (`E0432`,
  unresolved imports `AffineSquashBypass`, `AffineSquashError`,
  `BypassedAffineSquash` and `bypass_affine_squashes`).
- **Refactor:** extracting `preactivation_bounds` changes no behaviour.
  `flat_squash_fold`, `flat_squash_tails` and `saturated_input_drop` (the
  `flat_constant` callers) stay green unchanged. No existing test was edited.
- **Gate:** `./quality.sh < /dev/null` exited 0 on the final code: fmt, clippy
  `-D warnings`, the full test suite (19/19 here), docs, markdownlint and the
  release build.

## Not checked

- No paired full-corpus score was run on a result. That is the caller's job.
- `cargo check --target wasm32-unknown-unknown` was not run. No wasm-only code
  changed.
- No Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
