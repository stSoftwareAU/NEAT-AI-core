# PR summary — Issue #905: bypass single-input MINIMUM / MAXIMUM

## Summary

A MINIMUM or MAXIMUM with one inward synapse computes `w_in · x + bias`. The new
host-driven rewrite `bypass_single_input_aggregates`
(`neat-core/src/compact_aggregate_bypass.rs`) removes it and wires each of its
consumers straight to its source.

- **`AggregateBypassScope::Exact`** covers the identity case from #903 (weight
  1, bias ±0), which is bit-exact. Each outward synapse is retargeted to the
  source in place, so its slot, weight and role stay the same, and no bias
  changes.
- **`AggregateBypassScope::Candidates`** also applies the rounding-changing
  affine case into untyped sum consumers. The new edge weight is `f32(out · in)`
  and the consumer bias gains `f32(out · bias)`. If the consumer already has an
  untyped edge from the source, the two weights are added; when they cancel
  exactly, the edge is dropped rather than left at zero weight (#908); if that
  would leave a hidden consumer with no inward synapse, the bypass is declined
  instead. Core
  scores nothing: the caller keeps this result only on a strictly higher paired
  authoritative score, one batched score for the whole result.
- `compose_affine(out_weight, scale, offset)` is the one affine composition
  helper, written so #906 can reuse it (for example `scale = -w`, `offset = -b`
  for ABSOLUTE's negative side).
- Neither scope touches an IF, MINIMUM or MAXIMUM consumer. The Candidates scope
  also leaves every discontinuous consumer alone, STEP and BIPOLAR included.
  Back edges, frozen structure and multi-input aggregates are declined. The
  aggregate is removed through the #894 orphan cascade, the result's synapses
  are re-sorted into canonical `(from, to, type)` order, and
  `check_frozen_topology` checks the result against the input as a backstop.

Closes #905.

## Spec

### Intent and Rationale

- The owner's paired full-corpus runs showed these neurons are pure overhead (5
  affine and 2 identity removals, with the complexity saving larger than any
  error change). One implementation serves both the identity and the affine
  case, with separate exactness checks, as the issue asks.
- This follows the existing host-driven rewrite pattern (`fold_flat_squashes`):
  core proves or composes, the caller scores. It is not wired into
  `compact_creature`'s Safe pipeline. The issue says exact rewrites _may_ use
  the safe contract, and adding a compaction rule would also change the
  pipeline's step parity.

### Essential Design Decisions

- **Exact proof.** Every outward synapse must be its consumer's only inward
  synapse. That rules out any downstream re-ordering or collision, including
  after a later cleanup re-sorts the synapses.
  - A bias of -0 makes `x · 1 + -0` bit for bit `x`.
  - A bias of +0 turns an `x` of -0 into +0. That matters only when the
    consumer's accumulator is -0, which a sole term can produce only with a -0
    consumer bias, so that case is refused (the same argument as the
    observation-fed relays in `compact_identity_chain.rs`).
  - Any non-aggregate consumer qualifies, STEP and BIPOLAR included, because its
    sum is the same bits. Fan-in identity cases are routed to the Candidates
    scope rather than claimed exact.
- **The result stays a valid creature.** Retargeting an edge to an earlier source
  breaks the sorted synapse list (`creature_validate` rule 25, `SORT_FAILURE`),
  so the list is re-sorted once at the end with `sort_synapses_canonically`. A
  Candidates cancellation that would drop the last two inward edges of a hidden
  consumer (rule 17, `NO_INWARD_CONNECTIONS`) is declined rather than rewritten:
  the unchanged creature is the valid representation. Converting the consumer to
  a constant, as `remove_neuron_by_bias_fold` does, was left out because the
  bypass is only a candidate the caller scores anyway.
- **Composition reads each factor as `f32`, as the scorer does.** The product is
  formed exactly in `f64` and rounded once. A zero or non-finite composed weight
  declines the bypass, so no zero-weight synapse is ever created.
- **Candidates excludes every `SquashType::is_discontinuous` consumer**, not
  only STEP and BIPOLAR. That set (also StdInverse, Exponential, LogSigmoid and
  TAN) jumps where one ulp can move it, so it is a stricter reading of the
  issue's "leave a step or bipolar consumer alone".
- **Each pass applies the first eligible neuron in listing order, then
  re-plans** on the updated creature, so interacting bypasses (a shared
  consumer, a collision) are judged against the state they actually change. Each
  pass is O(N + S), using lookups built once per pass. Candidates also declines
  two outward edges to the same consumer, and a typed edge from the same source.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@b64d392558e4 — since
  2026-12-04T13:08:29Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **actionable**. The dependency #908 is
  closed.
- The owner's "Checked in as 1a1f8316cf" comment names a commit that is not in
  this repository; `gh api repos/stSoftwareAU/NEAT-AI-core/commits/1a1f8316cf`
  returns 422. It is read as the owner's own experiment, not as delivered core
  code. No existing core code bypasses a single-input aggregate.
- Domain: finite observations, as for the IDENTITY relay fold. MINIMUM and
  MAXIMUM have a ±`f32::MAX` limit range, so a finite value passes through
  unchanged (`neuron_activation_scalar`).

## Evidence

Library change, additive public API, no UI files. README gains a "Single-input
MINIMUM / MAXIMUM bypass (Issue #905)" paragraph. The AGENTS.md **Host-driven
rewrites** list names the new function and its frozen-topology error.

```mermaid
flowchart LR
    A["hidden MIN/MAX, one inward edge"] --> P{"forward source and consumers,<br/>no frozen, no aggregate consumer?"}
    P -- no --> K["kept"]
    P -- yes --> E{"w=1, b=±0, sole-inbound consumers,<br/>signed zero safe?"}
    E -- yes --> X["Exact: retarget in place"]
    E -- no --> C{"scope Candidates, untyped,<br/>continuous consumers?"}
    C -- no --> K
    C -- yes --> R["compose_affine: f32(out·in), bias += f32(out·b),<br/>merge or cancel collision"]
    X --> O["remove aggregate + #894 orphan cascade"]
    R --> O
    O --> F["check_frozen_topology vs input"]
```

## Test Plan

`neat-core/tests/aggregate_bypass.rs` adds 19 tests. The output oracle compiles
the original and the result with `compile_creature` and activates both, on
inputs including -0, 0, a subnormal, negatives and 1e30. Expected weights and
biases are literals.

- **Composition:** `compose_affine_multiplies_weight_and_offset` and
  `compose_affine_declines_zero_non_finite_and_overflow`.
- **Exact cases** (outputs bit-identical):
  `identity_minimum_with_negative_zero_bias_is_bypassed_bit_exactly`,
  `identity_maximum_with_positive_zero_bias_into_a_sole_edge_is_exact` and
  `identity_into_a_sole_inbound_step_consumer_is_exact`.
- **Exact refused, candidate allowed:**
  - `positive_zero_bias_into_a_negative_zero_consumer_bias_is_only_a_candidate`
    asserts that the candidate's output on -0 really does differ in sign, so the
    refusal discriminates.
  - `identity_into_a_fan_in_consumer_is_only_a_candidate`.
- **Affine and collisions:**
  `affine_minimum_is_composed_into_the_consumer_under_candidates_only`,
  `a_collision_with_an_existing_edge_merges_the_weights` and
  `an_exact_cancellation_drops_the_edge_and_its_dead_feeder` (no zero-weight
  synapse is left, and the cascade removes the dead feeder).
- **Valid result** (review of #986): the test helper now runs the full
  `creature_validate` on every result, not just `compile_creature`.
  - `an_exact_bypass_keeps_the_synapses_in_canonical_order` and
    `a_candidate_bypass_keeps_the_synapses_in_canonical_order` start from a
    sorted two-input creature whose retargeted edge lands out of order, and
    assert canonical order and the same outputs.
  - `a_cancellation_that_would_strand_a_hidden_consumer_is_declined` asserts the
    creature is returned unchanged (so its nonzero bias contribution is kept) and
    validates.
  - Mutation evidence: removing the sort turns both order tests red (and the
    fan-in test); removing the stranded-consumer decline turns its test red.
  - Two existing fixtures (`identity_into_a_fan_in_consumer_is_only_a_candidate`,
    `a_back_edge_consumer_is_left_alone`) listed their synapses out of canonical
    order; they were reordered so the full validator accepts the input. Their
    assertions are unchanged.
- **Declines:**
  - `consumers_that_an_ulp_could_flip_are_left_alone` (IF, MAXIMUM, MINIMUM,
    STEP, BIPOLAR);
  - `two_input_aggregates_are_left_alone`;
  - `a_back_edge_consumer_is_left_alone`;
  - `frozen_structure_is_never_bypassed`;
  - `an_invalid_creature_is_refused`.
- **Batch:** `independent_aggregates_are_bypassed_in_listing_order`.
- **Red run:** the test file was written first and failed to compile (`E0432`,
  unresolved imports for the new API) before the module existed.
- No existing assertion was changed or removed; the two fixture reorderings are listed above.
- `./quality.sh < /dev/null` exited 0 on the implementation commit `c3aed90`:
  fmt, clippy `-D warnings`, the full test suite, docs and the release build.

## Not checked

- No paired full-corpus score was run; scoring a Candidates result is the
  caller's job.
- `cargo check --target wasm32-unknown-unknown` was not run. No wasm-only code
  changed.
- The per-pass speed was not benchmarked on a production-sized creature. Its
  cost is O(N + S) by construction, not by measurement.
- No Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
