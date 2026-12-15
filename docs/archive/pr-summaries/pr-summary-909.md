# Zero-edge prevention acceptance for the family (Issue #909)

## Summary

Adds the core regression guard and the family acceptance record for #909. It
also fixes two core rewrites that the new sweep caught creating exact-zero
synapses, which breaks the #908 invariant.

- `neat-core/tests/zero_edge_acceptance.rs` (13 tests) covers each fixture the
  issue lists. Every fixture runs through the public release-boundary entry
  point `compact_creature` in Safe mode, and the JSON ABI is checked as well.
- `every_remaining_public_rewrite_manufactures_no_zero_edge` in
  `neat-core/tests/compact_no_zero_manufacture.rs` extends #908's invariant to
  every remaining public rewrite.
- It found two places that wrote an exact-zero edge from a `±0.0` relay edge or
  an underflowing product, and both now refuse:
  - `Engine::plan_splice` in `prune_cleanup.rs` declines the splice. This covers
    `simplify_creature`, `prune_synapse`, `cleanup_creature_with` with
    `splice_identity`, and the JSON `simplify` mode.
  - `collapse_identity_target` returns `IdentityTargetError::Invalid`. It also
    refuses a merge that would cancel an existing parallel edge to zero.
- `neat-core/examples/zero_edge_boundary.rs` measures a large synthetic creature
  and compacting once per batch against once per insertion. The results are in
  `docs/research/zero-edge-boundary-measurements.md`.
- `docs/research/compaction-zero-edge-acceptance-2026-12-15.md` records the
  dependency PRs with merge SHAs, each consumer's resolved pin, the producer
  audit and WASM/native parity.

The audit found one producer that is not covered: NEAT-AI-Examples. The tracker
requires an issue in that repository before it closes, and this run cannot file
one there. Part of #909.

## Spec

### Intent and Rationale

- #909 is an acceptance tracker: #908, #893, #894 and #895 own the behaviour.
  This change adds no new compaction rule. It adds one guard that pins the whole
  fixture list through the public API, and it extends #908's table to the
  rewrites added after it (#899–#905, `collapse_identity_target`, the JSON
  narrow modes, the prune entry points).
- The sweep found real violations, so they are fixed in core, where the rule is
  owned ("If a caller lacks a needed API, fix Rust first").

### Essential Design Decisions

- Both fixes refuse rather than drop the zero term, following the
  `fold_identity_chain` precedent from #908 and the issue's "Safe refusal is
  preferable to fabricating invalid/redundant topology". Dropping the term is
  not provably exact when the source is a hidden neuron, because `0 × a` is not
  provably zero there (#893's reasoning). The existing zero edge stays for the
  zero-weight prune, which owns it.
- `collapse_identity_target` reuses the existing `IdentityTargetError::Invalid`
  variant, so the public error type is unchanged. I treat the new refusal as a
  bug fix under the existing #908 contract, not a breaking change: callers
  already handle `Invalid`, and the old result broke #908.
- When the safe pipeline sees same-edge cancellation (duplicate rows `w` and
  `-w`), it refuses with `CleanupError::InexactMerge`, and the guard pins that
  refusal. The Safe pipeline clears the memetic record entirely on a change. The
  guard asserts this as the cache-invalidation behaviour.
- Backpropagation#220 was closed not planned. Per the owner's triage comment on
  #909 ("training changes weights and biases only and never topology"), it
  counts as covered by that constraint. The record also cites the repository's
  `validate::TrainedTopology` gate.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@b63daf4e888c — since
  2026-12-05T00:34:53Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. All eleven listed
  dependencies are closed: ten completed, and Backpropagation#220 not planned.
- #908 first shipped in core tag v0.34.0 (merge `692f1c5`, PR #935). Predict,
  Examples and Refinery's parity harness resolve an older core. Of those, only
  Examples is a producer.
- NEAT-AI-Examples changes topology in its own TypeScript and calls no shared
  finalisation: `synthetic_synapse_example.ts`, `crossover_example.ts`,
  `crispr_injection.ts` and `discovery_at_scale.ts`. That repository has no
  zero-edge issue.
- This run's `gh` writes are confined to NEAT-AI-core, so the Examples issue
  could not be filed from here. It needs filing in
  `stSoftwareAU/NEAT-AI-Examples` from the draft in section 7 of the record
  (for example with the worker's `route-issue`
  command).

## Evidence

Backend-only library change; no UI file touched.

- The new sweep was red before the fix. It listed each violation, for example
  `signed_zero_stranding/collapse_identity_target [neuron h-2]: manufactured
  zero-weight edge ("h-1","output-0","",-0.0)`
  and `underflowing_products/simplify_creature`. It is green after the two
  fixes.
- Measurements (`docs/research/zero-edge-boundary-measurements.md`) were taken
  on a shared, parallel host, so the timings are indicative only. The counts are
  deterministic.
  - **Production size (5,292 neurons, 85,836 synapses):** one Safe call removes
    all 2,000 planted exact-zero edges and 200 dead neurons in 2 passes. That is
    2,000 fewer edges below the aggressive threshold for score-verified pruning
    to score.
  - **Batch versus per-insertion:** compacting 100 inserted zero edges once at
    the batch boundary costs 8,128,076 allocations. Compacting after each
    insertion costs 812,470,802, about 100 times as many, and ends on the same
    creature.

```mermaid
flowchart LR
    P["producer edit<br/>(graft, train, rebase, discovery)"] --> B["batch boundary:<br/>one compact_creature Safe call"]
    B --> Z["exact zeros pruned,<br/>orphans cascade to a fixed point"]
    Z --> S["score / export / promote"]
    B -. "plan_splice and collapse_identity_target<br/>refuse a zero product (this PR)" .-> Z
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — If any producer is not covered, raise linked implementation
  issue in that repo before closing this tracker — reviewer: missing — reason:
  NEAT-AI-Examples is not covered (record section 4) and no issue is filed
  there yet. This run's `gh` guard allows writes to NEAT-AI-core only, so it
  cannot file one. Record section 7 now holds an issue draft for an operator
  to file unchanged and link from #909.
- **missing** — Private consumers validate separately without publishing private
  data — reviewer: missing — reason: no private consumer has validated yet. That
  happens outside this repository. Record section 7 now gives the procedure:
  the public-fixture guards at the pinned tag, a Safe compaction that is a
  no-op on repeat, and reporting only pass/fail and counts.

## Test Plan

- Added `neat-core/tests/zero_edge_acceptance.rs` (13 tests). Each fixture
  asserts the exact rows and neurons left, the required zeros that stay,
  bit-identical outputs through `compile_creature` + `activate`, a `NoOp` second
  call, and no `(from, to)` key absent from the input. The scorer tests derive
  the score rise by hand (for example `4g + 6g/10` with `g = 0.0001`).
- `neat-core/tests/compact_no_zero_manufacture.rs`: added
  `every_remaining_public_rewrite_manufactures_no_zero_edge` and an
  `arming_cases()` fixture list.
  - It asserts that every swept primitive succeeds on at least one fixture.
  - It skips primitives that need host data (traces, a scored corpus, a
    host-chosen target or weights). The test's doc comment lists them, and so
    does section 6 of the record.
  - The three existing tests are unchanged.
- `neat-core/tests/compact_identity_target.rs` adds five tests. Before the fix,
  the three refusal tests failed with `got Ok(...)`:
  - `refuses_a_bypass_whose_relay_edge_is_negative_zero`
  - `refuses_a_bypass_whose_product_underflows_to_zero`
  - `refuses_a_bypass_that_cancels_a_parallel_edge_to_exactly_zero`

  The two controls pass, with derived weights of 0.25 and 0.5:
  - `merges_a_parallel_edge_when_the_sum_is_not_zero`
  - `adds_a_new_edge_when_the_product_is_not_zero`
- Existing suites that exercise splicing passed with no edits: `prune_cleanup`,
  `prune_synapse`, `prune_neuron`, `compact_fixed_point`,
  `compact_creature_large`, `compact_simplify*`, `frozen_prune_cascade` and
  `frozen_host_rewrites`. No existing test was edited.
- `cargo run --release --example zero_edge_boundary` passed its own `assert!`s
  at both sizes.
- `./quality.sh < /dev/null` passed on the final code head ("All quality checks
  passed!"). The first run failed one markdown count check only because the
  record was not yet committed.

Not done or not checked:

- Filing the NEAT-AI-Examples issue (external, above).
- Moving Predict, Examples and Refinery's harness to a post-#908 core. That is
  per-repository family-sync work.
- NEAT-AI's pinned bundle checksum was not compared with the release `.sha256`,
  because the asset download was blocked.
- The wasm32 target was not compiled locally; the change has no wasm-specific
  code.
- The Spec reviewer ran over the two external criteria above and confirmed
  both `missing`. No Standards reviewer ran.
