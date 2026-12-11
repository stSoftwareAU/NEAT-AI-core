# PR summary — Issue #894

## Summary

`compact_creature` (`neat-core/src/compact_creature.rs`) used to run its safe
sequence once, so a simplification exposed late in a pass, such as a constant
`IF` condition that cleanup creates after `collapse_constant_if` has already
run, was left in place. The safe sequence (rules 1–9 plus cleanup) now repeats
until a pass records no content change:

- `Aggressive` re-runs that sequence to stability after its speculative prune.
- `PostPrune` repeats its cleanup stage to stability.
- `CompactReport.passes` counts the passes, and the JSON/WASM ABI now reports it
  as `"passes"`.

This is a breaking change (documented runtime behaviour plus a new public
field): the branch is `0.32.0`, the commit carries a `BREAKING CHANGE:` footer,
and `RELEASING.md` has a `0.32.0` breaking-change log entry. Part of #894.

## Spec

### Intent and Rationale

- Iteration wraps the existing pipeline, `safe_pass_to_stability` around
  `safe_pass` and `cleanup_to_stability` around `cleanup_step`. No rule or
  traversal is duplicated, and orphan removal stays the shared
  `cleanup_creature` primitive.
- Both wrappers run through one private loop, `iterate_to_stability`.
- A pass that changes only ordering counts as stable, and the steps it recorded
  are dropped. As a result `steps` lists only real rewrites, and a second call
  on the result is a `NoOp` with `passes == 1`.

### Essential Design Decisions

- **Non-progress bound.** Each loop's pass cap is derived from the creature
  entering it, `8 + 4 · (neurons + synapses)`, the cleanup engine's own shape.
  Rules 1 and 2 fold one relay per pass, so a fixed cap would refuse a long
  chain that is still making progress; the size-derived cap is reached only by a
  rewrite cycle, which fails as `CleanupError::NotStable` with no creature. The
  Aggressive continuation is bounded separately from the safe stage.
- **Deadlines.** The deadline is still consulted before every rule of every
  pass. Expiry is `CompactError::DeadlineExceeded` with no creature, so a
  timeout never becomes an accepted partial result.
  `compact_creature_variants_until` reports aggressive-stage failures in the
  `aggressive` field and keeps the safe result as the incumbent.
- **MCMC draws.** Only the first pass of a call receives the caller's
  `McmcAcceptance`, so a call makes one proposal round of worsening rescales, as
  before. Later passes accept strictly improving rescales only and never draw,
  so a rejected worsening rescale is not re-proposed or re-drawn.
- **No fabricated edges.** No new rewrite creates exact-zero or tiny replacement
  edges; every pass reuses the existing rules. Removing existing producer
  constructors is #908's scope, and this PR does not depend on it.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@45b519791fe0 — since
  2026-12-03T08:55:29Z (issue opened). The worker's check was **not verified**
  because the issue names `compact_creature.rs` without its directory. I ran the
  check myself with
  `gh api "repos/…/commits?sha=Develop&since=…&path=neat-core/src/compact_creature.rs"`.
  It lists only `ca0a73d326` ("Add remaining canonical compaction migration APIs
  (#910)"), which does not iterate the pipeline. The repository has no
  `INTENT.md`. Classification: **actionable**.
- #893 (the dependency, role-aware signed-zero pruning) is closed. #908 is open
  and deliberately not a prerequisite, as the issue's no-cycle note asks.
- Measured pass counts:
  - 2 at both large scale classes (`compact_creature_large.rs`);
  - 2 for the multi-hop orphan chain;
  - 4 for the exposed-`IF` JSON fixture;
  - 1 to 3 across every WASM golden case;
  - `n + 1` for an `n`-relay IDENTITY chain (71 and 201 in the tests);
  - 1 for a no-op whose first pass changes nothing. A result the Issue #814
    exactness probe discards is a `NoOp` that still reports the passes that ran
    (2 on the STEP fixture).

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    S["safe_pass: rules 1–9 + cleanup"] --> C{"content changed?"}
    C -- yes, passes < 64 --> S
    C -- "yes, cap reached" --> E["Err(CleanupError::NotStable)"]
    C -- no --> D["drop order-only steps, return"]
    A["Aggressive: aggressive_prune + cleanup"] --> S
```

- Pass counts, before/after neuron and synapse counts, output tolerance and
  idempotence at scale are covered by
  `neat-core/tests/compact_creature_large.rs::safe_compaction_of_a_large_creature_removes_exactly_the_planted_dead_structure`
  and `::safe_compaction_holds_at_the_production_size_class`. The medium class
  has 1,000 hidden neurons and the production class has 5,088.
- Pass count, allocation, runtime, before/after size and output error are
  measured by the new example
  `cargo run --release -p neat-core --example compact_fixed_point_measure`. It
  wraps `System` in a counting global allocator. Output MSE is the compacted
  creature's outputs against the original's over 64 probe records. Runtime is
  indicative only on a shared, parallel host.

  | Class      | Mode       | Passes | Neurons     | Synapses      | Allocated  | Alloc calls | Peak live | Runtime | Output MSE |
  | ---------- | ---------- | ------ | ----------- | ------------- | ---------- | ----------- | --------- | ------- | ---------- |
  | Medium     | Safe       | 2      | 1054 → 1004 | 12938 → 12438 | 109.5 MiB  | 1,345,614   | 19.0 MiB  | 122 ms  | 2.8e-15    |
  | Medium     | Aggressive | 3      | 1054 → 1004 | 12938 → 12038 | 177.0 MiB  | 2,172,917   | 19.0 MiB  | 166 ms  | 1.3e-13    |
  | Production | Safe       | 2      | 5292 → 5092 | 85836 → 83436 | 728.5 MiB  | 8,631,472   | 127.0 MiB | 1129 ms | 8.4e-15    |
  | Production | Aggressive | 3      | 5292 → 5092 | 85836 → 81436 | 1169.9 MiB | 13,969,298  | 127.0 MiB | 1509 ms | 4.2e-13    |

- Authoritative scorer: NEAT-AI-scorer's
  `rust_scorer/tests/compaction_score_parity.rs` was run against this branch,
  with the scorer's `neat-core` dependency switched to a path dependency on this
  worktree
  (`cargo test --release -p rust_scorer --test compaction_score_parity`). All 6
  tests passed at the branch head (`neat-core v0.32.0` from this worktree),
  among them `safe_candidates_keep_error_and_never_raise_structural_cost`,
  `noop_candidate_scores_bit_identically` and
  `native_and_wasm_abi_candidates_are_identical_and_score_identically`. That
  suite uses small fixtures. The scale classes above were checked by output MSE
  through neat-core, not by the scorer.
- `scripts/check-downstream-consumers.sh` was not run locally: the sibling
  checkouts are not on this host. A code search of the registered consumers
  finds `CompactReport` only in NEAT-AI-scorer, and only as a return type, never
  as a struct literal. The required `downstream-consumers` CI job is the gate.

- Native/WASM parity: the WASM `compact_creature` export is
  `compact_creature_json`. Its golden records
  (`neat-core/tests/golden/compact_wasm_parity.json` and
  `compact_unused_wasm_parity.json`) were regenerated, and the regeneration
  added only `"passes"` keys: 99 lines, no other value changed.
  `scripts/check_wasm_compact_parity.ts` grades the built bundle against these
  records in `wasm-bundle.yml`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Reuse the canonical rules and cleanup, and iterate pruning, cleanup,
  folding and IF simplification until the creature is stable — evidence:
  `neat-core/src/compact_creature.rs::iterate_to_stability`,
  `compact_fixed_point.rs::a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`
  — reviewer: met
- **met** — Detect rewrite cycles and non-progress, enforce explicit bounds and
  deadlines, and never turn a timeout into an accepted partial result —
  evidence:
  `compact_creature.rs::fixed_point_loop_tests::a_rewrite_cycle_fails_as_not_stable_at_the_size_derived_cap`,
  `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`
  — reviewer: met
- **met** — Cascade, no-op/idempotence, recurrent, discontinuous, native/WASM
  parity and scale tests; legacy tests not weakened — evidence:
  `neat-core/tests/compact_fixed_point.rs`,
  `compact_input_relay_fold.rs::assert_folds` (restored), golden WASM records —
  reviewer: met
- **partial** — Measure pass count, allocation, runtime, before/after
  neurons/synapses and authoritative score — evidence:
  `neat-core/examples/compact_fixed_point_measure.rs` (table under Evidence) —
  reviewer: partial — reason: the scale-class "score" is output MSE through
  neat-core `activate`; the authoritative NEAT-AI-scorer score was checked only
  on its own small parity fixtures, not at scale
- **met** — Validate end-to-end behaviour and authoritative-scorer
  non-regression — evidence: NEAT-AI-scorer
  `rust_scorer/tests/compaction_score_parity.rs` 6/6 green against this branch,
  plus forward-pass parity in the tests — reviewer: met
- **met** — No per-rule full-dataset scoring; keep the incumbent on failure; no
  manufactured zero edges — evidence: `compact_variants.rs`,
  `assert_compacted_shape` (`zero_edges`) — reviewer: met
- **unrequested** — MCMC draws only on the first pass of a call — reviewer:
  unrequested — reason: the fixed point forced a decision; this keeps the
  pre-existing one-proposal-round contract
  (`compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`)
- **unrequested** — `0.32.0` bump, `RELEASING.md` log entry, lockfiles —
  reviewer: unrequested — reason: repository release process for a breaking
  change

## Test Plan

New test file `neat-core/tests/compact_fixed_point.rs` (8 tests). Each test
checks these invariants:

- the result compiles;
- no dangling edges remain;
- every hidden or constant neuron has an outgoing edge, and every hidden neuron
  has an incoming edge;
- declared outputs are kept;
- no zero edge was manufactured;
- the structure strictly shrank;
- a second call is a `NoOp` with `passes == 1`.

The tests:

- `a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives`: a
  signed-zero edge strands h3, then h2, then h1. The `LOGISTIC` h0 survives
  because `output-0` still reads it. 2 passes; the outputs match hand-computed
  logistic values.
- `a_last_zero_inbound_with_zero_bias_removes_the_neuron` and
  `a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`: in the nonzero
  case, 2·logistic(0.5) is folded into `output-0`'s bias.
- `a_declared_output_fed_only_by_a_zero_edge_is_preserved`.
- `a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop`: the
  self-loop survives, and outputs over 4 stateful records are bit-identical.
- `a_discontinuous_output_and_an_isolated_neuron`.
- `aggressive_pruning_cascades_the_neurons_it_strands`.
- `a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`: 70- and
  200-relay IDENTITY chains fold to the single edge `input-0 -> output-0` in one
  call through native Safe, the JSON ABI and `compact_creature_variants_until`
  (safe and aggressive), with `passes == n + 1`. Red with the old fixed 64-pass
  cap (`Cleanup(NotStable { passes: 64 })`), green at head.

Other new tests:

- `compact_creature.rs` unit module `fixed_point_loop_tests`: a synthetic pass
  that flips a bias forever fails as `NotStable { passes: cap }` at exactly the
  size-derived cap (12 and 32); a pass that settles returns, and `passes`
  accumulates across loops.
- `neat-core/tests/compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`:
  the frozen MCMC case plus an exposed-`IF` gadget (so `passes >= 2`), with a
  rejecting draw. Safe and Aggressive each draw exactly once and apply no
  rescale, and over JSON a single draw `[0.999999]` is enough (`ok: true`). Red
  (3 draws) with the per-pass reborrow, green at head.
- `compact_creature.rs::safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`
  now pins `passes == 2` on the Issue #814 probe-discarded `NoOp`.

- `neat-core/tests/compact_creature.rs::a_single_pass_reaches_the_fixed_point`:
  the exposed-`IF` collapse needs at least 2 passes.
- `neat-core/tests/compact_creature.rs::a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away`.
- `neat-core/tests/compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`:
  4 passes, matching native; a no-op reports 1.
- `neat-core/tests/compact_creature_json.rs::the_response_creature_equals_the_native_result_for_the_same_request`
  now also asserts that JSON `passes` equals native `passes`.

Existing tests changed. In each case the single-pass result is obsolete because
the issue requires that "Newly exposed simplifications should be revisited until
the creature is stable":

- `compact_creature.rs::a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant`
  and
  `::the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop`:
  - Each gains the `identityChainFold` step that pass 2 now performs, and its
    final structure assertion is updated to match.
  - The collapse and back-edge assertions on `steps[0]` and `steps[1]` are kept.
- `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`:
  - The expected step prefix is now the first-pass steps, measured through the
    deadline API.
  - The late-expiry check now looks for the first budget that completes and
    still asserts that its report equals the unlimited run.
- `compact_input_relay_fold.rs`:
  - `assert_folds` is unchanged from the base: Safe and JSON must each equal the
    one-relay primitive result exactly.
  - `ockham_recursive_relay_chain_composes_to_one_observation_edge` takes
    `step1` from `fold_identity_chain` directly, and asserts that one safe call
    reaches the composed form and that the form is stable.
- `compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`:
  the expiry point is now derived from the safe pass count.
- `compact_creature_large.rs`: adds a `passes <= 8` bound; all existing
  assertions are kept.

Results on the final code commit:

- `cargo test --workspace < /dev/null` passed (exit 0).
- `cargo test -p neat-core --test compact_creature --test compact_creature_json --test compact_fixed_point --test compact_input_relay_fold --test compact_legacy_unused --test compact_mcmc --test compact_variants`
  passed (59, 25, 8, 25, 9, 6 and 4 tests).
- `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --check`
  and `scripts/lockfile-freshness.sh --check` are clean. `./quality.sh` was not
  re-run in this pass; the worker re-runs it.
- The base-branch red run is in the earlier commit on this branch: the
  exposed-`IF` and signed-zero stranding fixtures. The 7 new
  `compact_fixed_point.rs` tests were run only at the head. Several of their
  cascades may already hold on the base, because cleanup recursed there too.
