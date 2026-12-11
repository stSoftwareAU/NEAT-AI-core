# PR summary — Issue #894

## Summary

`compact_creature` (`neat-core/src/compact_creature.rs`) used to run its safe
sequence once, so a simplification exposed late in a pass, such as a constant
`IF` condition that cleanup creates after `collapse_constant_if` has already
run, was left in place. The safe sequence (rules 1–9 plus cleanup) now repeats
until a pass records no content change:

- `Aggressive` re-runs that sequence to stability after its speculative prune.
- `PostPrune` repeats its cleanup stage to stability.
- The Issue #814 exactness probe judges **every** pass, so an exact earlier pass
  is kept when a later pass is rejected.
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

- **Non-progress bound.** Each loop's pass cap is
  `8 + 4 · (neurons +
  synapses)` of the creature entering it, the cleanup
  engine's own shape. Rules 1 and 2 fold one relay per pass, so a fixed cap
  would refuse a long chain still making progress. Only a rewrite cycle reaches
  the cap, and it fails as `CleanupError::NotStable` with no creature.
- **Deadlines and incumbent.** The deadline is consulted before every rule of
  every pass, and expiry is `CompactError::DeadlineExceeded` with no creature.
  `compact_creature_variants_until` reports aggressive-stage failures in its
  `aggressive` field and keeps the safe result.
- **Exactness probe per pass.** When the reference carries a role-typed `IF` or
  a discontinuous squash, a pass whose probe outputs move is discarded and ends
  the loop. Its creature and tag transfers are rolled back, and the last
  accepted pass is kept with its steps. A rejected first pass is a `NoOp` with
  `passes == 1`, as on the base. `Safe` and the safe stage of `Aggressive` probe
  against the input. The `Aggressive` continuation probes against the post-prune
  creature it starts from. Unarmed, no clone is taken. One probe at the end
  would discard an exact first pass the base accepted; the pre-PR verifier found
  that on #934.
- **MCMC and edges.** Only the first pass receives the caller's
  `McmcAcceptance`, so a call still makes one proposal round. No rewrite here
  creates exact-zero or tiny edges; producer constructors are #908's scope, and
  this PR does not depend on it.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@45b519791fe0 — since
  2026-12-03T08:55:29Z (issue opened). The worker's check was **not verified**
  because the issue names `compact_creature.rs` without its directory. I ran
  `gh api "repos/…/commits?sha=Develop&since=…&path=neat-core/src/compact_creature.rs"`.
  It lists only `ca0a73d326` (#910), which does not iterate the pipeline. The
  repository has no `INTENT.md`. Classification: **actionable**.
- #893 (the dependency) is closed. #908 is open and deliberately not a
  prerequisite, as the issue's no-cycle note asks.
- NEAT-AI-scorer is not checked out on this run's host, so the authoritative
  scorer run under Evidence comes from an earlier session's host and was not
  repeated after the per-pass probe change.

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    S["safe_pass: rules 1–9 + cleanup"] --> P{"probe armed and outputs moved?"}
    P -- "yes" --> R["restore pre-pass creature and tags; stop"]
    P -- "no" --> C{"content changed?"}
    C -- "yes, below the size-derived cap" --> S
    C -- "yes, cap reached" --> E["Err(CleanupError::NotStable)"]
    C -- no --> D["drop order-only steps, return"]
    A["Aggressive: aggressive_prune + cleanup"] --> S
```

- Measured pass counts:
  - 2 at both large scale classes, and 3 in Aggressive mode;
  - 2 for the multi-hop orphan chain;
  - 4 for the exposed-`IF` fixture, and 6 for the five-relay chain;
  - `n + 1` for an `n`-relay IDENTITY chain (71 and 201 in the tests);
  - 2 for the late-constant STEP fixture, where pass 1 is accepted and pass 2 is
    rejected by the probe;
  - 1 for a no-op, and 1 for a probe-rejected first pass.
- The example
  `cargo run --release -p neat-core --example compact_fixed_point_measure`
  measures pass count, allocation, runtime, before/after size and output error.
  It wraps `System` in a counting global allocator; output MSE is against the
  original over 64 probe records. These figures are from the head, after the
  per-pass probe change. Runtime is indicative only, on a shared, parallel host.

  | Class      | Mode       | Passes | Neurons     | Synapses      | Allocated  | Alloc calls | Peak live | Runtime | Output MSE |
  | ---------- | ---------- | ------ | ----------- | ------------- | ---------- | ----------- | --------- | ------- | ---------- |
  | Medium     | Safe       | 2      | 1054 → 1004 | 12938 → 12438 | 109.5 MiB  | 1,345,614   | 19.0 MiB  | 135 ms  | 2.8e-15    |
  | Medium     | Aggressive | 3      | 1054 → 1004 | 12938 → 12038 | 177.0 MiB  | 2,172,917   | 19.0 MiB  | 173 ms  | 1.3e-13    |
  | Production | Safe       | 2      | 5292 → 5092 | 85836 → 83436 | 728.5 MiB  | 8,631,472   | 127.0 MiB | 1203 ms | 8.4e-15    |
  | Production | Aggressive | 3      | 5292 → 5092 | 85836 → 81436 | 1169.9 MiB | 13,969,298  | 127.0 MiB | 1502 ms | 4.2e-13    |

- Authoritative scorer: an earlier session ran NEAT-AI-scorer's
  `rust_scorer/tests/compaction_score_parity.rs` against this branch, with the
  scorer's `neat-core` dependency pointed at that worktree. All 6 tests passed,
  among them `safe_candidates_keep_error_and_never_raise_structural_cost` and
  `noop_candidate_scores_bit_identically`. That suite uses small fixtures, and
  it predates the per-pass probe.
- Native/WASM parity: the WASM `compact_creature` export is
  `compact_creature_json`. Its golden record
  `neat-core/tests/golden/compact_wasm_parity.json` gained `"passes"` keys and
  six multi-pass cases: `fixed_point_exposed_if`, `fixed_point_relay_chain` and
  `fixed_point_late_constant_step`, each in Safe and Aggressive mode. No
  existing answer changed. `scripts/check_wasm_compact_parity.ts` grades the
  built bundle against this record in `wasm-bundle.yml`.
- `scripts/check-downstream-consumers.sh` was not run locally, because the
  sibling checkouts are not on this host. The required `downstream-consumers` CI
  job passed on #934.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Reuse the canonical Rust rules and cleanup; no duplicate graph
  logic. Iterate safe zero pruning, dead-subgraph cleanup, constant/identity
  folding and eligible IF simplifications until structural/parameter stability —
  evidence: `neat-core/src/compact_creature.rs::iterate_to_stability`,
  `neat-core/tests/compact_fixed_point.rs::a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`
  — reviewer: met
- **met** — Keep existing exactness, role, aggregate, recurrence, ordering,
  validation and metadata/cache contracts — evidence:
  `neat-core/tests/compact_fixed_point.rs::a_probe_rejected_later_pass_keeps_the_exact_first_pass_result`,
  `::an_aggressive_continuation_keeps_the_exact_first_pass_result`,
  `::a_rejected_later_pass_rolls_back_its_tag_transfers`,
  `::a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop` —
  reviewer: met
- **met** — Detect rewrite cycles/nonprogress, impose explicit resource/deadline
  bounds, and return a valid result according to the existing deadline contract.
  Do not turn a timeout into a silently accepted partial result — evidence:
  `neat-core/src/compact_creature.rs::fixed_point_loop_tests::a_rewrite_cycle_fails_as_not_stable_at_the_size_derived_cap`,
  `neat-core/tests/compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`
  — reviewer: met
- **met** — Test cascading removal (including an exact signed-zero edge
  stranding hidden neurons), rewrites exposing earlier rules, no-op and
  idempotence, recurrent and discontinuous edge cases, native/WASM parity, and
  realistic scale performance — evidence:
  `neat-core/tests/compact_fixed_point.rs`,
  `neat-core/tests/compact_creature_large.rs`, the multi-pass golden cases in
  `neat-core/tests/golden/compact_wasm_parity.json` and
  `neat-core/tests/compact_creature_json.rs::the_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on`
  — reviewer: partial — reason: the reviewer found no golden case with two
  content-changing Safe passes. That gap is fixed in this diff: six multi-pass
  cases (Safe passes 4, 6 and 2) and a coverage assertion requiring a Safe
  answer of at least 3 passes
- **partial** — Measure pass count, allocation, runtime, before/after
  neurons/synapses and authoritative score — evidence:
  `neat-core/examples/compact_fixed_point_measure.rs` (table under Evidence) —
  reviewer: partial — reason: the scale-class score is output MSE through
  neat-core `activate`; the authoritative NEAT-AI-scorer score was measured only
  on the scorer's own small parity fixtures, not at scale
- **partial** — No per-rule full dataset scoring for proven exact rewrites;
  validate end-to-end behavior and authoritative scorer non-regression. Preserve
  incumbent on failure — evidence:
  `neat-core/tests/compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`
  — reviewer: partial — reason: the incumbent and no-per-rule-scoring parts are
  met. The scorer run (6/6) was on small fixtures, in an earlier session, before
  the per-pass probe. NEAT-AI-scorer is not on this host, so it was not repeated
- **met** — Whenever a removed synapse was the last **outgoing** connection of a
  hidden or constant neuron, remove that now-unused neuron and all of its
  incoming connections, recursively — evidence:
  `neat-core/tests/compact_fixed_point.rs::a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives`,
  `::a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`,
  `::a_declared_output_fed_only_by_a_zero_edge_is_preserved`,
  `::aggressive_pruning_cascades_the_neurons_it_strands` — reviewer: met
- **met** — Any rewrite introduced by this issue must not fabricate exact-zero
  support edges or random/tiny replacement connections — evidence:
  `assert_compacted_shape` (`zero_edges`) in
  `neat-core/tests/compact_fixed_point.rs` — reviewer: met
- **unrequested** — The exactness probe judges each pass, and the `Aggressive`
  continuation is probed against its post-prune entry state — reviewer:
  unrequested — reason: iterating forced the choice. One probe at the end threw
  away exact passes the base accepted, and an unprobed continuation closed a
  STEP (`a_zero_inward_fold_that_would_close_a_step_is_not_made`)
- **unrequested** — MCMC draws only on the first pass of a call — reviewer:
  unrequested — reason: keeps the pre-existing one-proposal-round contract
  (`neat-core/tests/compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`)
- **unrequested** — The public `CompactReport::passes` field, JSON `"passes"`,
  and `PostPrune` iterating its cleanup stage — reviewer: unrequested — reason:
  the issue asks to measure pass count, and cleanup is part of the fixed point
- **unrequested** — `0.32.0` bump, `RELEASING.md` log entry, lockfiles —
  reviewer: unrequested — reason: the repository's release process for a
  breaking change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — PR summary contradicted the head (64-pass diagram, STEP
  `passes == 2`, deadline prefix via the deadline API, 8 tests) — evidence:
  `docs/archive/pr-summaries/pr-summary-894.md:72` — reason: fixed in this diff
- **violation** — TDD: the tag rollback on a rejected pass had no test reaching
  it — evidence: `neat-core/src/compact_creature.rs:743` — reason: fixed in this
  diff (`a_rejected_later_pass_rolls_back_its_tag_transfers`, red with the line
  removed)
- **violation** — doc made false: `compact_creature_with_tags_until` said any
  exactness rejection leaves metadata unchanged — evidence:
  `neat-core/src/compact_creature.rs:474` — reason: fixed in this diff
- **violation** — doc made false: the constant-merge module doc said the probe
  returns the input unchanged — evidence:
  `neat-core/src/compact_constant_merge.rs:66` — reason: fixed in this diff
- **violation** — doc made false: "runs after the safe pass" — evidence:
  `RELEASING.md:492` — reason: fixed in this diff
- **violation** — doc made false: a test comment named the deleted
  `exactness_probe` — evidence: `neat-core/tests/compact_creature.rs:2210` —
  reason: fixed in this diff
- **clean** — the probe has one home (`safe_pass_to_stability`) and every call
  site is reached by a test; rejection returns the pre-pass state and counts the
  pass; single MCMC draw; error paths drop candidate tags; independent oracles
  (hand-derived 1.0 at each probe record); no vacuous oracles; "what" tests; no
  duplicated rule logic; Australian English. Optional notes not acted on:
  `#[allow(clippy::too_many_arguments)]` on `safe_pass_to_stability`, and long
  unwrapped lines in `README.md:1779` and
  `neat-core/src/compact_behaviour_guard.rs`.

## Test Plan

New test file `neat-core/tests/compact_fixed_point.rs` (11 tests). Its shape
tests check the following through `assert_compacted_shape`:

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
  200-relay chains fold to `input-0 -> output-0` in one call through native
  Safe, JSON and `compact_creature_variants_until`, with `passes == n + 1`.
- `a_probe_rejected_later_pass_keeps_the_exact_first_pass_result`: on the
  late-constant STEP fixture, Safe, variants-safe and JSON variants are
  `Changed`, with `passes == 2`. `d` and the zero edges are gone and the
  rejected merge is not applied (`a -> h` stays). The output is the hand-derived
  1.0 at x = -1, 0, 0.1 and 0.5, and a second call is a `NoOp`. Red against the
  pre-fix head (`left: NoOp, right: Changed`).
- `an_aggressive_continuation_keeps_the_exact_first_pass_result`: the same
  fixture through Aggressive, variants-aggressive and JSON. It was red with the
  continuation unprobed (output 0.0 instead of 1.0 at x = -1).
- `a_rejected_later_pass_rolls_back_its_tag_transfers`: a non-freezing tag on
  `a -> h` survives `compact_creature_with_tags_until`. It was red with
  `*tags = saved_tags;` removed (`left: None`).

Other new tests:

- `neat-core/src/compact_creature.rs` unit module `fixed_point_loop_tests`: a
  synthetic pass that flips a bias forever fails as `NotStable { passes: cap }`
  at exactly the size-derived cap (12 and 32). A pass that settles returns, and
  `passes` accumulates across loops.
- `neat-core/tests/compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`:
  Safe and Aggressive each draw exactly once. It was red (3 draws) with the
  per-pass reborrow.
- `neat-core/tests/compact_creature.rs::a_single_pass_reaches_the_fixed_point`
  and `::a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away`.
- `neat-core/tests/compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`:
  4 passes, matching native. Its fixture is now the shared
  `exposed_if_fixture()`, and its assertions are unchanged.
- `neat-core/tests/compact_creature_json.rs::the_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on`
  now also requires a Safe answer of at least 3 passes.

Existing tests changed. Most single-pass expectations are obsolete because the
issue requires that "Newly exposed simplifications should be revisited until the
creature is stable":

- `compact_creature.rs::a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant`
  and
  `::the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop`
  each gain the `identityChainFold` step that pass 2 performs, and their final
  structure assertion is updated. The `steps[0]` and `steps[1]` assertions are
  kept.
- `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`:
  - The first-pass prefix is the longest prefix of the full report's steps whose
    `SAFE_RULE_ORDER` positions strictly increase. It no longer comes from the
    deadline API.
  - With `Deadline::check` mutated to report `steps_completed: 0`, it goes red.
  - The late-expiry check takes the first budget that completes and asserts its
    report equals the unlimited run.
- `compact_creature.rs::safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`:
  - `passes` is now `1`, because the rejected first pass ends the loop.
  - `NoOp`, the empty steps, the unchanged creature and the output assertions
    are kept.
- `compact_input_relay_fold.rs`: `assert_folds` is unchanged from the base.
  `ockham_recursive_relay_chain_composes_to_one_observation_edge` takes `step1`
  from `fold_identity_chain` directly, and asserts one safe call reaches the
  composed form.
- `compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`:
  the expiry point is derived from the safe pass count.
- `compact_creature_large.rs`: adds a `passes <= 8` bound; all existing
  assertions are kept.

Results at the head:

- `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!"), run
  after the last code commit.
- `cargo test -p neat-core --test compact_creature --test compact_creature_json --test compact_fixed_point --test compact_input_relay_fold --test compact_legacy_unused --test compact_mcmc --test compact_variants`
  passed (59, 25, 11, 25, 9, 6 and 4 tests).
- `deno test --allow-read tests/wasm_compact_parity_test.ts` passed (22 tests).
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt` are
  clean.
- The fixed-point and cascade tests in `compact_fixed_point.rs` were run only at
  the head. Several cascades may already hold on the base, because cleanup
  recursed there too. The new golden cases have not yet been graded against a
  built bundle; that first happens in `wasm-bundle.yml` after merge.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
