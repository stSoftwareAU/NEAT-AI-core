# Score-verified near-zero pruning for IF and other eligible synapses

## Summary

This PR makes three changes:

- **`IF` roles.** `aggressive_prune`, the shared speculative prune, can now
  remove eligible role-typed `IF` edges. Each role keeps at least one inbound
  edge.
- **Safe no-ops.** `CompactMode::Aggressive` now also runs when the safe stage
  changed nothing.
- **Score-verified driver.** A new native driver, `score_verified_prune`,
  removes candidates in batches. It keeps a batch only when the caller's scorer
  reports a strictly higher score than a like-for-like baseline: the input after
  one Safe compaction. A `Changed` result always drops the memetic record, as
  every changing compaction does; a `NoOp` returns the input untouched. There is
  no new scoring budget: the search costs at most `2n − 1` trial scores for `n`
  candidates, and the caller's existing deadline bounds it in time.

The speculative prune never removes a weight of exactly `0.0`; signed zeros stay
with the exact pass (#893/#908). Still outstanding:

- contribution-based candidate selection (candidates are nominated and ordered
  by `|weight|`; contribution is judged only through the caller's score);
- a JSON/WASM entry point for the driver;
- a deadline during the search refuses with no creature (the canonical
  compaction contract), so accepted batches are lost rather than returned;
- `CompactMode::Aggressive` and the JSON `aggressive` / `variants` modes still
  produce an unscored, threshold-pruned variant, now also for `IF` roles and on
  safe no-ops.

Part of #895.

## Spec

### Intent and Rationale

- Removing a small nonzero weight is never exact. Core therefore only nominates
  candidates and compacts each trial with the canonical engine. The caller's
  scorer decides through a closure, so core holds no dataset, cost or sampling
  policy (the ownership fence).
- Scoring batches and bisecting the rejected ones costs far less than one full
  scoring pass per edge:
  - 256 candidates with one harmful edge: 17 scores.
  - every candidate good: 1 score.
- The safe-no-op gate made the aggressive mode return nothing for a creature the
  safe rules could not improve, even when that creature held a tiny edge. That
  gate is removed. A safe pass that the exactness probe rejected still leaves
  the input as it was, so the rejected rewrite is never applied.

### Essential Design Decisions

- **One owner of the pruning rule.** Every trial is built by calling
  `aggressive_prune` with every edge outside the batch frozen. That one function
  protects:
  - frozen edges;
  - the last edge of each `IF` role;
  - an output's last inbound edge;
  - non-finite weights and exact zeros.

  Each trial is then compacted with `CompactMode::Safe`, which runs the #894
  fixed-point cleanup and passes the caller's `feedback_loop` through.
- **A like-for-like baseline.** The input is compacted once with `Safe`. That
  creature is the baseline, and the candidates are nominated from it, so a gain
  from the Safe rewrite alone is never credited to a pruned batch. When nothing
  is accepted, the original input is returned unchanged as a `NoOp`.
- **Acceptance.** A batch is accepted only on a strictly higher `score`. When
  the scorer reports `out_of_sample`, that value must not get worse either. Two
  malformed scores are refused as errors: an `out_of_sample` value present on
  one side only, and any non-finite value. Thresholds only select candidates;
  the driver removes nothing on weight alone.
- **No new budget knob.** `ScoreVerifiedOptions` carries only the knobs
  `CompactMode::Aggressive` already has: `weight_threshold`, `frozen_synapses`
  and `feedback_loop`. The search is bounded by construction (the full
  bisection tree, `2n − 1` trials) and in time by the caller's `expired`
  deadline, which refuses with `CompactError::DeadlineExceeded` and leaves the
  caller's tags untouched.
- **Metadata.** Tags are carried and retained for the surviving edges;
  `semantic_version` and `forward_only` are kept. The memetic record is dropped
  on every `Changed` result, including when the trial's Safe compaction was
  itself a `NoOp`, matching `CompactMode::Aggressive` for the same removal.
- **Deviations.**
  - Candidates are selected and ordered by `|weight|` only. Contribution (weight
    × source activation) needs activation data that only the caller's scorer
    holds. The owner's comments show such edges have weights above 1e-6, so the
    caller passes a larger `weight_threshold`, and the scorer verifies each
    removal.
  - The aggressive mode now prunes on a safe no-op. This departs from the frozen
    TypeScript `compactCreatureVariants`, and it is recorded as a
    documented-behaviour break in the `RELEASING.md` 0.36.0 entry. The break
    ships in one PR, following the 0.27.0 precedent, because no consumer has
    switched to native compaction and no signature changed.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@fa4021f82ae0 — since
  2026-12-03T08:55:31Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The owner's issue comments report single-synapse removals where `|w|` is above
  1e-6 and `|w|` times the source activation is near 1e-7. Each such removal
  raised the full-corpus score. That is why a rejected batch is bisected down to
  single edges.
- Dependency #780 is still open. This change needs nothing from it, and #893,
  #894 and #908 are closed.

## Evidence

This is a backend change to the Rust library only; there is no UI.

```mermaid
flowchart TD
    A[input creature] --> S["compact once with CompactMode::Safe"]
    S --> B["baseline = scorer(Safe input)"]
    S --> C["candidates = what aggressive_prune would remove<br/>(no zeros, frozen, last role, last output inbound)"]
    C --> D[stack: one batch of all candidates, ordered by abs weight]
    D --> E{deadline expired?}
    E -- yes --> Z["DeadlineExceeded: no creature, caller's tags untouched"]
    E -- no --> F["aggressive_prune with every edge outside the batch frozen"]
    F --> G["compact with CompactMode::Safe (#894 fixed point)"]
    G --> H[scorer trial]
    H --> I{strictly higher score and<br/>out-of-sample not worse?}
    I -- yes --> J[accept: current = trial, tags carried]
    I -- no, batch > 1 --> K[bisect: push both halves, first half next]
    I -- no, single edge --> L[drop]
    J --> D
    K --> D
    L --> D
    D -->|stack empty| R{"any batch accepted?"}
    R -- yes --> CH["Changed: memetic dropped, tags written back"]
    R -- no --> NO["NoOp: the input unchanged, memetic kept"]
```

Deterministic work counts asserted in tests (no timings):

| Case                                                        | Candidate scores |
| ----------------------------------------------------------- | ---------------- |
| every candidate good, `plain` fixture                       | 1                |
| 6 candidates, constant scorer (full bisection tree, 2n − 1) | 11               |
| tiny MINIMUM/MEAN edge + harmless edge (root, two halves)   | 3                |
| 1 harmful of 8 (1 + 2·log2 8)                               | 7                |
| 1 harmful of 256 (1 + 2·8)                                  | 17               |
| `MEDIUM` large creature, every tiny edge good               | 1                |

Indicative bench timings from
`cargo bench --bench compact_creature -- score_verified`, taken on a shared,
parallel host. They gate nothing. The scorer is the trivial `-(synapses.len())`,
so they measure core's own cost (Safe compaction, nomination, one trial):

- `medium`: 193 ms (178–211 ms)
- `production` (5,300 neurons, about 87k synapses): 1.90 s (1.77–2.07 s)

Owner step: compare these on a quiet machine before quoting them as performance
figures.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

Verdicts are from the spec reviewer re-run over this head's diff.

- **met** — Extend the existing shared Rust speculative pruning path to eligible
  role-typed IF edges — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::a_tiny_condition_role_edge_with_a_sibling_is_removed`,
  `neat-core/tests/compact_score_verified.rs::only_the_unpinned_tiny_edges_are_nominated_and_accepted`
  — reviewer: met
- **met** — retaining required roles and
  validation/frozen-edge/recurrent/aggregate constraints — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::the_last_edge_of_each_role_is_kept_even_when_tiny`,
  `::a_pruned_if_creature_still_passes_topology_validation`,
  `::a_frozen_tiny_role_edge_is_kept`,
  `neat-core/tests/compact_score_verified.rs::a_recurrent_creature_keeps_its_backward_edge_under_a_feedback_loop`,
  `::a_tiny_edge_that_is_the_minimum_term_is_kept`,
  `::a_tiny_edge_that_counts_in_a_mean_is_kept`,
  `::a_tiny_edge_that_never_wins_a_maximum_is_removed` — reviewer: met
- **met** — Audit the safe-no-op gate so a legitimate speculative candidate is
  not missed, without bypassing failed safety checks — evidence:
  `neat-core/tests/compact_creature.rs::aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`,
  `::aggressive_compaction_does_not_bypass_a_rejected_safe_rewrite`,
  `neat-core/tests/compact_variants.rs::variants_prune_a_tiny_edge_when_the_safe_report_is_a_no_op`
  — reviewer: met
- **met** — Thresholds are candidate-selection heuristics only; use existing
  configurable policy/defaults and evidence rather than add unnecessary knobs —
  evidence: `neat-core/src/compact_score_verified.rs` (`ScoreVerifiedOptions`
  holds only `weight_threshold`, `frozen_synapses` and `feedback_loop`;
  `max_candidate_scores` removed), `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD` in the
  bench and the large test — reviewer: met
- **partial** — Use magnitude/contribution and IF decision-boundary tests as
  appropriate. Small threshold changes can flip a branch. — evidence:
  `neat-core/tests/compact_score_verified.rs::a_tiny_condition_edge_that_flips_the_if_branch_is_kept`,
  `::a_tiny_edge_that_is_the_minimum_term_is_kept`,
  `::a_tiny_edge_that_counts_in_a_mean_is_kept` — reviewer: partial — reason:
  candidates are chosen and ordered by `|weight|` only, with no contribution
  term; contribution counts only through the caller's score
- **met** — Recursively compact each candidate using the canonical engine,
  preserve metadata — evidence:
  `neat-core/tests/compact_score_verified.rs::a_changed_result_drops_the_memetic_record_when_the_safe_stage_changes_nothing`,
  `::a_changed_result_drops_the_memetic_record_when_the_safe_stage_rewrites`,
  `::a_no_op_returns_the_memetic_record_untouched`,
  `::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`,
  `::an_accepted_batch_drops_the_removed_edges_tags_and_keeps_the_rest` —
  reviewer: met
- **partial** — evaluate with the authoritative scorer under identical dataset,
  cost, growth cost and sampling settings, and accept only a strictly higher
  score; validate out-of-sample where applicable — evidence:
  `neat-core/tests/compact_score_verified.rs::a_gain_from_the_safe_rewrite_is_not_credited_to_a_harmful_batch`,
  `::an_equal_score_is_rejected_and_costs_the_full_bisection_tree`,
  `::a_worse_out_of_sample_score_rejects_an_in_sample_improvement` — reviewer:
  partial — reason: nothing enforces that the caller's `FnMut` scorer keeps the
  same dataset, cost and sampling settings between calls, and no test drives
  the authoritative NEAT-AI scorer
- **met** — Do not promote on a lower score or silently claim exact equivalence
  — evidence:
  `neat-core/tests/compact_score_verified.rs::an_equal_score_is_rejected_and_costs_the_full_bisection_tree`,
  `::one_harmful_edge_among_eight_is_kept_and_the_rest_removed`, README
  "Score-verified pruning (Issue #895)" — reviewer: met
- **partial** — Avoid an expensive full scoring pass per edge; batch or bisect
  candidates within existing budgets, respecting deadline/rollback contracts —
  evidence:
  `neat-core/tests/compact_score_verified.rs::a_256_candidate_creature_costs_far_fewer_scores_than_edges`,
  `::a_deadline_after_an_accepted_batch_leaves_the_callers_tags_untouched`,
  `::a_scorer_failure_after_an_accepted_batch_leaves_the_callers_tags_untouched`
  — reviewer: partial — reason: the worst case is `2n − 1` Safe compactions and
  scores, more than one per edge; the only bound is the deadline, and when it
  fires every accepted gain is discarded
- **met** — Include exact and near-zero positive/negative weights, boundary
  flips, frozen and last-role edges, no safe changes, and scorer
  rejection/acceptance tests — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`,
  `neat-core/tests/compact_score_verified.rs::only_the_unpinned_tiny_edges_are_nominated_and_accepted`,
  `::one_harmful_edge_among_eight_is_kept_and_the_rest_removed`,
  `::a_no_op_returns_the_memetic_record_untouched` — reviewer: met
- **partial** — Benchmark realistic large creatures — evidence:
  `neat-core/benches/compact_creature.rs` (`score_verified` group: medium
  193 ms, production 1.90 s, indicative),
  `neat-core/tests/compact_creature_large.rs::score_verified_prune_of_a_large_creature_accepts_every_tiny_edge_in_one_score`
  — reviewer: partial — reason: the bench times only the accept-everything,
  one-trial path; the bisection path with harmful edges is not benchmarked
- **partial** — ensure native/WASM parity and all existing tests — evidence:
  `neat-core/tests/compact_creature_json.rs::aggressive_json_prunes_a_tiny_if_role_edge_exactly_as_native`,
  `::aggressive_json_keeps_the_only_tiny_edge_of_an_if_role`,
  `cargo test --workspace` (1,966 passed, 0 failed) — reviewer: partial —
  reason: `score_verified_prune` has no JSON or WASM entry point, so there is no
  driver parity, and no wasm32 build was run
- **partial** — Shared Rust implementation only; callers own authoritative
  scoring/promotion through existing interfaces. Public synthetic fixtures only.
  — evidence: `neat-core/src/compact_score_verified.rs` (caller-owned scorer
  closure; synthetic fixtures only) — reviewer: partial — reason: without a
  JSON/WASM entry point NEAT-AI cannot reach the shared driver through its
  existing interface
- **met** — Every candidate must run #894's recursive last-synapse neuron
  cleanup, preserving live bias contributions and declared I/O. — evidence:
  `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`
  — reviewer: met
- **partial** — Default to bounded batches and bisection; an individual
  candidate may be tested only within the existing budget when a batch cannot be
  accepted — evidence:
  `neat-core/tests/compact_score_verified.rs::one_harmful_edge_among_eight_is_kept_and_the_rest_removed`
  — reviewer: partial — reason: the root batch is every candidate (batch size
  unbounded), and single-edge trials are bounded only by the deadline
- **met** — Keep exact signed-zero handling in #893/#908, not a duplicate
  speculative pass. — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`,
  `::a_zero_edge_counts_as_the_kept_inbound_for_outputs_and_if_roles` —
  reviewer: met
- **partial** — No blanket epsilon or automatic removal based on weight alone. —
  evidence: `neat-core/src/compact_score_verified.rs` (`improves`) — reviewer:
  partial — reason: the driver removes only on a strictly better score, but this
  PR widens the unscored weight-only `CompactMode::Aggressive` / JSON
  `aggressive` / `variants` path to `IF`-role edges and safe no-ops, so a
  branch-flipping variant can be offered on weight alone
- **unrequested** — `aggressive_prune` pins exact `±0.0` for every caller, and a
  pinned zero counts as a kept inbound edge — reviewer: unrequested — reason:
  follows the signed-zero line; the #823 MAXIMUM zero-term guard would otherwise
  break once the prune runs on safe no-ops
- **unrequested** — `NonFiniteScore` / `OutOfSampleMismatch` errors and the
  `baseline` / `best` / `candidates` / `candidate_scores` report fields —
  reviewer: unrequested — reason: they report a malformed score loudly, and they
  carry the deterministic work-count evidence
- **unrequested** — the `RELEASING.md` 0.36.0 entry and the README /
  research-doc text — reviewer: unrequested — reason: `RELEASING.md` requires a
  log entry for a documented-behaviour break; the version number is the
  expected auto-bump, not something the diff sets
- **unrequested** — `docs/archive/handover/issue-895.md` — reviewer:
  unrequested — reason: a worker-written note from an interrupted run, not an
  issue deliverable

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `AGENTS.md`
and `RELEASING.md`, which are its standards.

- **violation** — AGENTS.md oracle rule 3: three "tags untouched" assertions
  compared an empty sidecar with itself — evidence:
  `neat-core/tests/compact_score_verified.rs` — reason: fixed in this diff
  (`an_equal_score_is_rejected_and_costs_the_full_bisection_tree`,
  `an_expired_deadline_refuses_and_leaves_the_tags_alone` and
  `a_scorer_failure_is_passed_through_and_the_tags_stay_put` now seed the
  non-empty `tagged()` fixture and assert that it is non-empty)
- **clean** — Checked:
  - "what not how" (review-enforced): tests assert creatures, report fields,
    typed errors and real `activate` outputs;
  - oracle rule 1: literal derived values beside every parity check;
  - oracle rule 3 elsewhere: the bisection counts carry their derivations;
  - single owner: no second pruning rule;
  - the width check runs before any walk;
  - the ownership fence: scoring stays with the caller;
  - `RELEASING.md`: the 0.36.0 entry and the `feat(compact)!:` marker;
  - the `unsafe` / SIMD / wasm cfg code and `float_roundtrip` are untouched;
  - every edited existing expectation still fails without its code.

  Optional notes this PR leaves alone:
  - `DeadlineExceeded.steps_completed` carries the trial-score count.
  - The driver's `key_of` matching restates the key logic in `aggressive_pass`.

## Test Plan

- `./quality.sh < /dev/null` passed on `2b22ecd`. At this head: `cargo fmt`,
  `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` (1,966 passed, 0 failed) ran green; the worker
  re-runs `./quality.sh` before the PR.
- New `neat-core/tests/compact_score_verified.rs` (28 tests) covers:
  - acceptance and rejection and the bisection counts;
  - the memetic record on `Changed` (Safe-stable input and Safe-rewritten
    input) and on `NoOp`, with `semantic_version` and `forward_only` kept;
  - MINIMUM and MEAN tiny edges whose contribution is not tiny (kept), with a
    MAXIMUM control (removed), through the real forward pass;
  - out-of-sample scores and the `IF` branch flip;
  - frozen and last-role edges, and zeros;
  - the fixed point and the declared width;
  - the deadline, NaN refusals, and tag carry and rollback;
  - recurrence:
    `a_recurrent_creature_keeps_its_backward_edge_under_a_feedback_loop`, plus
    its control
    `without_a_feedback_loop_the_same_trial_also_sheds_the_backward_edge`.
- Red checks in this pass:
  - with the `current.memetic = None` line removed,
    `a_changed_result_drops_the_memetic_record_when_the_safe_stage_changes_nothing`
    failed (`left: Some(MemeticExport { biases: {"output-0": 0.25}, … })`,
    `right: None`); the rewrite test stayed green, because the Safe
    rewrite already drops the record on that path, and the `NoOp` test never
    reaches that line;
  - with `improves` mutated to accept every trial, the MINIMUM and MEAN tests
    failed and the MAXIMUM control passed. Both mutations were reverted.
- `max_candidate_scores` / `budget_exhausted` were removed, and with them
  `the_budget_stops_the_search_and_reports_it`; the worst-case bound is pinned
  by `an_equal_score_is_rejected_and_costs_the_full_bisection_tree` (`2n − 1`).
- `a_gain_from_the_safe_rewrite_is_not_credited_to_a_harmful_batch` is the
  regression test for the raw-input baseline. Against the pre-fix driver it
  failed with `left: Changed, right: NoOp`; it passes after `2b22ecd`. Its
  penalty-0.5 control shows that a genuinely better batch is still accepted.
- `neat-core/tests/compact_creature_json.rs` adds
  `aggressive_json_prunes_a_tiny_if_role_edge_exactly_as_native` and
  `aggressive_json_keeps_the_only_tiny_edge_of_an_if_role`. Each asserts that
  the JSON creature equals the native one, with literal edge checks.
- `neat-core/tests/compact_aggressive_prune.rs` adds tests for `IF` roles, role
  retention, untyped and unknown roles, the threshold, validation and zeros.
  Before the change:
  - five were red before the eligibility change;
  - `exact_zero_weights_of_either_sign_are_never_removed` was red before the
    zero pin;
  - `a_zero_edge_counts_as_the_kept_inbound_for_outputs_and_if_roles` already
    passed, so it only pins current behaviour.
- `neat-core/tests/compact_creature.rs`, `neat-core/tests/compact_variants.rs`
  and `neat-core/tests/compact_creature_large.rs` gain the new tests named under
  Acceptance Criteria.
- Existing tests edited:
  - **`compact_creature.rs::aggressive_is_a_no_op_when_the_safe_pass_is_a_no_op`**,
    now `aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`.
    - Why: the issue line "Audit the safe-no-op gate so a legitimate speculative
      candidate is not missed" makes the old expectation untrue.
    - Still covered: the safe-`NoOp` precondition is kept, and
      `aggressive_is_a_no_op_when_neither_safe_nor_the_prune_change_anything`
      still covers the `NoOp` case.
  - **`compact_aggressive_prune.rs::an_if_output_keeps_every_typed_tiny_edge`**,
    now `an_if_output_keeps_the_only_tiny_edge_of_each_role`.
    - Why: the role-retention guard now keeps these edges, not a blanket pin.
    - Still covered: only the name changed; the fixture and assertions are the
      same.
  - **`compact_variant_boundaries.rs`**:
    - The `aggressive_variants` case now expects only the tiny edge to be
      pruned: `Changed`, the zero term present, the output still exactly 0.0,
      and native equal to JSON.
    - Unchanged: every safe-mode and `aggressive_equal` `noOp` assertion.
  - **`compact_score_verified.rs`**: the three tag-contract tests now seed
    `tagged()`. This tightens them; no assertion was removed. The
    `budget_exhausted` assertions went with the removed field.
- Not run:
  - the NEAT-AI authoritative scorer at production scale;
  - `scripts/check-downstream-consumers.sh` (the `downstream-consumers` CI job
    runs it; no public signature changed);
  - a wasm32 build (`wasm-bundle.yml` builds it after merge; no wasm-cfg code
    changed).

Remaining risk: the outstanding items under Summary.
