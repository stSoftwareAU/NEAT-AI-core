# Score-verified near-zero pruning for IF and other eligible synapses

## Summary

This PR does three things:

- The shared speculative prune (`aggressive_prune`) can now remove eligible role-typed `IF` edges.
- The aggressive mode now runs even when the safe stage changed nothing.
- A new native driver, `score_verified_prune`, removes candidates in batches and keeps a batch only when the caller's scorer gives a strictly higher score.

Exact signed zeros stay with the exact pass (#893/#908), so the speculative prune never removes a weight of exactly `0.0`. Contribution-based selection, a JSON/WASM entry point for the driver, and a benchmark run at scale are still outstanding. Part of #895.

## Spec

### Intent and Rationale

- Small nonzero weights can be worth removing, but removing one is never exact. Core therefore nominates candidates and compacts each trial with the canonical engine. The caller's authoritative scorer decides, through a closure, so core holds no dataset, cost or sampling policy.
- Scoring in batches and bisecting a rejected batch keeps the cost far below one full scoring pass per edge. On 256 candidates with one harmful edge it costs 17 scores. When every candidate is good, it costs one.
- The safe-no-op gate made the aggressive mode return nothing for a creature the safe rules could not improve, even when it held a tiny edge. That gate is removed. A safe pass the exactness probe rejected still leaves the input, so the rejected rewrite is never applied.

### Essential Design Decisions

- **One pruning rule owner.** `score_verified_prune` builds every trial by calling `aggressive_prune` with every edge outside the batch frozen. Frozen edges, the last edge of each `IF` role, an output's last inbound, non-finite weights and exact zeros are protected by that one function. Each trial is then compacted with `CompactMode::Safe`, which runs #894's fixed-point cleanup.
- **`IF` eligibility.** An edge into an `IF` is a candidate only when its role parses to condition, positive or negative, and only while that role keeps another inbound edge (the first tiny edge survives otherwise). An untyped edge into an `IF`, and any typed edge into a non-`IF` target, stay pinned.
- **Acceptance.** A batch is accepted only on a strictly higher `score`. When the scorer reports `out_of_sample`, that value must not get worse either. An `out_of_sample` value present on only one side, or any non-finite value, is refused as an error. Thresholds only select candidates; nothing is removed on weight alone.
- **Deviations and assumptions.**
  - `max_candidate_scores` is a new parameter: core has no existing scoring budget to reuse.
  - The baseline is the score of the creature exactly as passed in. Callers should pass a creature already compacted with `Safe`, because otherwise a trial's gain can come from the safe rewrite rather than the pruned batch.
  - The aggressive mode now prunes when the safe pass is a no-op. This is a deliberate departure from the frozen TypeScript `compactCreatureVariants`, recorded as a breaking change in `RELEASING.md` (0.36.0 entry).

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@fa4021f82ae0 — since 2026-12-03T08:55:31Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The owner's issue comments report single-synapse removals where `|w|` is above one millionth (1e-6) but `|w|` times the source activation is near 1e-7, each raising the full-corpus score. That is why the driver bisects down to single edges whenever a batch is rejected.
- Dependency #780 is still open. This change needs nothing from it: #780 is the family-wide release and ownership gate, and #893, #894 and #908 are closed.

## Evidence

Backend (Rust library) change only; there is no UI.

```mermaid
flowchart TD
    A[input creature] --> B[baseline = scorer input]
    A --> C["candidates = what aggressive_prune would remove<br/>(no zeros, frozen, last role, last output inbound)"]
    C --> D[stack: one batch of all candidates, ordered by abs weight]
    D --> E{budget left?}
    E -- no --> Z[stop: budget_exhausted]
    E -- yes --> F["aggressive_prune with every edge outside the batch frozen"]
    F --> G["compact with CompactMode::Safe (#894 fixed point)"]
    G --> H[scorer trial]
    H --> I{strictly higher score and<br/>out-of-sample not worse?}
    I -- yes --> J[accept: current = trial, tags carried]
    I -- no, batch > 1 --> K[bisect: push both halves, first half next]
    I -- no, single edge --> L[drop]
    J --> D
    K --> D
    L --> D
```

Deterministic work counts asserted in tests (no timings):

| Case | Candidate scores |
|---|---|
| every candidate good, `plain` fixture | 1 |
| 6 candidates, constant scorer (full bisection tree, 2n − 1) | 11 |
| 1 harmful of 8 (1 + 2·log2 8) | 7 |
| 1 harmful of 256 (1 + 2·8) | 17 |
| `MEDIUM` large creature, every tiny edge good | 1 |

`neat-core/benches/compact_creature.rs` gains a `score_verified` group for the `medium` and `production` creatures. It was compiled with `--no-run` but not timed in this run.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Extend the existing shared Rust speculative pruning path to eligible role-typed IF edges — evidence: `neat-core/tests/compact_aggressive_prune.rs::a_tiny_condition_role_edge_with_a_sibling_is_removed` — reviewer: met
- **partial** — retaining required roles and validation/frozen-edge/recurrent/aggregate constraints — evidence: `neat-core/tests/compact_aggressive_prune.rs::the_last_edge_of_each_role_is_kept_even_when_tiny`, `::a_pruned_if_creature_still_passes_topology_validation`, `::a_frozen_tiny_role_edge_is_kept`, `neat-core/tests/compact_variant_boundaries.rs` (MAXIMUM) — reviewer: partial — reason: roles, validation, frozen edges and the MAXIMUM aggregate are tested; no test covers a recurrent (`forward_only: false`) creature
- **met** — Audit the safe-no-op gate so a legitimate speculative candidate is not missed, without bypassing failed safety checks — evidence: `neat-core/tests/compact_creature.rs::aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`, `::aggressive_compaction_does_not_bypass_a_rejected_safe_rewrite`, `neat-core/tests/compact_variants.rs::variants_prune_a_tiny_edge_when_the_safe_report_is_a_no_op` — reviewer: partial — reason: the reviewer flagged that the probe-rejected path was untested; `aggressive_compaction_does_not_bypass_a_rejected_safe_rewrite` was added after the review and covers it
- **partial** — Thresholds are candidate-selection heuristics only; use existing configurable policy/defaults and evidence rather than add unnecessary knobs — evidence: `neat-core/src/compact_score_verified.rs` (the existing `weight_threshold` and `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`) — reviewer: partial — reason: `max_candidate_scores` is a new parameter, because core has no existing scoring budget
- **partial** — Use magnitude/contribution and IF decision-boundary tests as appropriate. Small threshold changes can flip a branch. — evidence: `neat-core/tests/compact_score_verified.rs::a_tiny_condition_edge_that_flips_the_if_branch_is_kept` — reviewer: partial — reason: candidates are chosen and ordered by `|weight|` only; contribution (weight times source activation) is not used
- **met** — Recursively compact each candidate using the canonical engine, preserve metadata — evidence: `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`, `::an_accepted_batch_drops_the_removed_edges_tags_and_keeps_the_rest` — reviewer: partial — reason: the reviewer saw no test on accepted-result tags; that test was added after the review. The memetic record is dropped on a `Changed` result, as every compaction does
- **partial** — evaluate with the authoritative scorer under identical dataset, cost, growth cost and sampling settings, and accept only a strictly higher score; validate out-of-sample where applicable — evidence: `neat-core/tests/compact_score_verified.rs::an_equal_score_is_rejected_and_costs_the_full_bisection_tree`, `::a_worse_out_of_sample_score_rejects_an_in_sample_improvement` — reviewer: partial — reason: one caller closure scores the baseline and every trial, but core cannot check that the caller keeps dataset, cost and sampling identical; the NEAT-AI authoritative scorer was not run in this run
- **met** — Do not promote on a lower score or silently claim exact equivalence — evidence: `neat-core/src/compact_score_verified.rs` (`improves`), README "Score-verified pruning (Issue #895)" — reviewer: met
- **met** — Avoid an expensive full scoring pass per edge; batch or bisect candidates within existing budgets, respecting deadline/rollback contracts — evidence: `neat-core/tests/compact_score_verified.rs::a_256_candidate_creature_costs_far_fewer_scores_than_edges`, `::the_budget_stops_the_search_and_reports_it`, `::a_deadline_after_an_accepted_batch_leaves_the_callers_tags_untouched` — reviewer: partial — reason: the reviewer's concern was that the budget is new rather than existing; that is recorded under the thresholds criterion
- **met** — Include exact and near-zero positive/negative weights, boundary flips, frozen and last-role edges, no safe changes, and scorer rejection/acceptance tests — evidence: `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`, `neat-core/tests/compact_score_verified.rs::only_the_unpinned_tiny_edges_are_nominated_and_accepted`, `::one_harmful_edge_among_eight_is_kept_and_the_rest_removed` — reviewer: met
- **partial** — Benchmark realistic large creatures — evidence: `neat-core/benches/compact_creature.rs` (`score_verified` group), `neat-core/tests/compact_creature_large.rs::score_verified_prune_of_a_large_creature_accepts_every_tiny_edge_in_one_score` — reviewer: missing — reason: the bench and the large-creature work-count test were added after the review; the bench was compiled but not run, so no timings exist
- **partial** — ensure native/WASM parity and all existing tests — evidence: `neat-core/tests/compact_variant_boundaries.rs` (native vs `compact_creature_json`), `neat-core/tests/compact_creature_json.rs` (golden unchanged), `./quality.sh` — reviewer: partial — reason: the full suite passes and the golden record is unchanged, but it has no case for `IF`-role pruning, and `score_verified_prune` has no JSON/WASM entry point
- **met** — Shared Rust implementation only; callers own authoritative scoring/promotion through existing interfaces. Public synthetic fixtures only. — evidence: `neat-core/src/compact_score_verified.rs` (closure scorer) — reviewer: met
- **met** — Every candidate must run #894's recursive last-synapse neuron cleanup, preserving live bias contributions and declared I/O. — evidence: `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width` — reviewer: met
- **met** — Default to bounded batches and bisection; an individual candidate may be tested only within the existing budget when a batch cannot be accepted — evidence: `neat-core/tests/compact_score_verified.rs::one_harmful_edge_among_eight_is_kept_and_the_rest_removed` — reviewer: met
- **met** — Keep exact signed-zero handling in #893/#908, not a duplicate speculative pass. — evidence: `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed` — reviewer: met
- **partial** — No blanket epsilon or automatic removal based on weight alone. — evidence: `neat-core/src/compact_score_verified.rs` — reviewer: partial — reason: the driver removes only on score; `CompactMode::Aggressive` still produces an unscored candidate by threshold, as before, and its acceptance stays with the caller's scoring of the variant
- **unrequested** — `aggressive_prune` pins exact `±0.0` for every caller, and a pinned zero counts as a kept inbound — reviewer: unrequested — reason: follows the signed-zero line, and the #823 MAXIMUM zero-term guard would otherwise break once the prune runs on safe no-ops
- **unrequested** — `NonFiniteScore` / `OutOfSampleMismatch` errors and the `budget_exhausted` / `candidates` / `candidate_scores` report fields — reviewer: unrequested — reason: they report a fault loudly instead of hiding it, and they carry the deterministic work-count evidence

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `AGENTS.md` and `RELEASING.md`, which are its standards.

- **violation** — AGENTS.md oracle rule 3: the "tags untouched" assertions compared an empty sidecar with itself — evidence: `neat-core/tests/compact_score_verified.rs:518` — reason: fixed in this diff (a non-empty `tagged()` sidecar, plus deadline and scorer-error tests after an accepted batch; checked by moving the write-back early and by removing it, and restored)
- **violation** — AGENTS.md oracle rule 1: `the_nominated_candidates_match_the_structural_owner` used `aggressive_prune` as its own oracle — evidence: `neat-core/tests/compact_score_verified.rs:594` — reason: fixed in this diff (replaced by `only_the_unpinned_tiny_edges_are_nominated_and_accepted`, which checks against a derived literal on a fixture with pinned edges)
- **violation** — RELEASING.md: a documented-behaviour break had no log entry or signal — evidence: `neat-core/src/compact_aggressive_prune.rs:220` — reason: fixed in this diff (`RELEASING.md` 0.36.0 entry and a `feat(compact)!:` / `BREAKING CHANGE:` commit marker)
- **clean** — TDD; "what not how" (review-enforced: tests assert creatures, counts, typed errors and real forward-pass outputs); oracle rules 1 and 3 elsewhere (the branch-flip test uses an independent `activate` pass, and the bisection counts carry derivations); the single-owner rule (no second pruning path); the width check before any walk; the ownership fence (no scoring in core); `unsafe` / SIMD / wasm cfg untouched; Australian English. Optional notes the reviewer raised and this PR leaves alone: `DeadlineExceeded.steps_completed` carries the trial-score count, and the added README paragraphs are long single lines.

## Test Plan

- `./quality.sh < /dev/null` passed on the head commit (`906bc67`). It includes fmt, clippy `-D warnings`, `cargo test --workspace` and the doc tests.
- New `neat-core/tests/compact_score_verified.rs` (20 tests): acceptance, rejection, bisection counts, budget, out-of-sample, the `IF` branch flip, frozen and last-role edges, zeros, the fixed point and declared width, the deadline, NaN refusals, and tag carry and rollback.
- `neat-core/tests/compact_aggressive_prune.rs`: new `IF`-role, role-retention, untyped and unknown-role, threshold, validation and zero tests. Five were red before the eligibility change and `exact_zero_weights_of_either_sign_are_never_removed` was red before the zero pin. `a_zero_edge_counts_as_the_kept_inbound_for_outputs_and_if_roles` passed before the change too, so it pins current behaviour.
- `neat-core/tests/compact_creature.rs`, `neat-core/tests/compact_variants.rs`, `neat-core/tests/compact_creature_large.rs`: the new tests named above.
- Existing tests edited:
  - `compact_creature.rs::aggressive_is_a_no_op_when_the_safe_pass_is_a_no_op` → `aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`. The old expectation is made untrue by "Audit the safe-no-op gate so a legitimate speculative candidate is not missed". The safe-`NoOp` precondition is kept. The `NoOp` case is still covered by `aggressive_is_a_no_op_when_neither_safe_nor_the_prune_change_anything`, which also passed on the base, so it is a regression guard only.
  - `compact_aggressive_prune.rs::an_if_output_keeps_every_typed_tiny_edge` → `an_if_output_keeps_the_only_tiny_edge_of_each_role`: renamed only, with the same fixture and assertions. The edges are now kept by the role-retention guard instead of a blanket pin.
  - `compact_variant_boundaries.rs`: the `aggressive_variants` case now expects the aggressive prune to remove only the tiny edge (`Changed`, zero term present, output still exactly 0.0, native equal to JSON). All `noOp` assertions for safe mode and for `aggressive_equal` are unchanged, and they still catch a removed zero term (the output would become −2).
- Not run: the NEAT-AI-scorer authoritative scoring at production scale, the `score_verified` bench timings, `scripts/check-downstream-consumers.sh`, and a wasm32 build (`wasm-bundle.yml` builds it after merge). No public signature changed, so consumers still compile.
