# Score-verified pruning: a JSON entry point and a bisection benchmark

## Summary

This is the second slice of Issue #895. PR #948 already shipped the native
driver `score_verified_prune`, `IF`-role pruning in `aggressive_prune` and the
safe-no-op gate change. This PR adds:

- **`score_verified_prune_json`**
  (`neat-core/src/compact_score_verified_json.rs`), a JSON translation layer
  over the same driver. The caller's scorer receives each trial creature as JSON
  and answers `{"score", "outOfSample"}`. Tags, frozen keys and the default
  threshold work as they do in `compact_creature_json`, and its tests check it
  against the native driver.
- **One owner for the compaction failure reasons.** `compact_error_reason` in
  `compact_creature_json.rs` now holds the `CompactError` → wire-reason mapping,
  and both JSON ABIs call it. `frozen_keys` and the panic-free `write` are
  reused rather than copied.
- **A bisection benchmark.** The `score_verified` bench group gains a
  `score_verified_prune_one_harmful` case at both scales. The scorer penalises
  the loss of one tiny edge, so the search must bisect down to it. Before
  timing, each scale asserts that the outcome is `Changed`, that the harmful
  edge survives, and that the trial count stays within `2·ceil(log2 n) + 1`.

There is still no `wasm_bindgen` export, so native/WASM parity for the driver is
not done. Candidates are still chosen by `|weight|` only. Part of #895.

## Spec

### Intent and Rationale

- NEAT-AI reaches core through JSON ABIs. A JSON layer over the driver is the
  part of a WASM route that can be built and tested natively here.
- The scorer stays a caller callback, as the ownership fence requires: core
  holds no dataset, cost or sampling policy.
- The earlier bench timed only the accept-everything path (one trial). The new
  case times the bisection path, which is what callers pay when a batch is
  rejected.

### Essential Design Decisions

- **No WASM export in this PR.** This checkout has no `wasm32` target installed
  (`rustup` is absent and the sysroot holds only `aarch64-unknown-linux-gnu`).
  No PR gate compiles `wasm_exports.rs` either, so an export added here would
  ship unchecked and could break the post-merge bundle build.
- **No deadline over the wire**, the same as `compact_creature_json`
  (`|| false`). Over JSON the search is bounded only by the `2n − 1` trial-score
  ceiling, and the README says so.
- **`MALFORMED_SCORE` has `malformed: false`.** A score that does not parse is a
  verdict on the scorer, not on the request. `SCORER_FAILED` carries the
  scorer's own error text. `NON_FINITE_SCORE` is documented as unreachable over
  the wire, because JSON cannot carry NaN or infinity.
- `RELEASING.md` is unchanged. The change is additive (`pub mod` and `pub use`
  only), the file logs breaking changes only, and 0.36.0 is already released.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@501381332682 — since
  2026-12-03T08:55:31Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. The first slice
  (#948) had merged when this run started, and #895 is still open.
- The Spec and Standards reviewers' configured model returned HTTP 429 (rate
  limit). Both reviews were re-run on another model, and the verdicts below come
  from that re-run.

## Evidence

This is a backend change to the Rust library only; there is no UI.

```mermaid
sequenceDiagram
    participant Host as JSON caller (scorer)
    participant J as score_verified_prune_json
    participant D as score_verified_prune (native)
    Host->>J: request {creature, weightThreshold, frozenSynapses, feedbackLoop}
    J->>D: parsed options, tags, closure, no deadline
    loop baseline and each trial
        D->>J: trial CreatureExport
        J->>Host: trial creature JSON
        Host-->>J: {"score", "outOfSample"}
        J-->>D: CandidateScore (or SCORER_FAILED / MALFORMED_SCORE)
    end
    D-->>J: report or error
    J-->>Host: {ok, outcome, creature+tags, baseline, best, accepted, candidates, candidateScores}
```

Trial counts the bench asserts before timing (deterministic):

| Case                                          | Candidates | Trial scores |
| --------------------------------------------- | ---------- | ------------ |
| `score_verified_prune_one_harmful/medium`     | 400        | 19           |
| `score_verified_prune_one_harmful/production` | 2,000      | 23           |

Indicative timings, one 10-sample run each on a shared, parallel host. They gate
nothing:

- medium one-harmful: about 1.13 s per run
- production one-harmful: about 16.5 s per run (15.2–17.8 s)

Owner step: before quoting these as performance figures, re-run
`cargo bench -p neat-core --bench compact_creature -- score_verified` on a quiet
machine.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

The reviewer judged this diff together with the head files that PR #948 merged.

- **met** — Extend the existing shared Rust speculative pruning path to eligible
  role-typed IF edges, retaining required roles and
  validation/frozen-edge/recurrent/aggregate constraints — evidence:
  `neat-core/tests/compact_score_verified.rs::a_recurrent_creature_keeps_its_backward_edge_under_a_feedback_loop`,
  `neat-core/tests/compact_score_verified_json.rs::json_prune_removes_an_if_role_sibling_and_keeps_the_only_edge_of_a_role`
  — reviewer: met
- **met** — Audit the safe-no-op gate so a legitimate speculative candidate is
  not missed, without bypassing failed safety checks — evidence:
  `neat-core/tests/compact_creature.rs::aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`
  — reviewer: met
- **met** — Thresholds are candidate-selection heuristics only; use existing
  configurable policy/defaults and evidence rather than add unnecessary knobs —
  evidence:
  `neat-core/tests/compact_score_verified_json.rs::the_default_threshold_is_one_thousandth`
  — reviewer: met
- **partial** — Use magnitude/contribution and IF decision-boundary tests as
  appropriate — evidence:
  `neat-core/tests/compact_score_verified.rs::a_tiny_condition_edge_that_flips_the_if_branch_is_kept`
  — reviewer: met — reason: departing from the reviewer, because candidates are
  still chosen and ordered by `|weight|` only. Contribution counts only through
  the caller's score; no contribution term selects candidates.
- **met** — Recursively compact each candidate using the canonical engine,
  preserve metadata — evidence:
  `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`,
  `neat-core/tests/compact_score_verified_json.rs::synapse_tags_on_a_kept_edge_survive_in_the_answer`
  — reviewer: partial — reason: the reviewer read the memetic drop on a
  `Changed` result as not preserving metadata. Every changing compaction drops
  the memetic record by the canonical rule, because its tuned values belong to
  the old creature. Tags, `semantic_version` and `forward_only` are kept.
- **met** — evaluate with the authoritative scorer under identical dataset,
  cost, growth cost and sampling settings, and accept only a strictly higher
  score; validate out-of-sample where applicable — evidence:
  `neat-core/tests/compact_score_verified_json.rs::a_worse_out_of_sample_score_rejects_an_in_sample_improvement`,
  `neat-core/tests/compact_score_verified.rs::an_equal_score_is_rejected_and_costs_the_full_bisection_tree`
  — reviewer: met
- **met** — Do not promote on a lower score or silently claim exact equivalence
  — evidence:
  `neat-core/tests/compact_score_verified_json.rs::a_scorer_that_never_prefers_a_trial_leaves_the_creature_unchanged`
  — reviewer: met
- **partial** — Avoid an expensive full scoring pass per edge; batch or bisect
  candidates within existing budgets, respecting deadline/rollback contracts —
  evidence:
  `neat-core/tests/compact_score_verified.rs::a_256_candidate_creature_costs_far_fewer_scores_than_edges`,
  the `score_verified_prune_one_harmful` bench check — reviewer: partial —
  reason: the JSON entry point takes no deadline (the same as
  `compact_creature_json`), so over JSON only the `2n − 1` ceiling bounds the
  search
- **met** — Include exact and near-zero positive/negative weights, boundary
  flips, frozen and last-role edges, no safe changes, and scorer
  rejection/acceptance tests — evidence:
  `neat-core/tests/compact_score_verified_json.rs::a_frozen_synapse_is_kept_while_its_unfrozen_twin_goes`,
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`
  — reviewer: met
- **met** — Benchmark realistic large creatures — evidence:
  `neat-core/benches/compact_creature.rs` (`score_verified_prune_one_harmful` at
  medium and production, both timed) — reviewer: partial — reason: the reviewer
  saw the doc line saying the production case was not timed; it was timed after
  the review (about 16.5 s, indicative) and the doc now says so
- **missing** — ensure native/WASM parity and all existing tests — reviewer:
  missing — reason: no `wasm_bindgen` export over `score_verified_prune_json`
  yet, and no `wasm32` target in this checkout to compile one. All existing
  tests pass (`./quality.sh`).
- **met** — Shared Rust implementation only; callers own authoritative
  scoring/promotion through existing interfaces. Public synthetic fixtures only.
  — evidence: `neat-core/src/compact_score_verified_json.rs` (caller-owned
  scorer callback, synthetic fixtures) — reviewer: met
- **met** — Every candidate must run #894's recursive last-synapse neuron
  cleanup, preserving live bias contributions and declared I/O. — evidence:
  `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`
  — reviewer: met
- **met** — Keep exact signed-zero handling in #893/#908, not a duplicate
  speculative pass. — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`
  — reviewer: met
- **met** — No blanket epsilon or automatic removal based on weight alone. —
  evidence:
  `neat-core/tests/compact_score_verified_json.rs::a_scorer_that_never_prefers_a_trial_leaves_the_creature_unchanged`
  — reviewer: met
- **unrequested** — the `score_verified_prune_json` public API and its wire
  failure reasons — reviewer: unrequested — reason: the issue asks for
  native/WASM parity through callers' existing interfaces; this JSON ABI is the
  natively testable half of that route
- **unrequested** — `compact_error_reason`, and `frozen_keys` / `write` made
  `pub(crate)` in `compact_creature_json.rs` — reviewer: unrequested — reason:
  one owner for the reason mapping and no copied helpers; behaviour unchanged
- **unrequested** — README and research-doc text for the JSON entry point and
  the bench — reviewer: unrequested — reason: the code change owes a docs change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `AGENTS.md`
and `RELEASING.md`, which are its standards.

- **violation** — AGENTS.md oracle rule 3: a derivation comment said
  `6 edges - 1 = 5` beside a bare `len() == 4` — evidence:
  `neat-core/tests/compact_score_verified_json.rs:180` — reason: fixed in this
  diff (the comment now derives the four kept edges, the test asserts the exact
  kept list, and the frozen-twin test asserts its `candidateScores` of 1)
- **clean** — Checked:
  - oracle rule 1: the native comparisons sit beside hand-derived literals;
  - oracle rule 3 elsewhere, including the `2n − 1` and bench bound derivations;
  - "what not how" (review-enforced);
  - one owner per rule (`compact_error_reason`, `frozen_keys`,
    `oversized_detail` and the threshold constant are reused);
  - the width ceiling is checked before the walk;
  - the ownership fence;
  - `RELEASING.md` semver (additive only);
  - Australian English;
  - the wasm cfg rule (no wasm code added).

  The diff changes no expectation in any existing test.

## Test Plan

- `./quality.sh < /dev/null` passed after the code change (1,992 tests passed, 0
  failed; fmt, clippy `-D warnings`, rustdoc `-D warnings`, doc tests, release
  build). The first run failed on three ambiguous intra-doc links to
  `crate::compact_creature_json`; they now use `mod@`, and the re-run passed.
- After the review fix: `cargo fmt --all -- --check` was clean and
  `cargo test -p neat-core --test compact_score_verified_json` passed (10
  passed, 0 failed).
- New `neat-core/tests/compact_score_verified_json.rs` (10 tests):
  - parity with the native driver, plus hand-derived counts and kept lists
    (plain and `IF`-role creatures);
  - rejection (`2n − 1 = 11` trials) and a worse out-of-sample score;
  - a malformed request is refused before the scorer runs (scorer call count 0);
  - `MALFORMED_SCORE`, `SCORER_FAILED` and `OUT_OF_SAMPLE_MISMATCH`;
  - a native refusal keeps its compaction reason (`INVALID_CREATURE`);
  - frozen keys, the default `1e-3` threshold, and synapse tags.
- `neat-core/tests/compact_creature_json.rs` (27 tests) still passes after the
  `compact_error_reason` extraction; none of its expectations changed.
- Both scales of the bench assert their own path before timing.
- Not run: a `wasm32` build (no target installed), the downstream-consumers
  check (CI runs it), and the authoritative NEAT-AI scorer.
