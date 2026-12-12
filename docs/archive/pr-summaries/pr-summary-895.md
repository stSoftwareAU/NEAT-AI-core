# Score-verified pruning: the WASM export and its native/WASM parity gate

## Summary

This is the third and last slice of Issue #895. Earlier PRs already shipped the
rest of the issue: #948 added the native driver `score_verified_prune`,
`IF`-role pruning and the safe-no-op gate change, and #951 added the JSON entry
point, contribution ranking, the JSON deadline and the bisection benchmark. The
part still open was native/WASM parity, because no `wasm_bindgen` export reached
the driver. This PR adds:

- **`score_verified_prune` WASM export** (`neat-core/src/wasm_exports.rs`). Its
  JS signature is `score_verified_prune(request: string, scorer: (creature:
  string) => string, expired: () => boolean) -> string`, and it is a thin shim
  over `score_verified_prune_json_until`. The JS callbacks are bound through
  structural extern types, because the crate has no `js-sys`.
  - The scorer's string answer is passed through.
  - A non-string answer becomes `SCORER_FAILED`. So does a throw, which carries
    the thrown string or the thrown object's string `message`.
  - If the deadline callback throws or answers a non-boolean, the search stops
    exactly as an expired deadline does: `DEADLINE_EXCEEDED`, no creature, and
    the caller keeps its own creature.
- **A golden record and its native check.**
  `neat-core/tests/golden/score_verified_wasm_parity.json` holds 14 cases. Each
  has a request, a deterministic scorer spec, native's scorer-call count and
  native's answer. `neat-core/tests/score_verified_wasm_parity.rs` checks that
  native still gives that answer (regenerate with
  `UPDATE_SCORE_VERIFIED_GOLDEN=1`). It also pins the bisection case with
  hand-derived literals.
- **A parity gate over the built bundle.**
  `scripts/check_wasm_score_verified_parity.ts` replays the record through a
  bundle's `score_verified_prune`. Answers are compared with the shared
  `compareAnswer`, and scorer-call counts must match exactly. `wasm-bundle.yml`
  runs it on the wasm32 and wasm64 bundles before the Release is created.
  - `tests/wasm_score_verified_parity_test.ts` pins the record and the
    comparator. It runs in `ci.yml` and `quality.sh`.
  - `tests/scripts/wasm_bundle_score_verified_parity.bats` validates the
    workflow wiring.
- **Docs.** `README.md`, `docs/research/compaction-native-api.md` and the
  `compact_score_verified_json.rs` module doc no longer say that the export is
  missing.

Closes #895.

## Spec

### Intent and Rationale

- NEAT-AI calls core through the WASM bundle. Until there was an export, a JS
  caller could not reach the score-verified search at all, so the parity
  criterion stayed open.
- The scorer and the deadline stay as caller callbacks, as the ownership fence
  requires. The shim is a translation only; every rule lives in the native
  driver.
- The gate follows the existing compaction pattern: a native golden record, a
  Deno replay against each built bundle, and record and comparator tests on
  every PR.

### Essential Design Decisions

- **The scorer is twinned on purpose.** One scorer rule exists in the Rust test
  and one in the TypeScript gate. Both compute `-(synapses) - 1000 × (missing
  protected edges)`, and the record also covers malformed, thrown and non-string
  answers and the three deadline kinds. The recorded `scorerCalls` and answers
  tie the two copies together: if they drift, the bundle replay fails.
- **A broken deadline callback counts as expired.** A boolean poll has no error
  channel. Stopping is the only answer that can never promote a result.
- **The callbacks are bound with structural `call` on extern types**, not with
  `js_sys::Function`. That adds no dependency.
- `RELEASING.md` is unchanged. The export is additive and no public surface is
  narrowed.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7ec879a51fd5 — since
  2026-12-03T08:55:31Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **partially superseded**. #948 and
  #951 already delivered every criterion except native/WASM parity, and this
  PR delivers that remainder. Both PRs have merged and #895 is still open.
- No PR gate builds wasm32. To compile and run the export locally, this run
  installed the official `rust-std-1.99.1-wasm32-unknown-unknown` (SHA-256
  checked against the channel manifest) into a private sysroot copy under
  `/tmp`. It then built `wasm-bindgen-cli` 0.2.130, the version `Cargo.lock`
  pins.
- wasm64 needs nightly with `-Z build-std`, which this host lacks. The wasm64
  replay runs only in `wasm-bundle.yml` after merge.
- Both reviewers' configured model returned HTTP 429. They were re-run on
  another model with the same inputs, and the verdicts below come from that
  re-run.

## Evidence

This is a backend change to the Rust library, its Deno gate and CI wiring. There
is no UI.

```mermaid
sequenceDiagram
    participant JS as JS caller
    participant W as score_verified_prune (wasm shim)
    participant J as score_verified_prune_json_until
    participant D as native driver
    JS->>W: request, scorer(), expired()
    W->>J: request, scorer closure, expired closure
    J->>D: parsed options + tags
    loop baseline and each trial
        D->>J: expired?
        J->>W: poll
        W->>JS: expired() (throw / non-boolean ⇒ true)
        D->>J: trial creature
        J->>W: creature JSON
        W->>JS: scorer(creature)
        JS-->>W: JSON string (non-string / throw ⇒ SCORER_FAILED)
    end
    D-->>J: report or error
    J-->>W: answer JSON
    W-->>JS: answer JSON
```

End-to-end run against a real wasm32 bundle built in this run with
`cargo build --release --target wasm32-unknown-unknown` and `wasm-bindgen`
0.2.130 (`--target web --out-name wasm_activation`):

- `deno run --allow-read scripts/check_wasm_score_verified_parity.ts <pkg>`
  printed `✅ native/WASM score-verified parity: 14 cases agree`.
- Tampering a copy of the record (one `candidates` count and one `scorerCalls`
  count) made the same command exit 1, naming both differences.
- On the same bundle, `check_wasm_compact_parity.ts` gave 117 cases agree, and
  `check_wasm64_bundle.ts --arch wasm32` passed.
- `cargo check` and `cargo clippy` for `wasm32-unknown-unknown` reported the
  same 10 warnings as the base (Issue #930 deprecations) and no new ones.

| Golden case                                            | Outcome / reason    | Scorer calls |
| ------------------------------------------------------ | ------------------- | ------------ |
| `accept/every_tiny_edge`                               | `changed`           | 2            |
| `bisect/one_protected_edge`                            | `changed`           | 8            |
| `if/role_sibling_pruned`                               | `changed`           | 2            |
| `reject/every_candidate_protected`                     | `noOp`              | 4            |
| `contributions/large_contribution_keeps_a_tiny_weight` | `changed`           | 2            |
| `failure/malformed_score`                              | `MALFORMED_SCORE`   | 1            |
| `failure/scorer_throws`                                | `SCORER_FAILED`     | 1            |
| `failure/scorer_returns_non_string`                    | `SCORER_FAILED`     | 1            |
| `failure/scorer_throws_a_string`                       | `SCORER_FAILED`     | 1            |
| `failure/scorer_throws_a_plain_object`                 | `SCORER_FAILED`     | 1            |
| `failure/deadline_after_baseline`                      | `DEADLINE_EXCEEDED` | 1            |
| `failure/deadline_callback_throws`                     | `DEADLINE_EXCEEDED` | 0            |
| `failure/deadline_callback_answers_non_boolean`        | `DEADLINE_EXCEEDED` | 0            |
| `failure/malformed_request`                            | `MALFORMED_REQUEST` | 0            |

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

The reviewer judged this diff, and the head files merged by #948 and #951 for
criteria this diff does not touch.

- **met** — Extend the existing shared Rust speculative pruning path to eligible
  role-typed IF edges, retaining required roles and
  validation/frozen-edge/recurrent/aggregate constraints — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::the_last_edge_of_each_role_is_kept_even_when_tiny`,
  `neat-core/tests/compact_score_verified.rs::a_recurrent_creature_keeps_its_backward_edge_under_a_feedback_loop`,
  golden case `if/role_sibling_pruned` — reviewer: met
- **met** — Audit the safe-no-op gate so a legitimate speculative candidate is
  not missed, without bypassing failed safety checks — evidence:
  `neat-core/tests/compact_creature.rs::aggressive_prunes_a_tiny_edge_when_the_safe_pass_is_a_no_op`
  — reviewer: met
- **met** — Thresholds are candidate-selection heuristics only; use existing
  configurable policy/defaults and evidence rather than add unnecessary knobs —
  evidence:
  `neat-core/tests/compact_score_verified_json.rs::the_default_threshold_is_one_thousandth`
  — reviewer: met
- **met** — Use magnitude/contribution and IF decision-boundary tests as
  appropriate — evidence:
  `neat-core/tests/compact_score_verified.rs::a_tiny_condition_edge_that_flips_the_if_branch_is_kept`,
  `::a_tiny_weight_with_a_large_measured_contribution_is_never_offered`,
  `::an_if_condition_edge_is_batched_after_every_other_candidate` — reviewer:
  met
- **met** — Recursively compact each candidate using the canonical engine,
  preserve metadata — evidence:
  `neat-core/tests/compact_score_verified.rs::an_accepted_batch_drops_the_removed_edges_tags_and_keeps_the_rest`
  — reviewer: partial — reason: the reviewer flagged that a `Changed` result
  drops the memetic record. Every changing compaction drops it by the canonical
  rule, because its tuned values belong to the old creature. Tags,
  `semantic_version` and `forward_only` are kept.
- **met** — evaluate with the authoritative scorer under identical dataset,
  cost, growth cost and sampling settings, and accept only a strictly higher
  score; validate out-of-sample where applicable — evidence:
  `neat-core/tests/compact_score_verified.rs::an_equal_score_is_rejected_and_costs_the_full_bisection_tree`,
  `::a_worse_out_of_sample_score_rejects_an_in_sample_improvement` — reviewer:
  met
- **met** — Do not promote on a lower score or silently claim exact equivalence
  — evidence: golden case `reject/every_candidate_protected` (`noOp`) —
  reviewer: met
- **met** — Avoid an expensive full scoring pass per edge; batch or bisect
  candidates within existing budgets, respecting deadline/rollback contracts —
  evidence:
  `neat-core/tests/score_verified_wasm_parity.rs::the_bisection_case_keeps_exactly_the_protected_edge_with_hand_derived_counts`,
  golden cases `failure/deadline_*` — reviewer: met
- **met** — Include exact and near-zero positive/negative weights, boundary
  flips, frozen and last-role edges, no safe changes, and scorer
  rejection/acceptance tests — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`,
  golden cases `accept/*`, `reject/*` and `failure/*` — reviewer: met
- **met** — Benchmark realistic large creatures — evidence:
  `neat-core/benches/compact_creature.rs` (`score_verified` group, medium and
  production) — reviewer: met
- **met** — ensure native/WASM parity and all existing tests — evidence:
  `scripts/check_wasm_score_verified_parity.ts` (14 cases agree on a wasm32
  bundle built in this run), `neat-core/tests/score_verified_wasm_parity.rs`,
  `./quality.sh` passed — reviewer: met — reason: the reviewer did not run the
  suites, but the gate was run here and passed. The wasm64 replay runs in
  `wasm-bundle.yml` after merge, as the other parity gates do.
- **met** — Shared Rust implementation only; callers own authoritative
  scoring/promotion through existing interfaces. Public synthetic fixtures only.
  — evidence: `neat-core/src/wasm_exports.rs` (`wasm_score_verified_prune`, a
  translation over the JSON layer) — reviewer: met
- **met** — Every candidate must run #894's recursive last-synapse neuron
  cleanup, preserving live bias contributions and declared I/O. — evidence:
  `neat-core/tests/compact_score_verified.rs::a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width`
  — reviewer: met
- **met** — Keep exact signed-zero handling in #893/#908, not a duplicate
  speculative pass. — evidence:
  `neat-core/tests/compact_aggressive_prune.rs::exact_zero_weights_of_either_sign_are_never_removed`
  — reviewer: met
- **met** — No blanket epsilon or automatic removal based on weight alone. —
  evidence: golden case `reject/every_candidate_protected` — reviewer: met

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer was given
`AGENTS.md` and `RELEASING.md`, which are its standards.

- **violation** — a workflow invariant had a positive test and no negative one:
  the step order before `gh release create`, and each arch's replay line —
  evidence: `tests/scripts/wasm_bundle_score_verified_parity.bats` — reason:
  fixed in this diff (negative fixtures for the step moved after the release
  and for each arch's line dropped on its own, behind one per-arch helper)
- **violation** — the `compact_score_verified_json.rs` module doc still said no
  `wasm_bindgen` export exists (raised by the Spec reviewer) — evidence:
  `neat-core/src/compact_score_verified_json.rs` — reason: fixed in this diff
- **clean** — Checked:
  - review-enforced "what" not "how" tests;
  - oracle rules 1–5: the shim is graded against native without the shim, the
    bisection counts are hand-derived, `parseGolden` refuses an empty record,
    one definition of each live pattern in the bats suite, and the comparator
    is tested on synthetic mismatches;
  - TDD wiring in `ci.yml`, `quality.sh` and the bats suite;
  - one wasm cfg (`target_family`);
  - Actions step conventions;
  - no named-but-absent tests;
  - `RELEASING.md` (the change is additive).

  Every test file in the diff is new, so no existing expectation changed.

## Test Plan

- New `neat-core/tests/score_verified_wasm_parity.rs` (3 tests):
  - the golden record matches what native answers today;
  - the record covers both outcomes, the four failure reasons, all six scorer
    answers and all three deadline kinds, with literal message texts;
  - the bisection case matches hand-derived counts: 8 candidates, 7 trial
    scores, 8 calls, baseline −9, best −2.
- New `tests/wasm_score_verified_parity_test.ts` (33 tests):
  - `parseGolden` refusals, each with an accepted control;
  - the twinned scorer's hand-derived outputs for every answer and deadline
    kind;
  - the comparator reporting a different outcome, a short call count and a
    missing export;
  - coverage of the committed record.
- New `tests/scripts/wasm_bundle_score_verified_parity.bats` (11 tests):
  - the publish job replays both arches before the Release;
  - negative fixtures for a removed step, a reordered step and each dropped
    arch line;
  - the wiring in `ci.yml` and `quality.sh`, each with a commented-out negative.
- `./quality.sh < /dev/null` passed on the code head (`d13ae0a`'s parent
  checkpoint plus these fixes): fmt, clippy `-D warnings`, rustdoc, every
  `cargo test`, the Deno and bats suites and the release build.
- After the review fixes, these passed: `cargo fmt --all -- --check`, rustdoc
  with `-D warnings`, `cargo test -p neat-core --doc compact_score_verified_json`
  (2 passed) and `bats tests/scripts/wasm_bundle_score_verified_parity.bats`
  (11 ok).
- Not run here: the wasm64 build and replay (no nightly toolchain; they run in
  `wasm-bundle.yml`), `scripts/check-downstream-consumers.sh` (CI runs it), and
  the authoritative NEAT-AI scorer at production scale.
