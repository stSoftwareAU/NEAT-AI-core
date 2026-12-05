# HYPOT removal 2: stop recognising the squash names HYPOT and HYPOTv2 (Issue #830)

## Summary

`parse_squash_name` now returns `CreatureError::UnknownSquash` for `"HYPOT"` and
`"HYPOTv2"`, so core refuses to load creature JSON that names either one.
`compile_creature`, `prune_neuron`, `prune_synapse` and `cleanup_creature`
return the error, and every compaction pass treats both names as unknown
squashes. Core rejects rather than migrates; NEAT-AI's `upgradeTwo` owns the
migration.

This redoes PR #869. That PR merged, but the work was dropped when the milestone
was rebuilt from `Develop`. The PR replays #869 onto the rebuilt milestone and
merges in `Develop`, because #910 (on `Develop`, not yet on the milestone) adds
a frozen capture that names `HYPOT` and that NEAT-AI-Ockham's build needs. The
branch also carries the minor bump to `0.31.0` itself (`11b27e5`) instead of
leaving it to CI. Part of #830.

## Spec

### Intent and Rationale

- Planning decided that core rejects these names and does not migrate. NEAT-AI's
  `upgradeTwo` already rewrites a 1.x creature into `SQUARE` + `SQRT` +
  `IDENTITY` neurons, and core has no exact single-neuron replacement for a
  `HYPOT` over two or more edges.
- One `match` arm changes every caller at once, because the prune, cleanup and
  compaction paths already handle an unknown name. That is why this is one PR.
- `Develop` is merged in so the change also covers #910's
  `orphan_activation_legacy.json`. That capture has 50 `HYPOT`/`HYPOTv2` rows,
  and its replay would panic on the next milestone sync. Without the merge the
  downstream gate also fails, because Ockham at `Develop` head calls #910's
  `flatten_corpus_decided_ifs`.

### Essential Design Decisions

- The frozen TypeScript captures (`compact_legacy_*.json` and
  `orphan_activation_legacy.json`) and `scripts/legacy_compaction_*.ts` stay
  byte-identical. Records that name a retired squash are skipped through one
  list, `neat-core/tests/common/retired_squash.rs`.
  `src/compact_orphan_activation.rs` includes that same file by `#[path]` rather
  than keeping its own copy of the names.
- `squash_name_from` keeps its `Hypotenuse`/`HypotenuseV2` arms until #832
  removes the variants. Its doc, and the round-trip test, exclude the two and
  say why.
- The rules that read the variants are left alone: `prune_rewrite.rs`
  (`HypotenuseV2 → Absolute`), the `HYPOT` magnitude fold and the cleanup
  collision rule. JSON can no longer reach them, and #832 removes them. `.bin`
  squash codes 35/36 still load until #831.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@ca0a73d32656,
  milestone/817-neat-core-hypot-removal-neat-core@aba6f66c7d22 — since
  2026-11-30T06:21:52Z (issue opened) — 9 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #884 is phase 1,
  which this issue depends on. #901, #855 and #824 only add `RELEASING.md`
  entries, which are kept. #910 is merged in here. None of these delivers or
  contradicts #830. The paths the record lists as NOT checked are the
  directory-less names of the files under `neat-core/tests/` and
  `neat-core/src/` that this PR edits, plus consumer files in other repos; the
  consumers are checked below.
- Owner direction on #817 (2026-12-02): merge the phase-2 migrations and confirm
  the six-consumer gate is green before the removal lands. NEAT-AI-scorer#692,
  NEAT-AI-Backpropagation#219 and NEAT-AI-Ockham#300 all merged on 2026-12-03,
  and the gate is green on this head (Evidence).
- The PR diff against the milestone includes `Develop`'s #907 and #910 commits,
  about 156k lines, mostly golden captures, because the milestone has not synced
  since. The commits for this issue are `75c3893`, `0604345` and `11b27e5` (the
  version bump).

## Evidence

Backend-only change (no UI files).

- `./quality.sh < /dev/null` on the `11b27e5` tree (version `0.31.0`): exit 0.
  That covers 1816 Rust tests passed and 0 failed, the Deno suites (including
  `tests/wasm_prune_parity_test.ts`), clippy, fmt, deny, the lockfile-freshness
  check, the Mermaid check and the release build (`neat-core v0.31.0`). It also
  passed on `0604345`.
- `scripts/check-downstream-consumers.sh < /dev/null` on the `11b27e5` tree
  (clone mode, consumers at `Develop`): all 6 registered consumers compile
  (scorer, Backpropagation, Rebase, Forests, Ockham, Lamarck), exit 0. Against
  the milestone tip without `Develop` merged in, Ockham fails with
  `E0425 cannot find function flatten_corpus_decided_ifs`. That is #910's API,
  not this change.
- **Minor bump, on the branch.** `11b27e5` moves `[workspace.package].version`
  from `Develop`'s `0.30.2` to `0.31.0` and re-locks `Cargo.lock` and
  `wasm-bench/Cargo.lock` with `scripts/lockfile-freshness.sh --update`
  (`--check`: 2 lockfiles OK). `scripts/detect-breaking.sh origin/Develop..HEAD`
  prints `true`, from the `feat(creature)!:` commit and its `BREAKING CHANGE:`
  footer. `scripts/check-version-bump.sh 0.30.2 0.31.0 true` accepts it (the
  `version-gate` check), and `scripts/version-bump-needed.sh 0.30.2 0.31.0 true`
  prints `false`, so CI's `version-increment` job leaves it alone.
  `RELEASING.md` carries the matching `0.31.0` entry.
- **Downstream code search.**
  `gh search code --repo <consumer> 'HYPOT' --language rust` ran against each
  consumer listed in `scripts/downstream-consumers.txt`:
  - NEAT-AI-scorer: one doc comment in
    `rust_scorer/src/gpu/forward_mse_batched.rs` about GPU aggregate hosting.
  - NEAT-AI-Backpropagation: one doc comment on `GeneAttributes::aggregate`.
  - NEAT-AI-Rebase: one comment in `rebase/src/forest.rs`.
  - NEAT-AI-Forests: comments in `graft.rs`, and "hypothetical" in three other
    files.
  - NEAT-AI-Ockham: one doc comment in `prune.rs`; the other hits are
    "hypothesis".
  - NEAT-AI-Lamarck: "hypothesis/hypotheses" only.

  No hit feeds either name to core. The first pass hit the API rate limit for
  Ockham and Lamarck, and those two were re-run once the limit reset. As a
  second check, a shallow clone of each consumer at `Develop` head was grepped
  for the Rust literals `"HYPOT"` / `"HYPOTv2"`, with no matches. Heads checked:
  scorer `7de59c5`, Backpropagation `814ec8c`, Rebase `f009c45`, Forests
  `1bae087`, Ockham `dba1057`, Lamarck `8daaaad`.
- `git diff origin/milestone/817-neat-core-hypot-removal-neat-core...HEAD` on
  the three `compact_legacy_*.json` captures and on `scripts/` is empty.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Written first and seen red: `parse_squash_name("HYPOT")` and
  `parse_squash_name("HYPOTv2")` return `UnknownSquash` carrying the name. —
  evidence:
  `neat-core/tests/retired_squash_names.rs::retired_names_no_longer_parse`,
  `neat-core/tests/creature/roundtrip.rs` — reviewer: partial — reason: the
  reviewer saw one commit and could not see a red run. In this run the test file
  was run against the base `neat-core/src/creature.rs` (restored temporarily)
  and 6 tests failed, `retired_names_no_longer_parse` among them; all pass at
  head.
- **met** — `compile_creature` on a creature naming either squash returns that
  same error. — evidence:
  `neat-core/tests/retired_squash_names.rs::compile_creature_refuses_a_retired_squash`
  — reviewer: met
- **met** — `prune_neuron`, `prune_synapse` and `cleanup_creature` on such a
  creature return `Err`. — evidence:
  `neat-core/tests/retired_squash_names.rs::prune_neuron_refuses_a_retired_squash`,
  `::prune_synapse_refuses_a_retired_squash`,
  `::cleanup_creature_refuses_a_retired_squash` — reviewer: met
- **met** — `simplify_large_weights` and `remove_neuron` make the same decision
  (changed or unchanged, or the same error variant) for a creature naming
  `HYPOT` or `HYPOTv2` as for the same creature naming a made-up squash such as
  `NOT_A_SQUASH`. The comparison is differential, so the expected value does not
  come from the code under test. — evidence:
  `neat-core/tests/retired_squash_names.rs::simplify_large_weights_treats_a_retired_squash_as_unknown`,
  `::remove_neuron_treats_a_retired_squash_as_unknown` — reviewer: met
- **met** — A test asserts the retired-record list equals exactly the set of
  records in each frozen capture that name either squash. Nothing else can be
  skipped, and a capture gaining a HYPOT record fails the test. — evidence:
  `neat-core/tests/retired_squash_names.rs::only_the_named_capture_records_name_a_retired_squash`
  (now compares sorted lists with duplicates kept),
  `::every_listed_retired_record_exists`,
  `::orphan_capture_rows_naming_a_retired_squash_are_the_only_rejected_rows` —
  reviewer: met — reason: the reviewer's one weakness was that set comparison by
  record name would miss a duplicate-named new record. It is fixed in `0604345`,
  and #910's orphan capture is now covered too.
- **met** — `git diff` shows the three `compact_legacy_*.json` captures
  unchanged. — evidence: empty diff on those three files against the milestone —
  reviewer: met
- **met** — The PR's Test Plan lists every `parse_squash_name` caller and what
  it now returns for the two names. — evidence: Test Plan, "`parse_squash_name`
  callers" — reviewer: missing — reason: the reviewer had only the code diff;
  this summary is where the list lives.
- **met** — The PR summary records a `gh` code search of each repository in
  `scripts/downstream-consumers.txt` for Rust sources that still feed either
  name to core. — evidence: Evidence, "Downstream code search" — reviewer:
  missing — reason: the reviewer had only the code diff; the search and its
  results are recorded above.
- **met** — `./quality.sh` exits 0, `scripts/check-downstream-consumers.sh`
  passes, and the version takes a minor bump. — evidence: `./quality.sh` exit 0
  and the downstream gate green (6 of 6) on the `11b27e5` tree; `Cargo.toml`
  `0.30.2` → `0.31.0` in `11b27e5`, accepted by
  `scripts/check-version-bump.sh 0.30.2 0.31.0 true` — reviewer: met
- **unrequested** — `Develop` merged into the branch, bringing #907 and #910 —
  reviewer: unrequested — reason: needed so the change covers #910's
  `HYPOT`-naming capture and so NEAT-AI-Ockham compiles in the downstream gate.
- **unrequested** — README bullet saying a `.bin` network with squash code 35/36
  still loads until #831, plus HYPOT text removed from module docs and README
  tables — reviewer: unrequested — reason: doc statements the rejection makes
  false or incomplete, fixed under the docs-follow-code rule.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer was given
`AGENTS.md` and `RELEASING.md`, the repository's standards.

- **violation** — Doc sentence made false: "Only a constant kept under Issue
  #819 still leaves a surplus" left out constants the #826 sum-merge rule keeps
  apart. — evidence: `README.md` — reason: fixed in this diff
- **violation** — Doc sentence made false: "A zero-edge fold never rewrites the
  squash" contradicts the `HypotenuseV2 → Absolute` arm that is still in the
  code. — evidence: `neat-core/src/prune_neuron.rs` — reason: fixed in this diff
  (now scoped to squashes creature JSON can name, with the arm noted as going
  with #832)
- **violation** — Breaking-change log entry left out `squash_code_for` /
  `encode_packed_request` now packing either name as `SQUASH_UNKNOWN` (255). —
  evidence: `RELEASING.md` — reason: fixed in this diff
- **violation** — Untouched module docs still describe `HYPOT`/`HYPOTv2` rules
  that JSON can no longer reach. — evidence: `neat-core/src/prune_rewrite.rs` —
  reason: pre-existing, filed #832 (#832 removes those rules and their docs
  together)
- **clean** — three-phase flow (phase 1 #829, phase 2 consumers migrated,
  phase-3 breaking signal and log entry); TDD with live-name controls; "what"
  not "how" tests; oracle rules 1–5 (derived counts, a vacuous-skip guard, the
  retired list checked against the captures in both directions, synthetic tests
  of `names_retired_squash`); frozen captures byte-identical; changed tests
  still fail without their code; Australian English; ownership fence. Optional
  over-long comment lines and the `surplus_constants` / `AGG_WEIGHT` doc wording
  were fixed in `0604345`.

## Test Plan

- `./quality.sh < /dev/null` on the `11b27e5` tree: passed (exit 0; 1816 Rust
  tests, 0 failed).
- `scripts/check-downstream-consumers.sh < /dev/null` on the `11b27e5` tree:
  passed, 6 of 6 consumers.
- Version: `0.31.0` on the branch;
  `scripts/check-version-bump.sh 0.30.2 0.31.0
  true` passes.
- New: `neat-core/tests/retired_squash_names.rs` covers rejection by name, a
  live-name control, `compile_creature`, `prune_neuron`, `prune_synapse` and
  `cleanup_creature` refusals, the differential `simplify_large_weights` /
  `remove_neuron` comparison against `NOT_A_SQUASH`, the retired-record sweep in
  both directions, and the orphan-capture check.
  `neat-core/tests/common/retired_squash.rs` is the one list.
- Edited: `neat-core/src/compact_orphan_activation.rs` (unit test) now skips
  only the rows that name a retired squash. It asserts core rejects those rows
  with `UnknownSquash(name)` and that at least one was skipped. Every other row
  is replayed as before.
- Edited:
  `neat-core/tests/compact_unity_constant.rs::a_constant_weight_that_overflows_is_refused_before_any_change`.
  The frozen `unity_overflow` record names `HYPOT`, so it is not replayed; it is
  read for its activation and its recorded `threw` text, and checked with
  `is_retired`. The same shape is built on `MINIMUM`, and the test still asserts
  `NonFiniteConstantWeight` before any mint, plus the finite control.
- Edited, replay through the list: `compact_simplify_large_weights.rs` and
  `compact_remove_neuron.rs` skip records with `is_retired`. Their expected
  replay counts are derived from the list.
- Edited, HYPOT cases removed or trimmed because the names no longer load:
  `prune_synapse.rs`, `prune_neuron.rs`, `prune_cleanup.rs`, `prune_json.rs`,
  `prune_splice.rs`, `creature_compile.rs`, `compact_aggressive_prune.rs`,
  `compact_zero_weight.rs`, `compact_signature_merge.rs`. The `HYPOT` fold and
  conversion behaviour they asserted can no longer be reached from JSON, and
  their refusal is now covered by `retired_squash_names.rs`. The
  `MINIMUM`/`MAXIMUM`/`MEAN` and `ABSOLUTE` assertions in those files stay.
- Golden record: `neat-core/tests/golden/prune_wasm_parity.json` was regenerated
  by #869 with `UPDATE_PRUNE_GOLDEN=1`, without
  `single_edge_hypot_v2_becomes_absolute` or the `HYPOT`/`HYPOTv2` outputs of
  `zero_edge_aggregate_outputs_fold`. The drift check in
  `neat-core/tests/prune_json.rs` and `tests/wasm_prune_parity_test.ts` pass
  against it.

### `parse_squash_name` callers and what they now do for `HYPOT` / `HYPOTv2`

| Caller                                                                        | Result for either name                                                                |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `creature.rs` `compile_creature`                                              | `Err(CreatureError::UnknownSquash(name))`                                             |
| `creature.rs` IF check (`matches!(…, Ok(If))`)                                | not `IF`                                                                              |
| `if_graft.rs` (`validate_creature_topology` / graft paths)                    | `Err` (`GraftError` wrapping `UnknownSquash`)                                         |
| `prune_neuron.rs` `squash_of`                                                 | `Err(PruneError::Cleanup(UnknownSquash))`, so `prune_neuron` / `prune_synapse` refuse |
| `prune_cleanup.rs` `squash_of`                                                | `Err(CleanupError)` from `UnknownSquash`, so `cleanup_creature` refuses               |
| `creature_validate.rs`                                                        | code `u8::MAX`, read as "not `IF`" (unchanged answers)                                |
| `creature_validate_packed.rs` `squash_code_for` (and `encode_packed_request`) | `SQUASH_UNKNOWN` (255), read as "not `IF`"                                            |
| `compact_remove_neuron.rs` `needs_constant_branch`                            | not an aggregate: bias fold, as for any unknown name                                  |
| `compact_parallel_bridge.rs` `target_is_not_a_plain_sum`                      | `true` (conservative), as for any unknown name                                        |
| `compact_backward_synapse.rs`, `compact_identity_chain.rs`                    | target does not "sum", so the pass declines                                           |
| `compact_behaviour_guard.rs` `is_discontinuous_neuron`                        | `false`                                                                               |
| `compact_complement_bypass.rs`                                                | not an aggregate                                                                      |
| `compact_constant_fold.rs`                                                    | `None`: not folded                                                                    |
| `compact_if_collapse.rs` `is_if`                                              | not `IF`                                                                              |
| `compact_signature_merge.rs`                                                  | the merge is declined (unparsable squash)                                             |
| `compact_simplify.rs` `squash`                                                | `None`                                                                                |
| `compact_zero_weight.rs`                                                      | not a zero-term-counting target                                                       |
| `compact_orphan_activation.rs` (unit test only)                               | retired rows are skipped and asserted rejected                                        |

`compact_simplify_large_weights.rs` does not call it. It matches names against
`CANDIDATE_SQUASHES`, which no longer lists either name, so both are
non-candidates, like `NOT_A_SQUASH`.

Not done or not checked: the wasm32/wasm64 builds and
`scripts/check_wasm_arch_parity.ts` were not run (no wasm code changed). The
`prune_rewrite.rs` docs describe rules JSON can no longer reach; they go with
#832.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
