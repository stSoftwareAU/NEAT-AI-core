# HYPOT removal 2: stop recognising the squash names HYPOT and HYPOTv2 (Issue #830)

## Summary

`parse_squash_name` now returns `CreatureError::UnknownSquash` for `"HYPOT"` and
`"HYPOTv2"`, so core refuses to load creature JSON that names either one.
`compile_creature`, `prune_neuron`, `prune_synapse` and `cleanup_creature`
return the error, and every compaction pass treats both names exactly as it
treats a made-up squash. Core rejects rather than migrates; NEAT-AI's
`upgradeTwo` owns the migration. The version takes a minor bump to `0.31.0`.

This redoes PR #869, whose work was dropped when the milestone was rebuilt from
`Develop`. It replays #869 onto the rebuilt milestone and merges in `Develop`,
because #910 (on `Develop`, not yet on the milestone) adds a frozen capture that
names `HYPOT` and an API NEAT-AI-Ockham needs to compile. Closes #830.

## Spec

### Intent and Rationale

- Planning decided core rejects and does not migrate: NEAT-AI's `upgradeTwo`
  already rewrites a 1.x creature into `SQUARE` + `SQRT` + `IDENTITY` neurons,
  and core has no exact single-neuron stand-in for a `HYPOT` over two or more
  edges.
- One `match` arm flips every caller at once, because the prune, cleanup and
  compaction paths already handle an unknown name; so this is one PR.
- `Develop` is merged in so the change also covers #910's
  `orphan_activation_legacy.json` (50 `HYPOT`/`HYPOTv2` rows whose replay would
  otherwise panic on the next milestone sync), and so Ockham, which calls #910's
  `flatten_corpus_decided_ifs`, compiles in the downstream gate.

### Essential Design Decisions

- The frozen captures (`compact_legacy_*.json`, `orphan_activation_legacy.json`)
  and `scripts/legacy_compaction_*.ts` stay byte-identical. Records naming a
  retired squash are skipped through one list,
  `neat-core/tests/common/retired_squash.rs`, which
  `src/compact_orphan_activation.rs` includes by `#[path]` rather than copying.
- `squash_name_from` keeps its `Hypotenuse`/`HypotenuseV2` arms until #832
  removes the variants; its doc and the round-trip test exclude the two and say
  why.
- The rules that read the _variants_ stay, and so do their variant-level tests
  (`prune_rewrite.rs` `HypotenuseV2 → Absolute`, the clamp/range assertions in
  `neat-core/tests/prune_synapse.rs`): JSON can no longer reach them, but they
  exist until #832. `.bin` squash codes 35/36 still load until #831.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@ca0a73d32656,
  milestone/817-neat-core-hypot-removal-neat-core@aba6f66c7d22 — since
  2026-11-30T06:21:52Z (issue opened) — 9 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #884 is the phase 1
  this depends on; #901, #855 and #824 only add `RELEASING.md` entries, which
  are kept; #910 is merged in. None delivers or contradicts #830. The NOT
  checked paths are directory-less names of files this PR edits under
  `neat-core/`, plus consumer files, which the code search below covers.
- Owner direction on #817 (2026-12-02): merge the phase-2 migrations and confirm
  the six-consumer gate is green first. NEAT-AI-scorer#692,
  NEAT-AI-Backpropagation#219 and NEAT-AI-Ockham#300 all merged on 2026-12-03;
  the gate is green on this branch (Evidence).
- Against the milestone the PR diff also carries `Develop`'s #907 and #910
  (about 156k lines, mostly golden captures), because the milestone has not
  synced since. This issue's own change is `git diff origin/Develop...HEAD`.

## Evidence

Backend-only change (no UI files).

- `./quality.sh < /dev/null` on head `4a30bf9`: exit 0 — 1817 Rust tests passed,
  0 failed, plus the Deno suites (including `tests/wasm_prune_parity_test.ts`),
  clippy, fmt, deny, lockfile freshness, the Mermaid check and the release build
  (`neat-core v0.31.0`).
- `scripts/check-downstream-consumers.sh < /dev/null` (clone mode, consumers at
  `Develop`) on `ee0b6aa`: all 6 registered consumers compile, exit 0. The only
  later commit touches tests and doc comments.
- The gate only compiles consumers, so the two the issue named were also tested
  against this core through their `../../NEAT-AI-core/neat-core` path
  dependency: NEAT-AI-Backpropagation `814ec8c` `cargo test --workspace` 382
  passed, 0 failed; NEAT-AI-Ockham `dba1057` 949 passed, 0 failed.
- **Downstream code search.**
  `gh search code --repo stSoftwareAU/<consumer>
  --extension rs HYPOT` for
  each repository in `scripts/downstream-consumers.txt`. Hits: scorer, doc
  comments in `rust_scorer/src/gpu/forward_mse_batched.rs`; Backpropagation, a
  doc comment in `backpropagation/src/gene_facets.rs`; Rebase, a comment in
  `rebase/src/forest.rs`; Forests, comments in `forests/src/graft.rs` (other
  hits are "hypothetical"); Ockham, a doc comment in `ockham/src/prune.rs`
  (others "hypothesis"); Lamarck, "hypothesis" only. Confirmed by grepping
  shallow clones at `Develop` (scorer `7de59c5`, Backpropagation `814ec8c`,
  Rebase `f009c45`, Forests `1bae087`, Ockham `dba1057`, Lamarck `8daaaad`):
  every `HYPOT` in a `.rs` file is a comment, and no non-Rust fixture names
  `"HYPOT"`/`"HYPOTv2"` apart from one audit Markdown file. No consumer feeds
  either name to core, so nothing blocks this.
- **Minor bump.** `Cargo.toml` `0.30.2` (`Develop`) → `0.31.0`, with both
  lockfiles re-locked. The `feat(creature)!:` commit carries a
  `BREAKING CHANGE:` footer, and `RELEASING.md` has the `0.31.0` entry.
- `git diff origin/Develop -- neat-core/tests/golden/compact_legacy_*.json
  scripts/legacy_compaction_*.ts`
  is empty.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Written first and seen red: `parse_squash_name("HYPOT")` and
  `parse_squash_name("HYPOTv2")` return `UnknownSquash` carrying the name. —
  evidence:
  `neat-core/tests/retired_squash_names.rs::retired_names_no_longer_parse`,
  `neat-core/tests/creature/roundtrip.rs::retired_squash_variants_names_are_rejected`
  — reviewer: met — reason: with the base `HYPOT`/`HYPOTv2` arms restored in
  `neat-core/src/creature.rs` (temporarily), 8 of the 13 tests in
  `retired_squash_names.rs` failed — the five rejection tests, the zero-weight
  and remove-neuron differentials, and the orphan-capture check; all pass at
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
  `::remove_neuron_treats_a_retired_squash_as_unknown`, and the same shape for
  the zero-weight pass,
  `::prune_zero_weight_synapses_treats_a_retired_squash_as_unknown` — reviewer:
  met
- **met** — A test asserts the retired-record list equals exactly the set of
  records in each frozen capture that name either squash. Nothing else can be
  skipped, and a capture gaining a HYPOT record fails the test. — evidence:
  `neat-core/tests/retired_squash_names.rs::only_the_named_capture_records_name_a_retired_squash`
  (sorted lists, duplicates kept), `::every_listed_retired_record_exists`,
  `::orphan_capture_rows_naming_a_retired_squash_are_the_only_rejected_rows` —
  reviewer: met
- **met** — `git diff` shows the three `compact_legacy_*.json` captures
  unchanged. — evidence: empty diff on those files against `Develop` and the
  milestone — reviewer: met
- **met** — The PR's Test Plan lists every `parse_squash_name` caller and what
  it now returns for the two names. — evidence: Test Plan, "`parse_squash_name`
  callers" — reviewer: met — reason: not visible in a code diff; a re-review
  grepped every call site in `neat-core/src` and found each enclosing function
  in the table (now including the `compact_constant_merge.rs` callers,
  `compact_signature_merge.rs` `is_if_target` and `creature.rs` `is_if_squash`),
  with each stated result matching the code.
- **met** — The PR summary records a `gh` code search of each repository in
  `scripts/downstream-consumers.txt` for Rust sources that still feed either
  name to core. — evidence: Evidence, "Downstream code search" — reviewer: met —
  reason: not visible in a code diff; the reviewer found it in this file.
- **met** — `./quality.sh` exits 0, `scripts/check-downstream-consumers.sh`
  passes, and the version takes a minor bump. — evidence: `./quality.sh` exit 0
  on `4a30bf9`; downstream gate 6 of 6; `Cargo.toml` `0.30.2` → `0.31.0` —
  reviewer: met
- **unrequested** — `Develop` merged into the branch, bringing #907 and #910 —
  reviewer: unrequested — reason: needed so the change covers #910's
  `HYPOT`-naming capture and so NEAT-AI-Ockham compiles in the downstream gate.
- **unrequested** — `src/compact_orphan_activation.rs` replay skips rows naming
  a retired squash in #910's `orphan_activation_legacy.json` — reviewer:
  unrequested — reason: that capture arrived with the `Develop` merge; its rows
  are keyed by squash name, not record, so the skip uses `RETIRED_SQUASH_NAMES`
  and a test pins that exactly those rows are rejected.
- **unrequested** — HYPOT wording removed from module docs and README tables —
  reviewer: unrequested — reason: statements the rejection made false, fixed
  under the docs-follow-code rule.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`; the reviewer was given `AGENTS.md`
and `RELEASING.md`, the repository's standards.

- **violation** — Rust behaviour change without a test: the zero-weight pass now
  drops an exact-zero edge into a neuron naming `HYPOTv2`, and the old test was
  deleted with no replacement — evidence:
  `neat-core/tests/compact_zero_weight.rs` — reason: fixed in this diff
  (`prune_zero_weight_synapses_treats_a_retired_squash_as_unknown`, red with the
  `HYPOTv2` arm restored)
- **violation** — Doc made false: `always_keep` said it keeps an edge into a
  `HYPOTv2` neuron — evidence: `neat-core/src/compact_zero_weight.rs` — reason:
  fixed in this diff
- **clean** — three-phase flow (phase 1 #829, consumers migrated, breaking
  signal and log entry); version and lockfiles consistent;
  `#[allow(deprecated)]` naming #832 (review-enforced); one parse home; oracle
  rules 1, 3 and 5 (review-enforced); "what" not "how" test naming
  (review-enforced); named tests exist; no wasm, `unsafe` or workflow change.
  Optional items fixed too: the bare `checked == 10` count now derives from the
  list, the stale `AGG_WEIGHT` reason and the `compact_unity_constant.rs` arm
  wording.

## Test Plan

- `./quality.sh < /dev/null` on `4a30bf9`: passed (exit 0; 1817 Rust tests, 0
  failed).
- `scripts/check-downstream-consumers.sh < /dev/null`: passed, 6 of 6.
- New: `neat-core/tests/retired_squash_names.rs` — rejection by name with a
  live-name control; `compile_creature`, `prune_neuron`, `prune_synapse`,
  `cleanup_creature` refusals; differential `simplify_large_weights`,
  `remove_neuron` and `prune_zero_weight_synapses` against `NOT_A_SQUASH`, each
  with a live control that takes the other outcome; the retired-record sweep in
  both directions; the orphan-capture check. Red against base: 8 of the 13 fail
  with the base `creature.rs` (the five rejection tests, the zero-weight and
  remove-neuron differentials, the orphan-capture check), the simplify test
  fails with the base
  `compact_simplify_large_weights.rs`, and the zero-weight test fails with the
  `HYPOTv2` arm restored.
- Edited, replays through the one list: `src/compact_orphan_activation.rs`
  (asserts each skipped row is rejected and that at least one was skipped),
  `compact_simplify_large_weights.rs` and `compact_remove_neuron.rs` (expected
  counts derived from the list).
- Edited:
  `neat-core/tests/compact_unity_constant.rs::a_constant_weight_that_overflows_is_refused_before_any_change`.
  The frozen `unity_overflow` record names `HYPOT`, so the same shape is built
  on `MINIMUM`; the test still asserts `NonFiniteConstantWeight` before any
  mint, plus the finite control.
- Edited, HYPOT JSON cases removed because the names no longer load:
  `prune_synapse.rs`, `prune_neuron.rs`, `prune_cleanup.rs`, `prune_json.rs`,
  `prune_splice.rs`, `creature_compile.rs`, `compact_aggressive_prune.rs`,
  `compact_zero_weight.rs`, `compact_signature_merge.rs`. The fold and
  conversion behaviour they asserted is unreachable from JSON; the refusal is
  covered by `retired_squash_names.rs`. Their `MINIMUM`/`MAXIMUM`/`MEAN` and
  `ABSOLUTE` assertions stay, and the variant-level clamp/range tests in
  `prune_synapse.rs` are kept as on `Develop`.
- Golden record: `neat-core/tests/golden/prune_wasm_parity.json` regenerated
  with `UPDATE_PRUNE_GOLDEN=1`, without `single_edge_hypot_v2_becomes_absolute`
  or the `HYPOT`/`HYPOTv2` outputs of `zero_edge_aggregate_outputs_fold`; the
  drift check in `neat-core/tests/prune_json.rs` and
  `tests/wasm_prune_parity_test.ts` pass.

### `parse_squash_name` callers and what they now do for `HYPOT` / `HYPOTv2`

| Caller                                                                       | Result for either name                                                     |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `creature.rs` `compile_creature_impl`                                        | `Err(CreatureError::UnknownSquash(name))`                                  |
| `if_graft.rs` `validate_creature_topology`                                   | `Err` (`GraftError` wrapping `UnknownSquash`)                              |
| `prune_neuron.rs` `squash_of`                                                | `Err` wrapping `UnknownSquash`, so `prune_neuron` / `prune_synapse` refuse |
| `prune_cleanup.rs` `squash_of`                                               | `Err(CleanupError)` from `UnknownSquash`, so `cleanup_creature` refuses    |
| `creature_validate.rs` `forward_only_rules`                                  | read as "not `IF`" (answers unchanged)                                     |
| `creature_validate_packed.rs` `squash_code_for`                              | `SQUASH_UNKNOWN` (255), read as "not `IF`"                                 |
| `compact_remove_neuron.rs` `needs_constant_branch`                           | not an aggregate: bias fold, as for any unknown name                       |
| `compact_parallel_bridge.rs` `target_is_not_a_plain_sum`                     | `true` (conservative)                                                      |
| `compact_backward_synapse.rs` `remove_backward_synapses`                     | target not proven to sum: edge kept                                        |
| `compact_identity_chain.rs` `fold_identity_chain_impl`                       | declines, as for any unknown name                                          |
| `compact_behaviour_guard.rs` `is_discontinuous_neuron`                       | `false`                                                                    |
| `compact_complement_bypass.rs` `is_aggregate_squash`                         | not an aggregate                                                           |
| `compact_constant_fold.rs` `scalar_squash` / `is_aggregate_target` / `is_if` | not folded; not an aggregate; not `IF`                                     |
| `compact_if_collapse.rs` `is_if`                                             | not `IF`                                                                   |
| `compact_signature_merge.rs` `find_group`                                    | merge declined (unparsable squash)                                         |
| `compact_signature_merge.rs` `is_if_target`                                  | not `IF`                                                                   |
| `compact_constant_merge.rs` `merge_groups`                                   | judged per synapse like an aggregate, not `IF`; merges unchanged           |
| `compact_constant_merge.rs` `ConsumerView::is_if`                            | `false` (not `IF`)                                                         |
| `compact_constant_merge.rs` `ConsumerView::is_per_synapse`                   | `true`, as for the aggregate it parsed to before, so merges are unchanged  |
| `creature.rs` `is_if_squash` (duplicate-synapse rule, `creature_validate`)   | `false` (not `IF`)                                                         |
| `compact_simplify.rs` `squash`                                               | `None`                                                                     |
| `compact_zero_weight.rs` `prune_zero_weight_synapses`                        | not a zero-term-counting target: untyped zero edge dropped                 |
| `compact_orphan_activation.rs` (unit test only)                              | retired rows skipped and asserted rejected                                 |

`compact_simplify_large_weights.rs` does not call it: it matches names against
`CANDIDATE_SQUASHES`, which no longer lists either, so both are non-candidates
like `NOT_A_SQUASH`.

Not done or not checked: the wasm32/wasm64 builds and
`scripts/check_wasm_arch_parity.ts` were not run (no wasm code changed); the
downstream compile gate ran on `ee0b6aa`, not re-run after `4a30bf9` (tests and
doc comments only); consumer test suites were run for Backpropagation and Ockham
only. The `prune_rewrite.rs` docs describe variant rules JSON can no longer
reach; they go with #832.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
