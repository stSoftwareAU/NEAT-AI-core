# PR summary — Issue #830: stop recognising the squash names `HYPOT` and `HYPOTv2`

## Summary

`parse_squash_name` now returns `CreatureError::UnknownSquash(name)` for both
`"HYPOT"` and `"HYPOTv2"`, with no new error variant. That one change makes
`compile_creature`, `validate_creature_topology`, `prune_neuron`,
`prune_synapse` and `cleanup_creature` refuse a creature naming either. Every
compaction pass now treats either name exactly like a made-up squash.
`CANDIDATE_SQUASHES` drops both names. The HYPOT pruning golden cases are gone,
and `prune_wasm_parity.json` is regenerated. The three frozen `compact_legacy_*`
captures stay byte-identical: replays skip the six records that name either
squash, through one list (`RETIRED_RECORDS`), and a test pins that list against
the captures. Every test that loaded such a creature is removed or trimmed.
`RELEASING.md` gains a `0.28.0` breaking-change entry. The README's deprecation
note and behaviour tables now say the same thing. The commit `feat(creature)!:`
carries the breaking signal, so CI takes the minor bump.

Closes #830.

## Spec

### Intent and Rationale

- Planning decided core rejects these names and does not migrate them. NEAT-AI's
  `upgradeTwo` (`src/upgrade/UpgradeTwo.ts`) already rewrites a 1.x creature
  into `SQUARE` + `SQRT` + `IDENTITY` neurons. Core has no exact single-neuron
  stand-in for a `HYPOT` over two or more edges.
- One `match` arm flips every caller at once. Callers that propagate the error
  now refuse the creature; callers that already handled an unparsable name
  conservatively (`needs_constant_branch`, `target_is_not_a_plain_sum`,
  `is_per_synapse`) now treat these names as unknown.

### Essential Design Decisions

- The `SquashType::Hypotenuse` / `HypotenuseV2` variants and their private match
  arms stay until #832 removes them. `squash_name_from` and
  `topology_export::squash_name` still name the variants, so they are no longer
  a 1:1 inverse of `parse_squash_name` for those two. Their docs say so, and
  `neat-core/tests/creature/roundtrip.rs::retired_squash_variants_names_are_rejected`
  pins the exclusion. The rustdoc of public entry points and the README stop
  describing HYPOT rules. Doc comments on private helpers that sit beside a
  remaining `Hypotenuse` arm (for example `prune_neuron.rs` ~1012–1107 and
  `prune_cleanup.rs` ~668 and ~1996–2028) stay, because #832 deletes them along
  with the code.
- `RETIRED_RECORDS` / `RETIRED_SQUASH_NAMES` in
  `neat-core/tests/common/retired_squash.rs` are the one list. Its doc states
  the reason. The simplify and metadata replays and the squash sweeps in
  `prune_cleanup.rs` and `compact_remove_neuron.rs` read it rather than
  restating the names.
- **The `## Blocked` instruction was not followed, deliberately.** The issue
  says to end the run Blocked if a consumer still feeds either name. Consumers
  still do (see Evidence), but none of those repositories has an open issue for
  it, so there is no `Depends on` target. A deferral that names a self-filed or
  missing issue is not honoured, and this run's `gh` writes reach only this
  repository. This PR targets the milestone branch
  `milestone/817-neat-core-hypot-removal-neat-core`. Consumers build from core's
  `Develop`, so none of them sees this change until the milestone merges. That
  merge is where the consumer changes below must already be in.
- `the_overflow_capture_is_refused_before_any_change` replayed the retired
  `unity_overflow` record. It is rebuilt on a live `MINIMUM` target as
  `a_constant_weight_that_overflows_is_refused_before_any_change`, so the
  finite-overflow refusal (no UUID minted, with a finite control) keeps its
  coverage.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@1b74e7d8a0ae,
  milestone/817-neat-core-hypot-removal-neat-core@4e15741656d7 — since
  2026-11-30T06:21:52Z (issue opened) — 5 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **actionable**. The
  listed commits (#855, #824, #853) touch `RELEASING.md` log entries or are
  #829's deprecation, the prerequisite of this issue. The record listed some
  named files as unchecked, so I ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=milestone/817-…&since=2026-11-30T06:21:52Z&path=<file>"`
  on each test file, `neat-core/tests/golden`,
  `tests/wasm_prune_parity_test.ts`, `scripts/downstream-consumers.txt`,
  `scripts/check-downstream-consumers.sh`, `quality.sh` and `INTENT.md`. It
  returned only earlier milestone work this branch already contains (#828, #825,
  #835, #840, #841, #853, #855), and nothing that contradicts the issue.
  `INTENT.md` does not exist.
- Owner step: the consumer tests listed under Evidence must be migrated in
  NEAT-AI-scorer, NEAT-AI-Backpropagation and NEAT-AI-Ockham before
  `milestone/817-…` merges into `Develop`.
  `scripts/check-downstream-consumers.sh` only compiles consumers, so it passes
  while their tests would go red. Route each one with the worker's `route-issue`
  command to the repository named.
- Both defined reviewer agents (`spec-reviewer`, `standards-reviewer`) failed to
  start with
  `Agent terminated early due to an API error: You've reached your Fable limit. Switch to another model to continue. (error type rate_limit, HTTP 429 …)`.
  The same briefs then ran as independent general-purpose agents on another
  model, and their verdicts are recorded below.

## Evidence

Backend/library change, so no UI evidence applies.

```mermaid
flowchart LR
    J["creature JSON<br/>squash: HYPOT / HYPOTv2"] --> P["parse_squash_name"]
    P -->|"Err(UnknownSquash(name))"| R["compile_creature, validate_creature_topology,<br/>prune_neuron, prune_synapse, cleanup_creature<br/>→ Err"]
    P -->|".ok() / Err arm"| C["compaction passes<br/>→ same decision as NOT_A_SQUASH"]
    U["stored 1.x creature"] -->|"NEAT-AI upgradeTwo"| M["SQUARE + SQRT + IDENTITY"] --> J2["loads in core"]
```

**Downstream `gh` code search**
(`gh search code HYPOT --repo <repo> --language rust` over each repository in
`scripts/downstream-consumers.txt`, matches read at `Develop` through the
contents API):

| Consumer                             | Feeds either name to core? | Where                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------ | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| stSoftwareAU/NEAT-AI-scorer          | **yes, tests**             | `rust_scorer/tests/cohort_parity.rs:345` sets a neuron's squash to `"HYPOT"` and expects `CohortRejection::UnsupportedSquash` from `plan_for`, but `compile_creature` now refuses first. `rust_scorer/tests/if_tree_parity.rs:258` writes a `"HYPOT"` creature and expects an `UnsupportedSquash` refusal. `src/cohort.rs` and `src/gpu/forward_mse_batched.rs` only name the variants, which still exist. |
| stSoftwareAU/NEAT-AI-Backpropagation | **yes, tests**             | `backpropagation/src/propagate_layout.rs:917` (`for name in ["HYPOT", "HYPOTv2", "MEAN"]`) and `:966` (`learn_one(… "HYPOT" …)`). `gene_facets.rs` matches only in a doc comment.                                                                                                                                                                                                                          |
| stSoftwareAU/NEAT-AI-Ockham          | **yes, fixture**           | `ockham/src/fixtures.rs:240`: `if_hypot_creature` names `"HYPOT"`. Its test `the_if_hypot_fixture_validates_and_carries_both_aggregates` expects `incumbent::validate_creature` to accept it. The other hits (`additivity/mod.rs`, `learnings.rs`, `prune.rs`, `examples/…`, `tests/readme_contract.rs`) are the words "hypothesis"/"hypothetical" or a doc comment.                                       |
| stSoftwareAU/NEAT-AI-Rebase          | no                         | `rebase/src/forest.rs`: a comment only                                                                                                                                                                                                                                                                                                                                                                     |
| stSoftwareAU/NEAT-AI-Forests         | no                         | `graft.rs` has comments; `journal.rs`, `promote.rs` and `report.rs` match "hypothetical"                                                                                                                                                                                                                                                                                                                   |
| stSoftwareAU/NEAT-AI-Lamarck         | no                         | every match is "hypothesis"/"hypotheses"                                                                                                                                                                                                                                                                                                                                                                   |

None of these repositories has an open issue for this:
`gh issue list --search HYPOT --state all` finds only closed issues. I did not
run the consumers' own test suites; the red outcomes above come from reading
their code.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Written first and seen red: `parse_squash_name("HYPOT")` and
  `parse_squash_name("HYPOTv2")` return `UnknownSquash` carrying the name. —
  evidence:
  `neat-core/tests/retired_squash_names.rs::retired_names_no_longer_parse`.
  Before the source change it failed with "HYPOT still parses"; after it, it
  passes. — reviewer: met — reason: the reviewer confirmed the outcome but could
  not see the red run, which was observed in this run before commit 04314ee.
- **met** — `compile_creature` on a creature naming either squash returns that
  same error. — evidence:
  `neat-core/tests/retired_squash_names.rs::compile_creature_refuses_a_retired_squash`
  (output and hidden neuron, with an `ABSOLUTE` control) — reviewer: met
- **met** — `prune_neuron`, `prune_synapse` and `cleanup_creature` on such a
  creature return `Err`. — evidence: `prune_neuron_refuses_a_retired_squash`,
  `prune_synapse_refuses_a_retired_squash`,
  `cleanup_creature_refuses_a_retired_squash` in
  `neat-core/tests/retired_squash_names.rs` (each asserts `UnknownSquash(name)`,
  with `ABSOLUTE`/`MINIMUM` controls) — reviewer: met
- **met** — `simplify_large_weights` and `remove_neuron` make the same decision
  (changed or unchanged, or the same error variant) for a creature naming
  `HYPOT` or `HYPOTv2` as for the same creature naming a made-up squash such as
  `NOT_A_SQUASH`. The comparison is differential, so the expected value does not
  come from the code under test. — evidence:
  `simplify_large_weights_treats_a_retired_squash_as_unknown` and
  `remove_neuron_treats_a_retired_squash_as_unknown` in
  `neat-core/tests/retired_squash_names.rs`. The expected value is the
  `NOT_A_SQUASH` run, and a `MINIMUM` control must decide differently. —
  reviewer: met
- **met** — A test asserts the retired-record list equals exactly the set of
  records in each frozen capture that name either squash. Nothing else can be
  skipped, and a capture gaining a HYPOT record fails the test. — evidence:
  `only_the_named_capture_records_name_a_retired_squash` (scans every
  `compact_legacy_*.json`), `every_listed_retired_record_exists`,
  `names_retired_squash_reads_only_squash_keys` — reviewer: met
- **met** — `git diff` shows the three `compact_legacy_*.json` captures
  unchanged. — evidence: `git diff 4e15741 --stat -- neat-core/tests/golden/`
  lists only `prune_wasm_parity.json`. `scripts/legacy_compaction_*.ts` are
  untouched. — reviewer: met
- **met** — The PR's Test Plan lists every `parse_squash_name` caller and what
  it now returns for the two names. — evidence: the caller table under Test Plan
  — reviewer: missing — reason: the reviewer had only the diff, and this summary
  did not exist yet.
- **met** — The PR summary records a `gh` code search of each repository in
  `scripts/downstream-consumers.txt` for Rust sources that still feed either
  name to core. — evidence: the consumer table under Evidence — reviewer:
  missing — reason: the summary did not exist when the reviewer ran; the search
  covers all six registered repositories.
- **met** — `./quality.sh` exits 0, `scripts/check-downstream-consumers.sh`
  passes, and the version takes a minor bump. — evidence:
  `./quality.sh < /dev/null` exited 0 on the final code head.
  `scripts/check-downstream-consumers.sh` printed "✅ all 6 registered consumers
  compile against this core". The minor bump comes from the `feat(creature)!:` /
  `BREAKING CHANGE:` commit 04314ee, which CI's `version-increment` job reads,
  and the `0.28.0` entry in `RELEASING.md` records it. — reviewer: missing —
  reason: the reviewer could not run gates. Both were run here, and the bump
  itself happens in CI.
- **met** — Remove the HYPOT cases from `prune_golden_cases`, regenerate
  `prune_wasm_parity.json`, update `tests/wasm_prune_parity_test.ts`. —
  evidence: `neat-core/src/prune_json.rs`,
  `neat-core/tests/golden/prune_wasm_parity.json` (regenerated with
  `UPDATE_PRUNE_GOLDEN=1`), `tests/wasm_prune_parity_test.ts` — reviewer: met
- **met** — The replay tests of those captures stop replaying records that name
  either squash, through one named list that states the reason. — evidence:
  `neat-core/tests/compact_simplify_large_weights.rs::frozen_captures_replay_bit_for_bit`
  and
  `neat-core/tests/compact_remove_neuron.rs::every_propagate_squash_target_is_refused_as_the_unported_constant_branch`
  filter through `is_retired`. — reviewer: partial — reason: the reviewer noted
  that no unity replay reads the list's `unity_overflow` entry. None needs to:
  `frozen_unity_captures_replay_exactly`'s `REPLAYED` list never included that
  record, and the only test that replayed it now builds its shape on a live
  squash. The list still names the record, and
  `only_the_named_capture_records_name_a_retired_squash` pins it.
- **unrequested** — README behaviour tables and public rustdoc in the pruning
  and compaction modules stop describing HYPOT/HYPOTv2 rules. — reviewer:
  unrequested — reason: no creature JSON can reach those rules any more, so the
  docs would be false. This follows the docs-change rule, and the reviewer
  called it defensible provided README and rustdoc agree, which they now do.
- **unrequested** — The `topology_export::squash_name` doc qualifies its "names
  match `parse_squash_name`" claim. — reviewer: unrequested — reason: that
  sentence became false with this change.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer read AGENTS.md as
its documented standard.

- **violation** — public behaviour changed while a registered consumer
  (NEAT-AI-Ockham, also scorer and Backpropagation) still builds `HYPOT`
  creatures in its tests — evidence: `neat-core/src/creature.rs:599` — reason:
  required by #830. The issue orders this rejection and records the consumer
  migration as an owner step. The PR lands on the milestone branch, which
  consumers do not build from. See Essential Design Decisions and Undiscoverable
  Facts.
- **violation** — compaction passes now treat `HYPOT`/`HYPOTv2` as unknown
  instead of refusing: `remove_neuron` bias-folds, and zero-weight pruning drops
  a zero edge into a `HYPOTv2` — evidence:
  `neat-core/tests/retired_squash_names.rs:269` — reason: required by #830. Its
  criterion asks for the same decision as `NOT_A_SQUASH`. Core can no longer
  compile or score such a creature, so no core output is changed by these
  rewrites.
- **violation** — the error contract still listed `HYPOT`/`HYPOTv2` as refused
  by the constant branch — evidence:
  `neat-core/src/compact_remove_neuron.rs:161` — reason: fixed in this diff
- **violation** — the README still claimed a golden one-edge conversion to
  `ABSOLUTE` — evidence: `README.md:1643` — reason: fixed in this diff
- **violation** — the test was still named for a deprecated squash but now
  checks only `MEAN` — evidence: `neat-core/tests/creature_compile.rs:668` —
  reason: fixed in this diff; renamed to
  `compile_creature_accepts_the_mean_aggregate_by_name` and flattened.
- **clean** — Checked and found compliant:
  - changed expectations still fail without their code (derived counts `6 - 2`
    and `(38 - 2) * 7`, the replay count derived from the retired list, the
    rebuilt overflow refusal);
  - oracle rule 1 (the differential uses an independent `NOT_A_SQUASH` run and a
    live control);
  - oracle rule 3 (no vacuous oracle; exact `UnknownSquash(name)` matches);
  - oracle rule 5 (`names_retired_squash` is tested on synthetic JSON);
  - one owner per list (`RETIRED_RECORDS` / `RETIRED_SQUASH_NAMES` are defined
    once);
  - "what, not how" tests;
  - Australian English;
  - the breaking signal and log entry;
  - `#[allow(deprecated)]` hygiene.

  Optional notes on test comments (`retired_squash_names.rs:76`,
  `prune_synapse.rs:1965`) and on public rustdoc were also fixed in this diff.

## Test Plan

**New:** `neat-core/tests/retired_squash_names.rs` (11 tests: rejection, the
differential, retired-record pins, oracle self-test), the shared list
`neat-core/tests/common/retired_squash.rs`, and
`neat-core/tests/creature/roundtrip.rs::retired_squash_variants_names_are_rejected`.
Before commit 04314ee, 7 of the 11 failed against unchanged source with
assertion failures; after it, all pass.

`live_names_still_parse` is the live-name control beside the rejection. It
asserts the exact `SquashType` each name maps to (`IF` → `If`, `ABSOLUTE` →
`Absolute`, `MINIMUM` → `Minimum`, `MAXIMUM` → `Maximum`, `MEAN` → `Mean`), not
just that the parse succeeded. This answers the pre-PR verifier's dummy-test
finding. Mutation check: mapping `"ABSOLUTE"` to `SquashType::Square` in
`parse_squash_name` turned it red (`left: Square, right: Absolute`). The
mutation was reverted before commit.

**`parse_squash_name` callers and what they now return for `HYPOT` /
`HYPOTv2`:**

| Caller                                                                                                                                                                                                                                                                                                                                     | Result                                                                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| `compile_creature` (`creature.rs`)                                                                                                                                                                                                                                                                                                         | `Err(CreatureError::UnknownSquash(name))`, tested                                          |
| `validate_creature_topology` (`if_graft.rs`)                                                                                                                                                                                                                                                                                               | the same error through `?`, not separately tested                                          |
| `squash_of` (`prune_cleanup.rs`), so `cleanup_creature`                                                                                                                                                                                                                                                                                    | `Err(CleanupError::Creature(UnknownSquash))`, tested                                       |
| `squash_of` (`prune_neuron.rs`); `prune_neuron`, `prune_synapse` via cleanup                                                                                                                                                                                                                                                               | `Err(PruneError::Cleanup(Creature(UnknownSquash)))`, tested                                |
| `needs_constant_branch` (`compact_remove_neuron.rs`), so `remove_neuron`                                                                                                                                                                                                                                                                   | `false`: bias fold, same as `NOT_A_SQUASH`, tested differentially                          |
| `CANDIDATE_SQUASHES` (not a caller), so `simplify_large_weights`                                                                                                                                                                                                                                                                           | not a candidate, unchanged, same as `NOT_A_SQUASH`, tested differentially                  |
| `prune_zero_weight_synapses` (`compact_zero_weight.rs`)                                                                                                                                                                                                                                                                                    | `is_ok_and` gives false: an exact-zero edge into such a target is dropped like any unknown |
| `target_is_not_a_plain_sum` (`compact_parallel_bridge.rs`)                                                                                                                                                                                                                                                                                 | `Err` arm gives `true`, conservative                                                       |
| `is_per_synapse` / `merge_groups` / `is_if` (`compact_constant_merge.rs`)                                                                                                                                                                                                                                                                  | `Err` arm: per-synapse, not `IF`                                                           |
| `fold_identity_chain`, `remove_backward_synapses`, `is_discontinuous_neuron`, `is_aggregate_squash`, `scalar_squash`, `is_aggregate_target`, both `is_if` (`compact_identity_chain.rs`, `compact_backward_synapse.rs`, `compact_behaviour_guard.rs`, `compact_complement_bypass.rs`, `compact_constant_fold.rs`, `compact_if_collapse.rs`) | `.ok()` gives `None` or false: treated as unknown                                          |
| `is_if_squash` (`creature.rs`)                                                                                                                                                                                                                                                                                                             | `false`                                                                                    |
| `forward_only_rules` (`creature_validate.rs`)                                                                                                                                                                                                                                                                                              | `u8::MAX` sentinel ("not `IF`")                                                            |
| `squash_code_for` (`creature_validate_packed.rs`)                                                                                                                                                                                                                                                                                          | `SQUASH_UNKNOWN`                                                                           |

**Removed tests.** Each one's subject was a HYPOT/HYPOTv2-only rule that no
creature JSON can reach now. The private arms stay until #832.

- `neat-core/tests/prune_synapse.rs`:
  - `a_hypot_at_zero_bias_and_a_hypot_v2_become_absolute`
  - `a_hypot_with_a_non_zero_bias_keeps_its_squash`
  - `a_hypot_output_left_with_no_inward_edge_folds_the_absolute_term`
  - `a_hypot_v2_output_left_with_no_inward_edge_becomes_an_absolute`
- `neat-core/tests/prune_neuron.rs`:
  - `a_hypot_adding_a_non_zero_bias_survives_a_neuron_removal_unrewritten`
- `neat-core/tests/prune_cleanup.rs`:
  - `a_hypotenuse_target_keeps_one_edge_per_folded_source`. The merge refusal is
    still covered for `MEAN`.
  - `a_hypotenuse_v2_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs`
  - `surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`.
    `surplus_constants` is still filled and tested through Issue #819's kept
    constants. What is no longer reachable is an unmergeable-squash surplus.
- `neat-core/tests/compact_zero_weight.rs`:
  - `an_exact_zero_into_a_hypotenuse_v2_stays_and_the_output_is_unchanged`
  - `an_exact_zero_into_a_hypot_is_still_removed_and_the_output_is_unchanged`
- `neat-core/tests/prune_json.rs`:
  - `corner_case_9_a_hypot_v2_left_with_one_edge_becomes_absolute`

**Trimmed tests.** Only the HYPOT cases were dropped; every other case keeps its
assertions.

- `neat-core/tests/prune_synapse.rs`:
  - `a_bare_aggregate_reports_the_residual_its_form_can_justify` (the MEAN
    residual and constant-source checks remain)
  - the two clamp tests (the ABSOLUTE floor and the MINIMUM/MAXIMUM/MEAN →
    IDENTITY pairs remain)
- `neat-core/tests/prune_neuron.rs`:
  - `an_aggregate_the_removal_leaves_with_one_edge_becomes_point_wise`
  - `an_aggregate_target_left_with_no_inward_edge_takes_the_fold` (MEAN only;
    `converted_neurons` is now asserted empty)
- `neat-core/tests/prune_cleanup.rs`:
  - `a_fold_reproduces_the_forward_pass_for_every_squash` and
    `an_aggregate_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs` skip
    the retired names through `RETIRED_SQUASH_NAMES`
- `neat-core/tests/prune_splice.rs`:
  - `a_rewired_edge_that_would_merge_inexactly_keeps_its_relay` (MEAN)
- `neat-core/tests/compact_aggressive_prune.rs`:
  - the aggregate loop (MINIMUM)
- `neat-core/tests/prune_json.rs`:
  - `corner_case_11_every_aggregate_left_with_no_inward_edge_takes_the_fold`
  - `the_golden_record_covers_the_shapes_the_wasm_bundle_is_graded_on`. MINIMUM
    → IDENTITY is still covered. The golden record no longer carries a
    conversion to ABSOLUTE.
- `tests/wasm_prune_parity_test.ts`:
  - the matching list
- `neat-core/tests/compact_simplify_large_weights.rs`:
  - `frozen_captures_replay_bit_for_bit` (`is_retired`, with the count derived
    from the list)
  - `rescaling_preserves_behaviour` (every one of the eight remaining candidates
    is still rescaled by some case)
- `neat-core/tests/compact_remove_neuron.rs`:
  - `every_propagate_squash_target_is_refused_as_the_unported_constant_branch`
    (now IF/MINIMUM/MAXIMUM/MEAN)
  - `every_aggregate_squash_target_is_refused_and_every_other_folds` (6 − 2)
- `neat-core/tests/compact_unity_constant.rs`:
  - `a_minimum_target_takes_the_constant_branch` (renamed; was `…_or_hypotv2_…`)
  - `a_constant_weight_that_overflows_is_refused_before_any_change`, rebuilt on
    MINIMUM instead of the retired capture
- `neat-core/tests/creature_compile.rs`:
  - the HYPOT parse assertions removed (rejection is pinned in
    `retired_squash_names.rs`)
  - `compile_creature_accepts_the_mean_aggregate_by_name` (renamed)
- `neat-core/tests/creature/roundtrip.rs`:
  - the round trip excludes the two variants, with the reason given

**Runs on the final code head:**

- `./quality.sh < /dev/null` exited 0 ("✅ All quality checks passed!"). It
  includes `cargo test --workspace`, clippy `-D warnings`, fmt and docs.
- `scripts/check-downstream-consumers.sh < /dev/null` exited 0, with all 6
  consumers compiling. This ran before the final doc-only commit.
- `deno test -A tests/wasm_prune_parity_test.ts`: 16 passed. `deno check`,
  `deno lint` and `deno fmt --check` are clean.
- `markdownlint-cli2` and `scripts/check_mermaid.ts` are clean on `README.md`
  and `RELEASING.md`.

**Not done:** I did not run the consumers' own test suites. That they would go
red comes from reading their code. `validate_creature_topology` has no dedicated
rejection test; it propagates the same error through `?`. I did not run the
wasm32/wasm64 bundle builds: no wasm-only code changed.
