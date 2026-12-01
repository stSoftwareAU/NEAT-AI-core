# HYPOT removal 4: remove `SquashType::Hypotenuse` and `HypotenuseV2` (Issue #832)

## Summary

This PR deletes `SquashType::Hypotenuse` (code 35, `HYPOT`) and
`SquashType::HypotenuseV2` (code 36, `HYPOTv2`), together with every kernel arm,
pruning and cleanup rule and name mapping that read them. Codes 35 and 36 are
retired and never reused. `squash::RETIRED_SQUASH_CODES` is now the one list of
them: the #831 load rejection reads it, and so does the packed validator, which
now reads those codes back as the unknown squash name instead of `IDENTITY`.
`RELEASING.md` gets a `0.30.0` breaking-change entry, and the commit carries the
`feat(squash)!:` / `BREAKING CHANGE:` signal.

Two registered consumers, NEAT-AI-scorer and NEAT-AI-Backpropagation, still name
both variants on `Develop` and stop compiling against this core. This PR
therefore does not close the issue. Part of #832.

## Blocked

This removal must not merge to `Develop` until both registered consumers have
migrated. `scripts/check-downstream-consumers.sh` stays red until then, and that
red is correct: the fix belongs in the consumers, never in the gate.

- Depends on a NEAT-AI-scorer issue (not yet filed): drop
  `SquashType::Hypotenuse` and `SquashType::HypotenuseV2` from
  `squash_is_hosted` in `rust_scorer/src/cohort.rs`.
- Depends on a NEAT-AI-Backpropagation issue (not yet filed): drop both variants
  from `aggregate_kind_for` in `backpropagation/src/propagate_layout.rs` and
  delete its `HYPOT` tests.

Re-checked on 2026-12-01 in the retry pass. A GitHub code search of both
repositories still finds `SquashType::Hypotenuse | SquashType::HypotenuseV2` on
their default branches. Neither repository has an issue or pull request for the
migration; the only issue search hits are the closed #52 and the merged #75 in
NEAT-AI-Backpropagation, which predate this work. This run cannot file or fix
work in another repository, so no `owner/repo#N` number exists to cite. An
operator files both issues, for example with the worker's `route-issue` command.
Once both merge, rerun `scripts/check-downstream-consumers.sh` and confirm it is
green before this branch reaches `Develop`.

## Spec

### Intent and Rationale

- This is phase 3 of the three-phase flow under #817. #829 deprecated the
  variants, and #830 and #831 made the name and code load boundaries refuse
  them, so deleting the variants cannot make a stored creature silently compute
  `IDENTITY`.
- `match` exhaustiveness forces every site to change together, so the deletion
  lands as one change. It is deletion-only in source.

### Essential Design Decisions

- One owner for the retired codes: `RETIRED_SQUASH_CODES` moved from a private
  const in `network.rs` to `pub(crate)` in `squash.rs`, and `network.rs` and
  `creature_validate_packed.rs::squash_name_for` both read it. Tests cannot see
  a `pub(crate)` item, so the test tree has one copy of its own,
  `RETIRED_SQUASH_CODES` in `neat-core/tests/common/retired_squash.rs`. Every
  sweep that walks the code range skips 35 and 36 by code, because their names
  now come back as `IDENTITY`.
- Some helpers were left without a caller, as the issue anticipated, and were
  deleted:
  - `zero_edge_rewrite`, `set_squash` and the `Option<SquashConversion>` half of
    `TargetOutcome::Folded` in `prune_neuron.rs`;
  - the magnitude fold in `fold_bare_aggregate`;
  - the `bias` parameter of `prune_rewrite::replacement`, and the `non_negative`
    floor allowance of `clamps_identically`, which only the `HYPOT → ABSOLUTE`
    rule ever used.

  `PruneResult::converted_neurons` stays, because
  `convert_single_edge_aggregates` still fills it.
- `From<u8> for SquashType` keeps its shape: 35 and 36 now fall to
  `_ => Identity` like any unassigned code. The public sum-of-squares SIMD
  helpers stay, as the issue asks. Only their docs changed, and they no longer
  claim a squash uses them.
- `SquashType::Mean` keeps its pre-existing `/// Deprecated:` doc line. #817
  leaves the question of deprecating MEAN to #810, and this issue says only that
  `Mean` stays.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@3fd7a2c92640,
  milestone/817-neat-core-hypot-removal-neat-core@739f602b6690 — since
  2026-11-30T06:22:30Z (issue opened) — 19 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **actionable**. The
  listed commits are the #829, #830 and #831 dependencies this issue builds on,
  plus unrelated `prune_cleanup` / README edits (#819, #822, #823, #826) that
  this branch already contains. None of them delivers or contradicts the
  removal. The files the record left unchecked were read at this branch's head
  instead.
- On 2026-12-01, `NEAT-AI-scorer` `rust_scorer/src/cohort.rs:204`
  (`squash_is_hosted`) and `NEAT-AI-Backpropagation`
  `backpropagation/src/propagate_layout.rs:102` (`aggregate_kind_for`, plus
  tests around lines 913–969) still named both variants on `Develop`. Neither
  repository has an open issue for that migration. Both are consumers, not
  dependencies, of this repository, so this run could not push to them, file an
  issue there, or defer on one.

## Evidence

Backend-only Rust change; no UI file is touched.

- `./quality.sh < /dev/null` exits 0 ("✅ All quality checks passed!") on head
  `495b90b`.
- `cargo test --workspace` passed 1634 tests with 0 failures, run on `0e4f0c6`.
  The only later commit, `495b90b`, changes docs and `tests/range.rs`; that test
  target (9 passed) and the gate above were re-run on it.
- `cargo check -p neat-core --target wasm32-unknown-unknown` exits 0. The
  container has no rustup, so the check ran against the official
  `rust-std-<rustc version>-wasm32-unknown-unknown` from static.rust-lang.org,
  unpacked into a scratch sysroot that was deleted afterwards.
- `scripts/detect-breaking.sh 739f602..HEAD` prints `true`, so CI's
  `version-increment` takes the minor bump to `0.30.0`.
- `scripts/check-downstream-consumers.sh` (clone mode) fails on 2 of 6
  consumers. NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck
  compile. NEAT-AI-scorer and NEAT-AI-Backpropagation fail with
  `error[E0599]: no variant, associated function, or constant named \`Hypotenuse\`
  found for enum \`SquashType\``, and the same error for`HypotenuseV2`.
- Owner step: in NEAT-AI-scorer, drop the two variants from `squash_is_hosted`
  (`rust_scorer/src/cohort.rs:204`). In NEAT-AI-Backpropagation, drop them from
  `aggregate_kind_for` (`backpropagation/src/propagate_layout.rs:102`) and its
  `HYPOT` tests. Both must merge before
  `milestone/817-neat-core-hypot-removal-neat-core` merges to `Develop`. No
  issue exists for either migration, so an operator files one in each repository
  with the worker's `route-issue` command.

Remaining mentions of `Hypotenuse` / `HYPOT` under `neat-core/src`, and why each
stays:

| Where                                                                                                                                     | Why it stays                                                       |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `squash.rs` `SquashType` doc and its two `compile_fail` doctests                                                                          | the retired-code note and the gate proving the variants are gone   |
| `squash.rs` comment in the enum and `RETIRED_SQUASH_CODES` doc                                                                            | the retired-code comment the issue asks for                        |
| `network.rs` `NetworkError::RetiredSquash` doc, its `Display` arm (`35 => "HYPOT"`, `36 => "HYPOTv2"`), and the `from_parts` / `new` docs | the #831 rejection path                                            |
| `creature.rs` `parse_squash_name` doc                                                                                                     | the #830 name-rejection path                                       |
| `creature_validate_packed.rs` `squash_name_for` doc and test doc                                                                          | the packed-validation path that reads retired codes as unknown     |
| `compact_remove_neuron.rs` module, `needs_constant_branch` and error docs                                                                 | the #830 rejection path: an unknown name takes the bias fold       |
| `simd.rs`, `simd_native.rs`, `simd/scalar.rs` helper docs                                                                                 | they say no squash calls the kept public kernels since the removal |

```mermaid
flowchart LR
    C["squash::RETIRED_SQUASH_CODES<br/>[35, 36]"] --> L["CompiledNetwork::from_parts<br/>Err(RetiredSquash) — #831"]
    C --> P["creature_validate_packed::squash_name_for<br/>UNKNOWN_SQUASH"]
    N["parse_squash_name<br/>HYPOT / HYPOTv2 unknown — #830"]
    F["From&lt;u8&gt;: 35, 36 → Identity<br/>(any unassigned code)"] -.->|"never reached at load"| L
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A `compile_fail` doctest naming `SquashType::Hypotenuse`, and one
  naming `SquashType::HypotenuseV2`, each sit beside a passing doctest of the
  same shape naming `SquashType::Mean`. Both `compile_fail` tests are seen red
  before the variants are deleted. — evidence: `neat-core/src/squash.rs`
  `SquashType` doctests; before the deletion
  `cargo test --doc -p neat-core squash::SquashType` failed both with "Test
  compiled successfully, but it's marked `compile_fail`", and at head all four
  pass — reviewer: partial — reason: the reviewer could only see the history,
  where a worker WIP checkpoint folded the test-first state into the deletion
  commit; the red run was observed in this run before any variant was deleted
- **met** — Written first and seen red: the packed-validation name for codes 35
  and 36 is the unknown name, not `IDENTITY`. — evidence:
  `neat-core/src/creature_validate_packed.rs::tests::the_retired_squash_codes_read_back_as_the_unknown_name`,
  which failed before the fix with `left: "HYPOT"`, `right: "UNKNOWN_SQUASH"`
  and passes at head — reviewer: partial — reason: same history limit as above;
  the red run was observed before `squash_name_for` changed
- **met** — The loader rejection from #831 still holds for codes 35 and 36. —
  evidence: `neat-core/tests/retired_squash_codes.rs` (unchanged, passing);
  `network.rs` reads `squash::RETIRED_SQUASH_CODES` — reviewer: met
- **met** — Every existing `MEAN`, `MINIMUM`, `MAXIMUM` and `IF` test passes
  with unchanged expected values. — evidence: `cargo test --workspace` 1634
  passed and 0 failed; no `MEAN`/`MINIMUM`/`MAXIMUM`/`IF` expected value changed
  — reviewer: met
- **met** — The PR summary lists every remaining mention of `Hypotenuse` or
  `HYPOT` under `neat-core/src` and why it stays (the retired-code comment and
  the rejection paths). — evidence: the table under Evidence — reviewer: missing
  — reason: the reviewer ran before this summary was written; it listed the same
  mentions, and the `simd*` doc lines it flagged were reworded in `495b90b`
- **partial** — `scripts/check-downstream-consumers.sh` passes,
  `cargo check -p neat-core --target wasm32-unknown-unknown` passes,
  `./quality.sh` exits 0, and the version takes a minor bump. — evidence: wasm32
  check and `./quality.sh` exit 0; `detect-breaking.sh` prints `true` —
  reviewer: partial — reason: the downstream gate fails on NEAT-AI-scorer and
  NEAT-AI-Backpropagation, which still name the variants on `Develop` (owner
  step under Evidence); the minor bump happens in CI's `version-increment` job,
  which has not run yet
- **unrequested** — `RETIRED_SQUASH_CODES` moved to `squash.rs` as `pub(crate)`,
  plus a copy in `neat-core/tests/common/retired_squash.rs` — reviewer:
  unrequested — reason: one owner for the retired codes, needed once
  `squash_name_for` reads them; the code sweeps must skip them by code now that
  the names say `IDENTITY`
- **unrequested** — `prune_rewrite::clamps_identically` lost its `non_negative`
  floor allowance, and its test changed to an Identity/Absolute refusal plus a
  Mean/Identity control — reviewer: unrequested — reason: the allowance existed
  only for the deleted `HYPOT → ABSOLUTE` rule ("delete any helper … this leaves
  without a caller")
- **unrequested** — `compact_zero_weight.rs` and `unsquash.rs` edits — reviewer:
  unrequested — reason: exhaustive matching forced them, though the issue's
  inventory did not list them
- **unrequested** — `neat-core/tests/range.rs` now sweeps `Mean` too (36 codes)
  — reviewer: unrequested — reason: the diff rewrote that count, and the old
  list already omitted `Mean`; the Standards reviewer flagged it

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer was given
`AGENTS.md` and `RELEASING.md` in its place.

- **violation** — Three-phase flow: the removal lands while two registered
  consumers still name the variants — evidence: `neat-core/src/squash.rs:138` —
  reason: required by #832, which orders the deletion and names this consumer
  migration as its owner step (see Evidence). The PR targets the milestone
  branch, not `Develop`.
- **violation** — False doc beside the edit: `Mean` keeps `/// Deprecated:` —
  evidence: `neat-core/src/squash.rs:140` — reason: required by #832
  ("`SquashType::Mean` stays"). #817 leaves MEAN's deprecation to #810, and the
  line is unchanged.
- **violation** — Docs left false: the sum-of-squares helpers said "Used by the
  Hypotenuse squash" — evidence: `neat-core/src/simd.rs:18` — reason: fixed in
  this diff (`495b90b`, also `neat-core/src/simd_native.rs` and
  `neat-core/src/simd/scalar.rs`)
- **violation** — Oracle rule 3: `ALL_SQUASH` claimed "35" with no derivation
  and omitted `Mean` — evidence: `neat-core/tests/range.rs:7` — reason: fixed in
  this diff (36, derived beside it, `Mean` added)
- **clean** — single owners checked: aggregate set (#446), per-variant data
  (#673), activation rule (#441) and its forward-pass copies, retired codes.
  Also checked: no new `unsafe` and no bounds check touched; the breaking signal
  and the `0.30.0` log entry; the #831 rejection kept; `Mean` keeps
  `MergeRule::Never`; the `compile_fail` pairs have same-shape companions;
  behaviour-named tests; history left alone. Every changed count guard still
  fails without its code.

## Test Plan

- Added:
  `neat-core/src/creature_validate_packed.rs::tests::the_retired_squash_codes_read_back_as_the_unknown_name`.
  It was red before the fix and is green at head.
- Changed: the `SquashType` doctests in `neat-core/src/squash.rs`. The #829
  `deny(deprecated)` pairs are replaced by `Mean` and `compile_fail` pairs. The
  `compile_fail` halves were red while the variants existed and are green at
  head.
- Removed:
  `neat-core/tests/creature/roundtrip.rs::retired_squash_variants_names_are_rejected`.
  Its input was the deleted variants. The #830 name rejection is still covered
  by `neat-core/tests/retired_squash_names.rs`, and the #831 code rejection by
  `neat-core/tests/retired_squash_codes.rs`.
- Edited expectations:
  - `neat-core/tests/aggregate_squash_set.rs`: four aggregates; the code sweep
    skips 35 and 36 by code; 36 scored, derived as 38 − 2.
  - `neat-core/tests/squash_profile_parity.rs`: the 35/36 oracle arms are gone;
    the sweep is 36 codes, derived.
  - `neat-core/tests/prune_cleanup.rs::a_fold_reproduces_the_forward_pass_for_every_squash`:
    skips by code, (38 − 2) × 7.
  - `neat-core/tests/compact_remove_neuron.rs`: four aggregates refused.
  - `neat-core/tests/range.rs`: 36 squashes, including `Mean`.
  - `neat-core/src/prune_rewrite.rs` tests: a four-row `TABLE`, four aggregates
    swept, and the clamp guard tested with a refusal and an accepted control.

  The only assertions removed are those whose input was a deleted variant; every
  `MEAN`/`MINIMUM`/`MAXIMUM`/`IF` value is unchanged.
- Results on the final head: `./quality.sh < /dev/null` passed.
  `cargo test --workspace` passed (1634) on `0e4f0c6`; the later commit's test
  target, `cargo test -p neat-core --test range`, passed (9). The wasm32
  `cargo check` passed. `scripts/check-downstream-consumers.sh` failed on 2 of 6
  consumers, as recorded above.
- Not run: the wasm64 nightly build and `scripts/check_wasm_arch_parity.ts`,
  which need built bundles; CI's `version-increment` and `version-gate` jobs.
