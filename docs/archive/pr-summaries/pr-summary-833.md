# HYPOT removal 5: remove the sum-of-squares kernels (Issue #833)

## Summary

Deletes the eight public sum-of-squares kernels. In `neat_core::simd` they are
`weighted_sum_of_squares_simd`, `weighted_sum_of_squares_simd_unchecked`,
`weighted_sum_of_squares_v2_simd` and
`weighted_sum_of_squares_v2_simd_unchecked`, on both the wasm and native halves.
In `neat_core::simd::scalar` they are `weighted_sum_of_squares`,
`weighted_sum_of_squares_v2`, `tail_sum_of_squares` and
`tail_sum_of_squares_v2`. The private x86 `_fma` and aarch64 `_neon` forms go
too, along with their tests, the `of_squares` bench, the example entries and the
doc mentions. These kernels served only the `HYPOT`/`HYPOTv2` squashes that #832
removed. The commit carries the breaking signal (`feat(simd)!:` plus a
`BREAKING CHANGE:` footer), `RELEASING.md` gains a `0.31.0` log entry, and
`[workspace.package].version` moves from `0.29.0` to `0.31.0`, with both
lockfiles re-locked.

`scripts/check-downstream-consumers.sh` still fails, for NEAT-AI-scorer and
NEAT-AI-Backpropagation. The failure comes from #832's removal of
`SquashType::Hypotenuse`/`HypotenuseV2`, not from this change, but the criterion
is not met. Part of #833.

## Spec

### Intent and Rationale

- After #832 nothing called these kernels, so they were dead public API. A
  removal with no consumer goes straight to phase 3 with a log entry, as
  `RELEASING.md` says: "A removal with **no** consumer at all (a dead module)
  still ends at phase 3 and still needs a log entry".
- The `compile_fail` doctest sits next to a passing doctest of the same shape.
  So the refusal must come from the missing path, not from a broken fixture.
  This is the same pattern as the `CompiledNetwork` doctest pair from #625.

### Essential Design Decisions

- The private wasm helper `gather4_products` and the `f32x4_mul` import are
  deleted with the kernels. Only the two sum-of-squares wasm kernels called
  them, and with no caller left the wasm build would fail on dead code under
  `-D warnings`.
- The version is `0.31.0`, not `0.30.0`. #832's log entry already takes `0.30.0`
  on this milestone, and `RELEASING.md` says sibling removals take successive
  minors. #832 never applied its bump, so the milestone base still read
  `0.29.0`. This PR bumps `[workspace.package].version` to `0.31.0` itself, in
  the same way #831 committed its own bump to `0.29.0` (`16c6a9b`). CI cannot do
  it here: `version-increment` compares against `Develop` (`0.27.7`), and
  `0.29.0` already satisfies a breaking bump against that, so CI would skip it.
  `scripts/lockfile-freshness.sh --update` re-locked `Cargo.lock` and
  `wasm-bench/Cargo.lock`, and
  `scripts/check-version-bump.sh 0.29.0 0.31.0 true` prints `OK`.
- No deprecation phase: the issue says none is needed, and the consumer search
  below backs that up.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@4392bb5dda1b,
  milestone/817-neat-core-hypot-removal-neat-core@8582f3bdfa6b — since
  2026-11-30T06:22:47Z (issue opened) — 9 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **actionable**. The only
  overlapping commit touching the SIMD files is #877 (#832, `3e89bfed7ada`). It
  reworded the kernels' docs to "Kept as public API; no squash in this crate
  calls it", which is the premise of this issue. The Develop commits #855, #824
  and #840 touch other entries in `RELEASING.md` and `quality.sh`. The worker
  check was incomplete for five paths named without a directory, so I checked
  them myself with
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=<branch>&since=2026-11-30T06:22:47Z&path=<path>"`
  on both branches:
  - `neat-core/src/simd.rs`: #877 only.
  - `neat-core/tests/simd_chunk_walk_scaffold.rs`, `simd_public_bounds.rs`,
    `simd_scalar_layer.rs` and `simd_weighted_sums.rs`: no commits.
- No in-crate caller remained before deletion. `grep -rn sum_of_squares` over
  `neat-core/src` at `8582f3b` found only the kernels themselves, their
  re-exports, their own unit tests and their docs. The other hits were the four
  named test files, `benches/hot_paths.rs` and the example, and this PR deletes
  each of those uses.
- On 1 December 2026, `gh search code sum_of_squares --repo stSoftwareAU/<repo>`
  returned **no results** for any of the six repositories in
  `scripts/downstream-consumers.txt`: NEAT-AI-scorer, NEAT-AI-Backpropagation,
  NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck. A control
  search for `weighted_sum_simd` across the `stSoftwareAU` org did return hits,
  so the search itself works.
- The downstream gate breaks NEAT-AI-scorer and NEAT-AI-Backpropagation on
  `SquashType::Hypotenuse`/`HypotenuseV2`, which #832 (now closed) removed.
  Neither repository has an open issue tracking that migration: a REST issue
  search for `Hypotenuse OR HYPOT OR HYPOTv2` in each returned nothing.

## Evidence

Backend/library change only: no UI files are touched.

```mermaid
flowchart LR
    W["simd.rs (wasm)"] --> G["gather4"] --> F["fold — per kernel"] --> R["reduce4"] --> T["scalar::tail_sum"]
    K1["weighted_sum_simd"] --> W
    K2["weighted_sum_no_bias_simd"] --> W
    X["weighted_sum_of_squares{,_v2}_simd<br/>gather4_products<br/>scalar::*_sum_of_squares*"]:::gone
    classDef gone stroke-dasharray: 5 5
```

- **TDD red:** the executor added the doctest pair first, before deleting any
  kernel, and observed this output (quoted from its report):
  `test neat-core/src/simd.rs - simd (line 37) - compile fail ... FAILED` with
  `Test compiled successfully, but it's marked compile_fail.`
- **Green:** after the deletion, on the final head, I ran
  `cargo test -p neat-core --doc simd`. It printed
  `neat-core/src/simd.rs - simd (line 30) ... ok` and
  `neat-core/src/simd.rs - simd (line 35) - compile fail ... ok`.
- **wasm32:** rustup is not installed, so a scratch sysroot was built from the
  official `rust-std-1.99.1-wasm32-unknown-unknown` tarball, with its sha256
  verified. Then
  `RUSTFLAGS="--sysroot … -D warnings" cargo check -p neat-core --target wasm32-unknown-unknown`
  finished with no warnings, re-run on the bumped `0.31.0` tree. The scratch
  directory was deleted afterwards.
- **Version:** `Cargo.toml` goes from `0.29.0` (the milestone base) to `0.31.0`,
  and `scripts/check-version-bump.sh 0.29.0 0.31.0 true` prints
  `OK (0.29.0 -> 0.31.0, breaking=true)`.
- **Quality gate on the bumped tree:** `./quality.sh < /dev/null` exited 0, with
  1630 passed and 0 failed.
- **Breaking signal:**
  `scripts/detect-breaking.sh origin/milestone/817-neat-core-hypot-removal-neat-core..HEAD`
  prints `true`.
- **Downstream gate:** `scripts/check-downstream-consumers.sh` (clone mode),
  re-run on the bumped tree, exits 1. Results per consumer:
  - NEAT-AI-scorer and NEAT-AI-Backpropagation fail, every error being
    `error[E0599]: no variant … named Hypotenuse/HypotenuseV2 found for enum SquashType`.
  - NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck compile.
  - No error mentions a sum-of-squares kernel.

## Test Plan

- **Added:** the doctest pair in the `neat-core/src/simd.rs` module docs. The
  `compile_fail,E0425` doctest names `weighted_sum_of_squares_simd`, and its
  passing companion names `weighted_sum_no_bias_simd`. It was red before the
  deletion and green after it.
- **Deleted with the removed functionality.** These tests covered only the
  deleted kernels. The kernels and all their callers are gone, so no replacement
  test is needed:
  - `neat-core/tests/simd_weighted_sums.rs`:
    `test_weighted_sum_of_squares_{empty,basic,simd_path}` and
    `test_weighted_sum_of_squares_v2_{basic,simd_path}`, plus the helpers
    `ref_sum_of_squares{,_v2}`.
  - `neat-core/tests/simd_scalar_layer.rs`:
    `tail_sum_of_squares{,_v2}_continues_the_reference_accumulation_bit_for_bit`.
  - `neat-core/src/simd_native.rs`: the unit tests
    `weighted_sum_of_squares{,_v2}_simd_matches_scalar`.
  - `neat-core/benches/hot_paths.rs`: the `of_squares` bench.
  - `neat-core/examples/bench_single_record_weighted_sums.rs`: the two
    sum-of-squares entries.
- **Trimmed.** These shared tests lost only their sum-of-squares assertions.
  Every other kernel's assertion and expected value is unchanged:
  - `neat-core/tests/simd_chunk_walk_scaffold.rs`:
    `every_kernel_matches_its_reference_from_any_offset` and
    `an_empty_or_reversed_span_is_the_kernel_seed` still check
    `weighted_sum_simd` and `weighted_sum_no_bias_simd`.
  - `neat-core/tests/simd_public_bounds.rs`: the `SAFE_KERNELS` table drops two
    rows and keeps four.
    `safe_entry_points_match_their_unchecked_twins_on_valid_spans` still
    compares `weighted_sum_simd`, `weighted_sum_no_bias_simd`,
    `weighted_sum_simd_4records` and `weighted_sum_simd_8records`.
  - `neat-core/tests/simd_scalar_layer.rs`: five tests (reversed range, small
    counts, empty tail, documented formulas and public kernels on a reversed
    range) keep their `weighted_sum`, `weighted_sum_no_bias` and `tail_sum`
    assertions.
  - `neat-core/tests/simd_weighted_sums.rs`:
    `simd_and_scalar_agree_across_counts` and
    `simd_and_scalar_agree_with_offset` keep their `weighted_sum_simd` /
    `weighted_sum_no_bias_simd` assertions.
- **Results:**
  - `./quality.sh < /dev/null` exited 0 on the bumped `0.31.0` tree, with 1630
    passed and 0 failed.
  - `cargo test -p neat-core --doc simd` passes on the final head, after the
    comment-only fix commit.
  - The wasm32 check passed on the bumped tree.
  - `scripts/check-downstream-consumers.sh` exited 1, for the #832 reason above.

Not done or not checked:

- the wasm64 nightly build;
- `scripts/check_wasm_arch_parity.ts`;
- the CI `version-gate` job (`check-version-bump.sh` was run locally);
- the migration of the two downstream consumers.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A compile_fail doctest naming
  neat_core::simd::weighted_sum_of_squares_simd sits beside a passing doctest of
  the same shape naming a kernel that stays ( weighted_sum_no_bias_simd ). The
  compile_fail test is seen red before the kernel is deleted. — evidence:
  `neat-core/src/simd.rs module docs (' Removed kernels'): a passing doctest binding neat_core::simd::weighted_sum_no_bias_simd and a compile_fail,E0425 doctest binding neat_core::simd::weighted_sum_of_squares_simd ; the red run before deletion ('Test compiled successfully, but it's marked compile_fail`
  — reviewer: met
- **met** — The PR summary records that no in-crate caller remained before
  deletion, and the result of a gh code search for sum_of_squares across the
  repositories in scripts/downstream-consumers.txt . — evidence:
  `docs/archive/pr-summaries/pr-summary-833.md ' Undiscoverable Facts': grep at 8582f3b found no in-crate caller; gh search code sum_of_squares found nothing in any of the six registered consumers, with a control search showing the search works`
  — reviewer: met
- **met** — Every remaining SIMD test passes with unchanged expected values. —
  evidence:
  `neat-core/tests/simd_chunk_walk_scaffold.rs, simd_public_bounds.rs, simd_scalar_layer.rs, simd_weighted_sums.rs: compared with 8582f3b, the only added lines are import and doc-comment lines, and no surviving expected value changes; ./quality.sh exited 0 with 1630 passed and 0 failed`
  — reviewer: met
- **partial** — scripts/check-downstream-consumers.sh passes, cargo check -p
  neat-core --target wasm32-unknown-unknown passes, ./quality.sh exits 0, and
  the version takes a minor bump. — evidence:
  `Cargo.toml:14 version 0.31.0 (base 0.29.0); the wasm32 check and ./quality.sh exit 0 are recorded under Evidence in docs/archive/pr-summaries/pr-summary-833.md`
  — reviewer: partial — reason: scripts/check-downstream-consumers.sh exits 1:
  NEAT-AI-scorer (rust_scorer/src/cohort.rs:204) and NEAT-AI-Backpropagation
  still name SquashType::Hypotenuse/HypotenuseV2, which #832 removed, and fixing
  that needs changes in those repositories
- **unrequested** — neat-core/benches/BASELINE.md drops Hypotenuse/HypotenuseV2
  from the aggregate-squash list — reviewer: unrequested — reason: a leftover
  HYPOT mention cleaned up next to the kernel removal; no criterion asks for it
- **unrequested** — neat-core/benches/README.md drops 'squares' from the
  weighted_sum_simd bench row — reviewer: unrequested — reason: keeps the bench
  docs in step with the deleted of_squares bench; no criterion asks for it
- **unrequested** — private wasm helper gather4_products and its f32x4_mul
  import deleted — reviewer: unrequested — reason: only the deleted kernels
  called them, and leaving them in would fail the wasm build on dead code
- **unrequested** — Cargo.lock and wasm-bench/Cargo.lock re-locked — reviewer:
  unrequested — reason: a mechanical result of the version bump, needed by the
  lockfile-freshness gate
- **unrequested** — AGENTS.md Issue #448 prose on folds and the dual accumulator
  rewritten for the two remaining kernels — reviewer: unrequested — reason: the
  old text named the deleted folds and counts, which the removal made false

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — stale doc comment still said 'Unifying the four folds would
  need a mode flag' after two of the four folds were deleted — evidence:
  `neat-core/src/simd.rs:74` — reason: fixed in this diff
- **clean** — There is no CODING-STANDARDS.md, so I checked against AGENTS.md
  and RELEASING.md and found these compliant: the breaking-change signal (
  feat(simd)! plus a BREAKING CHANGE footer and a RELEASING.md 0.31.0 log
  entry); TDD, where the compile_fail doctest has a compiling companion; 'what'
  tests and ora
