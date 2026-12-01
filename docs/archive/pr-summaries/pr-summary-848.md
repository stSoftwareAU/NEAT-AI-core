## Summary

Extends `merge_shared_signature_neurons`
(`neat-core/src/compact_signature_merge.rs`) with the point-wise relations from
#848. Each one holds only at `c = 0`, and each gives `B = α·A + β`:

- **Scale** at `k > 0`: RELU and LeakyReLU give `α = k`; SQRT gives `α = √k`.
- **ABSOLUTE** at any `k`: `α = |k|`.
- **Threshold** at `k > 0`: STEP and BIPOLAR give `α = 1`.
- **Mirror** at `k = −1`:
  - odd squashes give `α = −1`;
  - even squashes give `α = 1`;
  - LOGISTIC gives `α = −1`, `β = 1`.

STEP and BIPOLAR stay declined at `k < 0`, and the eleven other point-wise
squashes stay exact-twin only. Closes #848.

## Spec

### Intent and Rationale

- #811 asks whether the merge rules apply to other squashes, BIPOLAR for
  example. Each relation is an identity of the squash as `apply_squash` in
  `neat-core/src/squash.rs` defines it, so a merge that matches a row is exact
  up to f32 rounding.
- The relations are six new `Relation` variants in the pass's existing
  `RELATIONS` table. Folding, the decline rules and the self-guard are
  unchanged.

### Essential Design Decisions

- **`c = 0` tolerance:** `c = 0` holds when `|c| <= 1e-9 · max(|b_B|, |k·b_A|)`,
  the same relative tolerance as the weight ratio. An exact `c == 0.0` test
  would decline ordinary fixtures: with `b_A = 0.1`, `k = −3` and `b_B = −0.3`,
  `c` is about `−5.6e-17`. The issue says only "`c = 0`".
- **`k = −1` tolerance:** `k = −1` holds when `|k + 1| <= 1e-9`. The mirror then
  uses an exact `α = ∓1`, never the fitted `k`.
- **Near-misses:** a pair that matches only within tolerance still merges, and
  any output change is left to the existing self-guard. This is the same
  trade-off the ratio tolerance in #847 already makes.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@4392bb5dda1b,
  milestone/811-neat-core-signature-merge-signature-merge@bb4744220ac8 — since
  2026-11-30T20:08:39Z (issue opened) — 3 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #874 (the
  ISRU/BentIdentity f32 squaring fix) keeps ISRU odd, and #880 is the #847 pass
  this builds on.
- Owner direction on #811 ("check if the same rules apply to other squashes, for
  example BIPOLAR") agrees with the issue, so it replaces no part of it.
- The dedicated `spec-reviewer` and `standards-reviewer` agents failed with HTTP
  429 (`You've reached your Fable limit`). Both reviews were re-run as
  general-purpose agents on another model with the same brief and the same diff.

## Evidence

Backend-only Rust change; there is no UI.

```mermaid
flowchart LR
    F["fit_inward: k, c, c_is_zero"] --> T{"RELATIONS, first match"}
    T --> E["exact twin / IDENTITY / COMPLEMENT (#847)"]
    T --> N["scale / ABSOLUTE / threshold /<br/>odd, even, logistic mirror (#848)"]
    E --> A["apply_group: w_A + α·w_B, bias += β·w_B"]
    N --> A
    A --> G{"exact_behaviour_preserved"}
    G -- no --> R["input returned unchanged"]
    G -- yes --> M["merged creature"]
```

Mutation evidence. Each mutation was applied to
`neat-core/src/compact_signature_merge.rs`, run against
`neat-core/tests/compact_signature_merge.rs`, and reverted. The final `git diff`
of the source showed no mutation left.

| Mutation                                                                                          | Red test                                                                        |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Odd-mirror `α` flipped from `−1` to `+1`                                                          | `every_point_wise_relation_folds_with_its_derived_alpha_and_beta`               |
| SQRT uses `k` in place of `√k`                                                                    | `every_point_wise_relation_folds_with_its_derived_alpha_and_beta`               |
| Logistic-mirror `β` changed from `1` to `0`                                                       | `every_point_wise_relation_folds_with_its_derived_alpha_and_beta`               |
| Threshold accepts `k < 0`                                                                         | `step_and_bipolar_are_declined_at_a_negative_ratio_but_merge_at_a_positive_one` |
| `c_is_zero` dropped from Scale, Absolute, Threshold, EvenMirror or LogisticMirror (one at a time) | `every_relation_is_declined_when_the_offset_is_not_zero`                        |
| `k_is_minus_one` always true                                                                      | `every_mirror_is_declined_when_the_ratio_is_not_minus_one`                      |
| `c` tolerance loosened to `0.5·max(…)`                                                            | `every_relation_is_declined_when_the_offset_is_not_zero`                        |
| `Selu` added to Scale; `StdInverse` added to the odd mirror                                       | `squashes_with_no_scale_or_mirror_relation_stay_exact_twin_only`                |

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Every squash listed above has a matching-pair case. Each case
  asserts: one fewer neuron and the removed neuron's inward synapses gone;
  outputs within 1e-5 on 25 probe rows, with the expected values from the input
  creature through `compile_creature` + `activate`; the derived `α` and `β`,
  with the derivation written beside them — evidence:
  `neat-core/tests/compact_signature_merge.rs::every_point_wise_relation_folds_with_its_derived_alpha_and_beta`
  (19 rows in `MATCHING_ROWS`, literal α/β and a derivation per row) — reviewer:
  met — reason: the reviewer noted the ABSOLUTE derivation stated the wrong
  cause of `c`; it now gives the fitted `k = -2.9999999999999996` and
  `c = -5.6e-17`
- **met** — Each of these is returned unmodified: a STEP pair and a BIPOLAR pair
  at `k = −1`; a TANH pair at `k = −1` with `c ≠ 0`; a RELU pair at `k = −2`; a
  RELU6 pair at `k = 2` (RELU6 is still exact-twin only) — evidence:
  `neat-core/tests/compact_signature_merge.rs::step_and_bipolar_are_declined_at_a_negative_ratio_but_merge_at_a_positive_one`,
  `::an_odd_mirror_with_a_non_zero_offset_is_declined`,
  `::relu_at_a_negative_ratio_is_declined_but_merges_at_a_positive_one`,
  `::squashes_with_no_scale_or_mirror_relation_stay_exact_twin_only` (dead-end
  fixtures, so the self-guard cannot mask a missing decline) — reviewer: met
- **met** — A STEP pair at positive `k` whose merge moves a probe output past
  the guard's tolerance is returned unmodified by the self-guard — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_threshold_merge_that_flips_an_output_after_f32_rounding_is_refused`
  — reviewer: met
- **met** — Mutation evidence is recorded in the PR summary, each mutation
  reverted before commit: flipping the odd-mirror `α` sign turns the suite red;
  using `k` in place of `√k` for SQRT turns the suite red — evidence: the
  mutation table under Evidence — reviewer: missing — reason: the reviewer said
  this is a run-time fact it could not see in a diff; the mutations were run and
  reverted in this run, with the results above
- **met** — `cargo test --workspace` and `./quality.sh` pass — evidence:
  `./quality.sh < /dev/null` exited 0 on the final code, including
  `cargo test --workspace --lib --tests` and `--doc` — reviewer: missing —
  reason: the reviewer said this is a run-time fact it could not see in a diff;
  the gate was run here and passed
- **unrequested** — `c = 0` uses a relative `1e-9` tolerance and `k = −1` uses
  `|k + 1| <= 1e-9`, not exact equality — reviewer: unrequested — reason: exact
  `c == 0.0` declines the ordinary ABSOLUTE row (`k = −3`, `b_A = 0.1`,
  `b_B = −0.3`, where `c` rounds to about `−5.6e-17`); the tolerance matches the
  existing ratio test
- **unrequested** — The README "Signature merge" section and the module doc
  table describe the new relations — reviewer: unrequested — reason: the change
  makes the old "Three relations apply" text false, so it had to be updated
- **unrequested** — The existing RELU-at-`k = 2` decline test was rewritten as a
  RELU6 decline — reviewer: unrequested — reason: #848 makes RELU scale, so the
  old expectation is untrue
- **unrequested** — A per-row `eprintln!` in the table-driven tests — reviewer:
  unrequested — reason: names the failing squash, which the shared assertion
  helpers do not

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer read `AGENTS.md`
instead.

- **violation** — the `c = 0` gate was tested only for the odd mirror; dropping
  it from Scale, Absolute, Threshold, EvenMirror or LogisticMirror left the
  suite green — evidence: `neat-core/src/compact_signature_merge.rs:188` —
  reason: fixed in this diff by
  `every_relation_is_declined_when_the_offset_is_not_zero` (every row at
  `d = 0.3` and `d = 1e-6`, with a `c = 0` control)
- **violation** — `k_is_minus_one` was untested, since every mirror fixture used
  exactly `k = −1` — evidence: `neat-core/src/compact_signature_merge.rs:169` —
  reason: fixed in this diff by
  `every_mirror_is_declined_when_the_ratio_is_not_minus_one` (`k = −2` and
  `k = −1.001`)
- **violation** — the `c` tolerance was held only from below; loosening it to
  `0.5·max(…)` survived — evidence:
  `neat-core/src/compact_signature_merge.rs:486` — reason: fixed in this diff,
  as the `d = 1e-6` offset now declines
- **violation** — only RELU6 of the eleven exact-twin-only squashes was tested —
  evidence: `neat-core/tests/compact_signature_merge.rs:655` — reason: fixed in
  this diff by `squashes_with_no_scale_or_mirror_relation_stay_exact_twin_only`
  (all eleven, at `k = 2` and `k = −1`, with a twins control)
- **clean** — Checked and found compliant: TDD (tests written red-first; the new
  rows and controls failed before the implementation); "what, not how" test
  names; oracle rule 1 (expected outputs come from the input creature through
  `compile_creature` + `activate`, never from the pass); oracle rule 3 (literal
  α/β with derivations); self-guard masking (declines use dead-end fixtures,
  each paired with a merging control); the maths against `apply_squash` and the
  `squash_profile` range clamps; Australian English; no public-API, unsafe, SIMD
  or wasm change; README and module docs match the code. Optional notes taken:
  the tolerance wording for `k = −1` was corrected, and the threshold self-guard
  test now says why its control proves the refusal is the guard's.

## Test Plan

All tests are in `neat-core/tests/compact_signature_merge.rs`. They are listed
by what they check.

**Merges with the right α and β**

- `every_point_wise_relation_folds_with_its_derived_alpha_and_beta`: one row per
  listed squash.

**Declines**

- `step_and_bipolar_are_declined_at_a_negative_ratio_but_merge_at_a_positive_one`
- `an_odd_mirror_with_a_non_zero_offset_is_declined`
- `relu_at_a_negative_ratio_is_declined_but_merges_at_a_positive_one`
- `squashes_with_no_scale_or_mirror_relation_stay_exact_twin_only`
- `every_relation_is_declined_when_the_offset_is_not_zero`
- `every_mirror_is_declined_when_the_ratio_is_not_minus_one`

**Self-guard**

- `a_threshold_merge_that_flips_an_output_after_f32_rounding_is_refused`, with a
  merging control at `w_B = 0.25`.

**Existing test changed:**
`relu_pair_with_no_affine_relation_is_declined_but_relu_twins_merge` is now
`relu6_pair_with_no_affine_relation_is_declined_but_relu_twins_merge`.

- **Changed:** its first assertion, "a RELU pair at `k = 2`, `c = 0` is
  declined", is made untrue by the issue ("RELU and LeakyReLU: `B = k·A`"). It
  now asserts the same decline for `ReLU6`, the squash the issue names as still
  exact-twin only.
- **Kept:** the RELU twins merge and probe-parity assertions, unchanged.
- **Still covered:** a RELU pair at `k = 2` is now expected to merge, through
  the RELU row of
  `every_point_wise_relation_folds_with_its_derived_alpha_and_beta` and the
  control in
  `relu_at_a_negative_ratio_is_declined_but_merges_at_a_positive_one`.

**Results on the final code**

- `cargo test -p neat-core --test compact_signature_merge`: 29 passed, 0 failed.
- `./quality.sh < /dev/null`: exit 0, "All quality checks passed!". This covers
  fmt, clippy, `cargo test --workspace` (lib, tests and doc) and the bats gates.

**Not checked:**

- The wasm32 and wasm64 builds. This change touches no wasm-gated code: the new
  items are private to one native module with no `cfg`.
