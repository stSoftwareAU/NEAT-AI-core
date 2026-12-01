# PR Summary — Issue #843

## Summary

The native/WASM pruning parity gate claimed that its float tolerance
(`FLOAT_TOLERANCE = 1e-9`, relative) absorbs a last-ulp difference between two
libm implementations. That claim appeared in the header of
`scripts/check_wasm_prune_parity.ts`, in the `FLOAT_TOLERANCE` doc comment and
in the README's pruning parity paragraph. It is false for the values the
pruning rewrite folds. Those are `f32` squash results widened to `f64`
(`f64::from(zero_inward_activation(squash, bias))`,
`neat-core/src/prune_cleanup.rs:1252`), and one `f32` ulp of such a value is
about 6e-8 to 1.2e-7, far above 1e-9.

This PR corrects the text in all three places. It now says the tolerance
absorbs `f64`-level rounding only, and that a one-ulp `f32` libm difference in a
folded squash value turns the gate red. A new comparator test pins that
behaviour. The tolerance itself is unchanged. Closes #843.

## Spec

### Intent and Rationale

- The issue offered two fixes: widen the tolerance to cover one `f32` ulp, or
  correct the text. This PR corrects the text, as #840 already did for the
  compaction sibling, `scripts/check_wasm_compact_parity.ts`. That gate imports
  this tolerance, and its header already says a one-ulp `f32` difference is not
  absorbed.
- Widening the tolerance would have loosened both gates and made the
  compaction header false. Keeping it means every float drift between the two
  bundles still fails loudly.

### Essential Design Decisions

- `FLOAT_TOLERANCE` and `numbersAgree` are unchanged, so the gate's verdict on
  every input is the same as before.
- The new test uses one recorded folded value and the bare `f32` squash it
  folds: `1.1973752975463867` (above 1, the relative branch) and
  `Math.fround(LOGISTIC(0.4))` (below 1, the absolute floor). Before the
  comparison, it asserts that each value is an exact `f32`.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@3fd7a2c92640 — since
  2026-11-30T11:42:40Z (issue opened) — 3 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **actionable**.
  - #868 (Issue #826) and #855 (Issue #810) change `prune_cleanup.rs`, but the
    fold still widens an `f32` squash result (`prune_cleanup.rs:1252`).
  - #840 (Issue #779) corrected only the compaction header and left the prune
    header's claim in place.
  - The workflow file the record could not check is
    `.github/workflows/wasm-bundle.yml`. Its "Check native / WASM pruning
    parity" step (line 210) runs this script against both bundles.
- The issue named `0.6744425058364868` (`constant_moves_into_prefix`) as a
  second folded value. In the golden record it is the unchanged request weight
  on `c-1 → output-0`, and it is not an `f32` (`Math.fround` gives
  `0.6744425296783447`). The test therefore does not use it. The only `f32`
  fold among the two cases is `1.1973752975463867` (`h-1 → output-0` in
  `edge_target_becomes_constant`).

## Evidence

This changes documentation and adds one test; it touches no UI files. The test
below shows that the corrected text matches the comparator's behaviour.

## Test Plan

- Added `tests/wasm_prune_parity_test.ts` "the comparator does not absorb a
  one-ulp f32 difference in a folded squash value". For each value it checks
  that the value is an `f32`, moves it up by one `f32` ulp through a bit
  increment, and asserts that `compareAnswer` reports exactly one difference.
  This pins existing behaviour, so it also passes on the base branch: the
  comparator did not change, and the fault was in the text.
- Renamed "the comparator allows a last-ulp float difference and nothing wider"
  to "… a last-ulp f64 difference …", with the body unchanged. All of its
  assertions remain. The old title was ambiguous now that an `f32` ulp is
  documented as a failure.
- `deno test --allow-read tests/wasm_prune_parity_test.ts tests/wasm_compact_parity_test.ts`
  passed (38 tests) on the final head.
- `deno fmt --check` and `deno lint` on the two `.ts` files passed.
- `./quality.sh < /dev/null` passed (`✅ All quality checks passed!`).

Not checked: the published-bundle run of `check_wasm_prune_parity.ts`, which
only runs in `wasm-bundle.yml` on push to `Develop`. No code it executes changed.
