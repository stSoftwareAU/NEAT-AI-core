# PR Summary — Issue #980

## Summary

`cleanup_creature` could return `Ok` with an infinite synapse weight. A
surplus-constant merge, or a duplicate-row merge, onto a summing target added
two weights with no finiteness check. `merge_weights` in
`neat-core/src/prune_cleanup.rs` owns all of cleanup's edge-merge arithmetic. It
now returns `CleanupError::NonFiniteWeight` naming the merged edge whenever the
merged weight is not finite. Closes #980.

## Spec

### Intent and Rationale

- The guard goes in `merge_weights` because all three merge callers go through
  it: `insert_edge` (surplus-constant repoint), `coalesce_synapses` (duplicate
  rows) and `plan_edge` (identity splice). One check covers every summing merge,
  so no caller needs its own copy.

### Essential Design Decisions

- The refusal is the existing `CleanupError::NonFiniteWeight`, the same variant
  the load-time check and the rescale paths already return. No public type or
  signature changes, so no downstream consumer has to migrate.
- `plan_edge` already turns any `merge_weights` error into `None`, so an
  overflowing splice is declined and the neuron is kept. The new check does not
  change that path's outcome.
- `MinWeight` and `MaxWeight` pick one of two finite inputs, so they cannot
  overflow. The check runs for every rule anyway, which is cheaper than arguing
  per rule.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f0f94cece325 — since
  2026-12-15T06:19:05Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The fetch of the issue body through `gh` hit the GraphQL rate limit during
  this run. The issue text came from the run prompt instead.

## Evidence

Backend-only change; no UI files are touched.

- `neat-core/tests/prune_cleanup.rs::a_surplus_constant_merge_whose_summed_weight_overflows_is_refused`
  uses the issue's reproduction: four bias-1 constants, `c-1` and `c-4` feeding
  `IDENTITY` `h-1` at `f64::MAX / 1.5`. It asserts
  `NonFiniteWeight { from_uuid: "c-1", to_uuid: "h-1", weight: inf }`. Its
  control uses the same shape at weight 0.5, and that cleans to a single
  `c-1 → h-1` edge of summed weight 1.0, which shows the fixture reaches the
  merge.
- `neat-core/tests/prune_cleanup.rs::a_duplicate_row_merge_whose_summed_weight_overflows_is_refused`
  covers the other summing caller: two `input-0 → h-1` rows at `f64::MAX / 1.5`.
  It asserts the `input-0 → h-1` refusal, and a control at 0.5 sums to 1.0.

## Reproduction

- **symptom** — `cleanup_creature` returned `Ok`, and the cleaned creature held
  `c-1 → h-1` with weight `inf`
- **status** — `verified` — both new tests failed against the unfixed
  `merge_weights`, returning `Ok` with an `inf` weight
  (`merged_constants:
  ["c-4"]` for the surplus case). Both pass after the fix.
- **regression test** —
  `neat-core/tests/prune_cleanup.rs::a_surplus_constant_merge_whose_summed_weight_overflows_is_refused`

## Test Plan

- Added the two tests above to `neat-core/tests/prune_cleanup.rs`. No existing
  test was edited or removed.
- `cargo test -p neat-core --test prune_cleanup`: 65 passed, 0 failed.
- `cargo clippy -p neat-core --all-targets -- -D warnings`: clean.
- `./quality.sh < /dev/null` on the head commit: exit 0 ("All quality checks
  passed!").
- Not checked: the wasm32/wasm64 builds. No wasm-only code changed.
