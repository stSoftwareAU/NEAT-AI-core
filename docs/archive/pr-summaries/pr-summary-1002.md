## Summary

`merge_ingestion_row` in `neat-core/src/compact_duplicate_synapses.rs` is the
merge closure for both `merge_duplicate_synapses` and `repair_inward_synapses`.
It now refuses a merged weight that is not finite, returning
`CleanupError::NonFiniteWeight { from_uuid, to_uuid, weight }`. Before this
change, two finite duplicate rows whose sum went past `f64::MAX` were written as
one row of weight `inf`, and the call returned `Ok`. The module doc, both
functions' `# Errors` sections and the `mergeDuplicates` entry in
`docs/research/compaction-native-api.md` now describe the refusal. Closes #1002.

## Spec

### Intent and Rationale

- Issue #980 made canonical cleanup's `merge_weights` refuse an overflowing sum.
  The ingestion pre-pass has its own closure and never calls `merge_weights`, so
  that fix did not reach it. This change applies the same check, with the same
  error variant, inside that closure.

### Essential Design Decisions

- The issue offered two options: refuse the overflow, or document a pass-through
  for parity with the TypeScript `mergeDuplicateSynapses`. This change refuses
  it, and the module doc records this as the one departure from the TypeScript
  port.
- A cancelling sum (exactly `0.0`) is still accepted here. Ingestion
  deliberately differs from canonical cleanup on this point, and
  `neat-core/tests/compact_no_zero_manufacture.rs` pins it.
- The JSON modes `mergeDuplicates` and `repairInward` keep their existing
  mapping: any `CleanupError` other than a frozen-topology one answers
  `CLEANUP_REFUSED`. `squash_trial` wraps the error as
  `SquashTrialError::Repair`, as it already did for every repair refusal.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@a29943b21069 — since
  2026-12-15T23:23:52Z (issue opened). The worker's check was unverified. I
  listed the commits with
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-15T23:23:52Z&path=…"`.
  No commit has touched `neat-core/src/compact_duplicate_synapses.rs` since that
  date, and the repository has no `INTENT.md`. Classification: **actionable**.

## Evidence

Backend only; no UI surface. The tests listed in the Test Plan show the fix
working.

## Test Plan

- New file `neat-core/tests/duplicate_row_merge_overflow.rs` with three tests.
  Each uses two `input-0 -> h-1` rows into an `IDENTITY` target, and each has a
  small-weight control that must sum normally:
  - `merge_duplicate_synapses_refuses_an_overflowing_sum`: two rows of
    `f64::MAX / 1.5` give `NonFiniteWeight` with endpoints `input-0` → `h-1` and
    weight `inf`. Control: `0.5 + 0.5` gives `merged == 1` and a weight of
    exactly `1.0`.
  - `repair_inward_synapses_refuses_an_overflowing_negative_sum`: two rows of
    `-f64::MAX / 1.5` give the same refusal with weight `-inf`. Control:
    `-0.5 + -0.5` gives `-1.0`.
  - `merge_duplicates_json_mode_answers_cleanup_refused_on_overflow`: through
    `compact_creature_json` with mode `mergeDuplicates`, the overflow answers
    `ok: false` with reason `CLEANUP_REFUSED` and `malformed: false`. The
    message names `Non-finite weight`, `input-0` and `h-1`. Control: `ok: true`
    with `merged: 1`.
- Red run: against the unfixed code, all three tests failed on their overflow
  half (`0 passed; 3 failed`). The Rust tests got `Ok` with weights `inf` and
  `-inf`, and the JSON test got `ok: true`. All three pass after the fix.
- No existing test was edited. I re-ran the existing suites that reach the
  changed closure, and all passed:
  - `compact_duplicate_synapses`: 7 passed.
  - `compact_duplicate_synapses_indexed`: 2 passed.
  - `compact_no_zero_manufacture`: 4 passed.
  - `frozen_rust_narrow_ops`: 8 passed.
  - `squash_trial`: 24 passed.
- `cargo clippy -p neat-core --all-targets -- -D warnings`: clean.
- `./quality.sh < /dev/null`: exit 0 ("All quality checks passed!") on the head
  after the merge of Develop@a29943b. The run included
  `duplicate_row_merge_overflow`.

Not done or not checked: the NEAT-AI TypeScript `mergeDuplicateSynapses` still
writes the overflowing sum. That code is in another repository and this issue
does not ask for it to change. No other risk remains.
