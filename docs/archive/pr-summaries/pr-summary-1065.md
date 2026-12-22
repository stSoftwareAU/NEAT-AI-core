## Summary

This follow-up to #1071 removes the remaining memetic-only costs from
`compact_creature_json`, so `exactZero` and `variants` on a fleet-sized creature
carrying memetic history now run within 1.5x of the same creature without it.
This is true for both the default echo and `omitNoOpCreature: true`. Response
bytes and refusals are unchanged.

There were three costs, found by timing each stage in a scratch copy:

- **Borrowed history was scanned twice.** Each opaque memetic value (in practice
  the ancestry snapshots) was captured as a `RawValue` and then re-scanned by
  the `CheckedValue` serde visitor, which costs about 27 ms on 17.6 MB.
  `plainly_valid` now proves the common case with one byte scan: no escapes,
  nesting below the limit, and every number below `10^300`. Only otherwise does
  it fall back to `CheckedValue`, so every original refusal and message is kept.
- **The echo built a value tree for the record.** `response_value` built a
  `serde_json::Value` tree for about 80,000 memetic weight rows, serialised it,
  then dropped it. It now lends the record out while the structure becomes a
  value, then writes the record straight from its typed fields, at its sorted
  key position.
- **serde_json re-parsed its own output.** `to_raw_value` re-parses its whole
  output (`RawValue::from_owned` → `ignore_raw_value`), which costs about 35 ms
  on the 31 MB echo. The echo now wraps `serde_json::to_string` output with
  `RawValue::from_string_unchecked`, with a written `// SAFETY:` note.

The new bundle is published only when this merges, so that criterion stays open.

Part of #1065.

## Spec

### Intent and Rationale

- #1071 left `exactZero` at 1.775x (default echo) and 1.54x (omitted), and
  `variants` at 1.555x (default echo), measured on this host before the change.
  A timer on each stage put the memetic-only excess in parsing (about +60 ms)
  and in the echo (about +64 ms); the rules themselves added only about +10 ms.
- A byte scan that falls back to the existing validator keeps `CheckedValue` as
  the one owner of the refusal rules. The scan never refuses anything; it only
  proves that `CheckedValue` would accept.

### Essential Design Decisions

- `plainly_valid` errs towards rejection, so the exact validator decides:
  - any backslash goes to `CheckedValue`;
  - nesting of `HISTORY_DEPTH - 1` (124) or more goes to `CheckedValue`, which
    accepts 124;
  - so does any number whose whole digits plus positive exponent exceed 300.
    Underflow parses as 0 and is never refused. serde already rejected control
    characters and syntax errors when it captured the `RawValue`.
- The memetic record is written from its typed fields only when its typed
  `extra` map is empty, which is always the case on the JSON path. Otherwise it
  keeps the old value-tree merge, so key order and duplicate handling stay
  identical.
- `response_value` and `CompactResponse::from_report` now take `&mut` so the
  record can be lent out without a clone. The record is restored before any
  error is returned. No public API changed.

### Undiscoverable Facts

- Worker record:
  `Intent revalidation: unverified — reviewed Develop@20c82ab613aa — since 2026-12-21T03:56:40Z (issue opened)`.
  **Classification: partially superseded.**
  - #1071 (`a35c0ec`, merged 2026-12-22) delivered "What needs to be done" items
    1–3. It added the opt-in `omitNoOpCreature`, the benchmark
    `neat-core/benches/compact_memetic.rs` and the allocation tests.
  - `wasm-bundle-a35c0ec…` and `wasm-bundle-20c82ab…` are published.
  - The only commit since then, `20c82ab` (#1059, Deno pin), touches none of the
    compaction files.
  - The worker's check was unverified; I checked `Develop` history through
    `git log origin/Develop` after a fetch. `INTENT.md` does not exist here.
- `RawValue::from_string_unchecked` exists in the locked serde_json 1.0.157. Its
  documented contract is exactly "output of serde_json's own serializer", and
  debug builds re-parse the string through a `debug_assert!`, so the test suite
  checks the contract.

## Evidence

Backend/library change, so no UI evidence. Benchmark:
`cargo bench -p neat-core --bench compact_memetic < /dev/null` on head
`f36b0a9`. The fixture has 13,284 neurons, 79,280 synapses, a weight row per
synapse and 3 ancestry snapshots. Figures are median paired ratios over seven
alternating pairs. They are **indicative only**: taken on the shared, parallel
host running this worker on 22 December 2026, single-host, never a test
threshold.

| Mode      | Response      | Before (Develop `20c82ab`) | After (`f36b0a9`) |
| --------- | ------------- | -------------------------: | ----------------: |
| exactZero | default echo  |                     1.775x |        **1.398x** |
| exactZero | omitted no-op |                     1.540x |        **1.414x** |
| variants  | default echo  |                     1.555x |        **1.261x** |
| variants  | omitted no-op |                     1.298x |        **1.243x** |

The benchmark's allocation counter gives deterministic evidence of the removed
value tree. For the memetic default echo:

- `exactZero` dropped from 3,882,924 allocations and 527,540,242 bytes to
  3,407,238 allocations and 471,967,785 bytes.
- `variants` dropped from 10,758,893 allocations and 1,218,767,250 bytes to
  9,807,521 allocations and 1,107,622,336 bytes.
- The plain figures are unchanged.

Owner step: if a quiet-machine confirmation is wanted, rerun the same
`cargo bench` command on an idle host.

```mermaid
flowchart LR
    R[RawValue capture] --> S{plainly_valid?}
    S -- yes --> K[keep borrowed slice]
    S -- no --> C[CheckedValue: original refusals] --> K
    K --> E[echo: structure value + typed record + raw extras]
    E --> U["to_string → from_string_unchecked (no re-parse)"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A native test or bench on a creature of about 13k neurons and 80k
  synapses with full memetic rows and 3 ancestry snapshots shows `exactZero`
  within 1.5x of the same creature with no memetic. — evidence:
  `neat-core/benches/compact_memetic.rs` run on head `f36b0a9`: 1.398x default
  echo, 1.414x omitted (shared host, indicative) — reviewer: partial — reason:
  the reviewer saw no figure measured at this head ("the median paired exactZero
  ratio ... at this head, for both omit=false and omit=true"). Both forms were
  measured on the final head and are under 1.5x.
- **met** — `variants` mode on that creature is within 1.5x of its no-memetic
  time. — evidence: same run: 1.261x default echo, 1.243x omitted — reviewer:
  met
- **met** — Existing exact-zero, cleanup and compaction tests pass with
  unchanged expected values, including the memetic-pruning cases
  (`removes_exact_zeros_and_keeps_memetic` and NEAT-AI-Lamarck#197). — evidence:
  this diff changes no existing expectation and only adds tests;
  `./quality.sh < /dev/null` passed on the final head, including
  `neat-core/src/compact_exact_zero.rs::tests::removes_exact_zeros_and_keeps_memetic`
  and `neat-core/tests/creature_memetic_prune.rs` — reviewer: met
- **missing** — WASM bundle published so NEAT-AI can pin it for #4316. —
  reviewer: missing — reason: external: post-merge —
  `.github/workflows/wasm-bundle.yml` publishes `wasm-bundle-<merged-sha>` (both
  archives and their `.sha256` sidecars) only on push to `Develop`. After merge,
  confirm with `gh release view wasm-bundle-<merged-sha>`; NEAT-AI then re-pins
  `neatCore.rev` / `neatCore.assetSha256`.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer used `AGENTS.md`
(TDD, "what not how" tests, oracle rules 1–5, `unsafe` discharge, one owner per
rule) as the documented standard.

- **clean** — Checked and compliant:
  - `unsafe` soundness and its written `// SAFETY:` discharge in
    `neat-core/src/compact_memetic_json.rs`.
  - `plainly_valid` never accepts what `CheckedValue` refuses: numbers, escapes,
    nesting and control characters.
  - Echoed bytes are identical: key order, NaN/inf as `null`, `-0.0`, the
    typed-`extra` fallback, and a missing record.
  - Oracle independence: hand-written literal bytes, and `CheckedValue` as a
    separate route.
  - No existing expectation changed.
  - One owner: `creature_value` remains the only tag writer, and `HISTORY_DEPTH`
    has one definition.
  - `float_roundtrip`, width and frozen fences untouched.
  - `AGENTS.md` labels no rule "by review only".
- **clean** — The reviewer's optional notes were applied in this diff:
  - The serde serialiser-trait path now appears only on the codespell-pragma
    import line (codespell would otherwise fail).
  - The oracle list's accepted boundary samples are now `1e299` and
    `123.456e297`.
  - The `match match` became a `let` binding.

## Test Plan

- Added
  `neat-core/tests/compact_memetic.rs::echoed_memetic_records_keep_their_exact_bytes`,
  a characterisation test for a behaviour-preserving change:
  - It pins the exact echoed `creature` bytes, read as `RawValue`, for both the
    Rows and ById weight forms.
  - It covers `exactZero` no-op and changed, and both `variants` creatures.
  - The record includes `-0.0`, `1.0`, `1e-7`, a `2.6645352591003757e-15` bias,
    a non-ASCII string, nested empty containers, `null` and an out-of-order raw
    extra.
  - It was written and run green on the unchanged code before any source edit,
    as a characterisation test should be. It passes at the head.
  - Not covered: the typed-`extra` fallback branch, which the JSON path cannot
    reach.
- Added three unit tests in `neat-core/src/compact_memetic_json.rs`:
  - `tests::a_realistic_ancestry_snapshot_is_plainly_valid` — the fast path
    applies to realistic history.
  - `tests::doubtful_input_is_left_to_the_checker_which_keeps_its_refusals` —
    escapes, `±1e400`, `1e301`, 301-digit integers and the 124/125 nesting
    levels all fall back. The checker still refuses the refusable ones and
    accepts the valid ones.
  - `tests::whatever_is_plainly_valid_is_accepted_by_the_checker` — an oracle
    check against `CheckedValue`.
- Existing refusal tests pass unchanged and still reach the fallback:
  `opaque_history_still_refuses_numbers_outside_the_json_value_range` and
  `opaque_history_keeps_string_validation_and_the_request_depth_limit` (in
  `neat-core/tests/compact_memetic.rs`).
- Targeted runs on the final head all passed:
  - `cargo test -p neat-core --test compact_memetic --test compact_memetic_allocations --test compact_creature_json`
  - `cargo test -p neat-core --lib compact_memetic_json`
  - `cargo clippy -p neat-core --all-targets -- -D warnings`
  - `./scripts/spell-check.sh`
- `./quality.sh < /dev/null` passed on head `f36b0a9`
  (`✅ All quality checks passed!`).
- No existing test was edited or removed.

Not done:

- **wasm32 check:** `cargo check -p neat-core --target wasm32-unknown-unknown`
  could not run. This container has no `rustup` and no wasm32 standard library
  (`error[E0463]: can't find crate for std`). The change touches no
  `cfg(target_family = "wasm")` code. The post-merge `wasm-bundle.yml` build
  compiles both targets.
- **Quiet-machine timings:** not taken; the timings above are indicative.
- **Downstream consumers:** `scripts/check-downstream-consumers.sh` was not run
  locally. No public API changed: the `&mut` changes are on `pub(crate)` and
  private functions.
- **Remaining risk:** the exactZero margin to 1.5x is about 0.1x on a shared
  host.
