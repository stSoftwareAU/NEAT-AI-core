## Summary

Adds the missing WASM half of the #779 parity gates. The built bundle's
`compact_creature` export (the `#[wasm_bindgen]` rename over
`compact_creature_json`) is now driven through every frozen TypeScript capture
and compared with the answer native gives. The comparison runs on both the
wasm32 and the wasm64 bundle, in `wasm-bundle.yml`, before the Release is
created. It is the compaction sibling of the #592 pruning gate and reuses that
gate's comparator.

- Two golden records hold each request and the native answer, with
  `provenance.crateVersion` removed:
  - `neat-core/tests/golden/compact_wasm_parity.json` (79 cases): every
    `compact_legacy.json` capture in `safe`, `aggressive` and `postPrune` modes,
    an aggressive request with an explicit threshold and a frozen synapse, two
    malformed requests and an `INVALID_CREATURE` refusal.
  - `neat-core/tests/golden/compact_unused_wasm_parity.json` (15 cases): every
    frozen `compactUnused` capture in `traceDependent` mode and a
    `RECONNECT_DRAWS_EXHAUSTED` refusal.
- `neat-core/tests/compact_creature_json.rs` and
  `neat-core/tests/compact_legacy_unused.rs` fail when the native answer drifts
  from its record. `UPDATE_COMPACT_GOLDEN=1` regenerates the record.
- `scripts/check_wasm_compact_parity.ts` grades a built bundle against both
  records. `tests/wasm_compact_parity_test.ts` (comparator and record coverage)
  runs from `quality.sh` and `ci.yml`.

Earlier PRs for this issue (#812, #813, #816, #824) delivered the native entry
point, its modes, the JSON ABI and the deadline. Parts of the issue remain (see
Acceptance Criteria). Part of #779.

## Spec

### Intent and Rationale

- The last summary recorded the WASM path as never executed. This host cannot
  execute it either: it has no wasm target, and release-asset downloads are
  refused (`Forbidden` from `release-assets.githubusercontent.com`). The bundle
  is built and executed in `wasm-bundle.yml`, so the gate lives there, as the
  #592 pruning gate does.
- The oracle is the native answer recorded in the repository. The native answers
  are graded separately against the TypeScript captures by `compact_creature.rs`
  and `compact_legacy_unused.rs`, so the two gates together link TypeScript,
  native and WASM.

### Essential Design Decisions

- `provenance.crateVersion` is the only field normalised. It changes on every
  version bump, so pinning it would turn every PR red. The native side checks
  that it equals `CARGO_PKG_VERSION`, and the WASM side checks that it is a
  non-empty string, before each drops it. `sourceRevision` and `mode` are still
  compared.
- Floats are compared within the pruning gate's `FLOAT_TOLERANCE` (1e-9
  relative), through its own `compareAnswer`, which is imported rather than
  copied. Everything structural is compared exactly. The tolerance covers a
  last-ulp `libm` difference between host and wasm.
- The record and its checks are test code only. No public API was added to
  `neat-core/src`. The two test targets share
  `neat-core/tests/common/compact_wasm_golden.rs`, and the trace-dependent
  replay and the golden record send one shared request builder
  (`trace_dependent_request`).
- No `INVALID_THRESHOLD` case. A negative `weightThreshold` is accepted over the
  wire, and the ABI doc already says `INVALID_THRESHOLD` cannot arrive by JSON
  (no `NaN`).

### Undiscoverable Facts

- `gh release list` shows `v0.26.0` and `wasm-bundle-bc5541095177…` published on
  2026-11-30. `wasm-bundle.yml` run 46386926905 for `bc55410` passed "Verify
  published bundle (wasm32)" and "(wasm64)", which re-download and re-check the
  published assets.
- On #824, the `Downstream consumers` check (every registered consumer compiled
  against the change) passed.

## Evidence

Backend, test and CI change. It touches no UI file.

```mermaid
flowchart LR
    T["frozen TypeScript captures"] --> N["native compact_creature_json"]
    N -->|"UPDATE_COMPACT_GOLDEN=1"| G["golden records<br/>request + native answer"]
    N -->|"cargo test: drift check"| G
    G --> C["check_wasm_compact_parity.ts"]
    W32["wasm32 bundle compact_creature"] --> C
    W64["wasm64 bundle compact_creature"] --> C
    C -->|"all agree"| R["gh release create"]
```

## Acceptance Criteria

- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reason: the adapters live in NEAT-AI and NEAT-AI-Ockham. Neither
  repository is a dependency declared in this repository's manifests, so this
  run cannot push to them.
- **missing** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — reason: the TS fixtures now run natively and through
  the JSON ABI, and this diff gates the built WASM bundle on them. The gate
  first executes in the post-merge `wasm-bundle.yml` run, and it could not be
  executed here. No Ockham fixture goes through `compact_creature` yet.
- **missing** — scorer original-vs-candidate non-regression — reason: no scorer
  comparison was run. `scripts/benchmark_compaction_scorer.py` needs the frozen
  scorer checkout and its artefacts, and neither is available here.
- **missing** — deadlines and large-creature performance — reason: the deadline
  exists natively only (`compact_creature_until`), and the JSON/WASM ABI carries
  none. The large-creature bench regression recorded in
  `docs/research/compaction-native-api.md` is still unexplained.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reason: `v0.26.0` and its bundle are published, and CI
  re-verified the bundle assets (see Undiscoverable Facts). The release is
  breaking, not additive. No consumer has been moved to it, and no family CI
  against `v0.26.0` was checked.

## Test Plan

- New `neat-core/tests/common/compact_wasm_golden.rs`, which writes and checks a
  record.
- `neat-core/tests/compact_creature_json.rs`, two new tests:
  - `the_wasm_golden_record_is_what_the_native_abi_answers_today`: names and
    requests match the case list, and every recorded answer equals the fresh
    native answer.
  - `the_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on`: the
    `safe`, `aggressive` and `postPrune` modes, `changed` and `noOp`, non-empty
    `steps`, a malformed and a non-malformed failure, the named extra cases, and
    no `crateVersion` pinned.
  - Drift check, run once: changing one `synapsesBefore` in the record to 99
    turned the first test red with the regenerate hint. The file was then
    restored.
- `neat-core/tests/compact_legacy_unused.rs`:
  - New tests
    `the_trace_dependent_wasm_golden_record_is_what_the_native_abi_answers_today`
    and
    `the_trace_dependent_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on`
    (`traceDependent` mode only, `changed`, `noOp`, a `unityConstant`, and the
    `RECONNECT_DRAWS_EXHAUSTED` refusal).
  - Two existing tests were edited by extraction only, with no assertion removed
    or changed:
    `frozen_compact_unused_captures_replay_through_the_trace_dependent_mode` now
    builds its request with `trace_dependent_request`, and
    `a_trace_dependent_removal_with_too_few_draws_is_refused` builds its request
    with `drawing_record` and `short_draws_request`. Both still pass.
- New `tests/wasm_compact_parity_test.ts`, 17 tests:
  - Comparator: a differing `crateVersion` value is ignored; a missing one is a
    failure; a weight moved by 1e-3 fails and names its path, while 1e-12
    passes; a non-JSON answer fails; a bundle without `compact_creature` is
    refused.
  - Record parsing: an empty, nameless, request-less or response-less record is
    refused, and so is a name used in two files.
  - Coverage of the real records: all four modes, both outcomes, both failure
    kinds, a `unityConstant`, and no pinned `crateVersion`.
- New `tests/scripts/wasm_bundle_compact_parity.bats`, 6 tests: the publish job
  checks both arches before `gh release create`, and the step-order check fails
  on a copy of the workflow with the step removed. CI and `quality.sh` both run
  the Deno test.
- Results on the final head:
  - `cargo test -p neat-core --test compact_creature_json --test compact_legacy_unused`:
    24 and 9 passed.
  - `deno test --allow-read tests/wasm_compact_parity_test.ts tests/wasm_prune_parity_test.ts`:
    33 passed.
  - `bats tests/scripts/wasm_bundle_compact_parity.bats`: 6 of 6 passed.
  - `actionlint` on both edited workflows was clean.
  - `./quality.sh < /dev/null` exited 0 ("All quality checks passed!").
- Not checked:
  - `scripts/check_wasm_compact_parity.ts` was never run against a built bundle.
    Its first run is the post-merge `wasm-bundle.yml` run.
  - The parity check is a gate on the build. If a wasm `libm` difference ever
    flips a fold or probe decision, the build goes red and no bundle is
    published.
  - Any later change to compaction behaviour must regenerate both records.
    Unmerged work that changes the zero-weight prune (Issue #823) is one such
    change.
  - No spec or standards reviewer ran, because the issue has no acceptance
    criteria heading.
