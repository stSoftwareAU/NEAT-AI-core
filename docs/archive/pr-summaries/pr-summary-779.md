## Summary

Adds the missing WASM half of the #779 parity gates. The built bundle's
`compact_creature` export (the `#[wasm_bindgen]` rename over
`compact_creature_json`) is now driven through every frozen TypeScript capture
and compared with the answer native gives. The comparison runs on both the
wasm32 and the wasm64 bundle, in `wasm-bundle.yml`, before the Release is
created. It is the compaction sibling of the #592 pruning gate and reuses that
gate's comparator.

- Two golden records hold each request, the exact wire string native answered
  (`requestText`) and the native answer, with `provenance.crateVersion` removed:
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
  copied. Everything structural is compared exactly. The tolerance
  absorbs f64-level rounding only. Compaction folds f32 results widened to f64,
  where one f32 ulp is about 6e-8, far above 1e-9. A one-ulp f32 `libm`
  difference in a folded squash value (for example the LOGISTIC value behind
  `safe/constant_transitive_fold`) would therefore turn the gate red, and the
  record or the tolerance would need revisiting.
- The record and its checks are test code only. No public API was added to
  `neat-core/src`. The two test targets share
  `neat-core/tests/common/compact_wasm_golden.rs`, and the trace-dependent
  replay and the golden record send one shared request builder
  (`trace_dependent_request`).
- The gate sends each case's recorded `requestText` verbatim and never
  re-serialises `request`. A malformed-request answer quotes serde's message,
  which ends in a byte column into the request (`malformed/unknown_key`:
  `at line 1 column 477`). `JSON.stringify` writes that request's `-2.0` weights
  as `-2`, so a re-serialised request moves the column to 475, and a correct
  bundle would fail the gate. The native side writes `requestText` from
  `request.to_string()` and answers from that same string. The drift test checks
  that `requestText` is still that string and parses back to `request`. The Deno
  parser refuses a case without it.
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

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reviewer: missing — reason: the adapters belong in NEAT-AI and
  NEAT-AI-Ockham, which are not checked out on this host. No adapter exists in
  this repository. The `Downstream consumers` pass on #824 shows only that the
  Rust consumers compile.
- **partial** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — evidence:
  `neat-core/tests/compact_creature_json.rs::the_wasm_golden_record_is_what_the_native_abi_answers_today`,
  `neat-core/tests/compact_legacy_unused.rs::the_trace_dependent_wasm_golden_record_is_what_the_native_abi_answers_today`,
  `tests/wasm_compact_parity_test.ts`,
  `tests/scripts/wasm_bundle_compact_parity.bats` — reviewer: partial — reason:
  the TS fixtures run natively and through the JSON ABI, and the built WASM
  bundle is gated on them. That gate has only run against fake bundles here, and
  its first real run is the post-merge `wasm-bundle.yml` job. No Ockham fixture
  goes through `compact_creature`.
- **missing** — scorer original-vs-candidate non-regression — reviewer: missing
  — reason: no comparison of the native candidate was run.
  `scripts/benchmark_compaction_scorer.py` needs the frozen scorer checkout and
  its artefacts, which are not on this host. The #776 scorer note is a
  TypeScript baseline, not this comparison.
- **partial** — deadlines and large-creature performance — evidence:
  `neat-core/tests/compact_creature.rs::an_expired_deadline_returns_no_creature_in_any_mode`,
  `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`,
  `neat-core/tests/compact_deadline_boundary.rs`,
  `neat-core/tests/compact_creature_large.rs::safe_compaction_holds_at_the_production_size_class`
  — reviewer: partial — reason: the deadline is native only
  (`compact_creature_until`), and the JSON/WASM ABI carries none. Large-creature
  correctness is tested, but no wall-clock bound is asserted. The 2.5–5.5×
  `production` bench slowdown in `docs/research/compaction-native-api.md` is
  still unexplained.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reviewer: missing — reason: the #779 PRs shipped three
  signalled breaks (0.24.0, 0.25.0, 0.26.0), not an additive release. Only CI's
  re-check of the published bundle assets is evidenced. No consumer pin was
  moved, and no family CI against `v0.26.0` was checked.
- **unrequested** — `export` on `loadBundle` in
  `scripts/check_wasm_prune_parity.ts`, and the extraction of the request
  builders in `neat-core/tests/compact_legacy_unused.rs` — reviewer: unrequested
  — reason: these let the new gate reuse the existing loader and one request
  builder instead of copying them. Behaviour is unchanged.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer read `AGENTS.md` as
the standards document.

- **clean** — oracle rule 3 (no vacuous oracles), and the bats file's own
  "assert on the YAML the runner will execute" contract — evidence:
  `tests/scripts/wasm_bundle_compact_parity.bats` — reason: fixed in this diff.
  The CI wiring test loads `ci.yml` with `yaml.safe_load` and requires a step
  `run` value containing `deno test --allow-read tests/wasm_compact_parity_test.ts`;
  the `quality.sh` test drops comment lines before the fixed-string match. Each
  has a negative case on a copy with the line commented out, which fails.
- **clean** — oracle independence (WASM is graded against native answers, and
  native against the frozen TS captures); comparator and tolerance imported, not
  copied; synthetic oracle self-tests (rule 5), including the
  `requestText`/`request` mismatch and the serde-column check; "what" tests over
  the real records; `crateVersion` checked against `CARGO_PKG_VERSION` before it
  is dropped; extraction-only edits to existing tests; mutation evidence
  recorded and reverted; one live step-order pattern (rule 4); CI gates
  repo-owned and unconditional, run before `gh release create`; docs match
  behaviour.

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
- New `tests/wasm_compact_parity_test.ts`, 21 tests:
  - Comparator: a differing `crateVersion` value is ignored; a missing one is a
    failure; a weight moved by 1e-3 fails and names its path, while 1e-12
    passes; a non-JSON answer fails; a bundle without `compact_creature` is
    refused.
  - Record parsing: an empty, nameless, request-less, `requestText`-less or
    response-less record is refused. So is a `requestText` that does not parse
    to its `request`, and a name used in two files.
  - Wire string: over the real records, the gate hands the bundle exactly each
    case's `requestText`, in order. A fake bundle that answers only those exact
    strings agrees with every case. The serde column in `malformed/unknown_key`
    points just past `"statz"` in `requestText`, which differs from
    `JSON.stringify(request)`.
  - Red check for the wire-string fix. Putting back
    `JSON.stringify(testCase.request)` in `checkAnswers` turned 5 tests red: the
    4 synthetic comparator tests and the wire-string test. Rewriting the
    recorded `requestText` of `malformed/unknown_key` from `-2.0` to `-2` turned
    `the_wasm_golden_record_is_what_the_native_abi_answers_today` red, naming
    `requestText`. Both mutations were reverted.
  - Coverage of the real records: all four modes, both outcomes, both failure
    kinds, a `unityConstant`, and no pinned `crateVersion`.
- New `tests/scripts/wasm_bundle_compact_parity.bats`, 8 tests: the publish job
  checks both arches before `gh release create`, and the step-order check fails
  on a copy of the workflow with the step removed. CI and `quality.sh` both run
  the Deno test, read from the parsed YAML step `run` values and the
  non-comment lines respectively; each check fails on a copy with the line
  commented out.
- Results on the final head:
  - `cargo test -p neat-core --test compact_creature_json --test compact_legacy_unused`:
    24 and 9 passed.
  - `deno test --allow-read tests/wasm_compact_parity_test.ts tests/wasm_prune_parity_test.ts`:
    37 passed.
  - `bats tests/scripts/wasm_bundle_compact_parity.bats`: 8 of 8 passed.
  - `actionlint` on both edited workflows was clean.
  - `./quality.sh < /dev/null` exited 0 ("All quality checks passed!").
- Not checked:
  - `scripts/check_wasm_compact_parity.ts` was never run against a built bundle.
    Its first run is the post-merge `wasm-bundle.yml` run.
  - The parity check is a gate on the build. If a wasm `libm` difference ever
    flips a fold or probe decision, or moves a folded squash value by one f32
    ulp (about 6e-8, above the 1e-9 tolerance), the build goes red and no
    bundle is published.
  - Any later change to compaction behaviour must regenerate both records.
    Issue #823 (the zero-weight prune, PR #837) is already merged into this
    branch, and both golden drift tests pass unchanged against it.
