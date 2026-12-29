## Summary

The two WebAssembly bundles now have a check that needs no Deno. A small Rust
program, `wasm-bundle-check/`, loads each bundle in wasmtime, replays every
parity fixture on it, compares the two bundles bit for bit, and reads the
generated JavaScript glue. `wasm-bundle.yml` runs it before the Release, so a
difference stops publishing.

The Deno checks stay, and either set can refuse the bundle. Retiring the
TypeScript package is planned (NEAT-AI#4449, last step NEAT-AI#4458) but has no
date, so they stay until the bundle itself is retired. This is also
[said on the issue](https://github.com/stSoftwareAU/NEAT-AI-core/issues/1090#issuecomment-8187827560).

Closes #1090

## Spec

### Intent and Rationale

- The bundle must keep a check if Deno stops getting fixes before the bundle is
  retired.
- A different engine proves a little less, so the new check is added, not
  swapped in. `docs/research/wasm-bundle-check-without-deno.md` records what it
  cannot see: V8 itself, real JavaScript values, and the glue actually running.

### Essential Design Decisions

- The crate sits outside the root workspace, like `wasm-bench`, so `neat-core`
  and its consumers never depend on wasmtime. Its lockfile has its own audit,
  deny and Dependabot wiring.
- The export lists and the architecture fixture moved to JSON
  (`scripts/wasm_bundle_exports.json`, `tests/wasm_arch_parity_fixture.json`),
  read by both the Deno and the Rust checks. Neither has its own copy.
- The float tolerance is one constant in each language. The same literal cases
  in both suites fail if either constant moves alone.
- The glue is read, not run. If the reader loses its place, it refuses the glue.

### Undiscoverable Facts

- The worker's intent record was "unverified — reviewed Develop@b5dda65a4b07 —
  since 2026-12-27T02:35:19Z (issue opened) — NOT verified". Checked by hand: no
  commit since then touches `.github/workflows/wasm-bundle.yml` or `INTENT.md`.
  Classification: **actionable**.
- The repository has no `CODING-STANDARDS.md`; the Standards review used the
  fleet's, from stSoftwareAU/VibeCoder.
- The published bundles could not be downloaded here, so the real bundles were
  built from source at `b5dda65` with plain cargo and `wasm-bindgen`. CI uses
  wasm-pack for wasm32 and nightly for wasm64.

## Evidence

```mermaid
flowchart LR
    B["wasm32 + wasm64 bundles"] --> D["Deno checks (V8)"]
    B --> R["wasm-bundle-check (wasmtime)"]
    J["golden records, parity fixture,<br/>export lists — one copy"] --> D
    J --> R
    D -->|"any difference"| X["no Release"]
    R -->|"any difference"| X
    D --> P["Release"]
    R --> P
```

- **Real bundles pass.** On each of the two: 57 exports, 41 glue bindings, 27
  pruning, 122 + 15 compaction and 15 score-verified cases. The two agree bit
  for bit on 485 values.
- **One changed result is refused.** One constant changed in the real wasm64
  bundle gave exit 1, naming the three loss results it moved. This ran before
  the review fixes, which did not touch how results are compared.
- **The wrong glue is refused.** The wasm32 glue packed with the wasm64 module
  is refused by name. Every Deno check in the publish job passes that package;
  only the score-verified replay, which runs on pull requests, fails on it.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Every parity fixture runs on both the 32-bit and the 64-bit bundle.
  — evidence: `wasm-bundle-check/tests/changed_result.rs`,
  `an_unchanged_pair_passes_and_every_fixture_ran_on_both_arches`; the real
  bundles above — reviewer: met
- **met** — A bundle with one changed result is refused, shown by a test. —
  evidence: `wasm-bundle-check/tests/changed_result.rs`,
  `one_changed_golden_answer_on_either_arch_is_refused_naming_the_path`,
  `one_changed_numeric_result_on_either_arch_breaks_arch_parity` and
  `the_binary_exits_1_and_reports_a_broken_pair` — reviewer: met
- **met** — `wasm-bundle.yml` refuses to publish. — evidence:
  `tests/scripts/wasm_bundle_check_wiring.bats` — reviewer: met
- **unrequested** — The crate's own checks in `ci.yml` and `quality.sh`, and the
  audit, deny, Dependabot and `SECURITY.md` entries for its lockfile —
  reviewer: unrequested — reason: they run the test for the second criterion,
  and `SECURITY.md` requires the entries for a crate outside the workspace.
- **unrequested** — Export lists and the architecture fixture moved to JSON —
  reviewer: unrequested — reason: without it the Rust check would hold a second
  copy.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The reviewer found eight departures, four of them blocking. All eight are fixed.
The reviewer did not see the fixes, or the later `.codespellrc` and
`tests/scripts/quiet_cargo_test.bats` edits.

- **fixed (blocking)** — The tolerance test took its limit from the code it
  checks. It now uses literal cases, shared with the Deno suite.
- **fixed (blocking)** — No test reached the 4 GiB refusal. Added
  `a_wasm64_memory_that_cannot_pass_4_gib_is_refused`.
- **fixed (blocking)** — The fixture-loading test checked only non-emptiness. It
  now names a known case per record and the fixture's shape.
- **fixed (blocking)** — The record claimed more than the pointer check does.
- **fixed** — A refusal test without its reason, an unused constant, a stale
  fixture name in `AGENTS.md`, and unquoted heredocs in the wiring suite.
- **fixed (optional)** — A call inside a template literal is now refused, and
  six refusals gained direct tests.

## Test Plan

- `cargo test --locked` in `wasm-bundle-check`: 31 passed
  (`wasm-bundle-check/tests/changed_result.rs` 5,
  `wasm-bundle-check/tests/golden_rules.rs` 11,
  `wasm-bundle-check/tests/package.rs` 15). Its fmt, clippy with `-D warnings` and `cargo deny` pass.
- Red runs seen for the review fixes: the tolerance set to 1e-3 and to 1e-12 in
  each language, the 4 GiB check made to always pass, and the glue reader's
  regex, template and nested-template cases before their fixes.
- `./quality.sh` ran once and stopped at its bats step: 981 passed, 25 failed.
  - 6 were caused by this change and are fixed; both suites now pass. codespell
    read the crate name `wast` as a typo, and
    `tests/scripts/quiet_cargo_test.bats` counted the new crate's test command.
  - 19 fail in this container only: its git guard refuses the pushes those tests
    make to throwaway local repositories (17 in
    `tests/scripts/bot_push_action.bats`, one each in
    `tests/scripts/check_downstream_consumers.bats` and
    `tests/scripts/family_pins.bats`). This change touches none of the three.
- On the final code, bats was run again in full (987 passed, those 19 failed)
  and every later gate step was run directly: all pass.
- Existing tests changed:
  - `tests/scripts/quiet_cargo_test.bats` — counts workspace test commands only.
    The new crate's command cannot run on the suite's probe crate. The count of
    two and every test are unchanged.
  - `tests/scripts/wasm_bench_supply_chain.bats` — "the CI quality job runs
    cargo deny over both manifests" is now "...over every manifest". Its
    assertions are kept and one is added.
  - `tests/wasm_arch_parity_test.ts`, `tests/wasm_prune_parity_test.ts` and
    `tests/scripts/dependabot_config.bats` — one test added to each.

## Merge verification

`origin/Develop` was still at `b5dda65`, this branch's base, when last fetched
at 13:55 UTC on 29 December 2026.

## Not done, and remaining risk

- Hosted CI has not run this, and neither have the edited workflows. The checker
  has not seen a bundle built the way CI builds one.
- `cargo audit` is not installed here, so the new lockfile's audit step has not
  run. `cargo deny` found no advisories.
- `./quality.sh` cannot finish in one run here, because of the 19 push tests.
  Hosted CI is the first place they will run.
- wasmtime adds about four minutes to a cold build, in CI and in `quality.sh`.
- The glue check catches a pointer cut to 32 bits only as `>>> 0` straight after
  a `malloc` or `realloc` call. The record lists the forms it misses.
