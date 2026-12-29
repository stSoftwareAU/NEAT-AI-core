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
- The published bundles could not be downloaded, so the real bundles were built
  from source at `b5dda65` with plain cargo and `wasm-bindgen`. CI uses
  wasm-pack for wasm32 and nightly for wasm64.
- The fleet's pre-push gate reproduces CI's `cargo clippy` and `cargo test`
  lines and refuses one with a redirect (`ci_cargo_checks.ts` in
  stSoftwareAU/VibeCoder). So the crate's lines in `ci.yml` have no
  `< /dev/null`, and the wiring suite keeps it that way.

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

The real-bundle results come from an earlier run on this branch. The checker's
`src/` has not changed since that run ended, but this container has no
WebAssembly toolchain to repeat them.

- **Real bundles pass.** On each of the two: 57 exports, 41 glue bindings, 27
  pruning, 122 + 15 compaction and 15 score-verified cases. The two agree bit
  for bit on 485 values.
- **One changed result is refused.** One constant changed in the real wasm64
  bundle gave exit 1, naming the three loss results it moved. This ran before
  the review fixes, which did not touch how results are compared.
- **The wrong glue is refused.** The wasm32 glue packed with the wasm64 module
  is refused by name. Every Deno check in the publish job passes that package;
  only the score-verified replay, which runs on pull requests, fails on it.

Issues this diff cites as its reason:

- #1090: Check the WebAssembly bundle without Deno
- NEAT-AI#4449: Finish the move of NEAT-AI from TypeScript to Rust
- NEAT-AI#4458: Retire the TypeScript package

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
- **unrequested** — The crate's own fmt, clippy and test steps in `ci.yml` and
  `quality.sh` — reviewer: unrequested — reason: they run the test for the
  second criterion.
- **unrequested** — The checker also runs on pull requests — reviewer:
  unrequested — reason: a broken bundle is then found before the merge.
- **unrequested** — Audit, deny, Dependabot, `SECURITY.md` and `.oss-scanner`
  entries for the new lockfile — reviewer: unrequested — reason: `SECURITY.md`
  requires them for a crate outside the workspace.
- **unrequested** — Export lists and the architecture fixture moved to JSON,
  with a Deno test for the fixture and one for the tolerance — reviewer:
  unrequested — reason: without it the Rust check would hold a second copy.
- **unrequested** — `.codespellrc`, `.gitignore` and
  `tests/scripts/quiet_cargo_test.bats` — reviewer: unrequested — reason: the
  new crate's build output, one crate name and its test command would fail those
  checks.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

These are from the last review. Its fixes came after both reviews, and change
only tests, comments and one line of the record.

- **violation** — The `+stable` and no-redirect rules were written down but not
  checked — evidence: `tests/scripts/wasm_bundle_check_wiring.bats:24` — reason:
  fixed in this diff
- **violation** — A comment still said the publish job does not replay the
  score-verified record — evidence: `.github/workflows/ci.yml:773` — reason:
  fixed in this diff
- **violation** — Several refusals had no test that reaches them — evidence:
  `wasm-bundle-check/src/glue.rs:366` — reason: fixed in this diff
- **clean** — Dummy and "how" tests, shared `/tmp` use, skipped tests, twinned
  rules, failing loud, supply chain, commit safety, secrets, Australian
  spelling. Each edited existing test still fails without the code it is named
  for.

## Test Plan

- `cargo test --locked` in `wasm-bundle-check`: 37 passed
  (`wasm-bundle-check/tests/changed_result.rs` 5,
  `wasm-bundle-check/tests/golden_rules.rs` 12,
  `wasm-bundle-check/tests/package.rs` 20). Its fmt, clippy with `-D warnings`
  and `cargo deny` pass.
- `tests/scripts/wasm_bundle_check_wiring.bats`: 17 passed. Its `+stable` and
  redirect tests were seen to fail before the checks they cover were written.
- `./quality.sh` stopped at its bats step: 991 passed, 19 failed. Every later
  step was then run directly, and all pass.
  - The 19 fail in this container only. Its `[PRE_PUSH_BLOCKED]` hook refuses
    the pushes those tests make to throwaway local repositories: 17 in
    `tests/scripts/bot_push_action.bats`, one each in
    `tests/scripts/check_downstream_consumers.bats` and
    `tests/scripts/family_pins.bats`. This change touches none of the three.
- The pre-push gate's own scanner refused two lines of `ci.yml` before the
  redirects were removed, and none after.
- Existing tests changed:
  - `tests/scripts/quiet_cargo_test.bats` — counts workspace test commands only.
    The new crate's command cannot run on the suite's probe crate. The count of
    two and every test are unchanged.
  - `tests/scripts/wasm_bench_supply_chain.bats` — "the CI quality job runs
    cargo deny over both manifests" is now "...over every manifest". Its
    assertions are kept and one is added. Two tests are added, for the new
    lockfile's audit and its deny run.
  - `tests/wasm_arch_parity_test.ts`, `tests/wasm_prune_parity_test.ts` and
    `tests/scripts/dependabot_config.bats` — one test added to each.

## Merge verification

Hosted CI is pending: it has not run this change or the edited workflows.
`origin/Develop` was still at `b5dda65`, this branch's base, when last fetched
at 17:14 UTC on 29 December 2026.

## Not done, and remaining risk

- The checker has not seen a bundle built the way CI builds one.
- `cargo audit` is not installed here, so the new lockfile's audit step has not
  run. `cargo deny` found no advisories.
- The 19 push tests run for the first time in hosted CI.
- wasmtime adds minutes to a cold build, in CI and in `quality.sh`.
- The glue check catches a pointer cut to 32 bits only as `>>> 0` straight after
  a `malloc` or `realloc` call, and does not read `wasm["name"]`. The record
  lists what it misses.
