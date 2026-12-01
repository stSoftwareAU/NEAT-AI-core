# HYPOT removal 3: reject squash codes 35 and 36 when a compiled network loads

## Summary

A compiled network that declares squash code 35 (`HYPOT`) or 36 (`HYPOTv2`) now
fails to load with `NetworkError::RetiredSquash { neuron, code }`, so a stored
`HYPOT` / `HYPOTv2` network can never run as `IDENTITY` once #832 removes the
variants. The one check sits in `CompiledNetwork::from_parts`. `new` and
`compile_creature` both build through `from_parts`, so they share it. Fixtures
that built such networks drop the two codes. `RELEASING.md` has a `0.29.0`
breaking-change entry, and the branch carries a `feat(network)!:` commit with a
`BREAKING CHANGE:` footer.

Closes #831. The branch bumps the workspace version `0.28.0` → `0.29.0`, the
minor bump the break requires. Both lockfiles are re-locked to match. CI's
`version-increment` job sees the head already meets the policy and skips its own
bump.

## Spec

### Intent and Rationale

- `From<u8> for SquashType` ends in `_ => SquashType::Identity` and no loader
  read the squash byte. Once #832 deletes the variants, a stored 35/36 network
  would silently compute `IDENTITY`. Refusing on load is the numeric half of the
  reject-on-load decision #830 made for creature JSON.
- The check goes in `from_parts` because `new` already delegates to it (Issue
  #625) and `compile_creature` ends with it. One site covers every validated
  construction path, so nothing is restated.

### Essential Design Decisions

- `neuron` is the index within the non-input neuron list, the same convention as
  `NetworkError::InvalidSynapseSpan`. The tests use a fixture where that index
  (1) differs from the node index (4).
- The retired set is a private `RETIRED_SQUASH_CODES: [u8; 2] = [35, 36]` in
  `neat-core/src/network.rs`, not a new public constant, so the public API grows
  by the error variant alone.
- `From<u8> for SquashType` is unchanged. Codes 38 and above keep the `IDENTITY`
  fallback, as the issue's out-of-scope note says; a test pins that.
- The check runs in the per-neuron loop after the span check. A buffer with an
  out-of-range `from_index` still answers `InvalidSynapseIndex` first.

### Undiscoverable Facts

- Intent revalidation record, first line: "Intent revalidation: review —
  reviewed Develop@721071563081,
  milestone/817-neat-core-hypot-removal-neat-core@0c2f0178605c — since
  2026-11-30T06:22:24Z (issue opened) — 8 overlapping, 0 cited by an owner, 0
  delivered by this issue". Classification: **actionable**. The listed commits
  are present at the base (`0c2f017`): #830 is the dependency, which this builds
  on; #829 only deprecated the variants; #810 and #779 touch unrelated
  `RELEASING.md` entries and `quality.sh`. None delivers or contradicts this
  issue. I read them in the base tree, not through `gh api`, because the GitHub
  API was rate-limited this run.
- `compile_creature` cannot produce code 35/36 today: since #830 it refuses the
  names `HYPOT`/`HYPOTv2` with `CreatureError::UnknownSquash` before building.
- Downstream (`gh search code` across `stSoftwareAU`): NEAT-AI-scorer
  (`rust_scorer/src/cohort.rs`) and NEAT-AI-Backpropagation
  (`backpropagation/src/propagate_layout.rs`) name the variants only in `match`
  arms, which #832 will remove; neither builds a network with code 35/36.
  NEAT-AI maps `Hypotenuse = 35` in `src/wasm/SquashType.ts`, but its
  `upgradeTwo` rewrites HYPOT creatures first, and it pins a core revision, so
  it is not hit until it repins.
- This container's Rust (1.99.1, no `rustup`) ships only the aarch64 std. I ran
  the wasm32 check against a scratch sysroot holding the official
  `rust-std-1.99.1-wasm32-unknown-unknown` component from
  `static.rust-lang.org`.

## Evidence

Backend-only change: no UI file is touched.

```mermaid
flowchart LR
    B[".bin buffer"] --> N["CompiledNetwork::new"]
    C["creature JSON"] --> G["compile_creature<br/>(refuses HYPOT names first, #830)"]
    P["neurons + synapses"] --> F["CompiledNetwork::from_parts"]
    N --> F
    G --> F
    F --> S{"squash code 35 or 36?"}
    S -- yes --> E["Err(NetworkError::RetiredSquash { neuron, code })"]
    S -- no --> K["CompiledNetwork"]
```

- The check is at `neat-core/src/network.rs:451`, the variant at `:101`, and the
  `Display` arm at `:149`.
- **Red run before the check.** With the variant and `Display` arm in place but
  no check, `a_buffer_declaring_squash_code_35_or_36_is_refused_on_load` and
  `parts_declaring_squash_code_35_or_36_are_refused_on_load` failed with
  `left: None, right: Some(RetiredSquash { neuron: 1, code: 35 })` (4 passed, 2
  failed). After the check, all 6 pass.
- **Version bump.** `[workspace.package].version` in `Cargo.toml` goes from
  `0.28.0` (the base, `milestone/817-neat-core-hypot-removal-neat-core`) to
  `0.29.0`. `Cargo.lock` and `wasm-bench/Cargo.lock` were re-locked with
  `scripts/lockfile-freshness.sh --update`. The policy scripts CI calls agree:
  - `scripts/check-version-bump.sh 0.28.0 0.29.0 true` prints "OK (0.28.0 ->
    0.29.0, breaking=true)" and exits 0, so `version-gate` passes.
  - `scripts/version-bump-needed.sh 0.28.0 0.29.0 true` prints `false`, so
    `version-increment` adds no second bump.
- These three gates were re-run on the bumped tree (neat-core `0.29.0`):
  - `./quality.sh < /dev/null` exited 0 ("✅ All quality checks passed!").
  - `cargo check -p neat-core --target wasm32-unknown-unknown` finished with no
    warnings or errors. It used a fresh scratch sysroot built from the
    sha256-verified official `rust-std-1.99.1-wasm32-unknown-unknown`
    component (see above).
  - `scripts/check-downstream-consumers.sh < /dev/null` exited 0 with "✅ all 6
    registered consumers compile against this core". It cloned each consumer
    at `Develop`: scorer, Backpropagation, Rebase, Forests, Ockham and
    Lamarck.
- `scripts/detect-breaking.sh 0c2f017..HEAD` prints `true`, from commit
  `feat(network)!: refuse squash codes 35 and 36 when a compiled network loads
  (#831)`.
- Issue numbers this diff cites: #831 (this issue), #830 (HYPOT removal 2: stop
  recognising the squash names HYPOT and HYPOTv2), #832 (removal of the
  deprecated variants), all from the #817 milestone.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Written first and seen red: a buffer through `CompiledNetwork::new`,
  and parts through `CompiledNetwork::from_parts`, each fail for code 35 and for
  code 36. The error's fields equal the offending neuron index and code. —
  evidence:
  `neat-core/tests/retired_squash_codes.rs::a_buffer_declaring_squash_code_35_or_36_is_refused_on_load`,
  `neat-core/tests/retired_squash_codes.rs::parts_declaring_squash_code_35_or_36_are_refused_on_load`
  — reviewer: met — reason: the reviewer could not see the red run because the
  test and code landed in one checkpoint commit; the red output is quoted under
  Evidence.
- **met** — Boundary: the same network with code 34 (`IF`) and with code 37
  (`MEAN`) still loads and activates to the value the forward-pass formula
  gives, derived beside the assertion. — evidence:
  `neat-core/tests/retired_squash_codes.rs::an_if_neuron_still_loads_and_activates_by_the_if_rule`,
  `neat-core/tests/retired_squash_codes.rs::a_mean_neuron_still_loads_and_activates_by_the_mean_rule`
  — reviewer: met
- **met** — The error's `Display` text names the code. — evidence:
  `neat-core/tests/retired_squash_codes.rs::the_retired_squash_error_names_the_code`
  — reviewer: met
- **met** — `./quality.sh` exits 0, `cargo check -p neat-core --target
  wasm32-unknown-unknown` passes, `scripts/check-downstream-consumers.sh`
  passes, and the version takes a minor bump. — evidence: `Cargo.toml`
  `0.28.0` → `0.29.0` with both lockfiles re-locked;
  `scripts/check-version-bump.sh 0.28.0 0.29.0 true` OK; the three gate runs on
  the `0.29.0` tree under Evidence; `RELEASING.md` `0.29.0` entry — reviewer:
  met
- **unrequested** — `code_38_keeps_the_identity_fallback` pins the out-of-scope
  fallback — reviewer: unrequested — reason: it guards the issue's stated limit
  (only 35 and 36 are refused) against an over-broad check.
- **unrequested** — README section retitled and two paragraphs added, and the
  `0.28.0` log entry's "still loads until Issue #831" sentence corrected —
  reviewer: unrequested — reason: the change made those sentences false.
- **unrequested** — `Display` maps 35/36 to `HYPOT`/`HYPOTv2` beyond naming the
  code — reviewer: unrequested — reason: names the squash for a reader of the
  error; the test asserts both pairs.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`; the reviewer read `AGENTS.md` and
`RELEASING.md`.

- **violation** — `RELEASING.md` said `compile_creature` does not go through
  `from_parts`; it does (`neat-core/src/creature.rs:1032`) — evidence:
  `RELEASING.md:252` — reason: fixed in this diff
- **clean** — TDD, the "what not how" tests, oracle rules 1–5 (derived values,
  one check site reached from both loaders), the three-phase flow and the
  RELEASING breaking-log rules (review-enforced), the load-time validation
  invariant, `#[allow(deprecated)]` hygiene, and Australian English
  (review-enforced). Edited existing tests still fail for the code they are
  named for. Two optional notes were also fixed: the redundant `loadable` filter
  in `traced_hint_is_the_pre_squash_value_for_standard_squashes` and the README
  line wrap.

## Test Plan

- **Added** `neat-core/tests/retired_squash_codes.rs`, 6 tests on one 3-input,
  2-neuron fixture:
  - refusal through `new` and through `from_parts` for 35 and 36, asserting
    `RetiredSquash { neuron: 1, code }`;
  - the `Display` text, taken from the loader;
  - `IF` (34) gives 0.6 and `MEAN` (37) gives −2/3 + 0.1, both loaders;
  - code 38 gives the `IDENTITY` sum −1.9.

  The `IF` and `MEAN` cases are the allowed controls: they show the refusal
  fixture is otherwise valid. Result on the final head: 6 passed.
- **Edited** `neat-core/tests/aggregate_squash_set.rs`:
  - The tests that build a network now skip codes 35/36 through `loadable`.
    "Codes 35/36 load and score" is now untrue by the issue's requirement.
  - `AGGREGATES` keeps all six for
    `is_aggregate_holds_for_exactly_the_six_aggregate_squashes` and
    `unsquash_prefers_the_hint_for_every_aggregate_squash`, which build no
    network. The predicate is unchanged until #832.
  - Derived count guards (36 squash types scored, 4 aggregates traced) stop an
    over-broad filter from passing vacuously.
  - 5 passed.
- **Edited** `neat-core/tests/aggregate_squash_tail_parity.rs`: `AGGREGATES` is
  cut to Minimum, Maximum, If and Mean. Each still checks its own tail path. The
  HYPOT tail arms can no longer be reached through a validated constructor, and
  #832 deletes them. 2 passed.
- **Edited**
  `neat-core/src/loss.rs::aggregate_dispatch_stays_on_scattered_path`: sweeps
  Minimum, Maximum, If and Mean. The dispatch guarantee for the four loadable
  aggregates is unchanged. 1 passed.
- **Edited** `tests/wasm_arch_parity_fixture.ts` and
  `tests/wasm_arch_parity_test.ts`:
  - The hidden HYPOT neuron becomes MEAN, with the same bias, span and seed, so
    the chunk-walk coverage is unchanged.
  - The fixture no longer reaches the sum-of-squares kernel, which only HYPOT
    used.
  - The test drops HYPOTENUSE from the aggregate list and asserts that neither
    35 nor 36 is present.
  - 13 passed.
- **Comment only:** `neat-core/tests/mse_batch_interleaved_parity.rs` no longer
  lists HYPOT among the aggregates the `loss.rs` test proves.
- **Coverage lost:** the batched and tail-parity sweeps no longer reach the
  HYPOT aggregate arms through a network, and the wasm parity gate no longer
  reaches the sum-of-squares kernel. No validated network can reach that code
  now, and #832 removes it.
- **Not run:** `scripts/check_wasm_arch_parity.ts`, which needs the built
  wasm32/wasm64 bundles that CI builds on push to `Develop`; the wasm64 build;
  and the CI `version-increment` / `version-gate` jobs themselves. Their policy
  scripts were run locally with the same inputs (see Evidence). No other risk
  remains that I know of.
