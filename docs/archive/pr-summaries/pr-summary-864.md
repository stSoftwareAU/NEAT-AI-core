# PR summary — Issue #864

## Summary

`fold_identity_chain` (step 2 of Safe `compact_creature`) now also folds a
hidden IDENTITY relay fed directly by an observation input (`input-N`). It does
so only for a subset where the fold is provably bit-exact: inbound weight
exactly ±1, relay bias ±0, and a consumer bias that is not `-0` in `f32`. Every
existing guard still applies, and the fold is refused when any synapse already
runs from that input to the consumer.

The merged edge `w_in·w_out` replaces the outgoing edge in its slot, and the
consumer bias is left untouched. Folds from a listed source behave exactly as
before. The Ockham collapse cases are restored as shared core fixtures. Each one
either folds bit-exactly or is refused. Every numeric refusal (non-zero bias,
doubling, parallel edge) has a literal counterexample showing the algebraic
rewrite would change the output. The fan-in/fan-out and aggregate refusals are
structural: they rest on the growth and aggregate guards, not on a
counterexample.

The findings for Ockham are written up below under "Findings for
stSoftwareAU/NEAT-AI-Ockham#295". Because they use the full cross-repository
reference, raising this PR puts a link to them on #295's timeline. Cutting the
`v0.30.0` release and moving Ockham's pin can only happen after merge (see
Acceptance Criteria). Part of #864.

## Spec

### Intent and Rationale

- Ockham's old exact cleanup collapsed input-fed relays; core v0.27.x kept them.
  The issue asks for a provably safe equivalent in the shared primitive, not an
  Ockham rule.
- PR #865 showed that admitting every input-fed relay is wrong: the relay's
  overflow clamp and its subnormal rounding are observable. So the subset is
  chosen where the relay is the identity map. With weight ±1 and bias ±0, the
  relay's value is exactly `±x` for every finite `x`, so the consumer's term
  `w_out·relay` and the merged term `(±w_out)·x` are the same `f32` product.
- Putting the merged edge in the outgoing edge's slot keeps the consumer's
  summation order. That makes the result independent of the kernel: scalar, SIMD
  lanes or FMA. Only the sign of a zero term can differ, and that changes a sum
  only when the accumulator starts at `-0`, hence the `-0` consumer-bias
  refusal.

### Essential Design Decisions

- **Domain:** the fold is bit-exact for every **finite** observation. A NaN or
  infinite observation is outside the contract, because the relay's limit maps
  NaN to 0 and ±inf to ±`f32::MAX`. The zero-weight prune already makes this
  assumption when it drops a `0·x` input edge.
- **Shapes left refused, each with a counterexample:** the non-zero-bias relay,
  the doubling relay (weight 2), an existing parallel edge and fan-in or fan-out
  relays. Only one-in/one-out relays fold, so each fold removes one neuron and
  one net synapse and growth never increases.
- **TypeScript parity:** folds from a listed source still append the merged edge
  at the end and add `w_out·b` to the consumer bias. Only the observation path
  places the edge in its slot and leaves the bias untouched.
- **Versioning:** this is treated as a documented runtime behaviour change. It
  is marked breaking (`feat(compact)!`) and recorded as `0.30.0` in the
  breaking-change log. That log's completeness check then needed entries for the
  unrecorded 0.28.0 and 0.29.0, so both were added from their GitHub history.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@3400978ec89a — since
  2026-12-01T05:15:57Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. PR #865 (merged
  before that record) added the boundary probes and kept #864 open for "a proved
  safe extension and the remaining original Ockham cases". This PR is that
  extension, and those probes stay green.
- Ockham #295 is closed and Ockham PR #297 is merged; Ockham's `canonical.rs`
  already calls core `compact_creature`.
- Through `compact_creature`, the later cleanup step re-orders synapses for
  every creature it processes, which is pre-existing behaviour. The bit-exact
  claim therefore covers the fold itself, which the tests compare bitwise
  through `CompiledNetwork::activate`.

## Evidence

Backend-only change. The tests below are the evidence.

```mermaid
flowchart LR
    R["relay: hidden IDENTITY<br/>1 in, 1 out"] --> S{"source listed?"}
    S -- yes --> L["TypeScript rule:<br/>append w_in·w_out at end,<br/>consumer bias += w_out·b"]
    S -- "no: input-N" --> C{"N < width, w_in = ±1,<br/>relay bias ±0,<br/>consumer bias ≠ -0,<br/>no input→consumer edge"}
    C -- no --> K["refused, unchanged"]
    C -- yes --> O["merged edge in the outgoing slot,<br/>consumer bias untouched"]
```

Downstream check: in a scratch `git clone` of NEAT-AI-Ockham at `47d9a5f`,
neat-core was patched to this branch (`cargo update -p neat-core` plus a
`[patch]` override, resolving neat-core 0.29.0 from this checkout).

- **Tests:** `cargo test -p neat_ai_ockham` passed every target with 0 failures:
  the lib suite (778 passed, the same count as at the pinned v0.27.8), every
  integration-test target including `additivity_bench` (22), the
  `connection_budget` example tests and the doctests.
- **Benchmark:** `cargo run --release --example exact_cleanup_bench` (Ockham's
  benchmark of core `compact_creature` through `canonicalise`) ran at the pinned
  v0.27.8 and again on this branch. Both removed the same structure, with no
  rewrite rolled back: hidden↓ 25 / 100 / 250 / 500 and growth↓ 30 / 120 / 300 /
  600. Its input-fed relays carry weight 0.5, outside the exact subset, so they
  stay as the benchmark's control. Pass times were 6.8 / 37.7 / 191.3 / 631.7 ms
  pinned against 7.9 / 31.1 / 248.8 / 640.6 ms on this branch. These are
  indicative only, from one run each on a shared, parallel host.
- **Unit-weight variant:** with only the relay weight changed to 1.0 in the
  scratch copy, hidden↓ became 26 / 101 / 251 / 501 and growth↓ 31.1 / 121.1 /
  301.1 / 601.1, again with no rollback. Exactly one relay per creature folds.
  Every relay in that fixture runs from `input-0` to `output-0`, so the first
  fold creates the direct edge, and the parallel-edge refusal then blocks the
  rest.
- **Stale Ockham comment:** the benchmark's doc comment says core "never folds
  an input-fed relay". On this branch that holds only outside the exact subset.
  That file lives in Ockham, so this run cannot change it.

Issue numbers cited: #864 (this issue), #865 (input relay overflow/underflow
boundaries), #829 (deprecate HYPOT and HYPOTv2), #884 (its phase-1 PR), #888
(signature-merge milestone), #896 (HYPOT removal milestone rollup),
stSoftwareAU/NEAT-AI-Ockham#295 and stSoftwareAU/NEAT-AI-Ockham#297 (compaction
migration 4B).

## Findings for stSoftwareAU/NEAT-AI-Ockham#295

This section is the write-back for stSoftwareAU/NEAT-AI-Ockham#295, the
compaction migration that stSoftwareAU/NEAT-AI-Ockham#297 merged.

- **What core now folds:** a hidden IDENTITY relay fed directly by `input-N`,
  with one inbound and one outbound edge, inbound weight exactly ±1, relay bias
  ±0, a consumer bias that is not `-0`, and no existing edge from `input-N` to
  the consumer. The result is bit-exact for every finite observation.
- **What core still refuses, and why:** each numeric refusal has a literal
  counterexample in `neat-core/tests/compact_input_relay_fold.rs`. The
  structural refusals (the last two bullets) carry none.
  - Non-zero relay bias (0.5, in 2, out 3): at x = 1e-8 the relay graph gives
    1.5 but the algebraic fold gives 1.5 + 2^-23.
  - Doubling relay (in 2): with output bias -`f32::MAX` and x = `f32::MAX`, the
    relay clamps 2·MAX to MAX and gives 0, but the direct edge gives `f32::MAX`.
  - Parallel direct edge: at x = 2^-149 the relay graph gives 2^-149, but the
    merged weight-1.5 edge gives 2^-148.
  - Fan-in and fan-out relays: only one-in/one-out folds, so growth never
    increases. The test checks that the Safe result keeps the outputs unchanged
    and does not grow.
  - Aggregate consumer: an aggregate reads each input on its own.
- **Recursive composition:** input → r1 → r2 → output (weights 1, -1, 2.5) folds
  in two steps to one edge of weight -2.5.
- **Ockham impact:** Ockham's tests passed (lib suite 778, the same count as at
  the pinned v0.27.8) with neat-core patched to this branch. On
  `exact_cleanup_bench` the removed structure was unchanged and nothing was
  rolled back. That benchmark's input relays have weight 0.5, so they fall
  outside the exact subset. The benchmark's doc comment ("never folds an
  input-fed relay") is now true only outside that subset. Ockham's
  score-adoption guard is untouched.
- **Full write-up:** `docs/research/compaction-ockham-collapse-assertions.md`,
  section "Exact observation-fed subset (#864)".

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — "publish through normal release pins" — evidence: `RELEASING.md`
  (`0.30.0` breaking-change entry), `feat(compact)!` commit `01706fa`,
  `.github/workflows/release.yml` — reviewer: partial — reason: the normal path
  is set up (CI bumps 0.29.0 to 0.30.0 on the PR and `release.yml` tags
  `v0.30.0` on merge), but nothing is published before merge, and moving
  Ockham's `neat-core` pin is an Ockham-side step this run cannot take.
- **partial** — "link findings back to #295" — evidence: this summary's
  "Findings for stSoftwareAU/NEAT-AI-Ockham#295" section and
  `docs/research/compaction-ockham-collapse-assertions.md` ("Exact
  observation-fed subset (#864)") — reviewer: partial — reason: raising this PR
  adds a cross-reference on #295's timeline that links to these findings. The
  findings are not posted on #295 itself, because this run's `gh` guard allows
  writes only to NEAT-AI-core.

## Test Plan

- New: `neat-core/tests/compact_input_relay_fold.rs`, 15 tests.
  - **Folds:** unit and negated-unit relays fold with bitwise-identical outputs
    over a finite probe set (±0, subnormals, ±`f32::MAX`, 1e±30). The Safe entry
    point and the JSON boundary return the same creature.
  - **Slot and index:** `the_merged_edge_keeps_the_consumers_summation_slot` and
    `the_observation_width_and_index_are_preserved` (a 3-input creature, relay
    on `input-2`).
  - **Refusals:** `an_observation_outside_the_declared_width_is_not_folded`. The
    Ockham shapes (non-zero bias, doubling, parallel edge, fan-in/fan-out) are
    refused with literal counterexamples. The recursive chain composes in two
    folds to one edge of weight -2.5.
  - **Kept guards:** ordering, aggregate consumer, IF-condition reachability,
    `-0` consumer bias and an existing typed edge each block the fold, each
    beside an allowed control where one applies.
  - **Red run before the source change:** 8 failed (the fold-expected tests and
    controls returned `removed_neuron: None`, or the later relay) and 7 refusal
    tests passed. After the change, all 15 pass.
- Edited: `neat-core/tests/compact_identity_chain.rs`.
  - Nine tests (`only_one_relay_folds_per_call`, the IF-condition, threshold,
    StdInverse, Exponential, LogSigmoid and TAN tests, and the helpers
    `threshold_consumer`/`jump_consumer`) wired `input-0 → a` at weight 1.0 with
    `a` at bias 0. That made `a` an exact observation relay, so their controls
    saw `a` fold before `b`. The weight is now 1.5, as `chain()` already uses,
    so they still exercise `b`'s listed-source fold.
  - Their refusal assertions are unchanged. Their derivations evaluate at x = 0,
    so the weight does not affect them. Only the expected rows
    `("input-0", "a", 1.0)` became `1.5` in `only_one_relay_folds_per_call`.
  - `a_relay_fed_directly_by_an_input_is_not_folded` keeps its assertions. Its
    message now names the real reason: inbound weight 1.5 is not ±1.
- Edited header only: `neat-core/tests/compact_input_relay_boundaries.rs`. Both
  tests are unchanged and pass.
- `./quality.sh < /dev/null` on the final code head: passed ("All quality checks
  passed!"). That covers fmt, clippy, the workspace tests including the new
  file, the bats suites and the release build.
- `cargo check -p neat-core --target wasm32-unknown-unknown`: not run to
  completion. The toolchain here lacks the wasm32 `std`
  (`E0463: can't find
  crate for std`). No wasm-specific code changed.

Not checked: execution of a WASM artefact, and a benchmark timing comparison on
a quiet machine. The fold's exactness is shown through
`CompiledNetwork::activate` and argued for the batched/SIMD kernels; it is not
exercised through them.

Part of #864.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
