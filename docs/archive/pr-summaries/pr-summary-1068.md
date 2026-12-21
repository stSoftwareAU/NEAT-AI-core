# PR Summary — #1068, export the score formula through the WASM ABI (NEAT-AI#4303)

## Summary

**Before:** core owns NEAT-AI's score formula (`neat-core/src/score.rs`: `value_penalty`, `magnitude_penalty`, `calculate_score`, `complexity_penalty`, `MAGNITUDE_COST`; `neat-core/src/magnitude_penalty.rs`: `mean_magnitude_penalty`), but `wasm_exports.rs` exported none of it. NEAT-AI's `src/architecture/Score.ts` therefore still carries its own TypeScript copy, kept in step by "must stay identical" comments. That blocks stSoftwareAU/NEAT-AI#4303 (vendor a bundle with the exports) and stSoftwareAU/NEAT-AI#4304 (replace the TypeScript maths with WASM calls).

**After:** six wasm-bindgen exports, each one `map_err` over a native function, and each refusal a thrown JS `Error` carrying core's message (no sentinel values):

| JS export | Signature | Native function behind it |
|---|---|---|
| `value_penalty` | `(value: number) => number` | `score::value_penalty` (throws on negative or non-finite) |
| `magnitude_penalty` | `(value: number) => number` | `score::magnitude_penalty` (sign ignored, infinities clamped to 2^53-1, throws on NaN) |
| `mean_magnitude_penalty` | `(values: Float64Array) => number` | `magnitude_penalty::mean_magnitude_penalty` (non-finite skipped, 0 when none; never throws) |
| `sum_magnitude_penalties` | `(weights: Float64Array, biases: Float64Array) => number` | new `score::sum_magnitude_penalties` (throws on NaN) |
| `calculate_score` | `(error, hidden_neuron_count, synapse_count, squash_complexity_penalty, mean_value_penalty, growth_cost: number, semantic_version?: string) => number` | new `score_wire::calculate_score_from_parts` over `score::calculate_score` |
| `magnitude_cost` | `() => number` | `score::MAGNITUDE_COST` (100) |

**How:**

- `score::sum_magnitude_penalties` starts at `0.0` and adds every weight's penalty, then every bias's, left to right: the order of TypeScript `sumOfValuePenalties`, so the cached sum keeps its bits.
- `score_wire::calculate_score_from_parts` builds a `ScoreComponents` from the cached parts and calls core's `calculate_score`, so the formula keeps one owner. Core's arithmetic order already matches TypeScript `calculateScore` exactly: `h*g + s*g/10 + sq*g/100 + m*g*MAGNITUDE_COST`, then `1 - error - complexity - version`, with the 1e-6 version penalty unless the version starts with `4.`.
- At the JS boundary it is stricter than TypeScript in two places, both fail-loud:
  - The counts arrive as JS numbers. Each must be a whole number in `0..=2^53-1` that fits a `usize`; otherwise `InvalidCount`. A `u32` parameter would have truncated or wrapped silently.
  - `squash_complexity_penalty`, `mean_value_penalty` and `growth_cost` must be finite and at least 0; otherwise `InvalidTerm`. NEAT-AI's `costOfGrowth` option already has minimum 0.
- The error itself is refused by `calculate_score` (`AverageErrorNaN`, `NonFiniteAverageError`, `NegativeAverageError`).
- `magnitude_penalty` and `mean_magnitude_penalty` follow the same per-value rule: `magnitude_penalty.rs` delegates to `score::magnitude_penalty`. The `magnitude_penalty` export uses `score::magnitude_penalty`, so its NaN message is `magnitude penalty of non-finite value NaN`.
- `scripts/wasm64_bundle_gate.ts` now requires all six exports in both the `_bg.wasm` and the glue, and `tests/wasm64_bundle_gate_test.ts` pins that.
- AGENTS.md has a layout bullet for the new surface.
- The change is additive: new public items only, so it takes a patch bump, applied by the `version-increment` job.

Differences from TypeScript, for NEAT-AI#4304 to record:
- TypeScript `valuePenalty` asserts `value <= Number.MAX_SAFE_INTEGER`; core's `value_penalty` does not. `magnitudePenalty` clamps first, so no score changes.
- TypeScript `calculateScore` asserts `score <= 1`. Core only `debug_assert!`s it. At this boundary, the non-negative cost-term check is what guarantees `score <= 1`.
- The two count and cost-term checks above are stricter than TypeScript.
- `log10` runs in Rust's wasm libm rather than V8's `Math.log10`. NEAT-AI's `FullCorpusScoreFixture.ts` is the bit-level gate for that once the bundle is vendored.

## Test Plan

- [x] TDD: `neat-core/tests/score_wasm_abi.rs` (18 tests) was written first and failed to compile against Develop (no `sum_magnitude_penalties`, no `score_wire`), then went green.
- [x] The oracles are the TypeScript arithmetic transcribed with literal numbers, never a call into core. The sum fixture uses powers of ten, whose `log10` is exact.
  - The sum fixture and the score fixture are each asserted order-sensitive, so a reordered sum cannot pass by coincidence: biases-first and reversed sums differ in bits; a reversed complexity sum and `1 - (e + c + v)` change the score's bits.
- [x] Error paths for every export: negative, infinite and NaN for `value_penalty`; NaN for `magnitude_penalty`; NaN in either slice for `sum_magnitude_penalties`; NaN, negative and infinite error for `calculate_score`, plus negative, fractional, NaN, infinite and 2^53 counts and negative or non-finite cost terms. Each pins the message the JS `Error` carries.
- [x] Mutation evidence: each mutation below was applied alone, killed by the named test, and reverted.
  - sum biases before weights: `sum_magnitude_penalties_adds_weights_then_biases_bit_for_bit`
  - sum drops biases: 4 tests
  - sum swallows NaN, in the weights or in the biases: `sum_magnitude_penalties_refuses_nan_in_either_slice`
  - complexity terms reversed: the two bit-for-bit score tests. This mutation survived the first fixture, where the complexity bits changed but the score's did not, so the fixture was replaced.
  - `1 - (e + c + v)`: `every_other_version_pays_the_version_penalty_bit_for_bit`
  - version prefix `4` without the dot: the same test
  - count with no whole-number, no lower-bound or no upper-bound check: `a_count_that_is_not_a_whole_non_negative_number_is_refused`
  - cost term allowing negatives or non-finite values, and `growth_cost` left unchecked: `a_negative_or_non_finite_cost_term_is_refused`
  - squash and mean arguments swapped: 4 tests
  - hidden and synapse counts swapped: 3 tests
  - the synapse count reporting the wrong name: the count test
  - `MAGNITUDE_COST = 10`: 3 tests
  - mean keeping infinities: `mean_magnitude_penalty_of_a_slice_skips_non_finite_values`
  - `"calculate_score"` dropped from `REQUIRED_WASM_EXPORTS`: the new bundle-gate test
- [x] The wasm shims cannot run under `cargo test`. They were compile-checked and clippy-checked natively in a scratch copy with the wasm cfg removed and `wasm-bindgen` as a native dependency. No wasm32 target is installed locally; CI's `wasm-score-verified-parity` job builds the real wasm32 and wasm64 bundles, and `wasm-bundle.yml` publishes `wasm-bundle-<sha>` on merge to Develop as before.
- [x] `cargo +1.99.0 fmt --all -- --check`, `clippy --workspace --all-targets [--all-features] -- -D warnings`, `test --workspace` (194 binaries green), doctests, `cargo doc -D warnings`, release build.
- [x] `./quality.sh` steps: the bats suite has the 6 failures already present on untouched Develop (`bump_deps.bats` 176, `runlib.bats` 631/641/642/643/648), and `cargo-deny` and `codespell` are not installed here. Every other step passed when run by hand: `deno check`/`lint`/`fmt`, the mermaid, parity, supply-chain and orphan gates, `lockfile-freshness --check`, and the f32 isolation check.

Part of stSoftwareAU/NEAT-AI#4303, and unblocks stSoftwareAU/NEAT-AI#4304. NEAT-AI vendors the `wasm-bundle-<sha>` of this PR's merge commit.
