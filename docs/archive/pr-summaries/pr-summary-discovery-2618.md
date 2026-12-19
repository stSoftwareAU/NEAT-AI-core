# PR Summary — stSoftwareAU/NEAT-AI-Discovery#2618

## Summary

**Before:** two arms of `apply_squash` (`neat-compact-f32/src/squash.rs`) turned
a non-finite pre-activation into an ordinary finite value. `Softsign` computed
`x / (1 + |x|)`, which is `inf / inf` = NaN for `x = ±inf` and NaN for NaN, and
then clamped with `y.max(-limit).min(limit)`; `f32::max` returns the non-NaN
operand, so all three inputs came out as `-limit` (`-0.98999995`), and
`SOFTSIGN(+inf)` had the wrong sign. `Square` clamped with
`(x * x).min(SQUARE_OUTPUT_CLAMP)`, so NaN came out as `1e6`. The lane kernel
`softsign_lanes` (`neat-core/src/squash_simd.rs`) carried its own copy of the
same formula and clamp, so the batched scorer did the same. Discovery now gets
these values from core, so a caller that drops bad samples with `is_finite()`
no longer sees them.

**After:** an infinite input saturates by its sign and NaN stays NaN.
`SOFTSIGN(+inf) = +limit`, `SOFTSIGN(-inf) = -limit`, `SOFTSIGN(NaN) = NaN`;
`SQUARE(±inf) = 1e6` (unchanged), `SQUARE(NaN) = NaN`. Every finite input gives
the same bits as before: `clamp` and `max().min()` agree on every non-NaN value,
and the infinite branch only runs for `±inf`. This matches `Cube`, `HardTanh`
and `Relu6`, which already saturate `±inf` and keep NaN.

**How:** a new `#[doc(hidden)] pub fn softsign` in `neat-compact-f32` owns the
formula, as `isru` and `bent_identity` already do (#836). It takes the
quotient's limit `x.signum()` for an infinite input and clamps with `clamp`,
which keeps NaN. `apply_squash` and `softsign_lanes` both call it, so the second
copy of the formula is gone and the lane path matches the scalar path bit for
bit, non-finite lanes included. `Square` clamps with `clamp(0.0, 1e6)` instead
of `min(1e6)`; `x^2` is never negative, so the lower bound only states the
range. The `Softsign` and `Square` variant docs now say what happens to
non-finite input. No signature changed; the new function is additive.

Part of stSoftwareAU/NEAT-AI-Discovery#2618 (Discovery still needs a pin bump
and its own test).

## What a consumer sees

- `apply_squash` / `squash_x4` / `squash_x8`: the values above.
- Network outputs (`CompiledNetwork::activate`, `score_records_flat`): the
  squash is followed by `apply_limit_range`, which maps NaN to its documented
  safe default `0`. So a Softsign neuron fed `+inf` now outputs `+0.98999995`
  (was `-0.98999995`), and a Softsign or Square neuron fed NaN now outputs `0`
  (was `-0.98999995` and `1e6`).
- NEAT-AI's TypeScript `squash` wrapper (`src/wasm/ActivationMethods.ts`) maps
  a non-finite input to `0` before calling core, and its `EdgeCases.ts` test
  pins "every scalar squash but StdInverse squashes a non-finite input as
  `squash(0)`". It never passes a non-finite value to core, so it is
  unaffected. That host guard is also what the old TypeScript `SOFTSIGN` and
  `SQUARE` classes did (`if (!Number.isFinite(x)) return 0`, last seen at
  NEAT-AI `bcf7107e3f` and `cbfdc0b8e5`). Discovery's pre-#2611 local formulas
  returned NaN for SOFTSIGN at `±inf`/NaN, `+inf` for SQUARE at `±inf` and NaN
  for SQUARE at NaN.

## Evidence

New file `neat-core/tests/squash_non_finite_softsign_square.rs`, eight tests.
No expected value comes from the kernel under test. The Softsign bound is
derived on its own as the largest f32 whose f64 value is below the JS `0.99`
bound (a loop stepping down from `0.99_f32`). The Square ceiling is the
literal `1e6` from #2151. Finite values are worked out by hand (`0.5 / 1.5 =
1/3`, `-3 / 4 = -0.75`, `3^2 = 9`).

- `softsign_saturates_an_infinite_input_by_its_sign`, `softsign_propagates_nan`,
  `square_saturates_an_infinite_input_at_the_output_ceiling`,
  `square_propagates_nan`: the scalar contract.
- `softsign_infinity_agrees_with_the_largest_finite_input` and
  `finite_softsign_and_square_values_are_unchanged`: guards that the finite
  curve, `-0.0`, and saturation of large finite inputs did not move.
- `batched_softsign_lanes_match_the_non_finite_contract_in_every_lane`:
  `squash_x8` and both halves through `squash_x4`, with `+inf`, `-inf` and NaN
  at different lane positions among finite lanes. The oracle is the literal
  values, not `apply_squash` (oracle rule 1).
- `network_outputs_saturate_infinite_pre_activations_by_sign`: a one-neuron
  network through `activate` and through `score_records_flat` over 13 records
  (8-record block, 4-record block and scalar tail), for both squashes.

Red first, on the base source: 5 of the 8 failed
(`softsign_saturates_…` got `-0.98999995` for `+inf`, `softsign_propagates_nan`
got `-0.98999995`, `square_propagates_nan` got `1000000`, the lane test and the
network test). The 3 that passed are the guards plus `Square(±inf) = 1e6`,
which was already right.

Mutation sweep on the fix. Each mutation was applied alone, the new file and
`neat-core/tests/squash.rs` were run, and the mutation was reverted:

| Mutation | Tests that went red |
| --- | --- |
| M1 helper: `clamp` back to `max(-limit).min(limit)` | `softsign_propagates_nan`, lane test, network test |
| M2 helper: drop the infinite branch | `softsign_saturates_…`, lane test, network test |
| M3 helper: infinite branch returns `1.0` (sign ignored) | `softsign_saturates_…`, lane test, network test |
| M4 scalar site: `apply_squash` arm back to the old inline formula | `softsign_saturates_…`, `softsign_propagates_nan`, network test |
| M5 lane site: `softsign_lanes` back to the old inline formula | lane test, network test |
| M6 Square: `clamp` back to `min` (the base) | `square_propagates_nan`, network test |
| M7 Square: drop the ceiling | `square_saturates_…`, `finite_…_unchanged`, network test, and `squash.rs::test_square_clamped_f32` |

M4 and M5 show that the tests reach both former copies of the formula
separately (oracle rule 2).

Cost: one extra compare and select per lane on the Softsign lane path. A
standalone release-mode micro-benchmark of the 8-lane kernel (old formula
against the new helper, 20M calls, 3 runs) measured about 296 ms against
317 ms, roughly 7%, for that kernel alone. The `hot_paths` Criterion bench
was not run.

## Not changed, deliberately

- The deliberate finite returns of `Selu`, `Softplus`, `Exponential`,
  `LogSigmoid` and `Tan`, which match the TypeScript originals.
- `derivative.rs` and `unsquash.rs`: their Softsign and Square arms do not share
  this clamp.
- `compact_orphan_activation.rs` (`orphan_bias_activation`, the legacy f64
  bias-only port): its caller validates that the bias is finite, and its
  Softsign arm already uses `clamp`.

## Open question (not decided here)

There is no single non-finite policy across the squash family. A survey of
`apply_squash` at `+inf` / `-inf` / NaN after this change:

- Saturate by sign and keep NaN: `Tanh`, `Logistic`, `HardTanh`, `ArcTan`,
  `BipolarSigmoid`, `Cube`, and now `Softsign` and `Square`.
- Turn NaN into a value: `Relu`, `Sqrt` and `Step` give `0`, `Bipolar` gives
  `-1`.
- Give NaN at an infinite input whose limit exists: `Isru` at `±inf`, and
  `Swish`, `Mish`, `Gelu` and `BentIdentity` at `-inf`.
- Fixed finite sentinels for every non-finite input, matching TypeScript:
  `Selu`, `Softplus`, `Exponential`, `LogSigmoid`, `Tan`.

NEAT-AI's host maps every non-finite input to `squash(0)`. Whether core should
adopt one family-wide rule is a separate decision.

## Test Plan

- [x] New tests red on the base source, green after the fix.
- [x] `cargo +1.99.0 test --workspace`: 188 suites, 2548 passed, 0 failed.
- [x] `cargo +1.99.0 fmt --all -- --check`, `clippy --workspace --all-targets
  --all-features -- -D warnings`, `check --workspace --all-targets
  --all-features`, `test --workspace --lib --tests --all-features`, `test
  --workspace --doc --all-features`: clean.
- [x] `./quality.sh`: shellcheck clean. In bats, six tests fail
  (`bump_deps.bats`: "a Cargo.lock that cannot be restored fails the run loud";
  `runlib.bats`: five rustup-bootstrap tests). Those six fail the same way on an
  untouched `Develop` checkout in this environment, and this PR changes no
  shell. Because `quality.sh` stops at the bats step, the rest of its steps were
  run by hand: deno check, lint and fmt, the Mermaid, parity, supply-chain and
  orphan-containment Deno tests, `lockfile-freshness.sh --check`, and the
  cargo steps above. All passed. `cargo deny`, `codespell` and `cargo upgrade`
  are not installed here, so they were not run; CI runs `cargo deny`.
- [ ] `cargo check -p neat-core --target wasm32-unknown-unknown`: not run, the
  wasm32 target is not installed here. The change touches no `cfg(wasm)` code.
