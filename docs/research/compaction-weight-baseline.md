# Large-weight helper captures (Issue #776)

> **Historical harness (archived under #1087).** The capture and benchmark
> commands below require the [core checkout at `b9d1cdee23954193fd07add3e46b089439ee027f`](https://github.com/stSoftwareAU/NEAT-AI-core/tree/b9d1cdee23954193fd07add3e46b089439ee027f/scripts),
> the final pre-removal revision containing all 17 harness files. The remainder
> records the original experiment and its limitations, not current migration status.
> The retained `compact_legacy_weights.json` was last written by
> [capture-producing commit `8374e423ce6ddb70b3954c5d475f031bf20b13f3`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/8374e423ce6ddb70b3954c5d475f031bf20b13f3).
> See [result provenance](compaction-baseline.md#archived-harness-and-result-provenance)
> for the distinction between archive, recorder and measured source revisions.

Four records in `neat-core/tests/golden/compact_legacy_weights.json` capture
all four original tests in
[`SimplifyLargeWeights.ts`](https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/test/compact/SimplifyLargeWeights.ts).
All originals passed unchanged. This extends the [baseline](compaction-baseline.md)
without claiming the remaining baseline acceptance gates or changing production
compaction. GitHub closed #776 after #799; the outstanding acceptance items in
the baseline still require separate evidence.

The existing [native simplification baseline](compaction-simplify-baseline.md)
already covers these numerical shapes plus other squashes, non-finite inputs
and MCMC. It attaches a memetic record and projects graph fields for native
replay. This supplementary capture preserves the original tests without that
extra preparation, including complete wire handles and the actual serialized
no-op assertions. It does not replace or extend the native implementation.

| Capture | Observed helper result |
|---|---|
| `absolute_rescale` | The ABSOLUTE hidden neuron's bias and inbound weight fall from `1e6` to `1`; its outbound weight rises from `1e-6` to `1`. The helper returns true, maximum magnitude falls from `1e6` to `1`, and the penalty falls from `0.24975` to `0`. |
| `balanced_noop` | The IDENTITY bridge with bias `0.25` and weights `1.5` / `-0.75` returns false and preserves its actual JSON string. |
| `tanh_refusal` | The same imbalanced numbers as the first input, with TANH instead of ABSOLUTE, return false and preserve the actual JSON string. |
| `empty_penalty` | A raw export with zero input/output widths and empty arrays yields penalty zero. No rewrite or normalization is called. |

## Preparation and recorded boundaries

The first three originals explicitly call `normaliseCreatureExport` before
`simplifyLargeWeights`. The recorder retains the raw literal in `input` and
snapshots the normalized graph in `before`. It records the actual return value,
mutated graph, magnitudes, penalties and both `JSON.stringify` strings. No
`Creature.fromJSON`, whole-creature compactor or activation call is involved.
The helper receives no MCMC temperature; `mcmcTemperature: null` records that
omission, rather than an explicit null argument.

The empty case calls only `calculateWeightBiasPenalty` on its raw literal.
It is not loaded as a valid executable creature. This keeps the original
zero-width penalty boundary visible instead of normalizing it away.

## Verification and limits

The integrity test independently expects the rescaling factor
`sqrt(1e6 / 1e-6) = 1e6`: divide bias and inbound weight, multiply outbound
weight. It compares the complete graphs and canonical endpoint handles.
No-op cases require actual serialized equality, including member order, as
well as graph equality. Input literals and original test names were separately
compared with the frozen source declarations.

The penalty averages legacy magnitude costs over the two weights and two
biases. For the imbalanced inputs, two magnitudes contribute
`0.999 * log10(1e6) / 12`, giving the mean `0.24975`; magnitudes at most one
contribute zero. The balanced input costs `0.999 * log10(1.5) / 12 / 4`.
The Rust recomputation allows eight machine epsilons for floating-point formula
rounding. This is not a new activation, rewrite or consumer acceptance tolerance.
The penalty is not measured fitness or an authoritative scorer result.

The new test failed before fixture generation and passed after it. Eleven
independent corruptions were rejected and restored: each rescaled quantity,
penalty, balanced return flag, TANH graph, serialized member order, empty
penalty and preparation, endpoint handle, and input squash. All existing
capture modes and this new mode regenerate byte-for-byte.

These are **capture integrity checks, not native rewrite or activation parity**.
The originals do not measure activation outputs, MCMC behavior or memetic
cleanup. Other supported squashes and broader large-weight cases remain open.

```sh
deno run -A --config ../NEAT-AI/deno.json \
  scripts/capture_legacy_compaction.ts ../NEAT-AI \
  neat-core/tests/golden/compact_legacy_weights.json weights
cargo test -p neat-core --test compact_legacy_weights
```

The shared source guard requires clean tracked sources at the frozen revision.
Run the unchanged originals there with `deno test -A test/compact/SimplifyLargeWeights.ts`.
