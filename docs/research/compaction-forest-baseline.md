# Public forest bridge observations (Issue #776)

> **Historical harness (archived under #1087).** The capture and benchmark
> commands below require the [core checkout at `b9d1cdee23954193fd07add3e46b089439ee027f`](https://github.com/stSoftwareAU/NEAT-AI-core/tree/b9d1cdee23954193fd07add3e46b089439ee027f/scripts),
> the final pre-removal revision containing all 17 harness files. The remainder
> records the original experiment and its limitations, not current migration status.
> The retained `compact_legacy_forest.json` was last written by
> [capture-producing commit `e20102a14fcc2750f7da3406219af3ce39ced17d`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/e20102a14fcc2750f7da3406219af3ce39ced17d).
> See [result provenance](compaction-baseline.md#archived-harness-and-result-provenance)
> for the distinction between archive, recorder and measured source revisions.

Two original tests load `test/data/grq-23-forests-constants.json` (3,516,246
bytes, SHA-256 `36dcda9e779c785ecc9d50bbf53e859170bb8671a539d0e11a205f4c63cabb0a`).
The creature stays in the legacy checkout. `neat-core/tests/golden/compact_legacy_forest.json`
records the counts and refusals those tests assert.

| Capture | What the frozen helpers did |
|---|---|
| `ordering_declines_if_bridges` | `mergeRedundantConstants` then one `mergeParallelBridges` call. Constant merge leaves 2,263 exported neurons and all 24,100 synapses. The bridge call removes nothing, reload strips nothing, and 25 deterministic sine rows move no output. |
| `exactness_fixpoint_stays_forward` | `mergeParallelBridges` to a fixpoint. A loaded creature lists 2,511 inputs plus 2,538 exported neurons. The fixpoint removes no neuron and emits no backward synapse, so the synapse count stays 24,100. The original output sample uses unseeded `Math.random` and is not frozen. |

`merge_parallel_bridges` (Issue #777) does not replay either capture.
`ordering_declines_if_bridges` needs the unported `mergeRedundantConstants`, and
`exactness_fixpoint_stays_forward` needs the 3.4 MB creature that stays in the
legacy checkout. They remain observations of the TypeScript helper.

These observations are not a native bridge implementation and do not accept
issue #776. Reproduce from a clean checkout at
`60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`:

```sh
deno run -A --config ../NEAT-AI/deno.json \
  scripts/capture_legacy_compaction.ts ../NEAT-AI \
  neat-core/tests/golden/compact_legacy_forest.json forest
cargo test -p neat-core --test compact_legacy_forest
```
