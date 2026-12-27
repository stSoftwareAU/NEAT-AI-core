# Export-clone boundaries (Issue #776)

> **Historical harness (archived under #1087).** The capture and benchmark
> commands below require the [core checkout at `b9d1cdee23954193fd07add3e46b089439ee027f`](https://github.com/stSoftwareAU/NEAT-AI-core/tree/b9d1cdee23954193fd07add3e46b089439ee027f/scripts),
> the final pre-removal revision containing all 17 harness files. The remainder
> records the original experiment and its limitations, not current migration status.
> The retained `compact_legacy_clone.json` was last written by
> [capture-producing commit `0b271231a8aea2e5d3139140f95ee93ef97f7c23`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/0b271231a8aea2e5d3139140f95ee93ef97f7c23).
> See [result provenance](compaction-baseline.md#archived-harness-and-result-provenance)
> for the distinction between archive, recorder and measured source revisions.

The two records in `neat-core/tests/golden/compact_legacy_clone.json` capture
both original tests in
[`test/compact/CloneCreatureExport.ts`](https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/test/compact/CloneCreatureExport.ts).
The recorder calls the frozen `cloneCreatureExport`; it implements no clone
policy. This supplements the [test matrix](compaction-test-matrix.md), rule U,
and does not establish native compaction parity or complete the remaining
family acceptance gates.

| Original case | Preparation and observed boundary |
|---|---|
| Mutation isolation | Normalize the original tagged two-neuron/two-synapse export, then clone it. The neuron/synapse arrays, each neuron/synapse object, and the first neuron's and synapse's tag arrays are distinct references. Set the clone's first bias and weight to `999` and append the original `added=on-clone` tag. The source remains unchanged. |
| Minimal optional fields | Normalize the original one-output/one-edge export, then clone it. `forwardOnly`, `semanticVersion`, `memetic` and top-level `tags` read as `undefined`; the clone retains one neuron, one synapse and weight `1`. |

Each record retains the raw literal, normalized source and clone before mutation,
and both objects afterward. Normalization adds signed handles: input `0`, hidden
`1775329651` and output `-1` in the tagged case. The clone preserves these handles
and every UUID endpoint. No creature loader, activation or compaction pass runs.

## Identity and assertion coverage

JSON cannot preserve reference identity or `undefined`. The recorder evaluates
the original identity comparisons and optional-field reads on the **live helper
result**, before snapshots are serialized. `fresh` contains those comparisons;
`undefinedOptionalFields` contains the four `=== undefined` results. Missing
JSON fields alone are not the evidence for either observation.

The integrity test checks the complete expected raw graphs, prepared graphs,
source preservation and the three expected clone mutations. It checks the
recorded reference comparisons and optional-field observations, alongside unique
signed neuron IDs and endpoint consistency. The raw input literals and test
names were also independently compared with the original source declarations.

The first original's scalar fields, optional values and array lengths are
covered by whole-graph equality; its eight individual reference comparisons are
recorded explicitly (two arrays, four element objects and two tag arrays). Its
three post-mutation source assertions are covered by equality with the complete
pre-mutation source. The second original's four `undefined` assertions are
recorded explicitly, and its length/weight assertions are covered by the full
minimal graph. These are the two selected tests' assertions, not an exhaustive
clone implementation contract.

Both unchanged originals passed. The new test failed before capture generation,
then passed with the captures. Nineteen independent fixture corruptions were
rejected, with the valid fixture passing before and after: source bias, weight
and tags; omitted clone bias/tag mutations; endpoint and input drift; an invented
optional field and test name; each of six reference-comparison categories; and
each of four undefined-field observations. All existing capture modes and the
new mode regenerate byte-for-byte.

## Limits

These are **capture integrity checks**, not Rust reference-identity tests.
The original helper copies tag arrays shallowly; these tests do not mutate the
tag objects themselves. They do not exercise nested memetic copying, typed
synapses, unknown fields or `Creature.shallowClone()`. The optional-field checks
do not distinguish an absent property from an own property holding `undefined`.
No stronger isolation or ownership guarantee is inferred from these records.

```sh
deno run -A --config ../NEAT-AI/deno.json \
  scripts/capture_legacy_compaction.ts ../NEAT-AI \
  neat-core/tests/golden/compact_legacy_clone.json clone
cargo test -p neat-core --test compact_legacy_clone
```

The shared source guard requires clean tracked sources at the frozen revision.
Run the unchanged originals there with `deno test -A test/compact/CloneCreatureExport.ts`.
