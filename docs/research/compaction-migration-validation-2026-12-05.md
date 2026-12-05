# Compaction migration validation, 2026-12-05

These are local development results for canonical core
[`7b171c1d4e3d`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/7b171c1d4e3ded6ac29fc9afebda34a1161e9388)
and the preflight-enabled TypeScript retirement working tree. They do not
establish acceptance of a published core release or released consumer pins.
[Raw timings, runtime versions, fixture and bundle hashes, counts and scores](compaction-migration-measurements-2026-12-05.json)
are retained with this document; checkout paths in that record are historical
local paths, not portable dependencies. The local bundle marker was
`local-compaction-preflight`.

## Main public compaction path

The same-host comparison called public `compactCreatureVariants(creature, false)`
on `productionScaleCreature(1910)` from NEAT-AI's public benchmark helper. Each
run reset the seeded generator, loaded a fresh copy of the same input, and
checked that the original was unchanged and candidates were deterministic.
The timed region includes the compaction adapter, WASM transport and candidate
hydration, but excludes initial input construction and WASM initialization.
Both sides used Deno 2.9.8 and the same 5,292 listed neurons / 87,096 synapses.
One warmup preceded three measured runs; competing build/test jobs were paused.

| Implementation | Warmup (s) | Measured runs (s) | Median (s) |
| --- | ---: | --- | ---: |
| Legacy TypeScript | 11.969 | 9.818, 9.504, 10.282 | 9.818 |
| Canonical Rust/WASM64 | 7.302 | 6.935, 6.449, 6.570 | 6.570 |

The observed median speedup was **1.494×**, a **33.08% latency reduction** on this
host and fixture. Earlier contended runs and intermediate implementations were
slower; they are not substituted for this quiet comparison. This is not a claim
about every graph size or host.

Safe and aggressive graph JSON matched the earlier canonical variants snapshot
exactly after the performance changes. Safe retained 4,333 listed neurons and
69,834 synapses; aggressive retained 4,331 and 69,620. The legacy aggressive
candidate had a different shape, so this is not a claim that all aggressive
legacy JSON is identical. Canonical behavior, frozen regressions and scorer
acceptance were checked separately.

The real native scorer processed 32 deterministic synthetic MSE records:

| Candidate | Score | Synapses |
| --- | ---: | ---: |
| Original | -14.375502682875526 | 87,096 |
| Safe | -14.375233601334582 | 69,834 |
| Aggressive | -14.375335800991945 | 69,620 |

Both candidate scores improved on the original for these records. This is
limited scoring evidence, not a general accuracy guarantee.

## Reproducing the main measurement

The [archived driver](compaction-migration-benchmark-driver.ts.txt) is the exact
script whose SHA-256 appears in the raw record. Copy it to a `.ts` file and use
absolute checkout paths. The fixture generator is
[`bench/_productionScaleCreature.ts` at NEAT-AI `7c9b2bca21a5`](https://github.com/stSoftwareAU/NEAT-AI/blob/7c9b2bca21a5cbf3100bfecf424a7d8dab668af8/bench/_productionScaleCreature.ts),
seed 1910. The exact input hash is recorded alongside the bundle hash.

```sh
cp docs/research/compaction-migration-benchmark-driver.ts.txt /tmp/compaction-benchmark.ts
COMPACT_BENCH_RUNS=4 deno run -A --config /absolute/legacy/deno.json \
  /tmp/compaction-benchmark.ts /absolute/legacy /tmp/legacy-results
COMPACT_BENCH_RUNS=4 deno run -A --config /absolute/migrated/deno.json \
  /tmp/compaction-benchmark.ts /absolute/migrated /tmp/migrated-results
```

Use Deno 2.9.8 and install each checkout's appropriate verified bundle through
its documented build/install path before timing. The driver loads that checkout's
public compaction entry point and test WASM initializer; it does not implement
compaction. Run the two measurements sequentially with other build/test jobs
paused. Preserve the reports, original/candidate JSON and synthetic score inputs.
Published-release acceptance must repeat validation against the eventual released
pins rather than substituting this local bundle marker.

## Examples and graph loading

The Examples indexed constant-fold path was checked for exact graph and report
equality. After 30 warmup pairs, 100 alternating legacy/Rust pairs produced:

| Fixture | Legacy mean (ms) | Rust mean (ms) | Mean speedup |
| --- | ---: | ---: | ---: |
| 780 neurons / 79,651 edges / 96 removals | 14.615 | 11.227 | 1.30× |
| 268 neurons / 9,665 edges / 32 removals | 1.072 | 0.864 | 1.24× |

Medians and p90 also improved at both sizes. Initial short/cold samples had
shown a small-case regression; the retained raw record distinguishes the first
timed sample from the warmed alternating measurements. See
[Examples PR #901](https://github.com/stSoftwareAU/NEAT-AI-Examples/pull/901)
for the consumer implementation and harness.

Graph hydration on the 69,834-edge candidate used five warmups and ten measured
runs. Legacy-first means were 89.83 ms legacy / 50.19 ms migrated; reversing the
order gave 72.49 ms / 52.33 ms. Both orders improved with the indexed duplicate
check. The noisier initial three-run comparison is not presented as a warmed
result; no memory improvement is inferred from GC-sensitive heap deltas.

## Correctness and remaining release gates

Local validation included all-target/all-feature clippy, **1,814 passing Rust
tests across 134 targets** including doctests, **109 native/WASM JSON parity
cases**, and actual typed-array WASM checks. The expensive production differential
was invoked explicitly, outside the ordinary suite: exact serialized graphs and
removal counts matched the original lookup/full-compilation path, with no
failures or ignored tests. The ordinary suite retains that external-fixture
check as explicitly invoked; lifecycle tests cover the final empty-removal
fast paths. The bundle passed memory64, export and >4 GiB growth checks. Release
gates now require both typed compaction transports in the module and glue.

The main full TypeScript suite initially found transport, repair, documentation
and local artifact-overlay failures. Those files were fixed and their focused
regressions passed; the final broad TypeScript run and required remote PR checks
must complete before merge. The MCMC JSON transport's effect on the host's
subsequent random stream is documented in the
[native API contract](compaction-native-api.md); whole-run seeded-stream
equivalence is not claimed.

The [bounded ownership check](compaction-ownership-gate.md) passed against
committed retirement, but does not prove absence of arbitrary renamed copies.
Normal core release publication, exact released-artifact validation, consumer
production pins and the repository's required code-owner review remain separate
acceptance gates for issues #780 and #775. No local development bundle was
committed or substituted for a production release pin.
