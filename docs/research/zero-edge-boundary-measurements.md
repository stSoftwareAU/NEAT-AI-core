# Zero-edge batch boundary measurements (Issue #909)

Exact zero-weight edges are removed by one `Safe` `compact_creature` call, with
no scoring, no GPU and no data. This note records what that costs and why the
compaction belongs at a batch boundary, not after every insertion.

Numbers were taken on a shared, parallel host; indicative only. Counts, passes
and allocations are deterministic. Wall times are not.

## Command

```text
cargo run --release -p neat-core --example zero_edge_boundary
```

The harness is `neat-core/examples/zero_edge_boundary.rs`. It reuses the
generator in `neat-core/tests/common/compact_scale.rs` and `assert!`s its
invariants: no exact-zero edge survives, only the planted dead neurons go, the
live synapse count equals the generator's `live_synapses`, and both boundaries
end on the same creature.

## Generator spec

| size | inputs | outputs | hidden | fan-in | dead | zero | tiny | seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | 8 | 4 | 1,000 | 12 | 50 | 400 | 400 | 779 |
| production | 8 | 4 | 5,088 | 16 | 200 | 2,000 | 2,000 | 1,910 |

Tiny edges weigh `1e-6`, below `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD` (`1e-3`).

## One Safe call

Medium:

| measure | before | after |
|---|---:|---:|
| neurons | 1054 | 1004 |
| synapses | 12938 | 12438 |
| exact-zero synapses | 400 | 0 |
| synapses with abs(w) < 0.001 | 800 | 400 |
| candidates avoided | 400 | |
| passes | | 2 |
| Safe call median (5 runs) | | 109.45 ms |
| allocations per call | | 1345614 (120892289 bytes) |

Production:

| measure | before | after |
|---|---:|---:|
| neurons | 5292 | 5092 |
| synapses | 85836 | 83436 |
| exact-zero synapses | 2000 | 0 |
| synapses with abs(w) < 0.001 | 4000 | 2000 |
| candidates avoided | 2000 | |
| passes | | 2 |
| Safe call median (5 runs) | | 1075.76 ms |
| allocations per call | | 8631472 (803727883 bytes) |

Neurons removed equal the planted dead neurons (50 and 200). Synapses removed
are the planted zero edges plus two inbound edges per dead neuron (500 and
2,400). The candidates avoided equal the planted zero edges: score-verified
pruning starts from 400 and 2,000 fewer edges to score. The tiny edges remain
for it.

## Batch boundary versus per-insertion

From the compacted creature, 100 deterministic zero-weight forward edges
between hidden neurons are inserted. Compacting once after all 100 is compared
with compacting after each insertion. Both end on the compacted creature.

Medium:

| 100 zero-edge insertions | compactions | total ms | allocations | bytes |
|---|---:|---:|---:|---:|
| one compaction at the batch boundary | 1 | 83.86 | 1265878 | 112536626 |
| one compaction per insertion | 100 | 8802.43 | 126328818 | 11236402404 |

Production:

| 100 zero-edge insertions | compactions | total ms | allocations | bytes |
|---|---:|---:|---:|---:|
| one compaction at the batch boundary | 1 | 664.89 | 8128076 | 743788931 |
| one compaction per insertion | 100 | 64646.91 | 812470802 | 74334632972 |

## Reading

- Per-insertion compaction does 100 times the work: a full-graph pass each
  time, about 100 times the allocations and bytes at both sizes.
- Wall time follows (about 105 times at medium, 97 times at production), but
  that ratio is host-dependent.
- The batch boundary is therefore the cheap design: insert freely, compact
  once, and let the exact-zero prune run without scoring.
