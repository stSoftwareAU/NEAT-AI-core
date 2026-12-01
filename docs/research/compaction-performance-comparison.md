# Same-host compaction revision comparison (Issue #779)

This report investigates the open timing question in the
[native API report](compaction-native-api.md#large-creatures). It measures the
unchanged native benchmark at two revisions on one x86 host, in
current / historical / current order. It does not compare absolute times with
the earlier ARM runs or establish consumer acceptance.

## Revisions and measurement boundary

- Current: [`d1019e5c3e7d54515f9ae22db63b273b38c29254`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/d1019e5c3e7d54515f9ae22db63b273b38c29254), v0.26.5, including #840.
- Historical: [`fff5f0ff3d4b6fd85b5ebb7487621622cbacfd8b`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/fff5f0ff3d4b6fd85b5ebb7487621622cbacfd8b), v0.25.3, before #824 composed the identity-chain and backward-edge steps and deadline checks.

The historical revision already contains the constant-merge port and earlier
safeguards. It is a reproducible pre-#824 comparison point, not a claim to be
the exact binary measured in the November 29 ARM report. The range also
contains #823's aggregate zero-edge guard and #819's cleanup corrections;
this is not a single-change causal experiment.

The [benchmark](https://github.com/stSoftwareAU/NEAT-AI-core/blob/d1019e5c3e7d54515f9ae22db63b273b38c29254/neat-core/benches/compact_creature.rs)
and [generator](https://github.com/stSoftwareAU/NEAT-AI-core/blob/d1019e5c3e7d54515f9ae22db63b273b38c29254/neat-core/tests/common/compact_scale.rs)
are byte-identical at both revisions. Their SHA-256 hashes are in the
[measurement data](compaction-performance-comparison.json). Dependency versions
are identical: the root manifest and lockfile differ only in the local
`neat-core` package version; `neat-core/Cargo.toml` is unchanged.

The measured loop calls `compact_creature` and drops its result. Generation
happens outside that loop. The measurement therefore includes the library's
allocations, deallocations and report construction, but not generation,
compilation, JSON serialization, process startup or consumer scoring. Including
allocation cost in elapsed time does not measure allocation counts or peak
memory.

Both modes set `feedback_loop: false`. Aggressive uses the existing default
threshold and an empty frozen-synapse list. The generator plants dead neurons,
zero edges and tiny edges in a TANH graph; it has no live identity relays,
constant neurons or backward edges. Absence of a rewrite opportunity does not
make the corresponding scans free.

| Case | Inputs | Live hidden | Dead hidden | Outputs | Synapses | Timed throughput elements |
|---|---:|---:|---:|---:|---:|---:|
| medium, seed 779 | 8 | 1,000 | 50 | 4 | 12,938 | 13,992 |
| production, seed 1910 | 8 | 5,088 | 200 | 4 | 85,836 | 91,128 |

The benchmark's throughput count is exported neurons plus synapses, excluding
implicit input neurons. Production has 5,300 neurons when inputs are included.
The counts above follow from `sum(min(fan_in, inputs + i))` over live hidden
neurons, `outputs * fan_in`, two edges per dead neuron, and the planted zero
and tiny edges (400 each for medium; 2,000 each for production).

## Host and procedure

Measured on November 30, 2026 in one KVM x86_64 workspace, AMD EPYC 9V74,
five visible CPUs, cgroup quota four CPU-seconds per second
(`cpu.max = 400000 100000`). Each benchmark process was pinned to logical CPU 0.
This does not reserve its physical core or eliminate hypervisor contention.

Both binaries used stable Rust `1.100.0 (0ef1bc386 2026-11-09)`, LLVM 23.1.5,
target `x86_64-unknown-linux-gnu`, the repository's release profile
(`opt-level=3`, fat LTO, one codegen unit), and `CARGO_INCREMENTAL=0`.
`RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`, `CARGO_BUILD_TARGET` and release-profile
environment overrides were unset. No `target-cpu=native` was supplied.

Each worktree was built with:

```sh
export CARGO_INCREMENTAL=0
cargo bench --locked -p neat-core --bench compact_creature --no-run
```

The executable path printed by Cargo was copied to a separate temporary file
before building the other revision. Each saved binary was then run directly:

```sh
CRITERION_HOME=/tmp/unique-run-directory/criterion \
  taskset -c 0 /tmp/saved-benchmark-binary --bench --noplot
```

Use a new `CRITERION_HOME` for each run. The sequence was current-a, historical,
then current-b using the same saved current executable. This thread started no
build during a measurement. Start/end process snapshots showed no `cargo` or
`rustc` process; this is an observation, not proof of an otherwise idle host.
The data records binary hashes, UTC boundaries, process wall times and cgroup
CPU counter deltas. Process wall time includes warmup and analysis and is not
the per-call estimate.

Criterion 0.8.2 used the benchmark's ten samples per case, its default three
second warmup and five second requested measurement window. It extended the
window to obtain ten production samples. Each medium sample contains three
iterations and each production sample one. The saved `times_ns` are total
sample durations: divide by `iterations` before taking the median. The data
retains Criterion's median estimate and 95% bootstrap confidence interval;
these describe within-run sampling, not reproducibility across hosts or days.

## Results

All three runs exited successfully. Values are per-call medians in
milliseconds, with Criterion's 95% bootstrap interval in brackets.

| Case | Current-a | Historical | Current-b |
|---|---:|---:|---:|
| medium safe | 218.6 [212.7, 238.0] | 203.0 [199.2, 217.0] | 230.1 [215.6, 238.3] |
| medium aggressive | 226.9 [225.7, 228.6] | 238.1 [229.9, 244.3] | 238.1 [234.2, 242.5] |
| production safe | 5,724.8 [5,595.7, 5,989.2] | 5,610.4 [5,478.0, 5,689.4] | 5,803.7 [5,650.7, 5,915.7] |
| production aggressive | 6,171.3 [6,082.5, 6,264.9] | 5,898.2 [5,750.9, 6,012.2] | 5,961.1 [5,841.1, 6,118.1] |

The current production medians are 1.02–1.03 times the historical safe
median and 1.01–1.05 times the historical aggressive median. Medium safe is
1.08–1.13 times historical; medium aggressive is 0.95–1.00 times historical.
These are descriptive ratios of the reported medians, not confidence bounds
on a revision effect. The current repeats themselves move by about 5% in
medium and up to 3.4% in production.

This revision comparison does not reproduce the earlier multi-fold ARM
difference. It also does not rule out a smaller regression: there is only one
historical run, the order was not randomized, and host effects remain possible.
Both revisions already spend seconds on the production shape here. At current
head, approximately 6.5 times the throughput elements cost about 25–27 times
the medium median; the scaling question remains worth profiling.

No cgroup quota-throttling event or throttled microsecond was added during any
run. Cgroup CPU usage increased by 153.33, 147.19 and 151.77 seconds across
process wall times of 153.14, 146.70 and 151.32 seconds respectively. These are
whole-cgroup counters, not per-process CPU measurements, and do not detect all
hypervisor scheduling or shared-resource contention.

## Limits and remaining work

This is a native library timing comparison on two generated shapes. It does
not exercise a WASM runtime, TypeScript or Ockham adapters, an authoritative
scorer, private fixtures or consumer workloads. It establishes neither a
TypeScript speedup nor a regression threshold. It is not an allocation profile,
and no production algorithm, pin or numerical tolerance changes accompany it.

Rule-level CPU and allocation profiles, an explanation of the earlier ARM
observations, and representative consumer performance acceptance remain open.
The existing large-creature correctness suite checks the generated shapes;
these elapsed-time measurements do not replace that suite or prove parity of
all compaction candidates.
