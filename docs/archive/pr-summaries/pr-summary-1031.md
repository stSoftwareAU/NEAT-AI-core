# PR Summary — Issue #1031

## Summary

`drop_saturated_inputs` (`neat-core/src/compact_saturated_input.rs`) now builds
the retained synapse list in one monotonic pass over the sorted drop indices,
instead of a binary search per synapse. The pass consumes every copy of a
repeated index, so its output matches the old filter on every input. The
pre-change function is kept verbatim in an in-crate differential test module,
and a release-mode bench times the filter alone and the whole call. Drop
reporting, corpus-dependent flags, the orphan-cascade neuron cleanup, memetic
clearing and the frozen check are unchanged. No public signature changed.

Closes #1031.

## Spec

### Intent and Rationale

- Synapses are enumerated in ascending order and `drops` is sorted just before
  the filter, so a cursor gives `O(S + d)` work against `O(S log d)` with no
  extra allocation (a `Peekable` over the existing `drops` slice).
- The benchmark separates the affected step from the enclosing call, because the
  call's cost is dominated by the per-neuron proof, which scans every synapse.

### Essential Design Decisions

- **Repeated indices are supported.** Two listed neurons that share a uuid each
  collect the same inward synapses, so `drops` can hold one index twice.
  `compile_creature` accepts such a creature. The cursor drains every copy at
  its index (`while pending.next_if_eq(&i).is_some()`), which matches the old
  `binary_search_by_key` filter. A cursor that consumed one copy per index would
  stall and keep every later dropped synapse; the review caught this, and
  `repeated_drop_indices_from_neurons_sharing_a_uuid_match_the_reference` pins
  it.
- **"Full compaction time" is the whole `drop_saturated_inputs` call** (proof,
  filter, cascade, frozen check). This rewrite is not part of the Safe
  `compact_creature` pipeline, so no `compact_creature` run reaches it.
- **"All removals" cannot reach 100% of synapses.** At least one inward edge per
  neuron is always kept. The differential maximum case and the bench's `all`
  density drop every removable edge instead (98 of each neuron's 99 inward edges
  in the bench). The filter group's `all` does remove every index, because it
  drives the filter directly.
- The change is kept. The filter is faster at every drop density from 1% up
  (1.0x to 1.3x at 1%, 1.2x to 1.6x at 10%, 1.1x to 2.1x at 50%, 2.0x to 7.5x at
  `all`, across the four sizes). At zero or one drop it is 0.5% to 4.0% slower
  (table below); zero drops never reaches the filter in production. Allocations
  and peak memory are identical, and the enclosing call shows no change beyond
  the drift its no-drop control shows.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@3516556c121b — since
  2026-12-17T23:21:19Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- At `n = 100` the enclosing fixture has one hidden neuron, so its `10pct`,
  `50pct` and `all` densities are the same case.

## Evidence

Backend/library change: no UI surface.

**Deterministic evidence.**

- Work: the cursor visits each synapse once and each drop once (`S + d` steps);
  the binary search does `≈ log2(d)` comparisons per synapse.
- Memory, from the bench's counting allocator: filter-before and filter-after
  allocations and peak bytes are identical in all 24 filter cases. For example,
  100 000 synapses with 10% dropped is 180 016 allocations and a 13 494 302-byte
  peak for both.
- The enclosing call's memory table is byte-identical between the base-source
  run and the change run in all 20 cases. For example, 100 000 synapses at `all`
  is 882 205 allocations and a 19 317 624-byte peak.

**Commands.** Run for this review on the committed bench, with no time flags,
so the bench's own settings apply.

```text
# filter group: before and after are both in the bench, so one run gives both
cargo bench -p neat-core --bench saturated_input_drop -- filter

# enclosing group, on the base source of compact_saturated_input.rs
# (git show origin/Develop:neat-core/src/compact_saturated_input.rs, merge base 3516556)
cargo bench -p neat-core --bench saturated_input_drop -- enclosing --save-baseline before
# then on the change
cargo bench -p neat-core --bench saturated_input_drop -- enclosing --baseline-lenient before
```

What the bench collects. The bench pins its own settings and they take
precedence over the command line, so no `--sample-size`, `--warm-up-time` or
`--measurement-time` flag was passed. An earlier version of this summary quoted
`--warm-up-time 1 --measurement-time 3` and 100 samples per cell; neither
applied to the committed bench.

| group     | samples per cell                      | warm-up | measurement time |
| --------- | ------------------------------------- | ------- | ---------------- |
| filter    | 20                                    | 500 ms  | 2 s              |
| enclosing | 20, or 10 for 10 000 or more synapses | 500 ms  | Criterion default (5 s), extended by Criterion when the samples do not fit |

**Host.**

- Hardware: aarch64, 21 vCPU, 54 GiB RAM, a shared container (load average
  about 1 during the runs).
- Toolchain: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, release profile
  (`opt-level = 3`, fat LTO, one codegen unit).

**Timings.** These are indicative only: shared host, one run of each command,
and nothing gates on them. Each cell is Criterion's point estimate with the
lower and upper bounds of its 95% confidence interval in brackets, copied from
the run log.

The affected operation, the retained-synapse filter, before and after:

| synapses | density | before (binary search) | after (cursor) |
| -------- | ------- | ---------------------- | -------------- |
| 100 | none | 5.3554 µs (5.3310 µs – 5.3953 µs) | 5.3805 µs (5.3642 µs – 5.4015 µs) |
| 100 | single | 5.6683 µs (5.6572 µs – 5.6806 µs) | 5.7040 µs (5.6968 µs – 5.7128 µs) |
| 100 | 1pct | 5.8481 µs (5.8443 µs – 5.8516 µs) | 5.2760 µs (5.2683 µs – 5.2862 µs) |
| 100 | 10pct | 5.5335 µs (5.5110 µs – 5.5595 µs) | 4.0507 µs (4.0457 µs – 4.0576 µs) |
| 100 | 50pct | 3.0578 µs (3.0485 µs – 3.0657 µs) | 2.7056 µs (2.7006 µs – 2.7113 µs) |
| 100 | all | 416.99 ns (416.72 ns – 417.25 ns) | 211.39 ns (210.82 ns – 211.80 ns) |
| 1 000 | none | 53.327 µs (53.233 µs – 53.398 µs) | 54.341 µs (54.241 µs – 54.415 µs) |
| 1 000 | single | 53.926 µs (53.849 µs – 53.993 µs) | 54.363 µs (54.216 µs – 54.497 µs) |
| 1 000 | 1pct | 55.548 µs (55.513 µs – 55.576 µs) | 54.082 µs (54.031 µs – 54.139 µs) |
| 1 000 | 10pct | 58.732 µs (58.650 µs – 58.812 µs) | 49.812 µs (49.753 µs – 49.880 µs) |
| 1 000 | 50pct | 46.659 µs (46.629 µs – 46.684 µs) | 30.201 µs (30.155 µs – 30.233 µs) |
| 1 000 | all | 6.8143 µs (6.7785 µs – 6.8447 µs) | 1.9759 µs (1.9533 µs – 1.9977 µs) |
| 10 000 | none | 528.92 µs (526.00 µs – 533.23 µs) | 549.96 µs (545.57 µs – 555.26 µs) |
| 10 000 | single | 519.55 µs (519.15 µs – 520.22 µs) | 528.08 µs (526.81 µs – 530.07 µs) |
| 10 000 | 1pct | 625.42 µs (624.93 µs – 625.88 µs) | 541.92 µs (541.42 µs – 542.58 µs) |
| 10 000 | 10pct | 669.89 µs (668.97 µs – 670.43 µs) | 496.07 µs (495.67 µs – 496.33 µs) |
| 10 000 | 50pct | 582.41 µs (581.82 µs – 582.82 µs) | 305.94 µs (305.32 µs – 306.46 µs) |
| 10 000 | all | 112.47 µs (112.43 µs – 112.52 µs) | 20.016 µs (20.001 µs – 20.034 µs) |
| 100 000 | none | 5.2817 ms (5.2797 ms – 5.2834 ms) | 5.3447 ms (5.3426 ms – 5.3469 ms) |
| 100 000 | single | 5.2545 ms (5.2517 ms – 5.2568 ms) | 5.3171 ms (5.3155 ms – 5.3187 ms) |
| 100 000 | 1pct | 6.7787 ms (6.7758 ms – 6.7821 ms) | 5.2669 ms (5.2621 ms – 5.2706 ms) |
| 100 000 | 10pct | 7.6694 ms (7.6620 ms – 7.6753 ms) | 4.8024 ms (4.7975 ms – 4.8058 ms) |
| 100 000 | 50pct | 6.5387 ms (6.5357 ms – 6.5432 ms) | 3.0674 ms (3.0624 ms – 3.0713 ms) |
| 100 000 | all | 1.5074 ms (1.5067 ms – 1.5082 ms) | 201.06 µs (200.76 µs – 201.27 µs) |

The filter's gain is clear of the intervals from 1% density up (for example
100 000 synapses at 10%: 7.669 ms against 4.802 ms, intervals 7.662 to 7.675 ms
and 4.798 to 4.806 ms). At `none` and `single` the cursor is 0.5% to 4.0%
slower, with non-overlapping intervals in most cells: at 100 000 synapses `none`
is 5.282 ms against 5.345 ms, and the widest gap is 10 000 synapses at `none`
(528.9 µs against 550.0 µs, intervals 526.0 to 533.2 µs and 545.6 to 555.3 µs).
That is small beside the host's drift in the enclosing control below, but it
should be read as a small real cost on a short drop list, not as no change.
Zero drops never reaches the filter in production, because the function returns
early.

The enclosing workload, the whole `drop_saturated_inputs` call. The change
estimate is Criterion's comparison of the change run against the saved
base-source run, with its 95% interval and p-value:

| synapses | density | before (base source) | after (change) | change estimate (95% interval) | p |
| -------- | ------- | -------------------- | -------------- | ------------------------------ | - |
| 100 | none | 35.022 µs (34.967 µs – 35.090 µs) | 35.014 µs (34.973 µs – 35.051 µs) | +0.0587% (−0.1213% to +0.2087%) | 0.53 |
| 100 | single | 43.193 µs (43.101 µs – 43.315 µs) | 43.353 µs (43.238 µs – 43.522 µs) | +0.2570% (−0.0542% to +0.5486%) | 0.12 |
| 100 | 10pct | 732.65 µs (731.11 µs – 734.46 µs) | 730.74 µs (727.71 µs – 733.84 µs) | −0.3652% (−0.6651% to −0.0551%) | 0.03 |
| 100 | 50pct | 729.58 µs (728.67 µs – 731.15 µs) | 741.98 µs (738.11 µs – 745.74 µs) | +0.8132% (+0.1196% to +1.5054%) | 0.03 |
| 100 | all | 758.25 µs (750.23 µs – 764.47 µs) | 739.08 µs (733.91 µs – 744.36 µs) | −0.8049% (−1.9783% to +0.3298%) | 0.20 |
| 1 000 | none | 281.59 µs (280.58 µs – 283.18 µs) | 287.29 µs (286.20 µs – 288.54 µs) | +1.5461% (+0.9124% to +2.1446%) | 0.00 |
| 1 000 | single | 338.86 µs (338.10 µs – 339.98 µs) | 344.53 µs (343.55 µs – 345.40 µs) | +1.3648% (+0.9724% to +1.7151%) | 0.00 |
| 1 000 | 10pct | 1.1237 ms (1.1233 ms – 1.1240 ms) | 1.1382 ms (1.1327 ms – 1.1427 ms) | +0.9500% (+0.6569% to +1.2778%) | 0.00 |
| 1 000 | 50pct | 3.9429 ms (3.9371 ms – 3.9513 ms) | 3.9704 ms (3.9493 ms – 3.9905 ms) | +0.4165% (−0.0858% to +0.8198%) | 0.07 |
| 1 000 | all | 7.4412 ms (7.4353 ms – 7.4463 ms) | 7.4803 ms (7.4641 ms – 7.4963 ms) | +0.4772% (+0.2855% to +0.6904%) | 0.00 |
| 10 000 | none | 4.9660 ms (4.9615 ms – 4.9757 ms) | 5.1431 ms (5.0853 ms – 5.1938 ms) | +4.6219% (+2.8023% to +6.3707%) | 0.00 |
| 10 000 | single | 5.5752 ms (5.5650 ms – 5.6028 ms) | 5.8067 ms (5.7350 ms – 5.8511 ms) | +3.5504% (+2.4274% to +4.6239%) | 0.00 |
| 10 000 | 10pct | 15.244 ms (15.226 ms – 15.257 ms) | 15.613 ms (15.491 ms – 15.751 ms) | +2.1018% (+1.4044% to +2.7714%) | 0.00 |
| 10 000 | 50pct | 50.487 ms (50.398 ms – 50.592 ms) | 51.235 ms (50.997 ms – 51.664 ms) | +1.8888% (+0.9199% to +3.1231%) | 0.00 |
| 10 000 | all | 93.867 ms (93.603 ms – 94.162 ms) | 95.667 ms (95.186 ms – 96.365 ms) | +1.4919% (+0.4780% to +2.4841%) | 0.01 |
| 100 000 | none | 292.07 ms (290.73 ms – 293.03 ms) | 286.11 ms (284.23 ms – 288.41 ms) | −2.0403% (−2.7900% to −1.1576%) | 0.00 |
| 100 000 | single | 302.36 ms (302.04 ms – 302.68 ms) | 286.25 ms (284.49 ms – 288.18 ms) | −5.3277% (−5.8758% to −4.7367%) | 0.00 |
| 100 000 | 10pct | 562.92 ms (561.03 ms – 564.60 ms) | 542.48 ms (539.36 ms – 545.88 ms) | −3.6312% (−4.2777% to −3.0130%) | 0.00 |
| 100 000 | 50pct | 1.5439 s (1.5419 s – 1.5456 s) | 1.5542 s (1.5420 s – 1.5680 s) | +0.6722% (−0.0792% to +1.5791%) | 0.16 |
| 100 000 | all | 2.7706 s (2.7656 s – 2.7761 s) | 2.9050 s (2.8766 s – 2.9320 s) | +4.8508% (+3.8196% to +5.8383%) | 0.00 |

The `none` rows are the control. With no drop the function returns before the
filter, so before and after run identical code, yet the change estimate ranged
from −2.0% (100 000 synapses) to +4.6% (10 000 synapses), and `single` ranged
from −5.3% to +3.6%. Run-to-run drift on this host is therefore about ±5%, and
every enclosing row sits inside that range, the largest being 100 000 synapses
at `all` (+4.9%). The filter's saving at 100 000 synapses (about 1.3 ms at `all`)
is under 0.1% of a 2.8 s call, so it is not visible in the enclosing call, and
the sign of the enclosing changes tracks the drift, not the filter. These
figures replace the earlier run's, which carried no intervals.

Owner step: rerun the commands on a quiet machine for a cleaner enclosing
comparison.

Provenance numbers this diff adds: #1031: Traverse sorted saturated-input
removals in one pass.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change
  implementation kept in test or benchmark code — evidence:
  `neat-core/src/compact_saturated_input_differential.rs` (17 tests against
  `reference_drop_saturated_inputs`), `neat-core/tests/saturated_input_drop.rs`
  — reviewer: partial — reason: the reviewer's gap was that repeated indices
  were declared unreachable and untested. They are reachable through duplicate
  neuron uuids; the cursor was fixed in bc8cccd and
  `repeated_drop_indices_from_neurons_sharing_a_uuid_match_the_reference` covers
  it. "All removals" is the maximum removable set, because one inward edge per
  neuron is always kept, as the reviewer accepted.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic
  fixtures — evidence: `neat-core/benches/saturated_input_drop.rs`,
  `neat-core/Cargo.toml`, and the Evidence tables above — reviewer: met
- **met** — Include the evidence in the PR. Only retain changes with a
  reproducible benefit and no material regression on representative workloads —
  evidence: Evidence section, Rust-only diff, no public signature change —
  reviewer: partial — reason: the reviewer could not see the evidence, which
  lives in this summary, and flagged the repeated-index contract break. That
  break is fixed in bc8cccd, so the output equals the old filter's for every
  input.
- **unrequested** — `debug_assert!` that drop indices are strictly increasing —
  reviewer: unrequested — reason: the assertion was wrong, because repeated
  indices are reachable, and it was removed in bc8cccd; it is not in the final
  diff.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the cursor assumed unique drop indices, and no fixture covered
  a repeated index (AGENTS.md oracle rules 3 and 5) — evidence:
  `neat-core/src/compact_saturated_input.rs:215` — reason: fixed in this diff
  (bc8cccd drains repeats and adds the duplicate-uuid differential test).
- **clean** — Checked and compliant:
  - Oracle rule 1: the pre-change copy never calls production.
  - Rule 3: derived drop counts; the "bias -5" comments and the loose
    `removed_neurons > 0` were also corrected in bc8cccd.
  - "What" not "how" tests.
  - No test-only production members (`#[cfg(test)]` module only).
  - `// SAFETY:` notes on the bench allocator.
  - The frozen-topology backstop is unchanged.
  - No public API change.
  - Australian English.
  - The repository has no `CODING-STANDARDS.md`, so no rule there is marked
    review-enforced; the reviewer used AGENTS.md.

## Test Plan

- Added `neat-core/src/compact_saturated_input_differential.rs`, registered
  `#[cfg(test)]` in `neat-core/src/lib.rs`. Each case compares the full
  `Result`, dropped metadata and order, `removed_neurons`, retained synapse
  order with weight and bias bit patterns, `creature_to_json` bytes,
  `compile_creature` and `validate_creature_topology` results, and `activate`
  outputs bit for bit on 16 fixed-seed records.
- Cases covered:
  - no removals;
  - first index and last index;
  - adjacent, sparse (shuffled) and dense drops, plus the maximum removable set;
  - repeated indices (neurons sharing a uuid);
  - IF role synapses kept in order;
  - corpus-dependent flags;
  - the orphan cascade;
  - a 60-case seeded sweep;
  - invalid range, uncompilable creature, duplicate parallel synapses and
    frozen-cascade refusal, each with equal errors.
- Red runs:
  - With the cursor inverted (`is_some()`), 12 of 16 cases failed. The 4 that
    passed return before the filter.
  - The repeated-index test failed against the single-consume cursor: it kept
    `input-1 -> h` and `input-3 -> g`. It passes with the fix.
- No existing test was edited.
- `cargo test -p neat-core --lib compact_saturated_input_differential`: 17
  passed. `cargo test -p neat-core --test saturated_input_drop`: 19 passed.
- `./quality.sh < /dev/null` on bc8cccd: exit 0, "All quality checks passed!"
  (187 test binaries ok, none failed).
- Not done: the Spec and Standards reviewers were not re-run after bc8cccd, and
  the enclosing timings were not repeated on a quiet machine (owner step above).
