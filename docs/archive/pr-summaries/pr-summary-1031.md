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
- The change is kept. The filter is faster at every drop density above one, and
  level at zero or one drop. Allocations and peak memory are identical, and the
  enclosing call shows no change beyond the drift its no-drop control shows.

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

**Command.**

```text
# on the base source of compact_saturated_input.rs (origin/Develop 3516556)
cargo bench -p neat-core --bench saturated_input_drop -- enclosing --save-baseline before --warm-up-time 1 --measurement-time 3
# on the change
cargo bench -p neat-core --bench saturated_input_drop -- --baseline-lenient before --warm-up-time 1 --measurement-time 3
```

**Host.**

- Hardware: aarch64, 7 vCPU, 7 GiB RAM. It is a shared container running other
  work in parallel.
- Toolchain: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, release profile
  (`opt-level = 3`, fat LTO, one codegen unit).

**Timings.** These are indicative only: shared, parallel host, and nothing gates
on them. The figures are Criterion medians, and each is the centre of a 95%
interval quoted in full in the run log. Each cell has 100 samples, or 10 for
enclosing cases of 10 000 or more synapses.

The affected operation, the retained-synapse filter, at 100 000 synapses:

| density | before (binary search) | after (cursor) |
| ------- | ---------------------- | -------------- |
| none    | 5.91 ms                | 5.85 ms        |
| single  | 5.84 ms                | 5.79 ms        |
| 1%      | 6.86 ms                | 5.74 ms        |
| 10%     | 7.80 ms                | 5.32 ms        |
| 50%     | 6.79 ms                | 3.39 ms        |
| all     | 1.59 ms                | 0.215 ms       |

At 10 000 synapses, 50% is 620 → 336 µs and `all` is 119 → 21.5 µs. At 100
synapses, `none` read 5.77 → 6.35 µs and `all` 450 → 227 ns. Zero drops never
reaches the filter in production, because the function returns early.

The enclosing workload, the whole `drop_saturated_inputs` call. The change
column is Criterion's change estimate:

| synapses | none  | single       | 10%          | 50%          | all   |
| -------- | ----- | ------------ | ------------ | ------------ | ----- |
| 100      | +3.8% | +2.7%        | +0.8% (n.s.) | +1.1%        | +1.1% |
| 1 000    | +1.1% | +0.6% (n.s.) | +0.7% (n.s.) | +1.7%        | +1.1% |
| 10 000   | +2.6% | +0.7% (n.s.) | +0.5% (n.s.) | +0.2% (n.s.) | +1.0% |
| 100 000  | +8.0% | +11.1%       | +6.4%        | +1.9%        | −3.6% |

At 100 000 synapses `all` took 3.12 s before and 3.01 s after.

The `none` column is the control. With no drop the function returns before the
filter, so before and after run identical code, yet it moved +1% to +8%.
Run-to-run drift on this host is therefore at least that large. The filter's
saving at 100 000 synapses (about 1.4 ms at `all`) is under 0.1% of a 3 s call,
so it is not visible in the enclosing call.

Owner step: rerun both commands on a quiet machine to get a clean enclosing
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
