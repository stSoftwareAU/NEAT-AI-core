# PR summary — Issue #1030

## Summary

`sort_synapses_canonically` now builds its `(from index, to index, role)` key
once per synapse (`sort_by_cached_key`) instead of once per comparison, and is
public (re-exported from `neat_core`) so NEAT-AI-Rebase can call it rather than
restating the key. Because it is public, it no longer walks the declared input
width. It resolves `input-N` arithmetically through `canonical_input_index`, so
an unvalidated creature with a huge `input` cannot make it allocate one `String`
per declared input. Two more sort sites move to `sort_by_cached_key` with their
own keys unchanged: the unity-constant merge re-sort
(`compact_unity_constant.rs`) and the observed-input ordering
(`compact_constant_fold.rs`). Each change has its own before/after benchmark and
its own enclosing-workload benchmark. All three showed a reproducible gain with
no material regression, so all three are kept. Closes #1030.

## Spec

### Intent and Rationale

- The old key resolved two UUIDs through a `HashMap<String, usize>` and parsed
  the role on every comparison (O(n log n) lookups). A cached key does the work
  n times.
- `compact_unity_constant.rs` does not reuse the canonical sorter. Its key
  resolves `input-N` loosely (`parse::<usize>`, and an input wins over a neuron
  of that name), whereas the canonical sorter accepts only the `input_wire_uuid`
  spelling and a listed neuron wins. `compact_constant_fold.rs` sorts observed
  inputs by a different key (`Option<usize>`). Both keep their own semantics and
  only cache their key.

### Essential Design Decisions

- The sort stays stable (`sort_by_cached_key` is stable), so synapses sharing a
  triple keep their relative order and stay reportable as duplicates. An unknown
  endpoint still sorts last (`usize::MAX`).
- The public sorter resolves endpoints as follows: listed neurons first (a later
  duplicate UUID overwrites an earlier one, as in `index_map`), then
  `canonical_input_index(uuid)` below `input`, then `usize::MAX`. This is the
  same key `index_map` gave, without materialising the input range (the Issue
  #622 rule in AGENTS.md "One width check for creature JSON"). `index_map`
  itself is unchanged; its doc no longer names the sorter as a caller.
- The API change is additive (`pub(crate)` → `pub` plus a re-export), so no
  registered downstream consumer breaks (AGENTS.md Issue #644).

### Undiscoverable Facts

- `Intent revalidation: unverified — reviewed Develop@e02eab27822f — since 2026-12-17T23:20:53Z (issue opened)`.
  The worker's check was unverified. I listed commits since the issue opened
  with
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-17T23:20:53Z&path=<file>"`
  for `neat-core/src/if_graft.rs`, `neat-core/src/compact_unity_constant.rs`,
  `neat-core/src/compact_constant_fold.rs` and `INTENT.md`. None returned a
  commit. Classification: **actionable**.
- An earlier run on this branch timed out after committing the cached-key
  change, the differential tests and the benches. This run kept that work,
  merged Develop, bounded the public sorter's width walk, replaced a vacuous
  compaction test, added memory reporting to `sort_key_sites`, and collected the
  evidence below.
- The worker-written handover note `docs/archive/handover/issue-1030.md` is on
  the branch (from the interrupted run). It is not a deliverable of this change.

## Evidence

Purely a library and benchmark change; no UI.

### Benchmark setup

- **Command:**
  `cargo bench -p neat-core --bench <name> -- --warm-up-time 1 --measurement-time 3 --noplot`,
  release profile (`opt-level = 3`, fat LTO). The four benches are
  `canonical_synapse_sort`, `graft_workload`, `sort_key_sites` and
  `sort_site_workloads`.
- **Host:** shared container with 7 vCPUs, CPU model not reported by `lscpu`,
  running other work in parallel. All timings are **indicative only**, never a
  gate.
- **Toolchain:** `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1`.
- **Variability:** ranges are criterion's `[low median high]` confidence bounds.
- **How "before" was measured:**
  - `canonical_synapse_sort` and `sort_key_sites` run a verbatim copy of the
    pre-change sort in the same binary.
  - For the enclosing workloads, the same bench files ran in a temporary
    worktree with `neat-core/src` restored from `origin/Develop`.
- **Repeats:** `canonical_synapse_sort` ran twice, before and after the
  width-walk fix. The "before" rows reproduced within about ±5%.

### Canonical sort (`canonical_synapse_sort`): the affected operation

Final run, median (range):

| n       | order         | before                    | after                  |
| ------- | ------------- | ------------------------- | ---------------------- |
| 100     | sorted        | 14.68 µs (14.54–14.83)    | 4.32 µs (4.29–4.34)    |
| 100     | shuffled      | 69.30 µs (68.88–69.74)    | 5.21 µs (5.19–5.23)    |
| 1,000   | nearly sorted | 272.8 µs (271.5–274.1)    | 53.9 µs (53.8–54.1)    |
| 1,000   | reversed      | 862.8 µs (861.2–864.6)    | 58.6 µs (58.3–58.8)    |
| 10,000  | sorted        | 860.2 µs (856.0–864.0)    | 388.6 µs (386.8–390.4) |
| 10,000  | shuffled      | 12.51 ms (12.47–12.55)    | 0.727 ms (0.724–0.730) |
| 100,000 | sorted        | 9.38 ms (9.34–9.43)       | 4.63 ms (4.60–4.67)    |
| 100,000 | nearly sorted | 104.97 ms (104.39–105.56) | 6.76 ms (6.72–6.79)    |
| 100,000 | reversed      | 34.44 ms (34.16–34.70)    | 7.53 ms (7.49–7.57)    |
| 100,000 | shuffled      | 166.21 ms (165.27–167.13) | 9.78 ms (9.62–9.95)    |

Allocations and peak bytes for one sort call, from a counting allocator. They
are the same for sorted and shuffled input:

| n       | before allocations | before peak | after allocations | after peak  |
| ------- | ------------------ | ----------- | ----------------- | ----------- |
| 100     | 122                | 18,516 B    | 2                 | 4,008 B     |
| 1,000   | 212                | 98,076 B    | 2                 | 35,208 B    |
| 10,000  | 1,112              | 953,712 B   | 2                 | 371,208 B   |
| 100,000 | 10,112             | 8,600,792 B | 2                 | 3,609,608 B |

`keys_only/{n}` measures the bench's own copy of the pre-change key construction
(index map plus n keys): 11.7 µs, 57.2 µs, 523 µs and 6.10 ms for n = 100,
1,000, 10,000 and 100,000. It is the key-building share of the old sort. It does
not measure the new arithmetic resolver, whose cost is inside the `after` rows
above.

### Enclosing graft workload (`graft_workload`)

Bases of about n synapses; ten successive grafts for the repeated case:

| workload                       | before (Develop)       | after                  |
| ------------------------------ | ---------------------- | ---------------------- |
| single graft, 10,000           | 4.25 ms (4.14–4.31)    | 3.50 ms (3.48–3.52)    |
| repeated small grafts, 10,000  | 42.09 ms (42.00–42.22) | 33.86 ms (33.74–33.95) |
| single graft, 100,000          | 58.20 ms (57.20–59.23) | 54.96 ms (54.31–55.48) |
| repeated small grafts, 100,000 | 552.6 ms (547.8–559.0) | 479.3 ms (474.2–485.0) |

### Unity-constant merge re-sort and observed-input ordering (`sort_key_sites`)

**Timing**, median:

| site            | n                      | before   | after    |
| --------------- | ---------------------- | -------- | -------- |
| unity re-sort   | 100, shuffled          | 32.87 µs | 4.58 µs  |
| unity re-sort   | 100,000, nearly sorted | 108.8 ms | 8.12 ms  |
| unity re-sort   | 100,000, shuffled      | 157.9 ms | 10.40 ms |
| observed inputs | 1                      | 1.89 ns  | 1.90 ns  |
| observed inputs | 10                     | 1.157 µs | 0.287 µs |
| observed inputs | 1,000                  | 506.8 µs | 50.8 µs  |

**Memory** for one call:

- **Unity re-sort:** allocations are unchanged (113 at n = 1,000; 10,013 at n =
  100,000). Peak falls from 92,655 B to 36,655 B at n = 1,000, and from
  8,599,595 B to 3,799,603 B at n = 100,000.
- **Observed inputs:** the cached form allocates one key vector. That is 240 B
  at n = 10 and 2,400 B at n = 100, where the old form allocated nothing. At n =
  1,000 the peak is 24,000 B against 16,000 B. This is the accepted memory
  overhead for a 4–10× faster sort.

**Key construction** (`keys_only`):

- Unity re-sort: 3.66 µs at n = 100 and 5.14 ms at n = 100,000.
- Observed inputs: 48.7 ns at n = 1 and 22.9 µs at n = 1,000.

### Enclosing workloads for those two sites (`sort_site_workloads`)

| workload                         | before (Develop)       | after                  |
| -------------------------------- | ---------------------- | ---------------------- |
| `fold_observed_constants`, 10    | 78.43 ms (78.24–78.66) | 79.58 ms (79.37–79.80) |
| `fold_observed_constants`, 100   | 799.4 ms (796.3–802.7) | 798.1 ms (795.8–800.4) |
| `fold_observed_constants`, 1,000 | 5.053 s (5.026–5.091)  | 4.419 s (4.400–4.441)  |
| `remove_neuron`, 1,000           | 244.3 µs (243.6–245.5) | 226.3 µs (225.9–226.7) |
| `remove_neuron`, 10,000          | 2.344 ms (2.297–2.375) | 2.314 ms (2.257–2.355) |
| `remove_neuron`, 100,000         | 26.45 ms (26.36–26.56) | 26.10 ms (25.98–26.35) |

The only slower reading is `fold_observed_constants` at 10, about 1.5% (79.58 ms
against 78.43 ms) on a shared host. That is too small to call a regression,
against a sort that is 4× faster at that size.

The enclosing-workload "after" numbers for these two sites were taken before the
width-walk fix. That fix touches only `sort_synapses_canonically`, which neither
workload calls.

```mermaid
flowchart LR
    G["graft_* / prune / aggregate-bypass / affine / bias-fold rewrites"] --> S["sort_synapses_canonically (pub)<br/>cached key, no width walk"]
    R["NEAT-AI-Rebase"] -.->|"can now call"| S
    U["compact_unity_constant merge"] --> UK["own loose key, cached"]
    F["compact_constant_fold observed inputs"] --> FK["own Option&lt;usize&gt; key, cached"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change
  implementation kept in test or benchmark code — evidence:
  `neat-core/tests/canonical_synapse_order.rs` (`reference_sort` pre-change
  copy; sorted, nearly sorted, reversed, shuffled; unknown endpoints; input 2 vs
  10; IF roles; equal triples with different weight bits; missing role;
  duplicates; seeded 200-case sweep; wire order with weight bits, JSON bytes,
  sha256 and `validate_creature_topology` results; graft, prune and
  aggregate-bypass compaction outputs with `activate` score bits),
  `neat-core/tests/sort_key_sites_order.rs`, and the existing
  `neat-core/tests/compact_unity_constant.rs::a_second_tagged_slot_zero_holder_is_merged_into_the_first_as_captured`,
  whose `assert_matches_capture` compares the complete ordered synapse list,
  weight bits included, against a captured pre-change reference — reviewer:
  partial — reason: the reviewer's gaps are handled as follows. (1) The vacuous
  compaction test is replaced by
  `aggregate_bypass_output_is_canonical_and_scores_the_same_through_the_reference_order`,
  which drives a rewrite that re-sorts and asserts a hand-derived order. (2) The
  unity re-sort is covered by the captured-reference test above, which passes.
  (3) Graft errors come from `validate_creature_topology`, whose result is
  compared exactly. The full suite ran in `./quality.sh`.
- **met** — Add a reproducible release-mode Rust benchmark using synthetic
  fixtures — evidence: `neat-core/benches/canonical_synapse_sort.rs`,
  `neat-core/benches/graft_workload.rs`, `neat-core/benches/sort_key_sites.rs`,
  `neat-core/benches/sort_site_workloads.rs`; results under Evidence — reviewer:
  partial — reason: the reviewer's memory gap for the two other sites is closed
  (`sort_key_sites` now prints allocation and peak tables and `keys_only`
  timings), and command, hardware, toolchain and variability are reported above.
  Enclosing workloads are timed, not memory-profiled; the affected operations
  carry the memory figures. No timing thresholds are in CI.
- **met** — Include the evidence in the PR. Only retain changes with a
  reproducible benefit and no material regression on representative workloads —
  evidence: Evidence section above; every change is in Rust; the public API
  change is additive — reviewer: partial — reason: the reviewer could not see
  the evidence, which is in this summary. All three changes show a reproducible
  gain in their own benchmark and enclosing workload, the largest slowdown seen
  is about 1.5% in one noisy workload reading, and existing public contracts are
  unchanged.
- **unrequested** — the new `AGENTS.md` paragraph on `sort_synapses_canonically`
  and the width-oracle sentence — reviewer: unrequested — reason: AGENTS.md is
  where this repo documents single-owner rules, and the issue makes the sorter a
  supported public API.
- **unrequested** — doc correction `u32::MAX` → `usize::MAX` on
  `sort_synapses_canonically` — reviewer: unrequested — reason: the doc on the
  function this PR changes stated the wrong sentinel; comment-only.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer used `AGENTS.md`.

- **violation** — a new public width walk with no ceiling (AGENTS.md "One width
  check for creature JSON", Issue #622) — evidence:
  `neat-core/src/if_graft.rs:1233` — reason: fixed in this diff. The sorter
  resolves `input-N` through `canonical_input_index` and never walks the width.
  `neat-core/tests/creature_width_allocations.rs::canonical_sort_does_not_walk_an_oversized_declared_input`
  failed before the fix ("sort_synapses_canonically allocated 81206096 B against
  a declared input of 1000000") and passes after it.
- **violation** — a vacuous oracle on the compaction case (AGENTS.md oracle
  rules 1 and 3) — evidence: `neat-core/tests/canonical_synapse_order.rs:474` —
  reason: fixed in this diff. It is replaced by the aggregate-bypass test with a
  hand-derived order and a positive control, and the dead `already_canonical`
  branch is removed.
- **clean** — oracle rules 1–5, the Issue #555 single-sorter rule, sort
  stability, an additive public API (Issue #644), the ownership fence, and
  `// SAFETY:` notes on the benches' allocator `unsafe` blocks. AGENTS.md has no
  rule marked as enforced by review only. Optional notes not acted on: the
  `cached_sort_*` test names, and the `HashMap` iteration in
  `sort_key_sites_order.rs`, which catches a lexicographic key every run but a
  deleted sort only on some runs.

## Test Plan

- **Added `neat-core/tests/canonical_synapse_order.rs`.** It holds differential
  tests against `reference_sort`, plus graft, prune and aggregate-bypass output
  tests. Result on the final head: 10 passed.
- **Added `neat-core/tests/sort_key_sites_order.rs`.** It checks that observed
  inputs fold in ascending numeric order, with a hand-derived `2^60` bias.
  Result: 1 passed. It passes on base too, so it pins existing behaviour rather
  than reproducing a fault.
- **Edited `neat-core/tests/creature_width_allocations.rs`.** Added
  `canonical_sort_does_not_walk_an_oversized_declared_input`, which asserts the
  sorted order beside the cost so a no-op sort fails. It was red before the fix
  and is green after it: 11 passed. No existing test in that file was changed.
- **Existing coverage re-run on the final head:**
  - `neat-core/tests/compact_unity_constant.rs`: 51 passed.
  - `neat-core/tests/aggregate_bypass.rs`: 19 passed.
  - `neat-core/tests/if_graft.rs` and
    `neat-core/tests/decision_tree_fixture.rs`: passed.
- **Full gate:** `./quality.sh < /dev/null` passed on commit `34f1f3b` with "✅
  All quality checks passed!". After that, only this summary changed.
