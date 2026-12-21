## Summary

Compaction detaches memetic records from structural copies, borrows opaque JSON
history and compares content without cloning creatures. `omitNoOpCreature: true`
suppresses only successful no-op echoes; defaults and changed candidates stay
compatible. Unfrozen exact-zero cleanup moves current memetic rows, and full
live rows avoid redundant pruning and validation indexes. Raw metadata retains
the original number, Unicode and nesting refusals. Part of #1065.

## Spec

### Intent and Rationale

- Full weight rows and three ancestry snapshots made repeated history copies
  dominate compaction allocations.
- Reuse the canonical rules, `prune_memetic`, cleanup validation and frozen
  narrowing while keeping opaque history outside structural copies.

### Essential Design Decisions

- Preserve intermediate pruning boundaries: restoring a frozen edge must not
  resurrect its pruned memetic row. Surviving values and ancestry remain intact.
- Omission is opt-in and applies separately to nested variants. Benchmarks
  report default and omitted responses; existing bridges retain their default
  creature echo.
- Raw metadata receives a second, streaming serde scan to preserve JSON value
  limits without building a value tree. Nesting accounts for the request,
  creature and memetic containers.
- Moving a record through cleanup still reports record-only pruning, including
  an empty ID-keyed group and native NaN equality behaviour. Full-live pruning
  checks endpoint resolution and excludes numeric labels; lazy validation
  retains runtime-ID precedence and the original row-error order.
- NEAT-AI is not a declared dependency of core. Its authorised consumer change
  must update the bridge, `neatCore.rev`, `neatCore.assetSha256` and vendored
  bundle before enabling omission; the adoption and publication commands are in
  `docs/research/compaction-native-api.md`.

### Undiscoverable Facts

- Worker record: Intent revalidation: unverified — reviewed Develop@8801efd41f29
  — since 2026-12-21T03:56:40Z (issue opened) — NOT verified:
  `bench/IfHeavyFinaliseLargeCreature.ts` is not a file at that path on Develop
  and no commit since the issue was opened touched it, so it was not checked;
  `compact_creature.rs` is named without a directory and is not a file at the
  root of Develop, so it was not checked; `compact_creature_json.rs` is named
  without a directory and is not a file at the root of Develop, so it was not
  checked; `creature.clone` is named without a directory and is not a file at
  the root of Develop, so it was not checked; `src/wasm/WasmCompactCreature.ts`
  is not a file at that path on Develop and no commit since the issue was opened
  touched it, so it was not checked
- **Classification: actionable.** API queries of the resolved compaction,
  creature and cleanup paths found no commits since the issue opened;
  `INTENT.md` returns 404. Develop remained
  `8801efd41f292b321fde7250b9ba8def17ef388a` at final verification.
- Final timings below were independently measured by the Spec reviewer on
  shared aarch64 host `vibe-coder-98458`, 21 December 2026, approximately
  11:10–11:11 UTC, using Rust 1.99.1. Unrelated verification work was running
  on the host. These are synthetic, single-host measurements, not fleet-wide
  measurements. Graft tools were unavailable.

## Evidence

- `neat-core/tests/compact_memetic_allocations.rs::opaque_history_is_allocated_only_for_the_returned_native_records`
  fails on Develop with 933,828 bytes of history growth against a 133,404-byte
  single-record budget, and passes here. Native history growth is bounded by one
  copy per returned no-op record.
- `neat-core/tests/compact_memetic_allocations.rs::omitted_json_responses_allocate_no_value_tree_for_growing_ancestry`
  passes: increasing ancestry from 64 to 256 rows changes neither the omitted
  no-op report nor its allocation totals.
- `neat-core/tests/compact_memetic_allocations.rs::exact_zero_copies_current_weight_rows_only_into_its_returned_record`
  failed before the retry fix with 30,336 bytes of row growth against a
  15,168-byte returned-record budget, and passes after moving the rows.
- Its `pruning_full_live_weight_rows_uses_memory_bounded_by_listed_neurons`
  failed before the pruning proof (9,428 versus 2,500 bytes as edges grew).
  `validation_of_full_live_rows_adds_no_memory_growing_with_synapse_count`
  failed before lazy pair indexes; its stricter no-extra-allocation check
  failed with 8,712 extra bytes before lazy ID indexes. Both pass now.
- Mutations removing the pruning proof's numeric-label, endpoint-resolution
  and empty-bias guards each failed the corresponding public behaviour test;
  all mutations were confined to a disposable checkout and reverted.
- Full-fixture omitted responses allocate 193,352,309 bytes for exact-zero and
  519,334,440 bytes for variants, including parsing and serialisation.

`neat-core/benches/compact_memetic.rs` uses 13,284 neurons, 79,280 synapses,
full weight rows and three ancestry snapshots. Seven adjacent sample pairs
alternate their order. Parsing, serialisation and destruction are included.
Ratios are median paired ratios and are indicative on this shared, parallel
host, never test thresholds.

| Mode      | Default echo ratio | Omitted plain / memetic median seconds | Omitted paired ratio |
| --------- | -----------------: | -------------------------------------: | -------------------: |
| exactZero |             1.816x |                    0.180023 / 0.280418 |           **1.504x** |
| variants  |             1.450x |                    0.470913 / 0.605129 |           **1.273x** |

The requested exact-zero 1.5x target was not established. The executor's final
run on the same implementation measured 1.525x omitted exact-zero and 1.292x
omitted variants. The independent 1.504x result is still above the strict
threshold; host uncertainty does not make it a pass. Further performance work
and a quiet-machine comparison remain outstanding. Deterministic allocation
protection passes.

```mermaid
flowchart LR
    J[JSON request] --> S[Structure and typed references]
    J --> H[Borrowed opaque history]
    S --> C[Canonical rules, pruning and frozen checks]
    C --> O[NoOp with omission requested]
    C --> E[Changed or default response]
    H --> E
```

Backend/library change: native behavioural tests and actual WASM execution
provide the evidence. Local bundles qualified source revision
`c547a59e5450f8d08dece105b851f4a698f4dabd` before the retry's row-moving and
index changes; they do not qualify the final retry source or prove publication.
Issue provenance: #1065 — exactZero and variants compaction spend most of their
time cloning the memetic record (about 4x on fleet creatures; NEAT-AI#4316).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — A native test or bench on a creature of about 13k neurons and
  80k synapses with full memetic rows and 3 ancestry snapshots shows `exactZero`
  within 1.5x of the same creature with no memetic. — evidence:
  `neat-core/benches/compact_memetic.rs`, independently run with stdin from
  `/dev/null`: 1.816x default and 1.504x with `omitNoOpCreature: true`.
  — reviewer: partial — reason: neither measurement establishes the strict
  1.5x target; further performance work and quiet-machine confirmation remain.
- **met** — `variants` mode on that creature is within 1.5x of its no-memetic
  time. — evidence: `neat-core/benches/compact_memetic.rs`, independently
  measured at 1.450x default and 1.273x with `omitNoOpCreature: true` on this
  shared host. — reviewer: met
- **partial** — Existing exact-zero, cleanup and compaction tests pass with
  unchanged expected values, including the memetic-pruning cases
  (`removes_exact_zeros_and_keeps_memetic` and NEAT-AI-Lamarck#197). — evidence:
  `neat-core/src/compact_exact_zero.rs::tests::removes_exact_zeros_and_keeps_memetic`,
  `neat-core/tests/prune_cleanup.rs::the_memetic_record_is_pruned_of_the_structure_the_cleanup_removed`,
  and independent `cargo test --workspace < /dev/null` (2,646 passed, zero
  failed, one existing opt-in test ignored). — reviewer: partial — reason:
  graph, numerical and memetic expectations are unchanged, but the existing
  `malformed/unknown_key` expected message in
  `neat-core/tests/golden/compact_wasm_parity.json` adds `omitNoOpCreature` to
  the accepted-field diagnostic. The justified update means the literal
  unchanged-expected-values criterion is only partially satisfied.
- **missing** — WASM bundle published so NEAT-AI can pin it for #4316.
  — reviewer: missing — reason: after merge,
  `.github/workflows/wasm-bundle.yml` must publish and verify both merged-SHA
  archives and their `.sha256` sidecars. The workflow triggers only on pushes
  to `Develop`; the latest observed successful publication run is for unchanged
  base `8801efd41f292b321fde7250b9ba8def17ef388a`. The branch-head release was
  not found, and no assets or checksums for this change have been observed.
  `docs/research/compaction-native-api.md` provides the download, checksum and
  archive-verification commands and names NEAT-AI’s required pin/bridge
  adoption.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The independent Standards reviewer inspected the diff. `CODING-STANDARDS.md`
is absent from the repository and base, so repository-specific compliance
remains unassessed; no substitute policy was used. The following are scoped
source-review findings, not a claim that the missing standards were checked.
The reviewer did not execute tests or verify timing claims.

- **clean** — Ownership and cleanup: structural copies, moved records,
  intermediate pruning and frozen narrowing; owned cleanup accounts for
  removed references, empty ID groups and native NaN equality behaviour.
- **clean** — Pruning and validation: the full-live proof checks endpoint
  resolution and excludes numeric labels; lazy indexes preserve endpoint
  checks and row-error ordering, with general validation for reordered rows.
- **clean** — JSON compatibility and security: omission is opt-in and limited
  to successful no-ops; changed candidates remain present; borrowed metadata
  receives number, Unicode and depth validation. No product filesystem,
  network or authentication operations were added.
- **clean** — Test design: concrete content, pruning, errors and allocation
  growth; an independent pre-change comparison oracle; controls for unresolved
  endpoints, numeric IDs, dangling biases, empty groups and NaN records.
- **clean** — Allocator safety: operations forward original arguments to
  `System`, with a documented safety rationale.

## Test Plan

- `neat-core/tests/compact_memetic.rs`: all 14 cases passed, including
  `exact_zero_prunes_current_rows_but_preserves_history_and_surviving_values`,
  `narrowing_a_zero_prune_preserves_its_original_memetic_pruning`,
  `variants_keep_safe_history_when_only_the_aggressive_candidate_changes` and
  `a_live_malformed_memetic_row_is_still_refused_at_cleanup`.
- Its new `opaque_history_still_refuses_numbers_outside_the_json_value_range`
  and `opaque_history_keeps_string_validation_and_the_request_depth_limit`
  passed on Develop, failed against the checkpointed raw reader before the fix,
  and pass here. They cover direct/nested positive and negative overflow,
  malformed Unicode, maximum accepted nesting and the first refused depth, with
  legal controls.
- `neat-core/tests/compact_memetic_allocations.rs`: all five allocation tests
  passed. The history-copy regression was observed failing on Develop in the
  earlier execution; the retry's three allocation regressions were observed
  red before their corresponding optimisations. Empty ID groups, native NaNs,
  unresolved endpoints, numeric-ID precedence, dangling biases and reordered
  or repeated rows were characterised green on pre-retry `cb8d851` and remain
  green here.
- The retry's 190 focused native tests passed, covering JSON compaction,
  exact-zero, memetic pruning/validation, frozen narrowing and cleanup. The Spec
  reviewer independently ran the workspace tests and benchmark with stdin from
  `/dev/null`; their verdicts and measurements are recorded above.
- The retry's `./quality.sh < /dev/null` passed, including all 932 bats cases,
  all-feature workspace tests, doctests, Clippy, type checks, dependency audits,
  documentation and release compilation. Documentation spelling and
  `git diff --check` passed.
- `neat-core/src/compact_creature.rs::content_comparison_tests::content_equality_preserves_wire_fields_float_rules_and_stable_duplicate_order`
  passed through the workspace gate against the pre-change comparison oracle.
- `neat-core/tests/compact_creature_json.rs` adds four golden omission/candidate
  cases. No existing behaviour assertion was removed. The prior
  malformed-request expectation adds `omitNoOpCreature` to the accepted-field
  diagnostic; the unknown-field refusal remains protected. No twinned rule
  requiring a second implementation was found.
- In the earlier execution, focused native tests, targeted Clippy, formatting
  and `git diff --check` passed. `./quality.sh < /dev/null` passed, including
  932 bats cases, all-feature workspace tests, doctests, Clippy, type checks,
  dependency audits,
  documentation and release compilation. The first gate attempt caught a test
  closure missing its type annotation; the corrected focused checks and full
  rerun passed.
- Earlier downstream gate: `scripts/check-downstream-consumers.sh` compiled
  all seven registered consumers against the pre-retry candidate.
- Earlier WASM qualification: stable 1.99.1 wasm32 check/release build and
  nightly-2026-12-19 wasm64 build-std release build passed with wasm-bindgen CLI
  0.2.130.
  `scripts/check_wasm64_bundle.ts` passed both bundles;
  `scripts/check_wasm_compact_parity.ts` passed 137 cases on each;
  `scripts/check_wasm_arch_parity.ts` matched 485 values bit for bit. Both local
  archives passed `scripts/verify-wasm-bundle.sh` with the committed source
  revision. Builds emitted existing deprecation warnings. These bundles precede
  the retry changes; final-source WASM qualification remains for CI/publication.
- `cargo bench -p neat-core --bench compact_memetic` completed with the results
  above in the independent review. The executor's mutation checkout and its
  separate build target were removed, with no mutations left in the branch.

## Merge verification

PR CI and maintainer review remain pending. After merge, observe both assets and
verify their checksum sidecars under `wasm-bundle-<merged-sha>` before the
authorised NEAT-AI pin and bridge adoption. Local builds do not satisfy publication.

Not performed: quiet-machine timing confirmation, post-merge publication and
consumer adoption, final-source WASM qualification, and the existing opt-in
production-fixture differential. Remaining gaps: the exact-zero 1.5x target is
not met by the observed measurements, and the additive diagnostic prevents a
literal unchanged-expected-values claim. The consumer must opt in to obtain
omitted responses. The pull request remains Part of #1065.
