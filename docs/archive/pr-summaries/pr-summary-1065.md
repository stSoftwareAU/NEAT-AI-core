## Summary

Compaction now detaches memetic data from structural rule copies, borrows opaque JSON history, and compares borrowed content. `omitNoOpCreature: true` removes the unused no-op echo while preserving default responses and changed candidates. Part of #1065.

## Spec

### Intent and Rationale

- Full memetic rows and three ancestry snapshots dominated compaction allocations; structural rules do not need to copy that history.
- Keep the existing primitives, validation, pruning and frozen narrowing as the implementation owners.

### Essential Design Decisions

- Pruning cannot simply move to the final graph: frozen narrowing can restore an edge after its memetic row was removed. References retain their original pruning boundaries; opaque history stays separate.
- Omission is opt-in and applies independently to nested variants. Existing NEAT-AI bridges still receive their required creature; the 1.5x measurements below use the opt-in.
- NEAT-AI is not a declared dependency of core, so its bridge and bundle pin were not edited. The adoption contract and post-publication command are in `docs/research/compaction-native-api.md`.

### Undiscoverable Facts

- Worker record: Intent revalidation: unverified — reviewed Develop@8801efd41f29 — since 2026-12-21T03:56:40Z (issue opened) — NOT verified: `bench/IfHeavyFinaliseLargeCreature.ts` is not a file at that path on Develop and no commit since the issue was opened touched it, so it was not checked; `compact_creature.rs` is named without a directory and is not a file at the root of Develop, so it was not checked; `compact_creature_json.rs` is named without a directory and is not a file at the root of Develop, so it was not checked; `creature.clone` is named without a directory and is not a file at the root of Develop, so it was not checked; `src/wasm/WasmCompactCreature.ts` is not a file at that path on Develop and no commit since the issue was opened touched it, so it was not checked
- **Classification: actionable.** API queries of the resolved core paths found no commits since the issue opened; `INTENT.md` is absent. The bridge path belongs to NEAT-AI. Baseline: `8801efd41f292b321fde7250b9ba8def17ef388a`.
- Measurements are synthetic, single-host evidence from shared aarch64 host `vibe-coder-18189` on 21 December 2026. Graft tools were unavailable; source inspection used bounded reads.

## Evidence

- `neat-core/tests/compact_memetic_allocations.rs::opaque_history_is_allocated_only_for_the_returned_native_records` budgets history growth against independently measured owned-record copies. The base exact-zero path allocated seven copies: 933,828 bytes of growth against a 133,404-byte single-record budget. For these no-op native calls, history growth is bounded by one copy per returned record.
- `neat-core/tests/compact_memetic_allocations.rs::omitted_json_responses_allocate_no_value_tree_for_growing_ancestry` returns identical no-op reports with identical allocation totals when ancestry grows from 64 to 256 rows.
- On the full fixture, total allocation volume with memetic fell from 2,439,586,652 to 203,866,622 bytes for exact-zero, and from 5,695,162,861 to 523,430,556 bytes for variants (base default response versus candidate omitted response).

`neat-core/benches/compact_memetic.rs` uses 13,284 neurons, 79,280 synapses, full weight rows and three ancestry snapshots. Seven adjacent sample pairs alternate their order. Times include request parsing, response serialisation and result destruction; ratios are median paired ratios. These timings are indicative on a shared, parallel host, never test thresholds.

| Mode | Base default ratio | Candidate default ratio | Omitted plain / memetic median seconds | Omitted paired ratio |
|---|---:|---:|---:|---:|
| exactZero | 8.066x | 1.688x | 0.133779 / 0.194949 | **1.475x** |
| variants | 11.369x | 1.672x | 0.421778 / 0.495877 | **1.233x** |

The default echo still has a measurable cost. NEAT-AI must adopt the opt-in after pinning the published bundle to obtain the omitted-response measurements.

```mermaid
flowchart LR
    J[JSON request] --> S[Structure and typed references]
    J --> H[Borrowed opaque history]
    S --> C[Canonical rules, pruning and frozen checks]
    C --> O[NoOp with omission requested]
    C --> E[Changed or default response]
    H --> E
```

Backend/library change: native tests and actual WASM execution provide the evidence. Issue provenance: #1065 — exactZero and variants compaction spend most of their time cloning the memetic record (about 4x on fleet creatures; NEAT-AI#4316).

## Acceptance Criteria

These are executor assessments supported by the runs below. Independent reviewers were not dispatched because the executor instruction explicitly says “Do not delegate”; no reviewer verdict or provenance is claimed.

- **met** — A native test or bench on a creature of about 13k neurons and 80k synapses with full memetic rows and 3 ancestry snapshots shows `exactZero` within 1.5x of the same creature with no memetic. — evidence: `neat-core/benches/compact_memetic.rs`, 1.475x with `omitNoOpCreature: true`.
- **met** — `variants` mode on that creature is within 1.5x of its no-memetic time. — evidence: `neat-core/benches/compact_memetic.rs`, 1.233x with the opt-in.
- **met** — Existing exact-zero, cleanup and compaction tests pass with unchanged expected values, including the memetic-pruning cases (`removes_exact_zeros_and_keeps_memetic` and NEAT-AI-Lamarck#197). — evidence: `neat-core/src/compact_exact_zero.rs::tests::removes_exact_zeros_and_keeps_memetic`, `neat-core/tests/prune_cleanup.rs::the_memetic_record_is_pruned_of_the_structure_the_cleanup_removed`, workspace tests and full quality gate passed. Graph, numeric and memetic expectations are unchanged; the additive request field changes one malformed-request field inventory, as recorded below.
- **missing** — WASM bundle published so NEAT-AI can pin it for #4316. — reason: external: after merge, `.github/workflows/wasm-bundle.yml` must publish and verify both merged-SHA assets; NEAT-AI's authorised release process must adopt the bridge option and pin. The existing workflow was inspected and both bundles were built and qualified locally. `docs/research/compaction-native-api.md` contains the asset-observation command and bridge contract.

## Standards Review

Independent review was not run under the explicit no-delegation instruction. Self-review checked canonical pruning ownership, preserved validation/frozen checks, stable equality rules, JSON encoding, unchanged public signatures, deterministic allocation tests and staged-file safety. No independent-review marker is emitted.

Security self-check: typed input still uses the canonical serde types; opaque values are borrowed through the JSON raw-value parser and written through serde. No product filesystem, network or authentication path was added. The existing serde_json dependency gains its `raw_value` feature. Own staged sets contained only named working files, with no hidden paths or credentials.

## Test Plan

- New `neat-core/tests/compact_memetic.rs` contracts include `exact_zero_prunes_current_rows_but_preserves_history_and_surviving_values`, `narrowing_a_zero_prune_preserves_its_original_memetic_pruning`, `variants_keep_safe_history_when_only_the_aggressive_candidate_changes` and `a_live_malformed_memetic_row_is_still_refused_at_cleanup`.
- New `neat-core/tests/compact_memetic_allocations.rs` checks the native history-copy budget and allocation-free ancestry growth in omitted responses. The omission contract was observed red on base (unknown request field), and the allocation regression was observed red on base; both pass on the candidate. The five initial behaviour characterisations passed on base.
- `neat-core/src/compact_creature.rs::content_comparison_tests::content_equality_preserves_wire_fields_float_rules_and_stable_duplicate_order` compares the borrowed implementation against the pre-change canonicalisation, including signed zero, NaN, metadata and stable duplicate ordering.
- `neat-core/tests/compact_creature_json.rs` adds four golden cases for omitted no-ops and changed candidates. No existing behaviour assertion was removed. The sole prior golden expectation edit adds `omitNoOpCreature` to the accepted-field diagnostic; the unknown-field refusal remains protected.
- `cargo test --workspace -q`: passed. The existing ignored production-fixture differential in `neat-core/src/compact_constant_fold.rs` remains opt-in and was not run.
- `./quality.sh < /dev/null`: passed, including 932 bats cases, all-feature Rust tests, doctests, formatting, Clippy, type checks, dependency audits, documentation and release build. An earlier spelling false positive on a Rust module identifier was fixed with a line-scoped annotation; the focused spelling and Clippy checks passed before the successful gate rerun.
- `scripts/check-downstream-consumers.sh`: passed; all seven registered consumers compile against the candidate.
- WASM: stable wasm32 check/release build and nightly-2026-12-19 wasm64 build-std release build passed with the locked wasm-bindgen CLI version. `scripts/check_wasm64_bundle.ts` passed both bundles, `scripts/check_wasm_compact_parity.ts` passed 137 cases on each, and `scripts/check_wasm_arch_parity.ts` matched 485 values bit for bit. Builds emitted existing deprecation warnings.
- `cargo bench -p neat-core --bench compact_memetic` and the same harness on base with `-- --legacy-only`: passed. Temporary worktrees, toolchains, bundles and logs were removed.

## Merge verification

CI and independent code review remain pending. After merge, observe both assets under `wasm-bundle-<merged-sha>` before the NEAT-AI pin/adoption; local builds are not publication evidence.

Not performed: post-merge publication/consumer adoption, independent review, and the existing opt-in production-fixture differential. Remaining risks: host-dependent timings and the consumer still needing to opt in.
