## Summary

Compaction detaches memetic records from structural copies, borrows opaque JSON
history and compares content without cloning creatures. `omitNoOpCreature: true`
suppresses only successful no-op echoes; defaults and changed candidates stay
compatible. Raw metadata retains the original number, Unicode and nesting
refusals. Part of #1065.

## Spec

### Intent and Rationale

- Full weight rows and three ancestry snapshots made repeated history copies
  dominate compaction allocations.
- Reuse the canonical rules, `prune_memetic`, cleanup validation and frozen
  narrowing while keeping opaque history outside structural copies.

### Essential Design Decisions

- Preserve intermediate pruning boundaries: restoring a frozen edge must not
  resurrect its pruned memetic row. Surviving values and ancestry remain intact.
- Omission is opt-in and applies separately to nested variants. Performance
  measurements below use that option; existing bridges retain their default
  creature echo.
- Raw metadata receives a second, streaming serde scan to preserve JSON value
  limits without building a value tree. Nesting accounts for the request,
  creature and memetic containers.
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
- Timings are synthetic, single-host measurements from shared aarch64 host
  `vibe-coder-98458`, 21 December 2026, approximately 10:10–10:14 UTC. They are
  not fleet-wide measurements. Graft tools were unavailable.
- Independent reviewers were not dispatched because the executor instruction
  explicitly says “Do not delegate”. The assessments below claim no reviewer
  provenance.

## Evidence

- `neat-core/tests/compact_memetic_allocations.rs::opaque_history_is_allocated_only_for_the_returned_native_records`
  fails on Develop with 933,828 bytes of history growth against a 133,404-byte
  single-record budget, and passes here. Native history growth is bounded by one
  copy per returned no-op record.
- `neat-core/tests/compact_memetic_allocations.rs::omitted_json_responses_allocate_no_value_tree_for_growing_ancestry`
  passes: increasing ancestry from 64 to 256 rows changes neither the omitted
  no-op report nor its allocation totals.
- Full-fixture omitted responses allocate 203,866,622 bytes for exact-zero and
  523,430,556 bytes for variants, including parsing and serialisation.

`neat-core/benches/compact_memetic.rs` uses 13,284 neurons, 79,280 synapses,
full weight rows and three ancestry snapshots. Seven adjacent sample pairs
alternate their order. Parsing, serialisation and destruction are included.
Ratios are median paired ratios and are indicative on this shared, parallel
host, never test thresholds.

| Mode      | Default echo ratio | Omitted plain / memetic median seconds | Omitted paired ratio |
| --------- | -----------------: | -------------------------------------: | -------------------: |
| exactZero |             1.889x |                    0.160350 / 0.274481 |           **1.693x** |
| variants  |             1.545x |                    0.476705 / 0.593180 |           **1.199x** |

The requested exact-zero 1.5x target was not established in this run. **Owner
step:** run `cargo bench -p neat-core --bench compact_memetic` on a quiet
machine to assess that target; deterministic allocation protection passes here.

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
`c547a59e5450f8d08dece105b851f4a698f4dabd`; this is not publication evidence.
Issue provenance: #1065 — exactZero and variants compaction spend most of their
time cloning the memetic record (about 4x on fleet creatures; NEAT-AI#4316).

## Acceptance Criteria

These are executor assessments, not independent reviewer verdicts, under the
explicit no-delegation instruction.

- **partial** — A native test or bench on a creature of about 13k neurons and
  80k synapses with full memetic rows and 3 ancestry snapshots shows `exactZero`
  within 1.5x of the same creature with no memetic. — evidence:
  `neat-core/benches/compact_memetic.rs`, 1.693x with `omitNoOpCreature: true`.
  — reason: external: the quiet-machine timing comparison remains outstanding;
  this shared-host measurement does not establish the requested threshold.
- **met** — `variants` mode on that creature is within 1.5x of its no-memetic
  time. — evidence: `neat-core/benches/compact_memetic.rs`, 1.199x with
  `omitNoOpCreature: true`, as an indicative measurement.
- **met** — Existing exact-zero, cleanup and compaction tests pass with
  unchanged expected values, including the memetic-pruning cases
  (`removes_exact_zeros_and_keeps_memetic` and NEAT-AI-Lamarck#197). — evidence:
  `neat-core/src/compact_exact_zero.rs::tests::removes_exact_zeros_and_keeps_memetic`,
  `neat-core/tests/prune_cleanup.rs::the_memetic_record_is_pruned_of_the_structure_the_cleanup_removed`,
  full workspace tests through the quality gate, and 137 compaction parity cases
  per WASM bundle. Graph, numerical and memetic expectations remain unchanged;
  the additive request-field diagnostic is recorded below.
- **missing** — WASM bundle published so NEAT-AI can pin it for #4316. — reason:
  external: after merge, `.github/workflows/wasm-bundle.yml` must publish and
  verify both merged-SHA archives and their `.sha256` sidecars. No merged-SHA
  assets or checksums have been observed for this change.
  `docs/research/compaction-native-api.md` provides the download, checksum and
  archive-verification commands and names NEAT-AI’s required pin/bridge
  adoption.

## Standards Review

Independent review was not run under the explicit no-delegation instruction; no
independent-review marker or verdict is emitted. Self-review checked canonical
pruning ownership, validation and frozen checks, stable equality rules,
unchanged public signatures, JSON encoding, test oracles and staged-file safety.

Security self-check: typed input uses the canonical serde types; opaque metadata
uses serde validation and encoding. No product filesystem, network or
authentication path was added. The existing serde_json dependency gains
`raw_value`; staged working files contain no hidden paths or credentials.

## Test Plan

- `neat-core/tests/compact_memetic.rs`: all 12 cases passed, including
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
- `neat-core/tests/compact_memetic_allocations.rs`: both allocation tests
  passed; the native history-copy regression was observed failing on Develop in
  this run. The original omission regression was observed red on base in the
  earlier execution; this run rechecked its passing behaviour.
- `neat-core/src/compact_creature.rs::content_comparison_tests::content_equality_preserves_wire_fields_float_rules_and_stable_duplicate_order`
  passed through the workspace gate against the pre-change comparison oracle.
- `neat-core/tests/compact_creature_json.rs` adds four golden omission/candidate
  cases. No existing behaviour assertion was removed. The prior
  malformed-request expectation adds `omitNoOpCreature` to the accepted-field
  diagnostic; the unknown-field refusal remains protected. No twinned rule
  requiring a second implementation was found.
- Focused native tests, targeted Clippy, formatting and `git diff --check`
  passed. `./quality.sh < /dev/null` passed, including 932 bats cases,
  all-feature workspace tests, doctests, Clippy, type checks, dependency audits,
  documentation and release compilation. The first gate attempt caught a test
  closure missing its type annotation; the corrected focused checks and full
  rerun passed.
- `scripts/check-downstream-consumers.sh`: all seven registered consumers
  compiled against the candidate.
- WASM: stable 1.99.1 wasm32 check/release build and nightly-2026-12-19 wasm64
  build-std release build passed with wasm-bindgen CLI 0.2.130.
  `scripts/check_wasm64_bundle.ts` passed both bundles;
  `scripts/check_wasm_compact_parity.ts` passed 137 cases on each;
  `scripts/check_wasm_arch_parity.ts` matched 485 values bit for bit. Both local
  archives passed `scripts/verify-wasm-bundle.sh` with the committed source
  revision. Builds emitted existing deprecation warnings.
- `cargo bench -p neat-core --bench compact_memetic` completed with the results
  above. Final documentation spelling and Mermaid checks passed. Temporary
  worktrees, toolchains, bundles and logs were removed.

## Merge verification

CI and code review remain pending. After merge, observe both assets and verify
their checksum sidecars under `wasm-bundle-<merged-sha>` before the authorised
NEAT-AI pin and bridge adoption. Local builds do not satisfy publication.

Not performed: quiet-machine timing confirmation, post-merge publication and
consumer adoption, independent review, and the existing opt-in
production-fixture differential. Remaining risks: the exact-zero 1.5x target is
unverified and the consumer must opt in to obtain omitted responses.
