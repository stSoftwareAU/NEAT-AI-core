# One corpus reader for Forests, Ockham and Rebase (Issue #996)

## Summary

Adds `neat_core::corpus`, the one owner of the NEAT-AI family corpus identity
and the bounded-memory record streaming. NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Rebase each carry a copy today. The module is Ockham's `corpus.rs` (the
superset of the three) moved verbatim; only the `crate::` import and the docs
changed. It holds `CorpusInfo` / `corpus_info`, `RecordChunk`, `RecordRange`,
`for_each_chunk` / `for_each_selected_chunk` and `write_bin_file`. `mix` and
`read_up_to` are private. The module is gated
`cfg(not(target_family = "wasm"))`, so the wasm bundle is unchanged. The
consumer cut-overs happen in the three consumer repos after release, so this is
core's half only. Part of #996.

## Spec

### Intent and Rationale

- Three copies of one digest drift apart silently. A changed digest changes
  every consumer's cache key, so the digest needs a single owner, pinned by a
  literal.
- Ockham's copy was taken as the base because Ockham builds its `for_each_chunk`
  on `for_each_selected_chunk`. With both in core, Ockham can delete its
  streaming loop entirely. Leaving the selected-range variant in Ockham would
  have kept a second copy of the record-decoding loop there.

### Essential Design Decisions

- The digest is the fleet convention, unchanged: FNV-style 64-bit mix over the
  widths, then per file its length, name, first 64 bytes, and last 64 bytes when
  the file is longer than 64. `neat-core/tests/corpus_identity.rs` pins it with
  `2a0b70a1dd58babd`, computed outside Rust by a Python re-implementation of the
  rule.
- Native-only through a `target_family` cfg rather than a feature flag, matching
  the repo's wasm cfg rule. No crate-root re-exports, so callers use
  `neat_core::corpus::…`.
- Behaviour is kept exactly as in the copies, including two edge cases.
  `for_each_chunk` answers `Ok(0)` for a missing directory, where `corpus_info`
  refuses it. A `0 + 0` width panics on a zero record size. Changing either
  would make the cut-over a behaviour change.
- Additive public API only, so no RELEASING.md breaking-change entry is needed.

### Undiscoverable Facts

- Intent revalidation record: "Intent revalidation: unverified — reviewed
  Develop@ef2cab068dfd — since 2026-12-15T23:10:40Z (issue opened)". The
  worker's check was unverified, because the named files live in other repos.
  Classification: **actionable**. This repo has no `INTENT.md`, and
  `gh api …/commits?sha=Develop&since=2026-12-15T23:10:40Z&path=neat-core/src/training_data.rs`
  returned no commits.
- The family copies were read through `gh api` from each repo's default branch:
  `forests/src/corpus.rs` (255 lines), `ockham/src/corpus.rs` (462) and
  `rebase/src/corpus.rs` (177).
- Forests, Ockham and Rebase are registered downstream consumers
  (`scripts/downstream-consumers.txt`), not dependencies this repo's manifest
  declares. This run therefore cannot push the cut-overs.

## Evidence

Backend/library change, no UI.

```mermaid
flowchart LR
    C["neat_core::corpus<br/>corpus_info · for_each_chunk ·<br/>for_each_selected_chunk · write_bin_file"]
    F["NEAT-AI-Forests"] -.->|"after pin move"| C
    O["NEAT-AI-Ockham"] -.->|"after pin move"| C
    R["NEAT-AI-Rebase<br/>(moves first)"] -.->|"after pin move"| C
```

- `neat-core/tests/corpus_identity.rs::the_fleet_corpus_identity_is_unchanged_for_a_fixed_corpus`
  pins the identity literal on a fixture that exercises both the head-only path
  (a 36-byte file) and the head-and-tail path (a 120-byte file).
- `neat-core/tests/corpus_identity.rs::serialised_corpus_info_uses_camel_case_keys`
  pins the JSON shape the consumers persist.
- The `neat-core/src/corpus.rs` unit tests come from the copies:
  Forests/Ockham's `identity_is_stable_and_changes_with_content`,
  `chunks_cover_every_record_in_order`, `misaligned_file_is_rejected`,
  `selected_ranges_visit_only_the_requested_records_across_files`,
  `an_empty_plan_visits_nothing_and_a_full_plan_matches_for_each_chunk`,
  `out_of_order_or_overlapping_ranges_are_rejected` and
  `breaking_stops_the_scan_early`, plus Rebase's
  `widths_participate_in_the_identity` and
  `an_empty_or_missing_directory_fails_closed`.

### Consumer cut-over runbook (step 3)

Rebase goes first, because Forests' pin must agree with Rebase's. In each repo,
once a release containing this change is tagged:

1. Run `scripts/family-pins.sh` to move the `neat-core` pin.
2. Delete the local `corpus_info`, `mix`, `read_up_to`, `RecordChunk`,
   `for_each_chunk` (and, in Ockham, `RecordRange` / `for_each_selected_chunk`)
   and `write_bin_file`.
3. Import them from `neat_core::corpus`, keeping any repo-only behaviour as a
   thin wrapper.
4. Before deleting the local copy, add a literal test there asserting
   `2a0b70a1dd58babd` on the fixture in `neat-core/tests/corpus_identity.rs`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — No repo other than NEAT-AI-core defines `corpus_info`,
  `read_up_to` or `for_each_chunk`. — reviewer: missing — reason: external: the
  deletions land in NEAT-AI-Rebase, NEAT-AI-Forests and NEAT-AI-Ockham. This
  repo's manifest does not declare them, so this run cannot push there. Each
  repo's own run follows the runbook above after neat-core is released.
- **partial** — Corpus identity hashes are unchanged for the same files (pin
  this with a literal test before the move). — evidence:
  `neat-core/tests/corpus_identity.rs::the_fleet_corpus_identity_is_unchanged_for_a_fixed_corpus`
  (literal `2a0b70a1dd58babd`, computed independently in Python and recomputed
  by the reviewer) — reviewer: partial — reason: external: the core half is
  pinned, but the same literal still has to be pinned in each consumer repo
  before its local copy is deleted (runbook step 4).
- **partial** — `./quality.sh` passes in all four repos. — evidence:
  `./quality.sh` exited 0 on this branch (`ded6380`) — reviewer: partial —
  reason: external: the gate for the three consumer repos runs in their own
  cut-over PRs.
- **unrequested** — `RecordRange` and `for_each_selected_chunk` moved into core
  with the rest of Ockham's reader. — reviewer: unrequested — reason: Ockham's
  `for_each_chunk` is built on them, so keeping them in Ockham would keep a
  second copy of the record-decoding loop rather than a thin wrapper.
- **unrequested** — The `corpus` entry in the AGENTS.md repository layout. —
  reviewer: unrequested — reason: a docs entry owed for the new public module,
  matching the `propagate_layout` entry above it.
- **unrequested** — The extra tests
  `serialised_corpus_info_uses_camel_case_keys` and Ockham's range tests. —
  reviewer: unrequested — reason: they pin behaviour the consumers rely on (the
  persisted JSON shape, sampled scans) and that core now owns.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The reviewer checked against the repo's AGENTS.md (this repo has
  no `CODING-STANDARDS.md`) and found no violations. Areas checked:
  - TDD, with each behaviour tested.
  - "What" tests, with no private-field or call-order assertions.
  - Oracle rule 1: the literal was recomputed independently, and the copy is
    verbatim from the Forests copy.
  - Oracle rule 3: the expected values are derived by hand, with no vacuous
    oracles.
  - The wasm cfg rule: `target_family`, not `target_arch`.
  - Australian English.
  - Docs owed with code.
  - The ownership fence.

  No existing test's expected value changed. The reviewer's optional notes, all
  kept on purpose and recorded under Essential Design Decisions:
  - `Ok(0)` on a missing directory in `for_each_chunk`.
  - A zero-width panic.
  - No test for a range that ends exactly on a file boundary.

  The named `spec-reviewer` and `standards-reviewer` agents failed with HTTP 429
  ("You've reached your Fable limit"). Both reviews were run by general-purpose
  agents with the same brief.

## Test Plan

- Added `neat-core/src/corpus.rs` (9 unit tests in `mod tests`) and
  `neat-core/tests/corpus_identity.rs` (2 tests). No existing test was edited.
- `cargo test -p neat-core --lib corpus` passed: 9 corpus tests plus 1
  name-matched `training_bin_stream` test.
- `cargo test -p neat-core --test corpus_identity` passed: 2 tests.
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean, and so was
  `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core --no-deps`.
- `./quality.sh < /dev/null` exited 0 on `ded6380`.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown` (the
  target is not installed here). The module is compiled out on wasm, and no
  existing wasm code changed.
