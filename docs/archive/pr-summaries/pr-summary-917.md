# PR summary — Issue #917

## Summary

Adds `neat-core/src/compact_smooth_deletion.rs`, a candidate class of its own:
one uncompensated deletion of one untyped synapse into a smooth squash per
candidate, smallest `|weight|` × caller-supplied source range first. Core
proposes; the caller scores; core scans no corpus. Closes #917.

- `propose_smooth_synapse_deletions(creature, source_ranges, tags)` returns the
  ordered `SmoothSynapseDeletion`s (key, weight, range, product).
- `delete_smooth_synapse(creature, deletion, tags)` builds the trial: the
  creature minus exactly that synapse, every neuron and bias unchanged, no
  compaction; `None` when the candidate is no longer eligible on that creature.
- `score_smooth_synapse_deletions(...)` is the optional driver: each candidate
  is scored in its own creature and kept only on a strictly higher score than
  the creature it was removed from.
- `compact_score_verified.rs` now owns one `score_trial` step (deadline poll,
  scorer error, finite check) that both drivers call, and exposes `key_of` /
  `improves` as `pub(crate)`; `compact_constant_fold::untyped` is `pub(crate)`
  so the "untyped" rule has one owner.
- README gains a "Smooth-synapse deletion candidates (Issue #917)" paragraph.

## Spec

### Intent and Rationale

- The scorer kept accepting the same one-synapse, bias-unchanged deletion; the
  #895 bisection batches edges, and one losing edge fails a batch that hides a
  smaller winning edge. A per-candidate class keeps every candidate independent.
- Proposal is a pure O(V + E log E) function so the caller can re-propose on
  every creature after an acceptance.

### Essential Design Decisions

- "Smooth" is `!is_aggregate() && !is_discontinuous()` on the destination's
  squash — the existing owners of those sets. It excludes the issue's STEP,
  MINIMUM, MAXIMUM, BIPOLAR and IF, and also MEAN, StdInverse, Exponential,
  LogSigmoid and TAN.
- A hidden or constant source must keep another outward synapse: cutting its
  last one makes an invalid creature (validation rules 16/18) and would force a
  neuron removal, while every accepted edit in the issue kept the neuron count.
- No range for a source means no proposal (no removal from weight alone); a NaN,
  infinite or negative range or a duplicate source is refused with a typed
  error. Frozen synapses and frozen destinations are skipped, as in every pass.
- The driver reuses `improves`, so a supplied out-of-sample score must also not
  get worse, the same rule as `score_verified_prune`; a `Changed` result drops
  the memetic record, as every changing compaction does.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@d953a95c8ece — since
  2026-12-05T23:46:06Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The skipped band `[1e-6, 3e-6]` (inclusive) and the strictly-higher rule come
  from the paired full-corpus `rust_scorer --gpu=off` runs recorded on #895 and
  #917, not from anything in this repository.

## Evidence

Backend/library change only; no UI. Behaviour is covered by
`neat-core/tests/compact_smooth_deletion.rs` (29 tests), including a forward
pass check that a deleted edge from a zero-valued source leaves the output at
the hand-derived 1.1.

```mermaid
flowchart LR
    C["creature + caller source ranges"] --> P["propose_smooth_synapse_deletions<br/>ordered by |w| x range"]
    P --> D["delete_smooth_synapse<br/>one synapse, bias unchanged"]
    D --> S["caller scorer"]
    S -->|"strictly higher"| A["keep; next candidate on this creature"]
    S -->|"otherwise"| R["drop only this candidate"]
```

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — DRY / one owner per rule: the driver restated
  `score_verified_prune`'s scoring step — evidence:
  `neat-core/src/compact_smooth_deletion.rs` — reason: fixed in this diff
  (`score_trial` in `neat-core/src/compact_score_verified.rs`, called by both
  drivers)
- **clean** — "what" tests, oracle rules 1 and 3 (review-enforced; derived
  expected values, positive controls beside each negative case),
  aggregate/discontinuous sets read from their owners, width check first, fail
  loud on bad ranges and scores, no test-only production members, Australian
  English, additive public API only (Issue #644), docs match code. The
  reviewer's optional notes were also acted on: empty type string treated as
  untyped via `compact_constant_fold::untyped`, the hidden-source fixture
  rebuilt as a valid creature, and the squash sweep extended to
  StdInverse/Exponential/LogSigmoid.

## Test Plan

- Added `neat-core/tests/compact_smooth_deletion.rs`: ordering by product not
  weight, tie order, the skipped band (both edges and a negative weight, with
  9e-7 and 3.1e-6 controls), typed edges vs untyped and empty-string type, every
  excluded squash vs LOGISTIC/TANH/IDENTITY/ReLU, last inbound edge, hidden
  source's last outward edge (both fixtures pass `validate_creature_topology`),
  missing/ignored/invalid/duplicate ranges, width refusal, frozen
  synapse/destination, zero and non-finite weights, exact one-synapse deletion
  and its refusals, forward-pass equality, and the driver: one deletion per
  trial, a rejected candidate drops only itself
  (`a_rejection_of_a_larger_product_does_not_drop_a_smaller_one`), equal score
  rejected, held-out rule, no-op keeps memetic, change narrows tags,
  deadline/scorer/NaN errors leave tags untouched, an
  ineligible-after-acceptance candidate is skipped unscored.
- No existing test was edited. `compact_score_verified` (34),
  `compact_score_verified_json` (15) and `compact_constant_fold` (20) still pass
  after the `score_trial` extraction.
- `./quality.sh < /dev/null` on the final code head `3cc8343`: passed (exit 0,
  "All quality checks passed!").
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown` (target
  not installed in this container: `can't find crate for std`; the module has no
  wasm-specific code), and `scripts/check-downstream-consumers.sh` (sibling
  checkouts absent; the change only adds API — the required CI job runs it).
- What was not done: no JSON/WASM export (not asked for); no measurement on a
  real creature.
