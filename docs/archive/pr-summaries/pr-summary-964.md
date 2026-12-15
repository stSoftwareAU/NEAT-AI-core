# PR summary — Issue #964: frozen topology in the host-driven rewrites

## Summary

#966 and #970 persisted `frozen` and made compaction, the prune paths, cleanup,
grafts, the narrow operations and the JSON narrow modes keep a frozen neuron or
synapse topology-fixed. Six public host-driven rewrites that compaction never
calls still rewrote frozen structure when called directly. This PR closes that
gap:

- `collapse_identity_target`, `merge_shared_signature_neurons`,
  `fold_observed_constants`, `drop_dominated_aggregate_inputs` (and
  `score_dominated_aggregate_inputs`) and `flatten_corpus_decided_ifs` check
  their result with `check_frozen_topology` and refuse with a new
  `FrozenTopology` variant of their own error type.
- `flatten_corpus_decided_ifs` checks the flatten before its cleanup and maps
  the cleanup's `CleanupError::FrozenTopology` to `CorpusIfError::FrozenTopology`,
  so the caller gets one answer.
- `propose_smooth_synapse_deletions` / `delete_smooth_synapse` use the shared
  `pinned_by_frozen` + `frozen_neuron_set` predicate, so a synapse's own
  `frozen` mark and a frozen source neuron are honoured as well as the tags.

The compaction-composed primitives called directly, `fold_traced_constants_indexed`,
the `compact_recorded_f32` replays and the `discovery_compensation` row
operations still skip the check, so this is Part of #964.

## Spec

### Intent and Rationale

- The issue says a frozen neuron is not removed, retyped or re-squashed and no
  synapse touching it is added or removed; a host calling these rewrites
  directly could still break that.
- Each rewrite asks the one owner, `check_frozen_topology`, on its result rather
  than restating the rule, matching how #970 gated the other entry points.

### Essential Design Decisions

- Refuse rather than narrow: these are single-target or whole-pass host calls,
  and a partial rewrite would hand back a candidate the host did not ask for.
- Smooth deletion keeps its `Option` signature: a frozen synapse is simply not
  eligible, through the predicate compaction's aggressive pass and
  `score_verified_prune` already share.
- The compaction-composed primitives are left unchecked on purpose: compaction
  relies on their raw result to narrow under `frozen_gated`, so gating them
  needs `pub(crate)` unchecked twins for each, and several return plain structs
  whose refusal would be a three-phase signature change.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f3eb61967930 — since
  2026-12-12T23:22:22Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **partially superseded**: #966 and #970
  (both merged) delivered the round trip and every entry point except those
  listed in their `missing`/`partial` entries; this PR implements part of that
  remainder.
- Downstream: NEAT-AI-Rebase `rebase/src/ockham.rs` and NEAT-AI-Ockham
  `ockham/src/collapse.rs` match `IdentityTargetError` with a wildcard arm, and
  NEAT-AI-Forests `forests/src/readout/dead.rs` handles `flatten_corpus_decided_ifs`
  errors through `to_string()`. A GitHub code search found no downstream use of
  the other changed error types.

## Evidence

Backend/library change; no UI files. Breaking change signalled with a
`BREAKING CHANGE:` footer and a `0.41.0` entry in `RELEASING.md`; `AGENTS.md`
"One frozen-topology rule" moves the six rewrites from "Not covered" to a
"Host-driven rewrites" bullet.

```mermaid
flowchart LR
    H["host call"] --> R["rewrite builds candidate"]
    R --> C{"check_frozen_topology(input, candidate)"}
    C -- ok --> OK["Ok(candidate)"]
    C -- break --> E["Err(XError::FrozenTopology)"]
```

## Acceptance Criteria

- **missing** — "do not remove it" — reason: direct calls to the
  compaction-composed primitives (`bypass_complement`, `fold_constants`,
  `fold_identity_chain`, `aggressive_prune`) can still remove a frozen neuron;
  gating them needs unchecked twins for compaction and, for plain-struct
  returns, a three-phase signature change.
- **missing** — "do not change its squash or its type" — reason: a direct call
  to `collapse_constant_if`, or the `collapse_recorded_branches_f32` replay
  (returns `()`), is not checked.
- **missing** — "do not add or remove a synapse that touches it" — reason:
  direct calls to `merge_parallel_bridges`, `prune_zero_weight_synapses*` and
  the other compaction-composed primitives are not checked.
- **missing** — "A frozen synapse keeps its endpoints and its role" — reason:
  direct calls to `remove_backward_synapses` (returns a plain struct) and
  `fold_recorded_constant_f32` (returns `()`, called by NEAT-AI-Discovery) are
  not checked.

## Test Plan

- Added `neat-core/tests/frozen_host_rewrites.rs` (10 tests): for
  `collapse_identity_target`, `merge_shared_signature_neurons` and
  `fold_observed_constants`, a frozen-neuron refusal and a frozen-synapse
  refusal asserting the specific `FrozenTopology` variant, plus a positive
  control on the same fixture without the mark that rewrites; and
  `the_frozen_refusal_surfaces_through_score_observed_constants`.
- Added `neat-core/tests/frozen_host_scored_rewrites.rs` (9 tests): a frozen
  synapse and a frozen aggregate refused by `drop_dominated_aggregate_inputs`;
  a frozen `IF` refused by `flatten_corpus_decided_ifs`, and
  `a_frozen_dead_branch_feeder_is_refused_not_wrapped_as_cleanup` (only the
  cleanup cascade would remove it); smooth deletion skips a struct-marked
  synapse and a frozen source neuron; each with an unfrozen control.
- Red runs before implementation: both files failed to compile on the missing
  variants (`E0599`). Observed behavioural reds against old code:
  `a_struct_marked_synapse_is_neither_proposed_nor_deleted`,
  `a_frozen_source_neuron_keeps_its_outgoing_synapse`, and the two
  `fold_refuses_*` tests plus the `score_observed_constants` test (the old fold
  returned `Ok` with edge `input-0 -> h` dropped). The identity-collapse and
  signature-merge refusal tests were only observed red as compile errors.
- No existing test was edited.
- `./quality.sh < /dev/null` passed (exit 0) on `99f2dc7`, including the full
  test suite, clippy, docs and release build.

## Not checked

- The `downstream-consumers` gate was not run locally (the sibling checkouts
  are not present); the downstream assessment above comes from reading the
  consumers' `Develop` sources.
- No spec or standards reviewer ran: the issue has no acceptance-criteria list.
- `cargo check --target wasm32-unknown-unknown` was not run; no wasm-only code
  changed.
