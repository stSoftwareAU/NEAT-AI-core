# PR summary — Issue #918

## Summary

Adds `neat-core/src/squash_trial.rs`, the native home of Intelligent Design's
generic squash substitution and of the verdict on an already-scored trial.

Closes #918.

- `squash_trial(creature, uuid, next_squash, tags)` builds a UUID-targeted trial
  creature. The input creature is never mutated. It is composed from existing
  core primitives:
  - `validate_creature_width`;
  - `parse_squash_name`;
  - `if_neuron_fault` / `IfRoles::tally` for the `IF` precondition;
  - `repair_inward_synapses(…, true)` to clear stale roles and coalesce
    same-source rows when the neuron is not `IF` afterwards;
  - `CompactionTags` frozen eligibility.
- `classify_trial(parent, trial, tolerance)` returns `Improved`, `Neutral`,
  `Worse` or `NotComparable(reason)` for paired raw errors.
- Opportunistic removal of a nominated suspect gets no new code. It is the
  existing
  `prune_neuron(creature, uuid, Some(&PruneStats::mean(measured_mean)))`, and
  its existing tests already pin compensation, cascade, protection and
  uncompensated reports.

## Spec

### Intent and Rationale

- NEAT-AI holds the substitution rules in TypeScript today
  (`makeModifiedCreatureWithPrevious`, `squashSubstitutionBlockedReason`,
  `clearStaleSynapseRoles`). This PR gives them one native owner without copying
  core's existing validation or repair logic.
- Core owns only the topology operation and the comparison of evidence the
  caller already has. Scoring, scanning, candidate choice and fitness policy
  stay with the caller.

### Essential Design Decisions

- Refusal order is: invalid width, unknown neuron, a neuron that is not `hidden`
  or `output`, a frozen neuron, an unknown squash, a no-op, an incomplete `IF`,
  and a frozen inward synapse that role clearing or merging would rewrite. An
  output squash change is legal, as the issue requires.
- A no-op is refused rather than returned, because it is not a trial. It is
  decided on the parsed `SquashType`, not the name. An alias rename such as
  `RELU` → `ReLU`, `CLIPPED` → `HARD_TANH`, `SINUSOID` → `SINE`, `INVERSE` →
  `COMPLEMENT` or `SOFTMAX` ↔ `LOGISTIC` compiles to the same network, so it is
  refused with `NoOp` and never scored as a `Neutral` trial. A previous name
  that does not parse falls back to the name comparison. `SOFTMAX` ↔ `LOGISTIC`
  is deliberately not an exception: the forward pass is identical, and the
  `SOFTMAX` loss intent is the caller's output metadata, not a squash trial.
  `classify_trial` reports `Refused` / `Unscored` evidence as `NotComparable`,
  never `Neutral`.
- `classify_trial` has no tolerance default. The caller passes its established
  epsilon; a tolerance that is not finite or is negative gives
  `InvalidTolerance`. Lower raw error is better. The `sample`, `cost`, `scorer`
  and `parent` identities must match exactly, and the first one that differs is
  named.
- `NeuronExport` carries no tags, so the trial returns `previous_squash`,
  `cleared_rows` and `source_rows`. The caller writes the
  `intelligentDesign: previous -> next` provenance tag and carries its own
  synapse tags. There is no WASM adapter yet: NEAT-AI's TypeScript utilities
  remain the compatibility adapters until its cutover, so production behaviour
  is unchanged.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@44970d3673be — since
  2026-12-07T00:55:09Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- NEAT-AI's `ImproveSquash.ts` applies a default `epsilon = 1e-8` to scores, not
  raw errors, and does not check frozen metadata. The native API adopts neither:
  there is no default, and frozen neurons and synapses are refused, as the issue
  asks.
- NEAT-AI #4221 (expose the core prune bridge) is closed; this PR adds no second
  pruning engine.

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    C["caller: candidate choice + scorer"] -->|"uuid, next squash, tags"| T["squash_trial"]
    T --> V["if_neuron_fault / IfRoles"]
    T --> R["repair_inward_synapses (clear roles)"]
    T -->|"trial creature + lineage"| C
    C -->|"paired raw errors + tolerance"| K["classify_trial"]
    C -->|"suspect uuid + measured mean"| P["prune_neuron (existing)"]
```

## Requirements Coverage

- **met** — Audit existing squash-change/eligibility and stale role cleanup
  (including transitions away from IF and frozen metadata), and any existing
  Rust equivalent; reuse existing core validation and mutation primitives —
  evidence: `neat-core/src/squash_trial.rs` calls `if_neuron_fault`,
  `IfRoles::tally`, `repair_inward_synapses`, `parse_squash_name` and
  `CompactionTags::synapse_frozen`.
- **met** — UUID-targeted immutable trial construction; no-op and
  unscored/refused not neutral; output squash changes remain legal — evidence:
  `neat-core/tests/squash_trial.rs` (24 tests), including
  `::an_alias_rename_of_the_current_squash_is_not_a_trial`.
- **met** — finite paired raw-error neutrality classification using caller's
  tolerance; exact same sample/cost/scorer/parent required — evidence:
  `neat-core/tests/squash_trial.rs::each_context_mismatch_is_named_and_identical_context_is_comparable`
  and the other `classify_trial` tests.
- **met** — delegate to existing core `prune_neuron` / `PruneStats::mean` with
  nonzero bias compensation, recursive cleanup, interface protection and
  uncompensated aggregate reports — evidence: the existing tests
  `neat-core/tests/prune_neuron.rs::the_supplied_mean_is_folded_into_every_target_that_read_the_neuron`,
  `::removing_a_hidden_neuron_cascades_through_every_orphaned_feeder`,
  `::an_output_neuron_cannot_be_removed` and
  `::an_aggregate_target_is_reported_uncompensated_rather_than_folded`, all
  green under `./quality.sh`.

## Test Plan

- Added `neat-core/tests/squash_trial.rs` (24 tests, no existing test edited).
  - Trial construction: identity to ReLU, where only that squash and the
    negative response change; leaving `IF`, which clears roles and sums
    same-source rows while another `IF` keeps its roles; entering `IF` with
    every role (accepted), with 2 inward rows (`TooFewInward`) and with no
    negative role (`MissingNegative`), plus an accepted control; an aggregate
    target clearing a stale role; an output squash change; a frozen neuron and a
    frozen rewritten synapse, each with accepted controls; no-op refusals,
    including alias renames (`RELU` ↔ `ReLU`, `CLIPPED` → `HARD_TANH`,
    `SINUSOID` → `SINE`, `INVERSE` → `COMPLEMENT`, `SOFTMAX` ↔ `LOGISTIC`), with
    a `RELU` → `TANH` control that is accepted and changes the output; and
    constant, unknown-neuron and unknown-squash refusals with a valid control.
    Every accepted control asserts the trial's squash, lineage or synapses, not
    only that it succeeded.
  - Frozen synapses: each half of the `FrozenSynapse` refusal has its own
    fixture. An IF-free hidden neuron is fed by `condition` from `input-0`, an
    untyped row from `input-1` and a `negative` row from `input-1`. Freezing the
    untyped row is refused only by the merge half. Freezing the unmerged
    `condition` row is refused only by the role-clearing half. Freezing the
    typed `negative` row while its untyped sibling stays unfrozen is also
    refused. Each is refused with the expected `from_uuid` / `to_uuid`.
  - `classify_trial`: neutral within and at the tolerance, improved, worse, zero
    tolerance, `Unscored` / `Refused`, each context field mismatched alone, a
    non-finite parent or trial error, and NaN, negative and infinite tolerances.
- TDD: before the module existed, the test file failed to compile (`E0432`). The
  frozen-synapse test failed with an `Ok` trial before its check was
  implemented. All 24 pass at the head.
- Mutation evidence (each reverted, and the source diffed clean afterwards):
  - deciding the no-op on names again turns
    `an_alias_rename_of_the_current_squash_is_not_a_trial` red;
  - disabling the merge half (`rows.len() > 1` made unsatisfiable) turns
    `a_frozen_untyped_row_merged_with_a_same_source_typed_row_is_refused` red;
  - disabling the role-clearing half turns
    `a_frozen_typed_row_with_no_same_source_sibling_is_refused_for_its_role`
    red.
- `./quality.sh < /dev/null` passed on the final code commit.
- Not run locally: `scripts/check-downstream-consumers.sh` (additive API only;
  CI runs it) and the wasm32 check (the module has no wasm-only code).

## CI repair (PR #928)

- `scripts/check-f32-rewrite-isolation.sh` built its out-of-workspace probe
  without a lockfile, so Cargo re-resolved `serde_json = "=1.0.157"` and refused
  `serde 1.0.229`, which crates.io has since yanked (exit 101). The probe is now
  seeded with the workspace `Cargo.lock`, so it resolves the same versions the
  checkout already fetched. Reproduced red on the base script and green with the
  change; the isolation assertion itself is unchanged.
