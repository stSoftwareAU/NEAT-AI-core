# PR summary — Issue #964: frozen topology at every public rewrite entry point

## Summary

#966 persisted `frozen` on the neuron and synapse exports and enforced the rule
in compaction, `prune_neuron`, `prune_synapse` and `squash_trial`. It left four
criteria `missing` because other public entry points skipped the check. This PR
closes most of that gap. Each entry point below now asks `check_frozen_topology`
and refuses a rewrite that would break the rule:

- **Direct cleanup.** `cleanup_creature`, `cleanup_creature_with`,
  `cleanup_creature_with_tags`, `cleanup_orphaned_neurons` and
  `prune_dead_subgraphs` refuse with `CleanupError::FrozenTopology`.
- **Grafts.** Every `graft_*` function refuses with
  `GraftError::FrozenTopology`. The one check sits in `validated`.
- **Narrow Rust operations.** These refuse with the `FrozenTopology` variant of
  their own error type: `merge_duplicate_synapses`, `repair_inward_synapses`,
  `remove_hidden_neuron`, `remove_neuron_by_bias_fold`, `remove_neuron`,
  `simplify_creature` and `fold_traced_constants`. So do `merge_affine_target`,
  `substitute_constant_target` and `ablate_mean_target`.
- **JSON narrow modes.** `simplify`, `tracedConstants`, `repairInward`,
  `cleanupOrphans`, `removeHidden`, `mergeDuplicates` and `exactZero` answer
  `FROZEN_TOPOLOGY`.
- **`score_verified_prune`.** Its speculative trials now pin struct-marked
  frozen synapses and synapses touching a frozen neuron, through the same
  `pinned_by_frozen` predicate compaction's aggressive pass uses. A changed
  result is checked against the input as a backstop.

- **`prune_neuron` / `prune_synapse` keep their own refusal.** They settle the
  cut through the internal `cleanup_creature_with_unchecked`, so a cleanup
  cascade that would remove frozen structure still answers
  `PruneError::FrozenTopology` / `FROZEN_TOPOLOGY` from their own
  `check_frozen_result` backstop. Through the now-checked
  `cleanup_creature_with` it had surfaced as `PruneError::Cleanup(..)` /
  `CLEANUP_FAILED`.

Compaction still narrows or skips a rewrite rather than refusing it. It reaches
cleanup, inward repair and neuron removal through `pub(crate)` unchecked twins.

Direct calls to some single-rule primitives and to the `compact_recorded_f32`
replays still skip the check. They are listed under Acceptance Criteria, so this
PR is Part of #964.

This is a signalled breaking change: the commit carries a `BREAKING CHANGE:`
footer, and RELEASING.md has a `0.40.0` entry.

## Spec

### Intent and Rationale

- #966 left four criteria `missing` because public rewrite entry points bypassed
  `check_frozen_topology`. Each one is now covered by calling that single owner
  after the rewrite, rather than by adding frozen-awareness inside every
  algorithm.
- A direct caller gets a refusal that names the frozen neuron or synapse.
  Compaction keeps its narrowing, because it is the only caller that can put
  frozen structure back and keep the unrelated rewrites.

### Essential Design Decisions

- **Direct calls refuse; compaction narrows.** Each public function checks its
  own result. Compaction (`cleanup_step_into`, `finalise_exact_zero`, the
  unity-constant removal) and `squash_trial` call `*_unchecked` twins, so
  `frozen_gated` still receives the raw rewrite to narrow or skip. Without the
  twins, compaction of any creature with frozen dead structure would fail
  instead of keeping it.
- **No new variant where one already fits.** `score_verified_prune` reuses
  `CompactError::FrozenTopology`, and `remove_neuron` wraps
  `RemoveNeuronError::FrozenTopology` in the existing
  `NeuronRemovalError::Remove`.
- **Two error structs became enums.** `SimplifyError` (a struct with `reason`)
  and `TargetTransformError` (a tuple struct) could not carry a second case.
  Both are now `#[non_exhaustive]` enums with `Refused` and `FrozenTopology`. A
  GitHub code search over stSoftwareAU found no consumer naming either type, or
  `CleanupError`, `GraftError`, `RemoveNeuronError` or `TracedConstantError`,
  from neat-core.
- **The narrow JSON contracts changed on purpose.** `removeHidden` used to
  remove a named frozen neuron, and `cleanupOrphans` turned a frozen orphan into
  a constant and cleared its mark. Both now refuse, because the issue says "do
  not remove it" and "do not change its squash or its type". The golden record
  keeps the frozen cases, which now record the refusal, and adds unfrozen
  counterparts so operation parity is still graded.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@b39ac07d4d95 — since
  2026-12-12T23:22:22Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **partially superseded**. #966
  (merged as `b39ac07`) already delivered the round trip and the compaction and
  prune enforcement. This PR delivers the entry points #966 left `missing`.
- This branch carried #966's pre-squash commits. It was merged with `Develop`,
  taking `Develop`'s side of the four conflicting files, so the tree started
  identical to `b39ac07`.

## Evidence

Backend/library change only, with no UI files.

```mermaid
flowchart LR
    C["caller"] --> P["public entry point<br/>cleanup / graft / narrow op / JSON mode"]
    P --> R["rewrite (unchecked twin)"]
    R --> K{"check_frozen_topology<br/>(input, result)"}
    K -- ok --> O["result"]
    K -- violation --> E["Err(…FrozenTopology) /<br/>FROZEN_TOPOLOGY"]
    X["compaction"] --> G["frozen_gated"]
    G --> R
    G --> N["narrow or skip<br/>next rule runs"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

The spec reviewer ran on `c296dae`, after the prune-cascade fix. It found one
gap that neither "not covered" list named: `prune_dead_subgraphs`, which removed
a frozen dead-end neuron. That gap is now gated and tested
(`frozen_entry_points.rs::prune_dead_subgraphs_refuses_to_remove_a_frozen_island_neuron`).
The reviewer was not re-run afterwards. Its four verdicts stand as `partial`,
because the other direct primitive calls it names still skip the check.

- **partial** — "do not remove it" — evidence:
  `frozen_entry_points.rs::cleanup_creature_refuses_to_remove_a_frozen_dead_end_neuron`,
  `frozen_prune_cascade.rs::prune_neuron_whose_cascade_would_remove_a_frozen_neuron_is_a_frozen_topology_refusal`,
  `frozen_targeted_transforms.rs::merge_affine_target_refuses_removing_a_frozen_neuron`
  — reviewer: partial — reason: direct calls to `bypass_complement`,
  `fold_constants`, `fold_identity_chain`, `merge_shared_signature_neurons` and
  `aggressive_prune` can still remove a frozen neuron (`bypass_complement` was
  probed); several return a plain struct or `Option`, so refusing there is a
  public signature change for the three-PR flow.
- **partial** — "do not change its squash or its type" — evidence:
  `frozen_targeted_transforms.rs::substitute_constant_target_refuses_retyping_a_frozen_neuron`,
  `frozen_topology.rs::changing_a_frozen_neurons_squash_or_type_is_refused`,
  `frozen_narrow_json.rs::cleanup_orphans_refuses_converting_a_frozen_orphan` —
  reviewer: partial — reason: direct calls to `collapse_constant_if`,
  `collapse_identity_target`, the IF step of `flatten_corpus_decided_ifs` and
  `collapse_recorded_branches_f32` (returns `()`, needs the three-PR flow) are
  not checked.
- **partial** — "do not add or remove a synapse that touches it" — evidence:
  `frozen_graft.rs::if_node_into_a_frozen_target_is_refused`,
  `frozen_topology.rs::compaction_keeps_a_zero_weight_synapse_touching_a_frozen_neuron`
  — reviewer: partial — reason: direct calls to `merge_parallel_bridges`,
  `drop_dominated_aggregate_inputs` and `delete_smooth_synapse` (returns
  `Option`) are not checked. The reviewer also listed `prune_dead_subgraphs`,
  which is gated since its review.
- **partial** — "A frozen synapse keeps its endpoints and its role" — evidence:
  `frozen_rust_narrow_ops.rs::repair_inward_refuses_to_clear_a_frozen_role`,
  `frozen_rust_narrow_ops.rs::merge_duplicates_refuses_to_merge_a_frozen_row`,
  `frozen_entry_points.rs::cleanup_creature_with_refuses_to_remove_a_frozen_synapse`,
  `frozen_topology.rs::one_surviving_row_cannot_answer_for_two_frozen_synapses`
  — reviewer: partial — reason: `remove_backward_synapses` (returns a plain
  struct) and `fold_recorded_constant_f32` (returns `()`, and NEAT-AI-Discovery
  calls it) are not checked; the reviewer did not probe these. The reviewer also
  listed `prune_dead_subgraphs`, which is now gated
  (`frozen_entry_points.rs::prune_dead_subgraphs_refuses_to_remove_a_frozen_synapse`).

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The standards reviewer ran on `c296dae`.

- **violation** — AGENTS.md said a `pub(crate)` unchecked twin exists only for
  compaction and `squash_trial`, and did not name
  `cleanup_creature_with_unchecked` — evidence: `AGENTS.md` "One frozen-topology
  rule" — reason: fixed in this diff (the prune paths and the twin are now
  named).
- **violation** — the AGENTS.md gate list omitted `frozen_prune_cascade.rs` —
  evidence: `AGENTS.md` "One frozen-topology rule" — reason: fixed in this diff.
- **violation** — nothing pinned `cleanup_creature_with_tags` restoring the
  caller's tags on a refusal — evidence: `neat-core/src/prune_cleanup.rs`
  (`*tags = before`) — reason: fixed in this diff
  (`cleanup_creature_with_tags_leaves_the_callers_tags_unchanged_on_a_frozen_refusal`,
  mutation-checked).
- **violation** — no test exercises the `exactZero` JSON mode answering
  `FROZEN_TOPOLOGY`, which compaction's narrowing makes a backstop — evidence:
  `AGENTS.md` "JSON narrow modes" — reason: not fixed; the documented backstop
  is unpinned.
- **violation** — error types change shape (`SimplifyError`,
  `TargetTransformError`) and four non-`#[non_exhaustive]` enums gain variants
  in one PR rather than the three-PR flow; the justification is a code search,
  and NEAT-AI-Lamarck's `cleanup_creature` calls get new refusals at run time
  (it handles `Err` generically) — evidence: `RELEASING.md` `0.40.0` entry —
  reason: not fixed; the `downstream-consumers` gate must be green before merge.
- **clean** — single rule owner (every refusal goes through
  `check_frozen_topology`), an unfrozen control for every refusal, exact derived
  values rather than vacuous oracles, one graft check in `validated`, a
  consistent breaking-change signal, behaviour-named tests, and no `unsafe`/SIMD
  code touched.

## Test Plan

New behaviour tests, all with hand-built creatures. Each Rust refusal asserts
the exact error and inner `FrozenTopologyError` variant; the JSON tests assert
`reason == "FROZEN_TOPOLOGY"`. Each refusal has an identical unfrozen control
that succeeds and changes the creature. All of them are in `neat-core/tests/`:

- `frozen_entry_points.rs` (8 tests) covers `cleanup_creature`,
  `cleanup_creature_with`, `cleanup_creature_with_tags` (a tag-only frozen
  neuron), and
  `compaction_narrows_instead_of_refusing_a_frozen_dead_end_neuron`.
  `score_verified_prune_spares_struct_frozen_structure_and_removes_the_control`
  shows that only the unfrozen edge `input-3 -> output-0` is removed. 4 of the 8
  failed before the change, including the score-verified case, which removed
  four edges. The 4 that passed are the unfrozen controls and the compaction
  test. Four tests were added after the reviewers ran:
  `prune_dead_subgraphs_refuses_to_remove_a_frozen_island_neuron` and
  `…_a_frozen_synapse` were observed red (the frozen island was removed) before
  `prune_dead_subgraphs` was gated, and
  `prune_dead_subgraphs_removes_the_same_island_when_unfrozen` is their control.
  `cleanup_creature_with_tags_leaves_the_callers_tags_unchanged_on_a_frozen_refusal`
  passed at once (the restore was already there); replacing `*tags = before`
  with a no-op turned it red, and the mutation was reverted. The file now holds
  12 tests.
- `frozen_graft.rs` (7 tests) covers `graft_if_node` into a frozen output, a
  frozen hidden target and from a frozen source, plus `graft_relay_node`,
  `graft_if_nodes` and `graft_if_correction`. It also checks that a graft beside
  untouched frozen structure succeeds and keeps both marks. Red was a compile
  error, because the variant did not exist yet.
- `frozen_narrow_json.rs` (6 tests) covers the `removeHidden`, `cleanupOrphans`,
  `repairInward` (clearRoles), `mergeDuplicates`, `tracedConstants` and
  `simplify` JSON modes. Each asserts `reason == "FROZEN_TOPOLOGY"`, and four of
  them have an untouched-frozen positive control. All 6 failed before the
  change.
- `frozen_prune_cascade.rs` (5 tests) uses `input-0 -> f -> g -> h -> output-0`
  plus `input-0 -> output-0`. `prune_neuron(.., "h")` and `prune_synapse` of
  `h -> output-0` strand `g` and then `f`, so with `f` frozen both answer
  `PruneError::FrozenTopology(NeuronRemoved { uuid: "f" })`, and
  `prune_neuron_json` answers `FROZEN_TOPOLOGY`. The unfrozen controls remove
  `h`, `g` and `f` and keep only the live edge. Before the fix the 3 refusal
  tests were observed red: the two Rust tests got
  `Cleanup(FrozenTopology(NeuronRemoved { uuid: "f" }))` and the JSON test got
  `CLEANUP_FAILED`. The 2 controls passed.
- `frozen_rust_narrow_ops.rs` (8 tests) covers `merge_duplicate_synapses`,
  `repair_inward_synapses` (clear and merge), `cleanup_orphaned_neurons`,
  `remove_hidden_neuron`, `remove_neuron_by_bias_fold` and `remove_neuron`.
  `remove_neuron_refuses_a_frozen_neuron` was observed red (1 failed) before its
  change. For the others the red was a compile error from the missing
  `RemoveNeuronError` variant, and the four `CleanupError` cases were not run
  against the old code. `repair_inward_refuses_to_merge_a_frozen_row` asserts
  `WeightChanged { before: 0.75, after: 1.0 }`, because the coalesce folds
  0.25 + 0.75 onto the frozen row.
- `frozen_targeted_transforms.rs` (5 tests) covers `merge_affine_target`,
  `substitute_constant_target`, `ablate_mean_target`, `fold_traced_constants`
  and `simplify_creature`. Red was a compile error from the missing variants.

Existing tests edited. The issue's rule makes the old frozen behaviour untrue
("do not remove it", "do not change its squash or its type", "A frozen synapse
keeps its endpoints and its role"):

- `compact_narrow_cleanup_json.rs`: the conversion, tag/f64 preservation and
  removeHidden assertions are unchanged, and now run on an unfrozen copy of the
  fixture. The new `narrow_cleanup_refuses_to_convert_or_remove_a_frozen_neuron`
  asserts the frozen refusal. The old `assert!(…["frozen"].is_none())` is still
  there (`cleanup_orphans_json_preserves_uuid_tags_f64_and_reports_conversion`),
  and now runs on the unfrozen fixture. Converting a frozen orphan is refused.
- `compact_duplicate_synapses.rs`:
  `merged_row_preserves_first_frozen_flag_instead_of_inheriting_later_flags` is
  replaced by `merging_a_frozen_row_into_an_unfrozen_one_is_refused`. The old
  merge changed a frozen weight from 0.75 to 1.0 and dropped its mark.
- `compact_inward_repair.rs`: three fixtures no longer mark the rows the repair
  merges or clears, so their merge, clear and metadata assertions still run. Two
  old assertions that the frozen mark survived a clear became absent-mark checks
  on the now-unfrozen rows. The new
  `repair_refuses_to_merge_or_clear_a_frozen_synapse` asserts the refusal. The
  frozen row the repair never touches (`missing -> elsewhere`) stays frozen.
- `compact_creature_json.rs` (golden cases): no case was removed. Five
  `*_unfrozen` cases were added. `tests/golden/compact_wasm_parity.json` was
  regenerated with `UPDATE_COMPACT_GOLDEN=1`. Of the existing records, the
  frozen `cleanupOrphans`, `removeHidden` and `mergeDuplicates`
  `narrow_operation` cases and `repairInward/clear_roles_true` changed from
  `ok:true` to `ok:false` with `FROZEN_TOPOLOGY`.
  `repairInward/clear_roles_false` is unchanged apart from its note text.

Results on the final head:

- `./quality.sh < /dev/null` (fmt, clippy `-D warnings`, the full test suite,
  doctests, docs, release build): exit 0 on `65ce893`, before the prune fix.
- After the prune fix (`c296dae`): `cargo test --workspace < /dev/null` exit 0,
  `cargo clippy -p neat-core --all-targets -- -D warnings` clean, and
  `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core --no-deps` clean.
- After `prune_dead_subgraphs` was gated (the final head):
  `cargo test --workspace < /dev/null` exit 0 and
  `cargo clippy -p neat-core --all-targets -- -D warnings` clean. `quality.sh`
  was not re-run here; the worker re-runs it.

Not checked:

- `cargo check -p neat-core --target wasm32-unknown-unknown` could not run,
  because the `wasm32-unknown-unknown` target is not installed in this container
  (E0463, can't find crate for `std`). No wasm-only code changed, and CI
  rebuilds both bundles after merge.
- The `downstream-consumers` gate was not run locally. Code search found no
  consumer naming the changed error types.
- The spec reviewer was not re-run after `prune_dead_subgraphs` was gated.
