## Summary

Adds `flatten_corpus_decided_ifs` (`neat-core/src/prune_corpus_if.rs`), the
corpus-informed entry point issue #898 asks for. A worker that has proved on its
corpus that an `IF`'s condition sum keeps one sign on every record names the
`IF` and the branch that fires. Each named `IF` goes through the existing
`flatten_static_if`: the neuron becomes the `IDENTITY` sum of the live branch,
and the condition edges and the dead branch go. The canonical
`cleanup_creature_with` (`IfRepair::Rewrite`) then removes the feeders that only
served the dead branch, canonicalises and validates. `fixed_activation` is
unchanged, so an observation still counts as varying everywhere else. The
function is re-exported from the crate root, so a worker can run the sweep
before search. Closes #898.

## Spec

### Intent and Rationale

- The creature alone cannot prove that an observation is constant. Only the
  caller, which holds the corpus, can. So the proof travels in as data (one
  `StaticIfRewrite { uuid, branch }` per `IF`), and core stays corpus-agnostic,
  as the issue requires ("Do not change `fixed_activation`").
- The existing flatten and cleanup are reused rather than restated:
  `flatten_static_if` remains the one home of which edges survive, and the
  cleanup cascade is the one every prune already uses.

### Essential Design Decisions

- **The caller's proof, and what is checked.** `Positive` means the `f32`
  selector is `> 0` on every record. `Negative` means it is `<= 0`, because zero
  takes the negative arm as it does in the forward pass. Core cannot check the
  corpus. All entries are checked before anything is rewritten, and no creature
  is returned on any refusal:
  - `NotAnIf`: the uuid names no neuron, or a neuron that is not an `IF`. This
    is decided by the shared `squash_of`, now `pub(crate)`.
  - `NotABranch`: the branch is neither `Positive` nor `Negative`.
  - `RepeatedIf`: the same `IF` is named twice.
  - `ContradictsCreature`: `static_condition_branch` decides the other branch
    from the creature alone.
  - `Cleanup`: the creature fails the shared width or cleanup rules. The
    cleanup's reference rules (known endpoints, finite weights and biases, known
    squash names) run on the creature **as supplied**, before any flatten.
    Without that, a dangling endpoint or a non-finite weight on a condition or
    dead-branch edge would be dropped by the flatten, and the defect silently
    repaired instead of refused. The rules are not restated: the cleanup
    engine's `check_references` became a `pub(crate)` free function, which
    `cleanup_creature_with` and this entry point both call.
- **The return value.** It is a `CleanupOutcome` covering the whole call.
  `static_if_neurons` lists the caller's entries in the order given, then any
  `IF` the cleanup flattened itself. `removed_synapses` lists the flatten's
  edges first, then the cleanup's. `changed` compares against the input
  creature.
- **Splicing is the caller's choice** (`splice_identity: bool`). With `false`
  the flattened neuron stays as the issue describes: the `IDENTITY` sum of the
  branch that fires. With `true` the existing Issue #688 splice removes it too.
  That splice also covers the later owner comments, where a single
  constant-sourced live branch is folded straight into its reader.
- **No JSON/WASM wrapper.** `cleanup_creature` has none either, so this adds
  only the Rust API. It is additive, so it ships on a patch bump under
  `RELEASING.md` and needs no breaking-change entry. The `check_references` move
  is crate-private and changes no cleanup behaviour.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@aba6f66c7d22 — since
  2026-12-04T00:22:15Z (issue opened) — NOT verified: `prune_cleanup.rs` is
  named without a directory and is not a file at the root of Develop, so it was
  not checked.
  - Classification: **actionable**. The worker's check was unverified, so I ran
    `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-04T00:22:15Z&path=neat-core/src/prune_cleanup.rs"`
    and the same query for `INTENT.md`. Both returned no commits, and the
    repository has no `INTENT.md`.
- Several owner comments on #898 removed the dead branch by hand on the
  production sampler and kept a zero-weight edge of the missing role so the `IF`
  still validated. This entry point flattens the `IF` instead, as those comments
  ask, so no such edge is needed.
- The comments on removing surplus condition inputs from an `IF` that stays an
  `IF` are subsumed: a flatten drops every condition edge.

## Evidence

This change is backend/library only, so no UI is affected.

```mermaid
flowchart LR
    W["worker: condition keeps one sign on the corpus"] --> F["flatten_corpus_decided_ifs"]
    F --> V{"every entry an IF, a branch, named once,<br/>not contradicted by the creature?"}
    V -- no --> E["CorpusIfError, no creature"]
    V -- yes --> S["flatten_static_if per entry"]
    S --> C["cleanup_creature_with (IfRepair::Rewrite):<br/>cascade, fold, canonicalise, validate"]
    C --> O["CleanupOutcome"]
```

- `neat-core/tests/prune_corpus_if.rs` (17 tests) uses an independent oracle.
  The original creature and the result are both compiled and activated on the
  corpus records, and the outputs are also checked against hand-derived
  literals.
- The rustdoc example on `flatten_corpus_decided_ifs` is a runnable doctest.
- README: new subsection "Flattening an `IF` the corpus decides (Issue #898)".

## Test Plan

- Red first: before the implementation, `neat-core/tests/prune_corpus_if.rs`
  failed to compile with
  `error[E0432]: unresolved imports neat_core::CorpusIfError, neat_core::flatten_corpus_decided_ifs`.
- `a_constant_declaring_if_is_not_an_if_and_is_refused` was observed failing (11
  passed, 1 failed) against the first draft, which read the squash name
  directly. It passes once the shared `squash_of` is used.
- What the tests in `neat-core/tests/prune_corpus_if.rs` cover:
  - `an_observation_condition_is_not_flattened_by_the_creature_alone` is the
    positive control for the gap: cleanup alone keeps the `IF`.
  - `a_positive_corpus_decision_keeps_only_the_positive_arm` and
    `a_negative_corpus_decision_keeps_only_the_negative_arm_and_zero_takes_it`
    cover each branch, the cascade of the dead-branch feeder, and a selector of
    exactly `0`.
  - `splicing_removes_the_flattened_if_and_keeps_the_corpus_outputs` covers
    `splice_identity: true`.
  - `one_call_decides_two_ifs_and_the_cascade_removes_two_levels` covers the
    sweep: two `IF`s in one call, a two-level cascade, and a shared feeder that
    survives.
  - Each refusal is asserted by its specific variant. Each of these eight tests
    also has an accepted control: the same creature with the defect removed, or
    the same creature naming the real `IF`.
    - `a_unknown_or_non_if_uuid_is_refused_and_an_if_is_accepted`
    - `a_non_branch_role_is_refused_and_a_branch_is_accepted`
    - `the_same_if_twice_is_refused_and_once_is_accepted`
    - `a_claim_the_creature_itself_contradicts_is_refused`
    - `an_unknown_squash_name_surfaces_as_a_cleanup_creature_error` (the control
      restores `h-a` to `IDENTITY` and names the same `if-1`)
    - `a_constant_declaring_if_is_not_an_if_and_is_refused` (the control names
      `if-1` in the same creature)
    - `a_dangling_endpoint_on_an_edge_the_flatten_drops_is_refused`:
      `UnknownEndpoint { uuid: "ghost" }`, on the condition edge and on the
      dead-branch edge of a `Positive` claim
    - `a_non_finite_weight_on_an_edge_the_flatten_drops_is_refused`:
      `NonFiniteWeight`, for `NaN` and `+inf` on the same two edges
  - The return contract, through the public entry point:
    - `removed_synapses_lists_the_flatten_edges_then_the_cascade` checks the
      exact list: both condition edges and the negative arm from the flatten,
      then the cleanup's `input-1 -> h-b`.
    - `changed_is_true_when_only_the_flatten_changed_the_creature` uses an
      output `IF` fed directly by three observations, where the cleanup alone
      changes nothing.
    - `an_if_the_cleanup_flattens_itself_follows_the_callers_entries` covers an
      un-named, constant-conditioned `if-2` listed after the caller's `if-1`.
    - `an_unnamed_role_short_if_is_repaired_exactly_not_downgraded` covers an
      un-named `if-3` that has no negative arm. It keeps `IF`, gets a restored
      negative role, and `downgraded_if_neurons` stays empty
      (`IfRepair::Rewrite`).
  - The declared-width refusal is pinned by the shared width suites, not by
    `prune_corpus_if.rs`:
    - `creature_width_contract.rs`: `flatten_corpus_decided_ifs` is a row of
      `CEILING_SITES` (`walks_the_width: true`), asserting
      `CorpusIfError::Cleanup(CleanupError::Creature(CreatureError::TooManyNodes { count }))`
      for a declared input of 100 000 000, and
      `flatten_corpus_decided_ifs_refuses_a_zero_input_floor_with_invalid_input_count`
      asserts the floor (`input: 0` gives `InvalidInputCount { found: 0 }`).
    - `creature_width_allocations.rs`:
      `corpus_flattening_refuses_an_oversized_declared_input_without_paying_for_it`
      measures that the refusal costs no more at 4 000 000 declared inputs than
      at 1 000 000, so the ceiling must stay ahead of `check_references`.
- Mutation evidence. Each single-line mutation of `prune_corpus_if.rs` was
  applied alone, the suite was run, and the mutation was reverted:
  - deleting `outcome.removed_synapses = removed;` turns
    `removed_synapses_lists_the_flatten_edges_then_the_cascade` red;
  - deleting `outcome.changed = outcome.creature != *creature;` turns
    `changed_is_true_when_only_the_flatten_changed_the_creature` red;
  - swapping `IfRepair::Rewrite` for `IfRepair::Downgrade` turns
    `an_if_the_cleanup_flattens_itself_follows_the_callers_entries` and
    `an_unnamed_role_short_if_is_repaired_exactly_not_downgraded` red;
  - deleting the `check_references(creature)?;` call turns both
    edge-the-flatten-drops refusal tests red;
  - deleting `static_ifs.append(&mut outcome.static_if_neurons);` turns
    `an_if_the_cleanup_flattens_itself_follows_the_callers_entries` red;
  - deleting the `validate_creature_width(creature)?;` call turns
    `flatten_corpus_decided_ifs_refuses_a_zero_input_floor_with_invalid_input_count`
    and
    `corpus_flattening_refuses_an_oversized_declared_input_without_paying_for_it`
    red. The `CEILING_SITES` row stays green under this one, because
    `cleanup_creature_with` refuses the same width later with the same error;
    the allocation test is what catches it;
  - moving the `validate_creature_width(creature)?;` call behind
    `check_references(creature)?;` turns
    `corpus_flattening_refuses_an_oversized_declared_input_without_paying_for_it`
    red, with the returned error unchanged.
- No existing test was edited or removed: the two width suites gained one table
  row and one test each (the row, the floor test and the allocation test above).
- `cargo test -p neat-core --test prune_corpus_if`: 17 passed.
- `cargo test --workspace`: no failures, after `check_references` moved.
  `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo fmt --all -- --check` are clean.
- `bats tests/scripts` on the working tree that became this commit: 777 tests,
  none `not ok`. That includes
  `archive_pr_summaries_private_repo_reference.bats`, which this summary had
  failed by naming a private repository.
- `cargo test -p neat-core --doc flatten_corpus_decided_ifs`: 1 passed.
- Regression runs passed for `prune_cleanup`, `prune_synapse`, `prune_neuron`
  and `compact_if_collapse`.
- `./quality.sh < /dev/null` was run on the working tree that became this commit
  and passed: "✅ All quality checks passed!".

Not checked: the wasm32 build
(`cargo check -p neat-core --target wasm32-unknown-unknown`). The change adds no
wasm-specific code. No real production-sampler creature was run through the new
entry point, because the production corpus is not reachable from this run.
