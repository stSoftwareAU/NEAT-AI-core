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
  - `Cleanup`: the creature fails the shared width or cleanup rules.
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
  `RELEASING.md` and needs no breaking-change entry.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@aba6f66c7d22 — since
  2026-12-04T00:22:15Z (issue opened) — NOT verified: `prune_cleanup.rs` is
  named without a directory and is not a file at the root of Develop, so it was
  not checked.
  - Classification: **actionable**. The worker's check was unverified, so I ran
    `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-04T00:22:15Z&path=neat-core/src/prune_cleanup.rs"`
    and the same query for `INTENT.md`. Both returned no commits, and the
    repository has no `INTENT.md`.
- Several owner comments on #898 removed the dead branch by hand on GRQ-sampler
  and kept a zero-weight edge of the missing role so the `IF` still validated.
  This entry point flattens the `IF` instead, as those comments ask, so no such
  edge is needed.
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

- `neat-core/tests/prune_corpus_if.rs` (12 tests) uses an independent oracle.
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
  - Each refusal is asserted by its specific variant, with an accepted control
    on the same input:
    - `a_unknown_or_non_if_uuid_is_refused_and_an_if_is_accepted`
    - `a_non_branch_role_is_refused_and_a_branch_is_accepted`
    - `the_same_if_twice_is_refused_and_once_is_accepted`
    - `a_claim_the_creature_itself_contradicts_is_refused`
    - `an_unknown_squash_name_surfaces_as_a_cleanup_creature_error`
    - `a_constant_declaring_if_is_not_an_if_and_is_refused`
  - `the_input_creature_is_left_unchanged` checks the input is not mutated.
- No existing test was edited.
- `cargo test -p neat-core --test prune_corpus_if`: 12 passed.
- `cargo test -p neat-core --doc flatten_corpus_decided_ifs`: 1 passed.
- Regression runs passed for `prune_cleanup`, `prune_synapse`, `prune_neuron`
  and `compact_if_collapse`.
- `./quality.sh < /dev/null` was run once on commit `0877787` and passed: "✅
  All quality checks passed!".

Not checked: the wasm32 build
(`cargo check -p neat-core --target wasm32-unknown-unknown`). The change adds no
wasm-specific code. No real GRQ-sampler creature was run through the new entry
point, because the production corpus is not reachable from this run.
