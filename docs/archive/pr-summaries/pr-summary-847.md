# PR summary — Issue #847

## Summary

Adds `merge_shared_signature_neurons`
(`neat-core/src/compact_signature_merge.rs`), a public native compaction pass.
It merges hidden neurons that share an inward signature, meaning the same
`(source, synapse type)` set with proportional weights, when they are exact
twins or are related by the `IDENTITY` or `COMPLEMENT` shift-and-scale relation.
It returns the input unmodified when the merged result fails
`exact_behaviour_preserved`. The pass reuses `activation_position`, `Position`
and `target_is_not_a_plain_sum` from `compact_parallel_bridge.rs`, which are now
`pub(crate)`, and it is re-exported from `lib.rs` together with `SignatureMerge`
and `SignatureMergeError`. It is not wired into `compact_creature` or
`cleanup_creature`, and it has no WASM export. Closes #847.

## Spec

### Intent and Rationale

- With `u` as A's pre-activation and B's pre-activation equal to `k·u + c`,
  every relation gives `B = α·A + β`. The pass folds each `B → T` edge into the
  survivor (`w_A + α·w_B`, or a new edge carrying `α·w_B`) and adds `β·w_B` to
  `T`'s bias.
- One call rescans after every merge until no group qualifies. A merge rewrites
  its targets' inward weights and biases, which can change another group's
  signature, so a scan that has gone stale must not be merged from.
- The relations are a closed `Relation` enum with a `RELATIONS` table
  (`ExactTwin`, `Identity`, `Complement`). Sub-issues 2 and 3 add rows to it
  without restructuring.

### Essential Design Decisions

- **Exact twins must be bit-identical.** Every inward weight and the bias must
  match exactly (`k = 1`, `c = 0` exactly), not within the 1e-9 ratio tolerance.
  A near-twin under a nonlinear or discontinuous squash is not merged. This is
  stricter than the issue's wording.
- **A recurrent member declines its whole group.** A member counts as recurrent
  when it has an inward source at or after it, or an outward target at or before
  it. The rest of the group is then left unmerged too, as the issue's "returning
  the group unmerged" requires.
- **Further declines beyond the issue's list.** A removed neuron is also
  declined when it feeds a `constant` target: a constant ignores its inputs, so
  folding `β·w_B` into its bias would change it. A zero weight paired with a
  non-zero weight is not proportional, and neither is a non-finite ratio.
  Without the second rule, `inf > tol·inf` is false, so ratios of 2 and ∞ would
  pass as proportional.
- `SignatureMergeError::NonFiniteWeight` names the removed neuron whose outward
  weight could not be folded. `NonFiniteBias` names the target whose bias
  overflowed.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@4392bb5dda1b,
  milestone/811-neat-core-signature-merge-signature-merge@94bfc4e1df60 — since
  2026-11-30T20:08:36Z (issue opened). The worker's check was not verified, so I
  ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=<branch>&since=2026-11-30T20:08:36Z&path=<file>"`
  myself on both branches for `compact_parallel_bridge.rs`,
  `compact_behaviour_guard.rs`, `lib.rs` and `INTENT.md`. None returned a
  commit, and the repo has no `INTENT.md`. Classification: **actionable**.
- The owner's comments on #811 (migrate `ParallelBridgeMerge.ts`; check whether
  the rules apply to other squashes such as BIPOLAR) do not conflict with this
  sub-issue. `merge_parallel_bridges` already exists (#777). Exact twins cover
  every squash including BIPOLAR, and further affine relations belong to
  sub-issues 2 and 3.
- `SquashType::Step` returns 1 only for `x > 0`. Its doc comment in `squash.rs`
  says "`0` for `x < 0`, `1` otherwise". The self-guard fixture follows the
  code, and the pre-existing doc comment was left alone.
- The container's toolchain has no wasm32 `rust-std` and no rustup. The wasm32
  check was run against a temporary sysroot built from the official
  `rust-std-1.99.1-wasm32-unknown-unknown` tarball, which matches the host's
  `rustc 1.99.1`.

## Evidence

Backend-only Rust change. Evidence is the tests and gate runs below.

```mermaid
flowchart LR
    I[input creature] --> S{find first mergeable group}
    S -- none --> G{removed > 0?}
    S -- group --> M["fold w_A + α·w_B and β·w_B, delete B"] --> S
    G -- no --> R0[input clone, removed 0]
    G -- yes --> P{exact_behaviour_preserved?}
    P -- no --> R0
    P -- yes --> R1[prune_memetic, return merged]
```

**Mutation evidence.** Each mutation was a single-site source edit, run against
`cargo test -p neat-core --test compact_signature_merge` and reverted before
commit.

| Mutation                                                     | Tests that went red                                                                                                               |
| ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| α set to 1 in the outward-weight formula (fold and new edge) | 10, including the identity, complement, three-member and both weight-overflow tests                                               |
| `β·w_B` fold dropped (`0.0 * w_b`)                           | 9, including the identity and complement folds and `a_folded_bias_that_overflows_is_an_error_naming_the_target`                   |
| self-guard disabled (`!exact_behaviour_preserved` → `false`) | `a_merge_that_changes_an_output_after_f32_rounding_returns_the_input_unmodified`                                                  |
| ratio tolerance check disabled                               | `pair_with_non_proportional_weights_is_declined`                                                                                  |
| `!r.is_finite()` deleted                                     | `a_ratio_that_overflows_is_not_proportional`                                                                                      |
| zero-vs-non-zero refusal removed                             | `a_zero_weight_against_a_non_zero_weight_is_not_proportional`                                                                     |
| aggregate rule dropped from `removable`                      | `removed_neuron_feeding_an_aggregate_target_is_declined`, `removed_neuron_feeding_an_if_target_is_declined`                       |
| constant rule dropped                                        | `removed_neuron_feeding_a_constant_target_is_declined`                                                                            |
| outward forward check always passes                          | `backward_edge_from_the_removed_neuron_is_declined`, `one_recurrent_member_leaves_its_whole_group_unmerged`                       |
| inward forward check always passes                           | `recurrent_inward_edge_into_the_pair_is_declined`                                                                                 |
| group recurrent flag ignored                                 | the backward-edge, recurrent-inward and one-recurrent-member tests                                                                |
| `Relation::Identity` accepts any squash                      | `relu_pair_with_no_affine_relation_is_declined_but_relu_twins_merge`, `complement_pair_folds_with_the_one_minus_k_minus_c_offset` |

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — One test each for exact twins, IDENTITY and COMPLEMENT, each with
  one matching pair, asserting one fewer neuron, removed inward synapses gone,
  earlier survivor keeps its UUID, outputs within 1e-5 on 25 probe rows from
  `compile_creature` + `activate`, and the derived `w_A + α·w_B` /
  `bias + β·w_B` — evidence:
  `neat-core/tests/compact_signature_merge.rs::exact_twins_with_a_nonlinear_squash_merge_into_the_earlier_neuron`,
  `::identity_pair_folds_weight_and_bias_and_creates_a_missing_edge`,
  `::complement_pair_folds_with_the_one_minus_k_minus_c_offset` — reviewer: met
- **met** — A three-neuron group collapses to one survivor in one call. Running
  the pass again on that output removes nothing and returns it unchanged
  (fixpoint) — evidence:
  `neat-core/tests/compact_signature_merge.rs::three_member_identity_group_collapses_to_one_survivor_and_reaches_a_fixpoint`
  — reviewer: met
- **met** — Each of the following is returned unmodified (`==` the input):
  mismatched sources; non-proportional weights; removed neuron feeds a MAXIMUM,
  MINIMUM, MEAN or IF target; a pair on a recurrent edge; a RELU pair with
  `k = 2` — evidence:
  `neat-core/tests/compact_signature_merge.rs::pair_with_mismatched_sources_is_declined`,
  `::pair_with_non_proportional_weights_is_declined`,
  `::removed_neuron_feeding_an_aggregate_target_is_declined`,
  `::removed_neuron_feeding_an_if_target_is_declined`,
  `::backward_edge_from_the_removed_neuron_is_declined`,
  `::recurrent_inward_edge_into_the_pair_is_declined`,
  `::self_loop_on_the_removed_neuron_is_declined`,
  `::relu_pair_with_no_affine_relation_is_declined_but_relu_twins_merge` —
  reviewer: met
- **met** — Self-guard test: a fixture where the merged result moves a probe
  output past the guard's tolerance returns the input unmodified — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_merge_that_changes_an_output_after_f32_rounding_returns_the_input_unmodified`
  (it goes red with the guard disabled) — reviewer: met
- **met** — A merge whose weight overflows returns the non-finite error naming
  the neuron — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_folded_weight_that_overflows_is_an_error_naming_the_removed_neuron`,
  `::a_new_edge_weight_that_overflows_is_an_error_naming_the_removed_neuron`,
  `::a_folded_bias_that_overflows_is_an_error_naming_the_target` — reviewer: met
- **met** — Memetic rows naming the removed neuron are pruned — evidence:
  `neat-core/tests/compact_signature_merge.rs::memetic_rows_naming_the_removed_neuron_are_pruned`
  — reviewer: met
- **met** — `compact_creature` and `cleanup_creature` are unchanged, and the
  existing compaction and #779 legacy-parity tests pass without edits —
  evidence: no existing test file is in the diff, and
  `compact_parallel_bridge.rs` changes only visibility; `./quality.sh` (the full
  `cargo test --workspace`) passed — reviewer: met
- **met** — Mutation evidence is recorded in the PR summary, with each mutation
  reverted before commit — evidence: the Mutation evidence table above —
  reviewer: missing — reason: the reviewer saw the diff before this summary
  existed; all three required mutations plus nine per-site ones are now recorded
- **met** — `cargo test --workspace`, `./quality.sh` and
  `cargo check -p neat-core --target wasm32-unknown-unknown` pass — evidence:
  `./quality.sh` exit 0 on the final head; wasm32 check `Finished` (temporary
  sysroot, see Undiscoverable Facts) — reviewer: missing — reason: the reviewer
  said "not verified (not run)" because it could not run commands; they were run
  here and passed
- **unrequested** — neurons are grouped by `(source, synapse type)`, not by
  source alone — reviewer: unrequested — reason: role-typed edges are not
  interchangeable, so grouping by source alone could merge an IF condition into
  a plain sum
- **unrequested** — a `constant` target, a zero-vs-non-zero weight pair and a
  non-finite ratio each decline the merge — reviewer: unrequested — reason:
  needed for exactness; each has its own test and mutation result
- **unrequested** — neurons with no outward edge or an unparsable squash are not
  candidates, and all-zero inward weights take `k = 1` — reviewer: unrequested —
  reason: such a neuron has nothing to fold, or the pass cannot prove its squash
- **unrequested** — one call loops to a fixed point, rescanning after every
  merge — reviewer: unrequested — reason: it keeps a merge from using a stale
  scan, and it is what delivers the fixpoint criterion
- **unrequested** — README "Signature merge (Issue #847)" section, plus the
  reworded caller list in the `compact_behaviour_guard` module doc and the
  `lib.rs` comment — reviewer: unrequested — reason: the guard doc said it was
  reached only through `compact_creature`, which this PR makes false

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `AGENTS.md`
and `README.md` as the documented standards.

- **violation** — Oracle rule 3 / "a green test is not evidence": the
  overflowing-ratio test was masked by the self-guard — evidence:
  `neat-core/tests/compact_signature_merge.rs:180` — reason: fixed in this diff;
  it now uses a dead-end fixture and goes red when `!r.is_finite()` is deleted
- **violation** — the non-proportional decline test was masked by the self-guard
  — evidence: `neat-core/tests/compact_signature_merge.rs:318` — reason: fixed
  in this diff; it now uses a dead-end fixture and goes red when the tolerance
  check is disabled
- **violation** — the aggregate-target decline test was masked by the self-guard
  — evidence: `neat-core/tests/compact_signature_merge.rs:330` — reason: fixed
  in this diff; it now uses a dead-end aggregate target and goes red when the
  aggregate rule is dropped
- **violation** — the IF-target decline test was masked by the self-guard —
  evidence: `neat-core/tests/compact_signature_merge.rs:339` — reason: fixed in
  this diff; it now uses a dead-end IF target and goes red when the aggregate
  rule is dropped
- **violation** — the self-loop test never reached the forward-only check —
  evidence: `neat-core/tests/compact_signature_merge.rs:355` — reason: fixed in
  this diff; a comment now says the signature rule declines it, and
  `recurrent_inward_edge_into_the_pair_is_declined` reaches the inward check
- **violation** — the backward-edge test changed A's signature and never reached
  the outward check — evidence: `neat-core/tests/compact_signature_merge.rs:365`
  — reason: fixed in this diff; the backward edge now targets an earlier
  dead-end neuron, so the signatures match and the test goes red when the
  outward check is disabled
- **violation** — the `constant`-target decline had no test — evidence:
  `neat-core/src/compact_signature_merge.rs:327` — reason: fixed in this diff by
  `removed_neuron_feeding_a_constant_target_is_declined`
- **violation** — the zero-vs-non-zero rule and the duplicate `(source, type)`
  skip were untested — evidence: `neat-core/src/compact_signature_merge.rs:373`
  — reason: fixed in this diff;
  `a_zero_weight_against_a_non_zero_weight_is_not_proportional` was added, and
  the duplicate skip was removed because it was unobservable (`compile_creature`
  rejects such a creature, so the guard returns the input either way)
- **clean** — Australian English; "what" not "how" tests (enforced by review);
  oracle rule 1, with independent `compile_creature` + `activate` on test-local
  rows; oracle rule 3 derivations on the positive tests; one owner/DRY, with
  `activation_position`, `target_is_not_a_plain_sum`,
  `exact_behaviour_preserved` and `prune_memetic` reused; an additive public
  API, so no three-PR flow is needed; no declared-width walk; no `unsafe`; doc
  links build. No existing test's expectation was changed.

## Test Plan

- Added `neat-core/tests/compact_signature_merge.rs`, 21 tests: the three
  relation tests, the fixpoint test, ten decline tests (each with a positive
  control that merges when only the probed value is made legal), the self-guard
  test, three non-finite error tests and the memetic test. The decline fixtures
  send the would-be wrong merge into a dead-end hidden neuron with no path to an
  output, so the self-guard cannot mask a missing decline rule.
- Added a doctest on `merge_shared_signature_neurons`.
- No existing test was edited.
- `cargo test -p neat-core --test compact_signature_merge`: 21 passed, 0 failed
  (final head).
- `./quality.sh < /dev/null`: exit 0, "All quality checks passed!". This covers
  clippy `-D warnings`, `cargo test --workspace` and the `cargo doc` /
  `-D warnings` gate (final head).
- `cargo check -p neat-core --target wasm32-unknown-unknown`: Finished, run
  against the temporary sysroot described above (final head).

Not done or not checked: the decline rules sit on top of a probe, so a merge
whose output flip no guard probe row reaches would not be caught; this limit is
accepted in the issue. The `squash.rs` STEP doc mismatch noted above is
pre-existing and was not changed. The wasm64 build was not checked.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
