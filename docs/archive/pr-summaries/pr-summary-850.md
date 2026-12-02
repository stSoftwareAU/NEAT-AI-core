# Signature merge 4: merge a neuron that feeds an IF role (Issue #850)

## Summary

`merge_shared_signature_neurons` used to decline any group whose removed neuron
`B` feeds an `IF`. It now merges such a group:

- **Survivor edge:** `B`'s edge into the `IF` in role `R` folds onto the
  survivor's edge in the **same role** as `w_A + α·w_B`. When the survivor has
  no edge in that role, `B`'s edge is redirected to the survivor and keeps its
  type.
- **`β` term:** the `IF` bias is left alone. When `β·w_B ≠ 0`, the term goes on
  a bias-1 support constant's edge into role `R`.
- **Other aggregates:** `MAXIMUM`, `MINIMUM`, `MEAN`, `HYPOT` and `HYPOTv2`
  targets are still declined.

Closes #850.

## Spec

### Intent and Rationale

- An `IF` adds its bias to whichever branch is taken, and its condition sum has
  no bias (`activate` in `neat-core/src/network.rs`). So `β·w_B` cannot fold
  into the `IF` bias the way it does for a plain-sum target. A bias-1 constant
  in the same role gives the same role sum exactly.
- A single private function, `support_constant`, picks the constant. Both
  `find_group` (accept or decline) and `apply_group` (rewrite) call it, so the
  decision and the rewrite cannot disagree.

### Essential Design Decisions

- **Which constant is reused.** The reused constant is the first `constant` with
  `bias == SUPPORT_CONSTANT_BIAS` that is **listed before the `IF`**. The issue
  says "reuse an existing constant whose bias is `SUPPORT_CONSTANT_BIAS`" with
  no position condition. Activation runs in list order, so a constant listed
  after the `IF` would be read before it is set and the merge would not be
  exact. Test: `a_bias_one_constant_listed_after_the_if_target_is_not_reused`.
- **What counts toward the cap.** "Fewer than `MAX_SUPPORT_CONSTANTS` such
  constants" is read as all `constant` neurons, whatever their bias. Acceptance
  criterion 4 requires this reading: three constants, none at bias 1, means
  declined.
- **How a new constant is named and placed.** A new constant takes the first
  unused name from `CANONICAL_CONSTANT_UUIDS` (`compact_constant_merge`) and is
  inserted at index 0, as `merge_redundant_constants` does. That puts it before
  every target, and later groups in the same call reuse it, so one call creates
  at most one. If all three canonical names belong to other neurons, the merge
  is declined.
- **How weights are folded.** `MAX_SUPPORT_CONSTANTS` and
  `SUPPORT_CONSTANT_BIAS` are imported from `prune_cleanup`, not restated.
  Survivor edges are matched by `(target, role)` for an `IF` target; a standard
  edge counts as positive. `β·w_B` is added to the constant's existing edge in
  that role, or goes on a new edge that keeps `B`'s synapse type.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@4392bb5dda1b,
  milestone/811-neat-core-signature-merge-signature-merge@1fb44c78b2e9 — since
  2026-11-30T20:08:43Z (issue opened) — 7 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE.
  - **Classification:** actionable.
  - **#855:** caps constants at three bias-1 neurons, `IF` roles included. It
    agrees with the cap used here.
  - **#868:** an f32 fold in `prune_cleanup`. It does not touch this pass.
  - **#880, #882, #885:** the earlier signature-merge steps this change builds
    on. Dependency #847 is merged (#880).
  - **Files the record did not check:** `lib.rs` and `prune_cleanup.rs` were
    named without a directory. I read `neat-core/src/prune_cleanup.rs` myself:
    both constants are still `pub`, and both are re-exported from
    `neat-core/src/lib.rs:192`.
- The newest owner comments on #811 ask for the `ParallelBridgeMerge.ts` port
  and a check of other squashes. Neither conflicts with this sub-issue, so the
  sub-issue description stands as written.

## Evidence

Backend-only change; no UI files. The evidence is the tests below and the gate
runs.

```mermaid
flowchart LR
    B["B -> IF T (role R, w_B)"] --> S{"survivor A has an edge into T in role R?"}
    S -- yes --> F["A->T(R) += alpha*w_B"]
    S -- no --> D["redirect: A->T(R) = alpha*w_B"]
    F --> Z{"beta*w_B != 0?"}
    D --> Z
    Z -- no --> Done["T bias unchanged"]
    Z -- yes --> C{"bias-1 constant listed before T?"}
    C -- yes --> R1["reuse it: C->T(R) += beta*w_B"]
    C -- no --> M{"constants < MAX_SUPPORT_CONSTANTS?"}
    M -- yes --> N["create constant-N at index 0, C->T(R) = beta*w_B"]
    M -- no --> X["decline the group"]
```

**Mutation evidence.** The executor sub-agent ran both mutations in this run and
reverted each before commit. I did not re-run them myself.

- **Dropping the constant edge.** Both the add-to-existing and the push-new-edge
  code were disabled in `apply_group`. Four tests went red:
  - `a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant`
  - `an_existing_bias_one_constant_absorbs_beta_into_its_edge_in_that_role`
  - `a_constant_with_an_edge_in_a_different_role_is_not_added_to`
  - `a_full_cap_of_non_bias_one_constants_declines_an_if_target_that_needs_beta`
- **Ignoring the role when matching survivor edges.** The survivor-edge map was
  keyed by target only.
  `an_if_edge_in_a_role_the_survivor_does_not_feed_is_redirected_not_folded_into_another_role`
  went red.

**Red before the implementation.** The new tests were written first and run
against the unchanged source. Six of them failed, each with `removed_neurons` 0:

- `a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant`
- `an_existing_bias_one_constant_absorbs_beta_into_its_edge_in_that_role`
- `a_constant_with_an_edge_in_a_different_role_is_not_added_to`
- `a_full_cap_of_non_bias_one_constants_declines_an_if_target_that_needs_beta`
- `a_zero_beta_into_an_if_role_needs_no_support_constant`
- `a_bias_one_constant_listed_after_the_if_target_is_not_reused`

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A removed neuron feeding an IF condition role with `β ≠ 0` merges.
  The test asserts: the IF reads the survivor and a bias-1 constant in that
  role; the constant edge weight is the derived `β·w_B`; outputs are within 1e-5
  on 25 probe rows, with the expected values from the input creature through
  `compile_creature` + `activate`. — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant`
  — reviewer: met
- **met** — The same merge into a positive role and into a negative role passes
  the same three checks. — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant`
  (loops over all three roles) — reviewer: met
- **met** — With three bias-1 constants already present, the merge reuses one
  and the creature still holds exactly three. — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_existing_bias_one_constant_absorbs_beta_into_its_edge_in_that_role`
  — reviewer: met
- **met** — With `MAX_SUPPORT_CONSTANTS` constants present and none at bias 1,
  the group is declined and the input is returned unmodified. — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_full_cap_of_non_bias_one_constants_declines_an_if_target_that_needs_beta`
  — reviewer: met
- **met** — A removed neuron feeding a MAXIMUM target is still returned
  unmodified. — evidence:
  `neat-core/tests/compact_signature_merge.rs::a_removed_neuron_feeding_maximum_is_declined_even_when_it_reaches_an_output`,
  `neat-core/tests/compact_signature_merge.rs::removed_neuron_feeding_an_aggregate_target_is_declined`
  — reviewer: met
- **met** — Mutation evidence is recorded in the PR summary: dropping the
  constant edge turns the suite red. Revert the mutation before commit. —
  evidence: the Evidence section above (four tests red, mutation reverted) —
  reviewer: missing — reason: the reviewer saw only the diff, before this
  summary was written; the evidence is recorded above
- **met** — `cargo test --workspace` and `./quality.sh` pass. — evidence: both
  run on the final head (see Test Plan) — reviewer: missing — reason: the
  reviewer is read-only and could not run them; they were run here and passed
- **unrequested** — the β = 0 shortcut (an `IF` target that needs no constant
  merges even at a full cap), tested by
  `a_zero_beta_into_an_if_role_needs_no_support_constant` — reviewer:
  unrequested — reason: it follows from the issue's "when `β ≠ 0`"; without it a
  group that needs no constant would be declined
- **unrequested** — reuse is limited to constants listed before the `IF`
  (`a_bias_one_constant_listed_after_the_if_target_is_not_reused`) — reviewer:
  unrequested — reason: required for exactness, because activation runs in list
  order (see Essential Design Decisions)
- **unrequested** — per-role constant edges
  (`a_constant_with_an_edge_in_a_different_role_is_not_added_to`) — reviewer:
  unrequested — reason: pins "in the same role" for a constant that already
  feeds the `IF` in another role
- **unrequested** — a new constant takes a `CANONICAL_CONSTANT_UUIDS` name and
  is inserted at index 0 — reviewer: unrequested — reason: the issue does not
  say how to name or place one; this reuses the canonical-constant convention
  from `compact_constant_merge`
- **unrequested** — `README.md` "Signature merge" section updated — reviewer:
  unrequested — reason: the old text said `IF` targets are declined, which this
  change makes false
- **unrequested** — the aggregate decline test now also loops over `HYPOT` and
  `HYPOTv2` — reviewer: unrequested — reason: the issue says these "stay
  declined"

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer worked from
`AGENTS.md`.

- **violation** — AGENTS.md "TDD (required)": three code paths had no test. They
  were B's `IF` edge being redirected when the survivor has no edge in that
  role, survivor edges being matched by role, and an untyped edge into an `IF`.
  — evidence: `neat-core/tests/compact_signature_merge.rs:363` — reason: fixed
  in this diff. Three tests were added:
  - `an_if_edge_in_a_role_the_survivor_does_not_feed_is_redirected_not_folded_into_another_role`
    (goes red when the role is ignored)
  - `an_untyped_edge_into_an_if_folds_into_the_survivors_positive_edge`
  - `two_removed_neurons_share_one_minted_support_constant`
- **clean** — the reviewer checked these and found them compliant:
  - AGENTS.md has no rule worded as enforced by review only. The nearest, "what,
    not how" tests named for behaviour, holds.
  - Oracle rule 1: the expected outputs come from the input creature through
    `compile_creature` + `activate`.
  - Oracle rule 3: weights are derived values, not magic numbers, and a guard
    shows both `IF` branches are taken.
  - Decline tests have positive controls.
  - One home per rule: the cap and bias values and `CANONICAL_CONSTANT_UUIDS`
    are imported, not restated.
  - `IF` semantics match the forward pass, and the Issue #577 two-roles rule
    holds.
  - `find_group` and `apply_group` both call `support_constant`.
  - No public API change (Issue #644).
  - The ownership fence, unsafe/SIMD code and wasm cfg are untouched.

## Test Plan

**Added to `neat-core/tests/compact_signature_merge.rs`:**

- `a_removed_neuron_feeding_an_if_role_merges_with_beta_on_a_new_support_constant`
- `an_existing_bias_one_constant_absorbs_beta_into_its_edge_in_that_role`
- `a_constant_with_an_edge_in_a_different_role_is_not_added_to`
- `a_full_cap_of_non_bias_one_constants_declines_an_if_target_that_needs_beta`
- `a_zero_beta_into_an_if_role_needs_no_support_constant`
- `a_bias_one_constant_listed_after_the_if_target_is_not_reused`
- `a_removed_neuron_feeding_maximum_is_declined_even_when_it_reaches_an_output`
- `an_if_edge_in_a_role_the_survivor_does_not_feed_is_redirected_not_folded_into_another_role`
- `an_untyped_edge_into_an_if_folds_into_the_survivors_positive_edge`
- `two_removed_neurons_share_one_minted_support_constant`

**Removed:** `removed_neuron_feeding_an_if_target_is_declined`. It pinned the
decline of an `IF` target, which the issue reverses ("Let the signature-merge
pass merge a group whose removed neuron feeds an IF role"). The IDENTITY-target
control it also made is still covered by
`removed_neuron_feeding_an_aggregate_target_is_declined`.

**Changed:** `removed_neuron_feeding_an_aggregate_target_is_declined` now also
loops over `HYPOT` and `HYPOTv2`. Its existing assertions are unchanged, and the
`t` it feeds is a dead end, so only the decline rule can refuse the merge.

**Results on the final head:**

- `cargo test -p neat-core --test compact_signature_merge`: 45 passed, 0 failed.
- `cargo test --workspace`: 1672 passed, 0 failed.
- `./quality.sh < /dev/null`: exit 0, "All quality checks passed!".

**Not checked:**

- `cargo check --target wasm32-unknown-unknown`: the change touches no wasm-only
  code.
- The `downstream-consumers` compile: no public API changed. The pass now merges
  where it used to decline, and no consumer calls it yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
