# PR summary — Issue #849

## Summary

The signature-merge pass now merges two hidden `IF` neurons when all of these
hold:

- they read the same sources in each role;
- their condition weights share one positive factor;
- their positive and negative weights share one factor `k`.

The removed neuron `B` folds into the survivor as `B = k·A + bias_B − k·bias_A`,
so `α = k` and `β = bias_B − k·bias_A`. The fold uses the outward rewrite and
target-bias fold the pass already had. Closes #849.

## Spec

### Intent and Rationale

- The forward pass computes `IF` as
  `(condition_sum > 0 ? positive_sum : negative_sum) + bias`, and the condition
  sum carries no bias (`activate`, `neat-core/src/network.rs`). A positive
  condition factor therefore keeps the same branch, and either branch's sum
  scales by `k`, which makes `B` an affine image of `A`.
- `fit_inward` already fitted one ratio `k` over every inward edge. For `IF` it
  now fits two ratios: the condition edges on their own (the ratio must be
  positive), and `k` over the positive and negative edges. The fit still
  produces `c = b_B − k·b_A`, and the new `Relation::IfBranch`
  (`neat-core/src/compact_signature_merge.rs:210`) maps that to `α = k`,
  `β = c`.

### Essential Design Decisions

- Each inward edge of an `IF` neuron is keyed by its role as the forward pass
  reads it. A standard edge (untyped, or any unrecognised type) keys as
  `positive`. A source that plays different roles in the two neurons therefore
  puts them in different signature groups, so the pair is never fitted at all.
  Non-`IF` neurons keep the raw type-string key unchanged.
- Ties within one `(source, role)` key are broken by the parsed synapse type
  (`neat-core/src/compact_signature_merge.rs:440`). An `IF` neuron may legally
  take both a standard and a `positive` edge from one source, and both key as
  `positive`. Without the tie-break, the sort kept each neuron's listing order.
  So an exact-twin pair that listed those two edges in opposite orders paired
  A's standard edge with B's `positive` one, failed the ratio fit, and came back
  unmerged. Before this change the pair merged, because its key was the raw type
  string. `validate_no_duplicate_synapses` keys on the parsed type, so the
  parsed type is unique for each source and target, and the order no longer
  depends on how the creature lists the edges. The group key is still
  `(source, role)`.
- "A standard synapse feeds the positive sum" now has one owner,
  `SynapseType::if_role` (`neat-core/src/synapse_type.rs:29`). It is called by
  the new key (`if_role` at `neat-core/src/compact_signature_merge.rs:494`) and
  by `ConsumerView::lane` in `neat-core/src/compact_constant_merge.rs:500`,
  which had restated the rule. The forward-pass arms in `network.rs` and
  `batch_scoring.rs` are hot paths and were left alone.
- The proportionality test was extracted into `common_ratio`
  (`neat-core/src/compact_signature_merge.rs:507`) with unchanged semantics: a
  relative tolerance of `1e-9`, `0/0` pairs skipped, zero against non-zero
  refused, and `1.0` when no non-zero pair remains. Both `IF` ratios and the
  non-`IF` ratio go through it.
- A condition sum within f32 rounding of zero could take the other branch after
  scaling. The pass's existing self-guard catches that, as it does for the
  threshold relations.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@4392bb5dda1b,
  milestone/811-neat-core-signature-merge-signature-merge@91a8cd677258 — since
  2026-11-30T20:08:41Z (issue opened) — 2 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. The two listed
  commits are #847 (this issue's dependency, which added the pass) and #848 (the
  scale, mirror and threshold relations). Neither touches `IF` pairs, and this
  branch builds on both.
- The owner's newest directions on #811 (migrate `ParallelBridgeMerge.ts`; check
  whether the rules apply to other squashes such as `BIPOLAR`) do not conflict
  with this sub-issue. #848 covered `BIPOLAR`.

## Evidence

Backend-only Rust change; no UI files touched.

```mermaid
flowchart LR
    A["hidden IF pair"] --> K{"same (source, role) key?<br/>standard edge = positive"}
    K -- no --> X["different groups: not fitted"]
    K -- yes --> C{"condition ratio m<br/>proportional and m > 0?"}
    C -- no --> D["declined"]
    C -- yes --> B{"positive + negative<br/>share one k?"}
    B -- no --> D
    B -- yes --> M["IfBranch: alpha = k, beta = b_B - k*b_A"]
    M --> F["outward rewrite + target-bias fold"]
    F --> G{"self-guard: outputs preserved?"}
    G -- no --> U["input returned unchanged"]
    G -- yes --> R["merged creature"]
```

Mutation evidence (each was applied, the suite was run, and the mutation was
reverted before commit):

| Mutation                                                                     | Result                                                                                                                                                             |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Drop the `− k·bias_A` term (`c = bias_b`)                                    | red: 16 tests, including `an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases` and `a_standard_edge_into_an_if_pairs_with_a_positive_edge` |
| Accept a negative condition factor (`condition <= 0.0` → `condition == 0.0`) | red: `an_if_pair_whose_condition_factor_is_negative_is_declined`                                                                                                   |
| Make the `IF` edge key role-blind (`if_role(..)` → `""`)                     | red: 6 tests, including `an_if_pair_whose_sources_differ_by_role_is_declined`                                                                                      |
| Drop the parsed-type tie-break (sort by `(source, role)` only)               | red: `an_exact_twin_if_pair_merges_whatever_order_its_shared_role_edges_are_listed` (`opposite order`: 0 removed, expected 1)                                      |

Issue numbers cited as provenance:

- #849: Signature merge 3: merge IF neurons whose role weights are proportional
- #848: Signature merge 2: add the scale, mirror and threshold relations
- #847: Signature merge 1: add the signature-merge pass with its self-guard, for
  exact twins, IDENTITY and COMPLEMENT
- #811: the parent milestone issue

## Test Plan

- Added to `neat-core/tests/compact_signature_merge.rs`:
  - `an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases`
  - `a_standard_edge_into_an_if_pairs_with_a_positive_edge`: a standard edge
    pairs with a positive one. Its counterpart is declined when the untyped edge
    stands where a negative one did, with an all-typed control.
  - `an_if_pair_whose_condition_factor_is_negative_is_declined`
  - `an_if_pair_whose_positive_and_negative_factors_differ_is_declined`
  - `an_if_pair_whose_sources_differ_by_role_is_declined`
  - `an_if_pair_whose_condition_weights_are_not_proportional_is_declined`
  - `an_exact_twin_if_pair_merges_whatever_order_its_shared_role_edges_are_listed`:
    a bit-identical `IF` pair, each taking an untyped edge (0.5) and a
    `positive` edge (0.9) from `input-0`. B lists the two in the same order as
    A, then in the opposite order. Both must merge with `w(h-a → out) = 0.75`
    and the output bias unchanged at `0.2`. A fixture guard checks that the
    creature compiles. This test was added after the pre-PR verifier's finding.
    It went red at the previous head (`opposite order`: 0 removed) and passes
    with the tie-break.

  Each decline test uses a dead-end fixture, where B feeds only a hidden neuron
  with no path to an output. That way only the decline rule can refuse the
  merge, not the self-guard, and each test has a control that merges.

- TDD: the six tests were written first and observed failing against the unfixed
  pass (6 failed, 29 passed), then passing after the change.
- No existing test was edited. The header comment of
  `neat-core/tests/compact_signature_merge.rs` now names #849.
- `ConsumerView::lane` was switched to `SynapseType::if_role` with identical
  behaviour. It is covered by the existing
  `neat-core/tests/compact_constant_merge.rs` (all passing).
- `./quality.sh < /dev/null` passed on the final code (exit 0).

Not checked: the wasm32 and wasm64 builds, since no wasm-gated code was touched.
Remaining risk: none known.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — An IF pair with condition weights ×2, positive and negative weights
  ×−1.5, and different biases merges. The test asserts: one fewer neuron; the
  removed neuron's condition, positive and negative inward synapses are gone;
  outputs within 1e-5 on 25 probe rows, with the expected values from the input
  cr — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases (if_pair(2.0, -1.5, -1.5), biases 0.3 / -0.2; checks removed_neurons == 1 and assert_b_gone; checks that no condition/positive/negative synapse enters h-b; assert_probe_parity runs`
  — reviewer: met
- **met** — Each of these is returned unmodified: an IF pair whose condition
  factor is negative; a pair whose positive and negative factors differ; a pair
  whose sources differ by role (the same source as condition in one and positive
  in the other). — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_whose_condition_factor_is_negative_is_declined, ::an_if_pair_whose_positive_and_negative_factors_differ_is_declined, ::an_if_pair_whose_sources_differ_by_role_is_declined (assert_declined checks removed_neurons == 0 and that the result equals th`
  — reviewer: met
- **met** — Mutation evidence is recorded in the PR summary: dropping the −
  k·bias_A term turns the suite red. Revert the mutation before commit. —
  evidence:
  `docs/archive/pr-summaries/pr-summary-849.md mutation table: 'Drop the − k·bias_A term ( c = bias_b )' turned 16 tests red, including the β test; compact_signature_merge.rs on the branch still computes c = bias_b - k * bias_a , so the mutation was reverted`
  — reviewer: met
- **met** — cargo test --workspace and ./quality.sh pass. — evidence:
  `cargo test --workspace on HEAD 43a2a3a: 1663 passed, 0 failed; cargo fmt --check and cargo clippy --workspace --all-targets -D warnings are clean; pr-summary-849.md records ./quality.sh < /dev/null exiting 0 on the final code`
  — reviewer: met

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — No CODING-STANDARDS.md exists in this repository, so the diff was
  checked against AGENTS.md and the family principles it links. Findings:
  Australian English ('unrecognised'); TDD, with what-tests named after
  behaviour; no vacuous oracles (expected values derived beside each assertion,
  a guard that b
