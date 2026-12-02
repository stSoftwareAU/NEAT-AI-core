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
  unmerged. Before this change the pair merged, because its key was the raw
  type string. `validate_no_duplicate_synapses` keys on the parsed type, so the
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

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — An IF pair with condition weights ×2, positive and negative weights
  ×−1.5, and different biases merges — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases`
  — reviewer: met
- **met** — one fewer neuron — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases`
  (`removed_neurons == 1`, `assert_b_gone`) — reviewer: met
- **met** — the removed neuron's condition, positive and negative inward
  synapses are gone — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_with_proportional_role_weights_merges_with_beta_from_both_biases`
  (no synapse into `h-b` for any of the three roles) — reviewer: met
- **met** — outputs within 1e-5 on 25 probe rows, with the expected values from
  the input creature through `compile_creature` + `activate` — evidence:
  `assert_probe_parity` in the same test, plus a check that the probe rows
  exercise both branches — reviewer: met
- **met** — the derived `β`, with the derivation written beside it — evidence:
  same test, `β = −0.2 − (−1.5)(0.3) = 0.25`, asserted through the folded output
  bias `0.2625` and weight `0.125` — reviewer: met
- **met** — an IF pair whose condition factor is negative — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_whose_condition_factor_is_negative_is_declined`
  (dead-end fixture, so only the decline rule can refuse it; positive control at
  ×2) — reviewer: met
- **met** — a pair whose positive and negative factors differ — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_whose_positive_and_negative_factors_differ_is_declined`
  (dead-end fixture plus control) — reviewer: met
- **met** — a pair whose sources differ by role (the same source as condition in
  one and positive in the other) — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_if_pair_whose_sources_differ_by_role_is_declined`
  — reviewer: partial — reason: the reviewer saw a role-swap fixture that left B
  with A's `(source, role)` set, so the condition ratio refused it instead of
  role keying. The test was rewritten (`role_keyed_if_pair`): `input-0` is
  condition in A and positive in B, and every weight is ×2 so a role-blind key
  would merge. It goes red when the key ignores roles.
- **met** — Mutation evidence is recorded in the PR summary: dropping the
  `− k·bias_A` term turns the suite red — evidence: the mutation table under
  Evidence above — reviewer: missing — reason: the reviewer saw only the diff,
  before this summary was written; the mutation was run, turned 16 tests red,
  and was reverted.
- **met** — `cargo test --workspace` and `./quality.sh` pass — evidence:
  `./quality.sh < /dev/null` exited 0 on the final code, with 116
  `test result: ok` lines and none failed — reviewer: missing — reason: the
  reviewer is read-only and could not run the gate; it was run here and passed.
- **met** — (pre-PR verifier finding) an exact-twin `IF` pair that the pass
  merged before this change still merges when its standard and `positive` edges
  from one source are listed in opposite orders — evidence:
  `neat-core/tests/compact_signature_merge.rs::an_exact_twin_if_pair_merges_whatever_order_its_shared_role_edges_are_listed`
  — reviewer: not re-reviewed — reason: this was fixed after the reviewer pass
  in response to the verifier. The test is red without the tie-break and green
  with it.
- **unrequested** — the `README.md` "Signature merge" section names Issue #849
  and describes the `IF` relation — reviewer: unrequested — reason: the code
  change describes behaviour that README section documents, so the docs change
  rides with it.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — a refusal test must be refused by the rule it names: the
  role-differ test was refused by the condition-ratio rule — evidence:
  `neat-core/tests/compact_signature_merge.rs:1045` — reason: fixed in this diff
  (rewritten with `role_keyed_if_pair`; a role-blind key mutation turns it red)
- **violation** — DRY, one owner per rule: `if_role` restated the
  standard-is-positive mapping already in `ConsumerView::lane` — evidence:
  `neat-core/src/compact_signature_merge.rs:484` — reason: fixed in this diff
  (`SynapseType::if_role` in `neat-core/src/synapse_type.rs` now owns the rule,
  and both passes call it)
- **clean** — `IF` maths against the forward pass; the `fit_inward` refactor
  preserves the non-`IF` path and `bit_identical`; the independent
  `compile_creature`/`activate` oracle; no vacuous oracle (both branches
  exercised); "Check where you insert" (review-enforced); "Adding a member owes
  a docs change" (relation table, Declines, `InwardFit.k` doc, README);
  what-not-how tests; Australian English; no existing test expectation changed.
  The optional notes were also addressed: the table row order, the
  non-proportional condition bullet, the `Candidate.inward` doc, the test header
  line and the unreachable `"positive"` fallback.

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
