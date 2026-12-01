# PR summary — Issue #810

## Summary

Cleanup's constant cap (`MAX_SUPPORT_CONSTANTS = 3` bias-1 constants per
creature, `IF` roles included) now also merges a surplus constant whose edge
would land a second time on a `MEAN` target. The two edges' weights are summed,
and every inward weight of that `MEAN` is multiplied by `(n - 1) / n`, where `n`
is its inward edge count before the merge. `MEAN` computes `Σ w·a / n + bias`,
so its output is unchanged in real arithmetic. A `HYPOT` / `HYPOTv2` collision
still keeps the constants apart and names the surplus on
`CleanupOutcome::surplus_constants`; #817 removes those squashes.

This is a **documented runtime behaviour** change: no public item changed, but a
`MEAN` collision now fills `merged_constants` / `removed_synapses` instead of
`surplus_constants`, and every inward weight of that `MEAN` is rewritten. Under
[RELEASING.md "What counts as breaking"](../../../RELEASING.md#what-counts-as-breaking)
it is signalled as breaking, with the `!` commit marker and a `0.27.0`
breaking-change log entry, as `0.18.0`, `0.25.0` and `0.26.0` were.

Closes #810.

## Spec

### Intent and Rationale

- `merge_rule` returns `Never` for `MEAN`, so `can_repoint_onto` used to refuse
  any cap merge that put a second edge on a `MEAN`. More than three constants
  then survived compaction.
- The `(n - 1) / n` rescale is the rewrite the issue agreed on (Round 3): one
  merged edge, with the divisor's change folded into the weights.

### Essential Design Decisions

- The rewrite runs **only** inside `enforce_constant_cap` (Round 4).
  `can_repoint_onto` takes a new private `MeanCollision` argument: the fold path
  passes `Refuse`, and the cap passes `Rescale`. `merge_rule`, `merge_weights`,
  `insert_edge` and the splice path are unchanged, so fold, rewire and
  duplicate-edge merges onto a `MEAN` still keep both edges.
- `Engine::merge_onto_mean_rescaled` handles the surplus constant's `MEAN` edges
  one at a time, recomputing `n` for each merge, so it stays exact when one
  constant feeds several `MEAN`s. An edge into a `MEAN` the host does not feed
  is re-pointed with no rescale. The absorbed edge is recorded on
  `removed_synapses` under the **host's** key, which is how `insert_edge`
  records every other cap merge.
- The summed weight is checked for overflow (`CleanupError::NonFiniteWeight`).
  The `(n - 1) / n` scaling needs no check: `n >= 2`, so the factor lies in
  `[1/2, 1)` and a finite weight stays finite. The first draft carried that
  unreachable guard; it was removed after the standards review.
- There is no per-merge skip for a `MEAN` that feeds an `IF` condition (Round
  5). The `f32` drift is within tolerance. In `Safe` mode, `compact_creature`'s
  exactness probe (#814) still discards a result that moves beyond
  `max(1e-5, 1e-4 * scale)`. The probe runs when the input carries a role-typed
  `IF` or a discontinuous squash, which covers every `MEAN` that feeds an `IF`
  condition.

### Undiscoverable Facts

- The owner accepts float-level drift from the rescale (Round 5): "within the
  tolerances of normal floats".
- `HYPOT` / `HYPOTv2` keep the exception until #817, because the owner says no
  production creature uses them (Round 2).

## Evidence

Backend-only Rust change; no UI files are touched.

```mermaid
flowchart LR
    S["surplus constant S"] --> C{"can_repoint_onto(S, host, Rescale)"}
    C -- "HYPOT collision" --> K["keep S, name it on surplus_constants"]
    C -- ok --> M["merge_onto_mean_rescaled:<br/>sum S's MEAN edge into host's,<br/>scale MEAN inward weights by (n-1)/n"]
    M --> R["repoint_outward(S, host, 1.0)"]
    R --> D["remove S, record on merged_constants"]
```

- `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`
  covers the issue's "Done means" end to end. The fixture has five bias-1
  constants feeding the positive and negative roles of two `IF`s, plus a `MEAN`
  read by both `IF` conditions. Safe `compact_creature` returns `Changed`, with
  exactly 3 constants (the issue's "at most 3", pinned), all at bias `1`.
  Outputs at five probes are within `max(1e-5, 1e-4 * scale)` of the input's,
  using the probe's own `1e-3` scale floor, and the hand-derived value at
  `x = 0` is `1.4`. `cleanup_creature` on the result reports `changed == false`
  with `surplus_constants` empty, and a second compaction is `NoOp`.
- `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`
  checks the rewrite's weights against values derived by hand: `2/3`, `2/3`,
  `0.2·2/3` and `0.3·2/3`, with 4 inward edges. It also checks the merged and
  surplus lists and the `MEAN` value `(x + 1.5) / 6`, and that a second cleanup
  changes nothing.
- `neat-core/tests/prune_cleanup.rs::a_surplus_constant_feeding_two_means_rescales_only_the_one_its_host_feeds`
  covers a surplus constant feeding two `MEAN`s, one the host does not feed
  (re-pointed, weights `1.0` / `0.4` unchanged) and one it does (merged, `2/3`
  and `0.6·2/3`). It also checks the single `removed_synapses` entry
  `c-1 → mean-b` and the hand-derived output `1.525` at `x = 0.75`.
- `neat-core/tests/prune_cleanup.rs::a_mean_merge_whose_summed_weight_overflows_is_refused`
  checks that two edges of `f64::MAX / 1.5` come back as `NonFiniteWeight` on
  `c-1 → mean-1`.

## Test Plan

- **Rewritten:**
  `neat-core/tests/prune_cleanup.rs::a_budget_the_maths_will_not_allow_is_reported_rather_than_forced`
  is now `surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`, on
  the same fixture.
  - The issue retires the old behaviour: "Existing tests … that assert the
    `MEAN` cap exception … are rewritten to assert the merge".
  - Removed assertions: 5 constants survive, and
    `surplus_constants == ["c-4","c-5"]`. The issue makes both untrue for a
    `MEAN`.
  - Kept assertion: `assert_same_function` on the same fixture, so the "no
    change to what it computes" guard remains.
  - The "surplus is named, not silently left" behaviour moves to the new test
    below.
- **Added:**
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`.
  - It is the old test's assertions on a `HYPOT` target, swept over both `HYPOT`
    and `HYPOTv2`: 5 constants, `surplus_constants == ["c-4","c-5"]`, nothing
    merged, and the same function. A mutant letting `HYPOTv2` through the cap
    turns it red (the `HYPOTv2` sweep was added after the spec review found that
    mutant surviving).
  - It is green on base as well, by design: it pins the exception that remains.
- **Added:**
  `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`.
- **Added after the standards review:**
  `a_surplus_constant_feeding_two_means_rescales_only_the_one_its_host_feeds`
  and `a_mean_merge_whose_summed_weight_overflows_is_refused`. The review showed
  that three branches of `merge_onto_mean_rescaled` could be broken with every
  test still green.
- **Red against the unfixed base source** (base `prune_cleanup.rs` restored, new
  tests kept):
  - The compaction test failed with `4 constants survived`.
  - The rewritten cleanup test failed with `left: 5, right: 3`. The spec
    reviewer reproduced both failures from a clean target directory.
- **Mutation evidence for the new branches** (one mutation at a time, each
  reverted, `cargo test -p neat-core --test prune_cleanup`):
  - host-absent re-point → `return Ok(())`: red
    (`a_surplus_constant_feeding_two_means_…`);
  - `removed_synapses` push disabled: red (same test);
  - `removed_synapses` keyed on the surplus instead of the host: red (same
    test);
  - summed-weight overflow guard → `if false`: red
    (`a_mean_merge_whose_summed_weight_overflows_is_refused`);
  - reported role left as the edge's raw role instead of `canonical_role`: red
    (`a_surplus_constant_feeding_two_means_…`, whose absorbed edge carries a
    stray `positive` role);
  - `HYPOTv2` allowed through the cap: red
    (`surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`).
  - The spec reviewer also confirmed `(n - 1) / n` → `1.0` turns both the
    rewritten cleanup test and the compaction test red. The compaction test goes
    red because the Safe probe discards the result.
- **Green after the fix:**
  `cargo test -p neat-core --test prune_cleanup --test compact_creature` gave 64
  and 54 passed. `a_mean_target_keeps_one_edge_per_folded_source` and the other
  fold-path `MEAN` tests still pass unchanged.
- **Full gate:** `./quality.sh < /dev/null` passed on the final head
  (`✅ All quality checks passed!`). That covers fmt, clippy `-D warnings`, the
  full workspace tests, docs and the release build.

Not checked: `cargo check -p neat-core --target wasm32-unknown-unknown`. The
diff touches no wasm-gated code. No public signature changed, so the
`downstream-consumers` CI job should compile every consumer unchanged. In the
sibling checkouts available here (NEAT-AI, NEAT-AI-Backpropagation,
NEAT-AI-Rebase), nothing reads `surplus_constants` / `surplusConstants` or calls
`cleanup_creature`. NEAT-AI-scorer, -Forests, -Ockham and -Lamarck are not
checked out here and were not inspected. The standards reviewer cloned
NEAT-AI-Ockham, which calls `cleanup_creature` and `prune_neuron`. It pins
`neat-core` at tag `v0.25.2`, so it is unaffected until it re-pins.

Remaining risk:

- A direct `cleanup_creature`, `prune_neuron` / `prune_synapse` or `PostPrune`
  call runs no exactness probe, so an ulp-level `IF` flip from the rescale is
  accepted there, as the issue agreed (Round 5).
- No test combines a constant kept at its own bias (#819) with a `MEAN` merge.
  The docs say the rescale scales that constant's edge too; this follows from
  the code scaling every inward edge, but no fixture exercises it.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Rule owner: `enforce_constant_cap` / `can_repoint_onto` /
  `merge_rule` in `neat-core/src/prune_cleanup.rs`; no second copy of the cap —
  evidence: `neat-core/src/prune_cleanup.rs` (`MeanCollision`,
  `can_repoint_onto`, `merge_onto_mean_rescaled`, `enforce_constant_cap`;
  `MAX_SUPPORT_CONSTANTS` defined once, `merge_rule` unchanged) — reviewer: met
- **met** — `MEAN` rewrite, applied only inside `enforce_constant_cap`: the two
  edges become one (weights summed), every inward weight multiplied by (n−1)/n
  with n the inward count before the merge — evidence:
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`,
  `neat-core/tests/prune_cleanup.rs::a_surplus_constant_feeding_two_means_rescales_only_the_one_its_host_feeds`
  (single call site in the cap; fold path passes `MeanCollision::Refuse`) —
  reviewer: met
- **met** — Float drift accepted within the probe's `max(1e-5, 1e-4 * scale)`;
  the merge always goes ahead with no per-merge skip for a `MEAN` feeding an
  `IF` condition; in `Safe` mode the #814 probe still discards a result that
  moves beyond tolerance — evidence:
  `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`
  (the `(n-1)/n → 1.0` mutant is discarded by the probe and the test goes red) —
  reviewer: met
- **met** — Rewire and duplicate-edge merges onto a `MEAN` elsewhere in cleanup
  keep both edges, and `a_mean_target_keeps_one_edge_per_folded_source` still
  passes — evidence:
  `neat-core/tests/prune_cleanup.rs::a_mean_target_keeps_one_edge_per_folded_source`
  (unchanged, green; switching the fold path to `Rescale` turns it and 12 others
  red) — reviewer: met
- **met** — `HYPOT` / `HYPOTv2` targets keep the exactness exception and are
  still named on `surplus_constants` — evidence:
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`
  (swept over both squashes; a mutant letting `HYPOTv2` through is red) —
  reviewer: met
- **met** — Existing tests asserting the `MEAN` cap exception are rewritten to
  assert the merge; surplus reporting keeps a test with a `HYPOT` target —
  evidence:
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`
  (was `a_budget_the_maths_will_not_allow_is_reported_rather_than_forced`),
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`
  — reviewer: met
- **met** — Done means: a creature with more than three bias-1 constants feeding
  several `IF` roles and a `MEAN` goes through Safe `compact_creature`, returns
  `Changed` with at most 3 constants all bias 1, probe outputs within
  `max(1e-5, 1e-4 * scale)`, `surplus_constants` empty, and a second run reports
  no change — evidence:
  `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`
  (`CompactReport` has no `surplus_constants`, so it is read from
  `cleanup_creature` on the result, with `changed == false` there and
  `CompactOutcome::NoOp` on the second compaction) — reviewer: met
- **unrequested** — summed-weight overflow guard in `merge_onto_mean_rescaled`
  and `a_mean_merge_whose_summed_weight_overflows_is_refused` — reviewer:
  unrequested — reason: defensive; matches the `NonFiniteWeight` guards in
  `scale_outward` / `repoint_outward`
- **unrequested** — the absorbed `MEAN` edge is reported on `removed_synapses`
  under the host's key — reviewer: unrequested — reason: keeps the cap's report
  consistent with how `insert_edge` reports every other cap merge
- **unrequested** — `README.md` rows/paragraphs, the `RELEASING.md` `0.27.0`
  breaking-change log entry, and this summary — reviewer: unrequested — reason:
  the repository's docs and release rules require them for a
  documented-behaviour change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — TDD / oracle rule 2: the host-absent re-point branch, the
  `removed_synapses` record, and the overflow guard each survived mutation —
  evidence: `neat-core/src/prune_cleanup.rs` (`merge_onto_mean_rescaled`) —
  reason: fixed in this diff
  (`a_surplus_constant_feeding_two_means_rescales_only_the_one_its_host_feeds`,
  `a_mean_merge_whose_summed_weight_overflows_is_refused`; each mutant now red)
- **violation** — dead defensive code: an `is_finite` guard after the `(n-1)/n`
  scaling could never fire — evidence: `neat-core/src/prune_cleanup.rs`
  (`merge_onto_mean_rescaled`) — reason: fixed in this diff (removed, with the
  `[1/2, 1)` bound stated beside the loop)
- **violation** — oracle rule 2: the role on the reported `removed_synapses` key
  survived mutation — evidence: `neat-core/src/prune_cleanup.rs`
  (`canonical_role(SquashType::Mean, …)` in `merge_onto_mean_rescaled`) —
  reason: fixed in this diff (the absorbed edge in the two-`MEAN` fixture
  carries a stray `positive` role; the raw-role mutant is red)
- **violation** — untested documented behaviour: `HYPOTv2` collisions were
  documented as refused but only `HYPOT` was pinned — evidence:
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`
  — reason: fixed in this diff (swept over `HYPOT` and `HYPOTv2`)
- **violation** — RELEASING.md "What counts as breaking": a documented-behaviour
  change was unsignalled — evidence: `RELEASING.md` breaking-change log —
  reason: fixed in this diff (`0.27.0` entry, and the commit carries the
  `fix(prune_cleanup)!:` marker)
- **violation** — docs accurate against code: README and rustdoc presented the
  Safe probe as unconditional and omitted `prune_neuron` / `prune_synapse` as
  probe-less callers, and the README did not mention the rescale's `f32` drift —
  evidence: `README.md` "Every rewrite is exact" table and constant-cap
  paragraph, `neat-core/src/prune_cleanup.rs` (`enforce_constant_cap` rustdoc) —
  reason: fixed in this diff
- **violation** — untested documented behaviour: no fixture combines a constant
  kept at its own bias (#819) with a `MEAN` merge, though the docs say its edge
  is rescaled too — evidence: `README.md` constant-cap paragraph, `RELEASING.md`
  `0.27.0` entry — reason: not fixed; named under Remaining risk for the
  reviewer
- **clean** — rescale correctness against `MEAN`'s `Σ w·a / n + bias`; one owner
  per rule (`merge_rule`, `merge_weights`, `insert_edge` and the fold path
  unchanged); no `pub` surface changed; hand-derived oracles independent of
  cleanup (2/3, 1.525, 1.4, 0.375); test names describe behaviour; fixed-point
  and second-compaction `NoOp` checks
