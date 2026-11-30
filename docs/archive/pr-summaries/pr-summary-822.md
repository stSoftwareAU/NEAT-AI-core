# PR summary — Issue #822

## Summary

In a recurrent creature, the forward pass reads a back edge (source listed at or
after its target) one tick late. That read is 0 on a fresh or reset network, and
the previous record's value after that. `fixed_activation` treats a source with
no inward edge as fixed at its empty-input value and does not look at listing
order. Three callers acted on that value as if it were read on every tick:

- cleanup's `IF` static-condition rewrite (`static_condition_branch`), which
  flattened the `IF` to the wrong branch (the issue);
- `prune_synapse`'s source fold, which folded the value into the target's bias
  and labelled it `Exact` (the issue comment);
- `prune_neuron`'s structural fold, which did the same (the issue comment).

The two folds now ask a new `fixed_read`. It treats a fixed source read
through a back edge as fixed only when its value is exactly `0`. Otherwise the
prune falls back to the caller's statistics, or names the target on
`uncompensated`, so the result is not `Exact`.

`static_condition_branch` computes the selector twice. The first reading takes
a back-edge source as `0`, which is what a fresh or reset tick sees. The second
takes it at its fixed value, which is what every later tick sees. The function
decides the arm only when both readings pick the same one. A `0.5` source
listed after its `IF` picks the negative arm first and the positive arm after,
so the `IF` keeps branching (the issue). A `-0.5` source picks the negative arm
both times, so the `IF` is still flattened. `prune_neuron`'s
`shortfall_costs_nothing` asks the same function about the caller's creature.
Cutting a late-read condition that never moves the arm is therefore still
`Exact`, as it was on the base.

Closes #822.

## Spec

### Intent and Rationale

- The issue's suggested fix is to treat a condition source as not fixed when its
  edge into the `IF` is not a forward edge, and to reuse `listing_positions` and
  `is_forward_edge`. The comment reports the same defect in the two prune folds.
  The two folds ask the same question, so that rule lives in one helper,
  `prune_cleanup::fixed_read`, instead of two separate checks. The `IF` asks a
  wider question: which arm does the condition pick on every tick? That rule
  lives in `static_condition_branch`, which both the cleanup rewrite and
  `shortfall_costs_nothing` call.
- The value `0` is the one exception. A neuron that is `0` on every tick is also
  `0` a tick late, which is the reasoning `fold_zero_inward_hidden` already uses
  (Issue #815). This keeps exact folds of a zero source.

### Essential Design Decisions

- `condition_selector`'s closure now receives the condition `&SynapseExport`
  instead of the source UUID. That lets cleanup ask about the edge itself.
  `compact_if_collapse` reads `synapse.from_uuid`, and its behaviour is
  unchanged: it still refuses back edges through its own transitive walk.
- `prune_synapse` judges the removed edge. `prune_neuron` uses `is_read_late`,
  so the neuron's value is not offered if any outward edge is a back edge,
  because every one of those edges goes with the neuron. This is conservative:
  targets the neuron feeds through forward edges also lose the structural fold
  in that case.
- `static_condition_branch` does not use `fixed_read`. Refusing every non-zero
  late-read source, as an earlier revision of this branch did, also took the
  `Exact` label off a cut that provably changes nothing (the pre-PR verifier's
  finding). A fixed source changes value only once, from `0` to its fixed
  value, so two readings cover every tick, and the arm is decided only when
  they agree. `prune_neuron::shortfall_costs_nothing` calls it unchanged.

### Documentation

- README: the `prune_neuron` exactness paragraph and its "one further route to
  the label" paragraph now say that the condition must pick the arm on every
  tick, with the `-0.5` and `0.5` examples. In the `prune_synapse` tables, the
  static-condition row states the both-readings rule. The "What the removal
  cost" fixed-source row is limited to a forward edge or a value of `0`, and a
  new row covers a non-zero fixed source read through a back edge.
- The module rustdoc of `prune_synapse` and `prune_neuron`, and the docs on
  `fixed_activation`, `condition_selector`, `static_condition_branch` and
  `shortfall_costs_nothing`, say the same.

### Undiscoverable Facts

- The issue comment was truncated after "Reuse `comp". I read its suggested fix
  as "compensate only through a forward edge", which matches the issue's own
  fix.

## Evidence

Backend-only change, with no UI files.

```mermaid
flowchart LR
    S["source with no inward edge"] --> F["fixed_activation<br/>(neuron alone)"]
    F --> R{"fold, fixed_read:<br/>reader's edge is a back edge?"}
    R -- no --> V["fixed value"]
    R -- "yes, value is 0" --> V
    R -- "yes, value is not 0" --> N["None: varies"]
    V --> U1["bias fold, Exact"]
    N --> U2["statistics or uncompensated"]
    F --> C{"IF, static_condition_branch:<br/>same arm with back edges<br/>read as 0 and as the value?"}
    C -- yes --> FL["IF flattened;<br/>shortfall may stay Exact"]
    C -- no --> BR["IF keeps branching;<br/>shortfall Approximate"]
```

## Test Plan

Each "red" test below was written first and observed failing on the unfixed
code.

- `neat-core/tests/prune_synapse.rs`:
  - `a_condition_source_read_late_is_not_treated_as_fixed_by_the_if_rewrite`,
    the issue's fixture: prune `input-0 -> z`. It was red on `static_if_neurons`
    (`[if-0 Positive]` against `[]`). It now asserts that the `IF` is kept,
    reset outputs are `2x` before and after, and stateful outputs are
    `[1.0, 0.5, 0.5]`.
  - `a_condition_source_listed_before_the_if_is_still_flattened`, an allowed
    control with a forward edge. It passes on both the unfixed and fixed code.
  - `a_zero_condition_source_read_late_is_still_flattened`, which covers the
    zero exception. It passes on both.
  - `a_removed_edge_read_late_is_not_folded_exactly`, the comment's fixture. It
    was red with `Exact` against `Approximate`. It now asserts no bias fold, a
    `NoStatistics` shortfall, and reset outputs of `x`.
  - `a_removed_edge_read_early_is_folded_exactly` and
    `a_zero_removed_edge_read_late_is_folded_exactly`, the controls. They pass
    on both.
  - `a_late_read_condition_that_never_moves_the_arm_is_removed_exactly`, the
    verifier's fixture: `z` (bias `-0.5`, listed after `if-0`) is the only
    condition source. It prunes `z -> if-0` and asserts that `if-0` is
    flattened onto `Negative`, that the result is `Exact`, and that the reset
    and stateful outputs are `2x` before and after. It was red on the previous
    head of this branch (`Approximate`) and passes on the base.
  - `a_late_read_condition_that_moves_the_arm_is_not_removed_exactly`, the
    control with `z` at `0.5`. It asserts `Approximate`, stateful outputs of
    `[1, -1, 2]` before and `[1, -2, 4]` after.
  - `a_late_read_condition_source_on_the_arm_zero_picks_is_still_flattened`:
    the issue's fixture with `z` at `-0.5`. It asserts that cleanup flattens
    `if-0` onto `Negative` and that the outputs are `2x`. It was red on the
    previous head.
- `neat-core/tests/prune_neuron.rs`:
  - `a_condition_source_read_late_is_not_treated_as_fixed_by_the_if_rewrite`. It
    removes an unrelated `spare` neuron, because `prune_neuron` cannot cut the
    `input-0 -> z` edge. It was red on `static_if_neurons`.
  - `a_removed_neuron_read_late_is_not_folded_exactly`. It was red with `Exact`
    against `Approximate`.
  - `a_removed_neuron_read_early_is_folded_exactly` and
    `a_zero_removed_neuron_read_late_is_folded_exactly`, the controls. They pass
    on both.
  - `a_late_read_condition_neuron_that_never_moves_the_arm_is_removed_exactly`
    and `a_late_read_condition_neuron_that_moves_the_arm_is_not_removed_exactly`
    remove `z` itself from the verifier's fixture and assert the same as the
    `prune_synapse` pair. The first was red on the previous head.
- No existing test was edited or removed.

Results on the final code:

- `cargo test --workspace` passed, including `--test prune_synapse` (69
  tests) and `--test prune_neuron` (61 tests).
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean.
- `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core --no-deps` was clean.
- `scripts/check_mermaid.ts` passed.
- `./quality.sh < /dev/null` exited 0 ("All quality checks passed!").

Not checked:

- The `wasm32` build was not run. The change touches no wasm-only code.
- `scripts/check-downstream-consumers.sh` was not run; CI runs it. No public
  signature changed, because every changed function is `pub(crate)` or private.
- `compact_if_collapse` keeps its own transitive back-edge walk. It answers a
  wider question (a source fed by a later neuron), so it was not merged into
  `fixed_read`.
