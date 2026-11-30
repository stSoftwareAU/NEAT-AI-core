# PR summary — Issue #822

## Summary

In a recurrent creature, the forward pass reads a back edge (source listed at
or after its target) one tick late. That read is 0 on a fresh or reset
network, and the previous record's value after that. `fixed_activation` treats
a source with no inward edge as fixed at its empty-input value and does not
look at listing order. Three callers acted on that value as if it were read on
every tick:

- cleanup's `IF` static-condition rewrite (`static_condition_branch`), which
  flattened the `IF` to the wrong branch (the issue);
- `prune_synapse`'s source fold, which folded the value into the target's bias
  and labelled it `Exact` (the issue comment);
- `prune_neuron`'s structural fold, which did the same (the issue comment).

All three now ask a new `fixed_read`. It treats a fixed source read through a
back edge as fixed only when its value is exactly `0`. Otherwise the `IF` keeps
branching, and the prune falls back to the caller's statistics, or names the
target on `uncompensated`, so the result is not `Exact`.

Closes #822.

## Spec

### Intent and Rationale

- The issue's suggested fix is to treat a condition source as not fixed when
  its edge into the `IF` is not a forward edge, and to reuse `listing_positions`
  and `is_forward_edge`. The comment reports the same defect in the two prune
  folds. All three ask the same question, so the rule lives in one helper,
  `prune_cleanup::fixed_read`, instead of three separate checks.
- The value `0` is the one exception. A neuron that is `0` on every tick is
  also `0` a tick late, which is the reasoning `fold_zero_inward_hidden` already
  uses (Issue #815). This keeps exact folds of a zero source.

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
- `prune_neuron::shortfall_costs_nothing` checks the caller's creature with
  `static_condition_branch`, so it now refuses the `Exact` route too when a
  condition source is read late.

### Undiscoverable Facts

- The issue comment was truncated after "Reuse `comp". I read its suggested fix
  as "compensate only through a forward edge", which matches the issue's own
  fix.

## Evidence

Backend-only change, with no UI files.

```mermaid
flowchart LR
    S["source with no inward edge"] --> F["fixed_activation<br/>(neuron alone)"]
    F --> R{"fixed_read:<br/>reader's edge is a back edge?"}
    R -- no --> V["fixed value"]
    R -- "yes, value is 0" --> V
    R -- "yes, value is not 0" --> N["None: varies"]
    V --> U1["IF flattened / bias fold, Exact"]
    N --> U2["IF keeps branching /<br/>statistics or uncompensated"]
```

## Test Plan

Each "red" test below was written first and observed failing on the unfixed
code.

- `neat-core/tests/prune_synapse.rs`:
  - `a_condition_source_read_late_is_not_treated_as_fixed_by_the_if_rewrite`,
    the issue's fixture: prune `input-0 -> z`. It was red on
    `static_if_neurons` (`[if-0 Positive]` against `[]`). It now asserts that
    the `IF` is kept, reset outputs are `2x` before and after, and stateful
    outputs are `[1.0, 0.5, 0.5]`.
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
- `neat-core/tests/prune_neuron.rs`:
  - `a_condition_source_read_late_is_not_treated_as_fixed_by_the_if_rewrite`.
    It removes an unrelated `spare` neuron, because `prune_neuron` cannot cut
    the `input-0 -> z` edge. It was red on `static_if_neurons`.
  - `a_removed_neuron_read_late_is_not_folded_exactly`. It was red with `Exact`
    against `Approximate`.
  - `a_removed_neuron_read_early_is_folded_exactly` and
    `a_zero_removed_neuron_read_late_is_folded_exactly`, the controls. They
    pass on both.
- No existing test was edited or removed.

Results on the final code:

- `cargo test -p neat-core` with `--test prune_synapse`, `--test prune_neuron`,
  `--test prune_cleanup`, `--test compact_if_collapse` and
  `--test compact_creature` passed (66, 59, 52, 14 and 38 tests).
- `cargo test -p neat-core --lib` passed (300 tests).
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean.
- `./quality.sh < /dev/null` exited 0 ("All quality checks passed!").

Not checked:

- The `wasm32` build was not run. The change touches no wasm-only code.
- `scripts/check-downstream-consumers.sh` was not run; CI runs it. No public
  signature changed, because every changed function is `pub(crate)` or private.
- `compact_if_collapse` keeps its own transitive back-edge walk. It answers a
  wider question (a source fed by a later neuron), so it was not merged into
  `fixed_read`.
