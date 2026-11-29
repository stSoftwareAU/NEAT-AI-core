# PR summary — Issue #815

## Summary

The forward pass computes neurons in listing order, so an edge whose source is
listed at or after its target (a back edge) is read one tick late. That means 0
on a fresh or reset network, and the previous record's value otherwise. Two
compaction rules ignored this and changed a recurrent creature's outputs. This
PR fixes both. Closes #815.

- `fold_constants` (`neat-core/src/compact_constant_fold.rs`) does not treat a
  hidden neuron fed through a back edge as constant, and does not fold along a
  back edge. This covers the issue's own scenario.
- Cleanup's `fold_zero_inward_hidden` (`neat-core/src/prune_cleanup.rs`) no
  longer turns a zero-inward hidden neuron that is read through a back edge into
  a support constant, which canonical ordering would then list first. This is
  the second instance, reported in the issue comment.

## Spec

### Intent and Rationale

- A fold delivers a value in the same tick, but a back edge delivers it one tick
  late, so folding along one gives a different function of the record stream.
  The boundary is drawn by listing position, the rule the forward pass itself
  follows. `compact_if_collapse` uses the same rule.
- The comment's suggested fix for cleanup was "do not fold or move" the neuron.
  Doing only that leaves a hidden neuron with no inward edge, which cleanup's
  final validation refuses (`NO_INWARD_CONNECTIONS`). `compact_creature` Safe
  would then have errored on a creature the base code returned unchanged. The
  neuron therefore stays hidden and gains an inward edge that keeps its value.

### Essential Design Decisions

- A scalar-squash neuron read late gets one zero-weight untyped edge from a
  support constant. It reuses the first constant if one exists, otherwise it
  mints one through the new `any_support_constant`, which `restore_if_role` now
  shares. The pre-activation is `bias + 1 · 0 = bias`, so the activation does
  not change. The neuron is not listed on `folded_neurons`.
- An aggregate-squash neuron in that position (MINIMUM, MAXIMUM, MEAN, HYPOT,
  HYPOTv2, IF) is left alone. One zero-weight term does not reproduce its
  empty-input rule, so cleanup fails loud through validation rather than
  guessing.
- Both rules work by listing position, not by `forwardOnly`. A creature whose
  edges all point forwards is unaffected. Both are deliberate departures from
  the frozen TypeScript, which ignores listing order.

### Undiscoverable Facts

- On the base code, `compact_creature` Safe already returns the comment's
  fixture with output 1.1 (observed, not traced to the step responsible). The
  wrong output (0.6) shows on the path the comment names: `fold_constants`
  followed by `cleanup_creature`.
- `compile_creature` accepts a constant listed after a hidden neuron, so a
  constant producer can itself be the source of a back edge. A separate test
  covers that case.

## Evidence

Backend only. The evidence is the tests below.

```mermaid
flowchart LR
    E["edge from → to"] --> P{"from listed before to?"}
    P -- yes --> F["fold_constants may fold along it;<br/>cleanup may fold a zero-inward source"]
    P -- "no (back edge, read one tick late)" --> K["fold_constants: not constant, not folded"]
    P -- "no, source has no inward edge" --> S{"scalar squash?"}
    S -- yes --> Z["stays hidden + zero-weight<br/>support-constant edge"]
    S -- no --> R["left alone → validation refuses"]
```

## Test Plan

New tests, each with derived literal expectations:

- `neat-core/tests/compact_constant_fold.rs`:
  - `a_fold_through_a_back_edge_keeps_the_one_tick_delay` uses the issue's
    fixture. Across three stateful records the outputs are `[0.25, 0.75, 0.75]`,
    and `[0.25, 0.25, 0.25]` with `reset_state()` before each record.
  - `a_constant_listed_after_its_consumer_is_not_folded_into_it`: the constant
    producer is itself the back edge.
  - `the_same_chain_with_forward_edges_still_folds` is the allowed control. It
    asserts `changed()`, that `h1`/`h2` are gone, an output bias of 0.5 and
    outputs of 0.75.
- `neat-core/tests/prune_cleanup.rs`:
  - `a_zero_inward_hidden_read_through_a_back_edge_is_not_folded`: `h-z` stays
    hidden, has exactly one inward edge (weight 0.0, from a constant), and its
    outputs match the original tick for tick.
  - `an_aggregate_zero_inward_hidden_behind_a_back_edge_is_refused_not_rewritten`
    uses MAXIMUM: `cleanup_creature` returns `CleanupError::Invalid` with reason
    `NO_INWARD_CONNECTIONS` and a message naming `h-z`.
  - `a_zero_inward_hidden_listed_before_its_reader_still_folds` is the allowed
    control.
- `neat-core/tests/compact_creature.rs`:
  - `fold_constants_then_cleanup_keeps_a_back_edge_hidden_output` uses the
    comment's fixture through `fold_constants` then `cleanup_creature`: output
    1.1 on a fresh network, and a match over three stateful records.
  - `a_constant_fed_hidden_read_through_a_back_edge_keeps_the_original_output`
    runs the same fixture through `compact_creature` Safe. It is green on base,
    as noted above, and pins that Safe now returns `Ok` with the original
    outputs and no `NO_INWARD_CONNECTIONS` error.

Red before the fix: against the base production files, the first two fold tests
failed with `folded stateful: 0.75 != 0.25`. The back-edge cleanup test, the
aggregate test and the fold-then-cleanup test also failed. The controls passed
both before and after the fix.

No existing test was edited. The only removed test line is the merged
`use neat_core::{…}` list in `compact_creature.rs`, which now also imports
`fold_constants`.

Run on the final code commit: `./quality.sh < /dev/null` exited 0 ("All quality
checks passed!"). Targeted runs also passed: `prune_cleanup` (51),
`compact_creature` (29), `compact_constant_fold` (14), `prune_splice`,
`prune_neuron`, `prune_synapse`, `compact_if_collapse` and the lib tests.

Docs updated: the cleanup rule table, the mermaid node and the aggregate
paragraph in `README.md`, and the `fold_constants` paragraphs in `README.md` and
`docs/research/compaction-native-api.md`.

Not done: `cargo check --target wasm32-unknown-unknown`, because the change has
no wasm-specific code; `scripts/check-downstream-consumers.sh`, because no
public signature changed. No spec or standards reviewer ran, because the issue
has no acceptance-criteria list. Remaining risk: a recurrent creature with an
aggregate zero-inward hidden neuron read through a back edge now gets a
validation error from cleanup instead of a silently different creature.
