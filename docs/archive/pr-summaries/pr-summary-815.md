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
- So that `compact_creature` Safe settles on such a creature, `fold_constants`
  and `prune_zero_weight_synapses` keep the last inbound edge of a neuron read
  through a back edge, the way they already do for an output.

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
- That zero-weight edge must survive the rest of the safe pass. Otherwise
  `fold_constants` would fold the new support edge (a forward edge into a
  constant-valued hidden) and `prune_zero_weight_synapses` would drop it, so
  every safe pass would report `Changed` on an identical creature and drop the
  memetic record. Both passes therefore keep the last inbound edge of a neuron
  read late, as they do for an output.

### Essential Design Decisions

- A neuron read late with no inward edge gets one zero-weight untyped edge from
  a support constant. It reuses the first constant if one exists, otherwise it
  mints one through the new `any_support_constant`, which `restore_if_role` now
  shares. The pre-activation is `bias + 1 · 0 = bias`, so the activation does
  not change. The neuron is not listed on `folded_neurons`. This is exact for
  the scalar squashes and for the aggregates: MINIMUM, MAXIMUM and HYPOT compute
  `bias` from the term `1 · 0` as they do from no terms, and MEAN computes
  `0 / 1 + bias`.
- HYPOTv2 keeps its bias inside the per-synapse square, so one term would give
  `|bias|` where no terms give 0. But a HYPOTv2 neuron with no inward edge is 0
  on every record, and 0 read a tick late is still 0, so it takes the ordinary
  fold (the neuron becomes a constant and its outward weights scale by 0). The
  rule is stated by value: a read-late zero-inward neuron whose
  `zero_inward_activation` is 0 folds as before, one whose value is non-zero
  takes the zero-weight edge.
- A zero-inward IF never reaches that position. `cleanup_creature_with` runs
  `repair_if_neurons` before `fold_zero_inward_hidden` in every pass, and both
  `IfRepair` policies turn a zero-inward IF into IDENTITY, which is then fed or
  folded like any IDENTITY. The code keeps an IF arm there that leaves the
  neuron untouched, as a defensive guard only.
- The back-edge question ("does `uuid` have an outward edge that is not a
  forward edge?") has one home, `is_read_late` in `compact_constant_fold.rs`,
  used by the fold, the zero-weight prune and cleanup.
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
    P -- "no, source has no inward edge" --> S{"empty-input value non-zero?"}
    S -- yes --> Z["stays hidden + zero-weight<br/>support-constant edge"]
    S -- "no (0, e.g. HYPOTv2)" --> O["ordinary fold: 0 a tick late is 0"]
    S -- "IF" --> R["cleanup's IF repair already flattened it to IDENTITY,<br/>so it is fed or folded like any IDENTITY"]
    Z --> K2["fold_constants and the zero-weight prune<br/>keep a neuron read late's last inbound"]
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
  - `an_aggregate_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs`
    sweeps MINIMUM, MAXIMUM, MEAN and HYPOT: `h-z` gets one zero-weight inward
    edge, and the outputs match the original over three stateful records.
  - `a_hypotenuse_v2_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs`:
    `h-z` is folded and the outputs equal the inputs `[0.75, -1.5, 2.0]` on
    every stateful record, as in the original.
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
  - `a_back_edge_hidden_keeps_its_last_inbound_edge_through_the_fold`: the fold
    keeps `const-a -> hidden-h` (weight 1.0).
  - `safe_compaction_of_a_back_edge_hidden_settles_in_one_pass`: a second Safe
    pass over the result is `NoOp` and returns an equal creature.
  - `a_zero_weight_inbound_of_a_back_edge_hidden_is_kept_by_the_prune`: the
    prune removes nothing from a creature whose back-edge hidden has only a
    zero-weight inbound.

Red before the fix: against the base production files, the first two fold tests
failed with `folded stateful: 0.75 != 0.25`. The back-edge cleanup test, the
aggregate test and the fold-then-cleanup test also failed. The controls passed
both before and after the fix. Mutation evidence for the review round: dropping
the read-late term from the fold's keep-last rule fails
`a_back_edge_hidden_keeps_its_last_inbound_edge_through_the_fold` and
`safe_compaction_of_a_back_edge_hidden_settles_in_one_pass`; dropping it from
the zero-weight prune fails
`a_zero_weight_inbound_of_a_back_edge_hidden_is_kept_by_the_prune`; adding
MAXIMUM to cleanup's refusal list fails
`an_aggregate_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs`; making
cleanup feed a zero-inward HYPOTv2 neuron with the zero-weight edge instead of
folding it fails
`a_hypotenuse_v2_zero_inward_hidden_behind_a_back_edge_keeps_its_outputs`. Each
mutation was reverted.

No existing test was edited. The only removed test line is the merged
`use neat_core::{…}` list in `compact_creature.rs`, which now also imports
`fold_constants` beside the base's `merge_redundant_constants`. The branch's own earlier MAXIMUM and HYPOTv2 refusal tests were replaced by
the output-preservation tests above, because both are kept exact rather than
refused.

Run on the working tree after merging the latest `Develop` (version 0.25.1): `cargo fmt --all` and `cargo clippy --workspace --all-targets -- -D warnings` are clean, and `./scripts/lockfile-freshness.sh --check` passes. Targeted runs of `prune_cleanup` (52), `compact_creature` (38), `compact_constant_fold` (14) and `compact_zero_weight` (10) passed, as did the full `cargo test --workspace` (1512 tests).

Docs updated: the cleanup rule table, the mermaid node and the aggregate
paragraph in `README.md`, and the `fold_constants` paragraphs in `README.md` and
`docs/research/compaction-native-api.md`.

Not done: `cargo check --target wasm32-unknown-unknown`, because the change has
no wasm-specific code; `scripts/check-downstream-consumers.sh`, because no
public signature changed. No spec or standards reviewer ran, because the issue
has no acceptance-criteria list. Remaining risk: none known for a zero-inward IF read through a back edge,
because cleanup's own IF repair flattens it to IDENTITY before the fold. Filed separately and out of scope: #822 (cleanup's IF
static-condition rewrite reads a condition source through a back edge as fixed).
