# PR summary — Issue #995: shared propagate layout, learning signals and `%g` formatting in neat-core

## Summary

NEAT-AI-Backpropagation and NEAT-AI-Lamarck each carry a copy of the backprop
layout, the learning signals and the score-tag formatter. This PR adds one copy
to neat-core, beside `topological_backprop.rs`, so both trainers can delete
theirs and import it. The change is additive: no existing public item changes.

- `neat-core/src/propagate_layout.rs`: `PropagateLayout` (`from_creature`,
  `neuron_inputs`, `synapse_inputs`, `propagate`), `NeuronTemplate`,
  `SynapseTemplate`, `SparseSelection` and `select_sparse`.
- `neat-core/src/backprop_signal.rs`: `BackpropConfig` (with `Default`),
  `LearningRateStrategy`, `BiasSignal`, `WeightSignal` and `LearningSignal`
  (`accumulate_*`, `merge`, `propose`, `accumulate_propagate_output`).
- `neat-core/src/float_format.rs`: `format_g` and `trim_trailing_zeros_and_dot`.
- All three are re-exported from the crate root, and AGENTS.md lists them in the
  ownership fence, the repository layout and the width-check section.

The cut-over in the two trainers happens in their own repositories, which this
run cannot push to (see Acceptance Criteria). Part of #995

## Spec

### Intent and Rationale

- The bodies are ported verbatim (same arithmetic, same order), so a trainer
  that imports them trains to the same weights and tags.
- The per-record steps both trainers wrote inline (build the neuron inputs,
  build the synapse inputs, call the propagate loop) are now methods on
  `PropagateLayout`. That lets the record loops in both trainers shrink to
  calls, and gives core's tests a one-record `learn_one` with no training
  directory.

### Essential Design Decisions

- `select_sparse` takes `pick: impl FnMut(usize) -> usize` instead of
  `&mut impl Rng`. Core has no `rand` dependency, and the trainers are on
  different majors (Backpropagation `rand` 0.9, Lamarck 0.10). A caller passing
  `|i| rng.random_range(0..=i)` gets the same draws in the same order. A `pick`
  that returns more than `i` panics with both values rather than indexing past
  the pool.
- `calculate_learning_rate` and its constants were **not** moved, although they
  sit in the same `backprop.rs`. The two copies differ: Backpropagation's is
  newer (cosine warm restarts, NEAT-AI #4241), while Lamarck's is the older
  schedule. Moving the newer one would change Lamarck's training outputs, which
  criterion 2 forbids. The issue also leaves "Lamarck's acceptance rules" and
  each crate's policy in place, and the schedule is policy. The apply functions
  (`apply_learnings*`, `count_apply_deltas`) stay for the same reason.
- Where the two copies differed, the newer side was kept. The `merge` methods
  (Lamarck issue #107) are only in Lamarck and are additive, so core has them.
  The `MIXED_AGGREGATES` golden fixture is Lamarck's version (weights 0.6 /
  −0.8); Backpropagation's has 0.3 / −0.4 and a matching golden, and was not
  ported in this PR. Issue #1013 later added it, copied verbatim from
  Backpropagation `Develop` @ `39ff513`, as `MIXED_AGGREGATES_IDENTITY_ME` with
  `MIXED_AGGREGATES_IDENTITY_ME_SIGNAL` and the test
  `aggregates_train_exactly_as_backpropagation_recorded`, so core now pins both
  trainers' goldens. `neuron_inputs` keeps both copies' `#[inline(always)]`.
- `from_creature` now calls `validate_creature_width` before it walks the
  declared `input` width, as AGENTS.md's single width rule (Issue #550 / #622)
  requires of any new width walk. Both trainers read their creature through
  `parse_creature_json`, which already applies that rule, so their outputs do
  not change.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@5ebe5f115c0b — since
  2026-12-15T23:10:39Z (issue opened). The worker's check was unverified,
  because the issue names files in other repositories. I ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-15T23:10:39Z&path=<file>"`
  for `neat-core/src/topological_backprop.rs` and `INTENT.md`. Only `5ebe5f1`
  (#1006, squash maths moved to `neat-compact-f32`) touched the first, and it
  does not overlap this issue. There is no `INTENT.md`. Classification:
  **actionable**.
- This repository's manifests do not declare NEAT-AI-Backpropagation or
  NEAT-AI-Lamarck (they depend on core, not the other way round), so this run
  cannot push to them or declare a cross-repo PR. No open issue in either
  repository tracks the cut-over. The operator step is to file one in each, with
  the worker's `route-issue` command, citing this issue and the runbook under
  Evidence.
- The defined `spec-reviewer` and `standards-reviewer` agents failed with HTTP
  429 ("You've reached your Fable limit"). Both reviews were run by read-only
  general-purpose agents with the same brief and inputs.

## Evidence

This is a library change with no UI files.

**Cut-over trial (runbook).** I ran this in scratch clones of each trainer's
`Develop`, with neat-core pointed at this branch, and pushed nothing:

1. Point neat-core at the release this PR produces with
   `scripts/family-pins.sh`. In the trial it was a local override: Lamarck
   needed `[patch]` entries for both `neat-core` and `neat-compact-f32`, and
   Backpropagation's tag pin had to be replaced with a `path`.
2. In `backprop.rs`, delete `LearningRateStrategy`, `BackpropConfig`,
   `BiasSignal`, `WeightSignal` and `LearningSignal`. Add
   `pub use neat_core::{BackpropConfig, BiasSignal, LearningRateStrategy, LearningSignal, WeightSignal};`
   so `crate::backprop::X` paths still resolve.
3. In `propagate_layout.rs`, delete the layout types, `from_creature`,
   `select_sparse` and Lamarck's `build_neuron_inputs`. Then:
   - Call
     `neat_core::select_sparse(creature, &layout, config, |i| rng.random_range(0..=i))`.
   - Use `layout.synapse_inputs()` once before the record loop.
   - Per record, use `layout.neuron_inputs(&sparse, network)`, then
     `layout.propagate(&neurons, &synapses, &expected, config)`. Each crate
     keeps its own error wording. Backpropagation still feeds its trace stats
     from the returned neurons and output.
4. In `tags.rs`, delete `format_g`, `trim_trailing_zeros_and_dot` and
   `trim_g_scientific`, and add `use neat_core::format_g;`.
5. Delete the tests and helpers now pinned in core (`learn_one`,
   `split_numbers`, `assert_debug_close`, the aggregate blame tests and the
   golden test). Backpropagation's own `MIXED_AGGREGATES` golden (0.3 / −0.4)
   and its `MIXED_AGGREGATES_SIGNAL` go too: core pins them as
   `MIXED_AGGREGATES_IDENTITY_ME` (Issue #1013).

Results against this head:

- After the trial, a grep of both `src` trees finds none of the six names.
- **NEAT-AI-Backpropagation:** baseline (`v0.44.0` pin) 459 tests passed across
  23 binaries. After the cut-over, 450 passed and 0 failed. The difference is
  the 9 unit tests that moved to core. Every other binary's count is unchanged.
  Clippy `-D warnings` is clean.
- **NEAT-AI-Lamarck:** 1 077 passed and 1 failed, and every integration binary's
  count matched the baseline. 16 unit tests moved to core. The one failure is
  `weight_bench::provenance::tests::real_lock_pins_neat_core_to_its_git_source`.
  It asserts that `Cargo.lock` sources neat-core from the git URL, which a local
  `[patch]` path cannot satisfy, so it passes once the pin is a released tag.
  Clippy `-D warnings` is clean.

```mermaid
flowchart LR
    subgraph core["neat-core"]
        PL["propagate_layout<br/>PropagateLayout, select_sparse"]
        BS["backprop_signal<br/>BackpropConfig, LearningSignal"]
        FF["float_format<br/>format_g"]
        TB["topological_backprop<br/>propagate_topological_loop_with_roles"]
        PL --> TB
        PL --> BS
    end
    BP["NEAT-AI-Backpropagation<br/>record loop, LR schedule, apply"] -. "cut-over: pin + import" .-> PL
    LM["NEAT-AI-Lamarck<br/>scan, LR schedule, acceptance"] -. "cut-over: pin + import" .-> PL
    BP -.-> FF
    LM -.-> FF
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Neither `backpropagation/src` nor `lamarck/src` defines
  `PropagateLayout`, `select_sparse`, `learn_one`, `split_numbers`, `format_g`
  or `trim_trailing_zeros_and_dot`. — reviewer: missing — reason: external: the
  deletions belong to NEAT-AI-Backpropagation and NEAT-AI-Lamarck, which this
  repository's manifests do not declare, so no run here can push to them. An
  operator files a cut-over issue in each with `route-issue`. That run moves the
  pin with `scripts/family-pins.sh` to the release this PR cuts, then applies
  the runbook under Evidence. The trial showed a grep for the six names comes
  back empty afterwards.
- **partial** — Training outputs on each repo's existing fixtures are unchanged
  (same weights, same tags). — evidence: verbatim port, plus the scratch
  cut-over of both trainers against this head (Backpropagation 450/450, Lamarck
  1 077 passed and 1 failing only on the lockfile-source check under the trial
  override), plus the core golden test
  `neat-core/src/propagate_layout.rs::aggregates_train_exactly_as_they_did_when_linearised_in_the_trainers`
  — reviewer: partial — reason: external: the evidence is only a scratch trial
  until each trainer lands its cut-over against the released core.
- **partial** — `./quality.sh` passes in all three repos. — evidence:
  `./quality.sh < /dev/null` exited 0 on this head — reviewer: partial — reason:
  external: the two trainers' gates run with their own cut-over PRs.
- **unrequested** — `PropagateLayout::neuron_inputs`, `synapse_inputs` and
  `propagate` — reviewer: unrequested — reason: these are the per-record steps
  both trainers wrote inline (Lamarck's private `build_neuron_inputs` and
  `LearningScan::observe`, Backpropagation's loop body). The issue's "shared
  proposal/accumulate functions" cannot be shared without them.
- **unrequested** — `select_sparse` takes an index picker and panics on an
  out-of-range pick — reviewer: unrequested — reason: core has no `rand`
  dependency, and the trainers use different `rand` majors; the panic turns a
  wrong caller into a named failure.
- **unrequested** — the width check in `PropagateLayout::from_creature` and its
  three tests — reviewer: unrequested — reason: AGENTS.md's width rule requires
  it of any new walk over the declared width. The Standards review flagged its
  absence.
- **unrequested** — new tests beyond the ported ones: the `select_sparse`
  shuffle tests, the extra `format_g` cases, and the learning-rate and decay
  `propose` tests — reviewer: unrequested — reason: these pin the new picker
  contract and replace oracles the Standards review rejected.
- **unrequested** — the `AGENTS.md` ownership-fence, layout and width-section
  entries — reviewer: unrequested — reason: the docs owed by the three new
  modules.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer used `AGENTS.md`
and `RELEASING.md`.

- **violation** — Oracle rule 1: `bias_propose_uses_neat_core_calculate_bias` /
  `weight_propose_uses_neat_core_calculate_weight` computed the expected value
  through the code under test — evidence: `neat-core/src/backprop_signal.rs:320`
  — reason: fixed in this diff. Replaced by the 8 behaviour `propose` tests from
  Backpropagation, plus two hand-derived tests whose learning rate differs from
  the config's and whose decay fields are non-zero. Making `propose` read
  `config.learning_rate` turned two tests red.
- **violation** — Oracle rule 3: a vacuous `assert_ne!` in
  `accumulated_signal_moves_the_output_bias` — evidence:
  `neat-core/src/propagate_layout.rs:729` — reason: fixed in this diff; it now
  asserts the derived 0.005.
- **violation** — Oracle rule 3: `> 0.0` winning-branch counts in the blame
  tests — evidence: `neat-core/src/propagate_layout.rs:695` — reason: fixed in
  this diff; they now assert exactly 1.0 for one record.
- **violation** — `learning_signal_does_not_mutate_creature_on_accumulate`
  tested only counts, under a misleading name — evidence:
  `neat-core/src/backprop_signal.rs:371` — reason: fixed in this diff, as
  `accumulate_propagate_output_maps_every_field_onto_export_indices`. It now
  uses distinct values per field and a skipped input index.
- **violation** — The merge fixtures left the negative `WeightSignal` fields at
  zero — evidence: `neat-core/src/backprop_signal.rs:190` — reason: fixed in
  this diff; every field is non-zero on both sides and asserted.
- **violation** — `from_creature` walked the declared input width without the
  `MAX_NODE_COUNT` check (Issue #550 / #622) — evidence:
  `neat-core/src/propagate_layout.rs:95` — reason: fixed in this diff. Deleting
  the call turns both refusal tests red.
- **clean** — Checked and found compliant: the `select_sparse` scripted-shuffle
  tests with hand-traced derivations; the `float_format` literals; the golden
  fixture as an independent pre-#929 reference with a tested oracle (rule 5);
  the ownership fence (no record loop, journal or `train_dir` items added); and
  additive public API under RELEASING.md.
  - Optional, not fixed: `format_g` takes the exponent before rounding, so
    `format_g(999999.7, 6)` gives `1000000` where C gives `1e+06`. Both trainer
    copies behave this way, and criterion 2 needs the tags unchanged.

## Test Plan

All 39 tests below are new in this diff, and no existing test was edited.
`cargo test -p neat-core --lib -- propagate_layout backprop_signal float_format`
passed 39 of 39 on the head.

- **`neat-core/src/propagate_layout.rs`**
  - Ported from both trainers:
    - the minimum, maximum, IF-positive, IF-negative and nested-aggregate blame
      tests;
    - `hidden_neuron_receives_propagated_blame`;
    - `sparse_ratio_one_selects_all_eligible`;
    - `assert_debug_close_tells_rounding_from_a_real_change`;
    - `aggregates_train_exactly_as_they_did_when_linearised_in_the_trainers`;
    - `accumulated_signal_moves_the_output_bias`.
  - New:
    - `select_sparse_asks_for_each_shuffle_index_and_uses_the_answers`;
    - `select_sparse_honours_a_different_scripted_shuffle`;
    - `select_sparse_refuses_an_index_beyond_the_shuffle_position`;
    - `an_input_width_past_the_ceiling_is_refused_before_it_is_walked`;
    - `a_zero_input_width_is_refused`;
    - `a_legal_width_is_accepted`.
- **`neat-core/src/backprop_signal.rs`**
  - The 8 `bias_propose_*` / `weight_propose_*` behaviour tests from
    Backpropagation.
  - `bias_propose_uses_its_learning_rate_argument_and_the_bias_decay_fields` and
    `weight_propose_uses_its_learning_rate_argument_and_the_weight_decay_fields`,
    with hand-derived literals.
  - `accumulate_propagate_output_maps_every_field_onto_export_indices`.
  - Lamarck's three `merging_*` tests, and the new
    `merging_bias_signals_sums_totals_and_ors_no_change` and
    `merging_weight_signals_sums_every_field`.
- **`neat-core/src/float_format.rs`**
  - `format_g_matches_awk_style_sigfigs` from both trainers.
  - Six new literal cases: non-finite, zero, negative, scientific, precision
    clamp, and trim with and without a point.
- `./quality.sh < /dev/null` exited 0 on the head (`000a5df`). That includes
  `RUSTDOCFLAGS="-D warnings" cargo doc`.

## Not checked

- `cargo check -p neat-core --target wasm32-unknown-unknown` was not run because
  the target is not installed in this container. The new modules have no
  `cfg(target_family = "wasm")` code.
- No benchmark was run. `neuron_inputs` keeps its `#[inline(always)]`, but it is
  now called across a crate boundary, and its cost there was not measured.
- The downstream gate was not run locally. CI's `downstream-consumers` job
  compiles all seven registered consumers, and the change is additive.
