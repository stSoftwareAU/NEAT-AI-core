# PR summary — Issue #995: core half released; trainer cut-overs still outstanding

## Summary

This PR changes no code. It records where #995 stands, for the resumed run.

- Steps 1 and 2 are done. #1007 (merge `9cfc5e3`) added `propagate_layout`,
  `backprop_signal` and `float_format` to neat-core. Release `v0.45.2` was cut
  from that commit (`gh api …/compare/v0.45.2...9cfc5e3` reports `identical`).
  Every later tag contains it too, up to `v0.46.2`.
- Step 3 is not done. NEAT-AI-Backpropagation still pins neat-core `v0.44.0`.
  NEAT-AI-Lamarck now pins `v0.46.0`, which already carries the core API, so
  only its deletions and imports remain. Both still define all six names on
  `Develop` (read through `gh api …/contents` on 2026-12-16).
- The remaining step is in those two repositories. This repository's manifests
  do not declare them, so no run here can push there. Part of #995

## Spec

### Intent and Rationale

- The summary from #1007 described the core change and was correct then. A
  resumed run that leaves it in place would keep its "release this PR cuts"
  wording, but that release now exists. This summary names the actual tag the
  cut-over should pin.

### Essential Design Decisions

- I made no code change in core. The reviewers' optional notes on the merged
  code are listed under Standards Review: none affects correctness, and the
  trainers' outputs are what criterion 2 pins. They are filed as #1011.
- I did not file cut-over issues in either trainer repository. This run's `gh`
  writes reach only NEAT-AI-core, and an issue this run filed itself would not
  count as a dependency anyway.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@4ec9ab1f5dcb — since
  2026-12-15T23:10:39Z (issue opened). The worker's check was unverified,
  because every file the issue names lives in another repository.
  Classification: **partially superseded** by this issue's own #1007 / `9cfc5e3`
  (steps 1–2). Nothing on `Develop` contradicts the issue, and there is no
  `INTENT.md`.
- Neither trainer repository has an open issue or PR for the cut-over. I
  checked their open issues for core, layout and `format_g` titles, and searched
  issues and PRs for `995`. The operator step is to file one in each with the
  worker's `route-issue` command, citing #995 and the runbook below.
- The `spec-reviewer` and `standards-reviewer` agents failed with HTTP 429
  ("You've reached your Fable limit"). Both reviews were run by read-only
  general-purpose agents with the same brief.

## Evidence

This is a library repository, and this PR has no UI files and no code.

- The release check printed `v0.45.0 ahead`, `v0.45.1 ahead`,
  `v0.45.2 identical` and `v0.46.0 behind` against `9cfc5e3`.
- I fetched both trainers' files from `Develop` and grepped them:
  - `backpropagation/src/propagate_layout.rs` and
    `lamarck/src/propagate_layout.rs` define `PropagateLayout`, `select_sparse`,
    `learn_one` and `split_numbers`.
  - `backpropagation/src/tags.rs` and `lamarck/src/tags.rs` define `format_g`
    and `trim_trailing_zeros_and_dot`.

**Cut-over runbook (step 3), per trainer.** #1007 ran a scratch trial of these
steps against its branch, and pushed nothing.

1. Move the neat-core pin with `scripts/family-pins.sh`. It must reach at least
   `v0.45.2`, and the latest is `v0.46.2`. Lamarck's `v0.46.0` pin already
   qualifies.
2. In `backprop.rs`, delete `LearningRateStrategy`, `BackpropConfig`,
   `BiasSignal`, `WeightSignal` and `LearningSignal`. Re-export them with
   `pub use neat_core::{…}` so `crate::backprop::X` paths still resolve.
3. In `propagate_layout.rs`, delete the layout types, `from_creature`,
   `select_sparse` and Lamarck's `build_neuron_inputs`. Then:
   - Call
     `neat_core::select_sparse(creature, &layout, config, |i| rng.random_range(0..=i))`.
   - Call `layout.synapse_inputs()` once before the record loop.
   - Per record, call `layout.neuron_inputs(&sparse, network)`, then
     `layout.propagate(&neurons, &synapses, &expected, config)`.
4. In `tags.rs`, delete `format_g`, `trim_trailing_zeros_and_dot` and
   `trim_g_scientific`, and add `use neat_core::format_g;`.
5. Delete the tests and helpers core now pins: `learn_one`, `split_numbers`,
   `assert_debug_close`, the aggregate blame tests and the golden test. In core
   these are private test helpers, so delete them rather than import them.
6. Run `./quality.sh`. Each trainer's `calculate_learning_rate`, apply policy
   and acceptance rules stay where they are.

```mermaid
flowchart LR
    C["neat-core v0.45.2+<br/>propagate_layout · backprop_signal · float_format"]
    BP["NEAT-AI-Backpropagation<br/>pin v0.44.0, copies present"] -. "step 3: pin + delete + import" .-> C
    LM["NEAT-AI-Lamarck<br/>pin v0.46.0, copies present"] -. "step 3: delete + import" .-> C
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Neither `backpropagation/src` nor `lamarck/src` defines
  `PropagateLayout`, `select_sparse`, `learn_one`, `split_numbers`, `format_g`
  or `trim_trailing_zeros_and_dot`. — reviewer: missing — reason: external:
  both trainers still define all six names on `Develop`. Deleting them belongs
  in NEAT-AI-Backpropagation and NEAT-AI-Lamarck, which this repository's
  manifests do not declare. An operator files a cut-over issue in each with
  `route-issue`, and that run applies the runbook above against `v0.45.2` or
  later.
- **partial** — Training outputs on each repo's existing fixtures are unchanged
  (same weights, same tags). — evidence: the core port in `9cfc5e3` and its
  golden test
  `neat-core/src/propagate_layout.rs::aggregates_train_exactly_as_they_did_when_linearised_in_the_trainers`.
  The reviewer found the formatting helpers and config defaults identical to
  both copies. — reviewer: partial — reason: external: this is shown only in
  each trainer's own fixtures, once its cut-over lands.
- **partial** — `./quality.sh` passes in all three repos. — evidence:
  `./quality.sh < /dev/null` exited 0 on this head — reviewer: missing —
  reason: external: the two trainers' gates run in their cut-over PRs. I
  departed from `missing` because core's gate, one of the three, passes here.
- **unrequested** — The width check in `PropagateLayout::from_creature` (merged
  in `9cfc5e3`) — reviewer: unrequested — reason: AGENTS.md's width rule
  requires it for any new walk over the declared width. Both trainers parse
  through `parse_creature_json`, which already applies the rule.
- **unrequested** — `select_sparse` takes a `pick` closure and panics on an
  out-of-range pick (merged in `9cfc5e3`) — reviewer: unrequested — reason:
  core has no `rand` dependency, and the trainers are on different `rand`
  majors. A caller passing `|i| rng.random_range(0..=i)` keeps its draws.
- **unrequested** — `PropagateLayout::neuron_inputs`, `synapse_inputs` and
  `propagate` (merged in `9cfc5e3`) — reviewer: unrequested — reason: they are
  the per-record steps both trainers wrote inline, and they are needed to share
  the proposal/accumulate functions.
- **unrequested** — The AGENTS.md layout, ownership-fence and width-rule entries
  (merged in `9cfc5e3`) — reviewer: unrequested — reason: the docs owed by the
  three new modules.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`, so the reviewer used `AGENTS.md`
and `RELEASING.md` to review the merged core change (`9cfc5e3`). This PR's own
diff is this file only.

- **clean** — The reviewer found no violations. It checked:
  - Versioning: a patch bump for additive API, with both lockfiles re-locked.
  - The three-phase API rule.
  - The ownership fence.
  - The width rule: both width tests fail without the call.
  - Review-enforced rules: test names describe behaviour, tests assert
    outcomes, and expected values are derived by hand.
  - Oracle independence: the golden comes from the pre-#929 trainer.
  - The stated tolerance and the synthetic test of the `assert_debug_close`
    oracle.
  - No `unsafe` added, `float_roundtrip` kept, and no existing test's expected
    value changed.

  The reviewer also made optional notes, none affecting correctness:
  - No allocation test pins that the width check in `from_creature` runs first.
  - `format!("input-{i}")` is written out where `creature::input_wire_uuid`
    exists.
  - `output_count as u32` narrows the type without a check.
  - A `merge` doc line says it "stops at the shorter side", but the code returns
    `Err`.
  - `let _ = i;` does nothing.
  - `reverse_topo_order` does not check `forward_only`.

## Test Plan

- No test was added or modified. The diff is this summary only.
- `./quality.sh < /dev/null` exited 0 on this head ("All quality checks passed!").
