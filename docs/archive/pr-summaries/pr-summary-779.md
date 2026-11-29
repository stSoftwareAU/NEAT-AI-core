## Summary

Adds one canonical native entry point,
`compact_creature(creature, &CompactOptions)` in
`neat-core/src/compact_creature.rs`. It composes the compaction primitives #777
and #778 ported, in the frozen TypeScript `buildSafeCompact` order, and returns
a structured report. The same call is exposed as a JSON ABI
(`compact_creature_json`) and as the WASM export `compact_creature`. No new
rewrite rule is added, and no existing API changes, so the change is additive.
Several parts of the issue remain (see Acceptance Criteria). Part of #779.

## Spec

### Intent and Rationale

- Gives NEAT-AI, Ockham and the scorer one native call for compaction, instead
  of each chaining the primitives itself.
- It composes existing primitives only. Four TypeScript safe steps are not in
  core, and writing them here would duplicate rules that need their own TS
  parity proof. The gap is pinned by a test, not filled.

### Essential Design Decisions

- Modes: `Safe` (exact rules),
  `Aggressive { weight_threshold, frozen_synapses }` (`aggressive_prune` plus
  cleanup over the safe result) and `PostPrune` (`cleanup_creature` alone). As
  in the frozen `compactCreatureVariants`, `Aggressive` is `NoOp` when the safe
  pass changed nothing.
- Only one COMPLEMENT bypass runs per call, matching TS ("One safe bypass per
  compaction call"). Calling `compact_creature` again can therefore still
  compact a creature with two COMPLEMENT neurons.
- When the result is `Changed` in `Safe` or `Aggressive`, the memetic record is
  dropped (TS `delete memetic`), and `forward_only` is kept if the input had it.
  A `NoOp` returns the input unchanged. A cleanup result that only reorders the
  lists is not counted as a change.
- Frozen synapses are named by `SynapseKey` (from, to, role) and matched against
  the safe result, because `CreatureExport` has no `frozen` field. Tags stay
  with the caller; the report carries `old_neurons` for the TS `old-neurons`
  tag.

### Undiscoverable Facts

- Pipeline order and the one-bypass rule were read from the frozen NEAT-AI
  `src/compact/CompactCreature.ts` at
  `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`.
- `fold_constants` evaluates squashes at f32 and TS at f64. On
  `constant_transitive_fold` the bias differs by about 2.0e-8, so structural
  parity uses 1e-6, the tolerance `neat-core/tests/compact_constant_fold.rs`
  already applies.

## Evidence

```mermaid
flowchart LR
    R["compact_creature(creature, options)"] --> V{"width valid,<br/>threshold not NaN?"}
    V -- no --> E["Err(CompactError)"]
    V -- yes --> S["bypass_complement (once) → fold_constants →<br/>merge_parallel_bridges → simplify_large_weights →<br/>prune_zero_weight_synapses → cleanup_creature"]
    S --> M{"mode"}
    M -- Safe --> O["CompactReport: outcome, steps,<br/>old_neurons, provenance"]
    M -- "Aggressive (safe changed)" --> A["aggressive_prune → cleanup_creature"] --> O
    P["PostPrune"] --> C["cleanup_creature"] --> O
    J["compact_creature_json / WASM compact_creature"] --> R
```

Backend library change only, with no UI. Evidence is the tests below, which
replay the 25 frozen TS captures in
`neat-core/tests/golden/compact_legacy.json`. On every capture the probe outputs
match the TS-recorded outputs. On 17 captures the structure also matches the TS
candidate. The other 8 are tabled against the unported TS rule responsible for
the difference:

| Captures                                                                                                               | Unported TS rule       |
| ---------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| `if_positive`, `if_negative`, `if_zero`                                                                                | constant `IF` collapse |
| `if_varying`, `constant_fold_partial_if`, `constant_merge_forest`, `constant_merge_if_roles`, `constant_merge_surplus` | constant merge         |

## Acceptance Criteria

- **missing** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — reason: the trace-dependent
  `compactUnused` contract is not a `compact_creature` mode, because it needs
  caller-side statistics, visit order and draws. It stays on
  `choose_unused_neuron` and `remove_neuron`. The safe mode also lacks the
  IDENTITY chain fold, constant `IF` collapse, constant merge, backward-synapse
  removal and the role-typed `IF` exactness probe, so it does not yet match TS
  on 8 of the 25 captures.
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reason: the adapters belong in NEAT-AI and NEAT-AI-Ockham, and this
  run can only write to NEAT-AI-core. No consumer calls `compact_creature` yet.
- **missing** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — reason: the TS captures run natively only. The WASM
  path was not built because the `wasm32-unknown-unknown` target is not
  installed here. No Ockham fixtures were run.
- **missing** — scorer original-vs-candidate non-regression — reason: not
  measured. That needs the frozen scorer checkout that
  `scripts/benchmark_compaction_scorer.py` drives, and it was not run.
- **missing** — deadlines and large-creature performance — reason: there is no
  deadline in any ported rule (deadlines stay with the caller), and no
  large-creature benchmark was added. The largest capture has 37 neurons.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reason: the version bump and release are made by the PR
  pipeline and `release.yml` on merge. The published bundle has not been checked
  for the `compact_creature` export.

## Test Plan

- Added `neat-core/tests/compact_creature.rs`, with 18 tests:
  - Golden replay: `every_capture_answers_the_probes_the_typescript_recorded`
    checks behaviour against the TS-recorded outputs.
    `structure_matches_typescript_except_for_the_unported_rules` fails if the
    set of mismatched captures differs from `NOT_PORTED` in either direction.
    `every_not_ported_entry_is_explained_by_an_unported_rule` checks each table
    entry names an unported rule.
  - Determinism and idempotence:
    `a_second_safe_pass_over_a_changed_result_is_a_no_op` and
    `two_calls_on_the_same_input_give_identical_reports`.
  - Report contents: `a_changed_result_drops_the_memetic_record`,
    `a_no_op_returns_the_input_with_its_memetic_record_intact`,
    `old_neurons_counts_the_hidden_neurons_of_the_input`,
    `the_complement_step_removes_the_neuron_typescript_removed`,
    `a_no_op_records_no_steps`,
    `provenance_names_this_crate_and_the_frozen_typescript_revision` and
    `each_rule_has_its_camel_case_wire_name`.
  - Aggressive mode: `aggressive_is_a_no_op_when_the_safe_pass_is_a_no_op`,
    `aggressive_removes_the_tiny_edge_that_safe_keeps`,
    `a_frozen_synapse_key_keeps_the_tiny_edge` and
    `a_nan_threshold_is_refused_and_a_finite_one_succeeds`.
  - Refusals and cleanup:
    `a_zero_input_width_is_refused_and_restoring_it_succeeds` (each refusal is
    paired with an allowed control) and
    `post_prune_only_cleans_up_what_the_zero_weight_pass_stranded`, which checks
    literal expected values.
- Added `neat-core/tests/compact_creature_json.rs`, with 13 tests: changed and
  no-op answers, every mode name, the default mode, malformed JSON, unknown
  keys, modes and roles, aggressive-only fields sent with other modes,
  `INVALID_CREATURE`, the oversized-creature refusal, and response equality with
  the native call. `INVALID_THRESHOLD` cannot be reached over JSON, because JSON
  has no `NaN`.
- TDD: both files failed to compile before the module existed. The parity table
  and `aggressive_is_a_no_op_when_the_safe_pass_is_a_no_op` were red before
  their fixes: the table at first, and the aggressive test because of a cleanup
  reorder.
- No existing test was edited. The only production change outside the new
  modules is `prune_json::parse_role`, which became `pub(crate)` so the JSON
  layer reuses it rather than copying it.
- `./quality.sh < /dev/null` passed (exit 0) on `468919c`, the last commit
  before this line was written, which holds the code, docs and the worker's
  `bump-deps.sh` commit (`Cargo.lock` only). An earlier run failed on an
  ambiguous rustdoc link, which `0caa33d` fixed.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown` (target
  not installed), `scripts/check-downstream-consumers.sh` (no sibling checkouts
  here; the change is additive only), and WASM bundle parity.
