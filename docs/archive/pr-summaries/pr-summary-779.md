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

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — evidence:
  `neat-core/tests/compact_creature.rs::a_frozen_synapse_key_keeps_the_tiny_edge`,
  `::post_prune_only_cleans_up_what_the_zero_weight_pass_stranded`,
  `neat-core/tests/compact_creature_json.rs::the_default_threshold_is_exactly_the_aggressive_prune_constant`
  — reviewer: partial — reason: `Safe`, `Aggressive` and `PostPrune` exist, but
  there is no trace-dependent mode (`compactUnused` stays with the caller on
  `choose_unused_neuron` / `remove_neuron`). The safe mode also lacks the
  IDENTITY chain fold, constant `IF` collapse, constant merge, backward-synapse
  removal and the `IF` exactness probe, so 8 of 25 captures diverge.
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reviewer: missing — reason: the adapters belong in NEAT-AI and
  NEAT-AI-Ockham, and this run can only write to NEAT-AI-core. No consumer calls
  `compact_creature` yet, and the JSON shape is not checked against a TS or
  Ockham signature.
- **partial** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — evidence:
  `neat-core/tests/compact_creature.rs::every_capture_answers_the_probes_the_typescript_recorded`
  — reviewer: partial — reason: the 25 frozen TS captures run natively only. The
  WASM path was not built (no `wasm32-unknown-unknown` target or `rustup` on
  this host), and no Ockham fixtures were run.
- **partial** — scorer original-vs-candidate non-regression — evidence:
  `neat-core/tests/compact_creature_large.rs::safe_compaction_holds_at_the_production_size_class`
  — reviewer: partial — reason: original and compacted outputs are compared via
  the forward pass on probes (≤ 1e-5 safe, ≤ 1e-3 aggressive), but no scorer or
  MSE/score comparison was run (that needs the frozen scorer checkout
  `scripts/benchmark_compaction_scorer.py` drives).
- **partial** — deadlines and large-creature performance — evidence:
  `neat-core/tests/compact_creature_large.rs` (5 tests, up to 5,300 neurons /
  ~87k synapses), `neat-core/benches/compact_creature.rs` — reviewer: partial —
  reason: large-creature correctness and a timing bench are added, with results
  in `docs/research/compaction-native-api.md#large-creatures`. There is no
  deadline option or deadline test: no ported rule carries a deadline, and the
  caller-side contract stays in `tests/compact_deadline_boundary.rs` (#778).
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reviewer: missing — reason: the version bump and release
  come from the PR pipeline and `release.yml` on merge. The published bundle has
  not been checked for the `compact_creature` export, and no family CI was run.
- **unrequested** — `Cargo.lock` moves `cc` 1.4.5 → 1.12.0 and `find-msvc-tools`
  0.1.12 → 0.1.16 — reviewer: unrequested — reason: the worker's `bump-deps.sh`
  commit (`6436f4c`), not part of #779.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer applied `AGENTS.md`.

- **violation** — stale doc reference (bench said to live in
  `benches/hot_paths.rs`) — evidence:
  `neat-core/tests/compact_creature_large.rs:12`,
  `neat-core/tests/common/compact_scale.rs:5` — reason: fixed in this diff.
- **violation** — one shared fixture: `MEDIUM` pasted into the test and the
  bench — evidence: `neat-core/benches/compact_creature.rs`,
  `neat-core/tests/compact_creature_large.rs` — reason: fixed in this diff; it
  now lives once in `tests/common/compact_scale.rs`.
- **violation** — loose aggressive oracle with no vacuity guard — evidence:
  `neat-core/tests/compact_creature_large.rs` (aggressive test) — reason: fixed
  in this diff with a `delta > 0` floor and a written bound argument. The `1e-3`
  ceiling stays a stated bound, not a propagated derivation.
- **violation** — one owner per rule: `old_neurons` counts non-`"output"`-typed
  neurons, while `compact_unused_pass_tags` uses `neurons.len() - output` —
  evidence: `neat-core/src/compact_creature.rs:300` — reason: not fixed in this
  pass. The two agree whenever the declared output count matches the listed
  outputs; a reviewer should decide whether to route through the one helper.
- **violation** — `MALFORMED_REQUEST` restated as a local constant and in the
  serialise fallback — evidence: `neat-core/src/compact_creature_json.rs:62`,
  `:259` — reason: not fixed in this pass.
- **violation** — no test reaches `NON_FINITE_MERGE`, `CLEANUP_REFUSED`,
  `CompactError::ParallelBridge` or `CompactError::Cleanup` — evidence:
  `neat-core/src/compact_creature_json.rs:223`, `:225` — reason: fixed in this
  diff; see the refusal tests and mutation evidence under Test Plan.
- **violation** — the `forward_only` restore looks unreachable (cleanup already
  copies the flag), so no test can fail on it — evidence:
  `neat-core/src/compact_creature.rs:325` — reason: not fixed in this pass; read
  from the code, not mutation-checked.
- **violation** — `assert_outputs` zips probes and outputs with no length guard,
  so a short output passes — evidence: `neat-core/tests/compact_creature.rs:184`
  — reason: not fixed in this pass.
- **violation** — `every_not_ported_entry_is_explained_by_an_unported_rule`
  checks one test constant against another and runs no production code —
  evidence: `neat-core/tests/compact_creature.rs:223` — reason: fixed in this
  diff; the test and its `UNPORTED_RULES` constant are deleted.
- **clean** — what-not-how testing (no private fields; the oracles are TS
  captures, planted counts and the original creature's forward pass); no
  wall-clock assertions; docs on new public items; no panicking unwraps in
  library code; wasm export under the existing `target_family` gating; no new
  `unsafe` or SIMD; primitives reused rather than re-inlined; ownership fence
  respected; no fallback or dual path.

## Test Plan

- Added `neat-core/tests/compact_creature.rs`, with 19 tests:
  - Golden replay: `every_capture_answers_the_probes_the_typescript_recorded`
    checks behaviour against the TS-recorded outputs.
    `structure_matches_typescript_except_for_the_unported_rules` fails if the
    set of mismatched captures differs from `NOT_PORTED` in either direction.
    The test-only reason-string check was deleted: it ran no production code.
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
    `a_zero_input_width_is_refused_and_restoring_it_succeeds`,
    `an_overflowing_bridge_merge_is_refused_and_a_finite_one_succeeds`
    (`CompactError::ParallelBridge(NonFiniteWeight)` for two IDENTITY bridges
    with weights of 1e200, where `1e200 * 1e200` overflows `f64`; the same
    shape at weight 2.0 is the control) and
    `a_synapse_to_an_unknown_neuron_is_refused_by_cleanup_in_every_mode`
    (`CompactError::Cleanup(UnknownEndpoint { uuid: "ghost" })` in `Safe`,
    `PostPrune` and `Aggressive`; the creature without the stray edge is the
    control). Each refusal is paired with an allowed control. Also
    `post_prune_only_cleans_up_what_the_zero_weight_pass_stranded`, which checks
    literal expected values.
- Added `neat-core/tests/compact_creature_json.rs`, with 22 tests: changed and
  no-op answers, every mode name, the default mode, malformed JSON, unknown
  keys, modes and roles, aggressive-only fields sent with other modes,
  `INVALID_CREATURE`, the oversized-creature refusal, response equality with
  the native call, and the two refusals
  `an_overflowing_bridge_merge_answers_non_finite_merge` and
  `a_synapse_to_an_unknown_neuron_answers_cleanup_refused_in_every_mode`, which
  assert `ok == false`, the reason code, `malformed == false` and a message
  naming the bridge or the `ghost` UUID, each with a succeeding control. `INVALID_THRESHOLD` cannot be reached over JSON, because JSON
  has no `NaN`.
  - Aggressive mode end to end over the wire (7 tests, added after the pre-PR
    verifier found the wire→native option mapping untested). Each uses
    `changed_with_tiny_edge` (safe pass changes it and keeps the 1e-6
    `input-0 → output-0` edge) and checks the visible edge plus the
    `aggressivePrune` step, and that the wire creature and steps equal the
    native call:
    `aggressive_without_a_threshold_prunes_the_tiny_edge_at_the_default`,
    `the_default_threshold_is_exactly_the_aggressive_prune_constant` (0.9×
    pruned, 1.1× kept),
    `aggressive_keeps_a_frozen_edge_named_from_to_and_records_no_prune`,
    `an_explicit_standard_role_freezes_the_untyped_edge`,
    `a_frozen_key_with_another_role_or_reversed_ends_does_not_freeze_the_edge`,
    `an_explicit_threshold_below_the_tiny_weight_keeps_the_edge` and
    `an_explicit_threshold_above_the_default_prunes_a_heavier_edge`.
  - Refusal mutation evidence, one at a time, each reverted. In
    `compact_creature_json.rs`: map `Cleanup` to `INVALID_CREATURE` → 1 red
    (`a_synapse_to_an_unknown_neuron_answers_cleanup_refused_in_every_mode`);
    map `ParallelBridge` to `CLEANUP_REFUSED` → 1 red
    (`an_overflowing_bridge_merge_answers_non_finite_merge`). In
    `compact_creature.rs`: remap the cleanup error to `CompactError::Creature`
    → 1 red (the unknown-endpoint test); report a different error from the bridge
    merge step → 1 red (the overflow test).
  - Mutation evidence on `compact_creature_json.rs`, one at a time, each
    reverted: swap `from_uuid`/`to_uuid` in `frozen_keys` → 3 red; default
    threshold `0.0` → 2 red, `0.0005` → 1 red, `0.002` → 1 red; ignore an
    explicit `weightThreshold` → 2 red; role always `Standard` → 1 red; drop
    every frozen key → 2 red.
- Added `neat-core/tests/compact_creature_large.rs` (5 tests) over the shared
  generator `neat-core/tests/common/compact_scale.rs`. It plants dead neurons,
  zero-weight edges and 1e-6 edges, so the expected neuron and synapse counts,
  the exact step list (`zeroWeightPrune`, `cleanup`), output deltas against the
  **original** creature's forward pass, idempotence, determinism and JSON-vs-
  native equality are derived from the spec. It runs at 1,000 hidden neurons and
  at the 5,300-neuron / ~87k-synapse production size class. No wall-clock bound
  is asserted.
- Added the opt-in bench `neat-core/benches/compact_creature.rs`
  (`cargo bench -p neat-core --bench compact_creature`). Release medians on this
  aarch64 host: safe 42 ms / aggressive 51 ms (medium); safe 650 ms / aggressive
  859 ms (production). Time grows faster than size, about 15× for 6× the
  elements. The numbers are recorded in `docs/research/compaction-native-api.md`
  as observations, not a threshold or a speed-up claim against TypeScript.
- TDD: both files failed to compile before the module existed. The parity table
  and `aggressive_is_a_no_op_when_the_safe_pass_is_a_no_op` were red before
  their fixes: the table at first, and the aggressive test because of a cleanup
  reorder.
- No pre-existing test was edited. The deleted
  `every_not_ported_entry_is_explained_by_an_unported_rule` was this PR's own
  test and ran no production code; the remaining golden test covers the
  behaviour. This pass extended only the PR's own `compact_creature.rs` and
  `compact_creature_json.rs`. The only production change outside the new modules
  is `prune_json::parse_role`, which became `pub(crate)` so the JSON layer
  reuses it rather than copying it.
- `./quality.sh < /dev/null` passed (exit 0) on `468919c`, which holds the code,
  docs and the worker's `bump-deps.sh` commit (`Cargo.lock` only). An earlier
  run failed on an ambiguous rustdoc link, which `0caa33d` fixed. For this
  pass's additions, `cargo test --workspace` passed (exit 0) and
  `cargo clippy --workspace --all-targets -- -D warnings` is clean, and
  `./quality.sh < /dev/null` passed (exit 0) during this pass on a tree that
  predates only the `MEDIUM` move, the vacuity floor and the default-threshold
  test (re-checked after with clippy and their own targets). The worker re-runs
  `quality.sh` on the final head.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown` (target
  not installed), `scripts/check-downstream-consumers.sh` (no sibling checkouts
  here; the change is additive only), and WASM bundle parity.
