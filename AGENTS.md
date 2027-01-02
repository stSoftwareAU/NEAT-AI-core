# AGENTS.md

> [!IMPORTANT]
> **Family-wide engineering policy lives once, in
> [`NEAT-AI/docs/ENGINEERING_PRINCIPLES.md`](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md)** — read it before changing
> behaviour. It is written for human contributors and coding agents equally, so
> there is no agent-only dialect here: this file holds what is specific to
> *this* repository — the Rust/core invariants, the build and gate mechanics,
> and the local reading of the shared rules. Shared policy is linked from here,
> never restated (NEAT-AI#3979).

## Family-wide engineering principles

The canonical policy — TDD, one implementation owner per capability, DRY across
the family, small independently revertible migrations, application-agnostic
public libraries — is
[`NEAT-AI/docs/ENGINEERING_PRINCIPLES.md`](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md). Read it there. What follows is
only what those rules mean **here**, in the shared native core:

- **Core is the receiving end of a TypeScript → Rust migration**
  ([principles 6–7](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#6-migrate-typescript--rust-incrementally-and-finish-each-step)).
  A capability moves only once Rust parity — or a deliberate, tested and
  documented improvement — is proven against the existing TypeScript tests for
  it; ownership then sits with `neat-core`, and the same migration deletes the
  superseded TypeScript implementation together with any helper left without a
  caller. No runtime fallback, shadow execution or long-lived dual path survives
  the cut-over: a consumer that cannot reach the native side
  [fails loud](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#7-no-fallback-no-shadow-implementation-no-long-lived-dual-path)
  naming the fix. If core cannot yet serve a scenario, improve core first rather
  than cutting that scenario over.
- **A defect found after a migration starts with the smallest reproducing test**
  ([principle 2](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#2-a-post-release-defect-starts-with-the-smallest-reproducing-test)).
  Write the smallest test that reproduces it against `neat-core`, watch it go
  red, then fix the canonical implementation here. Never patch around the defect in a consumer, and never
  revive the deleted TypeScript path to work around it.
- **Rollback is a repin, not a duplicate implementation**
  ([principle 8](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#8-rollback-is-versioning-and-pinning-not-duplicate-code)).
  NEAT-AI pins a published revision of this crate — `neatCore.rev` with its
  `assetSha256` — so a bad release is rolled back by re-pinning the last
  known-good revision and rebuilding the bundle. The Rust consumers, including
  NEAT-AI-scorer, pin a `neat-core` release tag
  ([README](README.md#neat-ai-scorer-rust--release-tag-pin)), so their lever is
  the same: re-pin the last known-good tag. Either way the recovery is a
  version move — never a second, parallel implementation kept alive as the
  rollback lever. Version and release mechanics:
  [`RELEASING.md`](RELEASING.md).
- **The ownership fence below is
  [principle 10](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#10-shared-logic-belongs-in-the-lowest-sensible-reusable-component)
  in local form** — shared per-sample logic belongs here; host orchestration
  stays with the product that runs it.

## A change that breaks a registered downstream does not merge (Issue #644)

This is a working system. Every registered consumer pins a `neat-core`
release tag, and the next pin bump in each one (`scripts/family-pins.sh`)
moves it onto whatever merged here — so a public-API break is a fleet outage
waiting at every consumer's next PR, not a red build that someone else can
ignore. The `downstream-consumers` job overrides each consumer's pin with the
candidate core and compiles it, so the break is caught here, before it merges.
That is what `0.12.0` (#633, private `CompiledNetwork` fields) did: signalled
correctly, no consumer migrated, five of six consumers broken on merge.

Any public-API change — remove, rename, narrow, privatise, change a signature
or documented behaviour — is **three PRs, in order: add the alternative in
core → migrate every registered consumer → remove the old surface.** The rule
and its mechanics live in
[`RELEASING.md`](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow).
The registry is
[`scripts/downstream-consumers.txt`](scripts/downstream-consumers.txt) (add a
repository there in the PR that gives it the dependency); the gate is
`scripts/check-downstream-consumers.sh` — the `downstream-consumers` CI job,
required on `Develop`, and locally
`scripts/check-downstream-consumers.sh --workspace ..` against your sibling
checkouts. `tests/scripts/check_downstream_consumers.bats` pins the gate: it
names the consumer that broke, checks every consumer rather than stopping at
the first, refuses an empty or malformed registry, and compiles consumers
without `-D warnings` so a phase-1 `#[deprecated]` warns them instead of
breaking them.

## TDD (required)

[Principle 1](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#1-test-driven-development-tdd-comes-first) owns the
rule; what follows is only how it is discharged in this crate:

- Do not land Rust changes without **tests** in `neat-core` (or the relevant crate) and a green **`cargo test --workspace`**.
- **Characterisation-test exception — pure extractions only.** Collapsing N identical copies into one helper adds no behaviour for a failing-first test to describe, so write the tests against the **pre-change copies**, run them green there, and keep them green through the extraction (that is what proves the refactor behaviour-preserving — `pr-summary-442.md`). The red run you skip is repaid by the mutation evidence below: a characterisation test that never fails is worth nothing.
- Run **`./quality.sh`** before commit/PR.

## Testing: "what" not "how"

All test cases must be **"what" tests** — [principle 3](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#3-tests-describe-behaviour-not-implementation), whose concrete list of what is ruled out in this repository is this one:

- **What tests** run real code paths and assert on **observable outcomes**: return values, errors, compiled structures, numerical results, public invariants.
- **How tests** tie to **implementation detail** and are discouraged: asserting on private fields, internal call order, source greps, line counts, or "this helper was invoked" unless the contract under test is explicitly that wiring.

Name tests after the behaviour or outcome (e.g. `relu_maps_negative_to_zero`), not the mechanism (`relu_calls_clamp_branch`).

## Oracles and mutation evidence

A green test is not evidence. What a reviewer needs is evidence the test **can
fail** — and this repo has repeatedly shipped tests that could not. These five
rules are the de facto merge gate for refactors here, absorbed from the
oracle-integrity campaign: the oracle rules from PRs #409, #476, #478, #479, and
the mutation-evidence practice from PRs #387, #388, #442, #443, #444, #446, #480.

### 1. An oracle **must not share** the code path under test

`flat_record_scoring_parity.rs` compared `score_records_flat` against
`score_records` — both fed the *same* `score_batch_into`, so a fault in the
kernel moved both sides of the assertion and the test stayed green (#409). A
parity oracle must reach the expected value by an **independent** route: score
each record on its own through the scalar `activate` forward pass, or keep the
**pre-change** implementation verbatim in the test module as a
**differential** reference (#387, #388).

Independence has an honest price: the batched path re-associates its sums and
uses the vectorised squash approximations, so the assertion drops from
bit-exact to a stated **tolerance** (`TOL = 1e-3`, matching
`score_squash_simd_parity.rs`). Take the tolerance — a real lane or stride slip
is an O(1) error, far above it. Never buy bit-exactness back by re-pointing the
oracle at the kernel.

```mermaid
flowchart LR
    subgraph blind["Blind — oracle shares the kernel"]
        A1["path under test"] --> K1["shared kernel"]
        A2["'oracle'"] --> K1
        K1 --> C1{"assert equal"}
        C1 -.->|"a kernel fault moves<br/>both sides — green"| B1["blind spot"]
    end
    subgraph sound["Sound — independent oracle"]
        A3["path under test"] --> K2["kernel"]
        A4["reference: scalar activate<br/>or pre-change copy"] --> S["independent route"]
        K2 --> C2{"assert within TOL"}
        S --> C2
        C2 -.->|"a kernel fault moves<br/>one side — red"| G1["fault caught"]
    end
```

### 2. A refactor that collapses N copies must kill **every former site**

Prove the new test reaches each copy *before* merging them: mutate one site at a
time (e.g. `1 => sum.max(0.0)` → `sum.max(0.1)`) and record that the suite goes
red for it. #443's sweep over all eleven copies of the inline-squash rule found
two the suite never reached — both in batched loss kernels — and the tests were
tightened (alternating input signs, a mixed aggregate/standard network) until
all eleven died. List the per-site results in the PR summary, and revert every
mutation before commit. Two independent nets are better than one: #446 gets a
**compile error** from the pattern macro *and* test failures from the predicate.

### 3. No **vacuous** oracles — derive the expected value

These shapes have all shipped here and all pass against broken code (#479):

- `assert!(result.is_finite())` and `assert!(result.abs() <= 100000.0)`;
- bare magic lengths (`assert_eq!(result.len(), 28)`);
- a loose inequality on a fixture where the branch under test never fires
  (`count == 1` against sqrt-scaling that only arms at `count > 1`).

Replace each with the value the documented formula requires, and write the
**derivation** beside it — `28` becomes `BATCH_4WAY * WEIGHT_SLOTS_PER_SYNAPSE`,
`is_finite()` becomes `assert_close(result, 1.5)` with the blend/clamp steps
spelled out. If a fixture cannot arm the branch, build one that does, and guard
against a vacuous `0 == 0` pass.

### 4. A gate self-test must compile the **live pattern**, not a private copy

Three bats suites asserted "this regex rejects known-bad input" against a second
copy of the regex, so gutting the live pattern to `.*` failed nothing (#478).
Each pattern gets exactly **one** definition — exported from `setup()` and
compiled by both the sweep over the real files and the good/bad literal check.
Read it in a **quoted** heredoc (`<<'PY'` with `os.environ[...]`), never `<<PY`,
so the shell cannot interpolate or re-escape the pattern text.

### 5. Test the oracle itself with **synthetic** input when production cannot

A hand-copied parity oracle sliced record 2 with record 0's length and stayed
green, because every record in that fixture happened to be the same length
(#476).
When production cannot construct the edge case that would expose an oracle bug,
**test the oracle** directly: a synthetic buffer with distinct per-record
lengths, plus fail-loud assertions for a header that overruns or undercovers the
payload. An oracle with untested edge cases is production code without tests.
`split_batch_records` (#476) walks the batch header loop-derived, so every
record is sliced with its own length — the `len0`/`len2` slip is no longer
expressible, and the synthetic tests catch header-overrun and undercover cases.

`tests/scripts/oracle_mutation_evidence.bats` pins these rules.

## Repository layout

- **`neat-core/`** — shared native library; **WASM** stays in **NEAT-AI** (`wasm_activation`).
- **`training_bin_stream`** (`neat-core/src/training_bin_stream.rs`) — **one** chunked `.bin` scan API: pipelined double-buffer reads on native hosts, sequential `File::read` chunks on the wasm family (same `for_each_read_chunk` callback). Used by **NEAT-AI-scorer** for production-sized forward-only scoring.
- **`reachability`** (`neat-core/src/reachability.rs`, Issue #759) — O(V+E) input→output reachability diagnostics (Live / BiasDriven / DeadEnd / Isolated). The bridge-biased proposal filter is not part of core; it lives solely in the example harness `neat-core/examples/reachability_mutation_experiment.rs`. Diagnostic only: `prune_cleanup` stays the sole rewrite owner, and a BiasDriven neuron is not removable on reachability alone. Experiment harness and results: [`docs/research/reachability-guided-mutation.md`](docs/research/reachability-guided-mutation.md).
- **`magnitude_outlier_repair`** (`neat-core/src/magnitude_outlier_repair.rs`, NEAT-AI#4340) — the graduated repair NEAT-AI's ModWeight and ModBias apply to a weight or bias beyond its regularisation limit: `shrink_outlier` (one decade towards the limit, never below it, sign kept) and `pick_outlier` (which candidate, weighted by `log10(|value| / limit)`), on the same decade model as `magnitude_penalty`. Both refuse a non-positive or non-finite limit and a candidate that is not a finite value beyond it. Exported to WASM as `shrink_outlier` / `pick_outlier`. How often a mutation is spent on repair, which values are candidates (frozen, focus) and whether a step is kept stay in NEAT-AI. Gate: `neat-core/tests/magnitude_outlier_repair.rs`.
- **`record_attribution`** (`neat-core/src/record_attribution.rs`, NEAT-AI#4417) — the per-sample error attribution Discovery records: `RecordTopology` packs a creature once, and `record` walks back from the outputs and returns each neuron's pre-squash value and attributed value-space error, sharing by weight², saturation and what a parent can produce. It is analysis of the raw creature, not a training step (`topological_backprop`). The walk keeps its own stack and refuses aggregates that feed each other. Exported to WASM as `ErrorRecorder`. Squash ranges and which samples are recorded stay in NEAT-AI. Gate: `neat-core/tests/record_attribution.rs`, against a capture of the TypeScript it replaced (`tests/golden/record_attribution.md`).
- **`cost`** (`neat-core/src/cost.rs`, NEAT-AI#4487) — the one cost contract: `CostKind` (the seven built-in costs and `record_error`), `finalise_mean` (RMSE is the root of the whole dataset's mean), `TaskDescriptor`, `output_squash_for_cost`, `should_stop_early` and `is_better_champion`. A name it does not know is a caller's own cost, whose name is never repeated back. The maths of a record stays in `loss`: each `*_sum_batch_packed` kernel passes the matching `*_record` function to the scan, so a cost cannot score one way alone and another in a batch. NEAT-AI reaches it through six WASM exports: `cost_facts`, `cost_record_error`, `cost_finalise_mean`, `cost_output_squash`, `cost_should_stop_early` and `is_better_champion`. `neat-core/tests/golden/cost_contract.json` pins it to the TypeScript it replaces.
- **Score formula over the WASM ABI** (`neat-core/src/score.rs`, `neat-core/src/score_wire.rs`, NEAT-AI#4303) — `score` owns the per-value magnitude penalty, its sum and the score formula; NEAT-AI's `Score.ts` reaches them through six exports and keeps no copy: `value_penalty`, `magnitude_penalty` (sign ignored, infinities clamped to `MAX_SAFE_MAGNITUDE`, NaN refused), `mean_magnitude_penalty` (non-finite values skipped), `sum_magnitude_penalties(weights, biases)` (weights then biases, left to right from 0, the order NEAT-AI caches bit for bit), `calculate_score(error, hidden_neuron_count, synapse_count, squash_complexity_penalty, mean_value_penalty, growth_cost, semantic_version?)` and `magnitude_cost`. `score_wire::calculate_score_from_parts` is the native function behind `calculate_score`: it refuses a count that is not a whole number in `0..=2^53 - 1` and a cost term that is negative or not finite, and `calculate_score` refuses the error. Every refusal is a thrown JS `Error` carrying core's message, never a sentinel. Gate: `neat-core/tests/score_wasm_abi.rs`.
- **`propagate_layout`, `backprop_signal`, `float_format`** (Issue #995) — the per-creature learning primitives that NEAT-AI-Backpropagation and NEAT-AI-Lamarck each still carry their own copy of, until they move their pin and import these: the propagate layout and sparse selection, the bias/weight learning signals and `BackpropConfig`, and C `%g`-style score-tag formatting. `select_sparse` takes a caller-supplied index picker (`|i| rng.random_range(0..=i)`), so core needs no `rand`, and a caller passing that closure keeps its old draw sequence. Learning-rate schedule, apply policy and acceptance rules stay in each trainer. `scripts/check-backprop-ownership.sh --workspace ..` (Issue #1014) names every family checkout that still defines one of these names; it is a by-hand evidence run, not a CI gate, until both trainers switch over. Contract: [`docs/research/backprop-ownership-gate.md`](docs/research/backprop-ownership-gate.md), gate `tests/scripts/backprop_ownership.bats`.
- **`corpus`** (`neat-core/src/corpus.rs`, Issue #996) — the one corpus reader NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase each carried a copy of, until they move their pin and import it: `CorpusInfo` / `corpus_info` (the fleet identity digest — a change to it changes every consumer's cache key; `neat-core/tests/corpus_identity.rs` pins it with a literal), `for_each_chunk` / `for_each_selected_chunk` with `RecordRange` (bounded-memory streaming of whole records), and `write_bin_file`. File IO, so `cfg(not(target_family = "wasm"))`.
- **`creature_type`, `creature_load`, `js_json`** (NEAT-AI#4452) — the whole creature: `Creature` loads what NEAT-AI's TypeScript loads, saves the bytes it saves, and keeps tags, traces, frozen marks and the memetic record through a change. Port a step of NEAT-AI#4449 onto it; hand an existing `CreatureExport` operation `structure()` and give its result to `replace_structure`. A creature is never written with `serde_json` where the bytes matter: `to_json` holds JavaScript's number and key-order rules. Contract: [README "The whole creature"](README.md#the-whole-creature-neat-ai4452).
- **`mutate`, `mutate_turn_json`** (NEAT-AI#4453) — `Creature::mutate`, one random change by a named `MutationOperator`, and `Creature::repair` after them. Random numbers always come from the caller; never seed or draw inside the crate. A change that would break frozen structure is not made, and an error or a refusal leaves the creature as it was. Add an operator as a variant, with NEAT-AI's recorded results beside `tests/fixtures/mutate/`, and what tunes it in `MutationOptions`. Contract: [README "One random change"](README.md#one-random-change-neat-ai4453).
- **`depth`, `synthetic_connections`, `training_config`, `gradient_depth`** (NEAT-AI#4488) — what NEAT-AI sets a training run up with. `Wiring` is which neurons feed which, by index; `depths`, `serial_chains` and `layer_bucket` are the family's one rule on each, and `mutate` reads the same `Wiring`. `synthetic_connections` chooses the zero-weight connections to train, and `untrained_connections` which of them go again after. `TrainingConfig` is NEAT-AI's defaults and limits, not `backprop_signal::BackpropConfig`, whose defaults are the trainers' own. `probe_gradient_depth` measures how much gradient reaches each depth and what stops it; it is a diagnostic, and no trainer may call it. WASM exports: `neuron_depths`, `serial_chains`, `layer_bucket`, `synthetic_connections`, `untrained_connections`, `training_config` and `gradient_depth`. Gates: `neat-core/tests/training_support.rs` and `neat-core/tests/gradient_depth.rs`, against captures of the TypeScript they replace (`tests/golden/training_support.md`, `tests/golden/gradient_depth.md`).
- **`genetic_distance`** (`neat-core/src/genetic_distance.rs`, NEAT-AI#4477) — how alike two parents are: `genetic_compatibility` over their hidden UUIDs, and `Creature::genetic_compatibility`. A `legacy-neuron-…` UUID (`creature_load::is_placeholder_uuid`) never counts as shared ancestry; any code that matches neurons of two parents by UUID must ask it. WASM export: `genetic_compatibility`. Gate: `neat-core/tests/genetic_distance.rs`, against a capture of the TypeScript it replaces (`tests/golden/genetic_distance.md`).
- **`father_alignment`** (`neat-core/src/father_alignment.rs`, NEAT-AI#4478) — the names a father takes from his mother before crossover: `father_renames`, and `Creature::aligned_to` with them applied. Location in the network when the parents share too little, then equal connections. The names of places stay inside the module. A placeholder UUID is neither shared nor given. The order in which places are tried decides ties, so keep it. WASM export: `father_renames`, which answers with the renames alone, because the caller has the father. Gate: `neat-core/tests/father_alignment.rs`, against a capture of the TypeScript it replaces (`tests/golden/father_alignment.md`).
- **`crossover`, `breed_json`** (`neat-core/src/crossover.rs`, NEAT-AI#4479) — the child of two parents: `Creature::breed`, neuron by neuron, after a graft, or between species. `crossover::parent` numbers the neurons of both parents once, and everything after works on the numbers; go by them, never by UUID, because a placeholder in both is two neurons. Random numbers and new UUIDs always come from the caller. `None` is no child this time, and an error is a bad request or a bug. Every child is repaired, checked against what each parent froze, and validated before it is given. The order of the draws is recorded, so keep it. WASM export: `breed`. Gate: `neat-core/tests/crossover.rs`, against a capture of the TypeScript it replaces (`tests/golden/crossover.md`).
- **`memetic`, `memetic_json`** (`neat-core/src/memetic.rs`, NEAT-AI#4490) — what a creature remembers of the changes that made it better: `Creature::inherit_memetic` and `Creature::start_memetic` for one just made from another, `Creature::restored` for the creature a record describes, and `memetic_momentum` and `next_ancestry` for fine-tuning. Records are in the canonical wire shape, by UUID. `breed_json` and `mutate_turn_json` call the first two, so no caller makes a record of its own; a creature that reading put right gets none. A new bias entry is the child's own value and a new weight entry the parent's, as NEAT-AI always had it, so keep both. WASM exports: `restore_memetic` and `memetic_history`. Gate: `neat-core/tests/memetic.rs`, against a capture of the TypeScript it replaces (`tests/fixtures/memetic/README.md`).
- **`parent_choice`** (`neat-core/src/parent_choice.rs`, NEAT-AI#4480) — who becomes a parent: `FitnessRanking` with its `power`, `fitness_proportionate` and `tournament`, `tournament_size`, `shared_fitness`, `group_relative_advantages`, `soft_compatibility_gate` and `most_diverse`. It takes scores, species and positions, never a creature, so that a caller need not load a population to choose from it. Random numbers always come from the caller, and the order of the draws is recorded, so keep it. A callback that answers out of range stops the choice at once. WASM exports: the same names, with NaN for no score and what a callback throws thrown again as it was. Gate: `neat-core/tests/parent_choice.rs`, against a capture of the TypeScript it replaces (`tests/golden/parent_choice.md`).
- **`incumbent`** (`neat-core/src/incumbent.rs`, Issue #999) — the one incumbent loader NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase each carried a copy of, until they move their pin and import it: `sha256_hex`, `IncumbentError`, `Incumbent` (`from_creature`, `short_checksum`, `write_copy` — writes `incumbent.json` byte for byte and verifies its checksum), `validate_creature` (compiles, refuses duplicate synapses, round trip must be equivalent), `creatures_equivalent` (1e-12 relative tolerance on biases/weights, `frozen` marks exact), `load_incumbent` (reads once, never writes the source) and `now_unix`. File IO, so `cfg(not(target_family = "wasm"))`, with `sha2` as a native-only dependency. Each consumer keeps its own policy on top (Ockham's forward-only/`creature_validate`/frozen guards, Forests' trailing-output rule) and its own `incumbent.meta.json`. Gate: `neat-core/tests/incumbent.rs`. `scripts/check-incumbent-scorer-ownership.sh --workspace ..` (Issue #1022) names every family checkout that still defines `creatures_equivalent`, `load_incumbent` or `neat_cli::scorer`'s `parse_scorer_output`; it has no retired paths, because each consumer's `incumbent.rs`, `scorer.rs` and `fixtures.rs` keep its own policy, and it is a by-hand evidence run, not a CI gate, until Forests, Ockham and Rebase switch over. Contract: [`docs/research/incumbent-scorer-ownership-gate.md`](docs/research/incumbent-scorer-ownership-gate.md), gate `tests/scripts/incumbent_scorer_ownership.bats`.
- **`fixtures`** (`neat-core/src/fixtures.rs`, Issue #999) — the `neuron`, `synapse` and `typed_synapse` creature-JSON test builders, behind the off-by-default `test-fixtures` feature. A consumer enables it from `[dev-dependencies]` only; it is never part of a default or wasm build.
- **`target_removal`** (`neat-core/src/target_removal.rs`, Issue #1000) — the one edit-then-finalise for Ockham's two removals, which NEAT-AI-Ockham (producer) and NEAT-AI-Rebase (replayer) each still finish with their own copy until they move their pin and call it: `remove_by_mean_ablation` (`ablate_mean_target`, `bias_j += mean · w_ij`; refuses an invalid declared width first, `TargetRemovalError::InvalidWidth`, because the zero-weight prune walks the declared input count) and `remove_by_identity_collapse` (`collapse_identity_target`, `x → y → z` to `x → z`), each followed by core's exact zero-weight prune and, only when the edited creature has dead or orphaned structure (anywhere, not only what the edit left), `CompactMode::PostPrune` cleanup, reporting the removed neurons in order. Candidate selection, replay refusals, idempotence by UUID and support-UUID bookkeeping stay in the callers.
- **`neat-cli/`** (Issues #998, #999) — the one copy of the Ctrl-C/SIGTERM cancel handling and the coloured stderr run logger NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck each still carry (`cancel.rs`, `log.rs`) until they add a `neat-cli` pin and import it: `cancel` (`CancelToken`, `install_cancel_signals`, `FORCE_QUIT_EXIT_CODE` = 130; the first signal only sets the flag, a second force-quits) and `log` (`init(app_no_color_var)`, `info`/`ok`/`warn`/`detail`/`progress`/`progress_done`/`flush`, `Spinner`; stderr only). Plus `scorer` (`neat-cli/src/scorer.rs`, Issue #999) — the `rust_scorer` directory-mode runner and fail-closed parsing: `ScoreResult`, `ScorerMode` (`Full`, `Cohort`, `Sample { rate, phase }`; only `Full` is authoritative), `ScorerError`, `parse_scorer_output` (refuses missing `baseline`, malformed JSON, duplicate stems, trailing data, non-finite numbers), `check_finite`, `BASELINE_STEM` and `ExternalScorer` (stdin null; a non-zero exit is `Failed` with the last 2000 characters of stderr; `score_directory` returns `ScorerRun { results, stderr }`). The `DirectoryScorer` trait, reserved-flag and cohort policy, `validate_scores` and the scorer identity stay in each consumer. Gate: `neat-cli/tests/scorer.rs`. Native-only and a separate crate, not a `neat-core` module, so the wasm bundle and `neat-core`'s dependency graph are unchanged: `signal-hook` lives in `neat-cli` alone, its `serde` / `serde_json` (with `float_roundtrip`) are the crates `neat-core` already uses, and it still does not depend on `neat-core`. Plus `readme_contract` (`neat-cli/src/readme_contract.rs`, Issue #1001) — the shared README flag-contract helper (`long_flags`, `section`, `SELF_FLAGS`, `undocumented_flags`, `unknown_flags`, `help_text`, which fails loud on a non-zero `--help`); consumers keep their own foreign-flag and subcommand lists. Gate: `neat-cli/tests/readme_contract.rs`. `scripts/check-cancel-log-ownership.sh --workspace ..` (Issue #1017) names every family checkout that still defines `install_cancel_signals`, `CancelToken` or `FORCE_QUIT_EXIT_CODE`, or still has a trainer `cancel.rs` / `log.rs`; it is a by-hand evidence run, not a CI gate, until the three trainers switch over. Contract: [`docs/research/cancel-log-ownership-gate.md`](docs/research/cancel-log-ownership-gate.md), gate `tests/scripts/cancel_log_ownership.bats`.
- Root **`Cargo.toml`** is a **virtual workspace**; **`[workspace.package].version`** is what the PR **auto-bump** job edits; **`neat-core`** uses `version.workspace = true`.
- **`wasm-bundle-check/`** (Issue #1090) — the check of the built bundles that needs no Deno: it loads both in wasmtime, reads the generated glue without running it, and replays the golden records and the parity fixture. Excluded from the workspace, with its own lockfile; never shipped. It runs beside the Deno checks, not instead of them. Contract: [`docs/research/wasm-bundle-check-without-deno.md`](docs/research/wasm-bundle-check-without-deno.md), gates `wasm-bundle-check/tests/changed_result.rs` and `tests/scripts/wasm_bundle_check_wiring.bats`.
- **`scripts/lib/rust-ownership.sh`** (Issue #1014) — the one Rust-definition matcher for the family ownership checks: the definition pattern (`rust_definition_ere`), the comment stripper, the per-checkout scan, the retired-path scan (Issue #1017) and the shared CLI. A check script only names its owned-symbol list, and any retired `<checkout>/<path>` files after `--retired`, and calls `rust_ownership_main`; a check for another symbol set reuses this helper and never copies the pattern. Its checkout scope is `scripts/check-compaction-ownership.sh --list-checkouts` minus `NEAT-AI-core`.
- **`scripts/runlib.sh`** (Issue #680) — the canonical build → install → clean helper the NEAT-AI Rust siblings run. It lives **here** and is copied byte-for-byte downstream: change behaviour on `Develop` in this repository and re-copy outward, never edit a sibling's copy. Contract and gate: [README "Canonical `runlib.sh`"](README.md#canonical-runlibsh-issue-680), `tests/scripts/runlib.bats`.
- **`scripts/lockfile-freshness.sh`** (Issue #695) — the lockfile-freshness gate and re-lock. The version bump edits `[workspace.package].version`, which every lockfile **outside** the root workspace records for the `neat-core` path dependency it resolves, so a root-only re-lock stales the siblings by one bump per merge. `--check` (the `quality` CI job and `quality.sh`) fails while any committed `Cargo.lock` no longer resolves against the manifest beside it; `--update` (the `version-increment` job, after the bump and before the commit) re-locks them with `cargo update --workspace`, which moves local path packages only and leaves the quarantine's remote choices intact. Both modes sweep `find . -name Cargo.lock`, so a third lockfile needs no wiring. Gate: `tests/scripts/lockfile_freshness.bats`.
- **`scripts/family-pins.sh`** (Issue #681) — the canonical helper that moves a consumer's NEAT-AI family git-tag pins to the latest release, under the same copy contract: it lives **here** and is copied byte-for-byte downstream, never edited in a sibling. Contract and gate: [README "Canonical `family-pins.sh`"](README.md#canonical-family-pinssh-issue-681), `tests/scripts/family_pins.bats`.
- **`scripts/auto-version.sh`, `scripts/spell-check.sh`, `scripts/test-build-cleanup.sh`** (Issue #1001) — three more canonical family scripts under the same copy contract: they live **here** and are copied byte-for-byte downstream, never edited in a sibling. `auto-version.sh` keeps a crate version moving, and its changed-paths mode (`--base-ref <ref> … <manifest> <path>...`, exit 0/1/2) is what Backpropagation and Lamarck move to (gate `tests/scripts/auto_version.bats`), `spell-check.sh` is the local codespell preflight (gate `tests/scripts/spell_check.bats`), and `test-build-cleanup.sh` is a harness that runs in the sibling, so it has no gate here beyond CI's shellcheck/`bash -n`. Each sibling's own `family-sync` list, re-copy and local-variant deletion happen in the sibling. `scripts/check-family-script-copies.sh --workspace ..` (Issue #1027) is the read-only local check that they have landed: it exits 1, listing every finding, for a sibling copy that is missing or differs in any byte from core's, in the working tree or `HEAD`, for a retired `bump-lamarck-version.sh` / `bump-backpropagation-version.sh` still present, and for a missing checkout. Its policy lists are defined once in the script and read by `tests/scripts/family_script_copies.bats` through `--list-copies`, `--list-retired` and `--list-checkouts`. Contract: [README "Canonical family scripts"](README.md#canonical-family-scripts-issue-1001).
- **Deno distribution** (Issue #1059) — the same copy check also expects core's `.deno-version` and `scripts/check-deno-pin.sh` in each inventoried Deno sibling and refuses superseded standalone pin helpers. It does not inspect sync configuration or CI invocation. The [adoption record](docs/research/deno-pin-adoption.md) records the outstanding sibling migrations; the pin stays `2.9.9` within the checker's existing `2.9.x` contract. Multipurpose workflow tests and Examples' composite action are not retired files.

## Build profiles (Issue #546)

Root `Cargo.toml` owns both profiles, workspace-wide: `[profile.dev]` carries
`debug = "line-tables-only"` (fast rebuilds, panic `file:line` kept) and
`[profile.release]` carries `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`
(most optimised artefact, compile time irrelevant). Stable Rust only — no
nightly profile flags. Never add `-C target-cpu=native` to this repo: the
`wasm32`/`wasm64` bundles and downstream consumers must stay portable, and
because cargo takes profiles from the **crate being built**, a library's
`[profile.*]` never reaches a consumer — each binary crate carries its own
settings and its own target-cpu choice.
`tests/scripts/rust_build_profiles.bats` is the gate; the rationale and the
measured dev-build numbers are in [README "Build profiles"](README.md#build-profiles-issue-546).

## Ownership fence (Issue #544)

Native training is split across two FFI surfaces, and this crate owns exactly
one of them: the **per-sample** primitives. **NEAT-AI-Backpropagation**
(`libneat_ai_backpropagation`) owns the **directory epoch** loop — `trainDir`:
accumulate, apply, MSE accept/rollback, journal — and calls in one sample at a
time.

**Stays here.** Backpropagation, NEAT-AI-Lamarck and NEAT-AI-scorer depend on
these, so they are never deleted or narrowed as "unused":

- `propagate_topological_loop_with_roles`
  (`neat-core/src/topological_backprop.rs`) — pinned at the out-of-crate
  boundary by `neat-core/tests/backprop_ffi_surface.rs`, which is what fails if
  it is narrowed to `pub(crate)`. It is the one backprop entry point: NEAT-AI
  #4240 removed the legacy loop, the byte-packed `propagate_codec` ABI and
  `PropagateOutcome::Special` with the TypeScript trainer.
- `mse_mean_streaming` (`neat-core/src/loss.rs`) over `training_bin_stream`
  (`neat-core/tests/mse_streaming_directory.rs`).
- The training-data iterators (`training_data`, `training_state`) and the
  topology helpers (`topology_ops`, `topology_export`).
- The per-creature/per-record learning primitives both trainers call (Issue
  #995): `propagate_layout` (`PropagateLayout`, `select_sparse`),
  `backprop_signal` (`BackpropConfig`, `LearningSignal`) and `float_format`
  (`format_g`). The record loop over a directory, the learning-rate schedule
  and the apply policy stay in the trainers.

**Stays in NEAT-AI-Backpropagation.** Do not relocate into `neat-core`:

- the product `train` epoch loop over a directory (`trainDir`) and its
  `train.rs`-style orchestration;
- the journal, the CLI apply policy, the `traceStore` layout, and the
  sample-rate policy for memetic training.

Absorbing the epoch loop would pull journal and CLI apply policy into **every**
core consumer — the scorer and Discovery included — for a loop only the trainer
runs. New NEAT-AI scenarios are reached by FFI *to* Backpropagation, not by
moving host orchestration down here or by removing core primitives.

`tests/scripts/core_ownership_fence.bats` is the gate: it sweeps
`neat-core/src` for host-orchestration **item definitions** (`fn train_dir_…`,
`struct EpochJournal`, `mod trace_store`) and for `train.rs`/`journal.rs`-style
module files, and fails if one lands here. Prose that merely mentions an epoch
is free — the sweep matches definitions, not comments.

```mermaid
flowchart LR
    subgraph host["NEAT-AI-Backpropagation — host orchestration"]
        T["trainDir epoch loop<br/>accumulate, apply, accept/rollback"]
        J["journal + CLI apply policy"]
        S["traceStore layout<br/>memetic sample-rate policy"]
        T --> J
        T --> S
    end
    subgraph core["neat-core — per-sample primitives"]
        P["propagate_topological_loop_with_roles"]
        M["mse_mean_streaming<br/>training_bin_stream"]
        O["topology_ops / topology_export"]
        L["propagate_layout / backprop_signal"]
    end
    T -->|"one sample per call, FFI"| P
    T -->|"epoch score for accept/rollback"| M
    T --> O
```

## Discovery removal remedies are row operations

`discovery_compensation` owns the arithmetic for applying measured constant
bias deltas and correlated-survivor removal compensation. Its row-only API is
deliberately separate from `prune_neuron`: coordinated replay can hold a partial
graph, so this operation does not compile, repair, canonicalise or delete it.
First matching rows, ordered finite-only clamp diagnostics, and sum-before-
multiply mean folds are observable behaviour. The host keeps candidate
selection, metadata, row assignment, telemetry and warning delivery.

`discovery_compensation_wire` validates only its parallel transport arrays.
Labels travel in JSON; values travel in f64 slices so NaN, infinities and signed
zero cannot be normalised by JSON. Native consumers and the WASM shim call the
same implementation. Its source-adjacent behaviour tests and wire tests pin
these contracts; the migrated NEAT-AI characterisation tests must also pass
through a real candidate bundle before cut-over.

## One Intelligent Design squash trial (Issue #918)

`squash_trial` (`neat-core/src/squash_trial.rs`) is the single native owner of
the UUID-targeted squash substitution. It reuses `if_neuron_fault` /
`IfRoles::tally` for the IF precondition, `repair_inward_synapses(…, true)` for
stale-role clearing and same-source coalescing when the neuron is not IF
afterwards, and the frozen contract (`frozen: true` struct marks on the creature
and `CompactionTags::frozen_neurons` are both honoured); frozen
neurons, and frozen inward synapses the role clearing or merging would rewrite,
are refused. It never scores, scans or picks candidates. `classify_trial`
compares already-scored paired raw errors under the caller's tolerance (no
default), requires identical sample/cost/scorer/parent context, and never calls
unscored, refused or no-op trials neutral. Opportunistic removal of a nominated
suspect is `prune_neuron` with `PruneStats::mean(measured_mean)` — no second
pruning path. NEAT-AI's `makeModifiedCreatureWithPrevious` /
`squashSubstitutionBlockedReason` / `clearStaleSynapseRoles` remain
compatibility adapters until the NEAT-AI cutover.
`Creature::substitute_squash` does the same to a whole creature and keeps the
rest of what it holds. `neat-core/tests/squash_trial.rs` is the gate.

## One frozen-topology rule (Issue #964)

The `frozen` mark is persisted on `NeuronExport` and `SynapseExport` as
`Option<bool>`: absent stays absent and an explicit `false` round trips, so a
creature is serialised exactly as it was read.

`check_frozen_topology` (`neat-core/src/frozen_topology.rs`) is the single owner
of the rule. A frozen neuron is not removed, keeps its `type` and `squash`, and
has no synapse touching it (either endpoint) added or removed. A frozen synapse
keeps its endpoints, role and weight (bit for bit), and every frozen mark is
kept. `refit_frozen_synapse` is the only lever that changes a frozen weight: it
takes one finite value that is also finite as an `f32`.

NEAT-AI's evolution uses a second rule, `check_frozen_structure` (same file,
NEAT-AI#4338): a frozen neuron also keeps its bias, bit for bit, but only its
**inward** synapses are fixed, so links out of it may come and go;
`FrozenCheck { require_present: false }` lets a frozen part be absent (a
crossover parent) while a present one must still be intact. `refit_frozen` is
its lever for one frozen bias or weight (`refit_frozen_synapse` delegates to
it), and `frozen_json.rs` is the JSON ABI NEAT-AI calls through the WASM
exports `check_frozen_structure` and `refit_frozen`. Both rules run through one
private comparison. This is phase 1 of the three-phase flow: the rewrites and
registered consumers still use `check_frozen_topology` until they move over.
Gate: `neat-core/tests/frozen_structure.rs`.

Where it is enforced:

- **Compaction** seeds `CompactionTags` from the struct marks
  (`absorb_frozen_marks`) and admits each rule's rewrite through
  `frozen_gated` (`compact_creature.rs`): a rewrite that would break the rule
  is narrowed (removed synapses or dead frozen neurons touching frozen structure
  are put back) or skipped, and the next rule still runs, so a frozen
  neighbourhood never holds back unrelated rewrites. The complement bypass and
  identity-chain fold pass over a candidate whose neighbourhood is frozen
  (`CompactionTags::neighbourhood_frozen`). It keeps frozen synapses and synapses touching frozen neurons out of the
  aggressive prune, writes the marks back onto the result
  (`apply_frozen_marks`), and returns `CompactError::FrozenTopology` as a
  backstop if a finished result still breaks it. This covers
  `compact_creature*` and the `compact_creature_json` compact modes that call it.
- **`prune_neuron` / `prune_synapse`** refuse with `PruneError::Frozen`,
  `FrozenSynapse` or `FrozenTopology` (the last as a backstop on the result,
  cleanup cascade included: they settle the cut through the internal
  `cleanup_creature_with_unchecked`, so a cascade that would remove frozen
  structure is `PruneError::FrozenTopology` / `FROZEN_TOPOLOGY`, never a
  wrapped `PruneError::Cleanup`).
- **`squash_trial`** honours the struct marks as well as the tags.
- **Direct cleanup** — `cleanup_creature`, `cleanup_creature_with`,
  `cleanup_creature_with_tags`, `cleanup_orphaned_neurons` and
  `prune_dead_subgraphs` refuse with
  `CleanupError::FrozenTopology` (the tags' frozen sets are read as well as the
  struct marks). Compaction calls the internal
  `cleanup_creature_with_tags_unchecked` so it can narrow instead.
- **Grafts** — every `graft_*` function refuses with
  `GraftError::FrozenTopology` (one check, in `validated`).
- **Narrow operations** — `merge_duplicate_synapses` / `repair_inward_synapses`
  (`CleanupError::FrozenTopology`), `remove_hidden_neuron` /
  `remove_neuron_by_bias_fold` (`RemoveNeuronError::FrozenTopology`),
  `remove_neuron` (wrapping `RemoveNeuronError::FrozenTopology` in
  `NeuronRemovalError::Remove`), `simplify_creature`
  (`SimplifyError::FrozenTopology`), `fold_traced_constants`
  (`TracedConstantError::FrozenTopology`), and `merge_affine_target` /
  `substitute_constant_target` / `ablate_mean_target`
  (`TargetTransformError::FrozenTopology`). A `pub(crate)` unchecked twin exists
  only where compaction, `squash_trial` or the prune paths need the raw
  result: `cleanup_creature_with_unchecked`,
  `repair_inward_synapses_unchecked`, `remove_neuron_by_bias_fold_unchecked`
  and `remove_neuron_unchecked` (`merge_duplicate_synapses_unchecked` is private
  to its file).
- **JSON narrow modes** — `simplify`, `tracedConstants`, `repairInward`,
  `cleanupOrphans`, `removeHidden`, `mergeDuplicates` and `exactZero` answer
  `FROZEN_TOPOLOGY` (one post-mode check in `standalone_response`, and each
  mode's own frozen error mapped to the same reason).
- **`score_verified_prune`** — its nomination and every speculative trial pin
  what `pinned_by_frozen` pins (struct marks, tags, synapses touching a frozen
  neuron), as compaction's aggressive pass does, and a changed result is checked
  against the input as a backstop.
- **Host-driven rewrites** — compaction never calls these, so each of these
  checks its own result against the input: `collapse_identity_target`
  (`IdentityTargetError::FrozenTopology`), `merge_shared_signature_neurons`
  (`SignatureMergeError::FrozenTopology`, checked on a merge that is kept; a
  result its self-guard refuses comes back unchanged), `fold_observed_constants`
  (`ObservedConstantError::FrozenTopology`; `score_observed_constants` surfaces
  it as `ObservedFoldScoreError::Observation(..)` before any score),
  `fold_flat_squashes` (`FlatSquashError::FrozenTopology`, checked on the
  result against the input; a frozen neuron is never proven flat),
  `drop_saturated_inputs` (`SaturatedInputError::FrozenTopology`, checked on
  the result against the input; a frozen neuron is never a target and a synapse
  touching frozen structure is never dropped),
  `bypass_single_input_aggregates` (`AggregateBypassError::FrozenTopology`,
  checked on the result against the input; frozen neurons and synapses are never
  bypassed or retargeted),
  `bypass_affine_squashes` (`AffineSquashError::FrozenTopology`, checked on the
  result against the input; frozen neurons, their synapses and synapses touching
  a frozen source or consumer are never bypassed or rewritten),
  `drop_dominated_aggregate_inputs` / `score_dominated_aggregate_inputs`
  (`AggregateDominanceError::FrozenTopology`, checked after the drop and its
  Safe compaction; the score function wraps it in
  `AggregateDominanceScoreError::Dominance`) and `flatten_corpus_decided_ifs`
  (`CorpusIfError::FrozenTopology`, for the flatten itself before cleanup and for
  a cleanup cascade that would remove frozen structure, which is mapped from
  `CleanupError::FrozenTopology` rather than wrapped in `CorpusIfError::Cleanup`).
  `propose_smooth_synapse_deletions` / `delete_smooth_synapse` use the shared
  `pinned_by_frozen` + `frozen_neuron_set` predicate: a synapse with its own
  mark, or touching a frozen neuron (struct mark or tags) at either endpoint, is
  not proposed and `delete_smooth_synapse` returns `None`. No error type changes
  there.
- **Single-rule compaction primitives, called directly** —
  `bypass_complement*`, `fold_identity_chain*`, `collapse_constant_if*`,
  `fold_constants*`, `merge_redundant_constants*`, `merge_parallel_bridges*`,
  `remove_backward_synapses`, `simplify_large_weights` and
  `prune_zero_weight_synapses*` keep their signatures and run through
  `frozen_direct` (`compact_creature.rs`): the struct marks are absorbed into
  the tags the rule sees, so a rule that skips a frozen candidate still
  rewrites unrelated structure, and a result that would still break the rule is
  declined whole — the rule's "changed nothing" result, caller tags restored.
  `aggressive_prune` pins every synapse `pinned_by_frozen` pins, beside the
  caller's indices. The `compact_recorded_f32` replays
  (`fold_recorded_constant_f32`, `collapse_recorded_branches_f32`) answer `()`,
  so a replay that would break the rule leaves the creature as it was.
  Compaction, `simplify_creature` and the `exactZero` mode call the
  `pub(crate)` `*_unchecked` twins, because they narrow under `frozen_gated`
  instead.

  On an accepted `*_with_tags` rewrite the struct marks stay absorbed in the
  caller's tags' frozen sets; a declined one restores the caller's tags.

Not covered: `fold_traced_constants_indexed` works on index buffers with no
creature and no marks; the packet it returns (`kept_neurons` / `kept_edges`)
does drop neurons and edges, so keeping frozen structure there is the host's
job when it maps the packet back onto a creature. The `discovery_compensation`
row operations return bias and weight writes and never add, remove or retype a
neuron or synapse; a `SurvivorWeight` write can name a frozen synapse, and
keeping a frozen weight fixed there is likewise left to the host.

Core never chooses which neurons or synapses are frozen and never scores; the
host decides and passes the marks in. Gate: `neat-core/tests/frozen_topology.rs`,
`frozen_round_trip.rs`, `frozen_entry_points.rs`, `frozen_graft.rs`,
`frozen_narrow_json.rs`, `frozen_rust_narrow_ops.rs`,
`frozen_prune_cascade.rs`, `frozen_targeted_transforms.rs`,
`frozen_host_rewrites.rs`, `frozen_host_scored_rewrites.rs` and
`frozen_direct_primitives.rs` (all under
`neat-core/tests/`).

## Unsafe & SIMD invariants

The native SIMD hot path (`neat-core/src/simd_native.rs`) carries durable
soundness rules. They are load-bearing — an edit that ignores one either fails
the build or ships undefined behaviour. Absorbed from the SIMD/`unsafe`/
buffer-reuse campaign (PRs #11, #112, #154, #155, #165, #207).

Neither `quality.sh` nor the host gates compile the wasm half of this hot path;
only the bundle job of a non-draft pull request does. Run
`cargo check -p neat-core --target wasm32-unknown-unknown` before you push a
change to it, per [CI / secrets](#ci--secrets).

### Load-time index validation is the soundness precondition for `get_unchecked`

The SIMD kernels read the activation buffer (sized to exactly `num_neurons`)
with **unchecked** indexing, `get_unchecked(from_index)`. A compiled network
declaring a synapse with `from_index >= num_neurons` would be an out-of-bounds
read — **undefined behaviour** on every `activate()`. This is guarded **once, at
load time**: `CompiledNetwork::new` rejects any out-of-range `from_index` with
`NetworkError::InvalidSynapseIndex` (`neat-core/src/network.rs`). A network
that loads successfully is guaranteed in-range, so the `get_unchecked` calls are
sound and the hot path stays branch-free. **Never remove or bypass that check as
"redundant" — doing so reintroduces UB behind `get_unchecked`.** (See also the
memory-safety note in [`SECURITY.md`](SECURITY.md#memory-safety-of-compiled-network-loading).)

Since Issue #625 the check is the **only** way in, and it cannot be outrun after
the fact: every `CompiledNetwork` field is private, so safe code outside the
crate can neither rewrite a validated `synapses` / `hot_from` / `activations` nor
assemble the struct as a literal. Consumers read the state through borrow-only
accessors (`synapses()`, `hot_from()`, `activations()`, …), and
`CompiledNetwork::from_parts` is the one entry point for parts already in memory
— it re-runs the index check and also rejects a neuron whose
`start_synapse + num_synapses` overruns the synapse table
(`NetworkError::InvalidSynapseSpan`), which is the span half of the same
contract. Never widen a field back to `pub`, and never add a `&mut` accessor for
one: that is the hole #625 closed.
The gate is the `compile_fail` doctest pair on `CompiledNetwork`
(`neat-core/src/network.rs`): a doctest compiles as its own crate linking
`neat_core`, so it is an out-of-crate safe caller. One half must not compile; its
companion reads the same fixture through the accessors and does compile and run,
so the refusal cannot come from a broken fixture.

The wasm `gather4` scaffold helper (`simd.rs`) rests on the same invariant
since Issue #509 — it reads four `SynapseData` entries and four indirect
activations unchecked. `checked-gather4` restores the bounds-checked control if
a build ever needs it; the numbers behind that default are in
[`docs/research/wasm-gather4-unchecked-loads.md`](docs/research/wasm-gather4-unchecked-loads.md),
and `neat-core/tests/unchecked_gather_invariant.rs` pins the load-time guard
that makes it sound — including rejection from **every** lane position of a
span, which a 4-wide gather needs and the single-synapse unit tests do not
cover.

```mermaid
flowchart LR
    A[compiled .bin buffer] --> B["CompiledNetwork::new"]
    B --> C{"every from_index &lt; num_neurons?"}
    C -- no --> D["Err(NetworkError::InvalidSynapseIndex)"]
    C -- yes --> E["network loaded — invariant holds"]
    E --> F["activate() → weighted_sum_simd_unchecked"]
    F --> G["get_unchecked(from_index) — sound"]
```

### The kernel a caller reaches depends on who holds the invariant

The load-time validation above only covers callers that **hold a loaded
network**. Nothing establishes it for a downstream crate calling
`neat_core::simd` directly, so every kernel is exported in two forms
(Issue #613) and choosing the wrong one is either unsound or slow:

- `weighted_sum_simd`, `weighted_sum_simd_8records`,
  `weighted_sum_interleaved`, … — **safe** `pub fn`s. Each runs the matching
  `simd::bounds` predicate over the span first and, when it does not hold,
  refuses the call with a panic rather than reaching an unchecked read. These
  are the only kernels safe caller code may reach.
- `weighted_sum_simd_unchecked`, `weighted_sum_simd_8records_unchecked`,
  `weighted_sum_interleaved_unchecked`, … — **`unsafe` `pub fn`s** carrying the
  index precondition as a `# Safety` contract. `CompiledNetwork`'s own forward
  and batched-scoring paths call these, discharging the contract from the
  load-time validation, which is why the hot path pays nothing.

A safe kernel handed a span it may not read **fails loud** — it panics through
`bounds::reject_span` / `bounds::reject_interleaved_span` rather than answering
from a truncated span. Both halves of the contract are refused the same way, on
both targets: an out-of-range `from_index`, and an `end` past the synapse slice.

`simd::bounds` is the **one** home of the predicates. Never re-inline a span
check into a kernel, never bypass one by making a safe kernel reach an
unchecked read, and never widen a hot-path caller to the safe form "to be
tidy" — the pre-pass measured **+33% to +64%** on `forward_pass` when it was
prototyped on the hot path (Issue #613). The isolated cost is reproducible from
the committed tree: `cargo bench -p neat-core --bench hot_paths -- weighted_sum_simd`
reports `single` (the `*_unchecked` hot-path form) beside `single_checked` (the
safe entry point).

```mermaid
flowchart LR
    S["safe caller (no loaded network)"] --> W["weighted_sum_* (safe)"]
    W --> P{"simd::bounds predicate holds?"}
    P -- no --> R["reject_span — panics, naming the invariant"]
    P -- yes --> U["weighted_sum_*_unchecked"]
    N["CompiledNetwork (invariant already held)"] --> U
    U --> G2["get_unchecked(from_index) — sound"]
```

### `unsafe` blocks under `unsafe_op_in_unsafe_fn = "deny"`

`Cargo.toml` sets `[workspace.lints.rust] unsafe_op_in_unsafe_fn = "deny"`, and
`neat-core` opts in via `[lints] workspace = true`. Inside a `#[target_feature]`
function this changes how intrinsics must be wrapped:

- A **pure compute intrinsic whose required feature is already enabled** is
  *safe* to call and must **not** be wrapped in `unsafe { … }` — wrapping it
  trips the `unused_unsafe` lint and fails the `-D warnings` build.
- Only these genuinely need an `unsafe { … }` block: `get_unchecked` indexing
  and its pointer derefs, and pointer load/store intrinsics (`vld1q_f32` /
  `vst1q_f32`, `_mm_storeu_ps` / `_mm256_storeu_ps`). An intrinsic needing a
  feature the enclosing fn does **not** enable is **not** on that list: wrapping
  it in `unsafe { … }` does not make it sound. Add the feature to the fn's
  `#[target_feature]` list instead, and detect it at dispatch — see the
  AVX2/FMA bullet below (Issue #605).
- Every SIMD `unsafe` block must be **discharged in writing**, one of two ways
  (Issue #605):
  - a `# Safety` doc on the enclosing `unsafe fn` covers every `unsafe {` block
    in its body. A kernel's index and target-feature preconditions belong in
    that one contract — the caller is who must satisfy them — not re-copied onto
    each of its eight blocks.
  - otherwise the block carries its own `// SAFETY:` note. This is **required**
    for every `unsafe` block in a *safe* fn.

  A written discharge names **the obligation that block actually discharges**.
  There are two, and a note that names the wrong one is as bad as no note
  (Issue #613):
  - **Feature availability** — a block calling a `#[target_feature]` fn names
    the `is_*_feature_detected!` guard (`is_x86_feature_detected!` /
    `is_aarch64_feature_detected!`) proving the callee's precondition.
  - **Index validity** — a block calling a `*_unchecked` kernel or a
    `scalar::tail_*` helper names the load-time `CompiledNetwork::new`
    validation (or the `simd::bounds` predicate that has just run), since those
    kernels' contracts are about indices, not features.

  A block that crosses both obligations names both.

  `tests/scripts/unsafe_block_safety_notes.bats` sweeps the live sources
  (`simd_native.rs`, `simd.rs`, `simd/scalar.rs`, wasm half included) and fails
  on a block with neither, and on an `unsafe fn` with no `# Safety` doc at all —
  the prose gate `unsafe_simd_invariants.bats` reads only AGENTS.md and
  SECURITY.md, never a line of Rust.
- A `#[target_feature]` list must enable **every** feature its intrinsics need,
  and the runtime guard in front of it must detect **every** feature that list
  enables. **AVX2 does not imply FMA**: `_mm256_fmadd_ps` reached through an
  `avx2`-only guard is undefined behaviour on a CPU (or hypervisor) that masks
  FMA, so the AVX2 record kernels carry
  `#[target_feature(enable = "avx2", enable = "fma")]` and dispatch through
  `avx2_fma_kernels_enabled(avx2_detected, fma_detected)` (Issue #605). The same
  bats sweep enforces the guard-covers-the-list half: an `unsafe` block in a
  safe fn that calls a `#[target_feature]` kernel is red unless an
  `is_*_feature_detected!` check for each enabled feature stands between the two.

### Buffer reuse is sound only one-network-per-thread

Promoting scratch buffers to reused `CompiledNetwork` fields (to cut per-call
allocation) forces `&mut self` and is sound **only because each thread owns its
own `CompiledNetwork`** (`#[derive(Clone)]`, one per worker thread). When you do
this you **must**:

- **Reset every reused buffer per call** to the exact state a fresh allocation
  would have had (e.g. `fill(0.0)` then re-copy inputs; `clear()` traces).
  Otherwise a larger neuron's stale entries leak into a smaller one later in the
  same pass.
- **Add a state-leak regression test** asserting the reused-buffer path is
  byte-identical to the fresh-allocation path across differently-sized inputs.

## One IF decision-tree construction rule (Issue #555)

`neat-core/src/if_graft.rs` is the single home of the rule that builds an `IF`
node: which synapse carries which [`SynapseType`] role, that all three roles
must be present, that the node's own constants come first, and where the node
may sit so every edge still points forwards. `graft_if_node`, `graft_if_nodes`,
`graft_if_tree`, `graft_relay_node` and `graft_if_correction` all route through
one internal `NodePlan` — add a node kind there, never a second copy of the
placement rules — and every
rejection is a typed `GraftError` with **no creature produced** — a caller never
hand-edits neuron/synapse JSON to add a decision node, and NEAT-AI-Forests reads
its interpretation of the roles from here rather than inventing one.

`sort_synapses_canonically` (public since Issue #1030) is the one canonical
wire-order sorter — `(from index, to index, role)`, stable, unknown endpoints
last — that grafts, pruning and compaction rewrites call, and that consumers such as
NEAT-AI-Rebase can call rather than restating the key. It resolves `input-N` endpoints arithmetically (`canonical_input_index`) and never walks the declared width, so it is safe on an unvalidated creature; `neat-core/tests/creature_width_allocations.rs` pins that. `compact_unity_constant.rs`
keeps its own key because it resolves `input-N` loosely (`parse::<usize>`, input
wins over a neuron of that name) and `compact_constant_fold.rs` sorts observed
inputs by a different key, so neither reuses it; both still build their key once
per synapse or input (`sort_by_cached_key`). Gate:
`neat-core/tests/canonical_synapse_order.rs`.

`validate_creature_topology` is the gate at both ends. It **reuses**
`validate_creature_width`, `validate_topology_typed`,
`validate_structural_integrity` and `validate_no_duplicate_synapses` — do not
restate their rules here. The last of those is what carries the Issue #577 rule
that only an `IF` target may take two roles from one source. The ordering
gate runs only for `forwardOnly` creatures; a recurrent creature legitimately
carries backward edges, which that gate rejects by design. Those gates read
`u32` widths and indices, so a declared count is bounded before anything walks
it — past `u32::MAX` is `GraftError::CountNotRepresentable`, never a silent
narrowing (Issue #606). Since Issue #622 the *narrower* ceiling answers first:
`validate_creature_width` bounds `input` against `MAX_NODE_COUNT` (65 536) at
the top of `validate_creature_topology`, so through a creature only `output`
still reaches the representability gate — `input` and the node count come back
as `GraftError::Creature(CreatureError::TooManyNodes)`. The
post-build check
is deliberate defence in depth: it is unreachable while the pre-checks are
complete, so it is exercised directly against synthetic creatures
(`neat-core/tests/if_graft.rs`, AGENTS.md oracle rule 5) rather than through a
graft.

`neat-core/src/decision_tree.rs` holds the canonical fixtures and their
documented expected outputs. `graft_if_correction` on `linear_base_creature()`
must reproduce `residual_correction_creature()` exactly — that equality is what
stops the helper and the fixture drifting apart, so change them together.
`neat-core/tests/decision_tree_fixture.rs` checks every case against a
hand-written reference tree (plain `if x > t` Rust, no shared kernel) through
both the single-record and the batched scoring paths.

## One width check for creature JSON (Issue #550)

`validate_creature_width` (`neat-core/src/creature.rs`) is the single home of
the rule that a `CreatureExport` must declare `1 <= input <= MAX_NODE_COUNT` and
`output >= 1`.
`input` is the authoritative observation count and **cannot be re-derived from
`neurons`** (input neurons are not listed there), so the rule is enforced at
every boundary — `parse_creature_json` (after serde), `compile_creature`
(before any other validation) and `creature_to_json` / `creature_to_json_pretty`
(a widthless creature is never *written*), and `score::compute_score_components`
(the data-free score pass, Issue #994, which wraps the refusal as
`ScoreError::InvalidObservationWidth(CreatureError)`), and
`PropagateLayout::from_creature` (Issue #995, which returns the refusal's
`Display` text as its `String` error) — with the typed
`CreatureError::InvalidInputCount { found }` / `InvalidOutputCount { found }`.
There is no `#[serde(default)]` on either field and there never will be: a
missing key is a serde error, not a silent zero. Adding a new entry point that
accepts or emits creature JSON means calling the helper there; do not re-inline
the comparison. `neat-core/tests/creature_width_contract.rs` pins the rule at
the four JSON sites (each was mutation-checked individually — dropping any one
call fails its own tests), and the score pass and the propagate layout are
pinned by the width tests in `neat-core/src/score.rs`'s and
`neat-core/src/propagate_layout.rs`'s own test modules. The propagate layout's
refusal is also measured for cost by
`neat-core/tests/creature_width_allocations.rs` (Issue #1011), so moving its
width check behind the input walk fails there.

The **upper** bound is there for a different reason and must stay ahead of every
caller (Issue #622). `input` is a declared count the payload never backs, and
`compile_creature`, `validate_creature_topology` and `cleanup_creature_with`
each build one owned `String` UUID per declared input — so a width checked
*after* that walk lets a sub-100-byte creature buy a hundred million map
entries, and a large enough literal abort the process on the allocation. A
declared `input` past `MAX_NODE_COUNT` is `CreatureError::TooManyNodes`.
`creature_validate` walks the width too but is not a caller by design — it owes
NEAT-AI's rule wording, not a typed width error — so it enforces the same
ceiling itself, ahead of its own walk, reading `oversized_detail` /
`MAX_REQUEST_NEURONS` rather than restating the comparison (Issue #639); its
standalone synapse half `validate_synapse_and_memetic_rules` does the same.
`MemeticExport::prune_to` answers with `()`, so a refusal has nowhere to go
without a public signature change; it is bounded the other way instead — it
resolves id-keyed memetic references through `NeuronIdIndex`, which stores only
the listed neurons and derives the implicit input range arithmetically, so it
never walks the declared width at all (Issue #650). Adding a *new* caller of
`validate_creature_width` inherits the ceiling; adding a new width walk that
bypasses it needs its own.
`neat-core/tests/creature_width_allocations.rs` is the oracle: a counting global
allocator asserts that answering an impossible width costs O(1) bytes — for the
routes that refuse it, so re-ordering the check back behind the walk fails even
though the returned error would be unchanged; and for the prune and the canonical sort
(`sort_synapses_canonically`), which succeed, so re-materialising the input range
fails even though the pruned record or the sorted order would be unchanged.

## `serde_json` keeps `float_roundtrip` (PR #571)

`neat-core/Cargo.toml` builds `serde_json` with `features = ["float_roundtrip"]`
and that is load-bearing, not tidying. The default number parser is a fast
approximation that can land **1 ULP** from the `f64` a literal names, while
JavaScript `JSON.parse` and `f64::from_str` are exact — so without the feature a
creature weight loaded here differs from the one NEAT-AI's TypeScript loaded and
the two engines score different networks. Nothing fails when that happens; the
number is simply wrong, which is why a dependency-hygiene sweep must never drop
the feature as unused, and why it is not exposed as a crate feature a consumer
could switch off. `neat-core/tests/creature_float_roundtrip.rs` is the gate —
removing the feature turns all five of its tests red.

## One activation rule for single-record work (Issue #441)

`neuron_activation_scalar` (`neat-core/src/batch_scoring.rs`) is the single home
of the rule that turns a neuron's synapse range into an activation — constants,
the three aggregate squashes (Minimum/Maximum/If),
the standard weighted-sum fall-through, then `apply_limit_range`. **Every**
batched kernel that drops to one record at a time (the per-lane aggregate loops
and the scalar tails in `loss.rs`) calls it, so a record's activation never
depends on whether it landed in a full SIMD group or in the remainder. Adding a
squash type means editing that helper only — do not re-inline the match.

`CompiledNetwork::activate` / `activate_into` deliberately keep their own copy:
routing them through the helper measured ~30–46% slower on the `forward_pass`
benchmark. Change the helper and those two together, and re-run
`cargo bench --bench hot_paths -- forward_pass` if you touch them.

## One hot-squash dispatch for standard neurons (Issue #443)

`inline_squash` (`neat-core/src/batch_scoring.rs`) is the single home of the
*other* half of that rule: which squash types are hot enough to branch inline
(`0` Identity, `1` ReLU, `6` Logistic, `7` Tanh) and the exact scalar formula
each uses, with everything else deferring to `apply_squash`. Every site that
squashes a standard weighted sum calls it — the three single-record forward
passes in `network.rs`, the 4-way traced batch, and the scalar `None`-fallback
branch of every batched loss and scoring kernel — so the SIMD-batched and
scalar-tail paths agree bit-for-bit. Promoting a fifth type to the inline set,
or reformulating one of the four, is an edit **there and nowhere else**; do not
re-inline the match. `neat-core/tests/inline_squash_dispatch.rs` pins the rule
across every public activation path.

The *vectorised* `squash_x4` / `squash_x8` approximations
(`neat-core/src/squash_simd.rs`) are a different rule and stay where they are —
only their scalar fallback goes through `inline_squash`.

## One aggregate-squash set for dispatch and hints (Issue #446)

`SquashType::is_aggregate` (`neat-core/src/squash.rs`) is the single home of the
rule that says *which squash types are aggregates* — Minimum, Maximum, If: the
three that reduce their synapses instead of squashing a weighted sum. That one
predicate drives both dispatch (`neuron_activation_scalar` and
`run_interleaved_forward` in `batch_scoring.rs`, the 4-record remainder in
`interleaved_error_sum`) and hint semantics (`activate_and_trace` reports the
activation itself as the hint; `apply_unsquash` prefers the caller's hint).
Adding a fourth aggregate type is an edit **there and nowhere else** — do not
restate the membership list at a call site, because a missed site fails
**silently**: the new type would be routed down the lane-vectorised weighted-sum
path and produce numbers that differ from `activate()` with no panic to flag it.

`apply_unsquash` is the one site that needs the set as a *pattern* rather than a
predicate — a guard arm would forfeit the compiler's exhaustiveness check over
`SquashType`. It uses `aggregate_squash_patterns!()`, the macro the predicate
itself is built from. The squash maths lives in `neat-compact-f32`, so the macro
is defined there (`#[macro_export]`, hidden from docs) and `neat-core` re-exports
that same macro `pub(crate)` — there is still exactly one list.
`neat-core/tests/aggregate_squash_set.rs` pins the rule: membership, batched-vs-
single-record parity for every squash type, and both hint semantics.

The batched reductions have one home too: `aggregate_lanes::<R>`
(`batch_scoring.rs`) reduces `R` records at once from the record-interleaved
buffer, and `neuron_activation_scalar` is its `R = 1` case. `activate` keeps its
own loops, which is what makes it the parity tests' oracle. `aggregate_lanes` works in
synapse order with the same multiply-then-add at every width, so a record's
value is bit-identical however it was grouped. Aggregates therefore stay on the
interleaved path with the rest of the creature; do not bring back a per-creature
fallback for them (it cost roughly half the scoring speed of any creature with
even one).

## One per-variant data list for range and safe zone (Issue #673)

`SquashType` is switched on in several modules, and most of those switches are
staying: the forward value (`squash.rs`), the derivative (`derivative.rs`), the
inverse (`unsquash.rs`), the error curve (`error.rs`) and the aggregate
reductions (`batch_scoring.rs`) are genuinely **different algorithms** that
share nothing but the tag, so a table is the wrong tool for them.

Two of the switches were not algorithms at all. The **output range**
(`apply_get_range`) and the **safe-zone rule** (`apply_safe_zone_adjustment`)
are per-variant *values*, and they had a 38-arm `match` each, in two files.
`neat-core/src/squash_profile.rs` is now the single home of that data: one row
per `SquashType`, carrying the range bounds and the safe-zone rule together, in
one exhaustive `match`. Adding an activation function is **one row**, and the
compiler still refuses to build a variant that has no row.

The safe-zone rule is carried as data — `Band` (fourteen types share the linear
fade), `Saturating` (three), `Symmetric` (three), `Constant` (eight) — plus ten
named shapes for the types whose rule really is its own algorithm. That naming
is what keeps the dispatch exhaustively checked without a second membership
list: a new `SquashType` is a compile error in the table, and a new shape is a
compile error in `safe_zone.rs` until it has an arm. Do **not** reach for
function-pointer or trait-object dispatch here — the crate's SIMD hot paths
rule it out, and it would buy nothing the closed shape set does not already
give.

Two of the fourteen `Band` types, `Gaussian` and `BipolarSigmoid`, had carried a
hand-inlined copy of `bounded_safe_zone` with their constants baked in; the same
move removed the copies. `weight_is_recovering` is likewise the one home of the
"defer to a weight the error is already correcting" guard that `Sine`, `Cosine`
and `Tan` each restated.

```mermaid
flowchart LR
    T["squash_profile.rs<br/>one row per SquashType"] --> R["range.rs<br/>apply_get_range"]
    T --> S["safe_zone.rs<br/>apply_safe_zone_adjustment"]
    S --> B["Band / Saturating /<br/>Symmetric / Constant<br/>— data only"]
    S --> N["ten named shapes<br/>— genuinely per-variant"]
    X["squash.rs / derivative.rs<br/>unsquash.rs / error.rs<br/>batch_scoring.rs"] -.->|"different algorithms —<br/>deliberately left as matches"| X
```

`neat-core/tests/squash_profile_parity.rs` pins it: the **verbatim pre-change**
implementations of both functions are kept in the test module as a differential
oracle, and every `SquashType` is swept bit-exactly against them across a grid
of raw inputs, errors and weights.

## One packed-record scan for every loss entry point (Issue #444)

`packed_record_scan` (`neat-core/src/loss.rs`) is the single home of the rule
that carves a packed `[inputs…, targets…]` buffer into records: the stride is
`input_size + num_outputs` (`packed_layout`), only whole records count, a
record's targets start immediately after its inputs, and each record is
activated statelessly unless the caller declares the network forward-only. All
eight entry points — the seven `*_sum_batch_packed` kernels and `mse_mean_record`
— call it with a closure carrying **only** their per-output reduction, so the
per-record `1/num_outputs` factor lives in the closure (which is what keeps MSLE
and hinge deliberately un-averaged).

The four values that describe the buffer — `records`, `input_size`,
`num_outputs`, `forward_only` — travel as one internal `RecordScanConfig`
(Issue #671), built once per entry point and used for both `config.layout()`
and the scan itself, so a sixth "what travels together" value is added in one
struct rather than in nine parameter lists. The public
`#[cfg_attr(wasm_bindgen)]` signatures stay flat: that is the JS/WASM calling
convention, not a smell.

The driver takes a closure and **no mode flags**, and it owns the SIMD dispatch:
four or more forward-only records run `interleaved_error_sum`, anything else
activates one record at a time. An entry point therefore cannot be left on a
slower path, which is what happened to weighted MSE and categorical error while
dispatch lived at the callers. If unifying a future entry point needs a boolean
to switch the driver's behaviour, leave that entry point out rather than growing
a flag. `neat-core/tests/packed_record_scan.rs` pins the rule across all eight.

## One scalar per-record MSE reduction (Issue #538)

`mse_record` (`neat-core/src/loss.rs`) is the single home of the squared-error
reduction: mean over outputs of `(target - output)^2`, accumulated in `f64`,
`0.0` for an empty record. The scalar `mse_sum_batch_packed` fallback,
`mse_mean_record`, and the streaming directory helper all call it, and it is
**public** so consumers holding their own activations (the
NEAT-AI-Backpropagation trace pass) stop re-deriving the maths. The
interleaved tiles call it too, on a contiguous copy of each record's outputs.

`mse_mean_streaming` is the directory entry point built on it: chunked reads via
`training_bin_stream`, whole chunks scored through `mse_sum_batch_packed` so the
tiled SIMD path still runs, and `(0.0, 0)` for a directory with no whole records
— the caller decides whether that is an error.
`neat-core/tests/mse_streaming_directory.rs` and
`neat-core/tests/mse_streaming_chunk_boundary.rs` pin both against a
single-record `activate` oracle.

## One batched record-scan skeleton for every loss kind (Issue #445)

`interleaved_error_sum::<R>` (`neat-core/src/loss.rs`, Issue #384) is the single
home of the rule that walks a forward-only record buffer: records are grouped
**R → 8 → 4 → 1**, each group's inputs are loaded into the activation buffers,
and the per-record errors accumulate into one `f64` sum. Every loss kind —
weighted MSE and categorical error included — reaches it through
`packed_record_scan` with a closure carrying **only** its per-record reduction
(`(targets, outputs) -> f64`). Changing the grouping is an edit **there and
nowhere else**; do not re-inline the skeleton or give a loss its own. The older
scattered per-lane scan survives only as `interleaved_mse_parity`'s test oracle.

Its tile width is the single constant `loss::MSE_TILE_LANES` (Issue #530, `32`);
the `< R` remainder steps down whole 8-record interleaved tiles, then the same
4-way and scalar per-lane kernels, so every tier is bit-identical. Two rules
make the width a free knob and both are load-bearing: `interleaved_tile_error`
is **seed-taking** — it takes the running `f64 sum_error` and returns it,
because a per-tile partial sum re-associates the reduction and breaks bit-parity
— and the tile transpose walks **input-major**, writing a neuron's `R` lanes to
consecutive `mse_inter` slots, because lane-major revisits the whole
`num_inputs * R` region once per lane and stops fitting in L1 as `R` grows.
`loss::interleaved_mse_parity` pins both across widths 8/16/32/64.

## One struct-of-arrays hot view for the interleaved gather (Issue #533)

`hot_synapse_soa` (`neat-core/src/network.rs`) is the single home of the rule
that says what `CompiledNetwork::hot_weights` / `hot_from` contain: exactly
`synapses[i].weight` and `synapses[i].from_index`, in the order `synapses` holds
them. **Every** construction path calls it — the binary deserialiser
`CompiledNetwork::new` and `compile_creature` — so the two views cannot drift.
The record-interleaved kernels (`weighted_sum_interleaved::<R>` and its
scalar/AVX2/NEON/wasm variants) take the two slices instead of
`&[SynapseData]`, streaming **6 B** per synapse instead of 8; `synapse_type`
stays on `SynapseData` for the aggregate/IF and single-record paths, which are
untouched. Numerics are unchanged — same values, same order.

The redundancy is the hazard. Since Issue #625 the fields are private and
`from_parts` *derives* the hot view rather than accepting one, so no caller
outside the crate can assemble a drifted literal or mutate `synapses` after the
fact — but they are still two vectors, so an in-crate edit can drift them.
`CompiledNetwork::debug_assert_hot_soa` is the fail-loud guard: every entry point
into the interleaved gather calls it, so a drifted view panics in debug and test
builds instead of silently scoring wrong numbers, and compiles away in release.
`neat-core/tests/hot_synapse_soa.rs` pins the invariant across every construction
path and `Clone`; the guard itself is pinned by
`loss::interleaved_mse_parity::a_drifted_hot_view_fails_loud_instead_of_scoring_wrong_numbers`,
which drifts the view in-crate — the only level at which drift is still
expressible.

`load_record` (`neat-core/src/batch_scoring.rs`) owns the loading sub-rule:
copy `min(record.len(), num_inputs)` values and **zero** every input slot the
record does not cover. Every per-lane loader in the batched scoring and fused
loss kernels calls it, so a record scored in a SIMD group, in the 4-record
remainder, or in the scalar tail sees the same inputs.
`neat-core/tests/batch_record_skeleton.rs` pins the rule across every packed
loss entry point.

The three single-record entry points (`CompiledNetwork::activate`,
`activate_into`, `activate_and_trace`) route their input copy through the same
helper, via the private `load_inputs` (Issue #519). They previously copied
`min(len, num_inputs)` and stopped, so the reused activation buffer left a
**previous call's** values in the slots a narrower record did not cover, and the
same record scored differently through the single-record and batched paths.
`neat-core/tests/short_input_zero_fill.rs` pins the agreement. Only the input
copy is shared — the activation rule itself stays inlined in those entry points
for the performance reason in the Issue #441 section above.

```mermaid
flowchart LR
    A["packed records"] --> B{"num_records"}
    B -- "&ge; 8" --> C["8-record group<br/>load_record x8"]
    B -- "4..7" --> D["4-record group<br/>load_record x4"]
    B -- "&lt; 4" --> E["scalar tail<br/>load_record"]
    C --> D --> E
    C --> F["$error_fn per record"]
    D --> F
    E --> F
    F --> G["f64 sum_error"]
```

## One ISA-neutral scalar layer for every weighted-sum kernel (Issue #447)

`neat-core/src/simd/scalar.rs` is the single home of the rule that says what a
weighted-sum kernel *means*: the reference scalar semantics of each kernel and
the small-count guard in front of it — the thing every SIMD path must agree with
bit-for-bit. It carries no intrinsics and no `cfg`, so the wasm kernels in
`simd.rs` and the x86/aarch64 kernels in `simd_native.rs` share one copy.

Two layers, deliberately distinct:

- **Reference kernels** (`weighted_sum`) seed their own accumulator and index
  safely. Every target's below-threshold count
  (`synapse_count(start, end) < SINGLE_RECORD_SIMD_MIN`) falls back to them.
- **Seed-taking tail helpers** (`tail_sum`) take the caller's **running**
  accumulator, so a SIMD kernel's 0..3 remainder continues the reference f32
  rounding order instead of starting a second sum. They cannot be replaced by
  the reference kernels — that would reseed and break the bit-parity the tests
  rely on. They index with `get_unchecked` under the load-time
  index-validation invariant above, so they are `unsafe fn` with a `# Safety`
  contract; calling them from a `#[target_feature]` fn is sound and inlinable
  because no vector types cross the boundary.

`synapse_count` is the count prologue: **saturating**, so a reversed range
(`end < start`) counts as zero instead of underflowing. Every kernel prologue on
both sides uses it — no raw `end - start`, no hard-coded `4`.

Changing the accumulation order, the guard, or the threshold is an edit **there
and nowhere else**; do not re-inline a scalar loop into an ISA module.
`neat-core/tests/simd_scalar_layer.rs` pins the rule: splitting a range at any
point and continuing through a tail helper reproduces the reference result
exactly, and below the threshold the public kernels are bit-identical to the
reference.

```mermaid
flowchart LR
    W["simd.rs (wasm32 + wasm64)"] --> S["simd::scalar"]
    N["simd_native.rs — x86"] --> S
    A["simd_native.rs — NEON"] --> S
    S --> G["synapse_count / SINGLE_RECORD_SIMD_MIN"]
    S --> R["reference kernels"]
    S --> T["seed-taking tail helpers"]
```

## One chunk-walk scaffold for the wasm weighted-sum kernels (Issue #448)

The scaffold helpers at the top of `neat-core/src/simd.rs` — `gather4`,
`reduce4` — are the single home of the rule that says *how a
wasm kernel walks a synapse span*: chunk into fours, gather weights and
activations into `f32x4` lanes, fold, reduce the lanes, then finish the 0..3
remainder from the **running** accumulator through the `scalar::tail_*` helpers
(Issue #447). The single-record kernel, `weighted_sum_simd`, calls them, and
any future kernel must too, so a change to the walk lands on every kernel at
once. It previously did not: the Issue #1197 dual-accumulator rework reached
`weighted_sum_simd` alone and the doc on the no-bias kernel claimed otherwise
for four releases. (That kernel went with the retired `MEAN` squash in
Issue #978, as the sum-of-squares kernels went with `HYPOT` in Issue #833.)

Two constraints on anyone editing the scaffold:

- **Every helper touching `v128`/`f32x4_*` must repeat
  `#[target_feature(enable = "simd128", enable = "relaxed-simd")]`** — without it
  the intrinsics do not compile and the vector arguments do not inline into the
  caller.
- **The fold stays in each kernel.** These are calls, not a parameterised
  super-helper: a future kernel with a genuinely different fold would need a
  mode flag to share one. If a future kernel only fits behind a flag, leave it
  out of the scaffold instead.

The dual-accumulator form (two chains, chunks of eight) lives in
`weighted_sum_simd`'s own fold, not in the shared walk.

`neat-core/tests/simd_chunk_walk_scaffold.rs` pins the rule: the kernel
reproduces its `simd::scalar` reference from **any** offset (not just
`start == 0`), the remainder continues the span rather than restarting it, and a
reversed span yields the kernel's seed. Those assertions run natively against
the `simd_native.rs` kernels; to execute them against the **wasm** kernels, run
them on a real runtime through `wasm-bench/` (Issue #509) — `neat-core`'s own
test targets cannot be built for wasm because its `criterion` dev-dependency
refuses to compile for wasi. On a pull request only the bundle job compiles this
file, and it runs none of these assertions: check it first with
`cargo check -p neat-core --target wasm32-unknown-unknown`, and for a numeric
edit diff the `f32` bit patterns under WASI, per
[CI / secrets](#ci--secrets).

```mermaid
flowchart LR
    K1["weighted_sum_simd"] --> G["gather4"]
    G --> F["fold — stays in each kernel"]
    F --> R["reduce4"]
    R --> T["scalar::tail_* — seed-taking remainder"]
```

## One wasm cfg for both address sizes (Issue #541)

The crate builds for **two** wasm targets — `wasm32-unknown-unknown` and
`wasm64-unknown-unknown` (Memory64) — and every wasm gate is keyed to
`cfg(target_family = "wasm")`, never `cfg(target_arch = "wasm32")`. On a wasm64
build `target_arch` is `"wasm64"`, so an arch-keyed gate fails **silently and
asymmetrically**: `Cargo.toml`'s dependency tables would drop `wasm-bindgen`
(no bindings) *and* pull in `rayon` (native-only) at the same time, while every
`#[cfg_attr(…, wasm_bindgen)]` export quietly vanished. Widen the family, do
not add a second arch arm.

`wasm_arch` (`neat-core/src/wasm_arch.rs`) is the one exception and the single
home of the split that genuinely is arch-shaped: `core::arch::wasm32` exists
only on wasm32, and the identical SIMD128 intrinsics live at
`core::arch::wasm64` on wasm64 (unstable `simd_wasm64`, enabled from the crate
root for that arch only). Both wasm kernels — `simd.rs` and
`elastic_distribution.rs` — import through it. A second copy is how a wasm64
build comes to compile one kernel and fail the other.

The shipped bundle is **dual-ship**, built and gated by
`scripts/build-wasm-bundle.sh --arch <wasm32|wasm64>`:

- **wasm32** goes through `wasm-pack`, as before.
- **wasm64** cannot: wasm-pack 0.15.0 still hard-codes `wasm32-unknown-unknown`
  as the cargo target it builds and reads back, so the lane drives
  `cargo +nightly … -Z build-std=std,panic_abort` and then the `wasm-bindgen`
  CLI itself. That is the *same* post-processing step wasm-pack would run — the
  July 2026 NO-GO was CLI **skew** (0.2.108 stripped the bindings), not a
  permanent gap, and the workflow now fails loud if the pinned CLI version and
  the `Cargo.lock` crate version disagree.

Four gates stand between a build and a published asset, and each exists
because the corresponding failure is otherwise silent:

1. `scripts/check_wasm64_bundle.ts` — the module's memory index type must match
   `--arch` (an i64 build that regressed to i32 still validates and still
   scores, right up to the 4 GiB wall the port exists to remove), and the
   activation/backprop surface must survive into **both** the `_bg.wasm` and
   the generated glue. A byte-size threshold cannot see a stripped glue.
2. `scripts/check_wasm_arch_parity.ts` — the two bundles share every kernel, so
   the committed fixture (`tests/wasm_arch_parity_fixture.json`) must produce
   **bit-identical** `f32`/`f64` results across both. No tolerance: a tolerance
   would hide exactly the pointer-width slip this gate is for.
3. `wasm-bundle-check/` (Issue #1090) — the two bundles again, in wasmtime, so
   the bundle keeps a check once Deno stops getting fixes. It runs before the
   Release, beside the Deno checks; either can refuse the bundle.
4. `verify-wasm-bundle.sh` — re-downloads each published asset and re-checks it.

This issue does **not** claim to fix V8 exit-133 JS-heap aborts; that ceiling is
the JS heap, and `--max-old-space-size` remains its lever (lane (a), #296).

```mermaid
flowchart TD
    S["neat-core sources<br/>cfg(target_family = &quot;wasm&quot;)"] --> A["wasm-pack<br/>wasm32-unknown-unknown"]
    S --> B["cargo +nightly -Z build-std<br/>wasm64-unknown-unknown"]
    B --> C["wasm-bindgen CLI<br/>(pinned = Cargo.lock)"]
    A --> G1["check_wasm64_bundle.ts<br/>memory type + export surface"]
    C --> G1
    G1 --> G2["check_wasm_arch_parity.ts<br/>bit-identical f32/f64"]
    G2 --> G3["wasm-bundle-check<br/>wasmtime, no Deno"]
    G3 --> R["per-commit Release<br/>wasm64 = the pin, wasm32 = rollback"]
```

## CI / secrets

- PR pipeline: version bump + **`./bump-deps.sh --quarantine-hours … --skip-build`** (a `cargo update` under the **`VIBE_BUMP_QUARANTINE_HOURS`** release-age quarantine, Issue #76), its advisory scan (**`cargo deny check advisories`**, falling back to **`cargo audit`**, and skipped-with-the-bump-reverted when neither is installed — Issues #598, #621), dependency review, **`./scripts/lockfile-freshness.sh --update`** (Issue #695 — re-locks the lockfiles outside the root workspace that the version bump staled, after the bump and before the commit), rustfmt bot, then fmt/clippy/deny/lockfile-freshness/tests/doc. `bump-deps.sh` exits non-zero **only** when the tree it produced must not be kept (cargo missing, an advisory, a build failure, an unrestorable `Cargo.lock`); a crate it cannot bump safely is a **deferral**, not a failure — a run that exits non-zero has its whole bump reverted, which is what disabled bumps here three runs running (Issue #621). Pushes need the push App's short-lived token (see the next bullet).
- **`cargo upgrade --incompatible` is local-only** — it runs from `quality.sh` (guarded by `command -v cargo-upgrade`) and from **no workflow**. Do not "fix" CI to call it: a direct upgrade bypasses the quarantine `bump-deps.sh` applies, which is why `ci.yml` drops `cargo-edit` and `tests/scripts/ci_workflow_quarantine.bats` fails any unguarded invocation.
- **Bot pushes use only the push App's short-lived token** (Issues #483, #1161; [SECURITY.md "Bot push credential"](SECURITY.md#bot-push-credential)): the `version-increment` / `auto-format` checkouts run with **`persist-credentials: false`**, and `ACTIONS_PUSH_APP_CLIENT_ID` / `ACTIONS_PUSH_APP_PRIVATE_KEY` reach only the one step that pushes, the family's `.github/actions/bot-push` action (Issue #1105), which mints the token and gives it to one git command at a time. Every family repository's bot commit goes through that action; never write a `git commit` and `git push` into a workflow. Never give `bot-push` or `create-pull-request` another credential to fall back to. Never hand a push credential to a checkout — those jobs execute PR-authored code (`bump-deps.sh`, `cargo fmt`) that would then be able to read it off `.git/config`. Dependabot-triggered runs get no Actions secrets, so on those runs `version-increment` leaves its bump unpushed with a warning instead of failing the push, while missing secrets for any other actor with something to push fail loud (Issue #745, `tests/scripts/bot_push_action.bats`) — never "fix" that by handing Dependabot runs the secrets via `pull_request_target`. `tests/scripts/push_credentials.bats` is the gate for every workflow and composite action.
- **Versioning/release policy:** **`RELEASING.md`** is the single source of truth (Issue #251) — semver, what counts as breaking, and how to signal it. In CI the `version-increment` job bumps minor on a break (patch otherwise); the `version-gate` job **fails** a break shipped on a patch-only bump; `release.yml` cuts a **`v<version>`** tag + GitHub release on `Develop`, decoupled from `wasm-bundle-<sha>`.
- **`downstream-consumers` compiles every registered consumer against the PR** (Issue #644): `scripts/check-downstream-consumers.sh` over `scripts/downstream-consumers.txt`, unconditional on every pull request and a required check on `Develop`. A red run means a phase-2 migration is missing — fix the consumer, never the gate. See the section above.
- **`clippy::uninlined_format_args`** is not denied in CI until the test corpus is cleaned up; workspace lints still deny **`filter_next`** / **`collapsible_if`**.
- **One pull-request job builds `wasm32`, and only once the PR is out of draft — check wasm-only code yourself before you push.** `ci.yml`'s `wasm-score-verified-parity` job (Issue #895) builds the real wasm32 and wasm64 bundles with `scripts/build-wasm-bundle.sh` and scores with both, so wasm code that does not compile fails the PR. `quality.sh` never builds for wasm, and neither does any other `ci.yml` job (`wasm64-memory64-smoke` is a Deno Memory64 runtime test plus the shipped-bundle gate unit tests). The published bundles are built again after the merge, on **push to `Develop`**, by `wasm-bundle.yml`. The quick local check is **`cargo check -p neat-core --target wasm32-unknown-unknown`**. What it catches: deleting the last consumer of a `#[cfg(target_family = "wasm")]` block leaves an orphaned `use crate::wasm_arch::{…}` that every host gate compiles right past and only a bundle build rejects (Issues #422, #423). The job compares scores, not every kernel, so for **numeric** wasm changes go further, as Issue #448 did — compile to `wasm32-wasip1`, run under Node's WASI with `-C target-feature=+simd128,+relaxed-simd`, and diff the raw `f32` bit patterns before against after.
- **The same job builds `wasm64`, which costs more to check locally.** `wasm64-unknown-unknown` is a Rust **Tier 3** target: no prebuilt `std`, so it needs a nightly toolchain, the `rust-src` component and `-Z build-std` — `rustup target add` refuses it outright. The local check is **`cargo +nightly build -p neat-core --target wasm64-unknown-unknown --release -Z build-std=std,panic_abort`**. Both bundles are built and gated again on push to `Develop` (see the wasm64 section below).
- **CI gates must be repo-owned and unconditional.** Never `if:`-gate a step on a file another repository owns: the Mermaid check was conditioned on a path that never exists here, so it skipped **every** run and a broken diagram merged (Issue #379). Its replacement, `scripts/check_mermaid.py`, is owned by this repo and runs unconditionally from both `quality.sh` and `markdown-lint.yml`. Related budget rule: **GitHub rejects `timeout-minutes:` on a reusable-workflow *caller* job** — put it on the called workflow's own job instead (`ci.yml`'s `security` job calls `security.yml`, whose job carries `timeout-minutes: 30`; Issue #333).
