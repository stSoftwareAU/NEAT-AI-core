# Compaction family evidence, 2026-12-12

This refreshes the [2026-12-07 snapshot](compaction-family-evidence-2026-12-07.md)
for [Issue #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780). It
does not declare family acceptance complete. The snapshot was refreshed later
on 12 December 2026 against the heads listed below (core at `d32db5f`, the
merge of PR #958).

## Retired-path and retired-definition inventory

Fresh shallow `Develop` clones of all fourteen repositories were made on
12 December 2026. `scripts/check-compaction-ownership.sh --workspace <dir>`
exited 0 on this run's output:

```text
CHECK NEAT-AI 65b1766125889f7896f65da8fff8e6c506dce65c
CHECK NEAT-AI-Backpropagation 8c620815df8c9be8e7ce6f75e3ad40982feed4da
CHECK NEAT-AI-Discovery a333b40149cc48a8c85be7c1fdaf9c8e16927d57
CHECK NEAT-AI-Examples 322525b0fef545cb81eba1224cc598e3518c209f
CHECK NEAT-AI-Explore 2ccfd04a57866fb7fbc70fc9bf688c07aec68c69
CHECK NEAT-AI-Forests 1f542e55c32e94e831f4c269b78c5b03c091a2ac
CHECK NEAT-AI-Lamarck 9f80c43f4ed83e4cfb84bcd19a06c230f5236205
CHECK NEAT-AI-Ockham a337e2a1f6c5a7c8ffc30ff676699b55e92266f6
CHECK NEAT-AI-Predict ff3142b91874931788591be12376810cd1d1ea1e
CHECK NEAT-AI-Rebase e1c6bd5239f9c8eddd78cf6ef6997562ba173ffc
CHECK NEAT-AI-Refinery 6e35b326aeadbf6843fc3012da3ec7667c608996
CHECK NEAT-AI-Snapshot 501487406589b382ea009f2f639a16ce995faed2
CHECK NEAT-AI-core d32db5fd545e103278da8990b52df33b9524cfaa
CHECK NEAT-AI-scorer c6af5d9037cdc423bace4a3471f75c7e5a8f0290
PASS: bounded retired-path and retired-definition check passed; this is not family acceptance.
```

Corpus check of the definition scan: zero hits across those fourteen checkouts,
so no false positives.

Positive control, from the earlier run of the day and not repeated for the
refresh: the eight retired files fetched from NEAT-AI `7c9b2bc` (the parent of
their deletion) and placed untracked at a new path `src/moved/` in one checkout
produced exactly 11 `retired definition` blockers, one per exported function
(those files hold 11 `export function` lines). They were removed afterwards.

## Consumer delivery status

All stage-4 consumer issues are closed, including NEAT-AI-Forests #153, which
the owner closed on 2026-12-12 after Forests PRs #172 and #173 merged on 8 and
9 December. Tracker #775 is closed. Follow-ups #893, #894 and #908 are
closed; issues #895 and #909 are open and outside this migration's scope, per
the issue's scope clarification.

## Resolved core pins

Core is at v0.37.5. Resolved `neat-core` per consumer, from each repository's
committed `Cargo.toml` git tag and `Cargo.lock`, or `deno.json`:

| Consumer | Resolved |
| --- | --- |
| NEAT-AI | `deno.json` `neatCore.rev` `ca0a73d` (v0.30.2) |
| NEAT-AI-Backpropagation | tag v0.37.4 |
| NEAT-AI-Rebase | tag v0.37.4 |
| NEAT-AI-Lamarck | tag v0.37.2 |
| NEAT-AI-Discovery | `neat-compact-f32` tag v0.35.3 |
| NEAT-AI-Ockham | tag v0.31.13 |
| NEAT-AI-Forests | tag v0.31.12 |
| NEAT-AI-scorer | tag v0.31.10 (`rust_scorer/Cargo.toml:89`) |
| NEAT-AI-Predict | tag v0.30.2; JSR `@stsoftware/neat-ai@7.0.48` |
| NEAT-AI-Examples | JSR `@stsoftware/neat-ai@7.1.56` |
| NEAT-AI-Refinery | JSR `@stsoftware/neat-ai@^7.0.16` (in `parity/deno.json`) |
| NEAT-AI-Explore, NEAT-AI-Snapshot | no neat-core or NEAT-AI dependency |

Backpropagation and Rebase moved to v0.37.4 since the morning snapshot. The
latest NEAT-AI tag is now v8.0.0. The family does not uniformly resolve the
latest release. The 2026-12-07 snapshot already showed that v0.31.x is not
behaviourally interchangeable with v0.30.2 for NEAT-AI (HYPOT/HYPOTv2
refusal), so moving each consumer to the latest compatible release remains
per-repository family-sync work in those repositories, not a change core can
make.

## Default-branch CI

Workflow runs were read from the Actions API for the merging PR's head commit
(`commits/<sha>/pulls`, then `actions/runs?head_sha=`), taking the latest run
per workflow. "Same tree" compares the PR head's tree with the `Develop` head's
tree.

| Repository | Develop head | Merging PR (head) | Same tree | Workflows on PR head | Push runs at Develop head |
| --- | --- | --- | --- | --- | --- |
| NEAT-AI | `65b1766` | #4252 (7b4dacd) | yes | 14 | Code Quality, CodeQL, Deploy GitHub Pages, GitHub Release, Publish |
| NEAT-AI-Backpropagation | `8c62081` | #235 (6f75139) | yes | 7 | none |
| NEAT-AI-Discovery | `a333b40` | #2607 (dca53fa) | yes | 10 | CodeQL |
| NEAT-AI-Examples | `322525b` | #904 (ba3c481) | yes | 10 | CodeQL, Deno Security Update (schedule) |
| NEAT-AI-Explore | `2ccfd04` | #683 (1f4c763) | yes | 13 | Accessibility, CodeQL, Deploy to GitHub Pages |
| NEAT-AI-Forests | `1f542e5` | #175 (6194998) | yes | 10 | CodeQL, SBOM |
| NEAT-AI-Lamarck | `9f80c43` | #315 (8e24f6e) | yes | 12 | CodeQL, SBOM |
| NEAT-AI-Ockham | `a337e2a` | #325 (d72dcad) | no (merge commit) | 10 | CodeQL, SBOM |
| NEAT-AI-Predict | `ff3142b` | #71 (d41c72f) | yes | 11 | none |
| NEAT-AI-Rebase | `e1c6bd5` | #160 (f5e2ca4) | yes | 10 | CodeQL, Release (semver tag) |
| NEAT-AI-Refinery | `6e35b32` | #95 (6d4102b) | yes | 14 | CodeQL, SBOM |
| NEAT-AI-Snapshot | `5014874` | none (direct push) | n/a | n/a | Markdown Lint, Publish Snapshot to GitHub Pages, Push on Develop |
| NEAT-AI-core | `d32db5f` | #958 (b3e5754) | yes | 6 | CodeQL, Publish wasm_activation bundle, Release (semver tag) |
| NEAT-AI-scorer | `c6af5d9` | #699 (396d576) | yes | 12 | CodeQL, SBOM |

Every listed workflow concluded `success`; non-success: none. Ockham's
`Develop` head is a merge commit whose tree differs from its PR head, so its
quality workflows ran on the PR head and only CodeQL and SBOM ran on the merged
tree. Snapshot has no PR, so its push runs are its verification. NEAT-AI-Predict
runs its workflows on pull requests only, which is why it has no push runs; its
verification is the eleven workflows on PR head `d41c72f`.

## Active compaction entry-point dispatch

The surviving compaction entry points were read, not run. The first table was
read at NEAT-AI `e6f571e`, NEAT-AI-Ockham `a337e2a` and NEAT-AI-Forests
`1f542e5`; the NEAT-AI `removeSyntheticSynapses` zeroing
(`src/propagate/RemoveSyntheticSynapses.ts:62-64`) and
`src/transfer/CompactModuleGraft.ts` were re-checked at `65b1766`. Each entry
point hands the graph rewrite to `neat-core`.

| Repository | Entry point | Native callee |
| --- | --- | --- |
| NEAT-AI | `Creature.compact` / `compactCreature` (`src/compact/CompactCreature.ts:75`) | `compact_creature` |
| NEAT-AI | `compactVariants` (`CompactCreature.ts:53`) | `compact_creature`, mode `variants` |
| NEAT-AI | `compactUnused`, `removeNeuron` (`src/compact/CompactUnused.ts`) | `compact_creature`, mode `traceDependent` |
| NEAT-AI | `simplify` (`src/optimize/Simplify.ts:7`) | `compact_creature`, mode `simplify` |
| NEAT-AI | `foldTracedConstants` (`src/wasm/WasmCompactCreature.ts:383`) | `compact_creature`, mode `tracedConstants` |
| NEAT-AI | `removeHiddenNeuron`, `cleanupOrphanedNeurons` (`src/compact/OrphanedNeuronCleanup.ts`) | `compact_creature`, modes `removeHidden` / `cleanupOrphans` |
| NEAT-AI | `mergeDuplicateSynapses` (`src/compact/SynapsePruning.ts`) | `has_duplicate_synapses_indexed`, then `compact_creature` mode `mergeDuplicates` |
| NEAT-AI | `corePruneNeuron` (`src/wasm/WasmPruneNeuron.ts:117`) | `prune_neuron` |
| NEAT-AI | `removeSyntheticSynapses` (`src/propagate/RemoveSyntheticSynapses.ts`) | `compactVariants`, so `compact_creature` |
| NEAT-AI-Ockham | `canonicalise` (`ockham/src/canonical.rs`) | `compact_creature` |
| NEAT-AI-Ockham | `flatten_corpus_decided` (`canonical.rs`) | `flatten_corpus_decided_ifs` |
| NEAT-AI-Ockham | `prune_hidden_neuron`, `prune_hidden_group` (`prune.rs`) | `prune_neuron` |
| NEAT-AI-Ockham | `prune_edge*` (`prune.rs`) | `prune_synapse` |
| NEAT-AI-Ockham | `collapse_identity` (`collapse.rs`) | `collapse_identity_target`, `prune_zero_weight_synapses` |
| NEAT-AI-Ockham | `merge_correlated` (`merge.rs`) | `merge_affine_target`, `prune_zero_weight_synapses` |
| NEAT-AI-Ockham | `substitute_constant` (`substitute.rs`) | `substitute_constant_target`, then `cleanup_creature_with` |
| NEAT-AI-Forests | `dead_branch_candidates` (`forests/src/readout/dead.rs`) | `flatten_corpus_decided_ifs` |
| NEAT-AI-Forests | zero-edge drop during tree emit (`graft.rs`) | `redundant_zero_role_edges`; nodes come from `graft_if_nodes` / `graft_relay_node` |

The NEAT-AI adapters only translate IDs to UUIDs, marshal traces and tags, and
rebuild their runtime arrays from what core returns
(`src/compact/CoreGraphAdapter.ts`). When the bundle is missing they throw
`MODULE_NOT_LOADED`, and the message says there is no TypeScript fallback
(`src/wasm/WasmPruneShared.ts`). In Ockham, every local push, retain or insert
on neurons or synapses is inside a `#[cfg(test)]` module. Outside the tests,
`sort_synapses_canonically` (`fixtures.rs`) reorders synapses without changing
them. In Forests, `learnings/prune.rs` prunes a learnings store, not a graph,
and `without_neuron` is test-only.

The other repositories were read at the heads in the inventory above:

| Repository | Entry point | Native callee |
| --- | --- | --- |
| NEAT-AI-Discovery | `collapse_dominated_branch` (`src/analysis/dominated_branch_collapse.rs:399-411`) | `neat_compact_f32::collapse_recorded_branches_f32` |
| NEAT-AI-Discovery | constant-neuron bias fold (`src/analysis/remove_neuron_bias_fold.rs:182`) | `neat_compact_f32::fold_recorded_constant_f32` |
| NEAT-AI-Lamarck | neutral prune (`lamarck/src/neutral_prune.rs:305`) | `prune_synapse` with `PruneStats::mean` |
| NEAT-AI-Rebase | `cleanup_cascade` (`rebase/src/ockham.rs`) | `prune_zero_weight_synapses`, then `compact_creature` mode `PostPrune` |
| NEAT-AI-Rebase | identity collapse (`rebase/src/ockham.rs:340`) | `collapse_identity_target` |
| NEAT-AI-scorer | `compaction_bench` and `compaction_parity` (`rust_scorer/src/bin/compaction_bench.rs`, `rust_scorer/src/compaction_parity.rs`) | `compact_creature` (benchmark and parity evidence only; production scoring does not compact) |
| NEAT-AI-Examples | `pruneConstantNeurons` (`neuron_pruning/neuron_pruning.ts:436`) | NEAT-AI `foldTracedConstantsIndexed`, so core `compact_creature` mode `tracedConstants` |

NEAT-AI-Examples now has the cutover NEAT-AI-Examples #899 asked for; the
hand-written fold recorded on 5 December is gone. NEAT-AI-Backpropagation,
NEAT-AI-Explore, NEAT-AI-Predict, NEAT-AI-Refinery and NEAT-AI-Snapshot have no
compaction entry point.

The method was a `git grep` over non-test sources for core compaction API
names, and a second for local graph edits (`neurons` / `synapses` `.retain`,
`.remove`, `.splice`, `.filter`). Every local graph edit it found outside test
modules is accounted for:

- Rebase `require_cleanup_replayable` is not settled here; see "Items left for
  an owner ruling" below.
- Lamarck `structural.rs` (`split_incoming_synapse`, add-neuron bridge
  rollback) is growth, not compaction.
- Examples `injectConstantNeurons` (`neuron_pruning/neuron_pruning.ts:325-360`)
  builds the constants the example then prunes, and `createCrippledCreature`
  (`discovery/discover_missing_neuron.ts`) is a legacy helper its own doc says
  the runner no longer uses. Both are fixture construction.
- scorer `CreatureSpec::without_neuron` (`rust_scorer/src/cohort_fixture.rs:212-217`)
  edits synthetic cohort fixtures for parity tests and benches.
- Discovery `neurons.retain` in `src/focus/ranking/mod.rs` filters a ranked
  candidate list, not a creature.
- The remaining Examples hits (`crispr_injection/crispr_injection.ts`,
  `crossover/crossover_example.ts`, `evolution_showcase/evolution_showcase.ts`)
  are read-only `.filter` calls that select neurons by type; they do not
  write the creature back.
- Every other hit was inside a Rust `#[cfg(test)]` module.

### Items left for an owner ruling

These three items are not dispatch to core in the sense of the tables above.
They are recorded rather than hidden. Each needs an owner ruling on whether it
falls within the migration's "no ... other local implementation/fallback
survives" rule. The reading noted under each is this snapshot's author's, not a
ruling.

- `removeSyntheticSynapses` (NEAT-AI `src/propagate/RemoveSyntheticSynapses.ts:62-64`)
  chooses untyped synthetic edges with |weight| <= 1e-7 (the backpropagation
  plank constant) and sets them to exactly 0 in TypeScript. Core's
  `compact_creature` (via `compactVariants`) then performs every removal and
  cascade. Author's reading: caller-side candidate selection, since core
  applies no blanket weight-removal threshold of its own. Counter-reading: the
  issue lists "signed/near-zero handling" among the shared rules, and this is a
  near-zero threshold in TypeScript.
- `compactModuleGraft` (NEAT-AI `src/transfer/CompactModuleGraft.ts`) builds a
  donor module transplant. Author's reading: graph construction (NEAT-AI Issue
  #2493), not compaction, despite its name.
- Rebase `require_cleanup_replayable` (`rebase/src/ockham.rs`) walks the
  dead/orphan cascade on a discarded scratch clone to keep Rebase's old
  refusals (aggregate orphan, non-finite constant, typed outward synapse, feeds
  an aggregate) before calling core, which performs the cleanup. Author's
  reading: a precondition check, not a rewrite. Counter-reading: it restates
  core's cascade order locally, so a change to core's cascade would not reach
  it.

Ockham pins `neat-core` `v0.31.13` and Forests pins `v0.31.12`, so their
callees are only as current as those tags.

## Release paths and per-stage rollback

Each stage below is how a compaction change reaches production, with its
rollback lever. Every lever is a version move. None restores a TypeScript or
local rewrite as a fallback, per
[principle 8](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#8-rollback-is-versioning-and-pinning-not-duplicate-code).

| Stage | Release path | Rollback | Re-verify after rollback |
| --- | --- | --- | --- |
| 1. Core release | Merge to core `Develop`: `release.yml` tags `v<version>`, and `wasm-bundle.yml` publishes `wasm-bundle-<sha>` (wasm64 and wasm32 archives, each with a SHA-256 file) | Revert the core commit on `Develop`; the next merge publishes a new version and bundle. The bundle workflow publishes one immutable Release per commit, so earlier bundles stay pinnable | core `./quality.sh`, `scripts/check-downstream-consumers.sh` (the seven registered consumers only; NEAT-AI-Predict is not registered, so its own CI is its only re-verify) |
| 2. Rust path-dependency consumers: none at these heads | Compile `../../NEAT-AI-core/neat-core` at core `Develop` head | For any future path consumer, the stage 1 revert is the only lever | that consumer's own CI, and the core `downstream-consumers` job |
| 3. Rust git-tag consumers: Backpropagation v0.37.4, Rebase v0.37.4, Lamarck v0.37.2, Discovery (`neat-compact-f32`) v0.35.3, Ockham v0.31.13, Forests v0.31.12, scorer v0.31.10, Predict v0.30.2 (unregistered) | `scripts/family-pins.sh` moves each `tag = "v<semver>"` pin and `Cargo.lock` in that consumer's own PR. Predict's pin also carries `version = "0.30"`, which `family-pins.sh` does not rewrite, so that requirement moves by hand in the same PR | Re-pin the last known-good tag and run `cargo update --package <pinned crate>` (`neat-core`; `neat-compact-f32` for Discovery) in a consumer PR | that consumer's CI |
| 4. NEAT-AI (TypeScript/WASM) | `deno.json` `neatCore.rev` and `assetSha256` select the bundle; NEAT-AI's Publish workflow releases to JSR | Restore the last known-good `neatCore.rev` together with its `assetSha256`, rebuild the bundle, and publish a new NEAT-AI version | NEAT-AI CI, including the [parity release checklist](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/PARITY_GATE.md#release-checklist) |
| 5. JSR consumers (Examples, Refinery, Predict) | Each pins `@stsoftware/neat-ai` and moves it through family sync | Re-pin the last known-good `@stsoftware/neat-ai` version in a consumer PR | that consumer's CI |
| 6. Pages deployments (Snapshot) | Publish on push to `Develop` | Revert the consumer commit; the next push redeploys | Snapshot "Publish Snapshot to GitHub Pages" |

At these heads no Rust consumer uses the `../../NEAT-AI-core/neat-core` path
dependency. All seven registered consumers (`scripts/downstream-consumers.txt`)
pin a git tag, the scorer included (`rust_scorer/Cargo.toml:89`, tag v0.31.10,
"Pinned to a NEAT-AI-core RELEASE TAG (Issue #630)"). An eighth Rust consumer,
NEAT-AI-Predict, pins `neat-core` tag v0.30.2 (`Cargo.toml:27`, with `version =
"0.30"`) but is not in the registry, so the `downstream-consumers` gate never
compiles it against a candidate core. Its own CI, after a pin move, is its only
re-verify. Registering it would also mean dropping or widening that `version`
requirement, because a `[patch]` to a v0.37.x core does not satisfy `0.30`. That
registration is a change for Predict and core together, not part of this
snapshot. Core's README, AGENTS.md and RELEASING.md still describe the scorer as
a path-dependency consumer; that drift is filed as #960. In its default clone
mode, as CI runs it, the `downstream-consumers` gate injects a `[patch]` for
git-pinned consumers (`scripts/check-downstream-consumers.sh`), so it compiles
all seven registered consumers against the candidate core regardless. Its
`--workspace` mode writes nothing into local checkouts, so it suits only
consumers that still carry the path dependency.

The lever at each stage is independent. With no stage 2 consumer, a bad core
release can be held at every consumer by leaving its pin where it is. Which
Rust consumers sit at stage 2 rather than stage 3 is read from each consumer's
manifest. The bundle's wasm32 archive is the rollback window for a wasm64
loader fault inside a single release.

## Still outstanding for #780

- Controlled-hardware performance acceptance: Forests PR #173 recorded ten
  alternating pairs on a shared VM, explicitly not a no-regression or speedup
  acceptance. A quiet-machine run remains an owner step.
- Uniform latest-compatible pins (above).
- NEAT-AI-Predict's Rust `neat-core` pin is outside the `downstream-consumers`
  registry (see the rollback section).
- An owner ruling on the three items in "Items left for an owner ruling" above.

No issue is closed by this snapshot. Private consumer checks remain private.
