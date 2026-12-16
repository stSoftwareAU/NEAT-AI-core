# Zero-edge acceptance record for Issue #909, 2026-12-15

This is the acceptance record for
[Issue #909](https://github.com/stSoftwareAU/NEAT-AI-core/issues/909),
"Enforce family-wide zero-edge prevention and automatic recursive compaction at
release boundaries". It follows the method of the
[2026-12-12 family snapshot](compaction-family-evidence-2026-12-12.md): `gh`
API reads plus fresh `Develop` clones of all fourteen repositories (nothing run
from them). Core `Develop` was at `b63daf4` (v0.44.5). Source data:
`/tmp/909-family.md`, gathered 2026-12-15.

## 1. Purpose and scope

Issue #909 is a post-migration acceptance tracker. It owns no
implementation: #780 owns the migration, #908 owns zero-edge prevention, and
recursive cleanup to a fixed point belongs to #894. Near-zero removal follows #895
and stays score-gated. Measured numbers for the boundary are in
[zero-edge-boundary-measurements.md](zero-edge-boundary-measurements.md); they
are not repeated here. In summary, at the production size one Safe call removes
all 2,000 planted exact-zero edges (2,000 fewer candidates below the aggressive
threshold for score-verified pruning) and 200 dead neurons in 2 passes, and 100
insertions compacted once at the batch boundary cost about 1/100 of the
allocations of compacting after each insertion. This record does not itself
declare the tracker closed.

## 2. Dependency issues

| Issue | State / reason | Closing PR(s) | Merge SHA |
| --- | --- | --- | --- |
| core #908 | CLOSED / COMPLETED | core #935 (no `closedBy` link; found by search); follow-up #968 (`exactZero` mode) | `692f1c5` (= v0.34.0); `83b97ed` (= v0.38.1) |
| core #893 | CLOSED / COMPLETED | core #932 | `ab0da51` (= v0.31.12) |
| core #894 | CLOSED / COMPLETED | core #934 | `8317a39` (= v0.32.0) |
| core #895 | CLOSED / COMPLETED | core #948, #951, #954 (no `closedBy` link) | `50138133`, `7ec879a5`, `6b84835` (= v0.37.10) |
| NEAT-AI #4208 | CLOSED / COMPLETED | NEAT-AI #4254; follow-ups #4271, #4269, #4270 | `89bd685`; `e9ea156`, `bdddbb5`, `c46bfa0` |
| Forests #160 | CLOSED / COMPLETED | Forests #175 | `1f542e5` |
| Lamarck #301 | CLOSED / COMPLETED | Lamarck #316 | `b65aec4` |
| Rebase #150 | CLOSED / COMPLETED | Rebase #160 | `e1c6bd5` |
| Ockham #304 | CLOSED / COMPLETED | Ockham #326 (no `closedBy` link) | `c18d447` |
| Discovery #2590 | CLOSED / COMPLETED | Discovery #2605 | `434ed5b` |
| Backpropagation #220 | CLOSED / NOT_PLANNED | none, by design | n/a |

NEAT-AI #4266 was closed on 2026-12-15 by a bot "Already Complete" comment
citing `bdddbb5` / #4269; it has no dedicated PR.

Backpropagation #220 is not planned because backpropagation is not a
structural producer. The owner triage comment on #909 says it changes weights
and biases only, never topology, and that removing zeroed synapses stays with
Ockham. The source at Backpropagation `39ff513` agrees:

- `README.md:531` says it "moves values rather than topology", and
  `README.md:545-547` says `validate::TrainedTopology` pins the source
  creature's neuron and synapse counts, so the check proves training preserved
  the topology.
- No `compact_creature`, `prune_*` or `cleanup_creature` call exists in `src`,
  and no non-test code edits a creature's neurons or synapses.
- NEAT-AI's in-process backprop commit is finalised by #4270
  (`finaliseExactZero` in
  `src/architecture/training/TrainingTeardown.ts`).

## 3. First core release containing #908

The fix is `692f1c5`. `compare/v0.34.0...692f1c5` is `identical` and
`compare/v0.33.0...692f1c5` is `ahead 1`, so the first release is **v0.34.0**.
The narrow `exactZero` mode (#967) first ships in v0.38.1 (`83b97ed`). The
first NEAT-AI release with a #908 bundle is v9.1.4 (`e9ea156`, `neatCore.rev`
`8de7623`, core v0.38.0); that `>= 9.1.4` JSR requirement is inferred from tag
order, and its presence on JSR was not verified. Section 9 verifies it.

Resolved pins at each consumer's `Develop` head:

| Consumer | Resolved core | Includes #908 |
| --- | --- | --- |
| NEAT-AI | `83b97ed` (v0.38.1), `deno.json:6-10` | yes |
| Backpropagation | v0.44.0, `backpropagation/Cargo.toml:31` | yes |
| Discovery | v0.38.0, `Cargo.toml:20` | yes |
| Forests | v0.40.0, `forests/Cargo.toml:41` | yes |
| Lamarck | v0.44.2, `lamarck/Cargo.toml:34` | yes |
| Ockham | v0.43.0, `ockham/Cargo.toml:28` | yes |
| Rebase | v0.40.0, `rebase/Cargo.toml:29` | yes |
| scorer | v0.39.0, `rust_scorer/Cargo.toml:84` | yes |
| Predict (Rust) | v0.30.2, `Cargo.toml:27` | no (35 commits behind) |
| Predict (parity harness) | JSR NEAT-AI 7.0.48, `parity/deno.json:5` | no |
| Examples | JSR NEAT-AI 8.0.4 (core v0.30.2), `deno.json:30` | no |
| Refinery (parity harness) | JSR NEAT-AI 7.0.16, `parity/deno.lock:13` | no |
| Explore, Snapshot | no core dependency | n/a |

Predict and Refinery resolve a pre-#908 core but are read-only for creatures
(section 4). Examples is the exception: it produces creatures on a pre-#908
core.

## 4. Producer audit

| Repository | Role | Evidence | Covered by shared finalisation |
| --- | --- | --- | --- |
| Refinery `6627c18` | Read-only (corpus transformer) | `README.md` scope; `docs/compaction-audit.md`; `parity/evolve_dir.ts:85-99` writes no creature | n/a |
| Explore `1c6e163` | Read-only (static viewer) | `README.md`; `docs/shared/snapshot_loader.js` only parses | n/a |
| scorer `5a7e1b7` | Read-only scorer | `compact_creature` only in `rust_scorer/src/bin/compaction_bench.rs:36,205` and `compaction_parity.rs:617-620` | n/a |
| Predict `ff3142b` | Read-only scorer | `src/engine.rs:42-43` parses and compiles only; writes predictions | n/a |
| Snapshot `1f52c48` | Data only | `README.md`: no compaction; data produced upstream | n/a |
| Examples `ffa9624` | Producer (demo artefacts) | see below | **No** |
| NEAT-AI, Forests, Lamarck, Rebase, Ockham, Discovery, Backpropagation | Producers (or, for Backpropagation, weights only) | their own dependency issues in section 2 | Yes, per those issues |

Snapshot's published creature (`meta.discoveryVersion` 0.74.382) holds 346
exact-zero-weight synapses, all typed IF role edges (186 `negative`, 160
`positive`, none `-0.0`). Every one is the sole edge of its role into its IF
target, which is the semantically required zero that #909 allows, not
redundant residue. A further 16 synapses have `0 < |w| < 1e-7`.

NEAT-AI-Examples is **not covered**. Only `neuron_pruning/neuron_pruning.ts`
(`:51,473`) calls shared core (`foldTracedConstantsIndexed`). The local
topology producers have no `compact`, `compactCreature` or `finaliseExactZero`
call:

- `synthetic_synapse/synthetic_synapse_example.ts:311-337` adds weight-0
  synthetic edges, then `:352-375` removes those under a threshold with
  `disconnect`; the champion goes to `champion.json` (`:688-690`).
- `crossover/crossover_example.ts:419-598` blends shared-edge weights
  `(a+b)/2` (`:563`), which can cancel to exact 0; offspring are written
  (`:752-765`) after only `Creature.fromJSON` and `validate()`.
- `crispr_injection/crispr_injection.ts:307-384` grafts a gene locally and
  writes the result (`:715-752`).
- `discovery_at_scale/discovery_at_scale.ts:263-325` zeroes incoming weights of
  dormant neurons deliberately, as fixture construction.

All NEAT-AI calls there run on JSR 8.0.4, whose core is v0.30.2 (pre-#908).
No zero-edge issue exists in NEAT-AI-Examples (`gh issue list` finds only #899,
the earlier compaction audit). This run's GitHub writes are confined to
NEAT-AI-core, so one could not be filed from here. It must be filed in
`stSoftwareAU/NEAT-AI-Examples` before #909 closes, per the tracker's own rule.

## 5. WASM / native parity

`.github/workflows/wasm-bundle.yml` runs, before the per-commit release is
published: `scripts/check_wasm_arch_parity.ts` (`:198`),
`scripts/check_wasm_prune_parity.ts` on wasm32 and wasm64 (`:216-217`), and
`scripts/check_wasm_compact_parity.ts` on wasm32 and wasm64 (`:231-232`). The
compaction golden `neat-core/tests/golden/compact_wasm_parity.json` holds 118
cases, 10 of them `exactZero`; native tests read the same file
(`neat-core/tests/compact_creature_json.rs`).

The latest `wasm-bundle.yml` run on Develop is
[49610738043](https://github.com/stSoftwareAU/NEAT-AI-core/actions/runs/49610738043)
at `b63daf4`: success, with the pruning, compaction and numeric parity steps
all passing. NEAT-AI's pinned bundle (`83b97ed`) came from run 49155400028,
where the same steps passed.

Not verified: whether NEAT-AI's `assetSha256` (`a5007258…`) equals the release's
`.sha256` sidecar. `gh release download` returned `Forbidden` in this sandbox.
Section 9 verifies the match through the asset's GitHub-computed digest.

## 6. Core regression guard added for #909

`neat-core/tests/zero_edge_acceptance.rs` maps the issue's fixture list to
tests:

| Fixture | Test |
| --- | --- |
| Signed zero | `positive_and_negative_zero_edges_are_removed_identically`, `json_abi_returns_the_same_creature_as_the_native_entry_point` |
| Near-zero effective precision | `tiny_nonzero_edge_is_kept_by_safe_mode_and_removed_only_by_aggressive`, `f32_underflow_weights_never_become_a_zero_weight_edge` |
| Same-edge cancellation | `cancelling_duplicate_rows_are_refused_rather_than_merged_to_zero` (refused with `CleanupError::InexactMerge`) |
| IF negative, positive, condition and last role | `zero_if_role_edges_are_removed_while_each_role_keeps_a_real_edge`, `the_last_zero_edge_of_each_if_role_stays` |
| MIN/MAX aggregate counterexamples | `an_exact_zero_into_minimum_and_maximum_stays` |
| Constant and multi-hop orphan cascades | `a_zero_edge_that_strands_a_constant_removes_it_with_its_edges`, `a_multi_hop_orphan_chain_is_removed_in_one_call_and_shared_upstream_survives` |
| Cache invalidation | `score_components_follow_the_compacted_creature_and_stale_memetic_is_cleared` |
| Actual scorer fitness | `compaction_raises_the_score_by_exactly_the_complexity_penalty_removed`, `removing_only_zero_edges_raises_the_score_by_a_tenth_of_growth_per_synapse` (via `neat_core::score::calculate_score`) |

Repeat compaction being a no-op and no fabricated edges are asserted for every
fixture by the shared `assert_acceptance` helper.

`neat-core/tests/compact_no_zero_manufacture.rs`, test
`every_remaining_public_rewrite_manufactures_no_zero_edge`, extends the #908
invariant to every remaining public rewrite. It found two sources of
manufactured exact-zero edges, each fed by a `±0.0` relay edge or an
underflowing product:

- (a) The IDENTITY splice (`Engine::plan_splice` in
  `neat-core/src/prune_cleanup.rs`), reached through `simplify_creature`,
  `prune_synapse`, `cleanup_creature_with` with `splice_identity` and the JSON
  `simplify` mode. Fixed by declining the splice when a rewired or IF
  support-edge weight is exactly zero.
- (b) `collapse_identity_target` (`neat-core/src/compact_identity_target.rs`),
  which has its own bypass loop. It now refuses with
  `IdentityTargetError::Invalid` when a bypass product is exactly zero or a
  merge would cancel an existing parallel edge to exactly zero. Tests in
  `neat-core/tests/compact_identity_target.rs`:
  `refuses_a_bypass_whose_relay_edge_is_negative_zero`,
  `refuses_a_bypass_whose_product_underflows_to_zero` and
  `refuses_a_bypass_that_cancels_a_parallel_edge_to_exactly_zero`, with
  controls `merges_a_parallel_edge_when_the_sum_is_not_zero` and
  `adds_a_new_edge_when_the_product_is_not_zero`.

Both are safe refusals, which the issue prefers to fabricating topology.

Primitives not swept, and why:

- `fold_traced_constants` (direct), `fold_observed_constants`,
  `score_observed_constants`, `flatten_corpus_decided_ifs`,
  `score_dominated_aggregate_inputs`, `delete_smooth_synapse` and
  `score_smooth_synapse_deletions` need traces, a corpus or a range table.
- `merge_affine_target`, `substitute_constant_target` and `ablate_mean_target`
  take a host-chosen target and value.
- `squash_trial` performs no weight rewrite.
- `graft_*` take host-chosen weights (the #160 / #893 producer helper is
  `redundant_zero_role_edges`).
- `discovery_compensation` is row operations only.
- The `traceDependent` and variants JSON modes need recorded traces.

## 7. Open items before closure

- File the zero-edge producer issue in `stSoftwareAU/NEAT-AI-Examples`
  (section 4). This run's `gh` guard allows writes to NEAT-AI-core only, so the
  issue below is a draft for an operator to file unchanged, then link from
  #909:

  > **Title:** Finalise demo creatures through shared core compaction
  > (zero-edge prevention, stSoftwareAU/NEAT-AI-core#909)
  >
  > The topology producers here write creatures without the shared Safe
  > finalisation from NEAT-AI-core #908: `synthetic_synapse_example.ts`
  > (weight-0 synthetic edges), `crossover_example.ts` (`(a+b)/2` can cancel to
  > exact 0) and `crispr_injection.ts` (local graft). Move the NEAT-AI pin to a
  > release whose core is v0.34.0 or later. Pass every creature these demos
  > write or promote through NEAT-AI's binding of core `compact_creature` (Safe
  > mode) before scoring or export. Do not add a local zero-edge filter.
  > Acceptance: no demo output keeps a redundant exact-zero synapse, and a second
  > Safe compaction of each output is a no-op. `discovery_at_scale.ts` zeroes
  > weights deliberately as a fixture and is out of scope.
- Private consumers validate separately. No private data was read here (none
  of the fourteen repositories is private), and nothing from a private
  consumer goes into this record or the tracker. Each private consumer runs the
  check in its own environment against the core tag it pins:
  1. `cargo test -p neat-core --test zero_edge_acceptance --test
     compact_no_zero_manufacture` at that tag. The tag must include this
     guard. These tests use public synthetic fixtures only.
  2. Pass each creature it commits through `compact_creature` with
     `CompactOptions::default()` (Safe). Then pass the result again and require
     `CompactOutcome::NoOp`.
  3. Report only pass/fail, the pinned tag and the counts of removed
     synapses and neurons. Never report creature JSON, weights or corpus data.

  No private consumer has reported here yet.
- Consumer pins moving to a post-#908 release (Predict, Examples, Refinery's
  harness) is per-repository family-sync work.
- The bundle digest (through GitHub's asset digest, not the `.sha256`
  sidecar, which is still refused here) and JSR availability of NEAT-AI
  v9.1.4+ were verified on 2026-12-16 (section 9).

## 8. Re-verification at core `f0f94ce` (v0.44.9)

Re-checked on 2026-12-15 by `gh` API reads, after the guard in section 6 merged
as `6e066e9` (core #989). Nothing in sections 2 to 7 changed:

- Core `Develop` is at `f0f94ce`, released as v0.44.9.
  `cargo test -p neat-core --test zero_edge_acceptance --test
  compact_no_zero_manufacture` at that head: 13 and 4 passed.
- `wasm-bundle.yml` run
  [49654132837](https://github.com/stSoftwareAU/NEAT-AI-core/actions/runs/49654132837)
  at `f0f94ce`: success.
- All eleven issues in section 2 are still closed; Backpropagation #220 is
  still `NOT_PLANNED`.
- Pins are unchanged: NEAT-AI (`456a319`) still pins `neatCore.rev`
  `83b97ed`; Predict (`ff3142b`) still pins v0.30.2; Refinery (`6627c18`)
  still asks for JSR NEAT-AI `^7.0.16`; Examples (`ffa9624`) still pins JSR
  NEAT-AI 8.0.4.
- Examples is still not covered. `crossover/crossover_example.ts`,
  `synthetic_synapse/synthetic_synapse_example.ts` and
  `crispr_injection/crispr_injection.ts` at `ffa9624` still have no `compact`
  or `finaliseExactZero` call, and `gh issue list` in NEAT-AI-Examples (search
  `909 in:body` and `zero-edge`) still finds no zero-edge issue.

Routing for the open Examples item: the owning repository is
`stSoftwareAU/NEAT-AI-Examples`, on the basis of section 4. On 2026-12-15 this
run tried to file the section 7 draft there with `gh issue create`. The
repository's `permissions` grant `push` and `triage`, but the run's write guard
refused the call (`WRITE_REPO_BLOCKED`, allowlist `stsoftwareau/neat-ai-core`),
so no issue exists yet. Examples `Develop` is still at `ffa9624`, so the draft
is still accurate. An operator files it unchanged with the worker's
`route-issue` command and links it from #909.

Private consumers: none of the seven repositories in
`scripts/downstream-consumers.txt` is private (`gh api` reports
`private=false` for each), and no private consumer is named in #909 or visible
to this run. The private-consumer check in section 7 therefore cannot run here.
It stays with each private consumer, and none has reported.

The items in section 7 remain open, so #909 stays open.

## 9. Re-verification at core `8bfec6f` (v0.44.11), 2026-12-16

Re-checked by `gh` API reads and one JSR metadata read. This closes the two
items sections 3 and 5 left unverified:

- **Bundle digest.** NEAT-AI `Develop` (`456a319`, v9.1.24) pins
  `neatCore.rev` `83b97ed` with `memoryModel` `wasm64` and `assetSha256`
  `a500725878b2f7ad44601befb57b3ae1a9246b0210a8d449e9a01bd56c9248c0`. The
  release `wasm-bundle-83b97ed77311c8b90d9f03fbc678f157a66cd9c4` asset
  `wasm_activation-wasm64-pkg.tar.gz` (asset id 876138800) has the
  GitHub-computed digest `sha256:a500725878b2f7ad44601befb57b3ae1a9246b0210a8d449e9a01bd56c9248c0`
  (`gh api repos/stSoftwareAU/NEAT-AI-core/releases/assets/876138800 --jq .digest`).
  The pin matches the published bundle. Downloading the asset bytes or the
  `.sha256` sidecar is still refused (`Forbidden`) in this sandbox, so the
  digest is GitHub's, not one computed here.
- **JSR availability.** `https://jsr.io/@stsoftware/neat-ai/meta.json` lists
  `9.1.4` (created 2026-12-13T19:38Z) and reports `latest` `9.1.24`. NEAT-AI
  tag `v9.1.4` resolves to `e9ea156`, the commit section 3 names. A consumer can
  therefore resolve a post-#908 NEAT-AI from JSR.
- **Guard.** `cargo test -p neat-core --test zero_edge_acceptance --test
  compact_no_zero_manufacture` at `8bfec6f`: 13 and 4 passed.
  `wasm-bundle.yml` run
  [49673341070](https://github.com/stSoftwareAU/NEAT-AI-core/actions/runs/49673341070)
  at `8bfec6f`: success.
- **Pins and producers unchanged.** Predict (`ff3142b`) still pins core
  v0.30.2; Refinery `Develop` is still `6627c18`; Examples `Develop` is still
  `ffa9624` and pins JSR NEAT-AI 8.0.4. NEAT-AI-Examples still has no
  zero-edge issue: its newest issue is #899 (closed), the earlier compaction
  audit.

Two items in section 7 stay open, and neither can be done from NEAT-AI-core:
the NEAT-AI-Examples producer issue (draft in section 7, to be filed with the
worker's `route-issue` command) and the private-consumer validation. #909 stays
open.
