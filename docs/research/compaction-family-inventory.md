# Compaction family source and dependency inventory (Issue #776)

This is a dated, reproducible source snapshot for the
[legacy compaction baseline](compaction-baseline.md), inspected on 2026-11-26.
It records dependencies and confirmed implementation boundaries across the 14
public family repositories. It is **not** the exhaustive test-to-rule matrix,
a claim of whole-family compatibility, or acceptance of #776. No pins or
production implementations are changed by this inventory.

The [merged consumer audit supplement](#merged-consumer-audit-evidence-2026-11-30)
below records later evidence without replacing this frozen source snapshot.

## Frozen source revisions

Source links below resolve to these revisions, not moving branch heads. NEAT-AI
stays at the legacy capture revision even when newer commits exist.

| Repository | Inspected revision |
|---|---|
| [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI/tree/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab) | `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab` |
| [NEAT-AI-Backpropagation](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/tree/947cbb5412156e229ed2e0d34142aa18ff2f9760) | `947cbb5412156e229ed2e0d34142aa18ff2f9760` |
| [NEAT-AI-Discovery](https://github.com/stSoftwareAU/NEAT-AI-Discovery/tree/08f1f51357e10134e3da0e61d1f56354260429ee) | `08f1f51357e10134e3da0e61d1f56354260429ee` |
| [NEAT-AI-Examples](https://github.com/stSoftwareAU/NEAT-AI-Examples/tree/b8b2d87a43e54a7837baace267c10d8fde81f9a5) | `b8b2d87a43e54a7837baace267c10d8fde81f9a5` |
| [NEAT-AI-Explore](https://github.com/stSoftwareAU/NEAT-AI-Explore/tree/98376b4443b58c2e5922e24d7466f8f3943cdea6) | `98376b4443b58c2e5922e24d7466f8f3943cdea6` |
| [NEAT-AI-Forests](https://github.com/stSoftwareAU/NEAT-AI-Forests/tree/a41c1b71bc881b4a3e0dccaff5c66469c4619665) | `a41c1b71bc881b4a3e0dccaff5c66469c4619665` |
| [NEAT-AI-Lamarck](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/tree/f8f8f78032fb32a7567638aaa0382b65c7db9931) | `f8f8f78032fb32a7567638aaa0382b65c7db9931` |
| [NEAT-AI-Ockham](https://github.com/stSoftwareAU/NEAT-AI-Ockham/tree/febc59d836bcb165e99aaa149a13f52bdcad431e) | `febc59d836bcb165e99aaa149a13f52bdcad431e` |
| [NEAT-AI-Predict](https://github.com/stSoftwareAU/NEAT-AI-Predict/tree/a973b7b7a8d7dd839e27ee7b27b908d20409d050) | `a973b7b7a8d7dd839e27ee7b27b908d20409d050` |
| [NEAT-AI-Rebase](https://github.com/stSoftwareAU/NEAT-AI-Rebase/tree/b2e1e983d2597647406c26acc5be43a8a3da2f40) | `b2e1e983d2597647406c26acc5be43a8a3da2f40` |
| [NEAT-AI-Refinery](https://github.com/stSoftwareAU/NEAT-AI-Refinery/tree/52e30c24bfcd253d6b2898512fd9f8d7fa4955fb) | `52e30c24bfcd253d6b2898512fd9f8d7fa4955fb` |
| [NEAT-AI-Snapshot](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/tree/bf8eb5445d78812fecb1d6d4a721ce42fdc874d0) | `bf8eb5445d78812fecb1d6d4a721ce42fdc874d0` |
| [NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core/tree/f055a8b7067c52e988154b96a55c52d820b4b317) | `f055a8b7067c52e988154b96a55c52d820b4b317` |
| [NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer/tree/a164969ac4d96ff39eace7086ad22c0538d95705) | `a164969ac4d96ff39eace7086ad22c0538d95705` |

## Declared dependencies and lockfile resolutions

The native declarations below are in the indicated crate's `Cargo.toml`; the
resolved revision is the `neat-core` package source in the repository's root
`Cargo.lock`. A tag declaration alone is not resolution evidence. These pins
were read, not upgraded, and their compatibility with a future compactor has
not been tested. Links to manifests and locks use the snapshot above.

| Consumer | Manifest | Declared core tag | Locked core revision |
|---|---|---|---|
| NEAT-AI-Backpropagation | [backpropagation/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/blob/947cbb5412156e229ed2e0d34142aa18ff2f9760/backpropagation/Cargo.toml) | `v0.23.4` | [`e86c342e72e85172b2f9e557329aca3b15bf5229`](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/blob/947cbb5412156e229ed2e0d34142aa18ff2f9760/Cargo.lock) |
| NEAT-AI-Forests | [forests/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Forests/blob/a41c1b71bc881b4a3e0dccaff5c66469c4619665/forests/Cargo.toml) | `v0.23.7` | [`3759355634b1cabc8034cd76df5dbd44a867d18c`](https://github.com/stSoftwareAU/NEAT-AI-Forests/blob/a41c1b71bc881b4a3e0dccaff5c66469c4619665/Cargo.lock) |
| NEAT-AI-Lamarck | [lamarck/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/blob/f8f8f78032fb32a7567638aaa0382b65c7db9931/lamarck/Cargo.toml) | `v0.23.7` | [`3759355634b1cabc8034cd76df5dbd44a867d18c`](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/blob/f8f8f78032fb32a7567638aaa0382b65c7db9931/Cargo.lock) |
| NEAT-AI-Ockham | [ockham/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/Cargo.toml) | `v0.23.7` | [`3759355634b1cabc8034cd76df5dbd44a867d18c`](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/Cargo.lock) |
| NEAT-AI-Predict | [Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Predict/blob/a973b7b7a8d7dd839e27ee7b27b908d20409d050/Cargo.toml) | `v0.22.16` | [`58b8842066d9a1b640c4ba9551074f4432fb891f`](https://github.com/stSoftwareAU/NEAT-AI-Predict/blob/a973b7b7a8d7dd839e27ee7b27b908d20409d050/Cargo.lock) |
| NEAT-AI-Rebase | [rebase/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Rebase/blob/b2e1e983d2597647406c26acc5be43a8a3da2f40/rebase/Cargo.toml) | `v0.23.7` | [`3759355634b1cabc8034cd76df5dbd44a867d18c`](https://github.com/stSoftwareAU/NEAT-AI-Rebase/blob/b2e1e983d2597647406c26acc5be43a8a3da2f40/Cargo.lock) |
| NEAT-AI-scorer | [rust_scorer/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-scorer/blob/a164969ac4d96ff39eace7086ad22c0538d95705/rust_scorer/Cargo.toml) | `v0.23.7` | [`3759355634b1cabc8034cd76df5dbd44a867d18c`](https://github.com/stSoftwareAU/NEAT-AI-scorer/blob/a164969ac4d96ff39eace7086ad22c0538d95705/Cargo.lock) |

Predict additionally declares `version = "0.22"`. Forests also declares
`neat-ai-rebase` at `v0.1.13`; its lock resolves that package to
`b2e1e983d2597647406c26acc5be43a8a3da2f40`. Its one locked core source is
`v0.23.7`; do not independently repin the two crates without checking their
shared creature types.

| Consumer / boundary | Manifest evidence | Recorded resolution |
|---|---|---|
| NEAT-AI | [deno.json](https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/deno.json) | `neatCore.ref = Develop`, revision `1d44889e405e4e0cfb553321b44cc39e7d771f5f`, memory model `wasm64`; see artifact check below |
| NEAT-AI-Examples | [deno.json](https://github.com/stSoftwareAU/NEAT-AI-Examples/blob/b8b2d87a43e54a7837baace267c10d8fde81f9a5/deno.json) | `@stsoftware/neat-ai@7.0.62`; root `deno.lock` resolves `7.0.62` |
| NEAT-AI-Predict | [parity/deno.json](https://github.com/stSoftwareAU/NEAT-AI-Predict/blob/a973b7b7a8d7dd839e27ee7b27b908d20409d050/parity/deno.json) | Parity oracle `@stsoftware/neat-ai@7.0.48`; `parity/deno.lock` resolves `7.0.48` |
| NEAT-AI-Refinery | [parity/deno.json](https://github.com/stSoftwareAU/NEAT-AI-Refinery/blob/52e30c24bfcd253d6b2898512fd9f8d7fa4955fb/parity/deno.json) | Parity oracle `@stsoftware/neat-ai@^7.0.16`; `parity/deno.lock` resolves `7.0.16` |
| NEAT-AI-core | [wasm-bench/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-core/blob/f055a8b7067c52e988154b96a55c52d820b4b317/wasm-bench/Cargo.toml) | Local path `../neat-core`; internal workspace packaging, no external family revision |
| NEAT-AI-Discovery | [Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Discovery/blob/08f1f51357e10134e3da0e61d1f56354260429ee/Cargo.toml) | No direct core dependency declared in this manifest |
| NEAT-AI-Refinery | [refinery/Cargo.toml](https://github.com/stSoftwareAU/NEAT-AI-Refinery/blob/52e30c24bfcd253d6b2898512fd9f8d7fa4955fb/refinery/Cargo.toml) | Corpus primitives; no direct core dependency declared in this manifest |
| NEAT-AI-Explore | [deno.json](https://github.com/stSoftwareAU/NEAT-AI-Explore/blob/98376b4443b58c2e5922e24d7466f8f3943cdea6/deno.json) | Browser visualisation/tooling imports; no NEAT-AI library import declared here |
| NEAT-AI-Snapshot | [README.md](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/blob/bf8eb5445d78812fecb1d6d4a721ce42fdc874d0/README.md) | Published creature snapshot data, rather than a library dependency pin |

The JSR resolutions above were read from the named lockfiles. They do not
identify the JSR package's transitive core artifact revision; that requires a
separate package/artifact inspection. The absence of a direct dependency in
one manifest is not proof of no indirect consumer.

NEAT-AI's declared artifact SHA-256 is
`abc296af6cc505a20de84a81afef0df4b44a512aeaf7548be344bafeabbead7a`.
Running its existing `./build.sh --verify-only` with Deno available passed:
`wasm_activation/pkg` matched the declared core revision and the binary memory
model was `wasm64`. This verifies the frozen vendored baseline; it does not
verify a new release artifact or the consumers' future cutover.

## Confirmed callers and implementation boundaries

The [Ockham targeted-collapse assertion map](compaction-ockham-collapse-assertions.md)
records seven original tests, 27 explicit assertion calls and the differences
between its requested-neuron contract and existing core chain/cleanup APIs.
It also records execution of those seven unchanged tests at Ockham's original
core dependency. The comparison with the new core API remains a static contract
inventory, not an executed consumer parity result.

The table follows source paths and distinguishes graph rewriting from scoring,
candidate construction, serialization and visualisation. It is an inspected
subset, not a guarantee that every indirect caller has been found.

| Repository / source | Confirmed boundary and migration implication |
|---|---|
| NEAT-AI [src/Creature.ts](https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/src/Creature.ts) | `compact` / `compactVariants` enter the legacy `src/compact/CompactCreature.ts` engine. Fine-tuning, synthetic-synapse removal and training use candidates; trace-dependent cleanup and evolution simplification remain separate entrypoints listed in the baseline. |
| NEAT-AI-Ockham [ockham/src/run.rs](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/run.rs) | The exact pre-pass calls `canonical::canonicalise`; `canonical.rs` owns fixed-point zero-edge and identity cleanup. Baseline scoring follows this pre-pass. |
| NEAT-AI-Ockham [ockham/src/collapse.rs](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/collapse.rs) | Identity rewrite candidate with typed-edge, aggregate, self-loop and cost guards; `sweep.rs` calls it. Uses `ablation::cleanup_cascade`, also used by approximate merge/ablation paths. The guards and caller acceptance must survive extraction. |
| NEAT-AI-Ockham [ockham/src/prune.rs](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/prune.rs) | Neuron, group and synapse prune requests already call core `prune_neuron` / `prune_synapse`. This existing delegation does not retire `canonical.rs`, `collapse.rs` or the ablation cleanup implementation. |
| NEAT-AI-Ockham [ockham/src/cascade.rs](https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/cascade.rs) | Estimates removal effects; not the graph rewrite implementation. Keep ranking/estimation separate from candidate construction. |
| NEAT-AI-Rebase [rebase/src/adapter.rs](https://github.com/stSoftwareAU/NEAT-AI-Rebase/blob/b2e1e983d2597647406c26acc5be43a8a3da2f40/rebase/src/adapter.rs) | The engine imports adapter `apply`; an `OckhamRemoval` dispatches to `ockham::apply`. This is a live replay path, not only a test helper. |
| NEAT-AI-Rebase [rebase/src/ockham.rs](https://github.com/stSoftwareAU/NEAT-AI-Rebase/blob/b2e1e983d2597647406c26acc5be43a8a3da2f40/rebase/src/ockham.rs) | Own identity collapse and mean ablation call own `cleanup_cascade`. Collapse rejects typed edges, aggregate targets and self-loops, clears memetic state, merges bypass edges, sorts and validates. Cleanup removes dead non-output neurons and folds inputless hidden constants, refusing aggregate/typed cases. Record its own contract before delegation. |
| NEAT-AI-Forests [forests/src/enhancements.rs](https://github.com/stSoftwareAU/NEAT-AI-Forests/blob/a41c1b71bc881b4a3e0dccaff5c66469c4619665/forests/src/enhancements.rs) | Uses Rebase `PatchLog` and patch conversion to publish accepted enhancements. The `engine::rebase` call in `run.rs` is inside its test module, not evidence that production Forests invokes Rebase identity cleanup. The dependency still creates a compile/format coupling. |
| NEAT-AI-Discovery [src/analysis/remove_neuron_constant_promotion.rs](https://github.com/stSoftwareAU/NEAT-AI-Discovery/blob/08f1f51357e10134e3da0e61d1f56354260429ee/src/analysis/remove_neuron_constant_promotion.rs) | Ranks structural/measured constant-neuron removal candidates. Structural flags and recorded-activation bias-fold acceptance are distinct. Candidate generation must not be labelled whole-creature exact compaction. |
| NEAT-AI-Discovery [src/analysis/candidate_compression/identity.rs](https://github.com/stSoftwareAU/NEAT-AI-Discovery/blob/08f1f51357e10134e3da0e61d1f56354260429ee/src/analysis/candidate_compression/identity.rs) | Groups proposed synapses into an added IDENTITY neuron and coordinated operations, subject to discounted gain. This constructs proposals; it is not removal of an existing identity neuron. |
| NEAT-AI-Examples [synthetic_synapse/synthetic_synapse_example.ts](https://github.com/stSoftwareAU/NEAT-AI-Examples/blob/b8b2d87a43e54a7837baace267c10d8fde81f9a5/synthetic_synapse/synthetic_synapse_example.ts) | `pruneCreature` disconnects only recorded synthetic edges whose absolute weight is below a threshold; the training example calls it. This is threshold pruning, not an algebraic equivalence guarantee. Its existing example tests cover membership and negative-threshold refusal. |
| NEAT-AI-Examples [stock_market/stock_market.ts](https://github.com/stSoftwareAU/NEAT-AI-Examples/blob/b8b2d87a43e54a7837baace267c10d8fde81f9a5/stock_market/stock_market.ts) | The seed factory delegates to `Creature.forDataset`; the MNIST factory does likewise. Their comments about constant-input pruning do not establish another local graph cleanup implementation. |
| NEAT-AI-Backpropagation [backpropagation/src/train.rs](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/blob/947cbb5412156e229ed2e0d34142aa18ff2f9760/backpropagation/src/train.rs) | `compact_best` is the result of `checked_json_pretty`: serialization of the trained incumbent, not evidence of topology compaction. |
| NEAT-AI-Lamarck [lamarck/src/tags.rs](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/blob/f8f8f78032fb32a7567638aaa0382b65c7db9931/lamarck/src/tags.rs) | `serialize_creature_with_meta_compact` removes JSON whitespace while preserving values and metadata. Do not migrate it as a graph algorithm. |
| NEAT-AI-scorer [rust_scorer/src/stream_io.rs](https://github.com/stSoftwareAU/NEAT-AI-scorer/blob/a164969ac4d96ff39eace7086ad22c0538d95705/rust_scorer/src/stream_io.rs) | `compact_pending_if_needed` moves buffered input values; it is stream-buffer maintenance, not neuron removal. |
| NEAT-AI-Predict [src/engine.rs](https://github.com/stSoftwareAU/NEAT-AI-Predict/blob/a973b7b7a8d7dd839e27ee7b27b908d20409d050/src/engine.rs) | Parses/compiles creatures and activates rows via `CompiledNetwork::activate_into`. This is an inference dependency that needs compatibility evidence, not a demonstrated compaction caller. |
| NEAT-AI-Refinery [refinery/src/lib.rs](https://github.com/stSoftwareAU/NEAT-AI-Refinery/blob/52e30c24bfcd253d6b2898512fd9f8d7fa4955fb/refinery/src/lib.rs) | Defines fixed-width corpus reading, writing and transformations. Its TS parity dependency must be recorded separately from native graph rewriting. |
| NEAT-AI-Explore [docs/shared/aggregated_graph_model.js](https://github.com/stSoftwareAU/NEAT-AI-Explore/blob/98376b4443b58c2e5922e24d7466f8f3943cdea6/docs/shared/aggregated_graph_model.js) | Collapses observation families and low-impact nodes into a display model; `subgraph_model.js` compacts display layers. These are visualisation operations, not evidence of a creature rewrite passed to a scorer. |
| NEAT-AI-Snapshot [README.md](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/blob/bf8eb5445d78812fecb1d6d4a721ce42fdc874d0/README.md) | Publishes `docs/snapshot.json.gz` for consumers such as Explore. Artifact-format acceptance is separate from implementing a compaction engine. |
| NEAT-AI-core [neat-core/src/lib.rs](https://github.com/stSoftwareAU/NEAT-AI-core/blob/f055a8b7067c52e988154b96a55c52d820b4b317/neat-core/src/lib.rs) | Exports existing pruning/cleanup APIs and JSON adapters. Reuse the documented pruning contracts; do not silently equate them with every legacy whole-creature policy. |

## Merged consumer audit evidence (2026-11-30)

Four closed consumer issues have merged audit records documenting that no local
compaction implementation needed replacement. The records below were read at
their **merge commits**, and their PR states and final-head workflow runs were
checked on 2026-11-30. This reconciles existing evidence; it is not a fresh
exhaustive audit of today's consumer source or a local rerun of their suites.
The linked audits remain the owners of their detailed path/symbol inventories.

| Consumer and closed issue | Merged evidence | Recorded boundary and limits |
|---|---|---|
| Backpropagation [#217](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/217) | [PR #218](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/pull/218); [audit at `50e6965`](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/blob/50e69652fa00ed352987c07c122e7ae302d5d3cb/docs/audit/issue-217-shared-compaction.md) | Value-only training, topology/output validation and serialization paths; no local compactor to switch. The PR also updates dependency pins and adds a mutex around existing scorer-boundary tests, so it is **not documentation-only**. It does not establish compaction performance or a separate serialized-creature parity comparison. |
| Refinery [#89](https://github.com/stSoftwareAU/NEAT-AI-Refinery/issues/89) | [PR #90](https://github.com/stSoftwareAU/NEAT-AI-Refinery/pull/90); [audit at `396c78b`](https://github.com/stSoftwareAU/NEAT-AI-Refinery/blob/396c78b7cb895507a5c61b26ff2b59ee13acfdef/docs/compaction-audit.md) | Corpus transforms, buffer movement and filesystem cleanup are not graph compaction. The evolution harness delegates to NEAT-AI; absence of a local rewrite does not establish upstream compaction, score or serialization acceptance. |
| Explore [#680](https://github.com/stSoftwareAU/NEAT-AI-Explore/issues/680) | [PR #681](https://github.com/stSoftwareAU/NEAT-AI-Explore/pull/681); [audit at `7fc1443`](https://github.com/stSoftwareAU/NEAT-AI-Explore/blob/7fc1443a231b93dacbd4c13b0f8d0390e5ab7761/docs/archive/compaction-audit-680.md) | Aggregation, Sankey, DAG and subgraph reduction produce display models. The audit includes storage/export-sink review and finds no creature rewrite installed or exported. Its viewer scores are not candidate fitness acceptance. |
| Snapshot [#56](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/issues/56) | [PR #57](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/pull/57); [audit at `b82c67b`](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/blob/b82c67b95f5a03e3fab3bb721953da719411ac81/docs/audits/compaction-audit.md) | Static data and publishing, with no runtime compactor or runtime test suite. Discovery owns the producer and retains its separate [#2586](https://github.com/stSoftwareAU/NEAT-AI-Discovery/issues/2586) gate. The audit's graph counts describe its dated snapshot, not later daily replacements. |

Workflow evidence is tied to the **PR head**, which differs from the squash
merge commit in the table above. All returned runs for each listed head were
completed successfully; the representative links identify the relevant gate,
not a claim that all four repositories run the same tests.

| Consumer | Final PR head checked | Representative successful workflow |
|---|---|---|
| Backpropagation | `584e4eaee692c0e5fdf1f9b2c4851812224f877a` | [CI](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/actions/runs/45941622199) |
| Refinery | `3d1740c338002a41dfd8ff5026334becfe06245e` | [Cargo Quality](https://github.com/stSoftwareAU/NEAT-AI-Refinery/actions/runs/45810749715) |
| Explore | `1e7f98c9ab83078ad3755ad10849fbc67ad8b00f` | [Deno Quality](https://github.com/stSoftwareAU/NEAT-AI-Explore/actions/runs/45883938994) |
| Snapshot | `f97e758b5703a2b5b63f83b1f571d8a8ed2237bc` | [Markdown Lint](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/actions/runs/46212876844) |

These are the parent's permitted **audit-only outcomes**, not switches to the
new compaction API. No compaction call should be added merely to make a
non-compacting repository consume that API. The audit-only results do not
waive compatibility checks against future resolved releases, indirect consumer
checks, or the remaining rollout gates. A later path that rewrites or exports
a creature needs a fresh ownership/caller audit.

At this reconciliation, the ten linked issues for NEAT-AI cutover/retirement
(#4196/#4197), Ockham (#295), Rebase (#144), Forests (#153), Lamarck (#297),
Discovery (#2586), scorer (#690), Predict (#59) and Examples (#899) were still
open. This is a dated state observation, not a substitute for their acceptance
evidence. Neither the four closures nor their successful historical workflows
complete core #775/#780, the #779 release gate, or private consumer acceptance.

### Lamarck audit and released-pin evidence (2026-12-01)

Lamarck [#297](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/297)
subsequently closed through merged
[PR #299](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/pull/299).
Its [audit at merge `14670cc`](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/blob/14670cc3ffc44c94acf8b172b84310cbf773f3a2/docs/archive/pr-summaries/pr-summary-297.md)
classifies structural rollback and growth, graft-store removal, test-only
follow-up deletion and existing delegation to core `prune_memetic`. It finds no
local structural compactor to replace and adds no runtime compaction call.
This supplements the frozen source inventory above; it is not a new exhaustive
audit of Lamarck's latest source.

The PR changes that audit, `lamarck/Cargo.toml` and `Cargo.lock`. It moves the
core pin from `v0.26.5` (`d1019e5c3e7d54515f9ae22db63b273b38c29254`) to
`v0.27.0` (`b957a343cb97ef972739842798efb77e1f509c9b`), and Lamarck from
`0.1.57` to `0.1.58`. This is audit **and dependency-update** evidence. The
shared compaction API was already published in `v0.26.5`; `v0.27.0` is the
release selected by this consumer, not the API's first publication.

All twelve returned workflow runs for final PR head
`4a9a21306cde6d4f8d6518ae5b9163c4adb2fd93` completed successfully, including
[CI](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/actions/runs/46543541179),
[Family Sync](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/actions/runs/46543541411)
and [Cargo Audit](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/actions/runs/46543541193).
The audit reports a local suite result of 1,031 passed and one ignored; this
reconciliation did not rerun that suite. It records no timing benchmark, so
its source-reachability argument is not measured performance or allocation
evidence, nor proof that a regression is impossible.

On 2026-12-01 the nine other external issues listed above remained open:
NEAT-AI #4196/#4197, Ockham #295, Rebase #144, Forests #153, Discovery #2586,
scorer #690, Predict #59 and Examples #899. Lamarck's audit, released pin and
successful workflows do not complete those cutovers, TS retirement,
core #775/#780 or private consumer acceptance. Core #779's automatic closure after
the performance-documentation PR #852 also does not discharge its remaining
acceptance requirements.

## Verification gaps and next acceptance work

The [registered downstream list](../../scripts/downstream-consumers.txt)
contains scorer, Backpropagation, Rebase, Forests, Ockham and Lamarck at this
snapshot. The candidate-core compile check overrides their pins for the gate;
a passing check is not a released-pin upgrade. Predict directly depends on
core but is absent from that six-repository registry. Track its compile and
inference acceptance explicitly before API changes; do not treat the six
registered builds as coverage of all seven direct native consumers.

Remaining #776 work includes:

- Finish the exhaustive original test-to-rule and caller-to-API matrix,
  including Discovery's candidate application boundary, TS trace/repair paths,
  metadata invalidation and indirect example callers. A lexical scan alone
  cannot discharge this requirement.
- Freeze outputs and refusal policies for the additional Rebase/Ockham paths,
  and classify threshold, trace-based and approximate transformations against
  their actual guards and scoring requirements.
- Resolve JSR package artifact provenance where it differs from the frozen TS
  checkout. Check release availability and compatibility in each consumer's
  eventual migration PR; do not infer either from a manifest or lockfile.
- Run required consumer suites and authoritative scorer comparisons, and
  publish reproducible performance/allocation/serialization baselines. This
  source audit did not run every family suite or any new benchmark.
- Keep private-consumer verification in its own environment. Public source
  inspection cannot prove private deployment or release acceptance.

The [baseline's remaining gates](compaction-baseline.md#outstanding-before-accepting-776)
still apply. Closure of implementation issues does not establish exhaustive
acceptance of #776. The #779 API/release gate and later consumer-cutover,
TS-retirement and family-acceptance requirements remain in force.
