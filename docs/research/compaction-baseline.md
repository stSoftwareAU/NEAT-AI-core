# Legacy compaction baseline (Issue #776)

> **Historical harness (archived under #1087).** The capture and benchmark
> commands below require the [core checkout at `b9d1cdee23954193fd07add3e46b089439ee027f`](https://github.com/stSoftwareAU/NEAT-AI-core/tree/b9d1cdee23954193fd07add3e46b089439ee027f/scripts),
> the final pre-removal revision containing all 17 harness files. The remainder
> records the original experiment and its limitations, not current migration status.
> The retained `compact_legacy.json` was last written by
> [capture-producing commit `2370e3c9d0e76fb14bb4648253bd32e0f39aa322`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/2370e3c9d0e76fb14bb4648253bd32e0f39aa322).
> See [result provenance](compaction-baseline.md#archived-harness-and-result-provenance)
> for the distinction between archive, recorder and measured source revisions.

This is the first capture slice of #776, not its acceptance gate. Production
implementations remain unchanged. Do not start #777/#778 on the strength of
these twenty-five captures: the remaining coverage and family checks below are open.

## Revisions and original suites

| Repository | Inspected revision | Verification |
|---|---|---|
| NEAT-AI-core | `3759355634b1cabc8034cd76df5dbd44a867d18c` | `cargo test --workspace --locked` passed |
| NEAT-AI | `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab` | 238 executions passed; 232 distinct compaction/simplification tests |
| NEAT-AI-Ockham | `febc59d836bcb165e99aaa149a13f52bdcad431e` | `cargo test --workspace --locked` passed |

The TypeScript baseline was run with every `.ts` file explicitly selected from
`test/compact` and `test/optimize/simplify`. Deno's default directory discovery
does **not** select most of these filenames. The original assertions and
tolerances were not changed. This is not a claim that the entire family suite
has passed.

The [selected-suite test matrix](compaction-test-matrix.md) records all 58
selected files, their rule boundaries and individual runtime test identities.
It explains the imported and generated tests behind those counts. A separate
selection adds nine related caller/invariant files: 78 top-level tests and two
nested steps passed unchanged. Their identities and source hashes are recorded
separately, with conditional candidate and documentation-only evidence labelled.
The matrix lists the remaining work before the family inventory is exhaustive.

## Captures

The [original large-weight helper boundaries](compaction-weight-baseline.md)
retain complete normalized exports and exact serialized no-op assertions from
all four original `SimplifyLargeWeights.ts` tests. They supplement the broader
[native simplification baseline](compaction-simplify-baseline.md).

The [behaviour-guard baseline](compaction-behaviour-baseline.md) captures the
three original conditional, exact-fold and provenance tests. It records the
actual candidate/measurement boundaries and original probe policy.

The [constant-merge helper baseline](compaction-constant-helper-baseline.md)
captures all six original `ConstantMerge.ts` tests, including frozen inputs,
canonical-slot reuse and the unchanged second pass, without whole-creature loading.

The [tag-preservation baseline](compaction-tag-baseline.md) captures all eight
original `CompactTagPreservation.ts` tests across their distinct raw-helper and
whole-creature boundaries. These are metadata integrity checks, not native parity.

The separate [bridge ordering and refusal baseline](compaction-bridge-baseline.md)
captures four original helper boundaries, including recurrent refusal and
MAXIMUM/IF targets. The public forest regressions are summarised in the
[forest baseline](compaction-forest-baseline.md); their creature is not copied
into this repository.

`neat-core/tests/golden/compact_legacy.json` stores the original input after its
legacy wire round trip, the actual candidate or `null`, and original activation
outputs at five deterministic probes. `complement_bypass` uses the input from
`test/compact/CompactCreatureComplementBypass.ts`. The other three squash variants are explicitly
synthetic variations of its squashes, not captures of three additional tests. Two further inputs are copied from
`test/compact/CompactCreatureConstantTransitiveFold.ts`, including its
forward-only flag and feedback-loop argument. The three original IF inputs are
read directly from the pinned checkout's `test/data/if-collapse-*.json` files
used by `test/compact/CompactCreatureIfCollapse.ts`. The fourth IF input changes
only the negative fixture's condition weight to zero and is explicitly synthetic;
its `fixture` field records the source of that variation.

Nine further inputs are copied unchanged from `ZeroWeightSynapsePruning.ts`
and all eight tests in `ParallelIdentityBridgeMerge.ts`, both in `test/compact`.
These original tests pass without changes. Three-input cases use five
three-dimensional probes; the earlier ten captures remain unchanged.

Six additional inputs cover both published JSON fixtures in
`CompactCreatureConstantFold.ts`, the disconnected-constant regression, and the
first three `CompactCreatureConstantMerge.ts` tests. The forest constructor is
copied unchanged from the frozen test and invoked with its original count of
twelve. The fourth merge test's large fixture has a separate helper boundary
and is not captured here. All seven original tests in these three files passed
unchanged; the previous nineteen captures and eleven raw-helper captures are
unchanged.

| Capture | Observable legacy contract |
|---|---|
| `complement_bypass` | Remove the hidden COMPLEMENT; bias becomes `0.1 + 1.5 * (1 - 0.25) = 1.225`; weights become `-0.75` and `3.25` |
| `identity_fanin_noop` | This two-input IDENTITY fan-in does not meet the legacy chain-fold guard; no candidate |
| `aggregate_guard` | COMPLEMENT feeding MAXIMUM is not bypassed; no candidate |
| `nonlinear_noop` | TANH feeding TANH is not algebraically folded; no candidate |
| `constant_transitive_fold` | Fold the constant-fed LOGISTIC hidden neuron and its constant away, retaining the varying output input |
| `constant_with_varying_input` | Fold the constant input but retain the LOGISTIC hidden neuron because another input varies |
| `if_positive` | A positive constant selector retains only the positive arm, stripped of its role; stranded constants disappear |
| `if_negative` | A negative constant selector retains only the negative arm, stripped of its role |
| `if_zero` | Synthetic zero-selector boundary variation of the negative fixture still selects the negative arm |
| `if_varying` | A varying selector retains the IF neuron and its typed condition input |
| `zero_weight_orphan` | Remove the zero edge and stranded hidden neuron; retain the direct input weight `1.25` and output bias `0.1` |
| `parallel_two` | Merge two IDENTITY bridges into retained `h1` with input weights `1` and `0.45`, and a unit output edge |
| `parallel_weights` | Preserve those products and merge bias to `2 * 0.1 + 1.5 * 0.2 = 0.5` |
| `parallel_bias` | Merge three biases to `2 * 0.5 + 3 * -0.3 + 0.5 * 0.1 = 0.15`; keep output bias `0.2` |
| `parallel_duplicate_sources` | The original duplicate-source group returns no candidate |
| `parallel_nonlinear` | The original LOGISTIC bridges return no candidate |
| `parallel_fanin` | A two-input bridge plus a single-input bridge returns no candidate |
| `parallel_forward_only` | Merge the two bridges while retaining `forwardOnly: true` |
| `parallel_three` | Retain `h2` with weights `0.5`, `1.6`, `-1.2` and merged bias `0.25` |
| `constant_fold_full` | Remove the constant and fold `0.5 * 0.5` into the varying HARD_TANH consumer's bias: `0.2 + 0.25 = 0.45` |
| `constant_fold_partial_if` | Fold the additive contribution to bias `0.3`, but retain canonical bias-one `constant-0` feeding the IF positive role at weight `0.3 * 0.5 = 0.15` |
| `constant_disconnected` | Remove the disconnected constant and preserve the unit input-to-output edge and zero output bias |
| `constant_merge_forest` | Replace 24 constants feeding twelve IF neurons with two canonical bias-one constants; preserve distinct positive/negative roles and all 49 edges; improve the original zero-error score |
| `constant_merge_if_roles` | Keep three distinct canonical sources for the IF condition, positive and negative roles, at weights `0.2`, `-0.15` and `0.6`; never duplicate endpoint pairs |
| `constant_merge_surplus` | Retain three canonical constants plus untouched `const-d` (bias `0.25`, weight `0.9`) for MAXIMUM: four independent inbound values cannot share three source slots |

`neat-core/tests/compact_legacy_capture.rs` checks the changed/no-op contracts
and native activation of both halves against recorded legacy outputs at the
original regressions' activation tolerances: `1e-5` for the initial squash
variants, `1e-6` for the constant-fold and IF cases, and `1e-7` for zero-weight
cleanup. The parallel source tests assert graph arithmetic at `1e-12`, which
the native replay preserves; they specify no activation tolerance. An additional
`1e-6` bound checks their native activation against the frozen TS outputs.
The retained bridge, its UUID, edge roles, output bias and forward-only flag
are checked separately: one legacy pass does not fully flatten these networks.
The duplicate-source and fan-in source tests allow other passes to fire; their
`null` captures describe the actual frozen result, not a new universal refusal rule.
This harness does not compare a future
Rust compactor yet, and five probes do not prove equivalence for every input.
The recorded scores use the legacy `Score.calculate` with error `0` and growth
cost `0.0001`, matching the constant-chain and IF regressions. Both constant cases and all
three fixed-selector IF cases must
retain or improve that score. These are complexity-score baselines at zero
error, not full-corpus scorer acceptance or native scorer parity.
The new constant-fold/merge cases retain the originals' `1e-6` activation bound.
The disconnected-constant source test has no activation tolerance; its added
native activation check also uses `1e-6`. Folded bias and partial-IF weight
assertions retain `1e-9`; the three IF-role weights retain `1e-6`. The forest's
derived role weights receive additional `1e-6` integrity checks. Both fold
fixtures require the original score non-regression bound of `1e-9`; the forest
requires strict improvement. No new score gate is imposed on the other cases.
The unmodified legacy implementation remains the oracle. Mutation evidence:
adding `0.1` to the compacted COMPLEMENT output bias fails at `[0, 0]` with
`1.325 != 1.225`; the mutation was reverted. Adding `0.1` to either constant-case output bias
also fails replay; both mutations were reverted. IF mutations independently change the positive
arm source, retain a negative role after collapse, perturb the zero-selector
output bias, and strip the varying condition role; each fails its structural or
activation assertion, and all mutations were reverted.
All nine zero/parallel cases also reject independent mutations: perturbed
zero-edge survivor/parallel weights, incorrect merged biases, a candidate in
each no-op case, or a lost forward-only flag. All mutations were reverted.
Each of the six additional constant cases rejects its own corruption: a changed
folded bias, a missing IF positive role, a restored disconnected constant, a
changed forest role weight, aliased IF role sources, or a deleted surplus
MAXIMUM input. The last corruption can preserve the sampled outputs, so its
structural assertion is essential. All six mutations were reverted.

Regenerate only from a clean checkout at the recorded revision:

```sh
deno run -A --config ../NEAT-AI/deno.json \
  scripts/capture_legacy_compaction.ts ../NEAT-AI \
  neat-core/tests/golden/compact_legacy.json
cargo test -p neat-core --test compact_legacy_capture
```

The capture script refuses another revision or tracked modifications. Outputs
are records for review, never automatically updated by the native test.

## Initial caller and ownership inventory

Paths below are relative to the named repository. This is the inspected subset,
not an exhaustive family caller-to-API matrix.

The [family source and dependency inventory](compaction-family-inventory.md)
records pinned source revisions, declared dependencies, lockfile resolutions
and additional implementation boundaries across the 14 public repositories.
Its remaining verification gaps are explicit; it does not complete this gate.

| Repository / callers | Current API / ownership |
|---|---|
| NEAT-AI `src/Creature.ts` | `compact` and `compactVariants` delegate to `src/compact/CompactCreature.ts` |
| NEAT-AI `src/blackbox/FineTune.ts`, `src/propagate/RemoveSyntheticSynapses.ts` | Candidate variants and caller-side selection |
| NEAT-AI `src/architecture/training/TrainingTeardown.ts`, `TrainingPredictiveCoding.ts` | Trace-dependent `compactUnused`, then variant generation; training deadlines stay at the caller (these TS callers are distinct from the core engines removed in #414) |
| NEAT-AI `src/NEAT/NeatEvolution.ts` | `src/optimize/Simplify.ts::simplify` |
| Ockham `ockham/src/canonical.rs` | Exact fixed-point zero-edge and identity cleanup, deterministic report |
| Ockham `ockham/src/collapse.rs` | Identity candidate; typed/aggregate/self-loop and cost guards |
| Ockham `ockham/src/cascade.rs` | Removal **estimate**, not a graph rewrite; do not migrate it as a second cleanup engine |
| Core `prune_cleanup`, `prune_rewrite`, `prune_json` | Existing shared rewrite owner and wire boundary; reuse the pruning parity matrix |

The existing [pruning matrix](pruning-parity-matrix.md) documents deliberately
different constant-support, IF-repair and memetic policies. Whole-creature
compaction must not silently inherit one caller's policy for another. Preserve
those distinctions in explicit contracts before moving algorithms.

## Outstanding before accepting #776

The [runtime repair captures](compaction-metadata-baseline.md) preserve
the original stale-memetic validation failure, cleanup/repair, four
finite-value guards for trace-based bias adjustment, and both original converted-constant
UUID regression tests. They retain runtime IDs
and post-load extreme values; broader metadata and native repair parity remain open.

The [variant and selection captures](compaction-variant-baseline.md) record
pipeline results and the fifteen original variant, selection and
aggressive-pruning tests' contracts. They supplement single-result captures without implementing a
native selector or establishing the remaining aggressive-policy coverage.

The [public synthetic measurements](compaction-synthetic-performance.md) record
the frozen TS two-variant pipeline, separate serialization/load costs and
synthetic-target scores for a 5,300-neuron graph. This is a partial performance
baseline: native compaction, authoritative scorer parity, allocation profiles
and representative consumer acceptance remain outstanding.

The [raw helper baseline](compaction-helper-baseline.md) separately captures
typed zero-weight pruning, duplicate-role policies and backward-edge repair.
Those intermediate inputs must not be normalized through a whole-creature
loader before invoking their original helper.

The [bridge case captures](compaction-bridge-cases-baseline.md) add the small
COMPLEMENT, refusal, corner-case and deterministic ordering tests. The public
forest fixture and the unseeded activation samples stay in the original suite.

- Freeze remaining original fixtures: identity chains/parallel bridges, typed
  remaining typed-IF guards, remaining transitive-constant cases, zero weights, recurrent refusal, ordering, metadata,
  UUID/memetic invalidation, clipping, non-finite traces and deadlines.
- Classify large-weight rescaling, aggressive pruning, trace-based pruning and
  repair-only transforms from their actual guards; candidate acceptance and
  authoritative scoring remain outside the graph engine.
- Record Ockham outputs and original suites, all family callers and dependency
  pins, and any additional engine/packaging consumers.
- Extend replay to native and WASM compaction, with independent legacy oracles;
  do not label activation-only checks as compaction parity.
- Publish reproducible large public/synthetic creature benchmarks, allocation
  and serialization costs, and original-versus-candidate scorer baselines.
- Run every required family suite and release/artifact check. Private consumer
  verification stays in its own environment.

Later migration issues retain their explicit dependency gates. The final
family acceptance issue #780 also depends on consumer cutovers and TypeScript
retirement in other repositories; this baseline does not close those gates.

## Archived harness and result provenance

The archive revision above is a retrieval point, not evidence that it generated
the results. The table identifies the core commits that wrote the retained
bytes, independently checked against the GitHub commit file blob IDs. For
captures extended in several changes, earlier writing commits are listed too.
These are committed capture-producing changes; the exact pre-commit working
tree revision of each recorder execution was not recorded.

The captured TypeScript source revision is
[`60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`](https://github.com/stSoftwareAU/NEAT-AI/tree/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab).
It is distinct from the core recorder revision. The synthetic performance report
also records activation/score bundle core
`1d44889e405e4e0cfb553321b44cc39e7d771f5f`; the native scorer report records
scorer `a164969ac4d96ff39eace7086ad22c0538d95705` and resolved core
`3759355634b1cabc8034cd76df5dbd44a867d18c`. Those measured implementations,
the samples and the original caveats remain unchanged.

| Retained result | Core writing commits (latest first) |
|---|---|
| [`compact_legacy.json`](../../neat-core/tests/golden/compact_legacy.json) | [`2370e3c9d0e76fb14bb4648253bd32e0f39aa322`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/2370e3c9d0e76fb14bb4648253bd32e0f39aa322), [`de516c2d88734d3505995a691686ec65738a3f65`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/de516c2d88734d3505995a691686ec65738a3f65), [`4eda34070fc7999fb5c680c3b9c43ecf4f539fa0`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/4eda34070fc7999fb5c680c3b9c43ecf4f539fa0), [`3d195f8edf453f0cc5dfd39f7b74aa827880d29d`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/3d195f8edf453f0cc5dfd39f7b74aa827880d29d), [`1395501e018cddeacf9cba53f8c0a374f159bf3f`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/1395501e018cddeacf9cba53f8c0a374f159bf3f) |
| [`compact_legacy_behaviour.json`](../../neat-core/tests/golden/compact_legacy_behaviour.json) | [`e9d694bca9011b44d7762bbe5ca549ecc38fce72`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/e9d694bca9011b44d7762bbe5ca549ecc38fce72) |
| [`compact_legacy_bridge_cases.json`](../../neat-core/tests/golden/compact_legacy_bridge_cases.json) | [`9f2adead1aed290e2b5975eeac056a6ec333f481`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/9f2adead1aed290e2b5975eeac056a6ec333f481) |
| [`compact_legacy_bridges.json`](../../neat-core/tests/golden/compact_legacy_bridges.json) | [`254b724a2e5ffb8c4e98d0fc3ab0263529d09def`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/254b724a2e5ffb8c4e98d0fc3ab0263529d09def) |
| [`compact_legacy_clone.json`](../../neat-core/tests/golden/compact_legacy_clone.json) | [`0b271231a8aea2e5d3139140f95ee93ef97f7c23`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/0b271231a8aea2e5d3139140f95ee93ef97f7c23) |
| [`compact_legacy_constants.json`](../../neat-core/tests/golden/compact_legacy_constants.json) | [`4bc275da4d683dcb559ee46874ba3a8ea9fc3060`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/4bc275da4d683dcb559ee46874ba3a8ea9fc3060) |
| [`compact_legacy_forest.json`](../../neat-core/tests/golden/compact_legacy_forest.json) | [`e20102a14fcc2750f7da3406219af3ce39ced17d`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/e20102a14fcc2750f7da3406219af3ce39ced17d) |
| [`compact_legacy_helpers.json`](../../neat-core/tests/golden/compact_legacy_helpers.json) | [`9ae18a2ced65f8c14784b9861e0e16674f6e5b38`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/9ae18a2ced65f8c14784b9861e0e16674f6e5b38) |
| [`compact_legacy_metadata.json`](../../neat-core/tests/golden/compact_legacy_metadata.json) | [`7b7793943cd8e1c449407287e37ddbc75c17d3e7`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/7b7793943cd8e1c449407287e37ddbc75c17d3e7), [`ac642d9efc0044703901ced342f9f98a17a4e504`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/ac642d9efc0044703901ced342f9f98a17a4e504), [`370a0319234812ff7d89dae7b0d42b24e562b076`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/370a0319234812ff7d89dae7b0d42b24e562b076) |
| [`compact_legacy_simplify.json`](../../neat-core/tests/golden/compact_legacy_simplify.json) | [`7b7793943cd8e1c449407287e37ddbc75c17d3e7`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/7b7793943cd8e1c449407287e37ddbc75c17d3e7) |
| [`compact_legacy_tags.json`](../../neat-core/tests/golden/compact_legacy_tags.json) | [`939ccf5f561277763eb7a473238a86074ca8a8cc`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/939ccf5f561277763eb7a473238a86074ca8a8cc) |
| [`compact_legacy_unity.json`](../../neat-core/tests/golden/compact_legacy_unity.json) | [`0b874f8fc492580b55aff7ff6015620a89e8f10f`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/0b874f8fc492580b55aff7ff6015620a89e8f10f), [`3e734bceca4f2fda38ee59949d1e86d6faffa8ee`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/3e734bceca4f2fda38ee59949d1e86d6faffa8ee), [`ff93e26bb715b0d32f4854a6f8304cb074c9aa64`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/ff93e26bb715b0d32f4854a6f8304cb074c9aa64) |
| [`compact_legacy_unused.json`](../../neat-core/tests/golden/compact_legacy_unused.json) | [`21438fecbd76a2f17c2d3b071866ecc1d0023da9`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/21438fecbd76a2f17c2d3b071866ecc1d0023da9) |
| [`compact_legacy_variants.json`](../../neat-core/tests/golden/compact_legacy_variants.json) | [`eace1d112baf2db45f5d5b146cc98380058c114a`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/eace1d112baf2db45f5d5b146cc98380058c114a) |
| [`compact_legacy_weights.json`](../../neat-core/tests/golden/compact_legacy_weights.json) | [`8374e423ce6ddb70b3954c5d475f031bf20b13f3`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/8374e423ce6ddb70b3954c5d475f031bf20b13f3) |
| [`compaction-legacy-tests.json`](../../docs/research/compaction-legacy-tests.json) | [`456cf41aa1a5c697a7c23863d6d8ee26be3795f2`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/456cf41aa1a5c697a7c23863d6d8ee26be3795f2) |
| [`compaction-native-scorer.json`](../../docs/research/compaction-native-scorer.json) | [`847a3e38a17704104ca05ef1efa08481ff042a17`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/847a3e38a17704104ca05ef1efa08481ff042a17) |
| [`compaction-related-tests.json`](../../docs/research/compaction-related-tests.json) | [`456cf41aa1a5c697a7c23863d6d8ee26be3795f2`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/456cf41aa1a5c697a7c23863d6d8ee26be3795f2) |
| [`compaction-synthetic-performance.json`](../../docs/research/compaction-synthetic-performance.json) | [`847a3e38a17704104ca05ef1efa08481ff042a17`](https://github.com/stSoftwareAU/NEAT-AI-core/commit/847a3e38a17704104ca05ef1efa08481ff042a17) |

### Reference audit exceptions

The tracked-file audit found references outside `docs/research` in archived
PR summaries `docs/archive/pr-summaries/pr-summary-778.md` and
`pr-summary-830.md`, plus the provenance comment at the top of
`neat-core/tests/compact_legacy_unused.rs`. These are historical descriptions,
not executable dependencies, and are preserved. The Rust tests consume the
committed golden JSON, not the deleted recorder. Imports between the 17 retired
files disappear together; no retained import, configuration or workflow was
found to depend on them. The active `check_wasm_*_parity.ts` scripts, Rust
parity tests, golden captures and stored result payloads are retained.
