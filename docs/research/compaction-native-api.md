# Compaction native API (Issue #779)

`compact_creature` is the one canonical compaction entry point in `neat-core`.
It composes the ported primitives in the order of the frozen NEAT-AI
`buildSafeCompact` (revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`) and
adds no rule of its own. Unlike TypeScript's single run, the sequence repeats to
a fixed point (Issue #894). Source: `neat-core/src/compact_creature.rs`; JSON
layer: `neat-core/src/compact_creature_json.rs`.

## Modes

| Mode | TypeScript | Behaviour |
|---|---|---|
| `Safe` | `buildSafeCompact` | the rules in the table below, then cleanup, repeated until a pass changes nothing |
| `Aggressive` | `compactCreatureVariants` | the safe pass; when it changed anything, `aggressivePrune` then cleanup, then the safe sequence again to stability. The prune also runs when the safe pass is a no-op (Issue #895, a deliberate departure from TypeScript); the result is a `NoOp` only when it removes nothing either |
| `PostPrune` | the cleanup tail of step 10 | `cleanup_creature` alone, repeated to stability |
| `TraceDependent(TraceDependentPass)` | `compactUnused` | `choose_unused_neuron` then `remove_neuron`, one `unusedNeuronRemoval` step. No safe rule runs (see below). A single pass (`passes` is 1) |

## Rule order

| TypeScript step | Core |
|---|---|
| 1. at most one COMPLEMENT bypass per call, repeated within a pass until none is left (once per call in TypeScript) | `bypass_complement` |
| 2. IDENTITY chain fold, one fold per call, repeated within a pass until none is left (once per call in TypeScript) | `fold_identity_chain` |
| 3. `collapseConstantIf` | `collapse_constant_if` |
| 4. `foldConstants` | `fold_constants` |
| 5. `mergeRedundantConstants` | `merge_redundant_constants` |
| 6. `mergeParallelBridges` | `merge_parallel_bridges` |
| 7. `removeBackwardSynapses`, when `feedbackLoop` is false | `remove_backward_synapses` |
| 8. `simplifyLargeWeights` | `simplify_large_weights` with optional caller-supplied MCMC |
| 9. `pruneZeroWeightSynapses` | `prune_zero_weight_synapses` |
| 10. `cleanupOrphanedNeurons` and `pruneDeadSubgraphs` | `cleanup_creature` and `prune_dead_subgraphs` |
| role-typed `IF` or discontinuous-squash (`STEP`/`BIPOLAR`/`StdInverse`/`Exponential`/`LogSigmoid`/`TAN`) exactness probe, which judges every safe pass and discards one that moves outputs | `exact_behaviour_preserved` after every safe pass of `Safe` and of the safe stage of `Aggressive`, judged against the input, and after every pass of the `Aggressive` continuation, judged against the post-prune creature it starts from and armed when either the input or that creature carries the structure (Issue #814); the threshold trigger is a deliberate departure from TypeScript (Issue #820) |

## Outcome, provenance and report

- A step is recorded only for a rule that changed the creature. Cleanup counts
  only when its content differs; a reordering alone is not a change.
- `Changed` when any step was recorded. `Safe` and `Aggressive` drop the memetic
  record and keep `forward_only`; `PostPrune` leaves memetic to cleanup.
- `NoOp` returns a clone of the input, memetic record included, with no steps.
- `CompactReport` carries `creature`, `outcome`, `steps` (rule, removed neuron
  UUIDs, synapse counts before and after, rescaled neurons), `old_neurons`
  (input neurons that are not outputs), `passes` (the pipeline passes run
  before stability: 1 when the first pass changes nothing and in
  `TraceDependent` mode; a pass the Issue #814 exactness probe rejects ends the
  loop and is counted: a rejected first pass is a `NoOp` with 1, a rejected later
  pass leaves a `Changed` result),
  `provenance`
  (crate version, source revision, mode) and `unity_constant` (the unity
  constant a `TraceDependent` removal added, so the caller can write its slot
  tag back; `None` in every other mode).
- Each fixed-point loop's pass cap is derived from the creature entering it,
  `8 + 4 · (neurons + synapses)` (the cleanup engine's own shape), so a long
  cascade that settles one pass at a time always completes (rules 1 and 2
  repeat within a pass, so K independent bypasses or relays need one changing
  pass, not K); only a rewrite cycle
  reaches the cap, and that fails as `CleanupError::NotStable` (surfaced as
  `CompactError::Cleanup`) rather than looping. The Aggressive continuation is
  bounded separately. The deadline is still consulted before every rule of
  every pass.
- MCMC draws: only the first pass of a call receives the caller's
  `McmcAcceptance`, so a call makes one proposal round of worsening rescales,
  as before the fixed point. Later passes accept strictly improving rescales
  only and never draw.

## JSON and WASM

Request: `{ "creature", "omitNoOpCreature": false, "mode": "safe" | "aggressive" | "postPrune" |
"traceDependent", "feedbackLoop", "weightThreshold", "frozenSynapses",
"traceDependent" }`. `weightThreshold` and `frozenSynapses` are read only in
`aggressive` mode. Elsewhere they are malformed. `traceDependent` is required in
`traceDependent` mode and malformed in every other mode. Its shape is
`{ "candidates": [{ "trace": { "count", "maximumActivation",
"minimumActivation", "totalActivation" } | null, "newbornGraceRemaining" }],
"shuffled": [index], "plankConstant", "unitySlots": [{ "uuid", "slot" }],
"unityUuid", "reconnectDraws": [number] }`. `totalActivation` may be omitted,
and `unitySlots` and `reconnectDraws` default to empty. `feedbackLoop` is read by the COMPLEMENT bypass and by the
backward-synapse removal; `false` declares stateless activation, where a
backward edge reads 0, and is the only setting under which step 7 runs.

Response: `{ "ok": true, "outcome", "creature", "steps", "oldNeurons",
"passes", "provenance", "unityConstant" }`, or `{ "ok": false, "failure": { "reason",
"message", "malformed" } }`. `unityConstant` (`{ "uuid", "slot" }`) is present
only when a `traceDependent` removal added a unity constant. Reasons:
`MALFORMED_REQUEST`, `INVALID_CREATURE`, `NON_FINITE_MERGE`,
`INVALID_THRESHOLD`, `CLEANUP_REFUSED`, and in `traceDependent` mode
`UNUSED_CHOICE_REFUSED` (the candidates or visit order were refused),
`NEURON_REMOVAL_REFUSED` (the removal refused the chosen neuron or the unity
slots, for example a `unityUuid` that names a listed neuron) and
`RECONNECT_DRAWS_EXHAUSTED`. `DEADLINE_EXCEEDED` is mapped but unreachable over
the wire, because the JSON ABI carries no deadline. JSON has no `NaN`, so
`INVALID_THRESHOLD` cannot arrive over the wire either.

WASM export: `compact_creature(request: string) -> string`, a rename over
`compact_creature_json`.

The wasm answer is graded against the native one. Two golden records,
`neat-core/tests/golden/compact_wasm_parity.json` and
`compact_unused_wasm_parity.json`, hold requests and the answers the native
`compact_creature_json` gives them, with `provenance.crateVersion` removed
because it changes on every version bump. The first covers every frozen
TypeScript capture in `safe`, `aggressive` and `postPrune` modes plus malformed
and refused requests; the second covers every frozen `compactUnused` capture in
`traceDependent` mode plus a `RECONNECT_DRAWS_EXHAUSTED` refusal.
Each case also records `requestText`, the exact string native answered, and the
gate sends that string verbatim rather than re-serialising the request: a
malformed-request answer quotes serde's byte column into the request, and
`JSON.stringify` writes `-2.0` as `-2`, which moves the column.
`scripts/check_wasm_compact_parity.ts` drives the built bundle's
`compact_creature` export through every recorded request and compares the
answer with the record: structure exactly, floats within the pruning gate's
`FLOAT_TOLERANCE` (`1e-9` relative), and `crateVersion` must be present before
it is dropped. `wasm-bundle.yml` runs it against the wasm32 and wasm64 bundles
before the Release is created, on push to `Develop` (`wasm-bundle-check/`
replays the same records without Deno); the native tests
`compact_creature_json` and `compact_legacy_unused` fail when the native answer drifts from the
record. Regenerate with
`UPDATE_COMPACT_GOLDEN=1 cargo test -p neat-core --test compact_creature_json --test compact_legacy_unused`.

## Probabilistic large-weight acceptance

The additive native `compact_creature_with_mcmc_until` entry point accepts the
existing `McmcAcceptance` callback and a deadline. Ordinary `compact_creature`
and `compact_creature_until` calls remain greedy with unchanged signatures.
Only the safe pass (including aggressive mode's safe stage) consumes draws.

JSON safe/aggressive requests may supply `mcmc: { "temperature": 1.0,
"draws": [0.5] }`. Each non-improving rescale proposal consumes one draw only
when temperature is positive. Draws must be in `[0, 1)`; surplus draws are
permitted, and exhausting them refuses the whole candidate with
`MCMC_DRAWS_EXHAUSTED`. Non-positive temperatures remain greedy. The host owns
randomness and can replay the same stream for safe and aggressive comparisons.
This exposes the already-ported legacy rule; it introduces no new rewrite.

The native callback draws lazily. The JSON boundary receives an already
materialised stream and consumes only the required prefix. A host that
preallocates draws from its process-wide random generator advances that
generator for unused draws too; this does not preserve the legacy generator
position for later operations in an entire seeded run. Per-candidate conditional
acceptance parity with the supplied stream is covered; whole-process seeded
random-stream equivalence is not claimed by this transport.

## Shared safe and aggressive variants

`mode: "variants"` accepts the aggressive mode options and returns
`{ "ok": true, "safe": <ordinary response>, "aggressive": <ordinary response> }`.
It runs the canonical safe pass once, consumes the caller's MCMC stream once,
and continues aggressive pruning from that exact safe graph. Both nested
reports retain their ordinary provenance, steps and metadata. Safe refusal or
MCMC exhaustion returns an ordinary outer failure; an aggressive-only refusal
keeps the successful safe response. A safe no-op still runs the aggressive prune; its report can change when a tiny edge is removed.

The additive native `compact_creature_variants_until` returns the same reports
and separate metadata sidecars without mutating the caller's input. This avoids
repeating the safe pass when a consumer scores both variants; it does not change
standalone safe or aggressive behaviour.

## Memetic ownership and no-op JSON responses

`omitNoOpCreature: true` is an optional request field for all compact modes.
It omits `creature` from successful `noOp` reports, including each nested
`variants` report independently. The default is `false`, preserving existing
callers. Changed reports still include their candidate; failures retain their
existing shape. A caller opting in keeps its original creature on `noOp`.

Structural rule calls detach the memetic record while they clone their working
graph. The primitive's returned record determines whether a changed candidate
keeps or drops it. Retained references go through `prune_memetic` before frozen
narrowing, preserving intermediate decisions: restoring a frozen edge does not
restore a memetic row already pruned. Cleanup likewise prunes and validates at
its existing boundary. Safe/Aggressive changes discard the record; exact-zero
and PostPrune preserve their existing pruning contracts.

Native compaction holds opaque memetic metadata outside these structural copies
and copies it into surviving result records. The JSON boundary instead borrows
that metadata as validated raw JSON, including ancestry, while delegating typed
bias and weight parsing to `MemeticExport`. An omitted no-op response therefore
allocates no value tree for ancestry. A byte scan proves the common case (no
escapes, nesting and number magnitudes well inside the limits); only otherwise
does a streaming serde visitor validate the borrowed metadata's numbers,
strings and nesting against the original JSON value limits, before any mode
runs. The echoed memetic record is serialised from its typed fields without a
value tree, byte-identically to the tree it replaces. `same_content` sorts borrowed neuron and
synapse references using its original stable keys; it does not clone creatures.

Unfrozen exact-zero cleanup also moves current memetic rows through canonical
cleanup rather than copying them. Record-only pruning, empty ID-keyed groups
and native NaN equality behaviour still determine whether cleanup changed the
creature. Full live row lists can prove that pruning retains every reference
without constructing an edge index; numeric labels and unresolved endpoints
use the general pruning rules. Row-form validation builds pair and ID indexes
lazily, preserving error order and runtime-ID precedence.

```mermaid
flowchart LR
    J[JSON request] --> R[Typed structure and memetic references]
    J --> H[Borrowed opaque history]
    R --> P[Structural rules then existing pruning and frozen checks]
    P --> N[noOp with omission requested]
    P --> C[Changed or default response]
    H --> C
    N --> O[Outcome and report fields]
    C --> V[Candidate with surviving metadata]
```

The opt-in performance harness includes JSON parsing, response serialisation and
result destruction, on 13,284 neurons and 79,280 synapses with full memetic
weight rows and three ancestry snapshots:

```sh
cargo bench -p neat-core --bench compact_memetic
```

It prints allocation totals and median elapsed times, with and without memetic,
for default and omitted no-op responses. Seven sample pairs alternate their
order; the reported ratio is the median paired ratio. Timings are indicative on shared hosts;
unit tests check deterministic allocation growth instead. `-- --legacy-only`
restricts the harness to default responses when running it on the base revision.

### NEAT-AI adoption after publication

The existing NEAT-AI bridge requires a creature on every success. Before setting
`omitNoOpCreature`, its `src/wasm/WasmCompactCreature.ts` adapter must accept an
absent creature only for an explicitly requested `noOp`, keep the request's
original in that case, and continue refusing a missing changed candidate.
Apply this to `readSuccess` and the nested variants reader together, retaining
provenance, step and metadata checks. Cover default responses, omitted no-ops,
a mixed safe no-op/aggressive change, and malformed changed responses through
the real adapter. This consumer work belongs in NEAT-AI; core does not declare
NEAT-AI as a dependency and this change does not edit it.

After merge, `wasm-bundle.yml` builds and gates both address sizes and publishes
`wasm-bundle-<merged-sha>`. Observe both assets before NEAT-AI changes its bundle
pin and digest through its existing release process:

```sh
gh release view "wasm-bundle-$MERGED_SHA" --repo stSoftwareAU/NEAT-AI-core \
  --json assets --jq '.assets[].name'
```

Required assets are `wasm_activation-pkg.tar.gz` and
`wasm_activation-wasm64-pkg.tar.gz`, each with its `.sha256` sidecar. Verify
the downloaded bytes and embedded merged revision before recording publication:

```sh
set -euo pipefail
: "${MERGED_SHA:?Set the merged Develop revision}"
release_dir="$(mktemp -d)"
trap 'rm -rf "$release_dir"' EXIT
gh release download "wasm-bundle-$MERGED_SHA" --repo stSoftwareAU/NEAT-AI-core \
  --pattern 'wasm_activation-pkg.tar.gz*' \
  --pattern 'wasm_activation-wasm64-pkg.tar.gz*' --dir "$release_dir"
(
  cd "$release_dir"
  shasum -a 256 -c wasm_activation-pkg.tar.gz.sha256
  shasum -a 256 -c wasm_activation-wasm64-pkg.tar.gz.sha256
)
./scripts/verify-wasm-bundle.sh \
  --archive "$release_dir/wasm_activation-pkg.tar.gz" --rev "$MERGED_SHA"
./scripts/verify-wasm-bundle.sh \
  --archive "$release_dir/wasm_activation-wasm64-pkg.tar.gz" --rev "$MERGED_SHA"
```

Publication and the consumer pin/adoption remain post-merge work until observed.
The authorised NEAT-AI change must set `neatCore.rev` to that merged SHA and
`neatCore.assetSha256` to the verified archive digest for its `memoryModel`,
regenerate its vendored bundle, and update the bridge before enabling omission.

## Standalone legacy operations and metadata

The JSON ABI also exposes these standalone legacy operations
without adding variants to the existing native `CompactMode` enum:

- `mode: "simplify"`, with optional `selectionDraw` in `[0, 1)` (default `0`),
  calls `compact_simplify::simplify_creature`. It performs the ported standalone
  optimisation pipeline, returning `noOp` when no candidate survives. The
  selected identity splice retains the legacy lack of an expansion limit;
  ordinary cleanup retains its existing limit. The canonical behaviour probe
  refuses unsafe known-sign and IF/discontinuous rewrites. Invalid inputs
  return `SIMPLIFY_REFUSED` without a candidate.
- `mode: "tracedConstants"` requires `constants: [{ "uuid", "constantOutput" }]`
  and calls `compact_traced_constants::fold_traced_constants`. The caller's
  observations are folded as an atomic batch, in original synapse order;
  values are not recomputed. `records` reports removed UUIDs, observations and
  original target UUIDs. This is speculative: authoritative scoring remains
  with the caller. Unsupported graph semantics or invalid nominations return
  `TRACED_CONSTANTS_REFUSED` without a partial candidate.

- `mode: "mergeDuplicates"` calls `merge_duplicate_synapses`, sums duplicate
  weights in encounter order and reports `merged`. It preserves the first
  surviving row and merged tag order, without pruning other structure. A sum
  that is not finite (past `f64::MAX`) is refused as `CLEANUP_REFUSED` with no
  candidate (Issue #1002); `repairInward` refuses the same way.
- `mode: "repairInward"` requires `neuronUUID` and accepts `clearRoles`
  (default `false`). It calls `repair_inward_synapses` to coalesce only that
  target's inward rows using the same ingestion coalescer. IF roles remain
  distinct unless explicitly cleared. It reports `merged`, `cleared`,
  `clearedRows` (original indices whose roles were stripped, including removed
  rows), and `sourceRows` (original indices contributing to each retained row).
  These indices let a live host preserve first-row object identity and apply
  cleared roles to references to removed objects without repeating the rule.
  First-row metadata and frozen flags survive, nonempty later tags union by
  name/value, and unrelated rows, memetic and encounter order remain unchanged.
  The host may send a partial graph with positive declared widths, one target
  neuron and dangling inward sources; canonical array ordering and cache
  invalidation remain host responsibilities.
- `mode: "cleanupOrphans"` calls `cleanup_orphaned_neurons`, reporting `removed`
  and `converted`. Bias-only activations retain the frozen TypeScript f64
  semantics, including conversion to constant neurons.
- `mode: "removeHidden"` requires `neuronUUID` and calls `remove_hidden_neuron`
  for deletion and the original orphan cascade, without bias compensation.
- `mode: "exactZero"` accepts `probeSynapses: [{ "fromUUID", "toUUID", "type" }]`
  and calls `compact_exact_zero::finalise_exact_zero` (Issue #967): the narrow
  zero-weight prune with f32-underflow weights counted as exact zero and the
  caller's temporary probes marked, followed by the Issue #894 fixed-point
  orphan cleanup. It fabricates no edge (Issue #908), keeps the `memetic`
  record, reports `zeroWeightPrune`/`cleanup` steps, and answers `noOp` on a
  clean creature. A probe key matching no edge is ignored; a key with an
  unknown role is malformed. This is the replacement for NEAT-AI `fix()`'s
  TypeScript exact-zero filter and random inbound repair (NEAT-AI #4266).

Ingestion callers may first call the additive WASM function
`has_duplicate_synapses_indexed(from, to, roles, if_targets)`. It uses the same
first-occurrence tracker and IF role grouping as the canonical duplicate merge.
A false result lets the host avoid JSON transport; a true result delegates the
actual merge to `mergeDuplicates`. The check accepts dangling numeric identities,
preserves raw IF role distinctions and refuses mismatched buffer lengths. It
returns no graph edits and introduces no consumer-side grouping algorithm.

These narrow operations accept intermediate topology used by ingestion and
pruning; they do not run the complete safe pass or enforce its final topology.

Analytical callers with indexed arrays can use the additive WASM export
`fold_traced_constants_indexed(input, output, biases, squashes, from, to,
weights, indices, values)`. This uses the same native batch implementation as
`tracedConstants`, with f64 parameter arrays and transient indices. Its returned
f64 packet contains counts, kept original neuron rows with biases, kept original
edge rows with remapped endpoints, and original-index fold records. The native
function documents the exact packet layout. This avoids JSON graph transport;
caller UUIDs and tags remain host-owned metadata.

Mode-specific keys are rejected outside their operation. Existing response
fields and provenance remain present. Native APIs and the original
`CompactOptions` layout remain source-compatible.

Neuron and synapse `tags` use their standard `{ "name", "value" }` wire shape.
The canonical rewrite owners transfer merged/redirected tags alongside the
numerical operation; adapters no longer need to reconstruct graph changes.
`compact_creature_with_tags_until` accepts a `CompactionTags` sidecar and commits
it only with a changed result. Refusal, deadline and exactness rejection keep
caller metadata unchanged. Standalone simplify preserves the legacy omission
of tags on newly constructed bypass edges.

The safe cleanup rule now includes the frozen dead-subgraph pass after orphan
cleanup. It reuses canonical output reachability, so a disconnected recurrent
island is removed while live recurrent paths, bias-driven outputs and declared
interfaces remain. This remains one atomic cleanup report/deadline boundary;
the standalone `cleanup_creature` API retains its previous contract.

## Known divergences from the TypeScript captures

`neat-core/tests/compact_creature.rs` compares each frozen capture's structure
with the TypeScript `after`. The set of mismatches must equal the
`KNOWN_DIVERGENCES` table exactly, so closing a divergence turns the test red
and forces the table to shrink. Structure matches on 24 of the 25 captures.
Before constant merge (step 5) was ported, five captures differed
(`if_varying`, `constant_fold_partial_if`, `constant_merge_forest`,
`constant_merge_if_roles`, `constant_merge_surplus`). The port brings all but
`constant_merge_surplus` into line.

`constant_merge_surplus` is the one known divergence, and it is not in the
merge. The merge itself gives the TypeScript result: the direct-merge capture
`maximum_slots` in `neat-core/tests/golden/compact_legacy_constants.json`
matches. Afterwards the existing Rust `cleanup_creature` (step 10) rewrites the
surplus constant `const-d` (bias `0.25` at weight `0.9` into a `MAXIMUM`) with
its own exact rewrites: a constant of value `b` becomes a bias-1 constant, and
two edges from one constant into a `MAXIMUM` keep the larger weight. TypeScript's
cleanup does not make those rewrites. Outputs still match the TypeScript probes.

The two main deliberate deviations from TypeScript are both in that merge. First, a
`MEAN` consumer, and an unparsable squash, keep one edge per synapse.
TypeScript's aggregate list does not include `MEAN`, and summing two edges into
a `MEAN` would change its average. Second, a group is merged only when the value the forward pass forms at its
consumer survives the merge. That value is read in `f32` from the consumer's
constant-sourced terms and its own bias, including existing canonical constants:
for an `IF`, the condition and each arm plus the `IF`'s bias; for any other
non-aggregate consumer, a sum that starts at its bias and adds every role
group's terms in compiled order, as the forward pass does (with four or more
inbound synapses a vector kernel sums in a target-specific order, so a merge is
accepted only when the sign holds under every `f32` summation order). Every
value must be finite before and after. The condition must select the same branch (`> 0` for
the positive arm, otherwise the negative one). An arm or an additive sum must
keep its zero-ness and sign, because it can feed an `IF` condition one hop
downstream, so a step or synapse count can differ from TypeScript on an arm. A
one-ulp difference that keeps the branch or the sign is allowed. Otherwise the
constants are left in place, because a merged term that reads non-zero (two terms
that sum to exactly `0` in `f32` but to `5.55e-17` in `f64`, or a sum that
cancels the consumer's bias exactly but is one ulp off after the merge) would
flip the branch. A record-dependent term is not part of the value, so the guard
cannot see an `f32` reordering against it; that residual is the same sign
boundary the forward pass itself has. The guard judges one consumer, so an `IF`
two or more hops downstream is left to the `IF` exactness probe (Issue #814),
which `compact_creature` runs after the safe pass; `merge_redundant_constants`
on its own is exact to that one hop only. TypeScript has no such guard, and
reaches the same end through `verifyExactBehaviour`.

A third, smaller difference: an existing canonical constant (`constant-0`..
`constant-2`) is reused only when it is a `constant` with bias exactly `1`,
because the rewrite moves the bias onto the weight and so assumes the target
emits 1. TypeScript assumes it without checking. A slot held by any other
neuron counts as taken, so the group uses the next free slot or keeps its
constants.

Structural parity uses a bias and weight tolerance of `1e-6`. The ported
`fold_constants` evaluates the squash at f32, the way the forward pass reads
it, while TypeScript is f64. `constant_transitive_fold` shows a gap of about
`2e-8` from that, which the tolerance absorbs. The same capture is graded at
`1e-6` in `tests/compact_constant_fold.rs`. Alongside the `IF` exactness probe,
which discards a safe pass whose outputs move, `fold_constants` refuses a fold
that would change the f32 activation of a neuron feeding an `IF` condition
or reaching a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid`, `TAN`), directly or through other neurons, and
refuses any fold into such a neuron whose value depends on the inputs
(Issues #814, #820). Folded values are read from the forward pass, not emulated
in `f64` (Issue #820). It also respects the back-edge
boundary: an edge whose source is listed at or after its target is read one tick
late, so the fold neither treats a neuron fed through one as constant nor folds
along one (Issue #815). This is a departure from TypeScript, whose
`ConstantFold.ts` ignores listing order.

`prune_zero_weight_synapses` keeps an exact-zero untyped synapse whose target
is an `IF`, `MINIMUM`, `MAXIMUM`, `MEAN` or `HYPOTv2`, because a zero term is
not a no-op there: `MINIMUM` and `MAXIMUM` take the extreme over every term,
`MEAN` divides by the inward edge count, and `HYPOTv2` squares
`bias + w·a` per synapse, so each synapse adds `bias²`. `HYPOT`
(`sqrt(Σ(w·a)²) + bias`) and point-wise squashes still lose the edge. This is
a departure from TypeScript, whose `shouldAlwaysKeep` guards only `IF`
(Issue #823).

Every `buildSafeCompact` step is now composed. The two last ports are stricter
than TypeScript in these ways.

- `fold_identity_chain` (step 2) folds at most one hidden IDENTITY relay per
  call, as TypeScript's `break` does. It also requires source, relay and
  consumer to be listed in that order (the back-edge guard, Issue #815), and
  skips a relay or consumer that reaches an `IF` condition (Issue #814): the
  forward pass forms `w_out·(b + w_in·x)` in `f32` and the fold forms
  `(w_in·w_out)·x + w_out·b`, which can differ by an ulp at an `IF` selector's
  zero. It likewise skips a relay or consumer that is, or reaches, a discontinuous
  squash (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`).
  Each jumps at a point an `f32` ulp can straddle (`STEP`/`BIPOLAR` at `x > 0`,
  `StdInverse` at zero, `Exponential` at its cap from 36, `LogSigmoid` at its cap
  from -709, `TAN` across its asymptote), so the same ulp moves the output
  between levels. A non-finite combined weight or consumer bias leaves the creature
  unchanged where TypeScript asserts and throws. Since Issue #864 it also folds
  a hidden IDENTITY relay fed straight by an observation input, a deliberate
  departure from TypeScript, but only for the exact subset (inbound weight
  ±1, no existing edge from that input to the consumer, every other inbound
  synapse of the consumer sorting on the same side of the relay and of the
  observation under cleanup's source-index order, and either relay bias
  -0, or relay bias +0 into a consumer whose only inbound synapse is the relay
  and whose bias is not -0). The merged edge takes the outgoing edge's slot and the consumer
  bias is unchanged; see the module docs of `compact_identity_chain.rs`.
- `remove_backward_synapses` (step 7) runs only when `feedbackLoop` is false.
  It keeps a backward edge into an aggregate target (MAXIMUM, MINIMUM, MEAN,
  HYPOT, HYPOTv2, IF, or an unparsable squash), because the aggregate reads its
  0 input on its own; keeps a non-finite weight (`inf·0` is NaN); and keeps the
  last inbound synapse of an output.

## Large creatures

The frozen captures top out at 37 neurons, so `tests/compact_creature_large.rs`
runs the entry point on a generated creature
(`tests/common/compact_scale.rs`). It plants dead neurons, zero-weight edges and
`1e-6` edges, so the expected result follows from the spec: the safe pass must
remove exactly the dead neurons, their inbound edges and the zero-weight edges,
keep every tiny edge, record exactly `zeroWeightPrune` then `cleanup`, keep
every output within `1e-5` of the original forward pass, and be a no-op on a
second pass. The aggressive pass must also remove every tiny edge. The suite
runs that contract at 1,000 hidden neurons and at the production size class of
the NEAT-AI synthetic baseline: 5,300 neurons including inputs and about 87k
synapses. It also checks that repeated calls give identical results and that
the JSON ABI returns the native creature. No wall-clock bound is asserted.

`cargo bench -p neat-core --bench compact_creature` times the same generator.
Release build, one aarch64 cloud host, 10 samples each, 2026-11-29:

| Creature | Neurons + synapses | Safe (median) | Aggressive (median) |
|---|---:|---:|---:|
| `medium` (1,000 hidden) | ~14k | 42 ms | 51 ms |
| `production` (5,288 hidden) | ~92k | 650 ms | 859 ms |

These timings were measured before the identity-chain fold and the
backward-synapse removal were composed. The generator uses TANH neurons and
forward edges, so neither new step fires on it.

Re-measured on 2026-11-30 with both steps composed and the deadline checks in
place, same bench and aarch64 cloud host, 10 samples each, in two runs that
each overlapped other cargo builds on the host:

| Creature | Safe (median, runs 1 / 2) | Aggressive (median, runs 1 / 2) |
|---|---:|---:|
| `medium` | 107 ms / 137 ms | 121 ms / 145 ms |
| `production` | 3.62 s / 4.32 s | — / 3.82 s |

That is about 2.5–3× slower on `medium` and about 5.5× slower on `production`
than the 2026-11-29 run. The cause is not isolated. Host contention explains
part of it, because the two runs differ by up to 35% from each other. The two
new steps are linear scans plus `listing_positions` and `reaches_if_condition`
passes, which have not been profiled at this size. Until a quiet-host run
bisects the regression, treat these numbers as an open performance question,
not as a baseline.

A later [same-host x86 revision comparison](compaction-performance-comparison.md)
runs the unchanged benchmark at pre-#824 `fff5f0f` and current `d1019e5` in
current / historical / current order, without overlapping builds from that
investigation. Production medians were 5.61–6.17 s across those runs; current
production medians were 1.01–1.05 times historical, rather than a multi-fold
difference. Raw samples, within-run intervals and host constraints are recorded
there. This narrows the observation on that host but does not explain the ARM
results or isolate a rule's cost; allocation and rule-level profiles remain open.

The ARM numbers describe those runs only. They are not a regression threshold.
They are also **not** a speed-up claim against the TypeScript 9.1 s in
[compaction-synthetic-performance.md](compaction-synthetic-performance.md).
That run used a different generator (`productionScaleCreature`, seed `1910`), a
different host, and runs TS rules this core pass does not port. In the November
29 ARM run, time grew faster than size (about 6× the elements took about 15×
the time), so a profile
of the rules at production scale is still open work.

## Trace-dependent mode and deadlines

`CompactMode::TraceDependent(TraceDependentPass)` runs `compactUnused` as one
`unusedNeuronRemoval` step: `choose_unused_neuron` over the caller's traces,
visit order and plank constant, then `remove_neuron` with the caller's unity
slots, the UUID a new unity constant takes, and the reconnect draws. No safe
rule runs in this mode. `tests/compact_legacy_unused.rs` replays all fourteen
frozen `compactUnused` captures through it, natively and through
`compact_creature_json`, and checks the captured creature bit for bit.

`compact_creature_until(creature, &options, expired)` consults `expired` before
every rule and returns `CompactError::DeadlineExceeded { steps_completed }`, with
no creature, once it answers `true`. It takes a closure, not an `Instant`,
because `Instant::now` panics on `wasm32-unknown-unknown`. The JSON ABI carries
no deadline.

## Left to the caller

Scoring and choosing between safe and aggressive results; collecting
the traces and drawing the shuffle; the clock behind a deadline.

```mermaid
flowchart LR
    R["creature and options"] --> V["validate width, refuse NaN threshold"]
    V --> S["safe pass: rules 1 to 10, rule 7 only without a feedback loop"]
    S -->|"safe mode, no step recorded"| N["NoOp: input unchanged"]
    S -->|"safe mode, step recorded"| C["Changed: memetic dropped"]
    S -->|"aggressive mode, safe changed or not"| A["aggressive prune, then cleanup"]
    A -->|"safe or prune changed something"| C
    A -->|"neither safe nor prune changed anything"| N
```

## Score-verified pruning (Issue #895)

`score_verified_prune` (`neat-core/src/compact_score_verified.rs`) searches for
the largest set of speculative edge removals the caller's own score accepts. The
scorer is a caller-owned closure returning `CandidateScore { score,
out_of_sample }`; higher is better.

- Candidates are exactly what `aggressive_prune` would remove, ordered by
  `|weight|`. `aggressive_prune` pins (never offers) frozen edges, non-finite weights and exact `0.0`/`-0.0` weights (those belong to the exact passes), untyped edges into an `IF`, and role-typed edges into a non-`IF` neuron. A `condition`/`positive`/`negative` edge into an `IF` is a candidate, but each `IF` role and each output keeps at least one inbound edge.
- The input is compacted once with `CompactMode::Safe` (on a clone of the
  caller's tags); that creature is the baseline and the source of the
  candidates, so a gain the Safe rewrite alone brings is never credited to a
  pruned batch and every trial is compared like-for-like. When nothing is
  accepted the original input is returned unchanged as a `NoOp`.
- A batch is pruned via `aggressive_prune`, recursively compacted with
  `CompactMode::Safe` (the Issue #894 fixed point), then scored. It is accepted
  only on a strictly higher score with no worse out-of-sample score.
- A rejected batch is bisected depth-first. There is no separate scoring
  budget: the search costs at most `2n - 1` trial scores for `n` candidates
  (the full bisection tree), and the caller's existing deadline bounds it in
  time with the canonical `DeadlineExceeded` contract.
- `score_verified_prune_ranked` takes caller-measured per-synapse
  contributions (`SynapseContribution`, for example mean `|weight * source
  activation|` over the caller's sample). An edge with a contribution is
  nominated only when that contribution is also below `weight_threshold` (a
  `NaN` keeps it out), and candidates are ordered by contribution where given,
  `|weight|` otherwise. Every `IF` `condition` edge is ordered after all other
  candidates, because the condition compares with zero and a tiny change can
  flip the branch; they form one contiguous trailing run, so no bisection split
  interleaves them with other candidates. Core does not test the boundary
  itself; only the caller's score can. `score_verified_prune` is the ranked
  driver with no contributions.
- A `Changed` result always drops the memetic record, as every changing
  compaction does; a `NoOp` returns the input with its memetic record intact.
- A deadline or scorer error leaves the caller's tags untouched and returns no
  creature.
- The result is approximate and never claimed exact.

This is a native Rust API with a caller closure. WASM-side callers reach it
through the `score_verified_prune` export over the JSON entry point below.

### JSON entry point

`score_verified_prune_json(request: &str, scorer: impl FnMut(&str) ->
Result<String, E>) -> String` (`neat-core/src/compact_score_verified_json.rs`,
re-exported from the crate root) wraps the ranked driver. Unknown request keys
are denied, creature tags are carried, and an optional `contributions` array
(`{fromUUID, toUUID, type?, contribution}`) feeds `score_verified_prune_ranked`.
The deadline is not a wire field, because the clock is the caller's:
`score_verified_prune_json_until(request, scorer, expired)` takes it as a
callback polled exactly as the native driver polls it, and an expired deadline
answers `DEADLINE_EXCEEDED` with no creature, so the caller keeps the creature
it sent. `score_verified_prune_json` never expires. The scorer receives each
trial creature as JSON and answers `{"score": number, "outOfSample":
number|null}`.

```json
{ "creature": { "...": "CreatureExport" },
  "feedbackLoop": false,
  "weightThreshold": 0.001,
  "frozenSynapses": [{ "fromUUID": "a", "toUUID": "b", "type": null }] }
```

Success:
`{"ok":true,"outcome":"changed","creature":{...},"baseline":{"score":..,"outOfSample":..},"best":{...},"accepted":[...],"candidates":n,"candidateScores":n}`
(`outcome` is `changed` or `noOp`). Failure:
`{"ok":false,"failure":{"reason":"...","message":"...","malformed":false}}`
with reasons `MALFORMED_REQUEST` (`malformed` true), the compaction reasons
shared with `compact_creature_json`, `SCORER_FAILED`, `MALFORMED_SCORE`,
`NON_FINITE_SCORE` (unreachable over JSON) and `OUT_OF_SAMPLE_MISMATCH`. It is
natively tested for parity with the Rust driver.

WASM export: `score_verified_prune(request: string, scorer: (creature: string)
=> string, expired: () => boolean) -> string`, a thin shim in
`neat-core/src/wasm_exports.rs` over `score_verified_prune_json_until`. A string
returned by `scorer` is its JSON answer; a non-string return or a throw becomes
`SCORER_FAILED` (a thrown string, or an `Error`'s `message`, is the failure
message). `expired` is polled exactly as the native driver polls it and `true`
means expired; a callback that throws or answers a non-boolean stops the search
as an expired deadline does: `DEADLINE_EXCEEDED`, no creature, and the caller
keeps the creature it sent.

The export is graded against native by the golden record
`neat-core/tests/golden/score_verified_wasm_parity.json`, which holds requests,
a deterministic scorer spec and native's answers (pinned natively by
`neat-core/tests/score_verified_wasm_parity.rs`).
`scripts/check_wasm_score_verified_parity.ts` replays it against freshly built
wasm32 and wasm64 bundles in the `wasm-score-verified-parity` job of `ci.yml`,
on every pull request and so before merge. `wasm-bundle.yml` does not run that
script; its publish job replays the record only through `wasm-bundle-check/`,
which does so without Deno.
`tests/wasm_score_verified_parity_test.ts` (also run by `ci.yml`) pins the
record and comparator.

### Benchmarks

The `score_verified` group in `neat-core/benches/compact_creature.rs` times the
accept-everything path and a `*_one_harmful` case in which the scorer punishes
the absence of one tiny edge, forcing bisection down to it (at most
`2 * ceil(log2 n) + 1` trial scores). The trial-score counts are
deterministic, and the bench's own pre-timing check asserts each against that
bound: 400 candidates take 19 trial scores at the medium scale, and 2,000
candidates take 23 at production. The medium timing is indicative only: about
1.13 s per run (one 10-sample run on a shared, parallel host; it gates
nothing). The production one-harmful case took about 16.5 s per run
(15.2–17.8 s, one 10-sample run on the same shared, parallel host; indicative
only, it gates nothing).

## Constant-fold cache validation

The constant-fold pass indexes incident rows and retains surviving synapses in
place without changing encounter order. Its activation map is reused only after
a successful compiled forward pass and when a fold cannot affect another
structurally constant consumer. Changes to constant consumers, potential
constant consumers excluded by numerical qualification, or non-finite biases
force full recomputation. Normal tests compare the complete JSON result and
removal counts against full recomputation on frozen captures, eighty generated
cases, malformed duplicate-edge cases and an overflow counterexample.

A separate, explicitly invoked production differential uses the original
TypeScript benchmark export. Recreate it with
`productionScaleCreature(1910).exportJSON()` from
[`bench/_productionScaleCreature.ts` at NEAT-AI `7c9b2bca21a5`](https://github.com/stSoftwareAU/NEAT-AI/blob/7c9b2bca21a5cbf3100bfecf424a7d8dab668af8/bench/_productionScaleCreature.ts)
using Deno 2.9.8. The captured JSON file's SHA-256 is
`97bf48c0f288468d8099f158414dc418206a69ec48cedcfbf031cfdb2b286eb8`.
Run the expensive differential explicitly in release mode:

```sh
COMPACT_PROFILE_FIXTURE=/path/to/original.json cargo test --release -p neat-core \
  --lib unaffected_constant_cache_matches_production_full_recomputation \
  -- --ignored --nocapture
```

This compares cached and fully recomputed candidates exactly; its run time is
not a controlled migration benchmark or a speed claim.

On 2026-12-05 the final-source production differential passed with no ignored
tests: cached and recomputed graph JSON and removal counts matched exactly.
The 75.61-second combined run validates equivalence only.

After one successful public creature compilation, later constant-fold
compilations may skip duplicate-edge checking because this pass only removes
edges and changes biases. The private compiler entry shares every other check
and compilation step with the public compiler. Failed initial compilation keeps
using the full public path. Dedicated tests cover retained validation and an
invalid duplicate graph becoming valid after a fold. The production exact
recomputation differential passed again after this optimization (76.67 seconds
combined, not a speed claim).

When a later fold requires recomputation, the pass may compile an evaluation
view containing the selected constant closure and inert output placeholders.
It retains original neuron order, each selected target's complete inbound term
order, biases and squashes, then calls the same canonical compiler and evaluator.
No scalar arithmetic is reimplemented. The full graph must already have compiled
successfully; ambiguous identities, non-finite or non-f32 parameters, explicit
constant inbound edges, incomplete/non-forward closure, compilation failure or
non-finite evaluated values fall back to full-graph evaluation. Differential
coverage includes twelve-term SIMD order, unrelated recurrent/aggregate neurons
and the conservative fallback cases.
The production differential passed again with the closure view enabled: one
passed, zero failed or ignored, with exact graph JSON and removal counts
(98.64 seconds for reference and optimized evaluation combined). Consumer
performance remains a separate measured gate.

The removal-only fold loop also reuses the existing `ConnectionIndex` CSR
structure with stable original edge identifiers and a current-row mapping.
Deleting rows updates the mapping, inbound counts and late-read counts without
rebuilding string-keyed adjacency maps. Remaining rows retain their original
order. Inputs that cannot establish the index invariants keep the original
native lookup path and the same rewrite planner. Differential tests compare both
paths, including reversed edge order, malformed identities, extreme widths and
an invalid graph that becomes valid after deletion.

Zero-weight pruning collects late-read sources in one edge pass using the
existing `is_forward_edge` predicate. This preserves its output, missing-target,
backward-edge and signed-zero behavior while avoiding one complete edge scan
for every neuron.

The indexed fold path matched the original string-index/full-compilation path
on the production differential: one passed, zero failed or ignored, with exact
graph JSON and removal counts (68.58 seconds combined). Empty row removals are
covered separately by the index lifecycle regression and bypass needless scans.

## Native target proposal rewrites

`merge_affine_target`, `substitute_constant_target`, and `ablate_mean_target`
share the existing Ockham proposal and Rebase replay graph edits. These native
operations edit only the selected target, preserve encounter order and metadata,
and clear memetic state. They do not run cleanup, sorting, validation of unrelated
structure, statistics, scoring, or candidate acceptance. Declared input/output
widths remain unchanged; the caller retains its existing validation policy.

- `merge_affine_target` applies a caller-supplied affine relation. It adds each
  outward bias contribution sequentially, skips bias arithmetic for either signed
  zero offset, and adds scaled weight to the first ordinary survivor edge. Its
  result includes ordered bias and edge reports for the producer.
- `substitute_constant_target` preserves the selected hidden neuron's identity
  with a supplied constant value, removes inward rows, and places it
  after the leading constants. Existing outward roles remain intact.
- `ablate_mean_target` adds each original outward `mean * weight` term to its
  destination bias in encounter order, then removes the selected neuron and its
  incident rows. Replay cleanup and identity bookkeeping remain with the caller.

The supplied relation or mean is an approximation selected by the caller; these
APIs do not infer activation equivalence. Their admission rules preserve the
original producer/replay contracts. Frozen arithmetic, parallel-row selection,
metadata, partial-graph, and refusal cases live in
`neat-core/tests/compact_target_transforms.rs`.
