# Compaction native API (Issue #779)

`compact_creature` is the one canonical compaction entry point in `neat-core`.
It composes the ported primitives in the order of the frozen NEAT-AI
`buildSafeCompact` (revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`) and
adds no rule of its own. Source: `neat-core/src/compact_creature.rs`; JSON layer:
`neat-core/src/compact_creature_json.rs`.

## Modes

| Mode | TypeScript | Behaviour |
|---|---|---|
| `Safe` | `buildSafeCompact` | the rules in the table below, then cleanup |
| `Aggressive` | `compactCreatureVariants` | the safe pass; when it changed anything, `aggressivePrune` then cleanup. Nothing at all when the safe pass is a no-op |
| `PostPrune` | the cleanup tail of step 10 | `cleanup_creature` alone |
| `TraceDependent(TraceDependentPass)` | `compactUnused` | `choose_unused_neuron` then `remove_neuron`, one `unusedNeuronRemoval` step. No safe rule runs (see below) |

## Rule order

| TypeScript step | Core |
|---|---|
| 1. at most one COMPLEMENT bypass per call | `bypass_complement` |
| 2. IDENTITY chain fold loop (at most one fold per call) | `fold_identity_chain` |
| 3. `collapseConstantIf` | `collapse_constant_if` |
| 4. `foldConstants` | `fold_constants` |
| 5. `mergeRedundantConstants` | `merge_redundant_constants` |
| 6. `mergeParallelBridges` | `merge_parallel_bridges` |
| 7. `removeBackwardSynapses`, when `feedbackLoop` is false | `remove_backward_synapses` |
| 8. `simplifyLargeWeights` | `simplify_large_weights` with optional caller-supplied MCMC |
| 9. `pruneZeroWeightSynapses` | `prune_zero_weight_synapses` |
| 10. `cleanupOrphanedNeurons` and `pruneDeadSubgraphs` | `cleanup_creature` |
| role-typed `IF` or discontinuous-squash (`STEP`/`BIPOLAR`/`StdInverse`/`Exponential`/`LogSigmoid`/`TAN`) exactness probe, which discards the result | `exact_behaviour_preserved` on `Safe`, and on the safe stage of `Aggressive` (Issue #814); the threshold trigger is a deliberate departure from TypeScript (Issue #820) |

## Outcome, provenance and report

- A step is recorded only for a rule that changed the creature. Cleanup counts
  only when its content differs; a reordering alone is not a change.
- `Changed` when any step was recorded. `Safe` and `Aggressive` drop the memetic
  record and keep `forward_only`; `PostPrune` leaves memetic to cleanup.
- `NoOp` returns a clone of the input, memetic record included, with no steps.
- `CompactReport` carries `creature`, `outcome`, `steps` (rule, removed neuron
  UUIDs, synapse counts before and after, rescaled neurons), `old_neurons`
  (input neurons that are not outputs), `provenance` (crate version, source
  revision, mode) and `unity_constant` (the unity constant a `TraceDependent`
  removal added, so the caller can write its slot tag back; `None` in every
  other mode).

## JSON and WASM

Request: `{ "creature", "mode": "safe" | "aggressive" | "postPrune" |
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
"provenance", "unityConstant" }`, or `{ "ok": false, "failure": { "reason",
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
before the Release is created, on push to `Develop`; the native tests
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
which discards a safe result whose outputs move, `fold_constants` refuses a fold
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

Scoring and choosing between safe and aggressive results; tags; collecting
the traces and drawing the shuffle; the clock behind a deadline.

```mermaid
flowchart LR
    R["creature and options"] --> V["validate width, refuse NaN threshold"]
    V --> S["safe pass: rules 1 to 10, rule 7 only without a feedback loop"]
    S -->|"no step recorded"| N["NoOp: input unchanged"]
    S -->|"aggressive, safe changed"| A["aggressive prune, then cleanup"]
    S -->|"safe changed"| C["Changed: memetic dropped"]
    A --> C
```
