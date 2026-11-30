# Variant assertions and native boundaries (Issue #776)

This maps the **35 assertion calls in 15 tests** from two frozen files to the
existing captures and current native boundaries. It is a selected assertion
map, not completion of the family inventory or permission to retire TypeScript.
The original test names and assertions remain unchanged.

- [CompactCreatureVariants.ts][variants]: eight tests, 18 assertion calls.
- [CompactCreatureAggressivePrune.ts][aggressive]: seven tests, 17 assertion calls.

Both sources are fixed at `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`.
Native evidence below was checked against core
`6b8c474c11addbb0d80b048246ac2fdb640c00a3`, after #823 and #819.
The [variant capture report](compaction-variant-baseline.md) defines the fourteen
records; the tables below account for each original assertion, including tests
that share a record. An assertion count is inventory bookkeeping, not a coverage
percentage or proof of all-input equivalence.

## Original variant assertions

Rows follow source order. Line numbers identify assertion calls in the frozen
file, not their argument lines. `compact_legacy_variants.rs` checks capture
integrity; it never calls a native candidate selector.

| Original test | Assertion lines and complete observable checks | Capture | Native or adapter boundary |
|---|---|---|---|
| `compactCreatureVariants returns both a safe and an aggressive candidate` | 49, 50: each candidate exists | `fold_variants` | Core returns one report per requested mode. These two legacy candidate-presence assertions are captured; they are not an adapter test that assembles two native reports. |
| `compactCreature returns the safe variant for back-compat` | 71, 72: wrapper result exists; its UUID equals safe's UUID | `fold_variants` | Wrapper and UUID behavior belong to the TS adapter. Core reports do not implement this wrapper or UUID deduplication. |
| `no-op aggressive pass dedupes to a single scored candidate via UUID` | 91, 103, 106: variant UUIDs equal; a UUID set has size one; selector returns safe | `fold_variants` | Caller deduplication/selection, not the native rewrite API. The test does not instrument or count scorer calls despite its title. |
| `compactCreatureVariants returns empty when nothing compacts` | 122, 123: safe and aggressive are both undefined | `noop_variants` | Core's representation is `NoOp` plus an unchanged creature, not undefined. Translating that report to absent candidates needs adapter coverage. |
| `selectCompactVariant falls back to the present variant` | 135, 140, 145: safe-only returns safe; aggressive-only returns aggressive; neither returns undefined | `select_safe_only`, `select_aggressive_only`, `select_empty` | Caller selection with unscored objects. No core fitness calculation or score gate is exercised. |
| `selectCompactVariant keeps safe when variants are identical (distinct instances)` | 159, 164: UUIDs equal; safe is returned despite duplicate score 999 versus 5 | `select_duplicate` | UUID deduplication precedes score comparison in the frozen selector. No native equivalent is claimed. |
| `selectCompactVariant prefers a distinct, strictly higher-scoring aggressive` | 178, 182: UUIDs differ; score 6 aggressive wins over score 5 safe | `select_higher` | Caller selection with assigned scores, not measured fitness. |
| `selectCompactVariant keeps safe when aggressive does not improve the score` | 195, 203: safe 6 beats aggressive 5; ties at 5 retain safe | `select_lower`, `select_tie` | Caller selection. This does not prove incumbent-versus-candidate scorer non-regression. |

The recorder additionally observes the actual returned object's identity. That
is stronger than inferring a selected role from serialized equality, but it does
not turn these captures into native selector tests. The frozen selector's
`Number.isFinite` checks are not covered by these eight original tests: none
supplies a non-finite score to a distinct pair. Sole-candidate fallback occurs
before the finite-score checks; do not impose a new finite-score requirement on
that path from this inventory.

## Original aggressive assertions

The first three rows have direct native replay in
[`frozen_captures_replay_with_the_same_survivors`](../../neat-core/tests/compact_aggressive_prune.rs).
It compares removed count, changed status, ordered endpoint/weight triples and
neuron UUIDs. It is not full wire-object equality: raw TS adds canonical IDs and
carries `frozen`; core receives frozen indices separately.

| Original test | Assertion lines and complete observable checks | Capture | Native evidence or remaining boundary |
|---|---|---|---|
| `aggressivePrune drops a low-impact synapse feeding a MAXIMUM aggregate` | 41, 42, 43, 44: changed; one removal; one surviving edge; survivor magnitude at least threshold | `aggressive_maximum` | Direct native replay checks the exact surviving 1.5 edge, stronger than the original magnitude inequality. This is a speculative helper result, not safe output parity. |
| `aggressivePrune never touches a frozen low-impact synapse` | 66, 67: unchanged flag; two surviving edges | `aggressive_frozen` | Direct replay translates the raw edge flag to its original index. Core's top-level API instead uses `SynapseKey`; `a_frozen_synapse_key_keeps_the_tiny_edge` covers that boundary on a separate fixture. |
| `aggressivePrune keeps an output's last inbound edge` | 86, 87: one removal; one surviving edge | `aggressive_last_input` | Direct replay additionally pins which original edge survives. The original assertions alone did not specify that ordering. |
| `compactCreatureVariants: aggressive prunes a synapse the safe variant keeps` | 121, 122, 128, 134: both candidates exist; aggressive has fewer edges; UUIDs differ | `aggressive_variants` | Deliberate current divergence: both native modes return `NoOp` on this exact input. See below; do not count the generic native tiny-edge test as replay of these four assertions. |
| `compactCreatureVariants: the safe variant is unchanged by the aggressive pass` | 153, 154: wrapper exists; safe and wrapper UUIDs equal | `aggressive_variants` | Same input divergence; wrapper/UUID compatibility still needs adapter tests on an input that actually changes safely. |
| `compactCreatureVariants: a harmful aggressive prune is rejected by selection` | 176: selector returns safe with assigned scores 10 versus 5 | `aggressive_variants` | Captured TS selection only. The native API does not score or select a pair; the original test does not measure harm. |
| `compactCreatureVariants: aggressive equals safe when nothing is low-impact` | 207, 208: safe exists; safe/aggressive UUIDs equal | `aggressive_equal` | Both native modes now return `NoOp` on this exact input. Equal no-op reports do not satisfy the legacy candidate-existence assertion. |

## Why the original MAXIMUM inputs no longer produce native candidates

The original pipeline fixtures obtain their safe candidate by deleting an
exact-zero edge into MAXIMUM. #823 deliberately keeps that edge because zero is
one of MAXIMUM's terms. No other safe step changes these inputs. Aggressive
mode only runs its speculative pass after a changed safe pass, so it also
returns `NoOp`. This combines two existing native contracts; it does not change
the raw `aggressive_prune` helper's willingness to remove small aggregate edges.

[`compact_variant_boundaries.rs`](../../neat-core/tests/compact_variant_boundaries.rs)
replays the unchanged prepared inputs from both captures. For safe and aggressive
requests it checks native and JSON `NoOp`, no recorded steps and the complete
unchanged core creature. This tests the host JSON function, **not execution of a
WASM artifact**. It does not test an adapter's conversion to absent candidates.

An additional all-minus-one input row provides an independent arithmetic check:

| Capture | Original MAXIMUM terms | Original output | Frozen TS safe output | Frozen TS aggressive output |
|---|---|---|---|---|
| `aggressive_variants` | `-2`, `0`, `-1e-6` | `0` | `-1e-6` rounded to f32 | `-2` |
| `aggressive_equal` | `-2`, `0` | `0` | `-2` | `-2` |

The test activates the original, captured candidate graphs and returned native
graphs against those independently derived values. The row is new regression
evidence; the original tests recorded no activation probes. No tolerance is
introduced: the expected zero, minus two and f32 tiny value are asserted exactly.
This is a concrete counterexample to treating these original safe candidates as
universally output-preserving, not an authoritative fitness measurement.

Both new regressions failed on the pre-#823 core revision
`bc5541095177c9653ab3c9e583b00c6e698f557e`: the safe report was `Changed` instead
of `NoOp`. They pass on the accepted revision above without a production-code
change. This is a post-fix regression check against the historical defect, not a
claim that this PR implemented #823. All fifteen unchanged original TS tests
also pass; their old candidate behavior remains frozen, not rewritten to match
the native improvement.

## Caller-to-API handoff still to verify

The frozen [`Creature.ts`][creature] methods `compact` and `compactVariants`
delegate to the old wrapper and two-candidate builder. The native entry point
takes one mode and returns an outcome/report. The adapter must preserve the
appropriate absence, UUID, metadata and wrapper contracts while documenting
deliberate differences such as the MAXIMUM case above. Running aggressive mode
on the already-safe result is not equivalent to requesting aggressive mode on
the original: the native mode runs the safe pass itself and stops if it is a
no-op. The existing `aggressive_removes_the_tiny_edge_that_safe_keeps` test
demonstrates a changed safe pass on a different, dead-hidden-neuron fixture.

[`RemoveSyntheticSynapses.ts`][synthetic] calls
`selectCompactVariant(creature.compactVariants(false))` and loads the selected
export only if present. Its caller-side choice, load and no-candidate behavior
are not exercised by these fifteen tests. The [family inventory](compaction-family-inventory.md)
lists other callers; this two-entry handoff map is not exhaustive.

The native API now supports `TraceDependent` and its JSON request form; see
[the native API report](compaction-native-api.md). That does not imply the TS
consumer has cut over, or that these variant tests exercise trace compaction.
The broader #776, #779, consumer cutover and #780 acceptance gates remain open
as evidence requirements regardless of automatic issue closure.

```sh
cargo test -p neat-core --test compact_variant_boundaries
cargo test -p neat-core --test compact_aggressive_prune --test compact_legacy_variants
# From the frozen NEAT-AI checkout:
deno test -A test/compact/CompactCreatureVariants.ts test/compact/CompactCreatureAggressivePrune.ts
```

[variants]: https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/test/compact/CompactCreatureVariants.ts
[aggressive]: https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/test/compact/CompactCreatureAggressivePrune.ts
[creature]: https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/src/Creature.ts
[synthetic]: https://github.com/stSoftwareAU/NEAT-AI/blob/60d6b4e5d3af20afbaaeb3420d588ad673ab8dab/src/propagate/RemoveSyntheticSynapses.ts
