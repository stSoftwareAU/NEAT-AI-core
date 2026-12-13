# PR Summary — Issue #902

## Summary

Adds a native rewrite that drops a MINIMUM or MAXIMUM input which can never set
the aggregate. The caller proves it one of two ways: bounds on every product
(caller `ObservedRange`s, squash-profile ranges and constant neurons), or a full
pass (`AggregateTrace`: the source values the neuron read on every record). Safe
compaction then removes what the drop orphans, such as a hidden neuron whose
only outward synapse was a dropped input. Corpus-dependent candidates go through
a scored gate that keeps them only on a strictly higher paired score.

Closes #902.

## Spec

### Intent and Rationale

- The issue measured real gains on production-trainer creatures from removing
  dominated MIN/MAX inputs. Core must not scan a corpus, so the proof arrives as
  caller evidence (ranges or traces) and core only checks it.
- Both proof routes run on `f32` products (`value * (weight as f32)`), the same
  width as the forward pass, so "never changes the aggregate" holds bit for bit
  and is not only approximately true.
- Shape mirrors #899 (`fold_observed_constants` / `score_observed_constants`):
  one unscored candidate builder and one scored gate built on the shared
  `score_trial` / `improves`. Nothing is copied.

### Essential Design Decisions

- Bounds route (MINIMUM; MAXIMUM mirrors it). `k` is the first input with the
  smallest product upper bound `h`, and it is never dropped. Another input drops
  when its lower bound is `> h`, or `== h` with `h != 0`. A nonzero tie is
  bit-identical. A zero tie is kept because the two zeros could differ in sign.
  Unbounded sources never drop and never dominate. A non-input neuron's profile
  range is widened to include 0, because `apply_limit_range` maps NaN to 0. A
  backward or self read is widened to include 0, because it may see the initial
  state.
- Trace route: an input goes only when, on every traced record, a simulation of
  the remaining inputs (first strictly smaller/larger product wins, with the
  same sentinel as `neuron_activation_scalar`) matches the original aggregate
  bit for bit. Ties, signed zero and NaN are therefore decided by the real
  comparison. The bounds route runs first, and the last input is never removed.
- The rewrite is not added to the `CompactMode::Safe` pipeline. A drop proven by
  profile and constant bounds alone is exact for every input, but adding a Safe
  rule would change default compaction for every consumer. It stays a separate
  entry point, and `AggregateDominanceDrop::requires_scoring()` tells the caller
  when the scored gate is required. It is true for a corpus-dependent drop
  (`corpus_dependent()`) and also whenever the Safe compaction after the drop
  rewrote anything (`compaction` lists the rules). Safe compaction is not
  globally exact: the identity-chain fold and the constant rewrites can move an
  `f32` term by an ulp, and they act on structure unrelated to the drop, so a
  profile-proven drop alone does not make the candidate exact. The review
  counterexample (a profile-only MAXIMUM drop beside an `IDENTITY` chain at
  `input-0 = 8388608`) is now a test.
- `ObservedRange` (new `compact_observed_range.rs`) is the range evidence
  #900/#904/#906 can reuse. No shared range type existed before this PR, and
  #899's `ObservedConstant` (a single value) is left as it is.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@c05c7bbce787 — since
  2026-12-04T09:31:35Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The dependency #908 is closed. #900, #904 and #906 are still open, so no other
  rewrite reads `ObservedRange` yet.
- The issue's paired `rust_scorer` results (for example, score
  0.4366334774334972 → 0.4366336274088486 with error unchanged) were measured on
  the private production sampler. They were not re-run here.

## Evidence

Backend/library change; no UI files touched. Behaviour is checked by
`neat-core/tests/compact_aggregate_dominance.rs` (26 tests). Its independent
oracle is the production forward pass: `compile_creature` + `activate` on the
creature before and after the drop, compared bit for bit across every record in
the claimed ranges or traces.

```mermaid
flowchart LR
    C[creature] --> V{validate ranges,<br/>traces, compile}
    V -->|refused| E[AggregateDominanceError]
    V --> B[bounds route per<br/>MIN/MAX neuron]
    B --> T[trace route over<br/>remaining inputs]
    T -->|nothing dropped| N[input unchanged,<br/>no compaction]
    T -->|drops| S[remove synapses,<br/>clear memetic,<br/>Safe compaction]
    S --> D[AggregateDominanceDrop]
    D --> G{requires_scoring?}
    G -->|yes| SC[score_dominated_aggregate_inputs:<br/>keep only on strictly higher score]
```

## Test Plan

- Added `neat-core/tests/compact_aggregate_dominance.rs` (26 tests). Each
  expected edge set is derived by hand in a comment beside its fixture. The
  cases are:
  - bounds route:
    - a MINIMUM drop
    - overlapping ranges drop nothing
    - an unbounded input never drops
    - a nonzero tie drops and a zero tie is kept
    - identical constant inputs leave exactly one
    - a MAXIMUM drop
    - a negative weight flips the product bound
    - a hidden neuron is removed by Safe compaction after its only outward edge
      drops
    - a profile-and-constant-only drop (`corpus_dependent == false`); it orphans
      a hidden neuron, so compaction runs and `requires_scoring` is true
    - a profile-and-constant-only drop that orphans nothing: no compaction,
      outputs bit-identical, `requires_scoring == false`
    - a profile-only drop beside a rounding-sensitive `IDENTITY` chain:
      compaction changes output-1 from about 0 to about 1 at
      `input-0 = 8388608`, `requires_scoring` is true, and the scored gate with
      a scorer that sees the output rejects the candidate
    - a backward read widened by the initial zero does not drop, with a forward
      control that does
  - trace route:
    - a MINIMUM drop, and one smaller record that keeps both inputs
    - a nonzero tie drops
    - with `-0.0` first, the input that selects `-0.0` is kept
    - a NaN observation never wins
    - identical traced inputs leave one
    - a MAXIMUM drop
  - refusals, each with a passing control and the uuid named in the message:
    - unknown uuid, reversed bound, non-finite bound, duplicate uuid
    - a creature that does not compile
    - each malformed trace shape
  - scored gate:
    - a scorer preferring fewer synapses accepts the drop (range and trace)
    - an equal score keeps the original
    - nothing to drop scores the baseline once with `candidate: None`
    - a failing scorer returns no creature
- One test added by this PR was tightened (`a_squash_profile_and_a_constant_alone_prove_a_drop_exactly`
  now also asserts the compaction fields); no base test was edited.
- `cargo test -p neat-core --test compact_aggregate_dominance`: 26 passed on the
  final code.
- `./quality.sh < /dev/null` on the final code: passed (exit 0). Across all suites
  2,121 tests passed and 0 failed. Clippy `-D warnings`, rustdoc `-D warnings`,
  fmt, markdownlint and Mermaid all passed.
- Docs: README gains the "Dominated MINIMUM / MAXIMUM inputs (Issue #902)"
  paragraph next to the #899 paragraph. No existing doc described this rewrite,
  so nothing else became false.

Not done or not checked: no JSON or WASM entry point (the issue did not ask for
one), no `wasm32` build, the downstream-consumers check was not run locally (the
API is purely additive), and NEAT-AI's real scorer was not run.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
