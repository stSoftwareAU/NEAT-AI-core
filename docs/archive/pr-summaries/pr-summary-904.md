# Drop an input that cannot change a saturated squash (Issue #904)

## Summary

Adds `drop_saturated_inputs` (`neat-core/src/compact_saturated_input.rs`). It
handles a hidden or output neuron whose RELU, RELU6, HARD_TANH, STEP or BIPOLAR
squash is saturated on one flat side for every record. Each inward synapse is
dropped in synapse order when the preactivation of the synapses still kept,
re-proven with its own f32 rounding margin, gives the same constant bit for bit.
At least one inward synapse always stays, and so does the saturated neuron. A
dropped hidden or constant source left with no outward synapse is then removed
through the canonical orphan cascade (`remove_with_orphan_cascade`). The proof
is #900's machinery: `prove_flat` in `compact_flat_squash.rs` was split so that
its interval, margin and scorer-agreement half is now
`pub(crate) fn flat_constant`. That one function serves both rewrites. Closes
#904.

## Spec

### Intent and Rationale

- #900 folds a whole flat hidden neuron into its consumers. That fold is not
  available for an output neuron, and it may not help where consumers keep the
  edge (IF conditions, discontinuous squashes). This rewrite keeps the neuron
  and prunes the inputs that cannot move it.
- Reusing `flat_constant` means there is one proof of "saturated with this
  constant" (Issue: "Reuse its range and saturation proof machinery, not another
  implementation").

### Essential Design Decisions

- Before and after the drop, the neuron's activation is the same `f32` constant
  (bit-compared on the scalar and vectorised scorer paths). The rewrite is
  therefore exact wherever the evidence holds. A drop proven from squash and
  constant bounds alone is globally exact, so `requires_scoring()` is false. A
  drop whose proof read any caller `ObservedRange` is corpus-dependent, so
  `requires_scoring()` is true and the caller keeps it only on a strictly higher
  paired authoritative score. As with `fold_flat_squashes`, core returns a
  candidate and scores nothing. The rewrite is not wired into Safe compaction.
- I read "the remaining preactivation stays strictly on that same side" as: the
  kept set, widened by its own rounding margin, lies on a #900 flat side and
  gives the identical constant. A side change (for example HARD_TANH moving from
  -1 to 1) is therefore refused.
- Drops are greedy and in synapse order. This is deterministic, but it is not an
  optimal subset.
- A synapse that is frozen or touches a frozen neuron is never dropped, and a
  frozen neuron is never a target. A cascade that would reach frozen structure
  is refused by `check_frozen_topology`, giving
  `SaturatedInputError::FrozenTopology`. This matches `fold_flat_squashes`. The
  memetic record is cleared on a change.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@a89b0c195aab — since
  2026-12-04T11:25:14Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. Dependencies #900,
  #908 and #894 are closed.
- The issue's measured result (1 neuron and 2 synapses removed, error unchanged,
  score +1.20e-7) comes from the owner's private sampler run. It is not
  reproduced here.
  `a_hidden_neuron_left_without_outward_edges_is_removed_with_its_feeder_edge`
  covers the same structural shape.

## Evidence

This is a backend-only library change. Every test uses the original creature as
its oracle: it is compiled and activated (`compile_creature(..).activate`) on a
grid of records inside the claimed ranges, and its outputs must match the
result's bit for bit. The expected drops are derived by hand beside each test.

## Test Plan

- Added `neat-core/tests/saturated_input_drop.rs` (19 tests). The first 15 were
  written first and failed to compile while the API was missing. The four ReLU6
  and BIPOLAR tests were added afterwards, against the existing code, after the
  pre-PR verifier found those two squashes untested; their red runs are the
  mutation evidence below. Cases covered:
  - the ReLU low side: the first input is dropped and the last is kept;
  - each of the five squashes drops an input: ReLU (low side), STEP (high side,
    cascade case), HARD_TANH (high side, output case), and ReLU6 and BIPOLAR on
    both flat sides (`relu6_drops_an_input_on_its_high_side` / `_low_side`: bias
    10 gives 6, bias -5 gives 0; `bipolar_drops_an_input_on_its_high_side` /
    `_low_side`: bias 5 gives 1, bias -5 gives -1). Each also checks the
    original creature really outputs that constant across the grid before the
    drop;
  - a discriminating case where only the input whose removal keeps the side is
    dropped;
  - the cascade removes one neuron and two synapses;
  - an output target keeps itself;
  - a drop proven from profile bounds alone has `requires_scoring() == false`;
  - boundary and rounding-margin refusals;
  - a single inward edge is kept;
  - nothing drops when every removal would leave the side;
  - an unmeasured source gives no proof;
  - LOGISTIC (flat for #900 but not one of the five) is unchanged;
  - a frozen synapse is skipped and a frozen target is left alone;
  - a cascade into frozen structure is refused with `FrozenTopology`;
  - errors give `InvalidRange` and `InvalidCreature`.
- Mutation evidence: deleting `| SquashType::Relu6` from `is_piecewise_flat`
  turns both ReLU6 tests red, and deleting `| SquashType::Bipolar` turns both
  BIPOLAR tests red (17 passed, 2 failed in each run). Both mutations were
  reverted.
- `neat-core/tests/flat_squash_fold.rs` (31) and
  `neat-core/tests/flat_squash_tails.rs` (4) pass unchanged after the
  `flat_constant` extraction. No existing test was edited.
- `./quality.sh < /dev/null` was run on the final code head and passed ("All
  quality checks passed!").
- Docs: a README paragraph "Saturated-squash inputs (Issue #904)" was added, and
  an AGENTS.md frozen-topology "Host-driven rewrites" entry was added for
  `drop_saturated_inputs`.

Not done or not checked: the issue does not state an Acceptance Criteria list,
so no review blocks are recorded. The independent Spec and Standards reviewer
dispatch failed with an API rate-limit error (HTTP 429). The paired
authoritative scoring on a real corpus was not run here, because that is the
caller's step. The wasm32 target was not checked separately; the new code has no
wasm-specific paths.
