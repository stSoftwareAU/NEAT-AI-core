# record_attribution: share a sample's output error back through the creature

## Summary

NEAT-AI's Discovery records, for every sample, how much of the output error each
neuron answers for. That walk was still TypeScript, and slow: about 106 ms a
sample on a 13,284-neuron creature, and it never finished on one of the same size
made mostly of `IF` neurons, because each path into a net of aggregates walked
the whole net again.

This adds the walk to core as `record_attribution`, and exports it to WASM as
`ErrorRecorder`. NEAT-AI#4417 then calls it and deletes the TypeScript.

## Spec

### Intent and Rationale

Error attribution is numeric work over a whole creature, so it belongs in core
with the squash, unsquash and safe-zone rules it is built from. It is separate
from `topological_backprop`: training adjusts a creature, this only measures one.

### Essential Design Decisions

- **The topology crosses once.** `RecordTopology::new` checks and packs the
  creature; each `record` sends only the activations and targets.
- **An explicit stack.** A creature can be thousands of neurons deep and the wasm
  stack is small. A chain of 200,000 neurons is tested.
- **Aggregates settle.** Once nothing below an aggregate can change, it is not
  walked again. This changes no answer; it is what makes `IF`-heavy creatures
  finish.
- **Refusals are loud.** Mismatched slices, a source that is not a neuron, a
  target that is not a number, and aggregates that feed each other are each a
  `RecordError`. The TypeScript threw a generic "Excessive record()" for the last.
- **Saturation is scored in `f32`**, by core's own `safe_zone`, which training
  already uses. The TypeScript scored it in `f64`.

The public API change is additive.

## Evidence

Backend/WASM change, with no web interface to screenshot.

**Parity.** The wasm build was compared with the original TypeScript on 21,000
random creatures (163,546 recorded neurons, all 35 squashes). With core's `f32`
saturation score patched into the TypeScript, all 163,546 agreed to the last bit.
Without the patch, 99.6% did, and nearly all the rest differed by less than one
part in a million. 115 of the creatures are committed as
`neat-core/tests/golden/record_attribution.json`.

**Speed**, for one sample, packing the creature each time:

| Creature (13,284 neurons) | TypeScript | This |
|---------------------------|------------|------|
| Ordinary (`TANH`) | 106.5 ms | 12.7 ms |
| Mostly `IF` | did not finish | 11.6 ms |

**The tests bite.** 39 single-line mutations of the walk were tried by hand
against `tests/record_attribution.rs`: the branch conditions, the clamps, the
range boundaries, the feasibility gate, the redistribution rounds, visiting
order, self-links, zero weights, fixed parents, the settled rule and the cycle
guard. 36 fail it. The three that pass cannot change an answer:

- dropping the `1e-8` tolerance on a standard neuron, because
  `apply_calculate_error` already returns 0 there;
- recomputing a parent's value rather than reusing it, which gives the same sum;
- letting an aggregate wait for every parent to settle rather than only the ones
  it can select, which is slower, not different.

### Security self-check

- Every slice length and every synapse source is checked before anything is
  indexed, so a bad creature is an error and not an out-of-bounds panic.
- No new dependency, and no filesystem, shell or network surface.

## Test Plan

Added:

- `neat-core/tests/record_attribution.rs`, 8 tests: the capture, shares by
  squared weight, a later request reaching what an earlier one did not, 60 layers
  of `IF`, the 200,000-neuron chain, and the four refusals.
- `tests/wasm64_bundle_gate_test.ts`: a bundle without `ErrorRecorder` is refused.

No existing test was changed or removed.
