# Recorded error attribution capture

`record_attribution.json` holds 115 small random creatures and what the
TypeScript `Creature.record()` recorded for each, from NEAT-AI revision
`d609fa965d2789b87637c61deae00eaa7bfd82a2`, using Deno 2.9.9. That recorder is
deleted by NEAT-AI#4417, so this capture is what is left of it. It never ran core's recorder, but it did call
core's scalar unsquash, value error and elastic split, as the recorder always
had.

Each creature has 3 inputs, a constant, 8 hidden neurons and 2 outputs. Every
one of the 35 squashes leads three creatures: one with ordinary weights and the
activations of a forward pass, one with activations drawn at random from each
neuron's range, and one with random activations, targets up to 50 and weights
from 0 to 5,000. A tenth of the targets equal the activation already there, and
an eighth of the neurons feed themselves. That is 105. The last ten were picked
from 21,000 more, because each fails when one rule the first 105 do not reach is
broken: how links are counted when a neuron feeds itself, ties between equal
branches, the upper range boundary, more than one round of redistribution, and
when an aggregate may be skipped.

A row holds the packed creature (`RecordTopologyInput`'s fields), the sample,
and `recorded`: `[neuron, value, error]` in the order the walk met each neuron,
with `null` for a neuron that was weighed as a parent but given no error.

The Rust test allows a relative difference of `1e-6` (absolute below 1). The
TypeScript scored saturation in `f64` where core uses `f32`, and native `f32`
transcendental functions round differently from the wasm ones. Those are the only
two differences: with core's saturation score patched into the TypeScript, the
wasm build agreed with it to the last bit on those 21,000 creatures.

## Changed since the capture

Issue #1103 corrected core's Mish slope, which the recorder divides by. The entries it
moved, 24 in 9 creatures that all have a Mish neuron, were replaced. In eight of
them the first Mish neuron's error changed by exactly the old slope over the
true one, and the others follow from it. In `Mish-2-82` an output sits at an
input of 23, where the old slope was almost 0 and the output got no error; it
now gets the full -17.19, and the walk reaches one more neuron.
