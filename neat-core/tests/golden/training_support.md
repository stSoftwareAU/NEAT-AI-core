# Recorded training support

`training_support.json` holds what NEAT-AI's TypeScript answered at revision
`2aacbb85af27e8f22912e12aa826f6216d105f27`, using Deno 2.9.9. NEAT-AI#4488 deletes
that code, so this capture is what is left of it.

`creatures` holds 41: one with more inputs than the default limit, one with no
hidden neuron, 38 small ones drawn at random, and one of 130 neurons. About half
may run backwards. Neurons and connections are by index, inputs first:

- `neurons` has the type, squash and frozen mark of each neuron after the inputs,
  and `edges` has the ends of each connection, with its role into an `IF`.
- `depths` has each neuron's depth. `chains` has the first depth and the members
  of each serial chain. `buckets` has a letter for each neuron: `I` for
  input-adjacent, `M` for mid and `O` for output-adjacent.
- `synthetic` has the connections added for each `maxPerTarget`, where `null` is
  the default, in the order they were added, and how many were skipped.

`configs` has the settings for each set of `options` when the random source
answered `draw`, and how often it was asked. The last 16 name an option NEAT-AI no
longer has.

Every field is exact.
