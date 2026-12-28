# Recorded gradient by depth

`gradient_depth.json` holds what NEAT-AI's TypeScript measured at revision
`2aacbb85af27e8f22912e12aa826f6216d105f27`, using Deno 2.9.9. NEAT-AI#4488 deletes
that code, so this capture is what is left of it.

It holds 45 creatures drawn at random: 44 small ones and one of 60 hidden neurons.
About two in five may run backwards. Between them every cause of a zero gradient
was blamed at least ten times.

- `creature` is as NEAT-AI saves it, and `samples` has the inputs of one sample
  after another.
- `limit` is how many gradients of each depth the quantiles were read from, where
  `null` is the default.
- `profile` is what the probe answered. `serialChain` puts together the longest
  chain and what was measured along it, where `measured` is how many of its
  neurons were not an output.

Every count is exact. The sizes of the gradients are compared to 1 part in a
million, as the activations and slopes behind them are `f32`.
