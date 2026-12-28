# One mutation, as NEAT-AI made it

These record what NEAT-AI's TypeScript mutation operators did to small random
creatures, given the same random draws. `neat-core/tests/mutate.rs` holds
`Creature::mutate` to every one of them (NEAT-AI#4453).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Commit | `16ae08b` (9.1.106) |
| `removals.json` | `new SubSelfCon(creature).mutate(focus)`, and `SubBackCon` |
| `additions.json` | `new AddSelfCon(creature, options).mutate(focus)`, and `AddBackCon`, `AddConnection`, `AddSkipConnection` |
| `values.json` | `new ModWeight(creature, options).mutate(focus)`, and `ModBias`, `ModActivation`, `SwapNeurons` |
| `input` / `saved` | `exportJSON()` before, `exportJSONUnchecked()` after |

- `focus` is absent for the whole creature.
- `draws` is what the random source answered, in order. A removal makes one call
  at most, so it has `draw` instead, and `used`, how many calls there were.
- `options` is absent for the defaults.
- `site` is the neuron changed, and `saved` the result. Without `saved` nothing
  changed. `ModWeight` and `ModBias` kept no `site`.

The removals were picked from 3,000 recorded runs to cover every squash and every
outcome. 2,874 of those runs come out the same here. TypeScript threw on 82, and
the other 44 are the differences listed in the `mutate` module docs.

The additions were picked from 6,000, of which 5,403 come out the same. The other
597 have a frozen neuron, an `IF`, a `MINIMUM` or a `MAXIMUM` that the module docs
list.

The changes of value were picked from 6,000, of which 5,636 come out the same.
The other 364 are of the kinds the module docs list: all but 48 are a frozen
neuron guessed, or a squash offered more than once.

Only runs that agree are kept, and `tests/mutate.rs` pins each difference by hand.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate, or a decision that belongs in that list.
