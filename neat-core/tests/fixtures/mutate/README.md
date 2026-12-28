# One mutation or repair, as NEAT-AI made it

These record what NEAT-AI's TypeScript mutation operators, and the repair after
them, did to small random creatures, given the same random draws.
`neat-core/tests/mutate.rs` holds `Creature::mutate` and `Creature::repair` to every
one of them (NEAT-AI#4453).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Commit | `16ae08b` (9.1.106) |
| `removals.json` | `new SubSelfCon(creature).mutate(focus)` |
| `additions.json` | `new AddSelfCon(creature, options).mutate(focus)`, and `AddConnection`, `AddSkipConnection` |
| `values.json` | `new ModWeight(creature, options).mutate(focus)`, and `ModBias`, `ModActivation`, `SwapNeurons` |
| `neurons.json` | `new AddNeuron(creature, options).mutate(focus)`, and `SubNeuron`, `SubConnection` |
| `repairs.json` | `creature.fix({ forwardOnly })`, at `7e48991` (9.1.107), after one to three random cuts, zeroed weights or changes of squash |
| `input` / `saved` | `exportJSON()` before, `exportJSONUnchecked()` after |

- `focus` is absent for the whole creature.
- `draws` is what the random source answered, in order. A removal makes one call
  at most, so it has `draw` instead, and `used`, how many calls there were.
- `options` is absent for the defaults.
- `site` is the neuron changed, and `saved` the result. Without `saved` nothing
  changed. `ModWeight` and `ModBias` kept no `site`, and `SubNeuron`'s is left out:
  it was the neuron that took the removed one's place.
- The third to sixth draws of an `AddNeuron` are the UUID TypeScript gave the new
  neuron, which it asked the platform for.

The removals were picked from 3,000 recorded runs to cover every squash and every
outcome. 2,874 of those runs come out the same here. TypeScript threw on 82, and
the other 44 are the differences listed in the `mutate` module docs.

The additions were picked from 6,000, of which 5,403 come out the same. The other
597 have a frozen neuron, an `IF`, a `MINIMUM` or a `MAXIMUM` that the module docs
list.

The changes of value were picked from 6,000, of which 5,636 come out the same.
The other 364 are of the kinds the module docs list: all but 48 are a frozen
neuron guessed, or a squash offered more than once.

The neurons added or removed, and the connections removed, were picked from 6,000,
of which 5,086 come out the same. TypeScript threw on 62 more, and 68 differ only
in the last digits of a number, or in how a constant's value is shared between its
bias and its weight. The other 784 are of the kinds the module docs list, or drew
again for a weight below 1e-7.

The repairs were picked from 6,000, of which 5,351 come out the same, and 427 more
do but took a different number of draws. TypeScript threw on 41 of the other 222,
21 differ only in the last digits of a number, and the rest are of the kinds the
module docs list.

`SubBackCon` and `AddBackCon` took and made forward connections (NEAT-AI#4464,
NEAT-AI#4466), so their runs are gone from the first two files, though the counts
above include them.

Only runs that agree are kept, and `tests/mutate.rs` pins each difference by hand.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate, or a decision that belongs in that list.
