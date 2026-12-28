# One removal, as NEAT-AI made it

`removals.json` records what NEAT-AI's TypeScript mutation operators did to
small random creatures, given one random draw. `neat-core/tests/mutate.rs` holds
`Creature::mutate` to every one of them (NEAT-AI#4453).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Commit | `16ae08b` (9.1.106) |
| Changed by | `new SubSelfCon(creature).mutate(focus)`, `new SubBackCon(creature).mutate(focus)` |
| `input` / `saved` | `exportJSON()` before, `exportJSONUnchecked()` after |

- `focus` is absent for the whole creature.
- `draw` is what every call to the random source answered, and `used` how many
  calls there were.
- `site` is the neuron changed, and `saved` the result. Without `saved` nothing
  changed.

The set was picked from 3,000 recorded runs to cover every squash and every
outcome. 2,874 of those runs come out the same here. TypeScript threw on 82, and
the other 44 are the differences listed in the `mutate` module docs. Only runs
that agree are kept, and `tests/mutate.rs` pins each difference by hand.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate, or a decision that belongs in that list.
