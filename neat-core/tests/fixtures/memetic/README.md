# What a creature remembers, as NEAT-AI had it

These record what NEAT-AI's TypeScript did with memetic records, on small random
creatures. `neat-core/tests/memetic.rs` holds `neat-core/src/memetic.rs` to every one
of them (NEAT-AI#4490).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Commit | `03c5b6f` (9.1.148) |
| `remembered.json` | `inherited` is `memeticUpdate(parent, child)`, and `first` is `discover(parent, child)`, where the parent had a `score` |
| `restored.json` | `restored` is `restoreSource(creature)`, with `record` as its memetic record |
| `history.json` | `biases` and `weights` are `calculateTrajectoryMomentum` of each, and `ancestry` is `addToAncestry` with `createAncestorSnapshot`, which `FineTune` gave the next generation |

- Creatures and records are as `exportJSON()` saves them. An absent answer is
  `undefined`: there was no record to give, or no creature to put back.
- In `restored.json` the record stands apart from the creature, because reading a
  creature drops what its record says of neurons it does not have. Some records name
  such neurons on purpose.
- Biases and weights in `history.json` have labels, not UUIDs, because the
  calculation never looks at them.
- TypeScript grouped the weights of a record by the neuron they come from, so the
  order of two rows means something only within one of these groups.

The children differ from their parents in biases, weights, squashes, neurons or
synapses, or not at all. Runs in which TypeScript threw are left out.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate.
