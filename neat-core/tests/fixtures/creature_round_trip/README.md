# Load and save, as NEAT-AI does it

`mutated.json` records what NEAT-AI's TypeScript does with 131 creatures: the
bytes it saves, or the class, reason and message it refuses with. Each is one of
NEAT-AI's own test creatures after one to three random changes, named in
`mutations`. `neat-core/tests/creature_round_trip.rs` holds this crate's
`Creature` to every one of them (NEAT-AI#4452).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Commit | `68776f9` (9.1.104) |
| Loaded by | `fromJSON(input, validate, Creature, "fuzz", { throwOnRecurrent })` |
| `saved` / `traced` | `JSON.stringify` of `exportJSON()` / `traceJSON()` |

`traced` is there only where it differs from `saved`.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate, or a decision that belongs in the list of differences in the
`creature_load` module docs.
