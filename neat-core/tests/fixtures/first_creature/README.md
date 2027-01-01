# First creatures, as NEAT-AI made them

These record the creatures that NEAT-AI's TypeScript made of the random numbers in
`draws`. `neat-core/tests/first_creature.rs` holds `Creature::with_layers`,
`Creature::for_problem` and `Creature::for_dataset` to every one of them (Issue #1148).

| | |
|---|---|
| Source repository | [`stSoftwareAU/NEAT-AI`](https://github.com/stSoftwareAU/NEAT-AI) |
| Version | 9.1.199 |
| `layout` | `new Creature(inputs, outputs, options)`, with `layers` and `outputLayer` |
| `inputs`, `outputs` and `hints` | `creatureForProblem(spec)` |
| `records` and `hints` | `creatureForDataset(records, options)` |
| `creature` | `exportJSON()`, with the hidden neurons called `hidden-0`, `hidden-1` and so on |

Every squash is given, because the TypeScript drew them from a list in another
order. It still made such a draw for an output whose squash was given. The recording
left that draw out.

There was also a creature without hidden layers. Its weights were all positive, and
since Issue #1164 they have both signs, so that case is gone.

Do not edit a case to make a test pass. One that disagrees is a mistake in this
crate, or a decision that belongs in the docs of `first_creature.rs`.
