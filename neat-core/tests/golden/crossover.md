# Recorded children

`crossover.json` holds what NEAT-AI's TypeScript answered at revision
`9a73699be7fe6b0b42efc6c089308ad5ff971029`. It is NEAT-AI's own
`test/fixtures/breed/crossover/cases.json`, recorded for NEAT-AI#4475.
NEAT-AI#4479 deletes that code.

- `mother` and `father` are creatures as NEAT-AI saves them. NEAT-AI reads one
  that does not say as forward-only.
- `options` are the [`BreedOptions`](../../src/crossover.rs).
- `draws` and `uuids` are the random answers it got, in order.
- `expected` is `Offspring.breed` of all these, or `null` where the parents had no
  child. The test leaves out its `memetic`, which stays NEAT-AI's to make.
