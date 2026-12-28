# Recorded father alignment

`father_alignment.json` holds what NEAT-AI's TypeScript answered at revision
`3fb2f514d5f026acbb78647ea4ded4231b9ed6ca`. It is NEAT-AI's own
`test/fixtures/breed/alignment/cases.json`, recorded for NEAT-AI#4474.
NEAT-AI#4478 deletes that code.

- `mother` and `father` are creatures as NEAT-AI saves them.
- `syntheticAlignmentThreshold` is how alike they must be for location not to be
  used.
- `expected` is `createCompatibleFather` of the three: the father, renamed.
