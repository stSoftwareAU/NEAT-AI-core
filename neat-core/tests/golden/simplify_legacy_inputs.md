# Legacy simplify inputs

`simplify_legacy_inputs.json` preserves the `const json: CreatureExport` inputs
from NEAT-AI `test/optimize/simplify/{ABSOLUTE,COMPLEMENT,Constant,Cosine,IDENTITY,SINE,TAN}.ts`
at the checked-out migration source. JavaScript's `Math` constants and activation
`NAME` properties were evaluated with Deno; no topology or parameter was edited.

The Rust test retains the candidate/no-candidate requirements and checks outputs
through independent compiled forward passes. These are inputs, not a duplicated
TypeScript implementation or an output oracle that shares the rewrite code.
