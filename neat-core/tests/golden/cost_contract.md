# Recorded cost contract

`cost_contract.json` holds what NEAT-AI's TypeScript answered for its costs at
revision `2aacbb85af27e8f22912e12aa826f6216d105f27`, using Deno 2.9.9.
NEAT-AI#4487 deletes that code, so this capture is what is left of it.

`records` holds 34 records of one to six outputs and each cost's error for
them, in the order of `costs`. The first 24 are drawn at random: probabilities,
yes or no targets, targets of -1 or 1, and values up to 1,000. The last ten are
edges: a target of zero, an output equal to its target, and values too small for
a logarithm. `{"outside": 1}` marks a record cross entropy refused, with the
output it named.

`contract` holds one row for each name: the seven costs,
`BINARY_CROSS_ENTROPY`, and four names that are none of them. `finalised` is
the dataset figure for a sum of 12.5 over 5 records. `outputSquash` has one
entry for each of `outputCounts`. `stops` has one row for each of `stopTargets`
and one letter for each of `stopErrors`: `Y` where a run with that error has met
that target.

The Rust test allows a relative difference of `2e-7` for `MSE`, `RMSE` and
`MAE`, because core subtracts in `f32` and the TypeScript did in `f64`, and
`1e-12` for the others, which add up the outputs in the opposite order. Both are
absolute below 1. Every other field is exact.
