# Legacy orphan bias activation capture

`orphan_activation_legacy.json` records direct TypeScript scalar `squash(bias)`
results from NEAT-AI revision `29597761564221b8883417a72216b43623473de1`, using
Deno 2.9.8. The oracle never calls the Rust/WASM activation implementation.

The conversion is defined by `src/compact/OrphanedNeuronCleanup.ts`: scalar
activations use their f64 JavaScript method; aggregate activations have no such
method and retain the original bias. Each of the 38 canonical core squashes is
captured at 25 finite values, including saturation boundaries, tiny values,
ordinary fractional biases and finite values larger than f32 can represent.
The inputs and results are stored in every row, so regenerating the capture
requires only `Activations.find(row.name)` and its scalar method when present.

The native test permits a few f64 ulps for platform transcendental functions
(relative tolerance `4e-15`, with unit absolute floor). A separate bit-exact
IDENTITY test prevents the f32 round-trip regression; its error is many orders
larger than this tolerance. This fixture describes structural conversion only,
not the forward kernel's separate f32 arithmetic contract.
