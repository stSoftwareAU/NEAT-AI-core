// Committed numeric-parity fixture for the wasm32 / wasm64 bundles — Issue #541.
//
// The fixture is committed JSON, `tests/wasm_arch_parity_fixture.json`: the
// network, the record batch, the loss entry points and the squash sweep. Both
// this module and the Rust `wasm-bundle-check` read it, so it has one owner, and
// a diff shows a changed weight instead of a changed blob.
//
// Coverage is deliberate. Widening `cfg(target_arch = "wasm32")` to the wasm
// family means the SIMD kernels in `simd.rs` now compile for a second address
// size, so the fixture has to reach them:
//
//   * synapse spans of 4, 8 and 12 — the 4-wide gather, the dual-accumulator
//     8-chunk walk, and a 0..3 remainder that must continue (not restart) the
//     running accumulator;
//   * both inline-squash tiers: Identity/ReLU/Logistic/Tanh (branched inline)
//     and Gelu (deferred to `apply_squash`);
//   * the aggregate squashes that bypass the lane-vectorised path entirely —
//     Minimum and Maximum, each as a hidden neuron and one as an output (HYPOT
//     code 35 left the fixture with Issue #831's load-time rejection, and Mean
//     code 37 with Issue #977's);
//   * a mixed-sign input distribution, so a lane or stride slip cannot cancel.

import fixture from "./wasm_arch_parity_fixture.json" with { type: "json" };

/** Squash-type ids, mirroring `SquashType::from_u8` in `neat-core/src/squash.rs`. */
export const SQUASH = {
  IDENTITY: 0,
  RELU: 1,
  LOGISTIC: 6,
  TANH: 7,
  GELU: 13,
  MINIMUM: 32,
  MAXIMUM: 33,
} as const;

/** Inputs consumed by the fixture network. */
export const NUM_INPUTS: number = fixture.numInputs;

/** Outputs produced by the fixture network. */
export const NUM_OUTPUTS: number = fixture.numOutputs;

/** Records in the packed batch built by {@link buildParityRecords}. */
export const NUM_RECORDS: number = fixture.records.length;

/** The `*_sum_batch_packed` loss entry points the parity check compares. */
export const LOSS_ENTRY_POINTS: readonly string[] = fixture.lossEntryPoints;

/** Squash types and arguments swept through `squash` and `derivative`. */
export const SQUASH_SWEEP: {
  readonly squashTypes: readonly number[];
  readonly values: readonly number[];
} = fixture.squashSweep;

/**
 * Serialise the fixture into the `CompiledNetwork::new` wire format:
 * `u32 num_neurons`, `u32 num_inputs`, then per non-input neuron
 * `f64 bias`, `u8 squash`, `u8 is_constant`, `u16 num_synapses`, and per
 * synapse `u16 from_index`, `u8 synapse_type`, `u8 padding`, `f64 weight`.
 */
export function buildParityNetwork(): Uint8Array<ArrayBuffer> {
  const neurons = fixture.neurons;
  const numNeurons = NUM_INPUTS + neurons.length;
  const size = 8 +
    neurons.reduce((acc, n) => acc + 12 + n.synapses.length * 12, 0);
  const buffer = new ArrayBuffer(size);
  const view = new DataView(buffer);
  let o = 0;
  view.setUint32(o, numNeurons, true);
  o += 4;
  view.setUint32(o, NUM_INPUTS, true);
  o += 4;
  for (const neuron of neurons) {
    view.setFloat64(o, neuron.bias, true);
    o += 8;
    view.setUint8(o++, neuron.squash);
    view.setUint8(o++, 0); // is_constant
    view.setUint16(o, neuron.synapses.length, true);
    o += 2;
    for (const s of neuron.synapses) {
      view.setUint16(o, s.from, true);
      o += 2;
      view.setUint8(o++, 0); // synapse_type CONDITION/NORMAL
      view.setUint8(o++, 0); // padding
      view.setFloat64(o, s.weight, true);
      o += 8;
    }
  }
  return new Uint8Array(buffer);
}

/** Input values for record `index`, spanning both signs and a zero. */
export function buildParityInput(index: number): Float32Array {
  return Float32Array.from(fixture.records[index].input);
}

/**
 * The packed `[inputs…, targets…]` batch the `*_sum_batch_packed` loss entry
 * points scan. Stride is `NUM_INPUTS + NUM_OUTPUTS`; {@link NUM_RECORDS} is odd
 * and above 8 so the 8-record group, the 4-record group and the scalar tail all
 * run in one call.
 */
export function buildParityRecords(): Float32Array {
  const stride = NUM_INPUTS + NUM_OUTPUTS;
  const records = new Float32Array(NUM_RECORDS * stride);
  for (let r = 0; r < NUM_RECORDS; r++) {
    records.set(buildParityInput(r), r * stride);
    records.set(fixture.records[r].targets, r * stride + NUM_INPUTS);
  }
  return records;
}

/** The raw IEEE-754 bit patterns behind a float array, as hex words. */
export function bitPatterns(values: Float32Array | Float64Array): string[] {
  const view = new DataView(
    values.buffer,
    values.byteOffset,
    values.byteLength,
  );
  const out: string[] = [];
  if (values instanceof Float32Array) {
    for (let i = 0; i < values.length; i++) {
      out.push(view.getUint32(i * 4, true).toString(16).padStart(8, "0"));
    }
  } else {
    for (let i = 0; i < values.length; i++) {
      out.push(view.getBigUint64(i * 8, true).toString(16).padStart(16, "0"));
    }
  }
  return out;
}

/** A single f64 scalar's bit pattern, for the loss-sum comparisons. */
export function scalarBitPattern(value: number): string {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value, true);
  return view.getBigUint64(0, true).toString(16).padStart(16, "0");
}
