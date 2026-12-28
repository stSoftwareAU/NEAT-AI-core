// Gate tests for the shipped wasm_activation bundle — Issue #541.
//
// The July 2026 spike recorded a *silent* failure mode: `wasm-bindgen` 0.2.108
// exited 0 on a wasm64 module while stripping every binding out of the
// generated glue, so the packaging step happily tarred an artefact with no
// working API. These tests pin the checks that turn that class of failure into
// a loud one, and they run against synthetic modules/glue so they need no
// nightly build.
//
// "What" tests (AGENTS.md): every case calls the real gate function with real
// bytes and asserts on the observable outcome — the returned report, or the
// thrown error.
//
// Run: deno test tests/wasm64_bundle_gate_test.ts

import { assert, assertEquals, assertThrows } from "@std/assert";
import {
  assertBundleExportSurface,
  assertMemory64,
  glueExportNames,
  MEMORY64_INDEX_FLAG,
  parseMemoryLimits,
  REQUIRED_GLUE_EXPORTS,
  REQUIRED_WASM_EXPORTS,
  wasmExportNames,
} from "../scripts/wasm64_bundle_gate.ts";
import {
  buildMemory64Module,
  WASM32_MAX_PAGES,
} from "./wasm64_memory64_smoke.ts";

/** Assemble a module carrying a 32-bit memory and the named function exports. */
function buildWasm32Module(exportNames: string[]): Uint8Array<ArrayBuffer> {
  const leb = (n: number): number[] => {
    const out: number[] = [];
    let v = n;
    do {
      let b = v & 0x7f;
      v = Math.floor(v / 128);
      if (v !== 0) b |= 0x80;
      out.push(b);
    } while (v !== 0);
    return out;
  };
  const section = (
    id: number,
    body: number[],
  ) => [id, ...leb(body.length), ...body];
  const name = (s: string) => [s.length, ...[...s].map((c) => c.charCodeAt(0))];

  // One type: () -> (), one function using it, one 32-bit memory.
  const types = section(0x01, [0x01, 0x60, 0x00, 0x00]);
  const funcs = section(0x03, [0x01, 0x00]);
  const mem = section(0x05, [0x01, 0x00, ...leb(1)]); // flags 0x00 => i32 memory
  const exportBody: number[] = [
    ...leb(exportNames.length + 1),
    ...name("memory"),
    0x02,
    0x00,
  ];
  for (const n of exportNames) exportBody.push(...name(n), 0x00, 0x00);
  const exportSec = section(0x07, exportBody);
  const body = [0x00, 0x0b];
  const code = section(0x0a, [0x01, ...leb(body.length), ...body]);

  const parts = [
    0x00,
    0x61,
    0x73,
    0x6d,
    0x01,
    0x00,
    0x00,
    0x00,
    ...types,
    ...funcs,
    ...mem,
    ...exportSec,
    ...code,
  ];
  const out = new Uint8Array(new ArrayBuffer(parts.length));
  out.set(parts);
  return out;
}

/** Glue text that declares every symbol wasm-bindgen would emit for the bundle. */
function completeGlue(): string {
  const lines = REQUIRED_GLUE_EXPORTS.map((sym) =>
    sym[0] === sym[0].toUpperCase()
      ? `export class ${sym} {}`
      : `export function ${sym}() {}`
  );
  return ["export function initSync() {}", ...lines].join("\n");
}

Deno.test("parseMemoryLimits reports the i64 index bit for a Memory64 module", () => {
  const limits = parseMemoryLimits(buildMemory64Module(WASM32_MAX_PAGES + 128));
  assertEquals(limits.count, 1);
  assert(limits.isMemory64);
  assertEquals(limits.flags & MEMORY64_INDEX_FLAG, MEMORY64_INDEX_FLAG);
});

Deno.test("parseMemoryLimits reports a plain wasm32 memory as not Memory64", () => {
  const limits = parseMemoryLimits(buildWasm32Module([]));
  assertEquals(limits.count, 1);
  assertEquals(limits.isMemory64, false);
  assertEquals(limits.flags & MEMORY64_INDEX_FLAG, 0);
});

Deno.test("assertMemory64 rejects an i32-memory artefact by name", () => {
  const err = assertThrows(
    () => assertMemory64(buildWasm32Module([]), "wasm_activation_bg.wasm"),
    Error,
  );
  assert(
    err.message.includes("wasm_activation_bg.wasm"),
    `error must name the artefact: ${err.message}`,
  );
  assert(
    /i32|32-bit/.test(err.message),
    `error must say the memory is 32-bit: ${err.message}`,
  );
});

Deno.test("assertMemory64 accepts a genuine (memory i64 ...) artefact", () => {
  const limits = assertMemory64(
    buildMemory64Module(WASM32_MAX_PAGES + 128),
    "fixture.wasm",
  );
  assert(limits.isMemory64);
});

Deno.test("wasmExportNames lists every export declared by the module", () => {
  const names = wasmExportNames(
    buildWasm32Module(["squash", "__wbindgen_malloc"]),
  );
  assertEquals(names.includes("memory"), true);
  assertEquals(names.includes("squash"), true);
  assertEquals(names.includes("__wbindgen_malloc"), true);
  assertEquals(names.includes("compilednetwork_activate"), false);
});

Deno.test("glueExportNames picks up both function and class bindings", () => {
  const names = glueExportNames(
    "export function squash(t, v) {}\nexport class CompiledNetwork {}\n",
  );
  assertEquals(names.sort(), ["CompiledNetwork", "squash"]);
});

Deno.test("glueExportNames sees only the bootstrap in the glue wasm-bindgen 0.2.108 emitted", () => {
  // The recorded silent failure: the CLI exits 0 and writes initSync/init only,
  // so the bootstrap is present and not one binding of the real API is.
  const names = glueExportNames(
    "export function initSync(module) {}\nexport default init;\n",
  );
  assertEquals(names, ["initSync"]);
  for (const sym of REQUIRED_GLUE_EXPORTS) {
    assertEquals(names.includes(sym), false);
  }
});

Deno.test("assertBundleExportSurface passes a bundle carrying the full surface", () => {
  const report = assertBundleExportSurface(
    buildWasm32Module(REQUIRED_WASM_EXPORTS),
    completeGlue(),
  );
  assertEquals(report.missingWasm, []);
  assertEquals(report.missingGlue, []);
});

Deno.test("assertBundleExportSurface fails loud when the glue is a silent stub", () => {
  const err = assertThrows(
    () =>
      assertBundleExportSurface(
        buildWasm32Module(REQUIRED_WASM_EXPORTS),
        "export function initSync(module) {}\n",
      ),
    Error,
  );
  assert(
    /glue/i.test(err.message),
    `error must blame the glue: ${err.message}`,
  );
  for (const sym of REQUIRED_GLUE_EXPORTS) {
    assert(
      err.message.includes(sym),
      `error must list the missing binding ${sym}`,
    );
  }
});

Deno.test("assertBundleExportSurface fails loud when the wasm drops a required export", () => {
  const kept = REQUIRED_WASM_EXPORTS.filter((n) => n !== "__wbindgen_malloc");
  const err = assertThrows(
    () => assertBundleExportSurface(buildWasm32Module(kept), completeGlue()),
    Error,
  );
  assert(
    err.message.includes("__wbindgen_malloc"),
    `error must name the export: ${err.message}`,
  );
});

Deno.test("the required surface covers the activation entry points", () => {
  // Guards the list itself: dropping the network entry points would leave
  // the gate green on a bundle NEAT-AI cannot use. (Backprop left the WASM
  // surface with NEAT-AI #4240: training runs in NEAT-AI-Backpropagation.)
  for (
    const sym of [
      "compilednetwork_new",
      "compilednetwork_activate",
    ]
  ) {
    assert(REQUIRED_WASM_EXPORTS.includes(sym), `${sym} must be gated`);
  }
  assert(REQUIRED_GLUE_EXPORTS.includes("CompiledNetwork"));
});

Deno.test("required surface includes both typed compaction transports", () => {
  for (
    const name of [
      "fold_traced_constants_indexed",
      "has_duplicate_synapses_indexed",
    ]
  ) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});

Deno.test("required surface includes the mutation turn NEAT-AI calls", () => {
  // NEAT-AI#4453: every mutation NEAT-AI makes goes through this.
  const name = "mutate_creature_turn";
  assert(REQUIRED_WASM_EXPORTS.includes(name), `${name} must be gated in wasm`);
  assert(REQUIRED_GLUE_EXPORTS.includes(name), `${name} must be gated in glue`);
});

Deno.test("required surface includes the error recorder NEAT-AI calls", () => {
  // NEAT-AI#4417: Discovery records each sample's errors only through this.
  for (const name of ["errorrecorder_new", "errorrecorder_record"]) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
  }
  assert(REQUIRED_GLUE_EXPORTS.includes("ErrorRecorder"));
});

Deno.test("required surface includes the output-weights rule NEAT-AI calls", () => {
  // NEAT-AI#4339: NEAT-AI validates outputWeights only through this export,
  // so a bundle without it would leave NEAT-AI with no rule at all.
  assert(REQUIRED_WASM_EXPORTS.includes("validate_output_weights"));
  assert(REQUIRED_GLUE_EXPORTS.includes("validate_output_weights"));
});

Deno.test("required surface includes the cost contract NEAT-AI calls", () => {
  // NEAT-AI#4487: NEAT-AI keeps no loss, cost table or stopping rule of its own.
  for (
    const name of [
      "cost_facts",
      "cost_record_error",
      "cost_finalise_mean",
      "cost_output_squash",
      "cost_should_stop_early",
      "is_better_champion",
    ]
  ) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});

Deno.test("required surface includes the training setup NEAT-AI calls", () => {
  // NEAT-AI#4488: NEAT-AI keeps no depth, synthetic connection or training
  // setting rule of its own.
  for (
    const name of [
      "neuron_depths",
      "serial_chains",
      "layer_bucket",
      "synthetic_connections",
      "untrained_connections",
      "training_config",
      "gradient_depth",
    ]
  ) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});

Deno.test("required surface includes the breeding rules NEAT-AI calls", () => {
  // NEAT-AI#4454: NEAT-AI neither compares, aligns nor crosses parents itself.
  // NEAT-AI#4480: nor does it choose them.
  for (
    const name of [
      "genetic_compatibility",
      "father_renames",
      "breed",
      "tournament_size",
      "shared_fitness",
      "group_relative_advantages",
      "soft_compatibility_gate",
      "most_diverse",
    ]
  ) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});

Deno.test("required surface includes the frozen structure rule NEAT-AI calls", () => {
  for (const name of ["check_frozen_structure", "refit_frozen"]) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});

Deno.test("required surface includes the score formula NEAT-AI calls", () => {
  // NEAT-AI#4303: Score.ts reaches the per-value penalty, its sum and mean,
  // the score formula and its magnitude coefficient only through these.
  for (
    const name of [
      "value_penalty",
      "magnitude_penalty",
      "mean_magnitude_penalty",
      "sum_magnitude_penalties",
      "calculate_score",
      "magnitude_cost",
    ]
  ) {
    assert(
      REQUIRED_WASM_EXPORTS.includes(name),
      `${name} must be gated in wasm`,
    );
    assert(
      REQUIRED_GLUE_EXPORTS.includes(name),
      `${name} must be gated in glue`,
    );
  }
});
