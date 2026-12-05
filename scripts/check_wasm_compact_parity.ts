// check_wasm_compact_parity.ts — native vs WASM parity for the compaction API
// (Issue #779).
//
// Usage:
//   deno run --allow-read scripts/check_wasm_compact_parity.ts <pkg-dir> [golden.json ...]
//
// There is one Rust implementation behind `compact_creature_json` natively and
// the `#[wasm_bindgen]` `compact_creature(request) -> string` export. The
// golden records under `neat-core/tests/golden/` hold each request and the
// answer **native** gives it; this script drives the built bundle through the
// same requests and compares. It is the sibling of
// `scripts/check_wasm_prune_parity.ts` and reuses that script's comparator and
// bundle loader rather than copying them.
//
// # What "parity" means here, exactly
//
// Everything a representation can carry exactly is compared exactly: keys,
// array lengths, uuids, reason codes, messages, booleans and integers.
// Floating-point values go through `compareAnswer`, so they agree to the prune
// script's `FLOAT_TOLERANCE` (1e-9, relative) rather than bit for bit. That
// absorbs f64-level rounding only. Compaction folds f32 results widened to f64,
// where one f32 ulp is about 6e-8, so a one-ulp f32 libm difference between the
// host and the wasm bundle in a folded squash value is NOT absorbed: it turns
// this gate red, and the golden record or the tolerance must then be revisited.
//
// # Why `provenance.crateVersion` is checked for presence, then dropped
//
// Every ok answer stamps the crate version, which changes on every release
// bump, so the golden records have it removed and it cannot be pinned. The
// answer from wasm must still carry it — a bundle that forgot the provenance
// stamp is a defect — so it is checked present and non-empty, and then removed
// from a copy before the comparison. Every other provenance field
// (`sourceRevision`, `mode`) is compared exactly.
//
// # Why the request is sent as the recorded `requestText`, never re-serialised
//
// A malformed-request answer quotes serde's error, which ends in a byte column
// into the request text (`at line 1 column 477`). `JSON.stringify` does not
// reproduce the bytes native was handed — it writes `-2.0` as `-2` — so a
// re-serialised request moves that column and a correct bundle fails the gate.
// Each record therefore carries `requestText`, the exact string native
// answered, and this script hands that string to the bundle verbatim.

import { isDeepStrictEqual } from "node:util";
import { compareAnswer, loadBundle } from "./check_wasm_prune_parity.ts";

/** One recorded request and the answer the native ABI gives it. */
export interface CompactGoldenCase {
  name: string;
  note: string;
  // deno-lint-ignore no-explicit-any
  request: any;
  /** The exact wire string native answered; sent to the bundle verbatim. */
  requestText: string;
  // deno-lint-ignore no-explicit-any
  response: any;
}

/** Where the golden records live, relative to the repository root. */
export const GOLDEN_PATHS = [
  "neat-core/tests/golden/compact_wasm_parity.json",
  "neat-core/tests/golden/compact_unused_wasm_parity.json",
];

function isObject(value: unknown): boolean {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Parse one golden record, refusing one that would grade nothing. */
export function parseGolden(
  text: string,
  path: string = GOLDEN_PATHS[0],
): CompactGoldenCase[] {
  const cases = JSON.parse(text);
  if (!Array.isArray(cases) || cases.length === 0) {
    throw new Error(
      `${path} carries no cases — the parity gate would pass vacuously`,
    );
  }
  cases.forEach((entry, i) => {
    const label = typeof entry?.name === "string" ? entry.name : `#${i}`;
    if (typeof entry?.name !== "string") {
      throw new Error(`${path}: case ${label} has no string name`);
    }
    if (!isObject(entry.request)) {
      throw new Error(`${path}: case ${label} has no object request`);
    }
    if (typeof entry.requestText !== "string" || entry.requestText === "") {
      throw new Error(`${path}: case ${label} has no requestText wire string`);
    }
    if (!isDeepStrictEqual(JSON.parse(entry.requestText), entry.request)) {
      throw new Error(
        `${path}: case ${label} has a requestText that does not parse to its request`,
      );
    }
    if (!isObject(entry.response)) {
      throw new Error(`${path}: case ${label} has no object response`);
    }
  });
  return cases;
}

/** Concatenate several parsed records, refusing a name used twice. */
export function mergeGoldens(
  lists: CompactGoldenCase[][],
): CompactGoldenCase[] {
  const seen = new Set<string>();
  const merged: CompactGoldenCase[] = [];
  for (const list of lists) {
    for (const entry of list) {
      if (seen.has(entry.name)) {
        throw new Error(`duplicate golden case name: ${entry.name}`);
      }
      seen.add(entry.name);
      merged.push(entry);
    }
  }
  return merged;
}

/** Read, parse and concatenate the golden records. */
export async function loadGoldens(
  paths: string[] = GOLDEN_PATHS,
): Promise<CompactGoldenCase[]> {
  const lists: CompactGoldenCase[][] = [];
  for (const path of paths) {
    lists.push(parseGolden(await Deno.readTextFile(path), path));
  }
  return mergeGoldens(lists);
}

/**
 * Prepare a wasm answer for comparison against a recorded one.
 *
 * An ok answer must carry a non-empty `provenance.crateVersion`; it is then
 * removed from a copy, because the golden records cannot pin it. Failure
 * answers are returned as they are.
 */
export function normaliseAnswer(
  // deno-lint-ignore no-explicit-any
  answer: any,
  // deno-lint-ignore no-explicit-any
): { answer: any; problems: string[] } {
  const problems: string[] = [];
  if (!isObject(answer) || answer.ok !== true) return { answer, problems };

  const copy = structuredClone(answer);
  if ("safe" in copy || "aggressive" in copy) {
    for (const key of ["safe", "aggressive"]) {
      if (!isObject(copy[key]) || typeof copy[key].ok !== "boolean") {
        problems.push(`${key}: missing variant response`);
        continue;
      }
      const normalised = normaliseAnswer(copy[key]);
      copy[key] = normalised.answer;
      problems.push(
        ...normalised.problems.map((problem) => `${key}.${problem}`),
      );
    }
    return { answer: copy, problems };
  }
  const version = copy.provenance?.crateVersion;
  if (typeof version !== "string" || version === "") {
    problems.push("provenance.crateVersion: missing from wasm answer");
  }
  if (isObject(copy.provenance)) delete copy.provenance.crateVersion;
  return { answer: copy, problems };
}

/** The compaction surface a bundle must expose. */
export interface CompactApi {
  compact_creature(request: string): string;
}

/**
 * Drive every golden request through an already-loaded bundle and report the
 * differences. Separate from {@link checkBundle} so the comparison is graded
 * without a built bundle.
 */
export function checkAnswers(
  api: Partial<CompactApi>,
  golden: CompactGoldenCase[],
): string[] {
  if (typeof api.compact_creature !== "function") {
    throw new Error(
      "the bundle exports no compact_creature() — the compaction surface never reached wasm",
    );
  }

  const failures: string[] = [];
  for (const testCase of golden) {
    const raw = api.compact_creature(testCase.requestText);
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (error) {
      failures.push(
        `${testCase.name}: wasm answered something that is not JSON: ${error}`,
      );
      continue;
    }
    const { answer, problems } = normaliseAnswer(parsed);
    for (const difference of compareAnswer(testCase.response, answer)) {
      failures.push(`${testCase.name}: ${difference}`);
    }
    for (const problem of problems) {
      failures.push(`${testCase.name}: ${problem}`);
    }
  }
  return failures;
}

/** Load the bundle at `pkgDir` and grade its answers against the records. */
export async function checkBundle(
  pkgDir: string,
  golden: CompactGoldenCase[],
): Promise<string[]> {
  return checkAnswers(await loadBundle(pkgDir), golden);
}

if (import.meta.main) {
  const [pkgDir, ...goldenPaths] = Deno.args;
  if (!pkgDir) {
    console.error(
      "usage: deno run --allow-read scripts/check_wasm_compact_parity.ts <pkg-dir> [golden.json ...]",
    );
    Deno.exit(2);
  }

  const golden = await loadGoldens(
    goldenPaths.length > 0 ? goldenPaths : GOLDEN_PATHS,
  );
  const failures = await checkBundle(pkgDir, golden);
  if (failures.length > 0) {
    console.error(
      `❌ native/WASM compaction parity failed on ${failures.length} difference(s):`,
    );
    for (const failure of failures) console.error(`   ${failure}`);
    Deno.exit(1);
  }
  console.log(
    `✅ native/WASM compaction parity: ${golden.length} cases agree`,
  );
}
