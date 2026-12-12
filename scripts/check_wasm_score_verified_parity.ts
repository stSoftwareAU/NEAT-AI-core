// check_wasm_score_verified_parity.ts — native vs WASM parity for score-verified
// pruning (Issue #895).
//
// Usage:
//   deno run --allow-read scripts/check_wasm_score_verified_parity.ts <pkg-dir> [golden.json]
//
// The `#[wasm_bindgen]` export `score_verified_prune(request, scorer, expired)
// -> string` runs the same Rust implementation native callers reach. The
// golden record under `neat-core/tests/golden/` holds each request, the
// deterministic scorer it was recorded against, how many times that scorer was
// called, and the answer native gave. This script drives the built bundle
// through the same requests with a TypeScript twin of that scorer and compares.
// It is the sibling of `scripts/check_wasm_compact_parity.ts` and reuses
// `scripts/check_wasm_prune_parity.ts`'s comparator and bundle loader rather
// than copying them.
//
// # The twinned scorer
//
// A scorer is a callback, so parity needs one both sides can run. The Rust
// copy lives in `neat-core/tests/score_verified_wasm_parity.rs`; this file is
// its TypeScript twin. Per case, the golden's `scorer` spec says:
//
// - `answer: "throw"`: every call throws `Error("scorer refused")`.
// - `answer: "throwString"`: every call throws the bare string
//   `plain refusal`.
// - `answer: "throwObject"`: every call throws the plain object `{ code: 7 }`.
// - `answer: "throwGetter"`: every call throws an object whose `message`
//   accessor itself throws, the shape that would escape the WASM call if the
//   shim read the property without a catch.
// - `answer: "malformed"`: every call returns the string `not a score`.
// - `answer: "nonString"`: every call returns the number `42`.
// - `answer: "score"`: parse the trial creature; the score is
//   `-(synapses.length) - 1000 * (protect entries with no synapse whose
//   fromUUID and toUUID both match)`, returned as `{"score": <n>}`.
// - every invocation increments a call counter.
// - `deadline` (required) picks how the deadline callback behaves:
//   - `"poll"`: driven by `expireAfterScores`: `null` never expires; `n`
//     expires once the call counter has reached `n`.
//   - `"throws"`: every call throws `Error("clock broken")`.
//   - `"nonBoolean"`: every call returns the string `yes`.
//
// The deliberately contract-breaking kinds (non-string return, thrown
// non-Error values, throwing or non-boolean deadline) exist so every JS-side
// branch of the shim is graded, not just the well-behaved ones.
//
// The two copies are not compared by reading them. What ties them is the
// recorded `scorerCalls` and `response`: if the twins diverge, the call count
// or the answer differs and this gate goes red.
//
// # Why the request is sent as the recorded `requestText`, never re-serialised
//
// A malformed-request answer quotes serde's error, which ends in a byte column
// into the request text. `JSON.stringify` does not reproduce the bytes native
// was handed, so the exact string is recorded and sent verbatim.

import { isDeepStrictEqual } from "node:util";
import { compareAnswer, loadBundle } from "./check_wasm_prune_parity.ts";

/** How the deterministic scorer answers and when the deadline fires. */
export interface ScorerSpec {
  answer:
    | "score"
    | "malformed"
    | "throw"
    | "nonString"
    | "throwString"
    | "throwObject"
    | "throwGetter";
  deadline: "poll" | "throws" | "nonBoolean";
  protect: { fromUUID: string; toUUID: string }[];
  expireAfterScores: number | null;
}

/** Every accepted `scorer.answer`. */
export const ANSWER_KINDS = [
  "score",
  "malformed",
  "throw",
  "nonString",
  "throwString",
  "throwObject",
  "throwGetter",
] as const;

/** Every accepted `scorer.deadline`. */
export const DEADLINE_KINDS = ["poll", "throws", "nonBoolean"] as const;

/** One recorded request, scorer and the answer native gave it. */
export interface ScoreVerifiedGoldenCase {
  name: string;
  note: string;
  // deno-lint-ignore no-explicit-any
  request: any;
  /** The exact wire string native answered; sent to the bundle verbatim. */
  requestText: string;
  scorer: ScorerSpec;
  /** How many times native called the scorer. */
  scorerCalls: number;
  // deno-lint-ignore no-explicit-any
  response: any;
}

/** Where the golden record lives, relative to the repository root. */
export const GOLDEN_PATH =
  "neat-core/tests/golden/score_verified_wasm_parity.json";

function isObject(value: unknown): boolean {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Why a scorer spec is invalid, or `null` when it is valid. */
function scorerSpecProblem(spec: unknown): string | null {
  if (!isObject(spec)) return "is not an object";
  const s = spec as Record<string, unknown>;
  if (!(ANSWER_KINDS as readonly unknown[]).includes(s.answer)) {
    return `has unknown answer ${JSON.stringify(s.answer)} (accepted: ${
      ANSWER_KINDS.join(", ")
    })`;
  }
  if (s.deadline === undefined) {
    return `has no deadline (accepted: ${DEADLINE_KINDS.join(", ")})`;
  }
  if (!(DEADLINE_KINDS as readonly unknown[]).includes(s.deadline)) {
    return `has unknown deadline ${JSON.stringify(s.deadline)} (accepted: ${
      DEADLINE_KINDS.join(", ")
    })`;
  }
  if (
    !Array.isArray(s.protect) ||
    !s.protect.every((p) =>
      isObject(p) && typeof p.fromUUID === "string" &&
      typeof p.toUUID === "string"
    )
  ) {
    return "has a malformed protect list";
  }
  if (
    s.expireAfterScores !== null &&
    !(Number.isInteger(s.expireAfterScores) &&
      (s.expireAfterScores as number) >= 0)
  ) {
    return "has an expireAfterScores that is neither null nor an integer >= 0";
  }
  return null;
}

/** Parse the golden record, refusing one that would grade nothing. */
export function parseGolden(
  text: string,
  path: string = GOLDEN_PATH,
): ScoreVerifiedGoldenCase[] {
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
    const problem = scorerSpecProblem(entry.scorer);
    if (problem !== null) {
      throw new Error(
        `${path}: case ${label} has no valid scorer spec: scorer ${problem}`,
      );
    }
    if (!Number.isInteger(entry.scorerCalls) || entry.scorerCalls < 0) {
      throw new Error(
        `${path}: case ${label} has no integer scorerCalls >= 0`,
      );
    }
    if (!isObject(entry.response)) {
      throw new Error(`${path}: case ${label} has no object response`);
    }
  });
  return cases;
}

/** Read and parse the golden record. */
export async function loadGolden(
  path: string = GOLDEN_PATH,
): Promise<ScoreVerifiedGoldenCase[]> {
  return parseGolden(await Deno.readTextFile(path), path);
}

/** The scorer and deadline callbacks for one case, plus the call counter. */
export interface Callbacks {
  // Return types are `unknown` because some kinds deliberately break the
  // declared contract (a non-string score, a non-boolean deadline).
  scorer: (creature: string) => unknown;
  expired: () => unknown;
  calls: () => number;
}

/** Build fresh callbacks implementing the deterministic scorer contract. */
export function makeCallbacks(spec: ScorerSpec): Callbacks {
  let calls = 0;
  return {
    scorer(creature: string): unknown {
      calls += 1;
      if (spec.answer === "throw") throw new Error("scorer refused");
      // deno-lint-ignore no-throw-literal
      if (spec.answer === "throwString") throw "plain refusal";
      // deno-lint-ignore no-throw-literal
      if (spec.answer === "throwObject") throw { code: 7 };
      if (spec.answer === "throwGetter") {
        // deno-lint-ignore no-throw-literal
        throw {
          get message(): string {
            throw new Error("message accessor refused");
          },
        };
      }
      if (spec.answer === "malformed") return "not a score";
      if (spec.answer === "nonString") return 42;
      const parsed = JSON.parse(creature);
      const synapses: { fromUUID: string; toUUID: string }[] =
        parsed.synapses ?? [];
      const missing =
        spec.protect.filter((edge) =>
          !synapses.some((s) =>
            s.fromUUID === edge.fromUUID && s.toUUID === edge.toUUID
          )
        ).length;
      return JSON.stringify({ score: -synapses.length - 1000 * missing });
    },
    expired(): unknown {
      if (spec.deadline === "throws") throw new Error("clock broken");
      if (spec.deadline === "nonBoolean") return "yes";
      return spec.expireAfterScores !== null && calls >= spec.expireAfterScores;
    },
    calls: () => calls,
  };
}

/** The score-verified surface a bundle must expose. */
export interface ScoreVerifiedApi {
  score_verified_prune(
    request: string,
    scorer: (creature: string) => unknown,
    expired: () => unknown,
  ): string;
}

/**
 * Drive every golden request through an already-loaded bundle and report the
 * differences. Separate from {@link checkBundle} so the comparison is graded
 * without a built bundle.
 */
export function checkAnswers(
  api: Partial<ScoreVerifiedApi>,
  golden: ScoreVerifiedGoldenCase[],
): string[] {
  if (typeof api.score_verified_prune !== "function") {
    throw new Error(
      "the bundle exports no score_verified_prune() — the score-verified surface never reached wasm",
    );
  }

  const failures: string[] = [];
  for (const testCase of golden) {
    const callbacks = makeCallbacks(testCase.scorer);
    const raw = api.score_verified_prune(
      testCase.requestText,
      callbacks.scorer,
      callbacks.expired,
    );
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (error) {
      failures.push(
        `${testCase.name}: wasm answered something that is not JSON: ${error}`,
      );
      continue;
    }
    for (const difference of compareAnswer(testCase.response, parsed)) {
      failures.push(`${testCase.name}: ${difference}`);
    }
    if (callbacks.calls() !== testCase.scorerCalls) {
      failures.push(
        `${testCase.name}: scorer called ${callbacks.calls()} time(s), native called it ${testCase.scorerCalls}`,
      );
    }
  }
  return failures;
}

/** Load the bundle at `pkgDir` and grade its answers against the record. */
export async function checkBundle(
  pkgDir: string,
  golden: ScoreVerifiedGoldenCase[],
): Promise<string[]> {
  return checkAnswers(await loadBundle(pkgDir), golden);
}

if (import.meta.main) {
  const [pkgDir, goldenPath] = Deno.args;
  if (!pkgDir) {
    console.error(
      "usage: deno run --allow-read scripts/check_wasm_score_verified_parity.ts <pkg-dir> [golden.json]",
    );
    Deno.exit(2);
  }

  const golden = await loadGolden(goldenPath ?? GOLDEN_PATH);
  const failures = await checkBundle(pkgDir, golden);
  if (failures.length > 0) {
    console.error(
      `❌ native/WASM score-verified parity failed on ${failures.length} difference(s):`,
    );
    for (const failure of failures) console.error(`   ${failure}`);
    Deno.exit(1);
  }
  console.log(
    `✅ native/WASM score-verified parity: ${golden.length} cases agree`,
  );
}
