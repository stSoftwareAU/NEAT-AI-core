// Tests for the native/WASM compaction parity record and comparator — Issue #779.
//
// The end-to-end gate needs a *built* bundle, so it runs in `wasm-bundle.yml`.
// What these tests pin is the part that can silently go vacuous: a golden
// record that stops covering the modes and outcomes the wire has to carry, or a
// comparator that reports agreement it never checked.
//
// Run: deno test --allow-read tests/wasm_compact_parity_test.ts

import { assert, assertEquals, assertThrows } from "@std/assert";
import {
  checkAnswers,
  type CompactGoldenCase,
  loadGoldens,
  mergeGoldens,
  normaliseAnswer,
  parseGolden,
} from "../scripts/check_wasm_compact_parity.ts";

const OK_CASE: CompactGoldenCase = {
  name: "safe/synthetic",
  note: "synthetic",
  request: { mode: "safe" },
  // Not what JSON.stringify writes, so a re-serialising gate misses the lookup.
  requestText: '{"mode": "safe"}',
  response: {
    ok: true,
    outcome: "changed",
    creature: { synapses: [{ weight: 0.5, from: "a", to: "b" }] },
    steps: [],
    oldNeurons: [],
    provenance: { sourceRevision: "abc", mode: "safe" },
  },
};

const FAIL_CASE: CompactGoldenCase = {
  name: "malformed/synthetic",
  note: "synthetic",
  request: { mode: "nonsense" },
  requestText: '{"mode": "nonsense"}',
  response: {
    ok: false,
    failure: { reason: "badMode", message: "no such mode", malformed: true },
  },
};

const GOLDEN = [OK_CASE, FAIL_CASE];

// deno-lint-ignore no-explicit-any
type Mutate = (answer: any) => void;

/** A fake bundle answering each recorded request, optionally rewritten. */
function fakeApi(mutate: Mutate = () => {}) {
  return {
    compact_creature(request: string): string {
      const found = GOLDEN.find((c) => c.requestText === request);
      const answer = structuredClone(found!.response);
      for (
        const report of answer.safe
          ? [answer.safe, answer.aggressive]
          : [answer]
      ) {
        if (report.ok === true) report.provenance.crateVersion = "9.9.9";
      }
      mutate(answer);
      return JSON.stringify(answer);
    },
  };
}

Deno.test("a differing crateVersion value is ignored", () => {
  assertEquals(checkAnswers(fakeApi(), GOLDEN), []);
});

Deno.test("an ok answer without crateVersion is a failure", () => {
  const failures = checkAnswers(
    fakeApi((a) => {
      if (a.ok === true) delete a.provenance.crateVersion;
    }),
    GOLDEN,
  );
  assertEquals(failures.length, 1);
  assert(failures[0].includes("safe/synthetic"));
  assert(failures[0].includes("crateVersion"));
});

Deno.test("a weight moved by 1e-3 is a failure naming the path", () => {
  const failures = checkAnswers(
    fakeApi((a) => {
      if (a.ok === true) a.creature.synapses[0].weight += 1e-3;
    }),
    GOLDEN,
  );
  assertEquals(failures.length, 1);
  assert(failures[0].includes("safe/synthetic"));
  assert(failures[0].includes("creature.synapses[0].weight"));
});

Deno.test("a weight moved by 1e-12 is within tolerance", () => {
  const failures = checkAnswers(
    fakeApi((a) => {
      if (a.ok === true) a.creature.synapses[0].weight += 1e-12;
    }),
    GOLDEN,
  );
  assertEquals(failures, []);
});

Deno.test("an answer that is not JSON is a failure line", () => {
  const failures = checkAnswers(
    { compact_creature: () => "not json" },
    GOLDEN,
  );
  assertEquals(failures.length, GOLDEN.length);
  assert(failures[0].startsWith("safe/synthetic: "));
  assert(failures[0].includes("not JSON"));
});

Deno.test("a bundle without compact_creature is refused", () => {
  assertThrows(
    () => checkAnswers({}, GOLDEN),
    Error,
    "exports no compact_creature()",
  );
});

Deno.test("a failure answer is left as it is by normalisation", () => {
  const { answer, problems } = normaliseAnswer(FAIL_CASE.response);
  assertEquals(answer, FAIL_CASE.response);
  assertEquals(problems, []);
});

Deno.test("an empty golden array is refused as vacuous", () => {
  assertThrows(() => parseGolden("[]", "x.json"), Error, "x.json");
});

Deno.test("a case without a request is refused", () => {
  assertThrows(
    () => parseGolden('[{"name":"a","response":{}}]', "x.json"),
    Error,
    "request",
  );
});

Deno.test("a case without a requestText wire string is refused", () => {
  assertThrows(
    () => parseGolden('[{"name":"a","request":{},"response":{}}]', "x.json"),
    Error,
    "requestText",
  );
});

Deno.test("a requestText that does not parse to its request is refused", () => {
  assertThrows(
    () =>
      parseGolden(
        '[{"name":"a","request":{"mode":"safe"},"requestText":"{\\"mode\\":\\"postPrune\\"}","response":{}}]',
        "x.json",
      ),
    Error,
    "does not parse to its request",
  );
});

Deno.test("a case without a response is refused", () => {
  assertThrows(
    () =>
      parseGolden('[{"name":"a","request":{},"requestText":"{}"}]', "x.json"),
    Error,
    "response",
  );
});

Deno.test("a case without a name is refused", () => {
  assertThrows(
    () => parseGolden('[{"request":{},"response":{}}]', "x.json"),
    Error,
    "name",
  );
});

Deno.test("a name used in two files is refused", () => {
  assertThrows(
    () => mergeGoldens([[OK_CASE], [OK_CASE]]),
    Error,
    "safe/synthetic",
  );
});

// --- Coverage over the real committed golden records ---

// Loaded per test, so a missing record fails the coverage tests alone rather
// than aborting the whole file.
async function loadReal() {
  const real = await loadGoldens();
  const okResponses = real.map((c) => c.response).filter((r) => r.ok === true);
  return { real, okResponses };
}

Deno.test("the gate hands the bundle each record's requestText verbatim", async () => {
  const { real } = await loadReal();
  const sent: string[] = [];
  // A bundle that answers only the exact wire string native answered — a gate
  // that re-serialised the request with JSON.stringify would miss the lookup.
  const failures = checkAnswers({
    compact_creature(request: string): string {
      sent.push(request);
      const found = real.find((c) => c.requestText === request);
      if (found === undefined) return "not the recorded wire string";
      const answer = structuredClone(found.response);
      for (
        const report of answer.safe
          ? [answer.safe, answer.aggressive]
          : [answer]
      ) {
        if (report.ok === true) report.provenance.crateVersion = "9.9.9";
      }
      return JSON.stringify(answer);
    },
  }, real);
  assertEquals(sent, real.map((c) => c.requestText));
  assertEquals(failures, []);
});

Deno.test("the serde column in malformed/unknown_key is an offset into requestText", async () => {
  const { real } = await loadReal();
  const unknown = real.find((c) => c.name === "malformed/unknown_key")!;
  const column = Number(
    /at line 1 column (\d+)$/.exec(unknown.response.failure.message)![1],
  );
  // serde reports the column just past the offending key; it is only right for
  // the recorded bytes, not for JSON.stringify's re-serialisation of them.
  assertEquals(unknown.requestText.slice(column - 7, column), '"statz"');
  assert(JSON.stringify(unknown.request) !== unknown.requestText);
});

Deno.test("the real records cover every compaction mode", async () => {
  const { okResponses } = await loadReal();
  const modes = new Set(okResponses.map((r) => r.provenance?.mode));
  for (
    const mode of [
      "safe",
      "aggressive",
      "postPrune",
      "traceDependent",
      "exactZero",
    ]
  ) {
    assert(modes.has(mode), `no recorded ok answer in mode ${mode}`);
  }
});

Deno.test("the real records cover both changed and noOp outcomes", async () => {
  const { okResponses } = await loadReal();
  const outcomes = new Set(okResponses.map((r) => r.outcome));
  assert(outcomes.has("changed"), "no changed outcome recorded");
  assert(outcomes.has("noOp"), "no noOp outcome recorded");
});

Deno.test("the real records cover malformed and well-formed failures", async () => {
  const { real } = await loadReal();
  const failures = real.map((c) => c.response).filter((r) => r.ok === false);
  assert(failures.some((r) => r.failure?.malformed === true));
  assert(failures.some((r) => r.failure?.malformed === false));
});

Deno.test("the real records include an answer with a unityConstant", async () => {
  const { okResponses } = await loadReal();
  assert(okResponses.some((r) => r.unityConstant !== undefined));
});

Deno.test("no real record pins provenance.crateVersion", async () => {
  const { okResponses } = await loadReal();
  for (
    const r of okResponses.flatMap((r) => r.safe ? [r.safe, r.aggressive] : [r])
  ) {
    assert(
      r.provenance === undefined || !("crateVersion" in r.provenance),
      "a recorded response carries crateVersion",
    );
  }
});

Deno.test("variant answers check and remove both nested crate versions", () => {
  const response = {
    ok: true,
    safe: { ok: true, provenance: { mode: "safe", crateVersion: "test" } },
    aggressive: {
      ok: true,
      provenance: { mode: "aggressive", crateVersion: "test" },
    },
  };
  const checked = normaliseAnswer(response);
  assertEquals(checked.problems, []);
  assertEquals(checked.answer.safe.provenance, { mode: "safe" });
  assertEquals(checked.answer.aggressive.provenance, { mode: "aggressive" });
  assertEquals(response.safe.provenance.crateVersion, "test");
  assertEquals(normaliseAnswer({ ok: true, safe: response.safe }).problems, [
    "aggressive: missing variant response",
  ]);
  assertEquals(
    normaliseAnswer({
      ok: true,
      safe: { ok: true },
      aggressive: response.aggressive,
    }).problems,
    ["safe.provenance.crateVersion: missing from wasm answer"],
  );
});
