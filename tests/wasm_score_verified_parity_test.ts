// Tests for the native/WASM score-verified pruning parity record and
// comparator — Issue #895.
//
// The end-to-end gate needs a *built* bundle, so it runs in the
// `wasm-score-verified-parity` job of `ci.yml` (on pull requests, before merge).
// What these tests pin is the part that can silently go vacuous: a twinned
// scorer that stops scoring as documented, a comparator that reports agreement
// it never checked, and a golden record that stops covering the outcomes and
// failures the wire has to carry.
//
// Run: deno test --allow-read tests/wasm_score_verified_parity_test.ts

import { assert, assertEquals, assertThrows } from "@std/assert";
import {
  ANSWER_KINDS,
  checkAnswers,
  DEADLINE_KINDS,
  loadGolden,
  makeCallbacks,
  parseGolden,
  type ScorerSpec,
  type ScoreVerifiedGoldenCase,
} from "../scripts/check_wasm_score_verified_parity.ts";

const SPEC: ScorerSpec = {
  answer: "score",
  deadline: "poll",
  protect: [],
  expireAfterScores: null,
};

function validCase(overrides: Record<string, unknown> = {}) {
  return {
    name: "case/one",
    note: "synthetic",
    request: { a: 1 },
    requestText: '{"a": 1}',
    scorer: SPEC,
    scorerCalls: 2,
    response: { ok: true },
    ...overrides,
  };
}

function parse(entry: unknown) {
  return parseGolden(JSON.stringify([entry]), "x.json");
}

// --- parseGolden ---

Deno.test("a well-formed case is accepted", () => {
  assertEquals(parse(validCase()).length, 1);
});

Deno.test("a scorerCalls of zero and a numeric expiry are accepted", () => {
  const cases = parse(validCase({
    scorerCalls: 0,
    scorer: { ...SPEC, expireAfterScores: 3 },
  }));
  assertEquals(cases[0].scorerCalls, 0);
});

Deno.test("an empty golden array is refused as vacuous", () => {
  assertThrows(() => parseGolden("[]", "x.json"), Error, "no cases");
});

Deno.test("a case without a string name is refused", () => {
  assertThrows(
    () => parse(validCase({ name: 7 })),
    Error,
    "has no string name",
  );
});

Deno.test("a case without an object request is refused", () => {
  assertThrows(
    () => parse(validCase({ request: [] })),
    Error,
    "has no object request",
  );
});

Deno.test("a case with an empty requestText is refused", () => {
  assertThrows(
    () => parse(validCase({ requestText: "" })),
    Error,
    "has no requestText wire string",
  );
});

Deno.test("a requestText that does not parse to its request is refused", () => {
  assertThrows(
    () => parse(validCase({ requestText: '{"a": 2}' })),
    Error,
    "does not parse to its request",
  );
});

Deno.test("a case with an invalid scorer spec is refused", () => {
  for (
    const scorer of [
      undefined,
      { ...SPEC, answer: "other" },
      { ...SPEC, deadline: "other" },
      { ...SPEC, deadline: undefined },
      { ...SPEC, protect: [{ fromUUID: "a" }] },
      { ...SPEC, expireAfterScores: 1.5 },
      { ...SPEC, expireAfterScores: -1 },
    ]
  ) {
    assertThrows(
      () => parse(validCase({ scorer })),
      Error,
      "has no valid scorer spec",
    );
  }
});

Deno.test("a case with a bad scorerCalls is refused", () => {
  for (const scorerCalls of [-1, 1.5, "2", undefined]) {
    assertThrows(
      () => parse(validCase({ scorerCalls })),
      Error,
      "scorerCalls",
    );
  }
});

Deno.test("a case without an object response is refused", () => {
  assertThrows(
    () => parse(validCase({ response: "ok" })),
    Error,
    "has no object response",
  );
});

Deno.test("an unknown answer is refused naming the accepted kinds", () => {
  assertThrows(
    () => parse(validCase({ scorer: { ...SPEC, answer: "other" } })),
    Error,
    'unknown answer "other" (accepted: score, malformed, throw, nonString, throwString, throwObject, throwGetter)',
  );
});

Deno.test("an unknown deadline is refused naming the accepted kinds", () => {
  assertThrows(
    () => parse(validCase({ scorer: { ...SPEC, deadline: "other" } })),
    Error,
    'unknown deadline "other" (accepted: poll, throws, nonBoolean)',
  );
});

Deno.test("a missing deadline is refused naming the accepted kinds", () => {
  assertThrows(
    () => parse(validCase({ scorer: { ...SPEC, deadline: undefined } })),
    Error,
    "has no deadline (accepted: poll, throws, nonBoolean)",
  );
});

Deno.test("every answer and deadline kind is accepted", () => {
  for (const answer of ANSWER_KINDS) {
    for (const deadline of DEADLINE_KINDS) {
      assertEquals(
        parse(validCase({ scorer: { ...SPEC, answer, deadline } })).length,
        1,
      );
    }
  }
});

// --- makeCallbacks: the twinned scorer ---

const THREE_SYNAPSES = JSON.stringify({
  synapses: [
    { fromUUID: "a", toUUID: "b" },
    { fromUUID: "b", toUUID: "c" },
    { fromUUID: "a", toUUID: "c" },
  ],
});

Deno.test("the score is minus the synapse count when nothing is protected", () => {
  const cb = makeCallbacks(SPEC);
  assertEquals(JSON.parse(cb.scorer(THREE_SYNAPSES) as string), { score: -3 });
});

Deno.test("a missing protected edge costs 1000", () => {
  const cb = makeCallbacks({
    ...SPEC,
    protect: [{ fromUUID: "c", toUUID: "a" }],
  });
  // -3 synapses - 1000 * 1 missing edge.
  assertEquals(JSON.parse(cb.scorer(THREE_SYNAPSES) as string), {
    score: -1003,
  });
});

Deno.test("a present protected edge costs nothing", () => {
  const cb = makeCallbacks({
    ...SPEC,
    protect: [{ fromUUID: "a", toUUID: "b" }],
  });
  assertEquals(JSON.parse(cb.scorer(THREE_SYNAPSES) as string), { score: -3 });
});

Deno.test("a malformed scorer answers the string 'not a score'", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "malformed" });
  assertEquals(cb.scorer(THREE_SYNAPSES), "not a score");
});

Deno.test("a throwing scorer throws 'scorer refused'", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "throw" });
  assertThrows(() => cb.scorer(THREE_SYNAPSES), Error, "scorer refused");
  assertEquals(cb.calls(), 1);
});

Deno.test("a nonString scorer returns the number 42", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "nonString" });
  assertEquals(cb.scorer(THREE_SYNAPSES), 42);
});

Deno.test("a throwString scorer throws the bare string 'plain refusal'", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "throwString" });
  let thrown: unknown;
  try {
    cb.scorer(THREE_SYNAPSES);
  } catch (e) {
    thrown = e;
  }
  assertEquals(thrown, "plain refusal");
  assertEquals(cb.calls(), 1);
});

Deno.test("a throwObject scorer throws a plain object with code 7", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "throwObject" });
  let thrown: unknown;
  try {
    cb.scorer(THREE_SYNAPSES);
  } catch (e) {
    thrown = e;
  }
  assert(!(thrown instanceof Error));
  assertEquals(thrown, { code: 7 });
  assertEquals(cb.calls(), 1);
});

Deno.test("a throwGetter scorer throws an object whose message read throws", () => {
  const cb = makeCallbacks({ ...SPEC, answer: "throwGetter" });
  let thrown: unknown;
  try {
    cb.scorer(THREE_SYNAPSES);
  } catch (e) {
    thrown = e;
  }
  assert(thrown !== null && typeof thrown === "object");
  assert(!(thrown instanceof Error));
  assertThrows(
    () => (thrown as { message: string }).message,
    Error,
    "message accessor refused",
  );
  assertEquals(cb.calls(), 1);
});

Deno.test("a throwing deadline throws Error 'clock broken' on every call", () => {
  const cb = makeCallbacks({ ...SPEC, deadline: "throws" });
  assertThrows(() => cb.expired(), Error, "clock broken");
  assertThrows(() => cb.expired(), Error, "clock broken");
});

Deno.test("a nonBoolean deadline returns the string 'yes'", () => {
  const cb = makeCallbacks({ ...SPEC, deadline: "nonBoolean" });
  assertEquals(cb.expired(), "yes");
});

Deno.test("every scorer invocation is counted", () => {
  const cb = makeCallbacks(SPEC);
  assertEquals(cb.calls(), 0);
  cb.scorer(THREE_SYNAPSES);
  cb.scorer(THREE_SYNAPSES);
  assertEquals(cb.calls(), 2);
});

Deno.test("expired never fires when expireAfterScores is null", () => {
  const cb = makeCallbacks(SPEC);
  for (let i = 0; i < 5; i++) cb.scorer(THREE_SYNAPSES);
  assertEquals(cb.expired(), false);
});

Deno.test("expired flips exactly when the call counter reaches n", () => {
  const cb = makeCallbacks({ ...SPEC, expireAfterScores: 2 });
  assertEquals(cb.expired(), false);
  cb.scorer(THREE_SYNAPSES);
  assertEquals(cb.expired(), false);
  cb.scorer(THREE_SYNAPSES);
  assertEquals(cb.expired(), true);
});

// --- checkAnswers ---

const CASES: ScoreVerifiedGoldenCase[] = [
  validCase() as ScoreVerifiedGoldenCase,
  validCase({
    name: "case/two",
    requestText: '{"a": 1}',
    scorerCalls: 0,
    response: { ok: false, failure: { reason: "X" } },
  }) as ScoreVerifiedGoldenCase,
];

/** A fake bundle answering the recorded response and calling the scorer. */
function fakeApi(
  extraCalls = 0,
  mutate: (answer: unknown) => unknown = (a) => a,
) {
  let index = 0;
  return {
    score_verified_prune(
      _request: string,
      scorer: (creature: string) => unknown,
      _expired: () => unknown,
    ): string {
      const testCase = CASES[index++];
      for (let i = 0; i < testCase.scorerCalls + extraCalls; i++) {
        scorer(THREE_SYNAPSES);
      }
      return JSON.stringify(mutate(structuredClone(testCase.response)));
    },
  };
}

Deno.test("an api matching the record and its call counts has no failures", () => {
  assertEquals(checkAnswers(fakeApi(), CASES), []);
});

Deno.test("a different outcome is a reported difference", () => {
  const failures = checkAnswers(
    fakeApi(0, (a) => ({ ...(a as object), ok: false })),
    CASES,
  );
  assert(failures.length >= 1);
  assert(failures[0].startsWith("case/one: "));
});

Deno.test("one scorer call too few is a reported call-count difference", () => {
  const failures = checkAnswers(fakeApi(-1), [CASES[0]]);
  assertEquals(failures.length, 1);
  assert(failures[0].includes("case/one"));
  assert(failures[0].includes("called 1 time(s), native called it 2"));
});

Deno.test("a bundle without score_verified_prune is refused", () => {
  assertThrows(
    () => checkAnswers({}, CASES),
    Error,
    "exports no score_verified_prune()",
  );
});

Deno.test("an answer that is not JSON is a failure line", () => {
  const failures = checkAnswers(
    { score_verified_prune: () => "not json" },
    CASES,
  );
  assertEquals(failures.length, CASES.length);
  assert(failures[0].includes("not JSON"));
});

// --- Coverage over the real committed golden record ---

Deno.test("the real record covers the outcomes and failure reasons the wire carries", async () => {
  const real = await loadGolden();
  for (const answer of ANSWER_KINDS) {
    assert(
      real.some((c) => c.scorer.answer === answer),
      `no ${answer} scorer answer recorded`,
    );
  }
  for (const deadline of DEADLINE_KINDS) {
    assert(
      real.some((c) => c.scorer.deadline === deadline),
      `no ${deadline} deadline recorded`,
    );
  }
  const responses = real.map((c) => c.response);
  const outcomes = new Set(
    responses.filter((r) => r.ok === true).map((r) => r.outcome),
  );
  for (const outcome of ["changed", "noOp"]) {
    assert(outcomes.has(outcome), `no ${outcome} outcome recorded`);
  }
  const reasons = new Set(
    responses.filter((r) => r.ok === false).map((r) => r.failure?.reason),
  );
  for (
    const reason of [
      "MALFORMED_SCORE",
      "SCORER_FAILED",
      "DEADLINE_EXCEEDED",
      "MALFORMED_REQUEST",
    ]
  ) {
    assert(reasons.has(reason), `no ${reason} failure recorded`);
  }
});
