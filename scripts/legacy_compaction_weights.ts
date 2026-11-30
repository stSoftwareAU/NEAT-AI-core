/** Original helper tests; retain the explicit normalisation boundary. */
export async function captureLegacyWeights(root: URL, revision: string) {
  const { simplifyLargeWeights, calculateWeightBiasPenalty } = await import(
    new URL("src/compact/SimplifyLargeWeights.ts", root).href
  );
  const { normaliseCreatureExport } = await import(
    new URL("src/architecture/NormaliseCreatureExport.ts", root).href
  );
  const cases = [{
    name: "absolute_rescale",
    testName:
      "simplifyLargeWeights: rescales imbalanced ABSOLUTE bridge and reduces penalty",
    input: {
      neurons: [
        { uuid: "hidden-0", type: "hidden", squash: "ABSOLUTE", bias: 1e6 },
        { uuid: "output-0", type: "output", squash: "IDENTITY", bias: 0 },
      ],
      synapses: [
        { fromUUID: "input-0", toUUID: "hidden-0", weight: 1e6 },
        { fromUUID: "hidden-0", toUUID: "output-0", weight: 1e-6 },
      ],
      input: 1,
      output: 1,
    },
  }, {
    name: "balanced_noop",
    testName: "simplifyLargeWeights: no-op for balanced weights",
    input: {
      neurons: [
        { uuid: "hidden-0", type: "hidden", squash: "IDENTITY", bias: 0.25 },
        { uuid: "output-0", type: "output", squash: "IDENTITY", bias: 0 },
      ],
      synapses: [
        { fromUUID: "input-0", toUUID: "hidden-0", weight: 1.5 },
        { fromUUID: "hidden-0", toUUID: "output-0", weight: -0.75 },
      ],
      input: 1,
      output: 1,
    },
  }, {
    name: "tanh_refusal",
    testName:
      "simplifyLargeWeights: non-homogeneous squash (TANH) is left alone",
    input: {
      neurons: [
        { uuid: "hidden-0", type: "hidden", squash: "TANH", bias: 1e6 },
        { uuid: "output-0", type: "output", squash: "IDENTITY", bias: 0 },
      ],
      synapses: [
        { fromUUID: "input-0", toUUID: "hidden-0", weight: 1e6 },
        { fromUUID: "hidden-0", toUUID: "output-0", weight: 1e-6 },
      ],
      input: 1,
      output: 1,
    },
  }];
  const captures: unknown[] = [];
  for (const spec of cases) {
    const target = structuredClone(spec.input);
    normaliseCreatureExport(target);
    const before = structuredClone(target);
    const beforeJson = JSON.stringify(target);
    const beforePenalty = calculateWeightBiasPenalty(target);
    const beforeMax = Math.max(
      0,
      ...target.neurons.map((n) => Math.abs(n.bias)),
      ...target.synapses.map((s) => Math.abs(s.weight)),
    );
    const changed = simplifyLargeWeights(target);
    captures.push({
      ...spec,
      revision,
      test: "test/compact/SimplifyLargeWeights.ts",
      operation: "simplifyLargeWeights",
      preparation: "normaliseCreatureExport(input)",
      mcmcTemperature: null,
      before,
      beforeJson,
      beforePenalty,
      beforeMax,
      changed,
      after: structuredClone(target),
      afterJson: JSON.stringify(target),
      afterPenalty: calculateWeightBiasPenalty(target),
      afterMax: Math.max(
        0,
        ...target.neurons.map((n) => Math.abs(n.bias)),
        ...target.synapses.map((s) => Math.abs(s.weight)),
      ),
    });
  }
  const empty = { neurons: [], synapses: [], input: 0, output: 0 };
  captures.push({
    name: "empty_penalty",
    testName:
      "calculateWeightBiasPenalty: returns 0 for an empty creature export",
    revision,
    test: "test/compact/SimplifyLargeWeights.ts",
    input: empty,
    operation: "calculateWeightBiasPenalty",
    preparation: "raw export; penalty only",
    penalty: calculateWeightBiasPenalty(empty),
  });
  return captures;
}
