/** Capture the original export-clone tests, including live reference comparisons. */
export async function captureLegacyClone(root: URL, revision: string) {
  const { cloneCreatureExport } = await import(
    new URL("src/compact/CloneCreatureExport.ts", root).href
  );
  const { normaliseCreatureExport } = await import(
    new URL("src/architecture/NormaliseCreatureExport.ts", root).href
  );
  const input = {
    neurons: [
      {
        uuid: "hidden-0",
        type: "hidden",
        squash: "IDENTITY",
        bias: 0.25,
        tags: [{ name: "origin", value: "test" }],
      },
      { uuid: "output-0", type: "output", squash: "IDENTITY", bias: 0 },
    ],
    synapses: [
      {
        fromUUID: "input-0",
        toUUID: "hidden-0",
        weight: 0.7,
        tags: [{ name: "kind", value: "excitatory" }],
      },
      { fromUUID: "hidden-0", toUUID: "output-0", weight: -1.5 },
    ],
    input: 1,
    output: 1,
    forwardOnly: true,
    semanticVersion: "4.0.0",
    tags: [{ name: "species", value: "alpha" }],
  };
  const source = structuredClone(input);
  normaliseCreatureExport(source);
  const sourceBefore = structuredClone(source);
  const clone = cloneCreatureExport(source);
  const cloneBefore = structuredClone(clone);
  // Evaluate identity before serialization; snapshots cannot retain references.
  const fresh = {
    neurons: clone.neurons !== source.neurons,
    synapses: clone.synapses !== source.synapses,
    neuronObjects: source.neurons.map((n, i) => clone.neurons[i] !== n),
    synapseObjects: source.synapses.map((s, i) => clone.synapses[i] !== s),
    neuronTags: clone.neurons[0].tags !== source.neurons[0].tags,
    synapseTags: clone.synapses[0].tags !== source.synapses[0].tags,
  };
  // Exactly the original mutations: replacing a tag object is not exercised.
  clone.neurons[0].bias = 999;
  clone.synapses[0].weight = 999;
  clone.neurons[0].tags!.push({ name: "added", value: "on-clone" });
  const common = {
    revision,
    test: "test/compact/CloneCreatureExport.ts",
    preparation: "normaliseCreatureExport(input)",
    operation: "cloneCreatureExport",
  };
  const mutation = {
    ...common,
    name: "mutation_isolation",
    testName:
      "cloneCreatureExport: produces a deep-enough copy that mutation is isolated",
    input,
    sourceBefore,
    cloneBefore,
    fresh,
    sourceAfter: structuredClone(source),
    cloneAfter: structuredClone(clone),
  };

  const minimalInput = {
    neurons: [
      { uuid: "output-0", type: "output", squash: "IDENTITY", bias: 0 },
    ],
    synapses: [
      { fromUUID: "input-0", toUUID: "output-0", weight: 1 },
    ],
    input: 1,
    output: 1,
  };
  const minimal = structuredClone(minimalInput);
  normaliseCreatureExport(minimal);
  const minimalBefore = structuredClone(minimal);
  const minimalClone = cloneCreatureExport(minimal);
  return [mutation, {
    ...common,
    name: "minimal_absence",
    testName:
      "cloneCreatureExport: minimal input (no optional fields) round-trips cleanly",
    input: minimalInput,
    sourceBefore: minimalBefore,
    cloneBefore: structuredClone(minimalClone),
    sourceAfter: structuredClone(minimal),
    cloneAfter: structuredClone(minimalClone),
    undefinedOptionalFields: {
      forwardOnly: minimalClone.forwardOnly === undefined,
      semanticVersion: minimalClone.semanticVersion === undefined,
      memetic: minimalClone.memetic === undefined,
      tags: minimalClone.tags === undefined,
    },
  }];
}
