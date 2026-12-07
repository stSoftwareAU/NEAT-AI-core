# Bounded compaction ownership acceptance check

[Issue #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780) requires
retirement evidence as well as parity, released artifacts, scoring and
performance evidence. `scripts/check-compaction-ownership.sh` supplies only
the **known retired-path** part of that evidence. It does not close #780 or
the [migration tracker](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775).

## Run against the family checkouts

```sh
scripts/check-compaction-ownership.sh --workspace /path/to/family
```

The workspace must contain all fourteen named repository checkouts from the
[source inventory](compaction-family-inventory.md), including core. The live
machine inventory is printed by `--list-checkouts`; `--list-retired` prints
the eight legacy implementation paths that retirement must delete. Both list
commands print policy only, not verification results.

The check is local and read-only. It prints each inspected commit and reports
every blocker instead of stopping at the first one. A missing checkout, a
directory that is not its own Git checkout root, or an unborn `HEAD` fails.
Every retired path is checked in every listed repository, including copies
placed at the same path in another consumer. An on-disk file, directory or
symlink at a retired path fails, even if it is untracked or the link is broken.
A path present in the committed `HEAD` also fails: deleting it locally or
omitting it from a sparse checkout does not establish released retirement.

Exit status is `0` for this bounded check only, `1` for incomplete/failed
ownership evidence, and `2` for usage or missing-tool errors. Existing legacy
TypeScript files intentionally make the current family fail. There is no
temporary allowlist, warning-only mode or skip-missing-checkouts option.

## What this does not prove

This is an explicit path inventory, not an algorithm detector. A copied
algorithm renamed or moved to another path is outside its detection boundary.
It does not inspect Rust function bodies in Ockham or other consumers, prove
that a surviving adapter actually dispatches to core, or validate the code
inside the canonical core implementation. Empty synthetic checkouts can pass
this path check; tests use them to isolate the gate's own contract.

`CompactCreature.ts`, `CompactUnused.ts`, `CompactVariants.ts`, `CompactUtils.ts`
and `optimize/Simplify.ts` can remain as thin adapters/types. Existing producer
imports may also require thin `OrphanedNeuronCleanup.ts` and
`SynapsePruning.ts` wrappers. Their presence is not a failure, but their
contents still require review. Metadata copying, public types and behavioural
test fixtures are not implementations to retire. The check does not erase or
exclude existing tests merely to obtain a passing result.

Use the [family ownership and rollout contract](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775)
as the single policy for future work: add new rewrite semantics to canonical
core, publish and validate them through the normal release mechanism, then
adapt consumers. Review new consumer paths for equivalent local rewrites.
When a migration identifies another retired implementation, add its path to
the live inventory with a test demonstrating rejection of its reintroduction.
Update the checkout inventory when another active family/packaging repository
is identified; absence from the list is not exemption from the policy.

## Tests and acceptance use

```sh
bats tests/scripts/compaction_ownership.bats
```

The hermetic suite invokes the real guard, not a private copy of its checks.
It creates temporary committed checkouts, verifies acceptance of thin adapter
paths, then reintroduces every live retired path and proves rejection. An
independent `ConstantMerge.ts` sentinel catches an accidentally emptied path
inventory. Missing checkouts, ordinary directories, committed-but-deleted
files, cross-consumer copies and broken symlinks each have failure tests.
The existing unconditional `bats tests/scripts` step in `quality.sh` and CI
discovers these self-tests without a workflow change.

The full family invocation is a separate acceptance/release command: it needs
all consumer checkouts and is intentionally red before retirement commits are
available. Archive its output alongside the inspected source revisions,
consumer audit results, actual dependency resolutions, artifact checks,
original regression suites, scorer results and measured benchmarks. A green
bounded path check cannot replace any of those remaining #780 gates.

The [2026-12-05 family snapshot](compaction-family-evidence-2026-12-05.md) records
inspected commits, existing audit evidence and remaining release gates.

The [2026-12-07 merged-checkout snapshot](compaction-family-evidence-2026-12-07.md)
refreshes the retired-path scan and consumer delivery status after the cutovers,
while keeping remaining release and acceptance checks explicit.
