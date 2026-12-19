# Bounded compaction ownership acceptance check

[Issue #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780) requires
retirement evidence as well as parity, released artifacts, scoring and
performance evidence. `scripts/check-compaction-ownership.sh` supplies only
the **known retired-path and retired-definition** part of that evidence. It
does not close #780 or the [migration tracker](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775).

## Run against the family checkouts

```sh
scripts/check-compaction-ownership.sh --workspace /path/to/family
```

The workspace must contain all fourteen named repository checkouts from the
[source inventory](compaction-family-inventory.md), including core. The live
machine inventory is printed by `--list-checkouts`; `--list-retired` prints
the eight legacy implementation paths that retirement must delete, and
`--list-retired-symbols` prints the eleven retired function names. All three
list commands print policy only, not verification results.

The check is local and read-only. It prints each inspected commit and reports
every blocker instead of stopping at the first one. A missing checkout, a
directory that is not its own Git checkout root, or an unborn `HEAD` fails.
Every retired path is checked in every listed repository, including copies
placed at the same path in another consumer. An on-disk file, directory or
symlink at a retired path fails, even if it is untracked or the link is broken.
A path present in the committed `HEAD` also fails: deleting it locally or
omitting it from a sparse checkout does not establish released retirement.

The check also rejects a **definition** of any retired function name in
JavaScript and TypeScript files, both at the committed `HEAD` and in the
working tree (untracked files included, files ignored by `.gitignore`
excluded — unlike the path check, which tests the disk directly), anywhere in
each of the fourteen checkouts. A definition is a line-start `function`
declaration (optionally `export`, `default`, `async`, or a generator) or a
`const`, `let` or `var` binding of that exact name. Imports, calls, comments,
longer names, Rust and Markdown are not matched. Comments include `//` line
comments and `/* … */` block comments spanning several lines: `git grep` only
nominates candidate files, and each is then stripped of comment text (quoted
strings and template literals kept, line numbers preserved) before the match, so
a retired declaration quoted in a block comment is not a definition. A
regular-expression literal containing `/*` or a quote is not parsed and could
misjudge the rest of its line. If the underlying `git grep`
errors, the check fails closed with `cannot scan for retired definitions`
rather than passing. The PASS line reads "bounded retired-path and
retired-definition check passed; this is not family acceptance."

Exit status is `0` for this bounded check only, `1` for incomplete/failed
ownership evidence, and `2` for usage or missing-tool errors. On 2026-12-12
the current family passed; any reintroduced retired path or definition fails
it. There is no temporary allowlist, warning-only mode or skip-missing-checkouts option.

## What this does not prove

This is an explicit path and name inventory, not an algorithm detector. A moved
copy that keeps a retired function name is now caught at any path, but the
following are outside the detection boundary: a renamed function, a
re-implementation under new names, a definition split across lines (for example
`export function` followed by the name on the next line), a class method, Rust
or other languages, and a definition in a file the checkout's `.gitignore`
ignores and that was never committed. It does not inspect Rust function bodies
in Ockham or other consumers, prove that a surviving adapter actually dispatches
to core, or validate the code inside the canonical core implementation. Empty
synthetic checkouts can pass this path check; tests use them to isolate the
gate's own contract.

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
the path inventory **and** its exported names to `RETIRED_SYMBOLS`, each with
a test demonstrating rejection of its reintroduction.
Update the checkout inventory when another active family/packaging repository
is identified; absence from the list is not exemption from the policy.
The Rust ownership checks read the same inventory, minus `NEAT-AI-core`, so a
change to it also changes their scope ([backprop ownership check](backprop-ownership-gate.md)).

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

The definition scan has its own hermetic tests: each live retired symbol
defined at a new path is rejected, and an independent `aggressivePrune`
sentinel catches an accidentally emptied symbol list. `const`/arrow bindings,
indented `async` and generator forms, and a committed-but-deleted definition
are rejected. Look-alikes are allowed: an import plus call, a comment, a longer
name, Rust snake_case and Markdown.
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

The [2026-12-12 snapshot](compaction-family-evidence-2026-12-12.md) records the
definition scan over all fourteen current default branches, current pins and CI
status.
