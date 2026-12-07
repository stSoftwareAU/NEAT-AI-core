# Compaction family evidence, 2026-12-07

This refreshes the [December 5 snapshot](compaction-family-evidence-2026-12-05.md)
for [migration acceptance #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780)
and [tracker #775](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775).
It records current merged checkouts rather than the earlier unmerged candidates.
It does not declare family acceptance complete.

## Committed retirement inventory

The existing command was run against fourteen independent default-branch Git
checkouts on December 7:

```sh
scripts/check-compaction-ownership.sh --workspace /path/to/family
```

It exited zero. Exact inspected revisions and output:

```text
CHECK NEAT-AI 879f0b610d4757deb02a1c7eeae98b2f5c8cb8a1
CHECK NEAT-AI-Backpropagation 58b948d251ed537721ff7f46751b23d53d973a0d
CHECK NEAT-AI-Discovery 352b58cd37afb6108b5e8f6c3b537c76449e8f00
CHECK NEAT-AI-Examples 211d9e1624b785780d829e8a3f4ddba0e29232a4
CHECK NEAT-AI-Explore 8bda632b708a3c65faa6c3eba3dbc781e215eb26
CHECK NEAT-AI-Forests ea21d31bc6a4cf9e69148c87d055b33337a42cc3
CHECK NEAT-AI-Lamarck 6b5e6644c396d3cf1ed23914946f5ca7603d0bf3
CHECK NEAT-AI-Ockham 6e94268959b9299670dd00db87b14640b05e423e
CHECK NEAT-AI-Predict f38a59644e10736582c5dc9722c2166c1efa89ff
CHECK NEAT-AI-Rebase 8e84cd03937d1f023a02fab22e89d5373f0bcd86
CHECK NEAT-AI-Refinery e66743b00ff139d94f42aaa94bb2142c7c4a89be
CHECK NEAT-AI-Snapshot 680032f6bfa5ea4083223c5cae687a39c1c60a3b
CHECK NEAT-AI-core 1e2386b32104733ffd5400d004e4c40621905477
CHECK NEAT-AI-scorer 9d97f0eb00cafad4efa68e703d7c3ced174b6601
PASS: bounded retired-path check passed; this is not family acceptance.
Review other source paths, thin adapters, releases, parity, scoring and performance separately.
```

This proves removal of the known retired paths from committed HEAD and disk.
The [guard's documented limits](compaction-ownership-gate.md#what-this-does-not-prove)
still apply: it does not detect renamed algorithms, validate arbitrary adapter
bodies, or establish release, parity, scoring and performance acceptance.

## Consumer migration status

Live GitHub checks found core stages #776, #777, #778 and #779 closed.
All thirteen stage-4 consumer issues except Forests #153 are closed, as is
TypeScript retirement NEAT-AI #4197. Closed status is supporting rollout
information, not a substitute for the evidence required by #780.

Examples [PR #903](https://github.com/stSoftwareAU/NEAT-AI-Examples/pull/903)
merged the released adapter cutover. Its current manifest and lockfile resolve
NEAT-AI 7.1.53, and `pruneConstantNeurons` delegates to
`foldTracedConstantsIndexed`. Final PR head
`ceeb87732ea3d4f112a0aaae7c62d12d1b4ea072` passed quality, unit coverage,
examples and static checks in
[run 47509832893](https://github.com/stSoftwareAU/NEAT-AI-Examples/actions/runs/47509832893).
The earlier draft #901 is superseded. No new local Examples test run is claimed.

## Release boundaries

The [published-artifact record](compaction-release-validation-2026-12-05.md)
contains the immutable v0.30.2 bundle checks, 109 golden cases, native scorer
results and measured synthetic speedup. Those results remain tied to their
recorded source and artifact revisions; this inventory does not relabel them
as fresh runs against every current consumer.

Core v0.31.2 was released during this audit. Comparing v0.31.1 to the inspected
core HEAD changes only version manifests/lockfiles and the release evidence
documents. Comparing v0.30.2 to HEAD also changes runtime squash handling, so
those versions must not be treated as interchangeable without consumer checks.

## Outstanding acceptance work

At the inspected revisions, Rebase, Lamarck, Ockham, scorer and Backpropagation
resolve core v0.31.1 (`dcb1b96bc530b3818a727413c133b6241a3031c1`).
Their next patch pin is provenance-only, but still needs the normal family-sync
and consumer checks before publication. NEAT-AI resolves core v0.30.2; its
compatibility with the later minor release needs separate verification.

Snapshot's current
[Pages run 47670372016](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/actions/runs/47670372016)
failed during action setup: the upstream composite referenced
`actions/upload-artifact@v4`, which the organisation's full-SHA action policy
rejects. This is a deployment configuration failure, not a compaction failure;
it nevertheless prevents reporting all family deployment paths green.

Forests #153 remains open for release-mode performance evidence. Current
Forests uses the published core v0.30.2/Rebase v0.1.18 pair. Its absence of a
runtime compaction caller does not justify adding one for this migration.

Acceptance still requires the remaining consumer verification, resolved
release pins and exact artifact identities, scoring/performance evidence, and
review of surviving adapter bodies beyond the bounded path guard. Private
consumer checks remain private. No issue is closed by this snapshot, and new
algorithm follow-ups are outside this migration's scope.

## TypeScript minor-version compatibility probe

The normal NEAT-AI build downloaded core v0.31.2's published wasm64 archive
and verified its sidecar SHA-256:
`39b3a06ae325e4dc278c2d3b2be029cc3635f0f2cc6f99f2e41fcaa717340873`.
A direct, dependency-free call to each actual bundle's `compact_creature`
showed a behavioural difference for the same legacy fixture:

| Hidden squash | Released v0.30.2 | Released v0.31.2 |
| --- | --- | --- |
| HYPOT | Successful `noOp` | `CLEANUP_REFUSED`: unknown squash |
| HYPOTv2 | Successful `noOp` | `CLEANUP_REFUSED`: unknown squash |
| IDENTITY control | Successful | Successful |

The public fixture has two inputs, one hidden neuron (bias 0.5, incoming
weights 2 and -3), and one IDENTITY output (bias zero, incoming weight one).
The generated modules were imported directly with Deno `--no-config` and
initialised using their corresponding WASM bytes. The difference is consistent
with core #830's squash-name retirement; it is not evidence of a failed
compaction cutover in v0.30.2. TypeScript still registers the retired names and
retains HYPOTv2 coverage in
`test/compact/CompactCreatureSimplifyLargeWeightsSupportedSquashes.ts`.

A second direct probe used the existing large-weight test fixture unchanged:
hidden bias `1e6`, incoming weights `1e6` and `-2e6`, and output weight `1e-6`.
Both retired squashes return `changed` / `simplifyLargeWeights` on v0.30.2 and
`CLEANUP_REFUSED` on v0.31.2. The IDENTITY control produces identical changed
topology and weights on both. The actual WASM binary digests were:

| Bundle | SHA-256 |
| --- | --- |
| v0.30.2 | `99397e612fec910bfdbb8c96dfc8dc1df653ef36f16defb3ca60e4508e290607` |
| v0.31.2 | `4db7b59097fb2c7bc3381d68fc7058e336aec8891cfac63d6de39584e56e0500` |

The first existing TypeScript test attempt stopped at a JSR manifest fetch.
A retry using the shared Deno cache passed all 15 selected tests, with type
checking, on the clean v0.30.2 baseline: deprecated compatibility, upgrade,
optimised activation and every supported-squash large-weight compaction case.
This is a focused pass, not a full TypeScript suite rerun. The diagnostic
pin/artifact change was restored to committed files without a published downgrade.
The newer minor pin cannot be forced into this migration as a behaviourally
interchangeable patch; its compatibility work is separate from retirement.

## Deployment repair under review

[Snapshot PR #60](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/pull/60)
updates the pinned Pages upload action to v4.0.0, whose nested upload action
also uses a full SHA. The workflow pins and upstream action source were checked;
the archive commands produced byte-identical tar output for the current docs.
The normal post-merge Pages run remains required before claiming successful
deployment. This evidence does not describe an unmerged repair as production.

## Forests released-dependency measurement

The public before/after experiment compared Forests `1f521eee0b1b` (core
v0.27.4, Rebase v0.1.16) with `ea21d31bc6a4` (core v0.30.2, Rebase v0.1.18).
Forests source and example code are byte-identical between those revisions.
Both used the same release scorer `9d97f0eb00ca`, built against core v0.31.1,
and generated 200,000-record fixtures. Three alternating pairs were measured
with competing builds paused.

All 24 cohort profile runs preserved identical authoritative scores and
accepted one winner, without scorer failure, baseline veto or fallback.
Current wall-time medians were 1.0% to 5.6% slower across the four profiles;
the before/after ranges overlap. The unchanged histogram benchmark also showed
large variability. These measurements establish the observed score agreement,
but neither strict no-regression nor speedup. Forests #153 and core #780 must
remain open pending a controlled run with enough alternating samples to
resolve the differences and investigation of any persistent slowdown.

Forests also passed 271 unit tests, 27 integration tests, seven real-scorer
tests and two doctests against the current released pair. Both optional
TypeScript parity tests were then explicitly enabled and passed against
NEAT-AI `879f0b610d4757deb02a1c7eeae98b2f5c8cb8a1`; their earlier unset-environment
skip is not counted as validation.

## Local core validation

The complete `./quality.sh` passed at core `1e2386b32104733ffd5400d004e4c40621905477`
with this documentation change: 796 shell cases and 1,817 Rust tests across
135 suites, zero failures. One pre-existing optional cargo-cyclonedx check was
skipped because the tool was absent, and one existing manually invoked Rust
test remained ignored. No tests were weakened or changed.

The run also passed native debug/release builds, all-feature Clippy and type
checks, doctests and documentation, TypeScript checks/lint/format, Mermaid,
pruning and compaction parity records, supply-chain checks, cargo-deny and
lockfile freshness. Markdown lint checked 63 files without errors; spelling
checks passed. An initial shell inventory failure caused by the new document
being untracked was corrected by staging it; the targeted test and complete
quality rerun then passed.

[Rebase PR #155](https://github.com/stSoftwareAU/NEAT-AI-Rebase/pull/155)
uses the canonical family-sync script to advance the native core patch pin to
v0.31.2. Its full quality run passed, including 359 Rust tests. It remains a
candidate until normal review, merge and release; it is not part of the
committed production inventory above.
