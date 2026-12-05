# Compaction family evidence, 2026-12-05

Bounded ownership guard checks all 14 Git checkouts and known retired filenames, including committed HEAD. The completed scan exits 1 only for the eight retained legacy TS paths in stable NEAT-AI. No missing checkouts remain. This does not establish arbitrary algorithm absence, release compatibility or performance acceptance.

This is a bounded snapshot for [core #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780),
not a completed migration acceptance record. Reproduce the path check with
`scripts/check-compaction-ownership.sh --workspace /path/to/family`; see the
[guard contract](compaction-ownership-gate.md). Core's integration changes and
consumer retirement work remained unpublished when this snapshot was taken.

| Checkout | HEAD |
| --- | --- |
| NEAT-AI | [7c9b2bca21a5](https://github.com/stSoftwareAU/NEAT-AI/tree/7c9b2bca21a5cbf3100bfecf424a7d8dab668af8) |
| NEAT-AI-Backpropagation | [814ec8c5384d](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/tree/814ec8c5384d7f384bb8dabed9f806afa8457805) |
| NEAT-AI-Discovery | [378974a11768](https://github.com/stSoftwareAU/NEAT-AI-Discovery/tree/378974a11768dd0432fb08c5089fdd1c4e1f37f9) |
| NEAT-AI-Examples | [1d8a462b1685](https://github.com/stSoftwareAU/NEAT-AI-Examples/tree/1d8a462b1685e0f54d5b40b01c29e8c17f4e4532) |
| NEAT-AI-Explore | [7fc1443a231b](https://github.com/stSoftwareAU/NEAT-AI-Explore/tree/7fc1443a231b93dacbd4c13b0f8d0390e5ab7761) |
| NEAT-AI-Forests | [e98c1a8efdf5](https://github.com/stSoftwareAU/NEAT-AI-Forests/tree/e98c1a8efdf59fe89dc641eafb9b6dfa01cb6cd7) |
| NEAT-AI-Lamarck | [8daaaad627d9](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/tree/8daaaad627d939c82e3852f52aa5ae0d7a9c8265) |
| NEAT-AI-Ockham | [0137f14abc14](https://github.com/stSoftwareAU/NEAT-AI-Ockham/tree/0137f14abc14456a3221fba0be5d49418857c576) |
| NEAT-AI-Predict | [8a8ef7e118a1](https://github.com/stSoftwareAU/NEAT-AI-Predict/tree/8a8ef7e118a1fb69983d1996410a9fe200eb183d) |
| NEAT-AI-Rebase | [c6ccd746f90c](https://github.com/stSoftwareAU/NEAT-AI-Rebase/tree/c6ccd746f90cc5bdccf706f4c26deaec0b810687) |
| NEAT-AI-Refinery | [07222f4c0a11](https://github.com/stSoftwareAU/NEAT-AI-Refinery/tree/07222f4c0a1150c8b8f33ebcf2b2760f38ee016f) |
| NEAT-AI-Snapshot | [b141c326cdb4](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/tree/b141c326cdb4a602eda0f1bb0e2f01709aa8eda9) |
| NEAT-AI-core | [486f60fb87e5](https://github.com/stSoftwareAU/NEAT-AI-core/tree/486f60fb87e530fdf35516f30f26035b3d0e3e39) |
| NEAT-AI-scorer | [7de59c5104ab](https://github.com/stSoftwareAU/NEAT-AI-scorer/tree/7de59c5104abc27c5e5d6634eeb4b11fe7af7a84) |

Closed issue evidence was reviewed via GitHub (completed state), checked-in audit documents and current manifests. Dependency versions below are the inspected pins; they do not claim resolution to this unreleased integration:

| Repo issue / PR | Ownership and current dependency |
| --- | --- |
| Backpropagation [#217](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/217) / [#218](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/pull/218) | No compaction, value-only training; core v0.27.8. docs/audit/issue-217-shared-compaction.md |
| Discovery [#2586](https://github.com/stSoftwareAU/NEAT-AI-Discovery/issues/2586) / [#2587](https://github.com/stSoftwareAU/NEAT-AI-Discovery/pull/2587) | No core dependency. docs/analysis/compaction-convergence-audit-2586.md distinguishes test-only bias-fold and dominated-branch strategies from canonical rewrites. |
| Explore [#680](https://github.com/stSoftwareAU/NEAT-AI-Explore/issues/680) / [#681](https://github.com/stSoftwareAU/NEAT-AI-Explore/pull/681) | Visualization only, no creature compaction. docs/archive/compaction-audit-680.md |
| Lamarck [#297](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/issues/297) / [#299](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/pull/299) | No compaction caller; core v0.30.0. docs/archive/pr-summaries/pr-summary-297.md |
| Ockham [#295](https://github.com/stSoftwareAU/NEAT-AI-Ockham/issues/295) / [#298](https://github.com/stSoftwareAU/NEAT-AI-Ockham/pull/298) | canonical.rs calls core compact_creature Safe; ablation.rs core_cleanup calls cleanup_creature_with. Core v0.30.1; strategy proposals remain local. docs/pruning-ownership.md |
| Rebase [#144](https://github.com/stSoftwareAU/NEAT-AI-Rebase/issues/144) / [#146](https://github.com/stSoftwareAU/NEAT-AI-Rebase/pull/146) | Ockham replay cleanup calls compact_creature PostPrune; core v0.27.4. docs/archive/pr-summaries/pr-summary-144.md |
| Refinery [#89](https://github.com/stSoftwareAU/NEAT-AI-Refinery/issues/89) / [#90](https://github.com/stSoftwareAU/NEAT-AI-Refinery/pull/90) | Corpus processing only, no core dependency; optional parity harness NEAT-AI ^7.0.16. docs/compaction-audit.md |
| Snapshot [#56](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/issues/56) / [#57](https://github.com/stSoftwareAU/NEAT-AI-Snapshot/pull/57) | Static snapshot host, no source/runtime manifests. docs/audits/compaction-audit.md |
| scorer [#690](https://github.com/stSoftwareAU/NEAT-AI-scorer/issues/690) / [#691](https://github.com/stSoftwareAU/NEAT-AI-scorer/pull/691) | Pure scoring, no injected compaction; core v0.27.8. |

Consumer full suites were not rerun for this inventory. Forests scorer compatibility
and full quality were separately executed for its audit work; see
[Forests PR #166](https://github.com/stSoftwareAU/NEAT-AI-Forests/pull/166).
Predict's checked-in audit and existing CI are separate evidence; no new full
Predict suite is claimed here. Historical audits apply to their inspected
commits and do not prove that all current or future code is duplicate-free.

The remaining migration gates include publishing the new canonical core APIs
through the normal release pipeline, validating the released artifacts,
retiring the TypeScript implementations, cutting over consumer pins, and
recording parity, scoring and performance results against those exact releases.
Local bundles and uncommitted consumer probes are development evidence only.
The known-path guard must be rerun after retirement commits are available;
its success would still cover only the bounded ownership requirement.

## Retirement commit recheck

A later run against committed NEAT-AI retirement
[`74d13de59d67`](https://github.com/stSoftwareAU/NEAT-AI/tree/74d13de59d67a349ae0872a851fc8a66d77baeda)
and the other thirteen real checkouts passed the bounded retired-path check.
Examples was then at
[`8a26c47f9194`](https://github.com/stSoftwareAU/NEAT-AI-Examples/tree/8a26c47f919458155270baa71d98d18018256f48);
the other inspected commits matched the table above. The guard reported:

```text
PASS: bounded retired-path check passed; this is not family acceptance.
Review other source paths, thin adapters, releases, parity, scoring and performance separately.
```

This recheck establishes committed removal of the known paths in that snapshot.
It does not establish that the new core APIs have been released or that consumer
production pins resolve to the new release.

The [local migration validation record](compaction-migration-validation-2026-12-05.md)
adds controlled performance, canonical parity and scorer evidence, with remaining
release and review gates stated separately.
