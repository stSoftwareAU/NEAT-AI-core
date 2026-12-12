# Compaction family evidence, 2026-12-12

This refreshes the [2026-12-07 snapshot](compaction-family-evidence-2026-12-07.md)
for [Issue #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780). It
does not declare family acceptance complete.

## Retired-path and retired-definition inventory

Fresh shallow `Develop` clones of all fourteen repositories were made on
12 December 2026. `scripts/check-compaction-ownership.sh --workspace
/path/to/family` exited 0.

```text
CHECK NEAT-AI e6f571e95400d1b0d0b45d5f194ef0af7e9ae058
CHECK NEAT-AI-Backpropagation 7ea94963b84e5904cebd4e891c8e78ffcda27766
CHECK NEAT-AI-Discovery a333b40149cc48a8c85be7c1fdaf9c8e16927d57
CHECK NEAT-AI-Examples 322525b0fef545cb81eba1224cc598e3518c209f
CHECK NEAT-AI-Explore 2ccfd04a57866fb7fbc70fc9bf688c07aec68c69
CHECK NEAT-AI-Forests 1f542e55c32e94e831f4c269b78c5b03c091a2ac
CHECK NEAT-AI-Lamarck 9f80c43f4ed83e4cfb84bcd19a06c230f5236205
CHECK NEAT-AI-Ockham a337e2a1f6c5a7c8ffc30ff676699b55e92266f6
CHECK NEAT-AI-Predict ff3142b91874931788591be12376810cd1d1ea1e
CHECK NEAT-AI-Rebase 918728ccb26e15a1bdf80b8b5e2392b37a7e2841
CHECK NEAT-AI-Refinery 6e35b326aeadbf6843fc3012da3ec7667c608996
CHECK NEAT-AI-Snapshot 501487406589b382ea009f2f639a16ce995faed2
CHECK NEAT-AI-core 4e152aa8352ac94116fdb93a8b65621ca2171c40
CHECK NEAT-AI-scorer c6af5d9037cdc423bace4a3471f75c7e5a8f0290
PASS: bounded retired-path and retired-definition check passed; this is not family acceptance.
```

Corpus check of the definition scan: zero hits across those fourteen checkouts,
so no false positives. Positive control: the eight retired files fetched from
NEAT-AI `7c9b2bc` (the parent of their deletion) and placed untracked at a new
path `src/moved/` in one checkout produced exactly 11 `retired definition`
blockers, one per exported function (those files hold 11 `export function`
lines). They were removed afterwards.

## Consumer delivery status

All stage-4 consumer issues are closed, including NEAT-AI-Forests #153, which
the owner closed on 2026-12-12 after Forests PRs #172 and #173 merged on 8 and
9 December. Tracker #775 is closed. Follow-ups #893, #894 and #908 are
closed; issues #895 and #909 are open and outside this migration's scope, per
the issue's scope clarification.

## Resolved core pins

Core is at v0.37.4 (released 2026-12-12). Resolved `neat-core` per consumer,
from committed lockfiles and manifests:

| Consumer | Resolved |
| --- | --- |
| NEAT-AI | `deno.json` `neatCore.rev` `ca0a73d` (v0.30.2) |
| NEAT-AI-Backpropagation | v0.31.11 |
| NEAT-AI-Forests | v0.31.12 |
| NEAT-AI-Rebase | v0.31.12 |
| NEAT-AI-Ockham | v0.31.13 |
| NEAT-AI-scorer | `Cargo.lock` records v0.31.10 |
| NEAT-AI-Lamarck | v0.37.2 |
| NEAT-AI-Predict | v0.30.2 in `Cargo.lock`; JSR `@stsoftware/neat-ai@7.0.48` |
| NEAT-AI-Examples | JSR `@stsoftware/neat-ai@7.1.56` |
| NEAT-AI-Refinery | JSR `@stsoftware/neat-ai@^7.0.16` |
| NEAT-AI-Discovery, NEAT-AI-Explore, NEAT-AI-Snapshot | no neat-core lockfile entry or NEAT-AI JSR pin found by this scan |

The latest NEAT-AI tag is v7.1.73. The family does not uniformly resolve the
latest release. The 2026-12-07 snapshot already showed that v0.31.x is not
behaviourally interchangeable with v0.30.2 for NEAT-AI (HYPOT/HYPOTv2
refusal), so moving each consumer to the latest compatible release remains
per-repository family-sync work in those repositories, not a change core can
make.

## Default-branch CI

The latest completed push runs on `Develop` (from the Actions API) were green
for every repository that had them. For example, NEAT-AI Publish, GitHub
Release and Pages succeeded at `e6f571e`; core Release, wasm bundle and CodeQL
succeeded at `4e152aa`; NEAT-AI-Snapshot "Publish Snapshot to GitHub Pages"
succeeded at `5014874`, so the Pages deployment failure recorded on
2026-12-07 no longer reproduces. NEAT-AI-Predict returned no push runs on
`Develop`. One CodeQL run each on Ockham `c18d447` and core `8cd2525` was
cancelled, not failed.

NEAT-AI-Predict's workflows run on pull requests only, so its green
verification comes from the PR that produced its `Develop` head. Head
`ff3142b` is the squash merge of PR #71, and its tree
(`28f9be628ee4455ff5764da562e3409013a0438b`) is identical to the tree of the
PR head `d41c72f`. All eleven workflows completed `success` on `d41c72f`:
Actionlint, Cargo Audit, Cargo Quality, CodeQL, Dependency Review, Family Sync,
Gitleaks, Markdown Lint, SBOM, Semgrep and ShellCheck. Every one of the
fourteen inventoried repositories therefore has a green verification of its
current `Develop` tree.

## Release paths and per-stage rollback

Each stage below is how a compaction change reaches production, with its
rollback lever. Every lever is a version move. None restores a TypeScript or
local rewrite as a fallback, per
[principle 8](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#8-rollback-is-versioning-and-pinning-not-duplicate-code).

| Stage | Release path | Rollback | Re-verify after rollback |
| --- | --- | --- | --- |
| 1. Core release | Merge to core `Develop`: `release.yml` tags `v<version>`, and `wasm-bundle.yml` publishes `wasm-bundle-<sha>` (wasm64 and wasm32 archives, each with a SHA-256 file) | Revert the core commit on `Develop`; the next merge publishes a new version and bundle. The bundle workflow publishes one immutable Release per commit, so earlier bundles stay pinnable | core `./quality.sh`, `scripts/check-downstream-consumers.sh` |
| 2. Rust path-dependency consumers (scorer, Backpropagation, Rebase, Forests, Ockham, Lamarck, Discovery — `scripts/downstream-consumers.txt`) | Compile `../../NEAT-AI-core/neat-core` at core `Develop` head | The stage 1 revert. They take no pin, so the core revert is the only lever | each consumer's own CI, and the core `downstream-consumers` job |
| 3. Rust git-tag consumers | `scripts/family-pins.sh` moves each `tag = "v<semver>"` pin and `Cargo.lock` in that consumer's own PR | Re-pin the last known-good tag with `cargo update --package <dep>` in a consumer PR | that consumer's CI |
| 4. NEAT-AI (TypeScript/WASM) | `deno.json` `neatCore.rev` and `assetSha256` select the bundle; NEAT-AI's Publish workflow releases to JSR | Restore the last known-good `neatCore.rev` together with its `assetSha256`, rebuild the bundle, and publish a new NEAT-AI version | NEAT-AI CI, including the [parity release checklist](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/PARITY_GATE.md#release-checklist) |
| 5. JSR consumers (Examples, Refinery, Predict) | Each pins `@stsoftware/neat-ai` and moves it through family sync | Re-pin the last known-good `@stsoftware/neat-ai` version in a consumer PR | that consumer's CI |
| 6. Pages deployments (Snapshot) | Publish on push to `Develop` | Revert the consumer commit; the next push redeploys | Snapshot "Publish Snapshot to GitHub Pages" |

The lever at each stage is independent. A bad core release can be held at
stages 3 to 5 by leaving pins where they are, while stage 2 needs the core
revert. The bundle's wasm32 archive is the rollback window for a wasm64 loader
fault inside a single release.

## Still outstanding for #780

- Controlled-hardware performance acceptance: Forests PR #173 recorded ten
  alternating pairs on a shared VM, explicitly not a no-regression or speedup
  acceptance. A quiet-machine run remains an owner step.
- Uniform latest-compatible pins (above).
- Review of surviving adapter bodies beyond the guard's detection boundary.

No issue is closed by this snapshot. Private consumer checks remain private.
