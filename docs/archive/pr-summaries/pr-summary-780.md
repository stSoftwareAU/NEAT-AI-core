## Summary

This refreshes the 12 December family evidence snapshot for the #780 acceptance
gate. Every repository now has a recorded green verification of its current
`Develop` tree. The compaction entry-point inventory covers all fourteen
repositories, the pins table is current, and the rollback table names every Rust
consumer. That includes NEAT-AI-Predict's `neat-core` tag pin, which is not in
the `downstream-consumers` registry. The doc-only change is
`docs/research/compaction-family-evidence-2026-12-12.md`. Pins,
controlled-hardware performance and three owner rulings are still open, so the
gate stays open. Part of #780.

- **Ownership guard:** re-run over fresh `Develop` clones of all fourteen
  repositories (core at `d32db5f`). It exited 0.
- **Default-branch CI:** a per-repository table. For each repository it gives
  the PR that produced the `Develop` head, whether the trees match, the number
  of workflows on that PR's head (every one concluded `success`), and the push
  runs at the head.
- **Entry-point dispatch:** a second table covers Discovery, Lamarck, Rebase,
  scorer and Examples, with the native callee each one hands its rewrite to.
  - Examples now folds constants through NEAT-AI's `foldTracedConstantsIndexed`
    adapter.
  - Backpropagation, Explore, Predict, Refinery and Snapshot have no compaction
    entry point.
  - Every local graph edit the scan found outside test code is accounted for.
- **Resolved pins:** core is now v0.37.5 and NEAT-AI v8.0.0. Backpropagation and
  Rebase have moved to v0.37.4.
- **Rollback:** at these heads no Rust consumer uses a path dependency, scorer
  included (`rust_scorer/Cargo.toml:89` pins tag v0.31.10). Stage 2 is now
  empty. Stage 3 lists all eight tag-pinned Rust consumers: the seven registered
  ones plus NEAT-AI-Predict (tag v0.30.2, with `version = "0.30"`).
  - Predict is not in `scripts/downstream-consumers.txt`, so the stage 1
    downstream gate never compiles it, and its own CI is its only re-verify.
    `family-pins.sh` rewrites only the tag, so Predict's `version` requirement
    has to be moved by hand in the same PR. Registering Predict is left out of
    this snapshot.
  - The stage 3 `cargo update --package` now names the pinned crate, which is
    `neat-compact-f32` for Discovery.
  - Core's README, AGENTS.md and RELEASING.md still call scorer a path
    dependency. That drift is filed as idle-task #960.
- **Owner rulings:** three items are recorded for an owner ruling, each with
  both readings: NEAT-AI `removeSyntheticSynapses`, NEAT-AI `compactModuleGraft`
  and Rebase `require_cleanup_replayable`.

## Spec

### Intent and Rationale

- After PR #958, the remaining doable gaps were evidence gaps: green CI cited
  only by example, an inventory of just three repositories, and a rollback stage
  3 that named examples only. This run fills them from fresh clones and the
  Actions API.
- The evidence doc is updated in place because it is today's snapshot. Earlier
  snapshots are left untouched.

### Essential Design Decisions

- I wrote a ruling on the NEAT-AI items first. Both reviewers found it
  unsupported by the issue text, so the items stay open for the owner with both
  readings. A near-zero threshold in TypeScript is arguably "signed/near-zero
  handling", which the issue reserves for core.
- Rebase's scratch cascade walk is listed with them. It rewrites no live
  creature, but it repeats core's cascade order locally.
- No change was pushed to other repositories. None of them is declared in core's
  manifests, so pin moves stay with each repository's family sync.
- The stale scorer path-dependency prose in README, AGENTS.md and RELEASING.md
  is separate docs work (#960), not part of this snapshot.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@d32db5fd545e — since
  2026-11-26T07:33:40Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. PR #958 (`d32db5f`)
  already merged an earlier part of this issue as `Part of #780`; this run works
  the remainder.
- Ockham's `Develop` head `a337e2a` is a merge commit whose tree differs from
  its PR #325 head. Only CodeQL and SBOM ran on the merged tree.
- Snapshot has no PR for its head. Its push runs are its verification.

## Evidence

```mermaid
flowchart LR
    C["14 fresh Develop clones"] --> G["ownership guard: exit 0"]
    C --> I["entry-point and local-edit grep"]
    C --> P["pins from Cargo.toml / deno.json"]
    A["Actions API: merging PR head runs"] --> T["per-repo CI table"]
    I --> D["dispatch tables + 3 owner-ruling items"]
    P --> R["rollback stages 2-3 corrected"]
```

- Backend/docs-only change: no UI surface.
- Guard output, CI table and pin table are in the evidence doc, with full commit
  SHAs for the guard run.
- Issue numbers this diff adds: #960 "Docs: NEAT-AI-scorer pins a neat-core
  release tag, not a path dependency" (filed in this run).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Verify every active family repository uses the latest compatible
  merged/released dependency versions through standard family sync — reviewer:
  partial — reason: the pins are now listed for every repository, but they are
  not uniform: NEAT-AI is on v0.30.2 and Ockham, Forests and scorer on v0.31.x
  against core v0.37.5. Each pin moves by family sync in that consumer's own
  repository, so `missing` is kept rather than the reviewer's `partial`.
- **partial** — enumerate any additional engine, FFI or packaging repos
  discovered in phase 1 and require their green verification before closing —
  evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Default-branch CI table) — reviewer: partial — reason: every listed workflow
  is green, but Ockham's merged tree had only CodeQL and SBOM. Its quality
  workflows ran on PR #325's head, whose tree differs. The snapshot also does
  not enumerate, or rule out, additional engine, FFI or packaging repositories
  beyond the fourteen.
- **partial** — Confirm one Rust compaction algorithm implementation, all
  existing tests still pass across native/WASM/TS/downstream, no duplicate
  TS/Ockham implementation or fallback, no unmerged refs, API/serialization
  compatibility — evidence:
  `docs/research/compaction-family-evidence-2026-12-12.md` (dispatch tables, CI
  table) — reviewer: partial — reason: nothing records "no unmerged refs" or
  API/serialisation compatibility at the current heads, and three items await an
  owner ruling.
- **missing** — score non-regression and benchmark speedup on realistic large
  public/synthetic creatures — reviewer: missing — reason: external: a
  quiet-machine benchmark run by the owner. Forests PR #173's shared-VM pairs
  are explicitly not acceptance.
- **partial** — Add enforceable ownership/architecture test to prevent
  reintroduction; preserve thin adapters and independent scoring strategy —
  evidence: `scripts/check-compaction-ownership.sh`,
  `tests/scripts/compaction_ownership.bats` — reviewer: partial — reason: CI
  runs only the self-tests and the family run is manual. Detection is limited to
  retired paths and names, so it misses Rust and renamed copies.
- **met** — Check normal release/deployment paths and document per-stage
  rollback — evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Release paths and per-stage rollback; stage 3 now includes NEAT-AI-Predict
  v0.30.2, unregistered) — reviewer: met (re-reviewed after the Predict fix:
  every consumer in the pin table sits in a stage with a rollback lever)
- **partial** — Inventory all active family compaction entry points and
  demonstrate they dispatch to the same canonical Rust implementation in
  NEAT-AI-core; no TS, Ockham, Forests or other local implementation/fallback
  survives — evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Active compaction entry-point dispatch, Items left for an owner ruling) —
  reviewer: partial — reason: three items need an owner ruling, and NEAT-AI's
  first table was read at `e6f571e`. Only two of its items were re-checked at
  `65b1766`.
- **partial** — Add enforceable architecture/CI guard against reintroducing
  duplicate graph rewrites; document ownership and the procedure for adding
  future rules in core — evidence: `docs/research/compaction-ownership-gate.md`
  — reviewer: partial — reason: the procedure is documented, but the guard is a
  path-and-name list run by hand, not a detector of duplicate rewrites in
  general.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer was given
`AGENTS.md` and the documentation rules.

- **violation** — an outstanding owner question was marked resolved by a ruling
  the cited issue text does not support — evidence:
  `docs/research/compaction-family-evidence-2026-12-12.md:192` — reason: fixed
  in this diff. The ruling is gone; the items are back on the outstanding list
  with both readings.
- **clean** — Checked and clean:
  - the registry claim of seven consumers;
  - the `[patch]` injection claim, now scoped to clone mode (a reviewer note
    fixed in this diff);
  - the core version;
  - the #960 drift note;
  - the inventory block and the positive-control disclosure;
  - the rollback table against AGENTS.md principle 8;
  - Australian English.

  No review-enforced code rule applies to a docs-only diff. The reviewer could
  not check claims about the external repositories here.

  The reviewer's optional notes were also fixed in this diff: the epsilon
  wording, which hits were test code, and the spliced line.

## Test Plan

- No code or test changed. The evidence is a re-run of the existing guard,
  `scripts/check-compaction-ownership.sh --workspace <14 fresh clones>`, which
  exited 0.
- `npx --no-install markdownlint-cli2` reported 0 issues, and
  `scripts/check_mermaid.ts .` passed.
- `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!") on
  `2a4b28a`. A first attempt bounded at 300 s timed out mid cold build. The
  Predict rollback fix is doc-only. After it, `markdownlint-cli2` on the
  evidence doc reported 0 issues, and the worker re-runs the quality gate.
- Not run: the consumers' own test suites and
  `scripts/check-downstream-consumers.sh`, since no Rust changed.
- Not checked: NEAT-AI's first dispatch table was not re-read at `65b1766`. The
  external SHAs and CI counts came from `git` and the Actions API.
