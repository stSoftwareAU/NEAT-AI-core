# Deno pin adoption (Issue #1059)

Core owns `.deno-version` and `scripts/check-deno-pin.sh`, delivered by
[PR #1063](https://github.com/stSoftwareAU/NEAT-AI-core/pull/1063), commit
`8826e57986f9bb9c45c207472dfc9b2abefd9e7d`. Distribution remains incomplete.
The pin stays `2.9.9`, and the checker retains its `2.9.x` restriction.

## Default-branch inventory

Read on 21 December 2026, before extending the copy-check policy. GitHub trees,
workflow/composite-action YAML, quality gates and local pin helpers were read at
the revisions below. No sibling had `scripts/check-deno-pin.sh`.

| Repository | Develop revision | Deno setup steps | Existing family-sync entry point |
|------------|------------------|------------------|----------------------------------|
| NEAT-AI | `2120fc1943cf` | 4 | None |
| NEAT-AI-Examples | `a48876a37319` | 1 | None |
| NEAT-AI-Explore | `82f334086b2e` | 6 | None |
| NEAT-AI-Lamarck | `33205fbf41b3` | 1 | `.github/workflows/family-sync.yml`, inline path list |
| NEAT-AI-Refinery | `02bc0612a1d8` | 1 | `.github/workflows/ci.yml`, `scripts/sync-core-scripts.sh` |
| NEAT-AI-core | `8801efd41f29` | 6 | Canonical source |

These six pins were byte-identical. The canonical checker passed against the
workflow and composite-action files at these revisions: 19 setup steps total.
That establishes compatibility with the current pin, not automatic distribution.

The remaining active `NEAT-AI*` repositories had neither `.deno-version` nor a
`denoland/setup-deno` workflow/composite-action step in their current trees:
Discovery (`a0ac7a87b974`), Backpropagation (`39ff513cf37c`),
Predict (`a1aba434f500`), scorer (`0ddb45044579`),
Forests (`73fb14e526b0`), Ockham (`77a035e5bcee`),
Rebase (`bc4b514ed8df`) and Snapshot (`515687a8e4ff`). The first four already
have `.github/workflows/family-sync.yml`; this inventory found no additional
Deno CI consumer to add to the copy policy.

## Separate sibling migrations

These changes require authorised runs in their owning repositories. This core
change does not edit or push a sibling. Core's reusable
`.github/workflows/deno-pin-sync.yml` is the one sync mechanism for the pair:
each sibling calls it from a few-line `deno-pin-sync.yml`, and on every
non-draft PR it refreshes both files from core `Develop`, commits any change onto
the PR branch and runs the checker, so no sibling keeps its own copy of the sync
logic. Each migration adds that caller, runs
`bash scripts/check-deno-pin.sh --root .` from local quality and required CI,
and provisions Python 3 with a pinned PyYAML dependency where needed.

| Repository | Migration and existing protection to keep |
|------------|-------------------------------------------|
| NEAT-AI | Add the `deno-pin-sync.yml` caller; retire `test/ci/DenoVersionPin.ts`. Preserve `.github/actions/setup-neat/action.yml`. Run the checker through the required coverage/Test Results chain as well as `quality.sh`; the separate formatting workflow alone is not a required check. |
| Examples | Add the `deno-pin-sync.yml` caller; retain `.github/actions/setup-deno-env/action.yml`. Replace only the pin-input assertions in `.github/setup_deno_env_action_test.ts`; keep its unconditional install, cache, frozen-install, consumer-wiring and checkout assertions. Add checker execution to `quality.sh` and the static checks feeding required `Run quality checks`. |
| Explore | Add the `deno-pin-sync.yml` caller; replace the pin and checkout checks in `tests/workflow_setup_deno_consistency_test.ts`. Keep its action-SHA consistency assertion and the unrelated helper coverage in `tests/workflow_helpers_test.ts`. Run the checker in `quality.sh` and required `Quality Gate` (`.github/workflows/deno-quality.yml`). |
| Lamarck | Add the `deno-pin-sync.yml` caller; its family-sync keeps its own script list. Run the refreshed checker against the refreshed pin before committing. Replace `scripts/check-workflow-deno-pin.sh` and its dedicated `scripts/test-check-workflow-deno-pin.sh`; switch their local and required `Project Validation` CI callers. |
| Refinery | Add the `deno-pin-sync.yml` caller and let `refinery/tests/workflow_pins.rs` accept core's `@Develop` reusable workflow; `scripts/sync-core-scripts.sh` keeps its own script list. Run the checker in `quality.sh` and required `Quality Checks`, covering Deno setup in `.github/workflows/_corpus-runner.yml`. |

For each migration, exercise the real sync/checker entry points with successful
copying, absent canonical files, download failure, stale local copies, workflow
and composite-action fixtures, and unrelated files that must survive. Extend
that repository's workflow validator for new sync paths, staging and checker
invocation. Each caller passes `ACTIONS_PUSH_APP_CLIENT_ID` and
`ACTIONS_PUSH_APP_PRIVATE_KEY` by name, no longer `ACTIONS_PUSH`, and needs the
[push App](../../SECURITY.md#bot-push-credential) installed on its repository.
Validate refreshed copies in the sync job, before they are pushed. The App's
push then starts the PR's checks on the new commit. Run targeted tests and that
repository's bounded foreground quality gate before recording adoption.

NEAT-AI-Lamarck needs none of this any more: it removed its Deno tooling in
NEAT-AI-Lamarck#362, so the copy check no longer expects the pair there.

## Acceptance evidence

### A Deno upgrade is one change in core, carried by family-sync

Partial. The canonical pair exists and the copy policy now requires both files
in the five siblings. No inventoried sibling sync entry point distributes this
pair yet. Running the real `scripts/check-family-script-copies.sh --workspace`
against fresh sparse Develop checkouts reported each missing checker in both
the working tree and `HEAD` (exit 1). It also reported pre-existing non-Deno
script drift; that older migration is outside this change.

### One shared pin check replaces the four per-repo helpers

Partial. Core's shared checker accepts the current sibling YAML. NEAT-AI,
Examples, Explore and Lamarck still retain their local checks. The copy policy
refuses the superseded standalone NEAT-AI/Lamarck files, but deliberately does
not retire the multipurpose Examples/Explore files. Passing the copy check
alone cannot prove their pin assertions were removed or CI invokes the checker.

After sibling migrations land, re-read their sync and required-CI wiring and
run from core against updated, clean default-branch checkouts:

```sh
timeout 60 bash scripts/check-family-script-copies.sh --workspace .. < /dev/null
timeout 30 bash scripts/check-deno-pin.sh --root . < /dev/null
```

`--list-copies` and `--list-retired` expose the policy, not adoption evidence.
Issue #1059 stays open until downstream distribution and replacement are
verified; matching pins without sync wiring do not satisfy either criterion.
