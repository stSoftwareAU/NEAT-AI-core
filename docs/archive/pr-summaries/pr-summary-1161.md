## Summary

CI jobs that push a commit or open a pull request no longer use the
organisation's shared `ACTIONS_PUSH` token. They use only a GitHub App token
that is minted on each run, covers this repository alone and expires within an
hour. If it cannot be minted, the job fails and nothing is pushed.

- **`bot-push` action:** the `push-pat` and `allow-github-token` inputs are
  gone, and no other credential takes their place.
- **`ci.yml`:** _Auto-increment Versions_ and _Auto-format Code_ drop
  `contents: write`. Their names, triggers and order are unchanged.
- **`deno-pin-sync.yml`:** no longer accepts `ACTIONS_PUSH`; its push job drops
  `contents: write`.
- **Weekly `deno-outdated.yml` and `upgrade-dependencies.yml`:** the job that
  runs third-party code holds no secret. It hands a patch to a second job, which
  applies only the dependency files and opens the pull request.
- **Docs:** `SECURITY.md` has a new "Bot push credential" section covering
  set-up, what each failure looks like, and how to merge while the App is down.
- **Dependencies:** `Cargo.lock` is bumped by `bump-deps.sh`, and the
  `wasm-bindgen` CLI pin in `ci.yml`, `wasm-bundle.yml` and
  `.oss-scanner/Dockerfile` moves to 0.2.132 with it.

> [!WARNING]
> **The App is not set up for this repository yet.** Until it is, a pull request
> that needs a version-bump or formatting commit fails a required check, and the
> weekly update workflows open nothing.
>
> Initial App installation and Actions-secret provisioning are separate from
> this implementation, as #1161 specifies. `SECURITY.md` documents the required
> configuration and optional recovery. Missing credentials remain a visible
> failure when a writer has a change to push; no fallback or check bypass is
> introduced.

### Scoped credential use

These jobs now read `ACTIONS_PUSH_APP_CLIENT_ID` and
`ACTIONS_PUSH_APP_PRIVATE_KEY` for the repository-scoped App identity required
by #1161. The issue explicitly separates initial administrative provisioning
from this code task and prohibits a manual approval gate on routine operation.
The two CI jobs request only `contents: write` through `bot-push`; the weekly PR
jobs also request `pull-requests: write`. Their native `GITHUB_TOKEN` has
`contents: read`. This does not change the existing review or required-check
controls.

| Workflow                   | Job                 | What needs the App token               |
| -------------------------- | ------------------- | -------------------------------------- |
| `ci.yml`                   | `version-increment` | Pushes the version and dependency bump |
| `ci.yml`                   | `auto-format`       | Pushes the formatting fixes            |
| `deno-outdated.yml`        | `open-pull-request` | Opens the weekly Deno update           |
| `upgrade-dependencies.yml` | `open-pull-request` | Opens the weekly Cargo update          |

**Why `GITHUB_TOKEN` will not do:** GitHub runs no checks on what it writes, or
holds them for approval, so required checks would not run by themselves. Issue
#1161 asks for a repository-scoped, short-lived App credential in that case. The
reads replace the shared `ACTIONS_PUSH` token that the same writers read on
`Develop`. `deno-pin-sync.yml` already reads both App secrets there.

Closes #1161

## Spec

### Intent and Rationale

- Intent revalidation: review — reviewed Develop@abb24d372963 — since
  2027-01-01T07:26:14Z (issue opened) — 4 overlapping, 0 cited by an owner, 0
  delivered by this issue. All four commits were read and the issue is still
  **actionable**.
- A leaked shared token reaches the whole organisation and does not expire.
- GitHub runs no checks on a commit pushed with `GITHUB_TOKEN`, or holds them
  for approval. An App's push starts them on the exact commit the bot wrote.

### Essential Design Decisions

- The fallback inputs were removed, not defaulted off. No caller found in the
  family relies on `GITHUB_TOKEN` alone, and existing callers are pinned to a
  commit, so nothing changes for them until they move the pin.
- The two `ci.yml` writers stay single jobs. GitHub counts a skipped required
  check as passed, so splitting them could hide a failed push.
- Runs started by Dependabot still get no secrets, so the change is left out
  with a warning and the job passes, as before.
- The version is bumped to 0.51.11 here, so this pull request's own version job
  should have nothing to push while the App is missing.

### Undiscoverable Facts

- The organisation shares only `ACTIONS_PUSH`, `CODECOV_TOKEN` and
  `GITLEAKS_LICENSE` with this repository, and it has no secrets of its own.
  Only names were listed; no value was read.
- NEAT-AI and NEAT-AI-Examples call `deno-pin-sync.yml` at an older commit and
  pass `ACTIONS_PUSH`. They must stop passing it when they move that pin,
  because GitHub rejects a secret the workflow does not declare.
- `deno-pin-sync.yml` uses `bot-push` at v0.51.10, which still has the
  `GITHUB_TOKEN` fallback, so it passes `allow-github-token: "false"`. Drop that
  line when the pin moves past this change.

## Evidence

CI configuration only: there is no visual surface, so no screenshot.

```mermaid
flowchart LR
    subgraph W[Weekly updater, no secrets]
        U[Update and build] --> P[Patch artefact]
    end
    subgraph O[Separate job, fresh runner]
        A[Apply dependency files only] --> M1[Mint App token] --> PR[Open pull request]
    end
    subgraph C[ci.yml and deno-pin-sync writers]
        B[bot-push] --> M2[Mint App token] --> S[Push commit]
    end
    P --> A
    PR --> K[Required checks run on the bot's commit]
    S --> K
```

**Failing before the change, passing after:**

| Tests                                              | Against the old files                                  |
| -------------------------------------------------- | ------------------------------------------------------ |
| `tests/scripts/bot_push_action.bats`               | 3 failed                                               |
| `tests/scripts/push_credentials.bats`, live check  | 17 problems listed in `ci.yml` and `deno-pin-sync.yml` |
| `tests/scripts/dependency_update_hand_over.bats`   | 4 of 4 failed                                          |
| `tests/scripts/workflow_checkout_credentials.bats` | 2 of 2 failed                                          |

**Implementation quality gate.** `./quality.sh` stopped at its bats step: 1,036
of 1,038 tests passed. The other two fail the same way on `Develop@abb24d3`,
because this sandbox's own pre-push hook refuses their pushes to a temporary
repository:

- `tests/scripts/check_downstream_consumers.bats`: "a consumer that locks two
  core releases is re-locked onto the candidate for both"
- `tests/scripts/family_pins.bats`: "Cargo.lock follows when a sibling's release
  still pins an older neat-core"

The steps after bats were then run on their own and all passed, including
clippy, the Rust tests, the Deno checks and `cargo deny`. The downstream
consumers step is opt-in locally and was left to CI. `actionlint` reports no
warning or error on any workflow.

**The required-check rules can fail.** Each of these was switched off in turn in
a copy of `push_credentials.bats`, and each time a test went red: the
`pull_request`, `synchronize`, path, `branches`, `branches-ignore`, job `if:`,
checkout `ref`, missing-ruleset, unreported-check and skip-marker rules, plus
the workflow-level App secret and checkout `token` rules.

## PR #1170 review

Removed the summary's provisioning-before-merge request and invented secret-read
approval prerequisite. #1161 explicitly separates initial administrative
provisioning from implementation and prohibits a manual gate on routine jobs.
The four secret readers and their scopes were checked against the workflows and
`bot-push`; their code and existing review controls are unchanged.

Review validation: `./quality.sh < /dev/null` failed at the Bats stage. Targeted
re-runs of the two fixture-push tests listed above failed with
`[PRE_PUSH_BLOCKED] cannot read dependency origin (remote.origin.url is missing
or unreadable)`.
Later quality stages did not run in this review. No live credentials were
provisioned, and no live App push was tested.

## Test Plan

- `tests/scripts/push_credentials.bats` (new) checks every workflow and
  composite action, including ones added later. It also checks that every
  required check in `.github/rulesets/develop.json` starts on a bot's commit.
  The job that reports the check must check this repository out with no `ref`
  (the merge candidate) or at the pull request's head. Each rule has a case that
  breaks it.
- `tests/scripts/bot_push_action.bats` runs the real push step against a
  temporary repository. New cases: a token left in the environment is never
  used, and the branch's new head is exactly the commit the bot wrote.
- `tests/scripts/dependency_update_hand_over.bats` (new, replaces
  `pr_creator_token.bats`) runs the real hand-over steps. A patch that touches
  another file lands only the dependency files, and one with no dependency file
  fails.

**Test protection removed or changed, and what covers it now:**

- `ci_push_credential_persistence.bats` and its helper in
  `tests/scripts/helpers.bash` are deleted. They required the shared token this
  issue retires. Keeping the credential off disk and away from pull-request code
  is now checked for every workflow in `tests/scripts/push_credentials.bats`.
- `pr_creator_token.bats` and one test in
  `tests/scripts/deno_outdated_workflow.bats` required `ACTIONS_PUSH` with a
  `GITHUB_TOKEN` fallback. The new rule is that only this job's App token opens
  a pull request.
- Two `tests/scripts/bot_push_action.bats` tests of the `GITHUB_TOKEN` fallback
  are gone with the fallback. Dependabot runs without a token are still tested.
- `tests/scripts/deno_outdated_workflow.bats` expected one job with two write
  scopes; it now expects two jobs with none.
- `tests/scripts/workflow_checkout_credentials.bats` loses its exemption for the
  pull-request action, so it is stricter.
- `tests/scripts/workflow_advisory_scan_docs.bats` reads the pull request body
  from its new file; its assertions are unchanged.
- `tests/scripts/yaml_fallback.bats` uses a neutral secret name in its fixture.

**Rules checked.** The credential rules in `AGENTS.md` ("CI / secrets"),
`SECURITY.md` and `RELEASING.md` were updated together. A search for the old
names outside `docs/archive` finds only text that says they are gone, the older
`bot-push` pin described above, and the tests that refuse them.

### Not checked

- A live App push, and required checks starting on a real bot commit. The App is
  not set up here, so this rests on GitHub's documented behaviour and the tests
  above.
- The weekly workflows end to end on GitHub. Their steps were run locally with
  fixtures.
