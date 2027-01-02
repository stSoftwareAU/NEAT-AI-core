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
by #1161. The two CI jobs request only `contents: write` through `bot-push`; the
weekly PR jobs also request `pull-requests: write`. Their native `GITHUB_TOKEN`
has `contents: read`. This does not change the existing review or required-check
controls.

| Workflow                   | Job                 | What needs the App token               |
| -------------------------- | ------------------- | -------------------------------------- |
| `ci.yml`                   | `version-increment` | Pushes the version and dependency bump |
| `ci.yml`                   | `auto-format`       | Pushes the formatting fixes            |
| `deno-outdated.yml`        | `open-pull-request` | Opens the weekly Deno update           |
| `upgrade-dependencies.yml` | `open-pull-request` | Opens the weekly Cargo update          |

**Why `GITHUB_TOKEN` will not do:** GitHub runs no checks on what it writes, or
holds them for approval, so required checks would not run by themselves. For that
case, issue #1161 asks for a repository-scoped, short-lived App credential. The
reads replace the shared `ACTIONS_PUSH` token that the same writers read on
`Develop`. `deno-pin-sync.yml` already reads both App secrets there.

**Owner approval:** the automated review blocks on each of the eight lines that
read these two secrets (two per job) until the owner approves them out of band.
That approval is for this change only; it adds no manual step to routine runs.
No further commit can supply it.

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
| `tests/scripts/push_credentials.bats`, live check  | 25 problems listed in four workflows                   |
| `tests/scripts/dependency_update_hand_over.bats`   | 4 of 4 failed                                          |
| `tests/scripts/workflow_checkout_credentials.bats` | 2 of 2 failed                                          |

**Local checks.** `bats tests/scripts` ran 1,038 tests: 1,035 passed, 1 was
skipped (`cargo-cyclonedx` is not installed) and 2 failed. Both also fail on
`Develop@abb24d3`, because this sandbox's own pre-push hook refuses their pushes
to a temporary repository:

- `tests/scripts/check_downstream_consumers.bats`: "a consumer that locks two
  core releases is re-locked onto the candidate for both"
- `tests/scripts/family_pins.bats`: "Cargo.lock follows when a sibling's release
  still pins an older neat-core"

`actionlint` reports no warning or error; its only findings are ShellCheck
SC2016 information notes on the literal backticks in the two weekly PR-body
scripts. CI on `ca71912`, the commit before this summary was last rewritten,
passed every check that ran, including _Quality Checks_, _Scripts & spelling_
(the whole bats suite) and _Downstream consumers_.

**The required-check rules can fail.** Each of these was switched off in turn in
a copy of `push_credentials.bats`, and each time a test went red: the
`pull_request`, `synchronize`, path, `branches`, `branches-ignore`, job `if:`,
checkout `ref`, missing-ruleset, unreported-check and skip-marker rules, plus
the workflow-level App secret and checkout `token` rules.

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

**Test protection removed or changed, and what covers it now.** Paths below are
under `tests/scripts/`.

- **`ci_push_credential_persistence.bats`, deleted.**
  - Obsolete: the two `ci.yml` writers handed `ACTIONS_PUSH` to `bot-push` as
    `push-pat`, and the `ci.yml` header described it as an org-level token.
    Nothing reads that token now.
  - Remaining: no credential on disk, App secrets reach only the step that uses
    them, and no `run` step pushes by itself.
  - Covered by
    `push_credentials.bats::a writer job holds no write scope, stored credential or way to hide a failure`,
    `push_credentials.bats::the App secrets reach only the step that uses them`,
    `push_credentials.bats::the writers the rules are about are all there` and
    `push_credentials.bats::the shared token and wholesale secret access are refused`.
- **`helpers.bash`, `assert_just_in_time_push_credential` removed.** Its only
  callers were in the deleted file; the tests above cover what it checked.
- **`pr_creator_token.bats`, deleted.**
  - Obsolete: `create-pull-request` used `ACTIONS_PUSH`, falling back to
    `GITHUB_TOKEN`.
  - Remaining: the weekly updater still opens its pull request with that action,
    and never with `GITHUB_TOKEN`; only this job's App token is accepted.
  - Covered by
    `push_credentials.bats::a pull request opens only with this job's App token`
    and
    `push_credentials.bats::the writers the rules are about are all there`.
- **`bot_push_action.bats`, "GITHUB_TOKEN is the last resort, and says it starts
  no checks", removed.**
  - Obsolete: a push with no other credential used `GITHUB_TOKEN` and warned.
  - Remaining: an ambient token is never used.
  - Covered by
    `bot_push_action.bats::another token in the environment is never used in place of the App's`.
- **`bot_push_action.bats`, "Dependabot's branch is never pushed with
  GITHUB_TOKEN, only with a push credential", replaced.**
  - Obsolete: the `GITHUB_TOKEN` case.
  - Remaining: a Dependabot run pushes with an App token, and without one leaves
    the change out.
  - Covered by
    `bot_push_action.bats::a Dependabot run with an App token pushes the change`
    and
    `bot_push_action.bats::with no credential a person's run fails and Dependabot's leaves the change out`.
- **`bot_push_action.bats`, "the token chain is App, then ACTIONS_PUSH, then
  GITHUB_TOKEN", replaced.**
  - Obsolete: the three-step chain.
  - Remaining: actions stay pinned to a commit and the token is minted for this
    repository with `contents: write`.
  - Covered by
    `bot_push_action.bats::the only credential is the App token, minted for this repository with contents: write`.
- **`deno_outdated_workflow.bats`, "the job holds only the write scopes opening
  a PR needs", replaced.**
  - Obsolete: one job with `contents` and `pull-requests` write.
  - Remaining: two jobs, each with `contents: read`; the write scopes are on the
    App token.
  - Covered by
    `deno_outdated_workflow.bats::no job holds a write scope; the App token opens the pull request`
    and
    `push_credentials.bats::a pull request opens only with this job's App token`.
- **`deno_outdated_workflow.bats`, "create-pull-request authenticates with
  ACTIONS_PUSH and falls back to GITHUB_TOKEN", removed.**
  - Obsolete: that fallback.
  - Remaining: only this job's App token opens the pull request.
  - Covered by
    `push_credentials.bats::a pull request opens only with this job's App token`.
- **`workflow_checkout_credentials.bats`** loses its exemption for the
  pull-request action, so
  `workflow_checkout_credentials.bats::every checkout in a job that never uses the remote drops the credential`
  is stricter.
- **`workflow_advisory_scan_docs.bats::the generated PR body credits the advisory scan rather than cargo audit alone`**
  reads the body from its new file; its assertions are unchanged.
- **`yaml_fallback.bats::safe_dump keeps a multi-line run body searchable`**
  uses a neutral secret name in its fixture.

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
