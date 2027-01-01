## Summary

The pull-request job that builds and checks the real wasm32 and wasm64 bundles
was not a required check, so a red run did not block a merge.

- `.github/rulesets/develop.json` now lists
  `native/WASM score-verified parity (wasm32 + wasm64 bundles)` as a required
  check.
- A new test fails if the job's name in `ci.yml` is not in that list, so
  renaming the job alone is caught too.
- `SECURITY.md` now tells an admin how to add missing required checks to the
  live ruleset without undoing its other settings.

**This does not block merges yet.** The live ruleset still has to be updated by
a repository admin; the command is under Evidence.

Part of #1138

## Spec

### Intent and Rationale

- The job was added in #895 to qualify the bundles before merge. That only works
  if a red run stops the merge.
- The old `SECURITY.md` step sent the whole committed file to GitHub. The live
  ruleset is now stricter than the file, so following it would have weakened
  branch protection.

### Essential Design Decisions

- The documented command starts from the live rules and only adds the required
  checks they lack.
- The other differences between the file and the live ruleset are left alone and
  listed below, because which side is right is the owner's choice.
- The required-check assertion is one shared helper,
  `assert_required_on_develop`, used for this job and for
  `Downstream consumers`.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@a8c33603ba8f — since
  2026-12-29T17:55:02Z (issue opened). Checked by hand: the later commits to
  `ci.yml` or `develop.json` are #1137, which keeps the job's id and name, and
  #1158, which adds a package check to two other jobs. There is no `INTENT.md`.
  Classification: **actionable**.
- Live ruleset compared with the committed file on 2027-01-01. Live lacks two
  required checks: `Downstream consumers` and this job.
- Live is stricter on stale-review dismissal, review-thread resolution,
  up-to-date branches and extra approval for unattributed changes. It also skips
  the checks when a branch is created.
- The file is stricter in two places: it requires code-owner review and has a
  Copilot review rule. Live has neither.
- This run's token has push access but not admin, so it could not update the
  live ruleset.

## Evidence

Backend and CI configuration only; there is nothing visual.

Owner step: a repository admin runs this from the root of an up-to-date
`Develop` checkout after the merge. It is the same command as in `SECURITY.md`.

```bash
(
  set -euo pipefail
  ruleset=repos/stSoftwareAU/NEAT-AI-core/rulesets/15236989
  payload="$(mktemp)"
  gh api "$ruleset" | jq --slurpfile want .github/rulesets/develop.json '
    def checks: .rules[]
      | select(.type == "required_status_checks")
      | .parameters.required_status_checks;
    ($want[0] | checks) as $file
    | {rules: (.rules | map(
        if .type == "required_status_checks"
        then .parameters.required_status_checks |= . + ($file - .)
        else . end))}' > "$payload"
  gh api -X PUT "$ruleset" --input "$payload"
)
```

Everything except the final `PUT` was run against the live ruleset. The only
difference from the live rules was the two added checks.

The job reports on Dependabot pull requests too: it passed on #1142 and on
#1137.

Issues cited in the diff:

- `#1138: The wasm bundle parity job is not a required check, so a red run does not block a merge`

Filed separately: #1144, because `AGENTS.md` said no pull-request check builds
the wasm code, which had been untrue since #895. #1147 has since fixed it on
`Develop`.

## Acceptance Criteria

- **missing** — "apply the same change to the live ruleset" — reason: external:
  a repository admin must run the command under Evidence; this run's token has
  no admin right

## Test Plan

- `tests/scripts/wasm_bundle_score_verified_parity.bats`: 17 of 17 passed. Two
  tests are new:
  - "the Develop ruleset requires the qualification job (Issue #1138)" failed
    before the ruleset change with `is not a required check`, and passes now.
  - "the required-check assertion fails when the ruleset omits the qualification
    job" removes only this job from a copy of the ruleset. The assertion refuses
    that copy for this job and still accepts it for `Downstream consumers`.
- `tests/scripts/check_downstream_consumers.bats`: "the Develop ruleset requires
  the downstream gate" now calls the shared helper. It makes the same assertion
  with the same message, so no coverage was removed.
  - 23 of 24 passed. "a consumer that locks two core releases is re-locked onto
    the candidate for both" stops at `[PRE_PUSH_BLOCKED]`, from this worker's
    git push guard. This PR does not change that test.
- The full `./quality.sh` was not run on the merged tree. No Rust or TypeScript
  file is changed by this PR.
- Run separately and passed: `cargo fmt --all --check`,
  `cargo check --workspace --locked`, `scripts/lockfile-freshness.sh --check`,
  `shellcheck` on `tests/scripts/helpers.bash`, `actionlint` on `ci.yml`,
  `codespell`, `markdownlint-cli2` and `scripts/check_mermaid.py`.
