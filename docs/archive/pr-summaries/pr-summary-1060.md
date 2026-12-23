# PR Summary — #1060, one family Markdown lint action in core

## Summary

**Before:** all 14 NEAT-AI family repositories carry their own `.github/workflows/markdown-lint.yml`, in 13 different versions. They pin different `actions/checkout` and `actions/setup-node` commits, install `markdownlint-cli2` at 0.22.1, 0.23.0, 0.23.2 or 0.23.3, some with `--ignore-scripts` and some without, and run whatever Node `lts/*` resolves to that day.

**After:** core owns one composite action, `.github/actions/markdown-lint`, holding the whole lint: checkout without persisted credentials, an exact patched Node (26.15.1, asserted at run time), one pinned `markdownlint-cli2@0.23.3` installed with `--ignore-scripts`, and the run against the calling repository's own `.markdownlint-cli2.jsonc`. Bumping the CLI, the Node pin or a pinned action is one change in core.

**How:**

- A composite action, not the reusable workflow the issue sketched: a reusable workflow renames every caller's check to `<caller> / <called>`, so all 14 rulesets would need an admin edit. A composite action runs inside the caller's own job, so every required check keeps its name. All family repositories are public, so a cross-repository `uses:` needs no access grant.
- Siblings call it at `@Develop`, as they already follow core's `deno-pin-sync` workflow, so a bump reaches them without 13 follow-up PRs.
- Core runs the action from its own checkout (`./.github/actions/markdown-lint` with `checkout: "false"`), so a PR that changes the action is linted by the changed action, and the Mermaid gate stays as core's own steps after it.
- `tests/scripts/markdown_lint_workflow.bats` reads the lint steps through the local action (a `lint_steps` helper expands a `./` action into its `runs.steps`), so the existing pins (setup-node SHA, exact npm version, persisted credentials) are asserted where they now live. Two new tests pin the shape: the workflow checks out first and then runs the local action with `checkout: "false"`, and the action is composite with a shell on every run step.

The workflow file change is in the PR description: the connection that opened this PR cannot push `.github/workflows/`.

## Test Plan

- [x] `bats tests/scripts/markdown_lint_workflow.bats`: 19/19 with the workflow change applied; without it only the new "runs the family Markdown lint action from this checkout" test fails.
- [x] `npx markdownlint-cli2@0.23.3` on this tree: 0 issues in 72 files.
- [x] `actionlint` over all workflows with the change applied: no new findings.
