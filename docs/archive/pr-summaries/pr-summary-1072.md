# PR Summary — #1072, pin Node to an exact patched release in Markdown Lint

## Summary

**Before:** `markdown-lint.yml` set up Node with `node-version: "lts/*"`. Run
50790383193 on 21 December 2026 got Node 26.15.0, which has the critical V8
`JSON.parse` flaw fixed in 26.15.1. Nothing checked which Node a workflow
selected.

**After:** `tests/scripts/workflow_node_pin.bats` sweeps every workflow and local
composite action. Each `actions/setup-node` step must select an exact release at
or above its line's advisory patched floor (26.15.1, 24.24.0 or 22.24.0; any
other line is refused), and the very next step must run
`test "$(node --version)" = "v<pin>"`, so the job fails before anything is
installed if the runner serves another Node. The Markdown Lint job pins
`26.15.1` and asserts it; the action SHA, permissions, install pin and check name
are unchanged.

**How:** the sweep is Python over the parsed YAML, like the other workflow
sweeps. Seven fixture tests prove it accepts the good form and refuses a
floating selector, a release below the floor, an unsupported line, a missing
assert and an assert for another version. One test runs the assert line under
`bash -e` with a stub `node` reporting 26.15.0 and checks it fails.

The workflow edit is in the PR description: this connection cannot push files
under `.github/workflows/`.
