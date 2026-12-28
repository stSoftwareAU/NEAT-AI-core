#!/usr/bin/env bats
# Tests for the Markdown Lint GitHub Actions workflow (Issue #56).
# Asserts on observable outcomes:
#   - the workflow YAML parses,
#   - the markdownlint-cli2 config file is valid JSONC and applies,
#   - markdownlint-cli2 actually passes against the current tree.
#
# The checkout credential check (Issue #322) now lives in the repo-wide sweep in
# workflow_checkout_credentials.bats, and the branch-filter assertion runs
# through the shared glob model in helpers.bash (Issue #477).

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WORKFLOW="${REPO_ROOT}/.github/workflows/markdown-lint.yml"
  CONFIG="${REPO_ROOT}/.markdownlint-cli2.jsonc"
  ACTION="${REPO_ROOT}/.github/actions/markdown-lint/action.yml"
  # Issue #1060 — the lint steps live in the family's composite action, which
  # the workflow runs from this checkout. `lint_steps(path)` returns the
  # markdownlint job's steps with each local action expanded in place, so the
  # assertions below see what the job actually runs.
  export PYTHONPATH="${BATS_TEST_TMPDIR}${PYTHONPATH:+:$PYTHONPATH}"
  cat >"${BATS_TEST_TMPDIR}/lint_steps.py" <<PY
import os
import shlex
import yaml

ROOT = "${REPO_ROOT}"


def lint_steps(path):
    data = yaml.safe_load(open(path))
    out = []
    for step in data["jobs"]["markdownlint"]["steps"]:
        uses = step.get("uses", "")
        if isinstance(uses, str) and uses.startswith("./"):
            action = yaml.safe_load(open(os.path.join(ROOT, uses, "action.yml")))
            out.extend(action["runs"]["steps"])
        else:
            out.append(step)
    return out


def mermaid_step(steps):
    matches = [s for s in steps if s.get("name") == "Validate Mermaid blocks"]
    assert len(matches) == 1, "Validate Mermaid blocks step missing or duplicated"
    step = matches[0]
    assert "if" not in step, "Mermaid validation is conditional"
    assert not step.get("continue-on-error"), "Mermaid failure is ignored"
    assert shlex.split(step["run"]) == [
        "python3", "scripts/check_mermaid.py", ".", "<", "/dev/null"
    ], "Mermaid validation must run Python unconditionally and propagate failure"
    return step
PY
}

@test "markdown-lint workflow file exists" {
  [ -f "$WORKFLOW" ]
}

@test "markdown-lint workflow is valid YAML" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 -c "import yaml,sys; yaml.safe_load(open('$WORKFLOW'))"
  [ "$status" -eq 0 ]
}

@test "markdown-lint workflow gates PRs only and does not re-run on push to Develop" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
# YAML parses bare 'on:' as boolean True in some loaders; tolerate both.
triggers = data.get("on") or data.get(True)
assert triggers is not None, data
assert "pull_request" in triggers, triggers
# Issue #316 — a lint/check workflow gates the PR; re-running it on push to
# the default branch duplicates the run that already gated the merge.
push = triggers.get("push")
branches = (push or {}).get("branches") or []
assert "Develop" not in branches, branches
PY
  [ "$status" -eq 0 ]
}

# Issue #329 — milestone sub-issue PRs target a shared milestone/<slug> branch.
# GitHub branch-filter globs treat `*` as "any chars except /", so a filter of
# ["*"] never matches milestone/<slug> and this lint gate silently skips those
# PRs. The filter must match milestone branches so the gate runs on them too.
@test "markdown-lint workflow pull_request filter matches milestone branches" {
  require_python3
  # The existing default branches must still match too.
  run assert_pr_branch_filter_matches "$WORKFLOW" \
    "milestone/clean-up-23-jul" Develop main
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "markdown-lint workflow exposes a markdownlint job that runs markdownlint-cli2" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import sys, yaml
from lint_steps import lint_steps
data = yaml.safe_load(open("$WORKFLOW"))
job = data["jobs"]["markdownlint"]
assert job["runs-on"] == "ubuntu-latest", job
steps = lint_steps("$WORKFLOW")
runs = [s.get("run","") for s in steps]
assert any("markdownlint-cli2" in r and "install" not in r for r in runs), runs
PY
  [ "$status" -eq 0 ]
}

@test "markdown-lint workflow pins third-party actions to commit SHAs" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
from lint_steps import lint_steps
sha_re = re.compile(r"^[A-Za-z0-9_.\-/]+@[0-9a-f]{40}$")
for step in lint_steps("$WORKFLOW"):
    uses = step.get("uses")
    if uses is None:
        continue
    assert sha_re.match(uses), f"action not SHA-pinned: {uses}"
PY
  [ "$status" -eq 0 ]
}

@test "markdown-lint workflow does not pin actions/setup-node to a deprecated Node 20 SHA" {
  # Regression test for Issue #98 — actions/setup-node@v4
  # (SHA 49933ea5288caeca8642d1e84afbd3f7d6820020) ships the Node 20
  # runtime that GitHub-hosted runners are deprecating. Catch any
  # accidental rollback to that SHA.
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
DEPRECATED_NODE20_SHAS = {
    # actions/setup-node@v4 — Node 20 runtime.
    "49933ea5288caeca8642d1e84afbd3f7d6820020",
    # actions/setup-node@v3 — Node 16 runtime (also deprecated).
    "1a4442cacd436585916779262731d5b162bc6ec7",
}
from lint_steps import lint_steps
setup_node_steps = [
    s for s in lint_steps("$WORKFLOW")
    if isinstance(s.get("uses"), str) and s["uses"].startswith("actions/setup-node@")
]
assert setup_node_steps, "actions/setup-node step missing"
for step in setup_node_steps:
    ref = step["uses"].split("@", 1)[1]
    assert ref not in DEPRECATED_NODE20_SHAS, (
        f"actions/setup-node pinned to deprecated Node 20/16 SHA: {ref}"
    )
PY
  [ "$status" -eq 0 ]
}

# Issue #379 — business-logic change, documented deliberately. This test
# previously asserted the opposite ("gates Mermaid validation on a Deno worker
# module"): the step was conditional on `worker/deno/mod.ts`, a module that
# never exists in this repository, so the gate self-skipped on every run and a
# broken diagram in docs/archive/pr-summaries/pr-summary-334.md landed
# unnoticed. The gate is now unconditional and repo-owned.
@test "markdown-lint workflow validates Mermaid unconditionally with the repo-owned gate" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
steps = data["jobs"]["markdownlint"]["steps"]
from lint_steps import mermaid_step
mermaid_step(steps)
# No step may reference a module owned by another repository.
for s in steps:
    assert "worker/deno/mod.ts" not in str(s.get("run", "")), s
    assert "worker/deno/mod.ts" not in str(s.get("if", "")), s
PY
  [ "$status" -eq 0 ]
}

@test "Mermaid workflow contract accepts multiline commands and rejects skipped or masked scans" {
  require_python3
  run python3 - <<'PY'
import yaml
from lint_steps import mermaid_step

for command in [
    "python3 scripts/check_mermaid.py . < /dev/null",
    "python3  scripts/check_mermaid.py  .  < /dev/null\n",
]:
    step = {"name": "Validate Mermaid blocks", "run": command}
    assert mermaid_step([step]) == step
steps = yaml.safe_load("""- name: Validate Mermaid blocks
  run: |
    python3 scripts/check_mermaid.py . < /dev/null
""")
assert mermaid_step(steps) == steps[0]
base = steps[0]
for bad in [
    [],
    [dict(base, **{"if": "false"})],
    [dict(base, **{"continue-on-error": True})],
    [dict(base, run="deno run --allow-read scripts/check_mermaid.ts .")],
    [dict(base, run=base["run"].strip() + " || true")],
]:
    try:
        mermaid_step(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError(f"unsafe Mermaid step accepted: {bad}")
PY
  [ "$status" -eq 0 ]
}

@test "the workflow Mermaid command fails on broken Markdown and accepts repaired Markdown" {
  require_python3
  run python3 - "$WORKFLOW" "$REPO_ROOT" "$BATS_TEST_TMPDIR" <<'PY'
import pathlib
import shutil
import subprocess
import sys
import yaml
from lint_steps import mermaid_step

workflow, root, temp = map(pathlib.Path, sys.argv[1:])
steps = yaml.safe_load(workflow.read_text())["jobs"]["markdownlint"]["steps"]
command = mermaid_step(steps)["run"]
(temp / "scripts").mkdir()
shutil.copy(root / "scripts/check_mermaid.py", temp / "scripts/check_mermaid.py")
doc = temp / "bad.md"
doc.write_text("```mermaid\nsequenceDiagram\n    A->>B: one; two\n```\n")
bad = subprocess.run(command, shell=True, cwd=temp, capture_output=True, text=True)
assert bad.returncode == 1, bad
assert "[mermaid] ./bad.md:1 (sequenceDiagram): Line 2:" in bad.stderr, bad.stderr
assert "message text contains unescaped ';'" in bad.stderr, bad.stderr
assert "check-mermaid: FAILED — 1 Mermaid problem(s) found." in bad.stderr, bad.stderr
doc.write_text(doc.read_text().replace("one; two", "one — two"))
good = subprocess.run(command, shell=True, cwd=temp, capture_output=True, text=True)
assert good.returncode == 0, good
assert good.stdout == "check-mermaid: all Mermaid blocks passed\n", good.stdout
assert good.stderr == "", good.stderr
PY
  echo "$output"
  [ "$status" -eq 0 ]
}

# The gate is worthless if its own unit tests never run in CI.
@test "markdown-lint workflow runs the Mermaid gate unit tests" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
runs = [s.get("run", "") for s in data["jobs"]["markdownlint"]["steps"]]
assert any(
    "python3 -m unittest discover -s tests -p check_mermaid_test.py" in r for r in runs
), runs
PY
  [ "$status" -eq 0 ]
}

# Behavioural check: the committed gate must actually reject a broken diagram
# and accept the current tree.
@test "repo-owned Mermaid gate rejects a broken diagram and passes the tree" {
  require_python3
  TMP="$(mktemp -d)"
  printf '```mermaid\nsequenceDiagram\n    A->>B: one; two\n```\n' > "$TMP/bad.md"
  run python3 "${REPO_ROOT}/scripts/check_mermaid.py" "$TMP"
  rm -rf "$TMP"
  [ "$status" -eq 1 ]
  [[ "$output" == *"bad.md:1 (sequenceDiagram): Line 2:"* ]]
  [[ "$output" == *"message text contains unescaped ';'"* ]]
  [[ "$output" == *"check-mermaid: FAILED — 1 Mermaid problem(s) found."* ]]

  run python3 "${REPO_ROOT}/scripts/check_mermaid.py" "$REPO_ROOT"
  [ "$status" -eq 0 ]
}

@test "markdownlint config file exists and is valid JSONC" {
  [ -f "$CONFIG" ]
  if ! command -v node &>/dev/null; then
    skip "node required for JSONC parse"
  fi
  # Strip // and /* */ comments, then JSON.parse.
  run node -e "
    const fs = require('fs');
    const src = fs.readFileSync(process.argv[1], 'utf8')
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/^\s*\/\/.*$/gm, '');
    JSON.parse(src);
  " "$CONFIG"
  [ "$status" -eq 0 ]
}

@test "markdownlint-cli2 passes against the current tree" {
  if ! command -v markdownlint-cli2 &>/dev/null; then
    skip "markdownlint-cli2 not installed locally"
  fi
  cd "$REPO_ROOT"
  run markdownlint-cli2
  [ "$status" -eq 0 ]
}

# Behavioural sanity check: a deliberately malformed Markdown file must
# fail markdownlint-cli2 when it is in scope. Confirms the gate is wired
# up rather than silently passing.
@test "markdownlint-cli2 rejects a known-bad Markdown file" {
  if ! command -v markdownlint-cli2 &>/dev/null; then
    skip "markdownlint-cli2 not installed locally"
  fi
  TMP="$(mktemp -d)"
  cp "$CONFIG" "$TMP/.markdownlint-cli2.jsonc"
  # MD009 trailing-space + MD047 missing final newline + MD022 missing
  # blank line below heading. These are not disabled in the config.
  printf '# Title\nbody with trailing space   \n## Sub\nbody' > "$TMP/bad.md"
  cd "$TMP"
  run markdownlint-cli2 "bad.md"
  rm -rf "$TMP"
  [ "$status" -ne 0 ]
}

# Issue #728 — CI lints a fresh checkout, which contains only tracked files, but
# a local run lints whatever is on disk. Tool caches written into the worktree
# (the `graft/` code-graph mirror is 156 generated Markdown files) were therefore
# linted locally and never in CI, so the gate was red on an untouched default
# branch while every PR run was green. The config must honour `.gitignore` so the
# two file sets agree.
@test "markdownlint-cli2 skips Markdown under a git-ignored directory" {
  if ! command -v markdownlint-cli2 &>/dev/null; then
    skip "markdownlint-cli2 not installed locally"
  fi
  TMP="$(mktemp -d)"
  cp "$CONFIG" "$TMP/.markdownlint-cli2.jsonc"
  printf 'generated/\n' > "$TMP/.gitignore"
  mkdir -p "$TMP/generated"
  # Same malformed Markdown the in-scope case above rejects.
  printf '# Title\nbody with trailing space   \n## Sub\nbody' > "$TMP/generated/bad.md"
  cd "$TMP"
  run markdownlint-cli2
  echo "$output"
  rm -rf "$TMP"
  [ "$status" -eq 0 ]
}

# The companion half: the gate only treats a tool cache as out of scope if the
# committed `.gitignore` says so. `.git/info/exclude` is worker-local and
# markdownlint-cli2 never reads it, so this replays the committed `.gitignore`
# against a graft cache in a throwaway tree — no dependence on whatever local
# exclude the checkout happens to carry.
@test "markdownlint-cli2 skips the graft code-graph cache under the committed gitignore" {
  if ! command -v markdownlint-cli2 &>/dev/null; then
    skip "markdownlint-cli2 not installed locally"
  fi
  TMP="$(mktemp -d)"
  cp "$CONFIG" "$TMP/.markdownlint-cli2.jsonc"
  cp "${REPO_ROOT}/.gitignore" "$TMP/.gitignore"
  mkdir -p "$TMP/graft/neat-core/src"
  # Mirrors what graft writes: a generated Markdown file per source file, in
  # prose markdownlint rejects (MD009/MD022/MD047).
  printf '# Title\nbody with trailing space   \n## Sub\nbody' \
    > "$TMP/graft/neat-core/src/creature_validate.md"
  cd "$TMP"
  run markdownlint-cli2
  echo "$output"
  rm -rf "$TMP"
  [ "$status" -eq 0 ]
}

# Honouring `.gitignore` narrows what the gate sees, so it must be proved not to
# narrow too far: a tracked Markdown file dropped from the run would pass the
# gate by never being read. Every tracked file the config does not explicitly
# ignore has to be linted.
@test "markdownlint-cli2 lints every tracked Markdown file the config does not ignore" {
  if ! command -v markdownlint-cli2 &>/dev/null; then
    skip "markdownlint-cli2 not installed locally"
  fi
  cd "$REPO_ROOT"
  expected="$(git ls-files '*.md' \
    | grep -cv -e '^docs/pr-summary-' -e '^docs/archive/pr-summaries/pr-summary-')"
  run markdownlint-cli2
  echo "$output"
  linted="$(echo "$output" | sed -n 's/^Linting: \([0-9][0-9]*\) file.*/\1/p')"
  [ -n "$linted" ]
  [ "$linted" -eq "$expected" ]
}

# Issue #581 (BP-CI-INSTALL-PIN-npm-markdownlint-cli2) — a `run:` step that
# installs a package without an exact version resolves whatever the registry
# serves at that moment, so a hijacked release executes on the runner the
# instant it is published. Dependabot's cooldown only covers manifests and a
# `run:` block is not a manifest, so the pin is the only embargo here.
@test "markdown-lint workflow pins every npm install to an exact version" {
  require_python3
  run python3 - "$WORKFLOW" <<'PY'
import re
import sys

import yaml

EXACT = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")

from lint_steps import lint_steps

unpinned = []
for steps in [lint_steps(sys.argv[1])]:
    for step in steps:
        script = step.get("run")
        if not script:
            continue
        # Resolve any ${VAR}/$VAR the step pins in its own `env:` block, so a
        # version held in an env var counts as pinned.
        for name, value in (step.get("env") or {}).items():
            script = script.replace("${%s}" % name, str(value))
            script = script.replace("$%s" % name, str(value))
        for line in script.splitlines():
            tokens = line.split()
            if not tokens or tokens[0] != "npm":
                continue
            if len(tokens) < 2 or tokens[1] not in ("install", "i", "add"):
                continue
            for spec in tokens[2:]:
                if spec.startswith("-"):
                    continue
                spec = spec.strip("\"'")
                name, sep, version = spec.rpartition("@")
                if not sep or not name or not EXACT.match(version):
                    unpinned.append(line.strip())

assert not unpinned, f"npm install without an exact version pin: {unpinned}"
PY
  echo "$output"
  [ "$status" -eq 0 ]
}

# Issue #1060 — one Markdown lint for the family. The steps live in the
# composite action, which core runs from its own checkout (so a PR that changes
# the action is linted by the changed action) and the other family
# repositories call pinned to a core commit SHA (#1079). Each caller keeps its own job, so required
# status check names do not change.
@test "markdown-lint workflow runs the family Markdown lint action from this checkout" {
  require_python3
  run python3 - "$WORKFLOW" <<'PY'
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["markdownlint"]["steps"]
uses = [s.get("uses", "") for s in steps]
assert uses[0].startswith("actions/checkout@"), uses
local = [s for s in steps if s.get("uses") == "./.github/actions/markdown-lint"]
assert len(local) == 1, uses
assert (local[0].get("with") or {}).get("checkout") == "false", local[0]
assert uses.index("./.github/actions/markdown-lint") == 1, uses
PY
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the family Markdown lint action is a composite action whose run steps name a shell" {
  require_python3
  run python3 - "$ACTION" <<'PY'
import sys

import yaml

action = yaml.safe_load(open(sys.argv[1]))
runs = action["runs"]
assert runs["using"] == "composite", runs
for step in runs["steps"]:
    if "run" in step:
        assert step.get("shell") == "bash", step
assert action["inputs"]["checkout"]["default"] == "true", action["inputs"]
PY
  echo "$output"
  [ "$status" -eq 0 ]
}
