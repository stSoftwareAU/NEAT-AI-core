#!/usr/bin/env bats
# Tests for the Rust CI lint + compile gates (Issue #143).
#
# The contract under test IS the CI wiring: the issue requires that every push
# and every pull request run a Rust lint gate (cargo clippy) and a
# compile/syntax gate (cargo check / cargo build) so lint regressions and
# syntax errors fail the build. These are "what" tests in the sense allowed by
# AGENTS.md — they assert on the observable CI contract, not on private
# implementation detail.
#
# Asserts on observable outcomes:
#   - ci.yml parses as YAML,
#   - the workflow triggers on pull requests,
#   - a job invokes the clippy lint gate with `-D warnings`,
#   - a job invokes an explicit compile/syntax gate (cargo check / cargo build),
#   - the gate job is not restricted to pull_request events, so it still runs on
#     the non-PR lane the workflow keeps (`workflow_dispatch`),
#   - exactly one job lints on a pull_request event (Issue #337 — no duplicate
#     clippy gate),
#   - third-party actions in the gate job are SHA-pinned (Issue #77).
#
# The checkout credential check (Issue #318) now lives in the repo-wide sweep in
# workflow_checkout_credentials.bats (Issue #477).
#
# Issue #580 changed the wiring these assertions describe: `Develop` is PR-only
# (`.github/rulesets/develop.json`), so a push to it is only ever the merge of a
# PR this workflow already gated, and the duplicate post-merge run was dropped.
# Two assertions moved with it - the trigger test now requires the *absence* of
# a push-to-Develop trigger, and the gate-job test asks whether the job runs on
# the surviving non-PR event (`workflow_dispatch`) instead of on `push`. The
# Issue #143 contract itself is unchanged: a single job still carries both the
# lint and the compile gate, and it is still not PR-only.

setup() {
  # Wires the vendored YAML parser in when PyYAML is missing (Issue #642).
  load helpers
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WORKFLOW="${REPO_ROOT}/.github/workflows/ci.yml"

  # Shared Python helpers, interpolated into the heredocs below. `runs_on`
  # answers the observable question "would this job run for event X?" —
  # replacing an earlier substring check on the `if:` text, which could not
  # tell `github.event_name == 'pull_request'` (PR only) from
  # `github.event_name != 'pull_request'` (everything but a PR).
  read -r -d '' HELPERS <<'HELPERS_PY' || true
import re

def runs_on(job, event):
    cond = str(job.get("if", "")).strip()
    if not cond:
        return True
    expr = cond
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    m = re.fullmatch(r"github\.event_name\s*(==|!=)\s*'([^']+)'", expr)
    if not m:  # unrecognised condition — assume the job runs
        return True
    op, value = m.groups()
    return event == value if op == "==" else event != value

def has_lint(job):
    return any(
        "cargo clippy" in s.get("run", "") and "-D warnings" in s.get("run", "")
        for s in job.get("steps", [])
    )

def has_compile(job):
    return any(
        ("cargo check" in s.get("run", "") or "cargo build" in s.get("run", ""))
        and "--all-targets" in s.get("run", "")
        for s in job.get("steps", [])
    )
HELPERS_PY
}

@test "ci workflow file exists" {
  [ -f "$WORKFLOW" ]
}

@test "ci workflow is valid YAML" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 -c "import yaml,sys; yaml.safe_load(open('$WORKFLOW'))"
  [ "$status" -eq 0 ]
}

@test "ci workflow triggers on PRs and not on pushes to Develop" {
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
# Issue #580 - the PR is the gate; a push to the PR-only default branch is the
# merge of an already-gated PR, so re-running there is pure duplication.
assert "workflow_dispatch" in triggers, triggers
push = triggers.get("push") or {}
branches = push.get("branches") or []
assert "Develop" not in branches, branches
PY
  [ "$status" -eq 0 ]
}

@test "ci workflow runs a clippy lint gate with -D warnings" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
runs = [
    s.get("run", "")
    for job in data["jobs"].values()
    for s in job.get("steps", [])
]
assert any("cargo clippy" in r and "-D warnings" in r for r in runs), runs
PY
  [ "$status" -eq 0 ]
}

@test "ci workflow runs an explicit compile/syntax gate (cargo check or build)" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WORKFLOW"))
runs = [
    s.get("run", "")
    for job in data["jobs"].values()
    for s in job.get("steps", [])
]
def is_gate(r):
    return ("cargo check" in r or "cargo build" in r) and "--all-targets" in r
assert any(is_gate(r) for r in runs), runs
PY
  [ "$status" -eq 0 ]
}

@test "ci workflow gates lint + compile off the PR lane too (not pull_request only)" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
$HELPERS
data = yaml.safe_load(open("$WORKFLOW"))

# At least one job must carry BOTH gates and must run on the non-PR lane the
# workflow keeps, so the default branch can still be lint- and compile-gated on
# demand. Issue #580 dropped the push trigger, leaving workflow_dispatch.
gate_jobs = [
    job for job in data["jobs"].values()
    if has_lint(job) and has_compile(job)
]
assert gate_jobs, "no single job carries both the lint and compile gates"
runs_off_pr = [job for job in gate_jobs if runs_on(job, "workflow_dispatch")]
assert runs_off_pr, "lint+compile gate job does not run on workflow_dispatch"
PY
  [ "$status" -eq 0 ]
}

# Issue #337 — `quality` and `rust-gates` both ran the identical
# `cargo clippy --workspace --all-targets --all-features -- -D warnings`
# on every pull request, compiling the whole workspace twice in separate jobs
# with separate caches. Exactly one job must lint a PR; `rust-gates` keeps its
# stated purpose by running on the events `quality` does not cover.
@test "exactly one job runs the clippy lint gate on a pull_request event" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
$HELPERS
data = yaml.safe_load(open("$WORKFLOW"))
linting = [
    name for name, job in data["jobs"].items()
    if has_lint(job) and runs_on(job, "pull_request")
]
assert len(linting) == 1, f"expected exactly one PR lint job, got {linting}"
PY
  [ "$status" -eq 0 ]
}

@test "ci workflow pins third-party actions to commit SHAs" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
data = yaml.safe_load(open("$WORKFLOW"))
sha_re = re.compile(r"^[A-Za-z0-9_.\-/]+@[0-9a-f]{40}$")
for job in data["jobs"].values():
    for step in job.get("steps", []):
        uses = step.get("uses")
        # A `./` action is this repository's own, at the commit under test.
        if uses is None or uses.startswith("./"):
            continue
        assert sha_re.match(uses), f"action not SHA-pinned: {uses}"
PY
  [ "$status" -eq 0 ]
}
