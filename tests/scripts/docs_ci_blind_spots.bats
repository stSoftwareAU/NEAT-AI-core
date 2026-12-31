#!/usr/bin/env bats
# Regression assertions for Issue #502 (BP-4d74b443d1bd) — two CI blind spots
# lived only in the PR-summary archive:
#
#   1. only the bundle job of a non-draft pull request (Issue #895) builds for
#      wasm, so an orphaned `use core::arch::wasm32::{…}` behind
#      `#[cfg(target_arch = "wasm32")]` is green in `quality.sh` and on every
#      host gate (Issues #422, #423, #448, #1144);
#   2. a gate conditioned on a file another repo owns self-skips forever, and
#      GitHub rejects `timeout-minutes:` on a reusable-workflow caller job
#      (Issues #379, #333).
#
# Each test pairs a premise assertion against the committed pipeline files with
# a doc assertion against AGENTS.md, so they fail both when the prose drifts and
# when the pipeline changes underneath the prose.

load helpers

setup() {
  require_python3
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  AGENTS="${REPO_ROOT}/AGENTS.md"
  QUALITY="${REPO_ROOT}/quality.sh"
  WORKFLOWS="${REPO_ROOT}/.github/workflows"
  WASM_CHECK='cargo check -p neat-core --target wasm32-unknown-unknown'
}

# Emit the "CI / secrets" section of AGENTS.md, from its heading to the next
# level-2 heading, so a claim elsewhere in the file cannot satisfy a test that
# is about that section.
ci_secrets_section() {
  python3 - "$AGENTS" <<'PY'
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
start = next(
    (i for i, l in enumerate(lines) if l.strip().lower() == "## ci / secrets"),
    None,
)
if start is None:
    sys.exit("AGENTS.md has no '## CI / secrets' section")
end = next(
    (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
    len(lines),
)
print("\n".join(lines[start:end]))
PY
}

# --- 1. one PR job builds for wasm -------------------------------------------

@test "only the bundle job of a pull request builds for wasm, and quality.sh never does" {
  # The premise the doc assertions rest on. `rustup target add` alone does not
  # count as a build, so only the compile invocations are searched for: a direct
  # cargo or wasm-pack one, and the script that wraps them.
  run python3 - "$WORKFLOWS" <<'PY'
import pathlib
import re
import sys

import yaml

direct = re.compile(
    r"cargo\s+(?:\+\S+\s+)?(?:build|check|clippy|test|rustc)\b[^\n]*"
    r"(wasm32|wasm64)-unknown-unknown"
)
bundle = re.compile(r"build-wasm-bundle\.sh\b[^\n]*--arch[= ](wasm32|wasm64)")
builds = {}
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.yml")):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = data.get("on") or data.get(True) or {}
    names = triggers if isinstance(triggers, (dict, list)) else [triggers]
    if "pull_request" not in names:
        continue
    for job_id, job in (data.get("jobs") or {}).items():
        for step in job.get("steps") or []:
            script = (step.get("run") or "").replace("\\\n", " ")
            found = direct.findall(script) + bundle.findall(script)
            if "wasm-pack build" in script:
                found.append("wasm32")
            if found:
                builds.setdefault(f"{path.name}:{job_id}", set()).update(found)
expected = {"ci.yml:wasm-score-verified-parity": {"wasm32", "wasm64"}}
if builds != expected:
    sys.exit("the pull-request jobs that build for wasm changed — update "
             f"AGENTS.md and this test:\n{builds}")
PY
  [ "$status" -eq 0 ]

  ! grep -q 'wasm32' "$QUALITY"
}

@test "wasm-bundle.yml builds wasm32 only on push to Develop" {
  run python3 - "${WORKFLOWS}/wasm-bundle.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
triggers = data.get("on") or data.get(True)
assert set(triggers) == {"push"}, f"expected a push-only trigger, got {triggers}"
assert triggers["push"]["branches"] == ["Develop"], triggers["push"]
body = yaml.safe_dump(data)
assert "wasm32-unknown-unknown" in body, "wasm-bundle.yml never names the target"
PY
  [ "$status" -eq 0 ]
}

@test "AGENTS.md CI section names the PR job that builds wasm32 and the manual check" {
  run ci_secrets_section
  [ "$status" -eq 0 ]
  local section="$output"

  printf '%s\n' "$section" | grep -q -- "$WASM_CHECK"
  printf '%s\n' "$section" | grep -q 'wasm-bundle\.yml'
  # An agent must be told where the gate is and that `quality.sh` has none, not
  # merely handed a command.
  printf '%s\n' "$section" | grep -q 'wasm-score-verified-parity'
  printf '%s\n' "$section" | grep -Fq '`quality.sh` never builds for wasm'
}

@test "AGENTS.md no longer says that pull requests do not build for wasm" {
  # Issue #1144 — these claims outlived the job that made them false.
  ! grep -Eiq 'no PR gate compiles|not\*\* compiled by any PR gate|(not gated|ungated) on PRs' "$AGENTS"
}

@test "AGENTS.md records the WASI bit-diff method for numeric wasm changes" {
  run ci_secrets_section
  [ "$status" -eq 0 ]
  local section="$output"

  printf '%s\n' "$section" | grep -q 'wasm32-wasip1'
  printf '%s\n' "$section" | grep -q 'target-feature=+simd128,+relaxed-simd'
}

@test "the SIMD sections cross-reference the wasm32 check" {
  # The blind spot bites while editing SIMD code, so the pointer has to be
  # reachable from there — not only from the CI section.
  run python3 - "$AGENTS" "$WASM_CHECK" <<'PY'
import sys

path, needle = sys.argv[1], sys.argv[2]
section, hits = None, []
for line in open(path, encoding="utf-8").read().splitlines():
    if line.startswith("## "):
        section = line[3:].strip()
    if needle in line and section and section.lower() != "ci / secrets":
        hits.append(section)
simd = [s for s in hits if "simd" in s.lower() or "wasm" in s.lower()]
if not simd:
    sys.exit(f"no SIMD/wasm section cites {needle!r}; cited by: {hits}")
PY
  [ "$status" -eq 0 ]
}

# --- 2. gates are repo-owned and unconditional ------------------------------

@test "the Mermaid gate is repo-owned and runs unconditionally" {
  # Premise: the gate script lives here, and neither the CI step nor the
  # quality.sh call is guarded by a condition.
  [ -f "${REPO_ROOT}/scripts/check_mermaid.py" ]

  run python3 - "${WORKFLOWS}/markdown-lint.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
steps = [
    s
    for job in (data.get("jobs") or {}).values()
    for s in job.get("steps") or []
    if "check_mermaid.py" in (s.get("run") or "")
]
assert steps, "markdown-lint.yml never runs scripts/check_mermaid.py"
guarded = [s.get("name") for s in steps if s.get("if")]
assert not guarded, f"Mermaid steps carry an if: guard: {guarded}"
PY
  [ "$status" -eq 0 ]

  # In quality.sh the invocation must sit at top level under `set -e`, not
  # inside an `if`/`command -v` guard that would let a missing tool pass.
  run python3 - "$QUALITY" <<'PY'
import sys

for line in open(sys.argv[1], encoding="utf-8").read().splitlines():
    if "check_mermaid.py" in line and not line.lstrip().startswith("#"):
        assert line == line.lstrip(), f"conditionally nested invocation: {line!r}"
        break
else:
    sys.exit("quality.sh never runs scripts/check_mermaid.py")
PY
  [ "$status" -eq 0 ]
}

@test "reusable-workflow callers carry no timeout-minutes and the callee does" {
  run python3 - "${WORKFLOWS}/ci.yml" "${WORKFLOWS}/security.yml" <<'PY'
import sys

import yaml

caller = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
callee = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))

callers = {
    name: job
    for name, job in (caller.get("jobs") or {}).items()
    if job.get("uses")
}
assert callers, "ci.yml calls no reusable workflow"
bad = [n for n, j in callers.items() if "timeout-minutes" in j]
assert not bad, f"GitHub rejects timeout-minutes on caller jobs: {bad}"

for name, job in (callee.get("jobs") or {}).items():
    budget = job.get("timeout-minutes")
    assert isinstance(budget, int) and budget > 0, (
        f"security.yml job {name!r} has no job-level timeout-minutes"
    )
PY
  [ "$status" -eq 0 ]
}

assert_ci_gate_documentation() {
  local section
  section="$(ci_secrets_section)" || return
  printf '%s\n' "$section" | grep -Eqi 'repo-owned and unconditional' || return
  local checker
  checker="$(python3 - "$WORKFLOWS/markdown-lint.yml" <<'PYTHON'
import shlex
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as source:
    workflow = yaml.safe_load(source)
steps = [s for job in workflow["jobs"].values() for s in job["steps"]
         if s.get("name") == "Validate Mermaid blocks"]
assert len(steps) == 1, "Validate Mermaid blocks step missing or duplicated"
command = shlex.split(steps[0]["run"])
assert len(command) > 1 and command[0] == "python3", command
print(command[1])
PYTHON
)" || return
  printf '%s\n' "$section" | grep -Fq -- "$checker" || return
  printf '%s\n' "$section" | grep -Eqi 'timeout-minutes.*(caller|reusable)' || return
  printf '%s\n' "$section" | grep -q 'security\.yml'
}

@test "AGENTS.md CI section states the repo-owned, unconditional gate rule" {
  run assert_ci_gate_documentation
  [ "$status" -eq 0 ]
}

@test "CI documentation assertion detects workflow checker path drift" {
  local original_workflows="$WORKFLOWS"
  WORKFLOWS="$BATS_TEST_TMPDIR/workflows"
  mkdir -p "$WORKFLOWS"
  cp "${original_workflows}/markdown-lint.yml" "$WORKFLOWS/markdown-lint.yml"
  ci_secrets_section > "$BATS_TEST_TMPDIR/AGENTS.md"
  AGENTS="$BATS_TEST_TMPDIR/AGENTS.md"

  run assert_ci_gate_documentation
  [ "$status" -eq 0 ]

  # Change the command alone: stale prose must now fail the live assertion.
  python3 - "$WORKFLOWS/markdown-lint.yml" <<'PYTHON'
from pathlib import Path
import shlex
import sys
import yaml
path = Path(sys.argv[1])
workflow = yaml.safe_load(path.read_text())
step, = [s for job in workflow["jobs"].values() for s in job["steps"]
         if s.get("name") == "Validate Mermaid blocks"]
checker = shlex.split(step["run"])[1]
path.write_text(path.read_text().replace(checker, "scripts/renamed_mermaid.py"))
PYTHON
  run assert_ci_gate_documentation
  [ "$status" -ne 0 ]

  # Updating the prose to the new command restores agreement.
  python3 - "$AGENTS" "${original_workflows}/markdown-lint.yml" <<'PYTHON'
from pathlib import Path
import shlex
import sys
import yaml
path = Path(sys.argv[1])
workflow = yaml.safe_load(Path(sys.argv[2]).read_text())
step, = [s for job in workflow["jobs"].values() for s in job["steps"]
         if s.get("name") == "Validate Mermaid blocks"]
checker = shlex.split(step["run"])[1]
path.write_text(path.read_text().replace(checker, "scripts/renamed_mermaid.py"))
PYTHON
  run assert_ci_gate_documentation
  [ "$status" -eq 0 ]
}
