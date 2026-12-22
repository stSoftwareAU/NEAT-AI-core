#!/usr/bin/env bats
# Issue #1069 — this repository's `production` Environment admits only branch
# `Develop`, but that policy governs only jobs that declare it. Every job that
# publishes (cuts a GitHub release, pushes a tag, or signs a build-provenance
# attestation) must run in `production`, and must be reachable only from a
# push to `Develop`, so the branch-only policy fits the trigger and a tag or
# manual run cannot be refused at deploy time.
#
# The sweep covers every workflow, so a new publishing job is held to the same
# rule. Fixture tests prove the check refuses each way a job can go wrong.

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  FIXTURE="${BATS_TEST_TMPDIR}/repo"
  mkdir -p "${FIXTURE}/.github/workflows"
}

# Print one line per violation in <root>/.github/workflows and one
# "bound: <file> <job>" line per publishing job. Exit 0 clean, 1 violations,
# 2 when no publishing job was found at all.
check_production_binding() {
  python3 - "$1" <<'PY'
import pathlib
import re
import sys

import yaml

PUBLISH = re.compile(r"\bgh\s+release\s+(create|upload)\b|\bgit\s+push\b[^\n]*\btags?\b|refs/tags/")
ATTEST = "actions/attest-build-provenance@"

root = pathlib.Path(sys.argv[1])
problems, bound = [], []
for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    triggers = data.get("on", data.get(True))
    if isinstance(triggers, str):
        triggers = {triggers: None}
    elif isinstance(triggers, list):
        triggers = {name: None for name in triggers}
    triggers = triggers or {}
    for name, job in (data.get("jobs") or {}).items():
        steps = job.get("steps") or []
        publishes = any(
            PUBLISH.search(str(s.get("run", ""))) or str(s.get("uses", "")).startswith(ATTEST)
            for s in steps
        )
        if not publishes:
            continue
        where = f"{path.name} {name}"
        env = job.get("environment")
        env_name = env.get("name") if isinstance(env, dict) else env
        if env_name != "production":
            problems.append(f"{where}: publishes but is not bound to the production Environment")
            continue
        other = sorted(set(triggers) - {"push"})
        push = triggers.get("push") or {}
        if other:
            problems.append(f"{where}: production job also runs on {', '.join(other)}")
        if push.get("tags") or push.get("branches") != ["Develop"]:
            problems.append(f"{where}: production job must run only on push to Develop")
        bound.append(f"bound: {where}")

for line in problems + bound:
    print(line)
if not bound and not problems:
    print("no publishing job found")
    sys.exit(2)
sys.exit(1 if problems else 0)
PY
}

write_fixture() {
  # $1 `on:` block body (indented two spaces), $2 job environment line or "".
  cat >"${FIXTURE}/.github/workflows/publish.yml" <<EOF
name: publish
on:
$1
jobs:
  publish:
    runs-on: ubuntu-latest
$2
    steps:
      - run: gh release create "v1.0.0" --target "\${GITHUB_SHA}"
EOF
}

@test "the release and wasm-bundle publishing jobs run in the production Environment" {
  require_python3
  run check_production_binding "$REPO_ROOT"
  echo "$output"
  [ "$status" -eq 0 ]
  [[ "$output" == *"bound: release.yml release"* ]]
  [[ "$output" == *"bound: wasm-bundle.yml publish"* ]]
}

@test "the production check accepts a Develop-push job bound to production" {
  require_python3
  write_fixture "  push:
    branches: [Develop]" "    environment: production"
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the production check accepts the mapping form of the Environment" {
  require_python3
  write_fixture "  push:
    branches: [Develop]" "    environment:
      name: production"
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the production check refuses a publishing job with no Environment" {
  require_python3
  write_fixture "  push:
    branches: [Develop]" ""
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"not bound to the production Environment"* ]]
}

@test "the production check refuses a production job that a tag push starts" {
  require_python3
  write_fixture "  push:
    branches: [Develop]
    tags: ['v*']" "    environment: production"
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"only on push to Develop"* ]]
}

@test "the production check refuses a production job that can also be run by hand" {
  require_python3
  write_fixture "  push:
    branches: [Develop]
  workflow_dispatch:" "    environment: production"
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"also runs on workflow_dispatch"* ]]
}

@test "the production check counts a provenance attestation as publishing" {
  require_python3
  cat >"${FIXTURE}/.github/workflows/sign.yml" <<'EOF'
name: sign
on:
  push:
    branches: [Develop]
jobs:
  sign:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/attest-build-provenance@a2bbfa25375fe432b6a289bc6b6cd05ecd0c4c32
        with:
          subject-path: out.tar.gz
EOF
  run check_production_binding "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"sign.yml sign: publishes but is not bound"* ]]
}
