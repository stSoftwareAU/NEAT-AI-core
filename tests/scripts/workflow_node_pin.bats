#!/usr/bin/env bats
# Issue #1072 (BP-NODE-RUNTIME-markdown-lint-markdownlint-1) — every
# `actions/setup-node` step must select an exact Node release at or above its
# line's advisory patched floor, and the step right after it must assert the
# effective runtime before anything is installed or processed. A floating
# selector such as `lts/*` resolved to 26.15.0 (critical V8 `JSON.parse` flaw,
# fixed in 26.15.1) on run 50790383193.
#
# The check sweeps every workflow and local composite action, so a new
# setup-node step anywhere is held to the same rule. The fixture tests prove the
# check rejects each way a step can go wrong, not just that the tree passes.

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  FIXTURE="${BATS_TEST_TMPDIR}/repo"
  mkdir -p "${FIXTURE}/.github/workflows"
}

# Sweep <root>/.github/{workflows,actions} and print one line per violation.
# Exit 0 clean, 1 violations, 2 when no setup-node step was found at all.
check_node_pins() {
  python3 - "$1" <<'PY'
import pathlib
import re
import sys

import yaml

# Advisory patched floors, per major line (Node security releases of
# 9 December 2026 and the 26.15.1 JSON.parse fix). A line not listed here is
# out of support for this family and is refused.
FLOORS = {26: (26, 15, 1), 24: (24, 24, 0), 22: (22, 24, 0)}
EXACT = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")

root = pathlib.Path(sys.argv[1])
files = sorted((root / ".github" / "workflows").glob("*.y*ml"))
files += sorted((root / ".github" / "actions").glob("*/action.y*ml"))

problems, seen = [], 0
for path in files:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "jobs" in data:
        groups = [(name, job.get("steps") or []) for name, job in data["jobs"].items()]
    else:
        groups = [("action", (data.get("runs") or {}).get("steps") or [])]
    rel = path.relative_to(root)
    for name, steps in groups:
        for i, step in enumerate(steps):
            uses = step.get("uses")
            if not isinstance(uses, str) or not uses.startswith("actions/setup-node@"):
                continue
            seen += 1
            where = f"{rel} {name} step {i + 1}"
            version = str((step.get("with") or {}).get("node-version", ""))
            match = EXACT.match(version)
            if not match:
                problems.append(f"{where}: node-version {version!r} is not an exact release")
                continue
            got = tuple(int(x) for x in match.groups())
            floor = FLOORS.get(got[0])
            if floor is None:
                problems.append(f"{where}: Node {got[0]} is not a supported line")
                continue
            if got < floor:
                problems.append(
                    f"{where}: node-version {version} is below the patched floor "
                    + ".".join(map(str, floor))
                )
                continue
            expected = 'test "$(node --version)" = "v%d.%d.%d"' % got
            nxt = steps[i + 1] if i + 1 < len(steps) else {}
            if expected not in str(nxt.get("run", "")):
                problems.append(
                    f"{where}: the next step must assert the runtime with: {expected}"
                )

for line in problems:
    print(line)
if seen == 0:
    print("no actions/setup-node step found")
    sys.exit(2)
sys.exit(1 if problems else 0)
PY
}

write_fixture() {
  # $1 node-version value, $2 run line of the step after setup-node.
  cat >"${FIXTURE}/.github/workflows/lint.yml" <<EOF
name: lint
on: pull_request
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-node@48b55a011bda9f5d6aeb4c2d9c7362e8dae4041e
        with:
          node-version: "$1"
      - name: Assert the Node runtime
        run: $2
      - run: npm install -g markdownlint-cli2@0.23.2
EOF
}

@test "every setup-node step in this repository pins a patched Node and asserts it" {
  require_python3
  run check_node_pins "$REPO_ROOT"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the Node pin check accepts an exact patched release with its assert" {
  require_python3
  write_fixture "26.15.1" "test \"\$(node --version)\" = \"v26.15.1\""
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the Node pin check refuses a floating selector" {
  require_python3
  write_fixture "lts/*" "test \"\$(node --version)\" = \"v26.15.1\""
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"is not an exact release"* ]]
}

@test "the Node pin check refuses a release below its line's patched floor" {
  require_python3
  write_fixture "26.15.0" "test \"\$(node --version)\" = \"v26.15.0\""
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"below the patched floor 26.15.1"* ]]
}

@test "the Node pin check refuses an unsupported Node line" {
  require_python3
  write_fixture "20.19.0" "test \"\$(node --version)\" = \"v20.19.0\""
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"not a supported line"* ]]
}

@test "the Node pin check refuses a pin with no runtime assert after it" {
  require_python3
  write_fixture "26.15.1" "node --version"
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"must assert the runtime"* ]]
}

@test "the Node pin check refuses an assert for a different version than the pin" {
  require_python3
  write_fixture "26.15.1" "test \"\$(node --version)\" = \"v24.24.0\""
  run check_node_pins "$FIXTURE"
  echo "$output"
  [ "$status" -eq 1 ]
}

@test "the runtime assert fails the step when the effective Node differs" {
  # Behavioural: run the exact assert line under GitHub's default bash -e with
  # a stub `node` reporting the vulnerable release.
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  printf '#!/usr/bin/env bash\necho v26.15.0\n' >"${BATS_TEST_TMPDIR}/bin/node"
  chmod +x "${BATS_TEST_TMPDIR}/bin/node"
  run env PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" bash -e -c 'test "$(node --version)" = "v26.15.1"'
  [ "$status" -ne 0 ]
}
