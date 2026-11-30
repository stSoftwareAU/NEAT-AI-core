#!/usr/bin/env bats
# Tests that the native/WASM compaction parity gate is wired into the publish
# job, CI and quality.sh — Issue #779. They assert on the YAML the runner will
# execute, never on prose.

load helpers

setup() {
  require_python3
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  WF="${REPO_ROOT}/.github/workflows/wasm-bundle.yml"
  CI="${REPO_ROOT}/.github/workflows/ci.yml"
  [ -f "$WF" ]
  [ -f "$CI" ]
  export REPO_ROOT WF CI
}

publish_runs() {
  python3 - "$WF" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
steps = data["jobs"]["publish"]["steps"]
print("\n".join(s.get("run", "") for s in steps))
PY
}

# Fail unless the compaction parity step precedes `gh release create`.
# $1 is the workflow file to check.
check_step_order() {
  python3 - "$1" <<'PY'
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["publish"]["steps"]
runs = [s.get("run", "") for s in steps]
parity = next(
    (i for i, r in enumerate(runs) if "check_wasm_compact_parity.ts" in r), None
)
release = next(i for i, r in enumerate(runs) if "gh release create" in r)
assert parity is not None, "no compaction parity step in the publish job"
assert parity < release, f"parity runs after publish: {parity} > {release}"
PY
}

@test "the publish job checks compaction parity on the wasm32 bundle" {
  run publish_runs
  [ "$status" -eq 0 ]
  [[ "$output" == *"check_wasm_compact_parity.ts compact-parity/wasm32/pkg"* ]]
}

@test "the publish job checks compaction parity on the wasm64 bundle" {
  run publish_runs
  [ "$status" -eq 0 ]
  [[ "$output" == *"check_wasm_compact_parity.ts compact-parity/wasm64/pkg"* ]]
}

@test "compaction parity runs before the Release is created" {
  run check_step_order "$WF"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the step-order check fails when the compaction step is removed" {
  python3 - "$WF" "${BATS_TEST_TMPDIR}/wasm-bundle.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
steps = data["jobs"]["publish"]["steps"]
data["jobs"]["publish"]["steps"] = [
    s for s in steps if "check_wasm_compact_parity.ts" not in s.get("run", "")
]
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
  run check_step_order "${BATS_TEST_TMPDIR}/wasm-bundle.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"no compaction parity step"* ]]
}

@test "CI runs the compaction parity record and comparator tests" {
  run grep -F "tests/wasm_compact_parity_test.ts" "$CI"
  [ "$status" -eq 0 ]
}

@test "quality.sh runs the compaction parity record and comparator tests" {
  run grep -F "tests/wasm_compact_parity_test.ts" "${REPO_ROOT}/quality.sh"
  [ "$status" -eq 0 ]
}
