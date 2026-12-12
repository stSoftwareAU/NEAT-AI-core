#!/usr/bin/env bats
# Tests that the native/WASM score-verified pruning parity gate is wired into
# the publish job and CI — Issue #895. They assert on the YAML the runner will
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

# Fail unless the score-verified parity step precedes `gh release create`.
# $1 is the workflow file to check.
check_step_order() {
  python3 - "$1" <<'PY'
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["publish"]["steps"]
runs = [s.get("run", "") for s in steps]
parity = next(
    (i for i, r in enumerate(runs) if "check_wasm_score_verified_parity.ts" in r),
    None,
)
release = next(i for i, r in enumerate(runs) if "gh release create" in r)
assert parity is not None, "no score-verified parity step in the publish job"
assert parity < release, f"parity runs after publish: {parity} > {release}"
PY
}

@test "the publish job checks score-verified parity on the wasm32 bundle" {
  run publish_runs
  [ "$status" -eq 0 ]
  [[ "$output" == *"check_wasm_score_verified_parity.ts score-parity/wasm32/pkg"* ]]
}

@test "the publish job checks score-verified parity on the wasm64 bundle" {
  run publish_runs
  [ "$status" -eq 0 ]
  [[ "$output" == *"check_wasm_score_verified_parity.ts score-parity/wasm64/pkg"* ]]
}

@test "score-verified parity runs before the Release is created" {
  run check_step_order "$WF"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the step-order check fails when the score-verified step is removed" {
  python3 - "$WF" "${BATS_TEST_TMPDIR}/wasm-bundle.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
steps = data["jobs"]["publish"]["steps"]
data["jobs"]["publish"]["steps"] = [
    s for s in steps if "check_wasm_score_verified_parity.ts" not in s.get("run", "")
]
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
  run check_step_order "${BATS_TEST_TMPDIR}/wasm-bundle.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"no score-verified parity step"* ]]
}

# The command CI must run. One definition, read by the sweep over the real file
# and by the negative case below.
SCORE_TEST_CMD="deno test --allow-read tests/wasm_score_verified_parity_test.ts"

# Fail unless some step of some job in the workflow file $1 has a `run` value
# containing $SCORE_TEST_CMD. A commented-out step is not loaded by
# yaml.safe_load, so it cannot satisfy this.
ci_runs_score_test() {
  CMD="$SCORE_TEST_CMD" python3 - "$1" <<'PY'
import os
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
runs = [
    s.get("run", "")
    for job in data["jobs"].values()
    for s in job.get("steps", [])
]
assert any(os.environ["CMD"] in r for r in runs), "no step runs the score-verified test"
PY
}

@test "CI runs the score-verified parity record and comparator tests" {
  run ci_runs_score_test "$CI"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the CI check fails when the score-verified step is commented out" {
  sed 's/^\( *\)\(run: .*wasm_score_verified_parity_test.*\)$/\1# \2/' "$CI" \
    >"${BATS_TEST_TMPDIR}/ci.yml"
  grep -qF "# run: ${SCORE_TEST_CMD}" "${BATS_TEST_TMPDIR}/ci.yml"
  run ci_runs_score_test "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
}

# Fail unless a non-comment line of the shell script $1 runs $SCORE_TEST_CMD.
script_runs_score_test() {
  grep -v '^[[:space:]]*#' "$1" | grep -qF -- "$SCORE_TEST_CMD"
}

@test "quality.sh runs the score-verified parity record and comparator tests" {
  run script_runs_score_test "${REPO_ROOT}/quality.sh"
  [ "$status" -eq 0 ]
}

@test "the quality.sh check fails when the score-verified command is commented out" {
  sed 's/^\(.*wasm_score_verified_parity_test.*\)$/# \1/' "${REPO_ROOT}/quality.sh" \
    >"${BATS_TEST_TMPDIR}/quality.sh"
  grep -qF "# ${SCORE_TEST_CMD}" "${BATS_TEST_TMPDIR}/quality.sh"
  run script_runs_score_test "${BATS_TEST_TMPDIR}/quality.sh"
  [ "$status" -ne 0 ]
}
