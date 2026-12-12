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

# Fail unless the publish job in the workflow file $1 runs the score-verified
# parity check on the $2 bundle (wasm32 or wasm64). The one definition of the
# per-arch check: the positive tests read the real workflow, the negative tests
# a synthetic copy.
check_arch_checked() {
  ARCH="$2" python3 - "$1" <<'PY'
import os
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["publish"]["steps"]
text = "\n".join(s.get("run", "") for s in steps)
want = "check_wasm_score_verified_parity.ts score-parity/%s/pkg" % os.environ["ARCH"]
assert any(want in line for line in text.splitlines()), f"no parity check for {want}"
PY
}

# Write to $3 a copy of workflow $1 whose parity step has every line containing
# $2 removed. Fails if no line was removed, so a caller cannot pass vacuously.
drop_parity_line() {
  DROP="$2" python3 - "$1" "$3" <<'PY'
import os
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
drop = os.environ["DROP"]
removed = 0
for s in data["jobs"]["publish"]["steps"]:
    run = s.get("run", "")
    if "check_wasm_score_verified_parity.ts" in run:
        kept = [l for l in run.splitlines() if drop not in l]
        removed += len(run.splitlines()) - len(kept)
        s["run"] = "\n".join(kept) + "\n"
assert removed == 1, f"expected to remove exactly one line, removed {removed}"
yaml.safe_dump(data, open(sys.argv[2], "w"))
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
  run check_arch_checked "$WF" wasm32
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the publish job checks score-verified parity on the wasm64 bundle" {
  run check_arch_checked "$WF" wasm64
  echo "$output"
  [ "$status" -eq 0 ]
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

@test "the wasm64 check fails when only the wasm64 parity line is removed" {
  drop_parity_line "$WF" "score-parity/wasm64/pkg" "${BATS_TEST_TMPDIR}/no64.yml"
  run check_arch_checked "${BATS_TEST_TMPDIR}/no64.yml" wasm32
  echo "$output"
  [ "$status" -eq 0 ]
  run check_arch_checked "${BATS_TEST_TMPDIR}/no64.yml" wasm64
  [ "$status" -ne 0 ]
  [[ "$output" == *"no parity check for check_wasm_score_verified_parity.ts score-parity/wasm64/pkg"* ]]
}

@test "the wasm32 check fails when only the wasm32 parity line is removed" {
  drop_parity_line "$WF" "score-parity/wasm32/pkg" "${BATS_TEST_TMPDIR}/no32.yml"
  run check_arch_checked "${BATS_TEST_TMPDIR}/no32.yml" wasm64
  echo "$output"
  [ "$status" -eq 0 ]
  run check_arch_checked "${BATS_TEST_TMPDIR}/no32.yml" wasm32
  [ "$status" -ne 0 ]
  [[ "$output" == *"no parity check for check_wasm_score_verified_parity.ts score-parity/wasm32/pkg"* ]]
}

@test "the step-order check fails when the score-verified step runs after publish" {
  python3 - "$WF" "${BATS_TEST_TMPDIR}/late.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
steps = data["jobs"]["publish"]["steps"]


def idx(needle):
    return next(i for i, s in enumerate(steps) if needle in s.get("run", ""))


parity, release = idx("check_wasm_score_verified_parity.ts"), idx("gh release create")
assert parity < release, "fixture precondition: parity starts before publish"
step = steps.pop(parity)
steps.insert(release, step)  # release shifted down by one; step now follows it
assert idx("check_wasm_score_verified_parity.ts") > idx("gh release create"), "move did not happen"
yaml.safe_dump(data, open(sys.argv[2], "w"), sort_keys=False)
PY
  run check_step_order "${BATS_TEST_TMPDIR}/late.yml"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"parity runs after publish"* ]]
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
