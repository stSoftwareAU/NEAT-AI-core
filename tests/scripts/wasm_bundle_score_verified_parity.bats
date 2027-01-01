#!/usr/bin/env bats
# Tests that the native/WASM score-verified pruning parity gate qualifies the
# change BEFORE merge — Issue #895. The replay against the real wasm32 and
# wasm64 bundles runs in a ci.yml job on the pull request, and the post-merge
# publish job no longer first-executes it. The job is listed as a required check
# in .github/rulesets/develop.json. They assert on the YAML the runner will
# execute, never on prose.

load helpers

setup() {
  require_python3
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  WF="${REPO_ROOT}/.github/workflows/wasm-bundle.yml"
  CI="${REPO_ROOT}/.github/workflows/ci.yml"
  [ -f "$WF" ]
  [ -f "$CI" ]
  RULESET="${REPO_ROOT}/.github/rulesets/develop.json"
  [ -f "$RULESET" ]
  # The one name of the pre-merge qualification job, read by every check below.
  JOB="wasm-score-verified-parity"
  export REPO_ROOT WF CI JOB
}

# Fail unless the $JOB job in the workflow file $1 runs the score-verified
# parity check on the $2 bundle (wasm32 or wasm64). The one definition of the
# per-arch check: the positive tests read the real workflow, the negative tests
# a synthetic copy.
check_arch_checked() {
  ARCH="$2" python3 - "$1" <<'PY'
import os
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"][os.environ["JOB"]]["steps"]
text = "\n".join(s.get("run", "") for s in steps)
want = 'check_wasm_score_verified_parity.ts "$parity/%s/pkg"' % os.environ["ARCH"]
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
for s in data["jobs"][os.environ["JOB"]]["steps"]:
    run = s.get("run", "")
    if "check_wasm_score_verified_parity.ts" in run:
        kept = [l for l in run.splitlines() if drop not in l]
        removed += len(run.splitlines()) - len(kept)
        s["run"] = "\n".join(kept) + "\n"
assert removed == 1, f"expected to remove exactly one line, removed {removed}"
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
}

# Fail unless, in the $JOB job of workflow $1, the replay follows a wasm32 build
# and a wasm64 build of the bundle it replays (a replay against nothing, or
# against a stale tarball, qualifies nothing).
check_step_order() {
  python3 - "$1" <<'PY'
import os
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"][os.environ["JOB"]]["steps"]
runs = [s.get("run", "") for s in steps]
parity = next(
    (i for i, r in enumerate(runs) if "check_wasm_score_verified_parity.ts" in r),
    None,
)
assert parity is not None, "no score-verified parity step in the qualification job"
for arch in ("wasm32", "wasm64"):
    build = next(
        (i for i, r in enumerate(runs) if "build-wasm-bundle.sh" in r and f"--arch {arch}" in r),
        None,
    )
    assert build is not None, f"no {arch} bundle build in the qualification job"
    assert build < parity, f"parity runs before the {arch} build: {parity} < {build}"
PY
}

# Fail unless ci.yml runs on pull requests and the $JOB job of workflow $1 is
# not gated on a push.
check_runs_on_pull_request() {
  python3 - "$1" <<'PY'
import os
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
assert "pull_request" in data[True], "ci.yml does not run on pull_request"
cond = str(data["jobs"][os.environ["JOB"]].get("if", ""))
assert "push" not in cond, f"the qualification job is gated on a push: {cond}"
assert "pull_request" in cond, f"the qualification job is not a pull-request job: {cond}"
PY
}

# Fail unless workflow $1's publish job carries no score-verified replay.
publish_has_no_replay() {
  python3 - "$1" <<'PY'
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["publish"]["steps"]
assert not any(
    "check_wasm_score_verified_parity.ts" in s.get("run", "") for s in steps
), "the publish job still first-executes the score-verified replay"
PY
}

@test "pull-request CI checks score-verified parity on the wasm32 bundle" {
  run check_arch_checked "$CI" wasm32
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "pull-request CI checks score-verified parity on the wasm64 bundle" {
  run check_arch_checked "$CI" wasm64
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the qualification job runs on pull requests, not only after a push" {
  run check_runs_on_pull_request "$CI"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the Develop ruleset requires the qualification job (Issue #1138)" {
  run assert_required_on_develop "$CI" "$JOB" "$RULESET"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the required-check assertion fails when the ruleset omits the qualification job" {
  python3 - "$RULESET" "${BATS_TEST_TMPDIR}/develop.json" <<'PY'
import json
import sys

drop = "native/WASM score-verified parity (wasm32 + wasm64 bundles)"
ruleset = json.load(open(sys.argv[1]))
removed = 0
for rule in ruleset["rules"]:
    if rule["type"] == "required_status_checks":
        checks = rule["parameters"]["required_status_checks"]
        kept = [c for c in checks if c["context"] != drop]
        removed += len(checks) - len(kept)
        rule["parameters"]["required_status_checks"] = kept
assert removed == 1, f"expected to remove exactly one entry, removed {removed}"
json.dump(ruleset, open(sys.argv[2], "w"))
PY
  run assert_required_on_develop "$CI" "$JOB" "${BATS_TEST_TMPDIR}/develop.json"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"is not a required check"* ]]
  run assert_required_on_develop "$CI" downstream-consumers "${BATS_TEST_TMPDIR}/develop.json"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the publish job does not first-execute the score-verified replay" {
  run publish_has_no_replay "$WF"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the no-replay check fails when the publish job carries the replay" {
  python3 - "$WF" "${BATS_TEST_TMPDIR}/wasm-bundle.yml" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
data["jobs"]["publish"]["steps"].append(
    {"name": "x", "run": "deno run scripts/check_wasm_score_verified_parity.ts p"}
)
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
  run publish_has_no_replay "${BATS_TEST_TMPDIR}/wasm-bundle.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"still first-executes"* ]]
}

@test "the replay runs after both bundles are built" {
  run check_step_order "$CI"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the step-order check fails when the replay step is removed" {
  python3 - "$CI" "${BATS_TEST_TMPDIR}/ci.yml" <<'PY'
import os
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
job = data["jobs"][os.environ["JOB"]]
job["steps"] = [
    s for s in job["steps"] if "check_wasm_score_verified_parity.ts" not in s.get("run", "")
]
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
  run check_step_order "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"no score-verified parity step"* ]]
}

@test "the step-order check fails when the wasm64 build is removed" {
  python3 - "$CI" "${BATS_TEST_TMPDIR}/ci.yml" <<'PY'
import os
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
job = data["jobs"][os.environ["JOB"]]
for s in job["steps"]:
    run = s.get("run", "")
    if "build-wasm-bundle.sh" in run:
        s["run"] = run.replace("--arch wasm64", "--arch wasm32")
yaml.safe_dump(data, open(sys.argv[2], "w"))
PY
  run check_step_order "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"no wasm64 bundle build"* ]]
}

@test "the wasm64 check fails when only the wasm64 parity line is removed" {
  drop_parity_line "$CI" 'parity/wasm64/pkg' "${BATS_TEST_TMPDIR}/no64.yml"
  run check_arch_checked "${BATS_TEST_TMPDIR}/no64.yml" wasm32
  echo "$output"
  [ "$status" -eq 0 ]
  run check_arch_checked "${BATS_TEST_TMPDIR}/no64.yml" wasm64
  [ "$status" -ne 0 ]
  [[ "$output" == *"no parity check for"* ]]
}

@test "the wasm32 check fails when only the wasm32 parity line is removed" {
  drop_parity_line "$CI" 'parity/wasm32/pkg' "${BATS_TEST_TMPDIR}/no32.yml"
  run check_arch_checked "${BATS_TEST_TMPDIR}/no32.yml" wasm64
  echo "$output"
  [ "$status" -eq 0 ]
  run check_arch_checked "${BATS_TEST_TMPDIR}/no32.yml" wasm32
  [ "$status" -ne 0 ]
  [[ "$output" == *"no parity check for"* ]]
}

# The qualification job installs the bundle toolchain itself; its pins must be
# the publish job's pins, or the bundle PR CI qualifies is not the one published.
@test "the qualification job pins the same wasm-pack and wasm-bindgen as publish" {
  python3 - "$WF" "$CI" <<'PY'
import os
import sys

import yaml


def pins(path, job):
    steps = yaml.safe_load(open(path))["jobs"][job]["steps"]
    found = {}
    for s in steps:
        for k, v in (s.get("env") or {}).items():
            if k.startswith(("WASM_PACK_", "WASM_BINDGEN_")):
                found[k] = v
    return found


publish = pins(sys.argv[1], "publish")
qual = pins(sys.argv[2], os.environ["JOB"])
assert set(publish) == {
    "WASM_PACK_VERSION",
    "WASM_PACK_SHA256",
    "WASM_BINDGEN_VERSION",
    "WASM_BINDGEN_SHA256",
}, f"unexpected publish pins: {publish}"
assert qual == publish, f"pins drifted: publish={publish} qualification={qual}"
PY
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
