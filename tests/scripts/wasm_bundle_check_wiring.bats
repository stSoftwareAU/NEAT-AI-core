#!/usr/bin/env bats
# Issue #1090 — the Deno-free bundle checker (wasm-bundle-check/) is wired into
# the publish job, pull-request CI and quality.sh, beside the Deno checks. The
# tests read the YAML the runner will execute, never prose.

load helpers

setup() {
  require_python3
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  WF="${REPO_ROOT}/.github/workflows/wasm-bundle.yml"
  CI="${REPO_ROOT}/.github/workflows/ci.yml"
  QUALITY="${REPO_ROOT}/quality.sh"
  [ -f "$WF" ]
  [ -f "$CI" ]
  [ -f "$QUALITY" ]
  PR_JOB="wasm-score-verified-parity"

  # A whole command line that runs the checker. The captures are its two package
  # directories. Anchored at both ends, so `echo cargo …` or `… || true` fail.
  export RUN_RE='^\s*cargo(?:\s+\+\S+)?\s+run\s+--locked\s+--manifest-path\s+wasm-bundle-check/Cargo\.toml\s+--\s+(\S+)\s+(\S+)\s*$'
  # A whole command line that formats, lints or tests the crate. The capture is
  # the subcommand. Read by the workflow check and the quality.sh check.
  export CRATE_RE='^\s*cargo(?:\s+\+\S+)?\s+(fmt(?=[^\n|;]*--check)|clippy(?=[^\n|;]*--locked)(?=[^\n|;]*-D warnings)|test(?=[^\n|;]*--locked))\b[^\n|;&]*--manifest-path\s+wasm-bundle-check/Cargo\.toml[^\n|;&]*$'
  export REPO_ROOT WF CI QUALITY PR_JOB
}

# Python shared by the checks: load job $2 of workflow $1, and read each run:
# body with its backslash continuations joined.
workflow_py() {
  cat <<'PY'
import os
import re
import sys

import yaml


def joined(text):
    return re.sub(r"\\\n\s*", " ", text)


job = yaml.safe_load(open(sys.argv[1]))["jobs"][sys.argv[2]]
steps = job["steps"]
runs = [joined(str(s.get("run", ""))) for s in steps]
PY
}

# Fail unless job $2 of workflow $1 runs the checker on the wasm32 and wasm64
# packages, unconditionally, after both builds and before any Release.
check_checker_runs() {
  {
    workflow_py
    cat <<'PY'
pattern = re.compile(os.environ["RUN_RE"], re.M)
found = [(i, m) for i, r in enumerate(runs) for m in pattern.finditer(r)]
assert found, "no step runs the bundle checker on two packages"
for _, command in found:
    assert re.match(r"cargo\s+\+stable\s", command.group(0).strip()), (
        "the checker does not run on +stable"
    )
index, match = found[0]
for arg, arch in zip(match.groups(), ("wasm32", "wasm64")):
    assert arg.strip('"').endswith(f"/{arch}/pkg"), f"expected the {arch} package, got {arg}"
for key in ("if", "continue-on-error"):
    assert key not in steps[index], f"the checker step sets {key}"
assert "continue-on-error" not in job, "the job sets continue-on-error"
for arch in ("wasm32", "wasm64"):
    build = next(
        (i for i, r in enumerate(runs) if "build-wasm-bundle.sh" in r and f"--arch {arch}" in r),
        None,
    )
    assert build is not None and build < index, f"the checker does not follow the {arch} build"
release = next((i for i, r in enumerate(runs) if "gh release create" in r), None)
if sys.argv[2] == "publish":
    assert release is not None, "no Release step in the publish job"
    assert index < release, "the checker runs after the Release is created"
PY
  } | python3 - "$1" "$2"
}

# Fail unless the publish job of workflow $1 still runs the Deno checks.
check_deno_checks_remain() {
  {
    workflow_py
    cat <<'PY'
lines = [" ".join(line.split()) for r in runs for line in r.splitlines()]
wanted = ["check_wasm_arch_parity.ts parity/wasm32/pkg parity/wasm64/pkg"]
for name, directory in (("prune", "prune-parity"), ("compact", "compact-parity")):
    for arch in ("wasm32", "wasm64"):
        wanted.append(f"check_wasm_{name}_parity.ts {directory}/{arch}/pkg")
for want in wanted:
    assert any(l.startswith("deno run ") and l.endswith(want) for l in lines), (
        f"the publish job no longer runs {want}"
    )
PY
  } | python3 - "$1" publish
}

# Fail unless the pull-request job of workflow $1 formats, lints and tests the
# crate before it runs the checker.
check_crate_tested() {
  {
    workflow_py
    cat <<'PY'
pattern = re.compile(os.environ["CRATE_RE"], re.M)
runner = re.compile(os.environ["RUN_RE"], re.M)
first_run = next((i for i, r in enumerate(runs) if runner.search(r)), len(runs))
done = set()
unstable = set()
redirected = set()
for step, r in zip(steps[:first_run], runs):
    if "if" in step or "continue-on-error" in step:
        continue
    for m in pattern.finditer(r):
        done.add(m.group(1))
        if not re.match(r"cargo\s+\+stable\s", m.group(0).strip()):
            unstable.add(m.group(1))
        if m.group(1) in ("clippy", "test") and re.search(r"[<>]", m.group(0)):
            redirected.add(m.group(1))
missing = {"fmt", "clippy", "test"} - done
assert not missing, f"the pull-request job does not run cargo {sorted(missing)} on the crate"
assert not unstable, f"the crate check does not run on +stable: cargo {sorted(unstable)}"
assert not redirected, "; ".join(
    f"cargo {sub} has a redirect, which the pre-push gate refuses" for sub in sorted(redirected)
)
PY
  } | python3 - "$1" "$PR_JOB"
}

# Fail unless the shell script $1 formats, lints and tests the crate.
check_script_tests_crate() {
  python3 - "$1" <<'PY'
import os
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read().replace("</dev/null", "")
pattern = re.compile(os.environ["CRATE_RE"], re.M)
missing = {"fmt", "clippy", "test"} - {m.group(1) for m in pattern.finditer(text)}
assert not missing, f"the script does not run cargo {sorted(missing)} on the crate"
PY
}

# Write to $4 a copy of workflow $1 with the checker step of job $2 changed by
# mutation $3. Fails if there is no such step, so no caller passes vacuously.
mutate_checker() {
  MUTATION="$3" python3 - "$1" "$2" "$4" <<'PY'
import os
import re
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
job = data["jobs"][sys.argv[2]]
steps = job["steps"]
(index,) = [
    i
    for i, s in enumerate(steps)
    if "wasm-bundle-check/Cargo.toml --" in str(s.get("run", "")) and " run " in s["run"]
]
step = steps[index]
mutation = os.environ["MUTATION"]
if mutation == "remove":
    del steps[index]
elif mutation == "drop-wasm64":
    step["run"], count = re.subn(r'[ \t]"?[^\s"]*/wasm64/pkg"?', "", step["run"])
    assert count == 1, f"expected to drop one argument, dropped {count}"
elif mutation == "drop-stable":
    step["run"], count = re.subn(r"cargo \+stable run", "cargo run", step["run"])
    assert count == 1, f"expected to drop +stable once, dropped {count}"
elif mutation == "move-last":
    steps.append(steps.pop(index))
elif mutation == "move-first":
    steps.insert(0, steps.pop(index))
elif mutation in ("if", "continue-on-error"):
    step[mutation] = True
else:
    sys.exit(f"unknown mutation {mutation}")
yaml.safe_dump(data, open(sys.argv[3], "w"))
PY
}

# assert_checker_refused <workflow> <job> <mutation> <message>
assert_checker_refused() {
  local copy="${BATS_TEST_TMPDIR}/mutated.yml"
  mutate_checker "$1" "$2" "$3" "$copy"
  run check_checker_runs "$copy" "$2"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"$4"* ]]
}

@test "the publish job runs the checker on both bundles before the Release" {
  run check_checker_runs "$WF" publish
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "pull-request CI runs the checker on both bundles" {
  run check_checker_runs "$CI" "$PR_JOB"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the checker check fails when the step is removed" {
  assert_checker_refused "$WF" publish remove "no step runs the bundle checker"
  assert_checker_refused "$CI" "$PR_JOB" remove "no step runs the bundle checker"
}

@test "the checker check fails when the wasm64 package is dropped" {
  assert_checker_refused "$WF" publish drop-wasm64 "no step runs the bundle checker"
  assert_checker_refused "$CI" "$PR_JOB" drop-wasm64 "no step runs the bundle checker"
}

@test "the checker check fails when the step moves after the Release" {
  assert_checker_refused "$WF" publish move-last "after the Release"
}

@test "the checker check fails when the step moves before the builds" {
  assert_checker_refused "$CI" "$PR_JOB" move-first "does not follow the wasm32 build"
}

@test "the checker check fails when the step is conditional or may fail" {
  assert_checker_refused "$WF" publish continue-on-error "sets continue-on-error"
  assert_checker_refused "$WF" publish if "sets if"
  assert_checker_refused "$CI" "$PR_JOB" continue-on-error "sets continue-on-error"
  assert_checker_refused "$CI" "$PR_JOB" if "sets if"
}

@test "the checker check fails when the checker does not run on +stable" {
  assert_checker_refused "$WF" publish drop-stable "does not run on +stable"
  assert_checker_refused "$CI" "$PR_JOB" drop-stable "does not run on +stable"
}

# The decision on Issue #1090: both sets of checks run until the bundle retires.
@test "the publish job still runs the Deno checks" {
  run check_deno_checks_remain "$WF"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the Deno check fails when a Deno line is removed" {
  sed '/check_wasm_prune_parity.ts prune-parity\/wasm64\/pkg/d' "$WF" \
    >"${BATS_TEST_TMPDIR}/wasm-bundle.yml"
  run check_deno_checks_remain "${BATS_TEST_TMPDIR}/wasm-bundle.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"no longer runs check_wasm_prune_parity.ts prune-parity/wasm64/pkg"* ]]
}

@test "pull-request CI formats, lints and tests the checker crate" {
  run check_crate_tested "$CI"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the CI crate check fails when the test command is removed" {
  sed '/cargo +stable test .*wasm-bundle-check/d' "$CI" >"${BATS_TEST_TMPDIR}/ci.yml"
  run check_crate_tested "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"does not run cargo ['test']"* ]]
}

@test "the CI crate check fails when the crate commands drop +stable" {
  sed -e 's/cargo +stable fmt /cargo fmt /' \
    -e 's/cargo +stable clippy /cargo clippy /' \
    -e 's/cargo +stable test /cargo test /' "$CI" >"${BATS_TEST_TMPDIR}/ci.yml"
  run cmp -s "$CI" "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  run check_crate_tested "${BATS_TEST_TMPDIR}/ci.yml"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"does not run on +stable"* ]]
}

@test "the CI crate check fails when the test command has a redirect" {
  sed 's/^\( *cargo +stable test --locked --manifest-path wasm-bundle-check\/Cargo\.toml\)$/\1 > \/dev\/null/' \
    "$CI" >"${BATS_TEST_TMPDIR}/ci.yml"
  run cmp -s "$CI" "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  run check_crate_tested "${BATS_TEST_TMPDIR}/ci.yml"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"cargo test has a redirect, which the pre-push gate refuses"* ]]
}

@test "the CI crate check fails when the clippy command has a redirect on its continuation line" {
  sed 's/^\( *--all-targets -- -D warnings\)$/\1 > \/dev\/null/' "$CI" \
    >"${BATS_TEST_TMPDIR}/ci.yml"
  run cmp -s "$CI" "${BATS_TEST_TMPDIR}/ci.yml"
  [ "$status" -ne 0 ]
  run check_crate_tested "${BATS_TEST_TMPDIR}/ci.yml"
  echo "$output"
  [ "$status" -ne 0 ]
  [[ "$output" == *"cargo clippy has a redirect, which the pre-push gate refuses"* ]]
}

@test "quality.sh formats, lints and tests the checker crate" {
  run check_script_tests_crate "$QUALITY"
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "the quality.sh check fails when the test command is commented out" {
  sed 's/^\(cargo test .*wasm-bundle-check.*\)$/# \1/' "$QUALITY" \
    >"${BATS_TEST_TMPDIR}/quality.sh"
  run check_script_tests_crate "${BATS_TEST_TMPDIR}/quality.sh"
  [ "$status" -ne 0 ]
  [[ "$output" == *"does not run cargo ['test']"* ]]
}
