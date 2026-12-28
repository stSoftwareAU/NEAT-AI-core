#!/usr/bin/env bats
# Tests for the Semgrep GitHub Actions workflow, and for the composite action it
# and the other family repositories run (Issue #1106).
#
# Issue #330 — milestone sub-issue PRs target a shared `milestone/<slug>`
# branch. GitHub branch-filter globs treat `*` as "any chars except /", so a
# filter of ["*"] never matches `milestone/<slug>` and this scan silently
# skips those PRs; the gap only surfaces on the single rollup PR into the
# default branch.
#
# These are "what" tests — they assert on the YAML the runner will execute,
# not on commentary or surrounding prose.
#
# The branch-filter glob model and the step extractor are shared via
# helpers.bash (Issue #477).

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WF="${REPO_ROOT}/.github/workflows/semgrep.yml"
  ACTION="${REPO_ROOT}/.github/actions/semgrep/action.yml"
}

@test "semgrep.yml exists and is valid YAML" {
  [ -f "$WF" ]
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 -c "import yaml; yaml.safe_load(open('$WF'))"
  [ "$status" -eq 0 ]
}

@test "semgrep.yml pull_request filter matches milestone branches" {
  require_python3
  # The existing default branches must still match too.
  run assert_pr_branch_filter_matches "$WF" \
    "milestone/clean-up-23-jul" Develop main
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "semgrep.yml scans its own checkout through the shared action" {
  require_python3
  run python3 - "$WF" <<'PY'
import sys

import yaml

job = yaml.safe_load(open(sys.argv[1]))["jobs"]["semgrep"]
checkout, scan = job["steps"]
assert checkout["uses"].startswith("actions/checkout@"), checkout
assert scan == {"uses": "./.github/actions/semgrep", "with": {"checkout": "false"}}, scan
# A job-level image is pulled with a backoff nobody can tune (PR #393).
assert "container" not in job, job["container"]
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

# --- PR #393: registry-pull resilience -------------------------------------
#
# The job used a job-level `container:`, which the runner pulls during
# "Initialize containers" with a fixed 3 attempts ~3s apart. A Docker Hub
# timeout there failed the job before any step ran and surfaced as a SAST
# failure with no scan performed. The pull now lives in a step whose backoff we
# own. These tests execute that step's real script against a stubbed `docker`.

# Stubs `docker` (fails the first $1 invocations, then succeeds), `pipx` (exits
# with $2, default 0) and `sleep` (returns immediately so backoff does not slow
# the suite), on PATH.
make_stubs() {
  local fail_count="$1"
  local pipx_status="${2:-0}"
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  echo 0 >"${BATS_TEST_TMPDIR}/calls"
  cat >"${BATS_TEST_TMPDIR}/bin/docker" <<STUB
#!/usr/bin/env bash
calls=\$(cat "${BATS_TEST_TMPDIR}/calls")
calls=\$((calls + 1))
echo "\$calls" >"${BATS_TEST_TMPDIR}/calls"
echo "docker \$*" >>"${BATS_TEST_TMPDIR}/args"
if [ "\$calls" -le "${fail_count}" ]; then
  echo 'Error response from daemon: context deadline exceeded' >&2
  exit 1
fi
exit 0
STUB
  cat >"${BATS_TEST_TMPDIR}/bin/pipx" <<STUB
#!/usr/bin/env bash
echo "pipx \$*" >>"${BATS_TEST_TMPDIR}/pipx_args"
exit ${pipx_status}
STUB
  cat >"${BATS_TEST_TMPDIR}/bin/sleep" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/docker" "${BATS_TEST_TMPDIR}/bin/pipx" \
    "${BATS_TEST_TMPDIR}/bin/sleep"
  PATH="${BATS_TEST_TMPDIR}/bin:$PATH"
  export PATH
  # The step records which acquisition path it took via $GITHUB_OUTPUT.
  GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/github_output"
  : >"$GITHUB_OUTPUT"
  export GITHUB_OUTPUT
}

# Sets up the "Obtain semgrep" script at $BATS_TEST_TMPDIR/step.sh and the
# environment the step reads. $1 = docker failures before success, $2 = pipx
# exit status.
setup_obtain_step() {
  extract_step "$ACTION" "Obtain semgrep" "$BATS_TEST_TMPDIR"
  make_stubs "$1" "${2:-0}"
  export SEMGREP_IMAGE="semgrep/semgrep:1.2.3@sha256:$(printf 'a%.0s' {1..64})"
}

@test "pull step retries a failing registry and succeeds once the pull works" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  setup_obtain_step 2 # two registry timeouts, then a good pull

  run bash "${BATS_TEST_TMPDIR}/step.sh"
  [ "$status" -eq 0 ]
  # Three attempts total: the runner's own 3-attempt job-init pull is what
  # failed here, so a single retry would not have been enough.
  [ "$(cat "${BATS_TEST_TMPDIR}/calls")" -eq 3 ]
  # The container is the primary path; no fallback install should have run.
  [ ! -f "${BATS_TEST_TMPDIR}/pipx_args" ]
  grep -q '^mode=docker$' "$GITHUB_OUTPUT"
}

# PR #468 — a Docker Hub outage exhausted all five attempts and the job failed
# without semgrep ever running. The scan now falls back to the PyPI release.

@test "pull step falls back to the pinned PyPI release when the registry stays unreachable" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  setup_obtain_step 99 0 # registry never recovers, PyPI works

  run bash "${BATS_TEST_TMPDIR}/step.sh"
  [ "$status" -eq 0 ]
  [ "$(cat "${BATS_TEST_TMPDIR}/calls")" -eq 5 ]
  # The fallback must pin the same version the digest pins — never floating.
  grep -qx 'pipx install semgrep==1.2.3' "${BATS_TEST_TMPDIR}/pipx_args"
  grep -q '^mode=pypi$' "$GITHUB_OUTPUT"
}

@test "pull step fails loud when neither the registry nor PyPI yields a scanner" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  setup_obtain_step 99 1 # registry never recovers and the PyPI install fails

  run bash "${BATS_TEST_TMPDIR}/step.sh"
  # An unobtainable scanner must never be reported as a clean scan.
  [ "$status" -ne 0 ]
  [[ "$output" == *"no SAST scan ran"* ]]
  ! grep -q '^mode=' "$GITHUB_OUTPUT"
}

# Issue #716 — a bare digest is immutable but untrackable: an updater resolves
# the release tag and rewrites the digest beside it. The PyPI fallback reads its
# version from the same tag, so the two can never differ.
@test "the image is pinned by release tag and digest, in one place" {
  require_python3
  run python3 - "$ACTION" "$WF" <<'PY'
import re
import sys

import yaml

action, workflow = (open(path).read() for path in sys.argv[1:])
steps = yaml.safe_load(action)["runs"]["steps"]
(obtain,) = [s for s in steps if s.get("id") == "obtain"]
image = obtain["env"]["SEMGREP_IMAGE"]
assert re.fullmatch(r"semgrep/semgrep:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", image), image
assert len(re.findall(r"\d+\.\d+\.\d+@sha256", action + workflow)) == 1
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

# run_scan <mode> [NAME=VALUE…] — run the real scan step with `docker` and
# `semgrep` replaced by programs that record what they were asked to do. The
# stand-in container runs its command here, so the inner script is tested too.
run_scan() {
  local mode="$1"
  shift
  extract_step "$ACTION" "Semgrep scan" "$BATS_TEST_TMPDIR"
  mkdir -p "${BATS_TEST_TMPDIR}/bin" "${BATS_TEST_TMPDIR}/home"
  cat >"${BATS_TEST_TMPDIR}/bin/docker" <<'STUB'
#!/usr/bin/env bash
while [ "$1" != "the-image" ]; do echo "docker $1"; shift; done
shift
env -u GITHUB_ACTIONS "$@"
STUB
  cat >"${BATS_TEST_TMPDIR}/bin/semgrep" <<'STUB'
#!/usr/bin/env bash
printf 'semgrep %s\n' "$*"
echo "github=${GITHUB_ACTIONS:-unset}"
exit "${SEMGREP_EXIT:-0}"
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/docker" "${BATS_TEST_TMPDIR}/bin/semgrep"
  run env HOME="${BATS_TEST_TMPDIR}/home" PATH="${BATS_TEST_TMPDIR}/bin:$PATH" \
    GITHUB_ACTIONS=true GITHUB_WORKSPACE=/checkout SEMGREP_IMAGE=the-image \
    SEMGREP_MODE="$mode" CONFIGS=p/default EXCLUDE_RULES="" "$@" \
    bash --noprofile --norc -eo pipefail "${BATS_TEST_TMPDIR}/step.sh"
}

@test "the container and the PyPI release run the same whole-repository scan" {
  require_python3
  for mode in docker pypi; do
    run_scan "$mode" CONFIGS=$'p/default\np/security-audit' EXCLUDE_RULES="one.rule another.rule"
    [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
    [[ "$output" == *"semgrep ci --no-suppress-errors --config=p/default --config=p/security-audit --exclude-rule=one.rule --exclude-rule=another.rule"* ]]
    [[ "$output" == *"github=unset"* ]]
  done
}

@test "the container scans the checkout" {
  require_python3
  run_scan docker
  [[ "$output" == *"docker /checkout:/src"* ]] || { echo "$output" >&2; return 1; }
}

@test "a finding, or a Semgrep that fails, fails the job either way" {
  require_python3
  for mode in docker pypi; do
    run_scan "$mode" SEMGREP_EXIT=2
    [ "$status" -eq 2 ] || { echo "$mode: $status $output" >&2; return 1; }
  done
}

@test "a scan with no rule set fails instead of passing" {
  require_python3
  run_scan docker CONFIGS=" "
  [ "$status" -ne 0 ]
  [[ "$output" == *"no Semgrep rule set given"* ]]
}

# `semgrep ci` refuses `--config` when SEMGREP_APP_TOKEN is set, then exits
# without scanning (NEAT-AI#4403).
@test "neither the workflow nor the action puts SEMGREP_APP_TOKEN in scope" {
  require_python3
  run python3 - "$WF" "$ACTION" <<'PY'
import json
import sys

import yaml

# Parsed, so the comment naming the token does not count.
for path in sys.argv[1:]:
    assert "SEMGREP_APP_TOKEN" not in json.dumps(yaml.safe_load(open(path)), default=str), path
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}
