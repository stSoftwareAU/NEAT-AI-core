#!/usr/bin/env bats
# Tests for the Semgrep GitHub Actions workflow.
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

@test "semgrep.yml runs the semgrep scan on pull requests" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
data = yaml.safe_load(open("$WF"))
job = data["jobs"]["semgrep"]
runs = [s.get("run", "") for s in job["steps"]]
assert any("semgrep" in r for r in runs), runs
PY
  [ "$status" -eq 0 ]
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
  extract_step "$WF" "Obtain semgrep" "$BATS_TEST_TMPDIR"
  make_stubs "$1" "${2:-0}"
  export SEMGREP_IMAGE="semgrep/semgrep@sha256:$(printf 'a%.0s' {1..64})"
  export SEMGREP_VERSION="1.170.1"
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
  grep -q 'semgrep==1.170.1' "${BATS_TEST_TMPDIR}/pipx_args"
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

@test "the PyPI fallback version tracks the digest-pinned image version" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
env = yaml.safe_load(open("$WF")).get("env") or {}
version = str(env.get("SEMGREP_VERSION", ""))
assert re.fullmatch(r"\d+\.\d+\.\d+", version), version
# The image pin carries the version in a comment; both must name the same one.
text = open("$WF").read()
assert f"semgrep/semgrep:{version}" in text, (
    f"SEMGREP_VERSION {version} does not match the digest pin's version comment"
)
PY
  [ "$status" -eq 0 ]
}

# Issue #716 — a bare `@sha256:` digest is immutable but untrackable:
# Renovate/Dependabot resolve version bumps from the release tag and rewrite the
# digest beside it, so a pin with no tag freezes forever. The tag must sit in the
# ref itself (not just a comment), and it must equal SEMGREP_VERSION so the
# fallback and the container scan the same release.
@test "SEMGREP_IMAGE pin carries its release tag beside the digest" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
env = yaml.safe_load(open("$WF")).get("env") or {}
image = env.get("SEMGREP_IMAGE", "")
version = str(env.get("SEMGREP_VERSION", ""))
m = re.fullmatch(r"([A-Za-z0-9_.\-/]+):([^@]+)@sha256:([0-9a-f]{64})", image)
assert m, (
    f"SEMGREP_IMAGE must be <image>:<tag>@sha256:<digest> so an updater can "
    f"resolve a bump against it, got {image!r}"
)
assert m.group(2) == version, (
    f"SEMGREP_IMAGE tag {m.group(2)!r} does not match SEMGREP_VERSION {version!r}"
)
PY
  [ "$status" -eq 0 ]
}

@test "semgrep.yml has no job-level container, so the pull backoff is ours" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import yaml
job = yaml.safe_load(open("$WF"))["jobs"]["semgrep"]
assert not job.get("container"), (
    "a job-level container: is pulled at job init with a fixed ~3s x3 backoff "
    "that cannot be tuned; PR #393 moved the pull into a step for that reason"
)
PY
  [ "$status" -eq 0 ]
}

@test "the scan runs semgrep inside the digest-pinned image" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
data = yaml.safe_load(open("$WF"))
image = (data.get("env") or {}).get("SEMGREP_IMAGE", "")
assert re.fullmatch(r"[A-Za-z0-9_.\-/:]+@sha256:[0-9a-f]{64}", image), image

steps = data["jobs"]["semgrep"]["steps"]
scan = [s for s in steps if s.get("name") == "Semgrep scan"]
assert scan, [s.get("name") for s in steps]
run = scan[0]["run"]
assert "semgrep ci --config p/default" in run, run
assert "\$SEMGREP_IMAGE" in run, "scan must use the pinned ref, not a tag"
PY
  [ "$status" -eq 0 ]
}

# `semgrep ci` exits 0 by default when Semgrep itself fails (NEAT-AI#4425).
@test "every semgrep ci call fails the job when semgrep itself fails" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import re, yaml
data = yaml.safe_load(open("$WF"))
# Shell comments are dropped, so prose naming the command does not count.
lines = [
    line
    for job in data["jobs"].values()
    for step in job.get("steps", [])
    for line in step.get("run", "").splitlines()
    if not line.lstrip().startswith("#")
]
calls = [line for line in lines if re.search(r"semgrep ci\b", line)]
assert len(calls) == 2, calls
for call in calls:
    assert "--no-suppress-errors" in call, call
PY
  [ "$status" -eq 0 ]
}

# `semgrep ci` refuses `--config` when SEMGREP_APP_TOKEN is set, then exits
# without scanning (NEAT-AI#4403).
@test "semgrep.yml never puts SEMGREP_APP_TOKEN in scope" {
  if ! command -v python3 &>/dev/null; then
    skip "python3 required for YAML parsing"
  fi
  run python3 - <<PY
import json, yaml
# Parsed, so the comment naming the token does not count.
data = yaml.safe_load(open("$WF"))
assert "SEMGREP_APP_TOKEN" not in json.dumps(data, default=str)
PY
  [ "$status" -eq 0 ]
}
