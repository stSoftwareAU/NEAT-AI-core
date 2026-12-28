#!/usr/bin/env bats
# Issue #1104: the weekly workflow that runs the three ownership checks and the
# script-copy check against the real family. Each step's script is extracted
# from the workflow and executed under the shell GitHub would use.

load helpers

CHECKS=(backprop-ownership cancel-log-ownership incumbent-scorer-ownership family-script-copies)

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WORKFLOW="${REPO_ROOT}/.github/workflows/family-dry.yml"
  WORK="${BATS_TEST_TMPDIR}/step"
  export RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner"
  mkdir -p "$WORK" "$RUNNER_TEMP" "${BATS_TEST_TMPDIR}/bin"
}

# Run the step whose name contains $1 from the directory $2.
run_step() {
  extract_step "$WORKFLOW" "$1" "$WORK"
  local -a argv
  read -r -a argv <"${WORK}/shell.cmd"
  (cd "$2" && PATH="${BATS_TEST_TMPDIR}/bin:$PATH" "${argv[@]}" "${WORK}/step.sh")
}

# A `git` that records its clones; it fails when cloning the repository $1.
stub_git() {
  cat >"${BATS_TEST_TMPDIR}/bin/git" <<STUB
#!/usr/bin/env bash
printf '%s\n' "\$*" >>"${BATS_TEST_TMPDIR}/clones"
[[ "\$*" != *"/${1:-no-such-repository}.git "* ]]
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/git"
}

@test "the checks run weekly and on demand, never on a pull request, and only read" {
  require_python3
  run python3 - "$WORKFLOW" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
triggers = data.get("on") or data.get(True)
assert sorted(triggers) == ["schedule", "workflow_dispatch"], triggers
assert len(triggers["schedule"]) == 1, triggers
assert data["permissions"] == {"contents": "read"}, data["permissions"]
(job,) = data["jobs"].values()
assert "permissions" not in job, job["permissions"]
PY
  [ "$status" -eq 0 ]
}

@test "every repository any check names is cloned at Develop, once" {
  require_python3
  stub_git
  run run_step "Clone the family" "$REPO_ROOT"
  [ "$status" -eq 0 ]
  local expected actual
  expected="$(for c in "${CHECKS[@]}"; do bash "${REPO_ROOT}/scripts/check-$c.sh" --list-checkouts; done | sort -u)"
  [ -n "$expected" ]
  actual="$(sed -E 's#.*--branch Develop https://github.com/stSoftwareAU/([^ ]+)\.git .*/family/\1$#\1#' "${BATS_TEST_TMPDIR}/clones")"
  [ "$actual" = "$expected" ]
}

@test "a repository that cannot be cloned fails the run" {
  require_python3
  stub_git NEAT-AI-Rebase
  run run_step "Clone the family" "$REPO_ROOT"
  [ "$status" -ne 0 ]
}

@test "each check runs against the clones, and its failure fails its step" {
  require_python3
  local fake="${BATS_TEST_TMPDIR}/core" c names
  mkdir -p "$fake/scripts"
  names=("Check back propagation" "Check cancel and log" "Check incumbent" "Check the shared script")
  for i in "${!CHECKS[@]}"; do
    c="$fake/scripts/check-${CHECKS[$i]}.sh"
    # shellcheck disable=SC2016
    echo 'echo "ran $*"' >"$c"
    run run_step "${names[$i]}" "$fake"
    [ "$status" -eq 0 ]
    [ "$output" = "ran --workspace $RUNNER_TEMP/family" ]
    echo 'exit 1' >"$c"
    run run_step "${names[$i]}" "$fake"
    [ "$status" -ne 0 ]
  done
}

@test "an earlier failure does not stop the later checks" {
  require_python3
  run python3 - "$WORKFLOW" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
(job,) = data["jobs"].values()
checks = [s for s in job["steps"] if "--workspace" in s.get("run", "")]
assert len(checks) == 4, [s.get("name") for s in checks]
for step in checks:
    assert step["if"] == "${{ !cancelled() }}", step
    assert "continue-on-error" not in step, step
PY
  [ "$status" -eq 0 ]
}
