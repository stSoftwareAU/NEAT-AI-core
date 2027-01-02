#!/usr/bin/env bats
# The hand-over from the updating job to the pull request job, in both weekly
# dependency workflows (Issue #1161).
#
# The first job runs newly released third-party code, so it holds no secret. It
# hands a patch and a pull request body to a second job, which takes only the
# dependency files from that patch.
#
# The tests run the real step scripts against a throwaway git repository.

load helpers

WORKFLOWS=("deno-outdated" "upgrade-dependencies")

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WORKFLOWS_DIR="${REPO_ROOT}/.github/workflows"
  REPO="${BATS_TEST_TMPDIR}/repo"
  export RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner"
  export GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/github_output"
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
  require_python3
}

# A fresh repository with committed manifests and one unrelated file.
new_repo() {
  rm -rf "$REPO" "$RUNNER_TEMP"
  mkdir -p "$REPO/crate" "$RUNNER_TEMP/pull-request"
  : >"$GITHUB_OUTPUT"
  local f
  for f in Cargo.toml crate/Cargo.toml Cargo.lock deno.json deno.lock other.txt; do
    echo "old $f" >"$REPO/$f"
  done
  git -C "$REPO" init -q
  git -C "$REPO" add -A
  git -C "$REPO" -c user.name=t -c user.email=t@example.invalid commit -qm base
}

# The dependency files a workflow is allowed to change.
allowed_files() {
  case "$1" in
    deno-outdated) echo "deno.json deno.lock" ;;
    *) echo "Cargo.toml crate/Cargo.toml Cargo.lock" ;;
  esac
}

log_file() {
  case "$1" in
    deno-outdated) echo "deno-outdated.log" ;;
    *) echo "upgrade.log" ;;
  esac
}

change() {
  local f
  for f in "$@"; do
    echo "new $f" >"$REPO/$f"
  done
}

# run_step <workflow> <step-name> — run the real step script inside the repo.
run_step() {
  local out="${BATS_TEST_TMPDIR}/extracted"
  mkdir -p "$out"
  extract_step "${WORKFLOWS_DIR}/$1.yml" "$2" "$out" || return 1
  local shell_argv
  read -r -a shell_argv <"${out}/shell.cmd"
  (cd "$REPO" && "${shell_argv[@]}" "${out}/step.sh")
}

@test "the dependency files and the log reach the pull request job" {
  local wf f
  for wf in "${WORKFLOWS[@]}"; do
    new_repo
    # shellcheck disable=SC2046
    change $(allowed_files "$wf") other.txt
    echo "log line from $wf" >"$REPO/$(log_file "$wf")"
    run_step "$wf" "Build summary and patch"
    git -C "$REPO" reset -q --hard
    run_step "$wf" "Apply the change"
    for f in $(allowed_files "$wf"); do
      [ "$(cat "$REPO/$f")" = "new $f" ]
    done
    [ "$(cat "$REPO/other.txt")" = "old other.txt" ]
    grep -qF "log line from $wf" "$RUNNER_TEMP/pull-request/body.md"
  done
}

@test "a patch that also changes another file lands only the dependency files" {
  local wf f
  for wf in "${WORKFLOWS[@]}"; do
    new_repo
    # shellcheck disable=SC2046
    change $(allowed_files "$wf") other.txt
    git -C "$REPO" diff --binary >"$RUNNER_TEMP/pull-request/change.patch"
    git -C "$REPO" reset -q --hard
    run_step "$wf" "Apply the change"
    for f in $(allowed_files "$wf"); do
      [ "$(cat "$REPO/$f")" = "new $f" ]
    done
    [ "$(cat "$REPO/other.txt")" = "old other.txt" ]
  done
}

@test "a patch with no dependency file fails and leaves the tree clean" {
  local wf
  for wf in "${WORKFLOWS[@]}"; do
    new_repo
    change other.txt
    git -C "$REPO" diff --binary >"$RUNNER_TEMP/pull-request/change.patch"
    git -C "$REPO" reset -q --hard
    run run_step "$wf" "Apply the change"
    echo "$wf: $output"
    [ "$status" -ne 0 ]
    [[ "$output" == *"::error::the patch changes no dependency file"* ]]
    [ -z "$(git -C "$REPO" status --porcelain)" ]
  done
}

@test "only the pull request job holds secrets, and it runs nothing from the updater" {
  run python3 - "$WORKFLOWS_DIR" <<'PY'
import os
import re
import sys

import yaml

FLOORS = ".github/scripts/ensure-ubuntu-security-floors.sh"

for filename, updater in (("deno-outdated.yml", "deno-outdated"),
                          ("upgrade-dependencies.yml", "upgrade")):
    data = yaml.safe_load(open(os.path.join(sys.argv[1], filename)))
    jobs = data["jobs"]
    first = jobs[updater]
    assert first.get("permissions") == {"contents": "read"}, (
        f"{filename}: updater permissions {first.get('permissions')}"
    )
    (other,) = [name for name in jobs if name != updater]
    second = jobs[other]
    needs = second.get("needs")
    assert needs in (updater, [updater]), f"{filename}: needs {needs!r}"
    with_secrets = [n for n, job in jobs.items() if "secrets." in yaml.safe_dump(job)]
    assert with_secrets == [other], f"{filename}: secrets in {with_secrets}"
    assert "secrets." not in yaml.safe_dump(data.get("env") or {}), filename
    for step in second["steps"]:
        code = "\n".join(
            line for line in str(step.get("run", "")).splitlines()
            if not line.strip().startswith("#")
        )
        scripts = re.findall(r"(?:^|\s)(\./\S+|\S+\.(?:sh|ts|py))", code)
        assert all(s == FLOORS for s in scripts), f"{filename}: runs {scripts}"
        tools = re.findall(r"(?:^|[;&|]\s*)(cargo|deno)\s", code, re.M)
        assert not tools, f"{filename}: step {step.get('name')!r} runs {tools}"
PY
  echo "$output"
  [ "$status" -eq 0 ]
}
