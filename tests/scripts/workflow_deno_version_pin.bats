#!/usr/bin/env bats
# Tests for the one Deno version every `denoland/setup-deno` step installs
# (Deno migration phase 0, "freeze").
#
# CI and the hosts read the Deno version from one file, `.deno-version` at the
# repository root, so the pin lives in one place and moving to a new Deno is a
# one-line change. Before this, each of the six setup-deno steps carried its own
# `deno-version:` literal and had to be bumped together by hand.
#
# What must hold:
#   - `.deno-version` holds exactly one exact `2.9.x` release and a newline —
#     never a floating `v2.x`, which would change the toolchain under CI.
#   - every setup-deno step reads `deno-version-file: .deno-version` and none
#     also passes `deno-version:` (the action would then ignore the file).
#   - the job checks the repository out before setup-deno, because
#     `deno-version-file` is read from the workspace.
#
# These are "what" tests: the workflows are parsed as YAML and the real pin file
# is read. The checker has exactly one definition, the canonical family script
# `scripts/check-deno-pin.sh` (Issue #1059; AGENTS.md oracle rule 4): the sweep
# over the real workflows and the synthetic good/bad literals both run it, so
# weakening the checker turns the literal tests red too.

load helpers

setup() {
  require_python3
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  # The live canonical checker; `--pin <file> <yaml>...` checks named files.
  CHECK="${REPO_ROOT}/scripts/check-deno-pin.sh"
}

write_workflow() {
  printf '%s\n' "$1" > "${BATS_TEST_TMPDIR}/wf.yml"
}

write_pin() {
  printf '%s' "$1" > "${BATS_TEST_TMPDIR}/deno-version"
}

GOOD_JOB="jobs:
  j:
    steps:
      - uses: actions/checkout@0000000000000000000000000000000000000000
      - uses: denoland/setup-deno@0000000000000000000000000000000000000000
        with:
          deno-version-file: .deno-version"

@test "every setup-deno step reads .deno-version, which pins one exact 2.9.x" {
  run "$CHECK" --root "$REPO_ROOT"
  echo "$output"
  [ "$status" -eq 0 ]
  # Derive the sweep size from the live configuration: ports to Python remove
  # Deno steps (Issue #1088), so a historical minimum count becomes stale.
  [[ "$output" =~ steps=([0-9]+) ]]
  local actual="${BASH_REMATCH[1]}"
  run python3 - "$REPO_ROOT/.github" <<'PYTHON'
from pathlib import Path
import sys
import yaml

# Walk the YAML independently of the checker's workflow/job traversal.
def count_steps(value):
    if isinstance(value, dict):
        return int(str(value.get("uses", "")).startswith("denoland/setup-deno@")) + sum(
            count_steps(child) for child in value.values()
        )
    if isinstance(value, list):
        return sum(count_steps(child) for child in value)
    return 0

expected = sum(count_steps(yaml.safe_load(path.read_text(encoding="utf-8")))
               for path in Path(sys.argv[1]).rglob("*")
               if path.suffix in {".yml", ".yaml"})
assert expected > 0, "no setup-deno steps remain; retire this gate explicitly"
print(expected)
PYTHON
  [ "$status" -eq 0 ]
  [ "$actual" -eq "$output" ]
}

@test ".deno-version is committed, not swallowed by the dotfile ignore rule" {
  command -v git &>/dev/null || skip "git required"
  run git -C "$REPO_ROOT" check-ignore -q --no-index .deno-version
  [ "$status" -eq 1 ]
}

@test "checker accepts a checked-out job whose setup-deno reads .deno-version" {
  write_pin "2.9.9
"
  write_workflow "$GOOD_JOB"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  echo "$output"
  [ "$status" -eq 0 ]
  [[ "$output" == *"steps=1"* ]]
}

@test "checker rejects a setup-deno step with an inline deno-version" {
  write_pin "2.9.9
"
  write_workflow "jobs:
  j:
    steps:
      - uses: actions/checkout@0000000000000000000000000000000000000000
      - uses: denoland/setup-deno@0000000000000000000000000000000000000000
        with:
          deno-version: v2.x"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"must read deno-version-file"* ]]
  [[ "$output" == *"passes deno-version"* ]]
}

@test "checker rejects a step that passes deno-version beside the file" {
  write_pin "2.9.9
"
  write_workflow "$GOOD_JOB
          deno-version: \"2.9.3\""
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"passes deno-version"* ]]
}

@test "checker rejects setup-deno with no version input or before checkout" {
  write_pin "2.9.9
"
  write_workflow "jobs:
  a:
    steps:
      - uses: actions/checkout@0000000000000000000000000000000000000000
      - uses: denoland/setup-deno@0000000000000000000000000000000000000000
  b:
    steps:
      - uses: denoland/setup-deno@0000000000000000000000000000000000000000
        with:
          deno-version-file: .deno-version
      - uses: actions/checkout@0000000000000000000000000000000000000000"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"job=a: setup-deno must read deno-version-file"* ]]
  [[ "$output" == *"job=b: setup-deno runs before actions/checkout"* ]]
}

@test "checker rejects a pin file that is not one exact 2.9.x release" {
  write_workflow "$GOOD_JOB"
  for bad in "v2.x
" "2.9
" "v2.9.9
" "2.10.0
" "2.9.9" "2.9.9
2.9.8
" ""; do
    write_pin "$bad"
    run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
    echo "pin=[$bad]: $output"
    [ "$status" -eq 1 ]
    [[ "$output" == *"must hold one exact 2.9.x release"* ]]
  done
}

@test "checker rejects a missing pin file" {
  write_workflow "$GOOD_JOB"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/absent" "${BATS_TEST_TMPDIR}/wf.yml"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot be read"* ]]
}

@test "checker refuses a vacuous sweep with no setup-deno step" {
  write_pin "2.9.9
"
  write_workflow "jobs:
  j:
    steps:
      - run: echo hi"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  [ "$status" -eq 2 ]
}

@test "checker reads a composite action's setup-deno, which needs no checkout of its own" {
  write_pin "2.9.9
"
  mkdir -p "${BATS_TEST_TMPDIR}/actions/setup-deno-env"
  action="${BATS_TEST_TMPDIR}/actions/setup-deno-env/action.yml"
  printf '%s\n' "runs:
  using: composite
  steps:
    - uses: denoland/setup-deno@0000000000000000000000000000000000000000
      with:
        deno-version-file: .deno-version" > "$action"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "$action"
  echo "$output"
  [ "$status" -eq 0 ]
  [[ "$output" == *"steps=1"* ]]

  printf '%s\n' "runs:
  using: composite
  steps:
    - uses: denoland/setup-deno@0000000000000000000000000000000000000000
      with:
        deno-version: v2.x" > "$action"
  run "$CHECK" --pin "${BATS_TEST_TMPDIR}/deno-version" "$action"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"action setup-deno-env: setup-deno must read deno-version-file"* ]]
  [[ "$output" == *"action setup-deno-env: setup-deno passes deno-version"* ]]
}

@test "--root sweeps workflows and local composite actions of a checkout" {
  root="${BATS_TEST_TMPDIR}/repo"
  mkdir -p "$root/.github/workflows" "$root/.github/actions/setup"
  printf '2.9.9\n' > "$root/.deno-version"
  printf '%s\n' "$GOOD_JOB" > "$root/.github/workflows/ci.yml"
  printf '%s\n' "runs:
  using: composite
  steps:
    - uses: denoland/setup-deno@0000000000000000000000000000000000000000
      with:
        deno-version: \"2.9.3\"" > "$root/.github/actions/setup/action.yml"
  run "$CHECK" --root "$root"
  echo "$output"
  [ "$status" -eq 1 ]
  [[ "$output" == *"steps=2"* ]]
  [[ "$output" == *"action setup: setup-deno passes deno-version"* ]]
}

@test "the checker refuses a bad command line" {
  run "$CHECK" --bogus
  [ "$status" -eq 2 ]
  run "$CHECK" --root "${BATS_TEST_TMPDIR}/no-such-dir"
  [ "$status" -eq 2 ]
  run "$CHECK" --pin only-a-pin
  [ "$status" -eq 2 ]
}
