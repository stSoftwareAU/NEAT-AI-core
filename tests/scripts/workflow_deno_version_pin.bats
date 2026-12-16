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
# is read. The checker has exactly one definition (`DENO_PIN_CHECKER`, AGENTS.md
# oracle rule 4): the sweep over the real workflows and the synthetic good/bad
# literals both run it, so weakening the checker turns the literal tests red too.

load helpers

setup() {
  require_python3
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  export WORKFLOWS_DIR="${REPO_ROOT}/.github/workflows"
  # Usage: python3 -c "$DENO_PIN_CHECKER" <.deno-version> <workflow.yml>...
  # Prints `steps=<n>` (setup-deno steps seen) and one line per violation;
  # exits 1 on any violation, 2 when no step installs Deno (a vacuous sweep).
  export DENO_PIN_CHECKER='
import os, re, sys, yaml

PIN_FILE = ".deno-version"
failures = []

pin_path = sys.argv[1]
try:
    with open(pin_path, encoding="utf-8") as fh:
        pin = fh.read()
except OSError as err:
    pin = None
    failures.append(f"{PIN_FILE}: cannot be read ({err})")
if pin is not None and not re.fullmatch(r"2\.9\.[0-9]+\n", pin):
    failures.append(f"{PIN_FILE}: must hold one exact 2.9.x release and a "
                    f"newline, got {pin!r}")

steps_seen = 0
for path in sys.argv[2:]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    for name, job in (data.get("jobs") or {}).items():
        checked_out = False
        for step in (job or {}).get("steps") or []:
            uses = str(step.get("uses") or "")
            if uses.startswith("actions/checkout@"):
                checked_out = True
                continue
            if not uses.startswith("denoland/setup-deno@"):
                continue
            steps_seen += 1
            where = f"{os.path.basename(path)} job={name}"
            w = step.get("with") or {}
            version_file = w.get("deno-version-file")
            if version_file != PIN_FILE:
                failures.append(f"{where}: setup-deno must read "
                                f"deno-version-file: {PIN_FILE}, got "
                                f"{version_file!r}")
            if "deno-version" in w:
                inline = w["deno-version"]
                failures.append(f"{where}: setup-deno passes deno-version: "
                                f"{inline!r}; the pin lives in {PIN_FILE} only")
            if not checked_out:
                failures.append(f"{where}: setup-deno runs before "
                                f"actions/checkout, so {PIN_FILE} is not there")

print(f"steps={steps_seen}")
for f in failures:
    print(f)
sys.exit(1 if failures else (2 if steps_seen == 0 else 0))
'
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
  run python3 -c "$DENO_PIN_CHECKER" "${REPO_ROOT}/.deno-version" "${WORKFLOWS_DIR}"/*.yml
  echo "$output"
  [ "$status" -eq 0 ]
  # ci.yml (three), deno-outdated.yml, markdown-lint.yml and wasm-bundle.yml
  # install Deno; a smaller sweep missed one.
  [[ "$output" =~ steps=([0-9]+) ]]
  [ "${BASH_REMATCH[1]}" -ge 6 ]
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
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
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
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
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
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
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
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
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
    run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
    echo "pin=[$bad]: $output"
    [ "$status" -eq 1 ]
    [[ "$output" == *"must hold one exact 2.9.x release"* ]]
  done
}

@test "checker rejects a missing pin file" {
  write_workflow "$GOOD_JOB"
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/absent" "${BATS_TEST_TMPDIR}/wf.yml"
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
  run python3 -c "$DENO_PIN_CHECKER" "${BATS_TEST_TMPDIR}/deno-version" "${BATS_TEST_TMPDIR}/wf.yml"
  [ "$status" -eq 2 ]
}
