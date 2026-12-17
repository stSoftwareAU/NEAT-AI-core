#!/usr/bin/env bats
# Tests for scripts/spell-check.sh (Issue #1001) — the canonical codespell
# preflight every NEAT-AI family repository copies byte-for-byte.
#
# These are "what" tests: each runs the real script. `codespell` is a shim that
# records the directory it was started in and exits with $FAKE_CODESPELL_EXIT,
# which makes "scanned the requested root" and "reported typos" assertions
# rather than inferences. HOME is a throwaway directory so no real user-site
# codespell can be found, and the missing-tool case uses a PATH holding only
# the system directories (checked in setup to carry no codespell).

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  SCRIPT="${REPO_ROOT}/scripts/spell-check.sh"

  WORK="${BATS_TEST_TMPDIR}"
  SHIM_DIR="${WORK}/shims"
  export SHIM_LOG="${WORK}/codespell-cwd.log"
  export HOME="${WORK}/home"
  mkdir -p "$SHIM_DIR" "$HOME" "${WORK}/target"

  cat >"${SHIM_DIR}/codespell" <<'SHIM'
#!/bin/sh
pwd -P >>"$SHIM_LOG"
exit "${FAKE_CODESPELL_EXIT:-0}"
SHIM
  chmod +x "${SHIM_DIR}/codespell"

  SYSTEM_PATH="/usr/bin:/bin"
  if PATH="$SYSTEM_PATH" command -v codespell >/dev/null 2>&1; then
    skip "a real codespell sits on the system PATH; cannot build a codespell-free PATH"
  fi
}

@test "clean tree exits 0 and runs codespell in the requested root" {
  export FAKE_CODESPELL_EXIT=0
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --root "${WORK}/target" </dev/null
  [ "$status" -eq 0 ]
  [[ "$output" == *"no typos found"* ]]
  [ "$(cat "$SHIM_LOG")" = "$(cd "${WORK}/target" && pwd -P)" ]
}

@test "default root is the repository containing the script" {
  mkdir -p "${WORK}/repo/scripts"
  cp "$SCRIPT" "${WORK}/repo/scripts/spell-check.sh"
  export FAKE_CODESPELL_EXIT=0
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "${WORK}/repo/scripts/spell-check.sh" </dev/null
  [ "$status" -eq 0 ]
  [ "$(cat "$SHIM_LOG")" = "$(cd "${WORK}/repo" && pwd -P)" ]
}

@test "typos make the preflight exit 1 naming the failure" {
  export FAKE_CODESPELL_EXIT=65
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --root "${WORK}/target" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"typos detected"* ]]
  [[ "$output" == *".codespellrc"* ]]
}

@test "missing codespell exits 1 with install guidance" {
  run env PATH="$SYSTEM_PATH" bash "$SCRIPT" --root "${WORK}/target" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"codespell is not installed"* ]]
}

@test "a root directory that does not exist is refused" {
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --root "${WORK}/absent" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"root directory not found"* ]]
}

@test "--root without a value exits 1" {
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --root </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"--root requires a directory argument"* ]]
}

@test "an unknown option exits 1" {
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --bogus </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"Unknown option: --bogus"* ]]
}

@test "--help prints usage and exits 0" {
  run env PATH="${SHIM_DIR}:${SYSTEM_PATH}" bash "$SCRIPT" --help </dev/null
  [ "$status" -eq 0 ]
  [[ "$output" == *"Usage:"* ]]
}
