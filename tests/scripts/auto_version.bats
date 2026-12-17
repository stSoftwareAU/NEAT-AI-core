#!/usr/bin/env bats
# Tests for scripts/auto-version.sh (Issue #1001) — the canonical version-bump
# helper every NEAT-AI family repository copies byte-for-byte. This one suite
# replaces the per-repository `<crate>/tests/auto_version.rs` copies.
#
# "What" tests: each runs the real script over throwaway manifests and
# lockfiles and asserts on exit status, output and the exact resulting file
# contents. The lockfile fixtures carry a second package with the *same*
# version string as the crate, so a rewrite that hits the wrong entry is caught.

bats_require_minimum_version 1.5.0

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  SCRIPT="${REPO_ROOT}/scripts/auto-version.sh"
  DIR="${BATS_TEST_TMPDIR}"
}

# make_fixture <name> <version> — writes $DIR/Cargo.toml and $DIR/Cargo.lock.
make_fixture() {
  local name="$1" version="$2"
  cat >"${DIR}/Cargo.toml" <<TOML
[package]
name = "${name}"
version = "${version}"
edition = "2024"

[dependencies]
other = { version = "${version}" }
TOML
  cat >"${DIR}/Cargo.lock" <<LOCK
version = 4

[[package]]
name = "other"
version = "${version}"

[[package]]
name = "${name}"
version = "${version}"

[[package]]
name = "zeta"
version = "${version}"
LOCK
}

@test "--print prints the manifest version" {
  make_fixture demo 1.4.9
  run bash "$SCRIPT" --print "${DIR}/Cargo.toml" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.4.9" ]
}

@test "--print on a malformed version fails with malformed version" {
  make_fixture demo 1.4
  run bash "$SCRIPT" --print "${DIR}/Cargo.toml" </dev/null
  [ "$status" -ne 0 ]
  [[ "$output" == *"malformed version"* ]]
}

@test "head equal to base bumps the patch and rewrites only the crate's lock entry" {
  make_fixture demo 1.4.9
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" 1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.4.10" ]
  expected_manifest='[package]
name = "demo"
version = "1.4.10"
edition = "2024"

[dependencies]
other = { version = "1.4.9" }'
  [ "$(cat "${DIR}/Cargo.toml")" = "$expected_manifest" ]
  expected_lock='version = 4

[[package]]
name = "other"
version = "1.4.9"

[[package]]
name = "demo"
version = "1.4.10"

[[package]]
name = "zeta"
version = "1.4.9"'
  [ "$(cat "${DIR}/Cargo.lock")" = "$expected_lock" ]
}

@test "the lockfile rewrite targets the crate named in each manifest" {
  make_fixture alpha 2.0.0
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" 2.0.0 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "2.0.1" ]
  grep -qx 'name = "alpha"' "${DIR}/Cargo.lock"
  [ "$(grep -A1 -x 'name = "alpha"' "${DIR}/Cargo.lock" | tail -n1)" = 'version = "2.0.1"' ]
  [ "$(grep -A1 -x 'name = "other"' "${DIR}/Cargo.lock" | tail -n1)" = 'version = "2.0.0"' ]

  make_fixture beta 7.8.9
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" 7.8.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "7.8.10" ]
  [ "$(grep -A1 -x 'name = "beta"' "${DIR}/Cargo.lock" | tail -n1)" = 'version = "7.8.10"' ]
  [ "$(grep -A1 -x 'name = "zeta"' "${DIR}/Cargo.lock" | tail -n1)" = 'version = "7.8.9"' ]
}

@test "a v-prefixed base version is accepted" {
  make_fixture demo 1.4.9
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" v1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.4.10" ]
  grep -qx 'version = "1.4.10"' "${DIR}/Cargo.toml"
}

@test "head ahead of base leaves the files byte for byte unchanged" {
  make_fixture demo 2.0.0
  cp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" 1.9.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "2.0.0" ]
  cmp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cmp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
}

@test "head behind base fails with version downgraded and changes nothing" {
  make_fixture demo 1.4.4
  cp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  run bash "$SCRIPT" "${DIR}/Cargo.toml" 1.5.0 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"version downgraded: 1.5.0 -> 1.4.4"* ]]
  cmp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
}

@test "a lockfile with no entry for the crate fails with expected exactly one" {
  make_fixture demo 1.4.9
  printf 'version = 4\n\n[[package]]\nname = "other"\nversion = "1.4.9"\n' >"${DIR}/Cargo.lock"
  cp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
  run bash "$SCRIPT" "${DIR}/Cargo.toml" 1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"expected exactly one"* ]]
  cmp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cmp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
}

@test "a lockfile with two entries for the crate fails and changes nothing" {
  make_fixture demo 1.4.9
  printf '\n[[package]]\nname = "demo"\nversion = "1.4.9"\n' >>"${DIR}/Cargo.lock"
  cp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
  run bash "$SCRIPT" "${DIR}/Cargo.toml" 1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"expected exactly one"* ]]
  cmp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  cmp "${DIR}/Cargo.lock" "${DIR}/Cargo.lock.before"
}

@test "a missing lockfile fails with no such lockfile and leaves the manifest unchanged" {
  make_fixture demo 1.4.9
  rm "${DIR}/Cargo.lock"
  cp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  run bash "$SCRIPT" "${DIR}/Cargo.toml" 1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"no such lockfile"* ]]
  cmp "${DIR}/Cargo.toml" "${DIR}/Cargo.toml.before"
  [ ! -e "${DIR}/Cargo.lock" ]
}

@test "a malformed base version fails" {
  make_fixture demo 1.4.9
  run bash "$SCRIPT" "${DIR}/Cargo.toml" not-a-version "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"malformed version"* ]]
}

@test "a missing manifest fails with no such manifest" {
  run bash "$SCRIPT" /nonexistent/Cargo.toml 1.0.0 </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"no such manifest"* ]]
}

@test "the wrong argument count fails with usage" {
  run bash "$SCRIPT" only-one-argument </dev/null
  [ "$status" -eq 1 ]
  [[ "$output" == *"usage: auto-version.sh <manifest> <base-version> [lockfile]"* ]]
}

@test "a later dependency line carrying the same version is left untouched" {
  make_fixture demo 1.4.9
  run --separate-stderr bash "$SCRIPT" "${DIR}/Cargo.toml" 1.4.9 "${DIR}/Cargo.lock" </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.4.10" ]
  grep -qx 'other = { version = "1.4.9" }' "${DIR}/Cargo.toml"
  [ "$(grep -c '1.4.10' "${DIR}/Cargo.toml")" -eq 1 ]
}
