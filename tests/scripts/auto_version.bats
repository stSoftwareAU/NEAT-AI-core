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

# ---------------------------------------------------------------------------
# Changed-paths mode: auto-version.sh --base-ref <ref> [--check] [--lockfile f]
#                                     <manifest> <path>...
# Exit codes: 0 bumped / would bump, 1 no bump needed, 2 usage/parse/git error.
# Each test builds its own git repository inside $BATS_TEST_TMPDIR.
# ---------------------------------------------------------------------------

# git_in <args...> — git inside the fixture repo with a fixed identity.
git_in() {
  git -C "${DIR}/repo" -c user.name=Test -c user.email=test@example.invalid \
    -c commit.gpgsign=false "$@"
}

# commit_all <message> — stage everything in the fixture repo and commit.
commit_all() {
  git_in add -A
  git_in commit -q -m "$1"
}

write_crate_manifest() {
  cat >"${DIR}/repo/crate/Cargo.toml" <<TOML
[package]
name = "demo_crate"
version = "$1"

[dependencies]
other = { version = "1.2.3" }
TOML
}

# make_repo — workspace committed on branch `base` at 1.2.3, then branch
# `feature` checked out and ready for the head change.
make_repo() {
  mkdir -p "${DIR}/repo/crate/src" "${DIR}/repo/docs"
  git -C "${DIR}/repo" init -q
  git_in checkout -q -b base
  write_crate_manifest 1.2.3
  echo 'pub fn a() {}' >"${DIR}/repo/crate/src/lib.rs"
  echo 'notes' >"${DIR}/repo/docs/notes.md"
  cat >"${DIR}/repo/Cargo.lock" <<LOCK
version = 4

[[package]]
name = "other"
version = "1.2.3"

[[package]]
name = "demo_crate"
version = "1.2.3"
LOCK
  commit_all base
  git_in checkout -q -b feature
}

# snapshot — copy manifest and lockfile aside for byte-for-byte comparison.
snapshot() {
  cp "${DIR}/repo/crate/Cargo.toml" "${DIR}/manifest.before"
  cp "${DIR}/repo/Cargo.lock" "${DIR}/lock.before"
}

assert_unchanged() {
  cmp "${DIR}/repo/crate/Cargo.toml" "${DIR}/manifest.before"
  cmp "${DIR}/repo/Cargo.lock" "${DIR}/lock.before"
}

touch_src() {
  echo 'pub fn b() {}' >>"${DIR}/repo/crate/src/lib.rs"
  commit_all "src change"
}

@test "paths mode: a src change at an equal version bumps the manifest and only the crate's lock entry" {
  make_repo
  touch_src
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.2.4" ]
  grep -qx 'version = "1.2.4"' crate/Cargo.toml
  grep -qx 'other = { version = "1.2.3" }' crate/Cargo.toml
  [ "$(grep -A1 -x 'name = "demo_crate"' Cargo.lock | tail -n1)" = 'version = "1.2.4"' ]
  [ "$(grep -A1 -x 'name = "other"' Cargo.lock | tail -n1)" = 'version = "1.2.3"' ]
}

@test "paths mode: --check reports would bump and changes nothing" {
  make_repo
  touch_src
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --check --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.2.4" ]
  [[ "$stderr" == *"would bump"* ]]
  assert_unchanged
}

@test "paths mode: a change outside the path list needs no bump" {
  make_repo
  echo more >>"${DIR}/repo/docs/notes.md"
  commit_all docs
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 1 ]
  [ "$output" = "1.2.3" ]
  [[ "$stderr" == *"no changes under"* ]]
  assert_unchanged
}

@test "paths mode: the same docs-only change bumps once docs is in the path list" {
  make_repo
  echo more >>"${DIR}/repo/docs/notes.md"
  commit_all docs
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src docs </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.2.4" ]
}

@test "paths mode: a head already ahead of the base is left alone" {
  make_repo
  write_crate_manifest 1.2.4
  touch_src
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 1 ]
  [ "$output" = "1.2.4" ]
  [[ "$stderr" == *"already ahead"* ]]
  assert_unchanged
}

@test "paths mode: a head behind the base is a downgrade and exits 2" {
  make_repo
  write_crate_manifest 1.2.2
  touch_src
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"version downgraded"* ]]
  assert_unchanged
}

@test "paths mode: a base ref that does not exist exits 2" {
  make_repo
  touch_src
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref no-such-ref crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"base ref not found"* ]]
}

@test "paths mode: a manifest absent at the base ref exits 2 rather than guessing" {
  make_repo
  mkdir -p "${DIR}/repo/crate2/src"
  sed 's/demo_crate/demo_two/' "${DIR}/repo/crate/Cargo.toml" >"${DIR}/repo/crate2/Cargo.toml"
  echo 'x' >"${DIR}/repo/crate2/src/lib.rs"
  commit_all "add crate2"
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base crate2/Cargo.toml crate2/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"cannot read the base version"* ]]
}

@test "paths mode: a git failure (no merge base) exits 2 quoting git's cause and changes nothing" {
  make_repo
  git_in checkout -q --orphan unrelated
  touch_src
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"no merge base"* ]]
  assert_unchanged
}

@test "paths mode: a lockfile with no entry for the crate exits 2 and changes nothing" {
  make_repo
  touch_src
  printf 'version = 4\n\n[[package]]\nname = "other"\nversion = "1.2.3"\n' >"${DIR}/repo/Cargo.lock"
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"expected exactly one"* ]]
  assert_unchanged
}

@test "paths mode: usage errors exit 2" {
  make_repo
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base crate/Cargo.toml </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"usage"* ]]
  run --separate-stderr bash "$SCRIPT" --base-ref base --bogus crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"usage"* ]]
  run --separate-stderr bash "$SCRIPT" --base-ref </dev/null
  [ "$status" -eq 2 ]
  run --separate-stderr bash "$SCRIPT" --check crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
}

@test "paths mode: a manifest that cannot be written exits 2, not 1" {
  if [ "$(id -u)" -eq 0 ]; then
    skip "root ignores directory permissions"
  fi
  make_repo
  touch_src
  snapshot
  cd "${DIR}/repo"
  chmod 0555 "${DIR}/repo/crate"
  run --separate-stderr bash "$SCRIPT" --base-ref base crate/Cargo.toml crate/src </dev/null
  chmod 0755 "${DIR}/repo/crate"
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"could not write"* ]]
  assert_unchanged
  # Positive control: the same fixture with the directory writable bumps.
  run --separate-stderr bash "$SCRIPT" --base-ref base crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.2.4" ]
}

@test "paths mode: --check with a lockfile missing the crate entry exits 2" {
  make_repo
  touch_src
  printf 'version = 4\n\n[[package]]\nname = "other"\nversion = "1.2.3"\n' >"${DIR}/repo/Cargo.lock"
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --check --base-ref base --lockfile Cargo.lock crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"expected exactly one"* ]]
  assert_unchanged
}

@test "paths mode: an option after the manifest is a usage error" {
  make_repo
  touch_src
  snapshot
  cd "${DIR}/repo"
  run --separate-stderr bash "$SCRIPT" --base-ref base crate/Cargo.toml --check crate/src </dev/null
  [ "$status" -eq 2 ]
  [[ "$stderr" == *"usage"* ]]
  assert_unchanged
  # Control: after an explicit `--` the same words are ordinary arguments.
  run --separate-stderr bash "$SCRIPT" --base-ref base -- crate/Cargo.toml crate/src </dev/null
  [ "$status" -eq 0 ]
  [ "$output" = "1.2.4" ]
}
