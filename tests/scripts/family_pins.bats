#!/usr/bin/env bats
# Tests for scripts/family-pins.sh (Issue #681) — the canonical helper every
# NEAT-AI family repository copies byte-for-byte to move its family git-tag
# pins to the latest release.
#
# These are "what" tests: each runs the real script against a fixture checkout
# whose family remote is a *real* local bare git repository carrying real `v*`
# tags, reached through a `url.<base>.insteadOf` rewrite in a throwaway global
# git config. Nothing is stubbed on the git side, so "resolves the newest
# release tag" is an assertion over real `git ls-remote` output rather than
# over a mock. `cargo` is a shim that records its invocations, which is what
# makes "ran cargo update for the moved pin" — and "ran no cargo command at
# all" — assertions rather than inferences.

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  SCRIPT="${REPO_ROOT}/scripts/family-pins.sh"

  WORK="${BATS_TEST_TMPDIR}"
  REMOTES="${WORK}/remotes"
  CONSUMER="${WORK}/consumer"
  SHIM_DIR="${WORK}/shims"
  export FAMILY_PINS_SHIM_LOG="${WORK}/cargo-invocations.log"
  mkdir -p "$REMOTES" "$SHIM_DIR" "$CONSUMER"

  # A throwaway global config rewrites every family URL onto the local bare
  # remotes, so the script's real `git ls-remote` never leaves the machine.
  export GIT_CONFIG_NOSYSTEM=1
  export GIT_CONFIG_GLOBAL="${WORK}/gitconfig"
  cat >"$GIT_CONFIG_GLOBAL" <<EOF
[url "file://${REMOTES}/"]
	insteadOf = https://github.com/stSoftwareAU/
EOF

  cat >"${SHIM_DIR}/cargo" <<'SHIM'
#!/usr/bin/env bash
echo "$*" >>"$FAMILY_PINS_SHIM_LOG"
if [ "${FAMILY_PINS_SHIM_UPDATE_FAILS:-0}" = "1" ]; then
  echo "error: package ID specification did not match any packages" >&2
  exit 101
fi
exit 0
SHIM
  chmod +x "${SHIM_DIR}/cargo"
  export PATH="${SHIM_DIR}:${PATH}"

  make_remote NEAT-AI-core v0.15.9 v0.15.10 v0.16.0 v0.17.0-rc1
  make_remote NEAT-AI v9.1.214 v9.1.217
  make_remote NEAT-AI-Rebase v1.0.0 v1.2.0
  # v0.9.0 sorts *after* v0.10.0 lexically and before it numerically: the
  # version comparison is what this remote exists to pin down.
  make_remote NEAT-AI-Ockham v0.9.0 v0.10.0
  # Nothing released yet — only a pre-release.
  make_remote NEAT-AI-Lamarck v1.0.0-rc1
}

# --- fixture plumbing -------------------------------------------------------

# make_remote <name> <tag>… — a bare repository at $REMOTES/<name> carrying
# exactly those tags, which is what the family URL resolves to under the
# insteadOf rewrite above.
make_remote() {
  local name="$1" src="${WORK}/sources/$1"
  shift
  mkdir -p "$src"
  printf 'fixture remote\n' >"$src/README.md"
  git init -q "$src"
  git -C "$src" add -A
  git -C "$src" -c user.email=fixture@example.com -c user.name=fixture \
    commit -q -m "fixture"
  local tag
  for tag in "$@"; do
    git -C "$src" tag "$tag"
  done
  git clone -q --bare "$src" "${REMOTES}/${name}"
}

# write_consumer <manifest-body> — a consumer checkout whose root manifest is
# the given body.
write_consumer() {
  mkdir -p "$CONSUMER"
  cat >"${CONSUMER}/Cargo.toml"
}

run_pins() {
  run env -u RUSTFLAGS "$@" bash -c "cd '$CONSUMER' && '$SCRIPT' $EXTRA_ARGS"
}

EXTRA_ARGS=""

# --- behaviour --------------------------------------------------------------

@test "an outdated inline pin moves to the newest release and Cargo.lock follows" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"neat-core v0.15.9 → v0.16.0"* ]]
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/Cargo.toml"
  ! grep -q 'v0.15.9' "${CONSUMER}/Cargo.toml"
  # The git URL beside it is untouched.
  grep -q 'git = "https://github.com/stSoftwareAU/NEAT-AI-core"' "${CONSUMER}/Cargo.toml"
  grep -q '^update --workspace$' "$FAMILY_PINS_SHIM_LOG"
}

@test "a pre-release tag is never what a pin is moved onto" {
  # The fixture remote's newest tag is v0.17.0-rc1; the newest *release* is
  # v0.16.0, and that is the pin a consumer must end up on.
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  ! grep -q 'rc1' "${CONSUMER}/Cargo.toml"
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/Cargo.toml"
}

@test "an already-current pin produces no diff, no cargo command and exit 0" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.16.0" }
TOML
  cp "${CONSUMER}/Cargo.toml" "${WORK}/before.toml"
  run_pins
  [ "$status" -eq 0 ]
  diff "${WORK}/before.toml" "${CONSUMER}/Cargo.toml"
  [ ! -f "$FAMILY_PINS_SHIM_LOG" ]
}

@test "running it twice is idempotent — the second run changes nothing" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  cp "${CONSUMER}/Cargo.toml" "${WORK}/after-first.toml"
  rm -f "$FAMILY_PINS_SHIM_LOG"
  run_pins
  [ "$status" -eq 0 ]
  diff "${WORK}/after-first.toml" "${CONSUMER}/Cargo.toml"
  [ ! -f "$FAMILY_PINS_SHIM_LOG" ]
}

@test "a remote that cannot be listed fails the run instead of leaving the pin stale" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
gone = { git = "https://github.com/stSoftwareAU/NEAT-AI-Missing", tag = "v0.1.0" }
TOML
  run_pins
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot list the tags of https://github.com/stSoftwareAU/NEAT-AI-Missing"* ]]
  grep -q 'tag = "v0.1.0"' "${CONSUMER}/Cargo.toml"
}

@test "every workspace member's pins move, not just the root manifest's" {
  write_consumer <<'TOML'
[workspace]
members = ["app"]
resolver = "2"
TOML
  mkdir -p "${CONSUMER}/app"
  cat >"${CONSUMER}/app/Cargo.toml" <<'TOML'
[package]
name = "app"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
rebase = { git = "https://github.com/stSoftwareAU/NEAT-AI-Rebase", tag = "v1.0.0" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/app/Cargo.toml"
  grep -q 'tag = "v1.2.0"' "${CONSUMER}/app/Cargo.toml"
  [[ "$output" == *"app/Cargo.toml"* ]]
  # One update for every pin that moved, so none is resolved against a manifest
  # the others have already left behind.
  [ "$(cat "$FAMILY_PINS_SHIM_LOG")" = "update --workspace" ]
}

@test "the dependency-table form of a pin moves too" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies.neat-core]
git = "https://github.com/stSoftwareAU/NEAT-AI-core"
tag = "v0.15.9"
default-features = false
TOML
  run_pins
  [ "$status" -eq 0 ]
  grep -q '^tag = "v0.16.0"$' "${CONSUMER}/Cargo.toml"
  grep -q '^default-features = false$' "${CONSUMER}/Cargo.toml"
  grep -q '^update --workspace$' "$FAMILY_PINS_SHIM_LOG"
}

@test "a pin on NEAT-AI itself moves too" {
  write_consumer <<'TOML'
[dependencies]
neat-ai = { git = "https://github.com/stSoftwareAU/NEAT-AI", tag = "v9.1.214" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"neat-ai v9.1.214 → v9.1.217"* ]]
  grep -q 'NEAT-AI", tag = "v9.1.217"' "${CONSUMER}/Cargo.toml"
  grep -q '^update --workspace$' "$FAMILY_PINS_SHIM_LOG"
}

@test "a repository whose name only begins like NEAT-AI is not touched" {
  write_consumer <<'TOML'
[dependencies]
other = { git = "https://github.com/stSoftwareAU/NEAT-AIR", tag = "v1.0.0" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  grep -q 'NEAT-AIR", tag = "v1.0.0"' "${CONSUMER}/Cargo.toml"
}

@test "a commented-out pin is left exactly as it is" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
# neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  cp "${CONSUMER}/Cargo.toml" "${WORK}/before.toml"
  run_pins
  [ "$status" -eq 0 ]
  diff "${WORK}/before.toml" "${CONSUMER}/Cargo.toml"
}

@test "a dependency outside the family is not touched" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
other = { git = "https://github.com/someone-else/Other", tag = "v0.0.1" }
serde = "1"
TOML
  cp "${CONSUMER}/Cargo.toml" "${WORK}/before.toml"
  run_pins
  [ "$status" -eq 0 ]
  diff "${WORK}/before.toml" "${CONSUMER}/Cargo.toml"
}

@test "a family pin spread over several lines fails loud rather than being skipped" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core",
              tag = "v0.15.9" }
TOML
  run_pins
  [ "$status" -eq 1 ]
  [[ "$output" == *"spread over several lines"* ]]
}

@test "a failing cargo update fails the run rather than reporting a moved pin" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  run_pins FAMILY_PINS_SHIM_UPDATE_FAILS=1
  [ "$status" -eq 1 ]
  [[ "$output" == *"cargo update --workspace failed"* ]]
}

# publish_crate <repository> <crate> <version> [<dependency line>] — a commit and
# tag v<version> of a real crate, added to the repository's fixture remote.
publish_crate() {
  local src="${WORK}/sources/$1"
  mkdir -p "$src/src"
  printf 'pub fn it() {}\n' >"$src/src/lib.rs"
  printf '[package]\nname = "%s"\nversion = "%s"\nedition = "2021"\n\n[dependencies]\n%s\n' \
    "$2" "$3" "${4-}" >"$src/Cargo.toml"
  [ -d "$src/.git" ] || git init -q "$src"
  git -C "$src" add -A
  git -C "$src" -c user.email=fixture@example.com -c user.name=fixture \
    commit -q -m "release $3"
  git -C "$src" tag "v$3"
  [ -d "${REMOTES}/$1" ] || git init -q --bare "${REMOTES}/$1"
  git -C "$src" push -q "${REMOTES}/$1" HEAD:refs/heads/main "v$3"
}

@test "Cargo.lock follows when a sibling's release still pins an older neat-core" {
  rm "${SHIM_DIR}/cargo"
  hash -r
  command -v cargo >/dev/null || skip "cargo is required to resolve the fixture consumer"
  # Forests' shape: it pins core and Rebase, and Rebase's newest release pins the
  # core before the newest. Once the lockfile holds both cores, a
  # `cargo update --package neat-core` is refused as ambiguous.
  export CARGO_NET_GIT_FETCH_WITH_CLI=true CARGO_HOME="${WORK}/cargo-home"
  rm -rf "${REMOTES}/NEAT-AI-core" "${REMOTES}/NEAT-AI-Rebase" "${WORK}/sources"
  core_at() {
    printf 'neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v%s" }' "$1"
  }
  publish_crate NEAT-AI-core neat-core 1.0.0
  publish_crate NEAT-AI-core neat-core 1.1.0
  publish_crate NEAT-AI-core neat-core 1.2.0
  publish_crate NEAT-AI-Rebase neat-ai-rebase 0.1.0 "$(core_at 1.0.0)"
  publish_crate NEAT-AI-Rebase neat-ai-rebase 0.1.1 "$(core_at 1.1.0)"
  mkdir -p "${CONSUMER}/src"
  : >"${CONSUMER}/src/lib.rs"
  write_consumer <<TOML
[package]
name = "fixture-consumer"
version = "0.1.0"
edition = "2021"

[dependencies]
neat-ai-rebase = { git = "https://github.com/stSoftwareAU/NEAT-AI-Rebase", tag = "v0.1.0" }
$(core_at 1.0.0)
TOML
  (cd "$CONSUMER" && cargo generate-lockfile)
  run_pins
  [ "$status" -eq 0 ]
  (cd "$CONSUMER" && cargo metadata --locked --offline --format-version 1 >/dev/null)
  [ "$(grep -A1 '^name = "neat-core"$' "${CONSUMER}/Cargo.lock" | grep '^version' | sort)" = \
    "$(printf 'version = "1.1.0"\nversion = "1.2.0"')" ]
}

@test "--manifest scans exactly the manifest named" {
  write_consumer <<'TOML'
[workspace]
members = ["app"]
TOML
  mkdir -p "${CONSUMER}/app" "${CONSUMER}/other"
  cat >"${CONSUMER}/app/Cargo.toml" <<'TOML'
[package]
name = "app"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  cat >"${CONSUMER}/other/Cargo.toml" <<'TOML'
[package]
name = "other"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  EXTRA_ARGS="--manifest other/Cargo.toml"
  run_pins
  [ "$status" -eq 0 ]
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/other/Cargo.toml"
  grep -q 'tag = "v0.15.9"' "${CONSUMER}/app/Cargo.toml"
}

@test "an unknown argument is a usage error" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"
TOML
  EXTRA_ARGS="--nope"
  run_pins
  [ "$status" -eq 2 ]
  [[ "$output" == *"unknown argument: --nope"* ]]
}

@test "versions are compared numerically, not lexically" {
  # A lexical comparison picks v0.9.0 over v0.10.0 and leaves the consumer a
  # minor version behind for ever.
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
ockham = { git = "https://github.com/stSoftwareAU/NEAT-AI-Ockham", tag = "v0.9.0" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"ockham v0.9.0 → v0.10.0"* ]]
  grep -q 'tag = "v0.10.0"' "${CONSUMER}/Cargo.toml"
}

@test "a pre-release pin moves onto the release of the same version" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.16.0-rc1" }
TOML
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"neat-core v0.16.0-rc1 → v0.16.0"* ]]
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/Cargo.toml"
}

@test "a remote carrying no released tag fails the run rather than pinning a pre-release" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
lamarck = { git = "https://github.com/stSoftwareAU/NEAT-AI-Lamarck", tag = "v0.1.0" }
TOML
  run_pins
  [ "$status" -eq 1 ]
  [[ "$output" == *"carries no released v<major>.<minor>.<patch> tag"* ]]
  grep -q 'tag = "v0.1.0"' "${CONSUMER}/Cargo.toml"
}

@test "a family dependency pinned by rev or branch is left alone" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
by-rev = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", rev = "0123456789abcdef0123456789abcdef01234567" }
by-branch = { git = "https://github.com/stSoftwareAU/NEAT-AI-Rebase", branch = "Develop" }
TOML
  cp "${CONSUMER}/Cargo.toml" "${WORK}/before.toml"
  run_pins
  [ "$status" -eq 0 ]
  diff "${WORK}/before.toml" "${CONSUMER}/Cargo.toml"
  [ ! -f "$FAMILY_PINS_SHIM_LOG" ]
}

@test "a root manifest that cannot be read fails the run rather than reporting no members" {
  [ "$(id -u)" -ne 0 ] || skip "file permissions do not constrain root"
  write_consumer <<'TOML'
[workspace]
members = ["app"]
TOML
  mkdir -p "${CONSUMER}/app"
  cat >"${CONSUMER}/app/Cargo.toml" <<'TOML'
[package]
name = "app"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  chmod 000 "${CONSUMER}/Cargo.toml"
  run_pins
  chmod 644 "${CONSUMER}/Cargo.toml"
  [ "$status" -eq 1 ]
  # It names the reader that failed: a members reader whose status was
  # swallowed would report an empty workspace and blame something else.
  [[ "$output" == *"could not read the [workspace] members"* ]]
  # The member's pin is still stale — the run says so rather than exiting 0.
  grep -q 'tag = "v0.15.9"' "${CONSUMER}/app/Cargo.toml"
}

@test "a manifest that cannot be rewritten fails the run" {
  [ "$(id -u)" -ne 0 ] || skip "file permissions do not constrain root"
  mkdir -p "${CONSUMER}/locked"
  cat >"${CONSUMER}/locked/Cargo.toml" <<'TOML'
[package]
name = "locked"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"
TOML
  chmod 500 "${CONSUMER}/locked"
  EXTRA_ARGS="--manifest locked/Cargo.toml"
  run_pins
  chmod 700 "${CONSUMER}/locked"
  [ "$status" -eq 1 ]
  [[ "$output" == *"family-pins:"* ]]
  grep -q 'tag = "v0.15.9"' "${CONSUMER}/locked/Cargo.toml"
  [ ! -f "$FAMILY_PINS_SHIM_LOG" ]
}

# --- crates.io versions under 24 hours old ----------------------------------

# lock_package <name> <version> [source] — one Cargo.lock entry.
lock_package() {
  printf '[[package]]\nname = "%s"\nversion = "%s"\n' "$1" "$2"
  [ $# -lt 3 ] || printf 'source = "%s"\n' "$3"
  printf '\n'
}

CRATES_IO="registry+https://github.com/rust-lang/crates.io-index"

# hours_ago <n> — an index publish time that many hours in the past.
hours_ago() {
  local epoch=$(($(date +%s) - $1 * 3600))
  date -u -d "@$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ
}

# publish <crate> <version> <hours ago> [yanked] — one record in the local
# sparse index at fr/es/<crate>.
publish() {
  mkdir -p "${WORK}/index/fr/es"
  printf '{"name":"%s","vers":"%s","deps":[{"name":"x","req":"^1"}],"cksum":"0","features":{},"yanked":%s,"pubtime":"%s"}\n' \
    "$1" "$2" "${4:-false}" "$(hours_ago "$3")" >>"${WORK}/index/fr/es/$1"
}

# A consumer one neat-core release behind, whose `cargo update` locks fresher
# 1.3.0. The shim takes a --precise version only when it is in
# FAMILY_PINS_SHIM_ACCEPTS, as cargo takes only what the requirements allow.
fresh_crate_consumer() {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  lock_package neat-core 0.15.9 "git+https://github.com/stSoftwareAU/NEAT-AI-core" >"${CONSUMER}/Cargo.lock"
  lock_package settled 1.0.0 "$CRATES_IO" >>"${CONSUMER}/Cargo.lock"
  cp "${CONSUMER}/Cargo.lock" "${WORK}/baseline.lock"
  { cat "${CONSUMER}/Cargo.lock"; lock_package fresher 1.3.0 "$CRATES_IO"; } >"${WORK}/updated.lock"
  cat >"${SHIM_DIR}/cargo" <<'SHIM'
#!/usr/bin/env bash
echo "$*" >>"$FAMILY_PINS_SHIM_LOG"
case "$*" in
  *--precise*)
    [[ " $FAMILY_PINS_SHIM_ACCEPTS " == *" ${*: -1} "* ]] || exit 101
    sed "s/^version = \"1.3.0\"/version = \"${*: -1}\"/" "$FAMILY_PINS_SHIM_UPDATED" >Cargo.lock
    ;;
  *) cp "$FAMILY_PINS_SHIM_UPDATED" Cargo.lock ;;
esac
SHIM
  export FAMILY_PINS_SHIM_UPDATED="${WORK}/updated.lock"
  export FAMILY_PINS_INDEX_URL="file://${WORK}/index"
}

@test "a crate the update locks under 24 hours old is held at the newest older version" {
  fresh_crate_consumer
  publish fresher 1.1.0 900
  publish fresher 1.2.0 800
  publish fresher 1.2.1 700 true
  publish fresher 1.3.0 2
  export FAMILY_PINS_SHIM_ACCEPTS="1.1.0 1.2.0 1.2.1"
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"held fresher at 1.2.0 (1.3.0 is under 24h old)"* ]]
  grep -A1 '^name = "fresher"$' "${CONSUMER}/Cargo.lock" | grep -qx 'version = "1.2.0"'
  # The family's own pin is never held.
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/Cargo.toml"
}

@test "a crate the update locks that is over 24 hours old stays where cargo put it" {
  fresh_crate_consumer
  publish fresher 1.2.0 800
  publish fresher 1.3.0 25
  run_pins
  [ "$status" -eq 0 ]
  cmp "${WORK}/updated.lock" "${CONSUMER}/Cargo.lock"
  ! grep -q -- --precise "$FAMILY_PINS_SHIM_LOG"
}

@test "a fresh crate the new family release requires is reported and does not hold the pin" {
  fresh_crate_consumer
  publish fresher 1.2.0 800
  publish fresher 1.3.0 2
  export FAMILY_PINS_SHIM_ACCEPTS=""
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"warning: fresher 1.3.0 was published under 24h ago"* ]]
  grep -q 'tag = "v0.16.0"' "${CONSUMER}/Cargo.toml"
}

@test "a publish time that cannot be read fails the run" {
  fresh_crate_consumer
  run_pins
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot read when fresher 1.3.0 was published"* ]]
}

@test "--hold-fresh moves no pin and holds only what the bump newly locked" {
  fresh_crate_consumer
  cp "${WORK}/updated.lock" "${CONSUMER}/Cargo.lock"
  publish fresher 1.2.0 800
  publish fresher 1.3.0 2
  export FAMILY_PINS_SHIM_ACCEPTS="1.2.0"
  EXTRA_ARGS="--hold-fresh '${WORK}/baseline.lock'"
  run_pins
  [ "$status" -eq 0 ]
  grep -A1 '^name = "fresher"$' "${CONSUMER}/Cargo.lock" | grep -qx 'version = "1.2.0"'
  grep -q 'tag = "v0.15.9"' "${CONSUMER}/Cargo.toml"
}

@test "--hold-fresh fails when a fresh crate cannot be held" {
  fresh_crate_consumer
  cp "${WORK}/updated.lock" "${CONSUMER}/Cargo.lock"
  publish fresher 1.3.0 2
  export FAMILY_PINS_SHIM_ACCEPTS=""
  EXTRA_ARGS="--hold-fresh '${WORK}/baseline.lock'"
  run_pins
  [ "$status" -eq 1 ]
  [[ "$output" == *"no older version fits: fresher 1.3.0"* ]]
}

@test "--help prints the usage block and exits 0" {
  write_consumer <<'TOML'
[package]
name = "fixture-consumer"
version = "0.1.0"
TOML
  EXTRA_ARGS="--help"
  run_pins
  [ "$status" -eq 0 ]
  [[ "$output" == *"--manifest FILE"* ]]
  [[ "$output" == *"Exit codes:"* ]]
}
