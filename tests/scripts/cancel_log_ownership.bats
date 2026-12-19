#!/usr/bin/env bats
# Issue #1017 — scripts/check-cancel-log-ownership.sh fails while a NEAT-AI
# family checkout still defines a cancel name neat-cli owns since #1012, or
# still has a trainer cancel.rs / log.rs that neat-cli replaced. Every case runs
# the real check over a temporary workspace, through the one matcher in
# scripts/lib/rust-ownership.sh; the literal pattern case compiles that live
# pattern (AGENTS.md oracle rule 4), never a private copy of it.

setup() {
  GUARD="${BATS_TEST_DIRNAME}/../../scripts/check-cancel-log-ownership.sh"
  LIB="${BATS_TEST_DIRNAME}/../../scripts/lib/rust-ownership.sh"
  INVENTORY="${BATS_TEST_DIRNAME}/../../scripts/check-compaction-ownership.sh"
  FAMILY="${BATS_TEST_TMPDIR}/family"
  mkdir -p "$FAMILY"
  source "$LIB"
}

make_family() {
  local repo count=0
  while IFS= read -r repo; do
    mkdir -p "$FAMILY/$repo"
    count=$((count + 1))
  done < <(bash "$GUARD" --list-checkouts)
  # An empty inventory would make every "passes" case below vacuous.
  [ "$count" -gt 0 ]
}

# put <workspace-relative path> <line>... — write one source file.
put() {
  local path="$FAMILY/$1"
  shift
  mkdir -p "${path%/*}"
  printf '%s\n' "$@" >"$path"
}

# Count the `path:line: name` definition lines in $output.
hit_count() {
  printf '%s\n' "$output" | grep -c -E '^[^ :]+:[0-9]+: [A-Za-z_][A-Za-z0-9_]*$' || true
}

# Count the `path: retired` lines in $output.
retired_count() {
  printf '%s\n' "$output" | grep -c -E '^[^ :]+: retired$' || true
}

# --- The contract over a workspace ------------------------------------------

@test "a complete family with no copy and no retired file passes" {
  make_family
  put NEAT-AI-Forests/forests/src/main.rs 'fn main() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: no family checkout defines a name NEAT-AI-core owns or keeps a retired path"* ]]
  [ "$(hit_count)" -eq 0 ]
  [ "$(retired_count)" -eq 0 ]
}

@test "pub fn install_cancel_signals in a checkout fails and reports its line" {
  make_family
  put NEAT-AI-Forests/forests/src/run.rs \
    'use std::sync::Arc;' \
    '' \
    'pub fn install_cancel_signals(t: &CancelToken) -> Result<(), String> {' \
    '    Ok(())' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests/forests/src/run.rs:3: install_cancel_signals"* ]]
  [ "$(hit_count)" -eq 1 ]
  [ "$(retired_count)" -eq 0 ]
}

@test "pub struct CancelToken in a checkout fails and reports its line" {
  make_family
  put NEAT-AI-Ockham/ockham/src/signals.rs \
    '#[derive(Clone, Default)]' \
    'pub struct CancelToken {' \
    '    flag: Arc<AtomicBool>,' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/signals.rs:2: CancelToken"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "a FORCE_QUIT_EXIT_CODE const inside mod tests fails" {
  make_family
  put NEAT-AI-Rebase/rebase/src/run.rs \
    'pub fn kept() {}' \
    '' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    const FORCE_QUIT_EXIT_CODE: i32 = 130;' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Rebase/rebase/src/run.rs:5: FORCE_QUIT_EXIT_CODE"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "a checkout that still has forests/src/log.rs fails, whatever the file holds" {
  make_family
  put NEAT-AI-Forests/forests/src/log.rs 'pub use neat_cli::log::*;'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests/forests/src/log.rs: retired"* ]]
  [ "$(retired_count)" -eq 1 ]
  [ "$(hit_count)" -eq 0 ]
}

@test "every retired path is reported on its own" {
  make_family
  local path count=0
  while IFS= read -r path; do
    count=$((count + 1))
    rm -rf "${FAMILY:?}"/*
    make_family
    put "$path" ''
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [ "$(retired_count)" -eq 1 ]
    [[ "$output" == *"$path: retired"* ]]
  done < <(bash "$GUARD" --list-retired)
  [ "$count" -eq 6 ]
}

@test "a retired cancel.rs reports both the file and the definitions it holds" {
  make_family
  put NEAT-AI-Lamarck/lamarck/src/cancel.rs \
    'pub struct CancelToken {' \
    '}' \
    'pub const FORCE_QUIT_EXIT_CODE: i32 = 130;' \
    'pub fn install_cancel_signals(token: &CancelToken) -> Result<(), String> {'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [ "$output" = "$(printf '%s\n' \
    'NEAT-AI-Lamarck/lamarck/src/cancel.rs: retired' \
    'NEAT-AI-Lamarck/lamarck/src/cancel.rs:1: CancelToken' \
    'NEAT-AI-Lamarck/lamarck/src/cancel.rs:3: FORCE_QUIT_EXIT_CODE' \
    'NEAT-AI-Lamarck/lamarck/src/cancel.rs:4: install_cancel_signals' \
    'FAIL: a family checkout still defines a name NEAT-AI-core owns or keeps a retired path, or a checkout is missing or unscannable.')" ]
}

@test "a retired path left as a dangling symbolic link still fails" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI-Ockham/ockham/src"
  ln -s "$FAMILY/nowhere.rs" "$FAMILY/NEAT-AI-Ockham/ockham/src/cancel.rs"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/cancel.rs: retired"* ]]
  [ "$(retired_count)" -eq 1 ]
}

@test "cancel.rs and log.rs outside the listed paths are not retired" {
  make_family
  put NEAT-AI-Rebase/rebase/src/cancel.rs 'pub use neat_cli::cancel::CancelToken;'
  put NEAT-AI-Ockham/forests/src/log.rs 'pub fn kept() {}'
  put NEAT-AI-Forests/forests/src/cli/log.rs 'pub fn kept() {}'
  put NEAT-AI-Lamarck/lamarck/tests/cancel.rs 'fn cancel_stops_the_loop() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(retired_count)" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
}

@test "imports, calls, comments and longer names pass" {
  make_family
  put NEAT-AI-Forests/forests/src/lib.rs \
    'pub use neat_cli::{cancel, log};' \
    'use neat_cli::cancel::{CancelToken, FORCE_QUIT_EXIT_CODE};' \
    '' \
    '// fn install_cancel_signals(token: &CancelToken) -> Result<(), String> {' \
    '/// pub struct CancelToken {' \
    '/* pub const FORCE_QUIT_EXIT_CODE: i32 = 130; */' \
    '/* The old copy, kept for the record:' \
    'pub fn install_cancel_signals(token: &CancelToken) -> Result<(), String> {' \
    '*/' \
    'pub fn start() -> Result<(), String> {' \
    '    let t = CancelToken::default();' \
    '    cancel::install_cancel_signals(&t)?;' \
    '    std::process::exit(FORCE_QUIT_EXIT_CODE)' \
    '}' \
    'impl Drop for CancelToken {}' \
    'struct CancelTokenGuard;' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    fn install_cancel_signals_is_idempotent() {}' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
  [ "$(retired_count)" -eq 0 ]
}

@test "a missing checkout fails, is named, and does not hide a hit elsewhere" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Ockham"
  put NEAT-AI-Lamarck/lamarck/src/log.rs 'pub fn info(msg: &str) {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham: missing checkout"* ]]
  [[ "$output" == *"NEAT-AI-Lamarck/lamarck/src/log.rs: retired"* ]]
}

@test "a missing checkout alone fails" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Snapshot"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Snapshot: missing checkout"* ]]
  [ "$(retired_count)" -eq 0 ]
}

# --- Usage errors ------------------------------------------------------------

@test "no arguments is a usage error" {
  run bash "$GUARD"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-cancel-log-ownership.sh --workspace DIR"* ]]
  [[ "$output" == *"--list-retired"* ]]
}

@test "--workspace pointing at a non-directory is a usage error" {
  printf 'not a directory\n' >"$BATS_TEST_TMPDIR/file"
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/file"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-cancel-log-ownership.sh --workspace DIR"* ]]
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/absent"
  [ "$status" -eq 2 ]
}

# --- The policy lists ----------------------------------------------------------

@test "--list-owned-symbols prints the three neat_cli::cancel names" {
  run bash "$GUARD" --list-owned-symbols
  [ "$status" -eq 0 ]
  [ "$output" = "$(printf '%s\n' install_cancel_signals CancelToken FORCE_QUIT_EXIT_CODE)" ]
}

@test "--list-retired prints the three trainers' cancel.rs and log.rs" {
  run bash "$GUARD" --list-retired
  [ "$status" -eq 0 ]
  [ "$output" = "$(printf '%s\n' \
    NEAT-AI-Forests/forests/src/cancel.rs NEAT-AI-Forests/forests/src/log.rs \
    NEAT-AI-Ockham/ockham/src/cancel.rs NEAT-AI-Ockham/ockham/src/log.rs \
    NEAT-AI-Lamarck/lamarck/src/cancel.rs NEAT-AI-Lamarck/lamarck/src/log.rs)" ]
}

@test "--list-checkouts is the compaction guard's inventory minus NEAT-AI-core" {
  run bash "$GUARD" --list-checkouts
  [ "$status" -eq 0 ]
  local expected
  expected="$(bash "$INVENTORY" --list-checkouts | grep -v -x NEAT-AI-core)"
  [ -n "$expected" ]
  [ "$output" = "$expected" ]
  [[ $'\n'"$output"$'\n' == *$'\n'NEAT-AI-Forests$'\n'* ]]
  [[ $'\n'"$output"$'\n' != *$'\n'NEAT-AI-core$'\n'* ]]
}

# --- The shared helper's retired-path policy fails loud -------------------------

@test "a malformed retired-path policy is a dependency error, not a pass" {
  make_family
  local bad
  for bad in \
    'forests/src/cancel.rs' \
    'NEAT-AI-core/neat-cli/src/cancel.rs' \
    'NEAT-AI-Nowhere/src/cancel.rs' \
    'NEAT-AI-Forests/' \
    'NEAT-AI-Forests/forests/../../etc/passwd' \
    'NEAT-AI-Forests/forests//src/cancel.rs' \
    'NEAT-AI-Forests/./forests/src/cancel.rs'
  do
    run bash -c 'source "$1"; rust_ownership_main CancelToken --retired "$2" -- --workspace "$3"' \
      _ "$LIB" "$bad" "$FAMILY"
    [ "$status" -eq 2 ] || {
      echo "policy entry was accepted: $bad" >&2
      false
    }
  done
  run bash -c 'source "$1"; rust_ownership_main CancelToken --retired -- --workspace "$2"' _ "$LIB" "$FAMILY"
  [ "$status" -eq 2 ]
  [[ "$output" == *"--retired names no path"* ]]
}

@test "a check with no retired paths refuses --list-retired" {
  run bash "${BATS_TEST_DIRNAME}/../../scripts/check-backprop-ownership.sh" --list-retired
  [ "$status" -eq 2 ]
  [[ "$output" != *"--list-retired"* ]]
}

@test "the live definition pattern matches the cancel names and nothing that only uses them" {
  local re line
  re="$(rust_definition_ere install_cancel_signals CancelToken FORCE_QUIT_EXIT_CODE)"
  for line in \
    'pub fn install_cancel_signals(t: &CancelToken) -> Result<(), String> {' \
    'pub struct CancelToken {' \
    'pub const FORCE_QUIT_EXIT_CODE: i32 = 130;'
  do
    printf '%s\n' "$line" | grep -Eq -e "$re" || {
      echo "pattern failed to match the definition: $line" >&2
      false
    }
  done
  for line in \
    'pub use neat_cli::{cancel, log};' \
    '    cancel::install_cancel_signals(&t)?;' \
    'let t = CancelToken::default();' \
    'fn install_cancel_signals_is_idempotent() {'
  do
    if printf '%s\n' "$line" | grep -Eq -e "$re"; then
      echo "pattern wrongly matched: $line" >&2
      false
    fi
  done
}
