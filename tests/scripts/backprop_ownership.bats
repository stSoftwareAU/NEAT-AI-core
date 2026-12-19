#!/usr/bin/env bats
# Issue #1014 — scripts/check-backprop-ownership.sh fails while a NEAT-AI family
# checkout still defines a name #995/#1007 moved into neat-core. Every case runs
# the real guard over a temporary workspace, and the literal pattern checks
# compile the live pattern from scripts/lib/rust-ownership.sh (AGENTS.md oracle
# rule 4), never a private copy of it.

setup() {
  GUARD="${BATS_TEST_DIRNAME}/../../scripts/check-backprop-ownership.sh"
  LIB="${BATS_TEST_DIRNAME}/../../scripts/lib/rust-ownership.sh"
  INVENTORY="${BATS_TEST_DIRNAME}/../../scripts/check-compaction-ownership.sh"
  FAMILY="${BATS_TEST_TMPDIR}/family"
  mkdir -p "$FAMILY"
  # The ONE definition of the Rust definition pattern is the helper's
  # rust_definition_ere; the literal checks below compile it from here.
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

# Count the `path:line: name` hit lines in $output.
hit_count() {
  printf '%s\n' "$output" | grep -c -E '^[^ :]+:[0-9]+: [A-Za-z_][A-Za-z0-9_]*$' || true
}

# --- The contract over a workspace ------------------------------------------

@test "a complete family that defines none of the names passes" {
  make_family
  put NEAT-AI-Backpropagation/backpropagation/src/lib.rs 'pub fn train() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS"* ]]
  [[ "$output" == *"does not prove training outputs are unchanged"* ]]
  [ "$(hit_count)" -eq 0 ]
}

@test "pub struct PropagateLayout in a checkout fails and reports its line" {
  make_family
  put NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs \
    'use neat_core::creature::CreatureExport;' \
    '' \
    'pub struct PropagateLayout {' \
    '    pub neuron_count: usize,' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs:3: PropagateLayout"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "a learn_one test helper inside mod tests fails" {
  make_family
  put NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs \
    'pub fn kept() {}' \
    '' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    use super::*;' \
    '' \
    '    fn learn_one(json: &str, input: f32, target: f32) -> f32 {' \
    '        0.0' \
    '    }' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs:7: learn_one"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "imports, calls, comments and longer names pass" {
  make_family
  put NEAT-AI-Lamarck/lamarck/src/tags.rs \
    'use neat_core::{format_g, PropagateLayout};' \
    'pub use neat_core::propagate_layout::select_sparse;' \
    'use neat_core::float_format::trim_trailing_zeros_and_dot as trim;' \
    '' \
    '// fn format_g(v: f64, prec: usize) -> String {' \
    '/// pub struct PropagateLayout {' \
    '//! fn learn_one(json: &str)' \
    '/* fn split_numbers(dump: &str) */' \
    '/*' \
    ' * pub fn select_sparse(' \
    ' /* nested */' \
    'fn format_g(v: f64) -> String {' \
    ' */' \
    'pub fn tag(x: f64) -> String {' \
    '    let layout: PropagateLayout = PropagateLayout::from_creature(&c);' \
    '    let note = "fn format_g(";' \
    '    format_g(x, 6)' \
    '}' \
    '' \
    'impl std::fmt::Debug for PropagateLayout {}' \
    'struct PropagateLayoutCache;' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    fn format_g_matches_awk_style_sigfigs() {}' \
    '    fn learn_one_epoch() {}' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
}

@test "every owned name is rejected in every definition form" {
  make_family
  local name forms count=0
  while IFS= read -r name; do
    count=$((count + 1))
    put NEAT-AI-Forests/forests/src/moved.rs \
      "fn $name(" \
      "pub fn $name(" \
      "pub(crate) fn $name<T>(" \
      "pub(super) const fn $name(" \
      "    pub async fn $name(" \
      "unsafe fn $name(" \
      "pub extern \"C\" fn $name(" \
      "#[inline] pub fn $name(" \
      "pub struct $name {" \
      "pub(crate) struct $name;" \
      "enum $name {" \
      "pub type $name = u8;" \
      "const $name: u8 = 0;" \
      "static mut $name: u8 = 0;" \
      "pub trait $name {" \
      "mod $name;"
    forms=16
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [ "$(hit_count)" -eq "$forms" ]
    local line
    for line in $(seq 1 "$forms"); do
      [[ "$output" == *"NEAT-AI-Forests/forests/src/moved.rs:$line: $name"* ]]
    done
  done < <(bash "$GUARD" --list-owned-symbols)
  [ "$count" -gt 0 ]
}

@test "a definition after a comment, string or char literal is still rejected" {
  make_family
  put NEAT-AI-Ockham/ockham/src/edge.rs \
    '/* note */ pub fn format_g(v: f64) -> String {' \
    'let glob = "src/*.rs";' \
    'fn select_sparse() {}' \
    'let raw = r#"a " /* b"#;' \
    'fn split_numbers() {}' \
    "let pair = ('\"', \"/*\");" \
    'fn trim_trailing_zeros_and_dot() {}' \
    '/* outer /* inner */ still a comment */ struct PropagateLayout;' \
    "fn f<'a>(x: &'a str) {} // a lifetime is no char literal" \
    'fn learn_one() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:1: format_g"* ]]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:3: select_sparse"* ]]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:5: split_numbers"* ]]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:7: trim_trailing_zeros_and_dot"* ]]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:8: PropagateLayout"* ]]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/edge.rs:10: learn_one"* ]]
  [ "$(hit_count)" -eq 6 ]
}

@test "a definition after a multi-line nested block comment closes is rejected" {
  make_family
  put NEAT-AI-Rebase/rebase/src/note.rs \
    '/*' \
    'pub fn format_g() {}' \
    '/* nested */' \
    'fn select_sparse() {}' \
    '*/' \
    'fn learn_one() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Rebase/rebase/src/note.rs:6: learn_one"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "target, .git and non-Rust files are not scanned" {
  make_family
  put NEAT-AI-Forests/target/debug/build/forests-1/out/generated.rs 'pub fn format_g() {}'
  put NEAT-AI-Forests/forests/target/release/copy.rs 'pub struct PropagateLayout;'
  put NEAT-AI-Forests/.git/hooks/copy.rs 'fn select_sparse() {}'
  put NEAT-AI-Forests/README.md 'pub fn format_g(v: f64) -> String {'
  put NEAT-AI-Forests/forests/src/old.rs.txt 'fn learn_one() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
}

@test "a missing checkout fails, is named, and does not hide a definition elsewhere" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Lamarck"
  put NEAT-AI-Backpropagation/backpropagation/src/tags.rs 'fn format_g(v: f64, prec: usize) -> String {'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Lamarck: missing checkout"* ]]
  [[ "$output" == *"NEAT-AI-Backpropagation/backpropagation/src/tags.rs:1: format_g"* ]]
}

@test "a missing checkout alone fails" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-scorer"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-scorer: missing checkout"* ]]
}

@test "an unreadable Rust file fails closed rather than passing" {
  if [ "$(id -u)" -eq 0 ]; then
    skip "root reads every file, so an unreadable file cannot be built"
  fi
  make_family
  put NEAT-AI-Ockham/ockham/src/locked.rs 'fn format_g() {}'
  chmod 000 "$FAMILY/NEAT-AI-Ockham/ockham/src/locked.rs"
  run bash "$GUARD" --workspace "$FAMILY"
  chmod 644 "$FAMILY/NEAT-AI-Ockham/ockham/src/locked.rs"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham: cannot scan"* ]]
}

# --- Usage errors ------------------------------------------------------------

@test "no arguments is a usage error" {
  run bash "$GUARD"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-backprop-ownership.sh --workspace DIR"* ]]
}

@test "--workspace pointing at a non-directory is a usage error" {
  printf 'not a directory\n' >"$BATS_TEST_TMPDIR/file"
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/file"
  [ "$status" -eq 2 ]
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/absent"
  [ "$status" -eq 2 ]
  run bash "$GUARD" --workspace
  [ "$status" -eq 2 ]
  make_family
  run bash "$GUARD" --workspace "$FAMILY" extra
  [ "$status" -eq 2 ]
}

# --- The policy lists ----------------------------------------------------------

@test "--list-owned-symbols prints the six names neat-core owns since #1007" {
  run bash "$GUARD" --list-owned-symbols
  [ "$status" -eq 0 ]
  [ "$output" = "$(printf '%s\n' PropagateLayout select_sparse learn_one split_numbers \
    format_g trim_trailing_zeros_and_dot)" ]
}

@test "--list-checkouts is the compaction guard's inventory minus NEAT-AI-core" {
  run bash "$GUARD" --list-checkouts
  [ "$status" -eq 0 ]
  local expected
  expected="$(bash "$INVENTORY" --list-checkouts | grep -v -x NEAT-AI-core)"
  [ -n "$expected" ]
  [ "$output" = "$expected" ]
  [[ $'\n'"$output"$'\n' == *$'\n'NEAT-AI-Backpropagation$'\n'* ]]
  [[ $'\n'"$output"$'\n' == *$'\n'NEAT-AI-Lamarck$'\n'* ]]
  [[ $'\n'"$output"$'\n' != *$'\n'NEAT-AI-core$'\n'* ]]
}

# --- The live pattern can fail: known-bad and known-good literals ----------------

@test "the live definition pattern matches definitions of an owned name" {
  local re bad
  re="$(rust_definition_ere format_g PropagateLayout)"
  for bad in \
    'fn format_g(v: f64, prec: usize) -> String {' \
    'pub fn format_g(' \
    '    pub(crate) fn format_g(' \
    'pub(super) unsafe fn format_g(' \
    'pub(in crate::tags) const fn format_g(' \
    'async fn format_g(' \
    'pub struct PropagateLayout {' \
    'pub struct PropagateLayout<'"'"'a> {' \
    'struct PropagateLayout;' \
    'pub type PropagateLayout = neat_core::PropagateLayout;' \
    'pub mod format_g;' \
    'static format_g: u8 = 0;'
  do
    printf '%s\n' "$bad" | grep -Eq -e "$re" || {
      echo "pattern failed to match the definition: $bad" >&2
      false
    }
  done
}

@test "the live definition pattern ignores imports, calls, comments and longer names" {
  local re good
  re="$(rust_definition_ere format_g PropagateLayout)"
  for good in \
    'use neat_core::format_g;' \
    'use neat_core::{format_g, PropagateLayout};' \
    '    format_g(x, 6)' \
    'let s = format_g(x, 6);' \
    '// fn format_g(v: f64) -> String {' \
    '/// pub struct PropagateLayout {' \
    'fn format_g_matches_awk_style_sigfigs() {' \
    'pub fn my_format_g(' \
    'pub struct PropagateLayouts;' \
    'impl PropagateLayout {' \
    'let fn_format_g = 1;'
  do
    if printf '%s\n' "$good" | grep -Eq -e "$re"; then
      echo "pattern wrongly matched: $good" >&2
      false
    fi
  done
}

@test "an empty or non-identifier policy fails loud instead of matching nothing" {
  run rust_definition_ere
  [ "$status" -eq 2 ]
  run rust_definition_ere 'format_g|.*'
  [ "$status" -eq 2 ]
  make_family
  run bash -c 'source "$1"; rust_ownership_main -- --workspace "$2"' _ "$LIB" "$FAMILY"
  [ "$status" -eq 2 ]
}
