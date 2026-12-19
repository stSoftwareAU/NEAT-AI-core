#!/usr/bin/env bats
# Issue #1022 — scripts/check-incumbent-scorer-ownership.sh fails while a
# NEAT-AI family checkout still defines creatures_equivalent, load_incumbent or
# parse_scorer_output, which neat_core::incumbent and neat_cli::scorer own since
# #1019. Every case runs the real check over a temporary workspace, through the
# one matcher in scripts/lib/rust-ownership.sh; the literal pattern case
# compiles that live pattern (AGENTS.md oracle rule 4), never a private copy.

setup() {
  GUARD="${BATS_TEST_DIRNAME}/../../scripts/check-incumbent-scorer-ownership.sh"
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

# Count the `path:line: name` hit lines in $output.
hit_count() {
  printf '%s\n' "$output" | grep -c -E '^[^ :]+:[0-9]+: [A-Za-z_][A-Za-z0-9_]*$' || true
}

# --- The contract over a workspace ------------------------------------------

@test "pub fn creatures_equivalent in a checkout fails and reports its line" {
  make_family
  put NEAT-AI-Forests/forests/src/incumbent.rs \
    'use neat_core::creature::CreatureExport;' \
    '' \
    'pub fn creatures_equivalent(a: &CreatureExport, b: &CreatureExport) -> Result<(), String> {' \
    '    Ok(())' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests/forests/src/incumbent.rs:3: creatures_equivalent"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "pub(crate) fn parse_scorer_output in a checkout fails and reports its line" {
  make_family
  put NEAT-AI-Rebase/rebase/src/scorer.rs \
    'pub(crate) fn parse_scorer_output(stdout: &str) -> Result<(), ScorerError> {' \
    '    Ok(())' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Rebase/rebase/src/scorer.rs:1: parse_scorer_output"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "a load_incumbent helper inside mod tests fails" {
  make_family
  put NEAT-AI-Ockham/ockham/src/baseline.rs \
    'pub fn kept() {}' \
    '' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    use super::*;' \
    '' \
    '    fn load_incumbent(path: &Path) -> Incumbent {' \
    '        unimplemented!()' \
    '    }' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Ockham/ockham/src/baseline.rs:7: load_incumbent"* ]]
  [ "$(hit_count)" -eq 1 ]
}

@test "imports, calls, comments and longer names pass" {
  make_family
  put NEAT-AI-Forests/forests/src/run.rs \
    'use neat_core::incumbent::{creatures_equivalent, load_incumbent};' \
    'use neat_cli::scorer::parse_scorer_output;' \
    '' \
    '// fn parse_scorer_output(stdout: &str) -> Result<(), ScorerError> {' \
    '/* The old copy, kept for the record:' \
    'pub fn load_incumbent(path: &Path) -> Result<Incumbent, IncumbentError> {' \
    '*/' \
    'pub fn start(p: &Path) -> Result<(), String> {' \
    '    let inc = load_incumbent(&p).map_err(|e| e.to_string())?;' \
    '    creatures_equivalent(&inc.creature, &inc.creature)?;' \
    '    let _ = parse_scorer_output("{}");' \
    '    Ok(())' \
    '}' \
    '#[cfg(test)]' \
    'mod tests {' \
    '    fn load_incumbent_refuses_a_malformed_creature() {}' \
    '}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
  [[ "$output" == *"PASS: no family checkout defines a name NEAT-AI-core owns"* ]]
}

@test "incumbent.rs, scorer.rs and fixtures.rs that keep only local policy pass" {
  make_family
  put NEAT-AI-Forests/forests/src/incumbent.rs \
    'pub use neat_core::incumbent::{load_incumbent, Incumbent};' \
    'pub fn check_trailing_output(inc: &Incumbent) -> Result<(), String> { Ok(()) }'
  put NEAT-AI-Forests/forests/src/scorer.rs \
    'pub use neat_cli::scorer::{parse_scorer_output, ScoreResult};' \
    'pub const RESERVED_FLAGS: &[&str] = &["--cohort"];'
  put NEAT-AI-Ockham/ockham/src/incumbent.rs 'pub fn refuse_frozen(c: &CreatureExport) {}'
  put NEAT-AI-Ockham/ockham/src/fixtures.rs 'pub use neat_core::fixtures::{neuron, synapse};'
  put NEAT-AI-Rebase/rebase/src/fixtures.rs 'pub fn judge_fixture() {}'
  put NEAT-AI-Lamarck/lamarck/src/scorer.rs 'pub fn validate_scores() {}'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [ "$(hit_count)" -eq 0 ]
  [[ "$output" != *"retired"* ]]
}

@test "the three names across two checkouts are all reported, in path and line order" {
  make_family
  put NEAT-AI-Rebase/rebase/src/scorer.rs 'pub fn parse_scorer_output(stdout: &str) {'
  put NEAT-AI-Ockham/ockham/src/incumbent.rs \
    'pub fn creatures_equivalent(a: &CreatureExport, b: &CreatureExport) -> Result<(), String> {' \
    '}' \
    'pub fn load_incumbent(path: &Path) -> Result<Incumbent, IncumbentError> {'
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [ "$output" = "$(printf '%s\n' \
    'NEAT-AI-Ockham/ockham/src/incumbent.rs:1: creatures_equivalent' \
    'NEAT-AI-Ockham/ockham/src/incumbent.rs:3: load_incumbent' \
    'NEAT-AI-Rebase/rebase/src/scorer.rs:1: parse_scorer_output' \
    'FAIL: a family checkout still defines a name NEAT-AI-core owns, or a checkout is missing or unscannable.')" ]
}

@test "a missing checkout fails and is named" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Rebase"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Rebase: missing checkout"* ]]
  [ "$(hit_count)" -eq 0 ]
}

# --- Usage errors ------------------------------------------------------------

@test "no arguments, or --workspace on a non-directory, is a usage error" {
  run bash "$GUARD"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-incumbent-scorer-ownership.sh --workspace DIR"* ]]
  printf 'not a directory\n' >"$BATS_TEST_TMPDIR/file"
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/file"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-incumbent-scorer-ownership.sh --workspace DIR"* ]]
}

# --- The policy lists ----------------------------------------------------------

@test "--list-owned-symbols prints the three names neat-core and neat-cli own" {
  run bash "$GUARD" --list-owned-symbols
  [ "$status" -eq 0 ]
  [ "$output" = "$(printf '%s\n' creatures_equivalent load_incumbent parse_scorer_output)" ]
}

@test "--list-checkouts is the compaction guard's inventory minus NEAT-AI-core" {
  run bash "$GUARD" --list-checkouts
  [ "$status" -eq 0 ]
  local expected
  expected="$(bash "$INVENTORY" --list-checkouts | grep -v -x NEAT-AI-core)"
  [ -n "$expected" ]
  [ "$output" = "$expected" ]
  [[ $'\n'"$output"$'\n' == *$'\n'NEAT-AI-Rebase$'\n'* ]]
  [[ $'\n'"$output"$'\n' != *$'\n'NEAT-AI-core$'\n'* ]]
}

@test "the live definition pattern matches the three names and nothing that only uses them" {
  local re line
  re="$(rust_definition_ere creatures_equivalent load_incumbent parse_scorer_output)"
  for line in \
    'pub fn creatures_equivalent(a: &CreatureExport' \
    'pub(crate) fn parse_scorer_output(stdout: &str)' \
    '    fn load_incumbent(path: &Path)'
  do
    printf '%s\n' "$line" | grep -Eq -e "$re" || {
      echo "pattern failed to match the definition: $line" >&2
      false
    }
  done
  for line in \
    'use neat_core::incumbent::{creatures_equivalent, load_incumbent};' \
    'use neat_cli::scorer::parse_scorer_output;' \
    '    let inc = load_incumbent(&p)?;' \
    'fn load_incumbent_refuses_a_malformed_creature() {'
  do
    if printf '%s\n' "$line" | grep -Eq -e "$re"; then
      echo "pattern wrongly matched: $line" >&2
      false
    fi
  done
}
