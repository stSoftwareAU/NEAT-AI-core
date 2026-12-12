#!/usr/bin/env bats

setup() {
  GUARD="${BATS_TEST_DIRNAME}/../../scripts/check-compaction-ownership.sh"
  FAMILY="${BATS_TEST_TMPDIR}/family"
  mkdir -p "$FAMILY"
}

make_family() {
  local repo
  while IFS= read -r repo; do
    mkdir -p "$FAMILY/$repo"
    git -C "$FAMILY/$repo" init -q
    git -C "$FAMILY/$repo" -c user.name=Test -c user.email=test@example.invalid \
      commit -q --allow-empty -m fixture
  done < <(bash "$GUARD" --list-checkouts)
}

@test "complete committed family without retired paths passes only the bounded guard" {
  make_family
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"retired-definition check passed"* ]]
  [[ "$output" == *"not family acceptance"* ]]
}

@test "a missing checkout fails closed and names the repository" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Forests"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests: missing checkout"* ]]
}

@test "an ordinary directory cannot masquerade as a checkout" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Forests/.git"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests: not a checkout root"* ]]
}

@test "an unborn checkout cannot establish inspected release source" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Forests"
  git init -q "$FAMILY/NEAT-AI-Forests"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI-Forests: no committed HEAD"* ]]
}

@test "one failing checkout does not hide later blockers" {
  make_family
  rm -rf "$FAMILY/NEAT-AI"
  mkdir -p "$FAMILY/NEAT-AI-scorer/src/compact"
  touch "$FAMILY/NEAT-AI-scorer/src/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"NEAT-AI: missing checkout"* ]]
  [[ "$output" == *"retired source NEAT-AI-scorer/src/compact/ConstantMerge.ts"* ]]
}

@test "every live retired path is rejected when reintroduced in a consumer" {
  make_family
  local path
  while IFS= read -r path; do
    mkdir -p "$FAMILY/NEAT-AI/${path%/*}"
    printf 'export function copiedAlgorithm() {}\n' > "$FAMILY/NEAT-AI/$path"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"retired source NEAT-AI/$path"* ]]
    rm "$FAMILY/NEAT-AI/$path"
  done < <(bash "$GUARD" --list-retired)
  # Independent sentinel: an accidentally emptied policy must not go green.
  mkdir -p "$FAMILY/NEAT-AI/src/compact"
  touch "$FAMILY/NEAT-AI/src/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired source NEAT-AI/src/compact/ConstantMerge.ts"* ]]
}

@test "a known retired source copied to another consumer is rejected" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI-Ockham/src/compact"
  touch "$FAMILY/NEAT-AI-Ockham/src/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired source NEAT-AI-Ockham/src/compact/ConstantMerge.ts"* ]]
}

@test "committed retired source remains a failure if absent from the working tree" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/src/compact"
  touch "$FAMILY/NEAT-AI/src/compact/ConstantMerge.ts"
  git -C "$FAMILY/NEAT-AI" add .
  git -C "$FAMILY/NEAT-AI" -c user.name=Test -c user.email=test@example.invalid \
    commit -q -m legacy
  rm "$FAMILY/NEAT-AI/src/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired source NEAT-AI/src/compact/ConstantMerge.ts"* ]]
}

@test "thin adapter paths and historical test fixtures are allowed" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/src/compact" "$FAMILY/NEAT-AI/test/compact"
  touch "$FAMILY/NEAT-AI/src/compact/CompactCreature.ts"
  touch "$FAMILY/NEAT-AI/src/compact/OrphanedNeuronCleanup.ts"
  touch "$FAMILY/NEAT-AI/test/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
}

@test "a broken symlink at a retired path is not treated as absent" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/src/compact"
  ln -s missing "$FAMILY/NEAT-AI/src/compact/ConstantMerge.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired source NEAT-AI/src/compact/ConstantMerge.ts"* ]]
}

commit_all() {
  git -C "$FAMILY/$1" add .
  git -C "$FAMILY/$1" -c user.name=Test -c user.email=test@example.invalid \
    commit -q -m "$2"
}

@test "every live retired symbol is rejected when defined at a new path" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/src/optimize"
  local name
  while IFS= read -r name; do
    printf 'export function %s(creature) {}\n' "$name" \
      > "$FAMILY/NEAT-AI/src/optimize/Moved.ts"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"retired definition NEAT-AI/src/optimize/Moved.ts:1"* ]]
    rm "$FAMILY/NEAT-AI/src/optimize/Moved.ts"
  done < <(bash "$GUARD" --list-retired-symbols)
  # Independent sentinel: an accidentally emptied policy must not go green.
  printf 'export function aggressivePrune(creature) {}\n' \
    > "$FAMILY/NEAT-AI/src/optimize/Moved.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/src/optimize/Moved.ts:1"* ]]
}

@test "a const arrow definition of a retired name is rejected" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf 'export const mergeRedundantConstants = (c) => c;\n' > "$FAMILY/NEAT-AI/lib/m.js"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/lib/m.js:1"* ]]
}

@test "indented async and generator definitions of retired names are rejected" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf 'namespace X {\n  async function pruneDeadSubgraphs(c) {}\n}\n' > "$FAMILY/NEAT-AI/lib/a.ts"
  printf 'function* foldConstants(c) {}\n' > "$FAMILY/NEAT-AI/lib/g.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/lib/a.ts:2"* ]]
  [[ "$output" == *"retired definition NEAT-AI/lib/g.ts:1"* ]]
}

@test "a committed definition deleted from the working tree is still rejected" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf 'export function removeBackwardSynapses(c) {}\n' > "$FAMILY/NEAT-AI/lib/old.ts"
  commit_all NEAT-AI legacy
  rm "$FAMILY/NEAT-AI/lib/old.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/lib/old.ts:1"* ]]
}

@test "thin adapters, comments, longer names, Rust and Markdown are allowed" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf 'import { aggressivePrune } from "./core.ts";\nexport const result = aggressivePrune(c);\n' \
    > "$FAMILY/NEAT-AI/lib/adapter.ts"
  printf '// function aggressivePrune was retired (#780)\n' > "$FAMILY/NEAT-AI/lib/note.ts"
  printf 'export function aggressivePruneReport() {}\n' > "$FAMILY/NEAT-AI/lib/report.ts"
  printf 'fn aggressive_prune() {}\n' > "$FAMILY/NEAT-AI/lib/prune.rs"
  printf 'export function aggressivePrune() {}\n' > "$FAMILY/NEAT-AI/lib/README.md"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
}

@test "a definition blocker does not hide a missing checkout elsewhere" {
  make_family
  rm -rf "$FAMILY/NEAT-AI-Forests"
  printf 'export function collapseConstantIf(c) {}\n' > "$FAMILY/NEAT-AI/moved.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/moved.ts:1"* ]]
  [[ "$output" == *"NEAT-AI-Forests: missing checkout"* ]]
}

@test "a retired declaration inside a block comment is allowed at a new path" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf '/*\nexport function aggressivePrune(creature) {}\n*/\n' > "$FAMILY/NEAT-AI/lib/note.ts"
  printf '/**\n * Retired:\nfunction foldConstants(c) {}\n */\nexport const x = 1;\n' > "$FAMILY/NEAT-AI/lib/doc.ts"
  commit_all NEAT-AI commented
  printf '/* a */ /* b\nconst mergeRedundantConstants = 1;\n*/\n' > "$FAMILY/NEAT-AI/lib/untracked.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
}

@test "a real definition after a closed block comment is still rejected" {
  make_family
  mkdir -p "$FAMILY/NEAT-AI/lib"
  printf '/*\nfunction aggressivePrune(c) {}\n*/\nexport function aggressivePrune(c) {}\n' \
    > "$FAMILY/NEAT-AI/lib/real.ts"
  printf '/* note */\nfunction foldConstants(c) {}\n' > "$FAMILY/NEAT-AI/lib/later.ts"
  printf 'const glob = "src/**/*.ts";\nfunction pruneDeadSubgraphs(c) {}\n' > "$FAMILY/NEAT-AI/lib/str.ts"
  commit_all NEAT-AI real
  printf '/* x */ \nconst computeConstantValues = 1;\n' > "$FAMILY/NEAT-AI/lib/new.ts"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"retired definition NEAT-AI/lib/real.ts:4"* ]]
  [[ "$output" != *"retired definition NEAT-AI/lib/real.ts:2"* ]]
  [[ "$output" == *"retired definition NEAT-AI/lib/later.ts:2"* ]]
  [[ "$output" == *"retired definition NEAT-AI/lib/str.ts:2"* ]]
  [[ "$output" == *"retired definition NEAT-AI/lib/new.ts:2"* ]]
}
