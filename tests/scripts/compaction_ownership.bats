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
  [[ "$output" == *"bounded retired-path check passed"* ]]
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
