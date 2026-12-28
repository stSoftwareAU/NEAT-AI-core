#!/usr/bin/env bats
# Issue #1027: scripts/check-family-script-copies.sh fails while a family
# checkout's canonical copy differs from core, is missing, or while a retired
# helper is still present. Includes the Deno files from Issue #1059.
# Every fixture reads the policy
# through the script's --list-* options; no list is restated here.

setup() {
  CORE="${BATS_TEST_DIRNAME}/../.."
  GUARD="${CORE}/scripts/check-family-script-copies.sh"
  FAMILY="${BATS_TEST_TMPDIR}/family"
  mkdir -p "$FAMILY"
}

commit_all() {
  git -C "$FAMILY/$1" add -A
  git -C "$FAMILY/$1" -c user.name=Test -c user.email=test@example.invalid \
    commit -q --allow-empty -m "$2"
}

# Overwrite the first byte with a different one: same length, one byte apart.
drift_one_byte() {
  local byte=x
  [[ "$(head -c 1 "$1")" != x ]] || byte=y
  printf '%s' "$byte" | dd of="$1" bs=1 count=1 conv=notrunc 2>/dev/null
}

# A clean family: every checkout the policy names, each holding a committed
# byte-for-byte copy of every canonical script listed for it.
make_family() {
  local repo path
  while IFS= read -r repo; do
    git init -q "$FAMILY/$repo"
  done < <(bash "$GUARD" --list-checkouts)
  while read -r repo path; do
    mkdir -p "$FAMILY/$repo/$(dirname "$path")"
    cp "$CORE/$path" "$FAMILY/$repo/$path"
  done < <(bash "$GUARD" --list-copies)
  while read -r repo path; do
    mkdir -p "$FAMILY/$repo/$(dirname "$path")"
  done < <(bash "$GUARD" --list-retired)
  while IFS= read -r repo; do
    commit_all "$repo" fixture
  done < <(bash "$GUARD" --list-checkouts)
}

@test "the listings are the policy the check enforces: copies exist in core, retired files do not, checkouts are exactly their repositories" {
  local -a copies retired
  mapfile -t copies < <(bash "$GUARD" --list-copies)
  mapfile -t retired < <(bash "$GUARD" --list-retired)
  [ "${#copies[@]}" -ge 1 ]
  [ "${#retired[@]}" -ge 1 ]
  local entry repo path extra
  # Every copy is "<repository> <path>", and <path> is a canonical regular file
  # in this repository: that is what the sibling's copy is compared against.
  for entry in "${copies[@]}"; do
    read -r repo path extra <<<"$entry"
    [ -n "$repo" ]
    [ -n "$path" ]
    [ -z "$extra" ]
    [ -f "$CORE/$path" ]
    [ ! -L "$CORE/$path" ]
  done
  # Every retired file is "<repository> <path>", and core holds no such file.
  for entry in "${retired[@]}"; do
    read -r repo path extra <<<"$entry"
    [ -n "$repo" ]
    [ -n "$path" ]
    [ -z "$extra" ]
    [ ! -e "$CORE/$path" ]
  done
  # The checkouts are derived, not a third list: exactly the sorted, unique
  # repositories the other two listings name.
  local expected actual
  expected="$(printf '%s\n' "${copies[@]}" "${retired[@]}" | cut -d' ' -f1 | sort -u)"
  actual="$(bash "$GUARD" --list-checkouts)"
  [ "$actual" = "$expected" ]
}

@test "a clean family workspace passes" {
  make_family
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
  [[ "$output" != *"BLOCKED"* ]]
}

@test "a stale Deno pin is refused until it matches core" {
  make_family
  local pin="$FAMILY/NEAT-AI-Refinery/.deno-version"
  printf '2.9.8\n' > "$pin"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy NEAT-AI-Refinery/.deno-version (working tree)"* ]]
  cp "$CORE/.deno-version" "$pin"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
}

@test "a stale Deno checker is refused until it matches core" {
  make_family
  local checker="$FAMILY/NEAT-AI-Refinery/scripts/check-deno-pin.sh"
  cp "$CORE/scripts/check-deno-pin.sh" "$checker"
  drift_one_byte "$checker"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy NEAT-AI-Refinery/scripts/check-deno-pin.sh (working tree)"* ]]
  cp "$CORE/scripts/check-deno-pin.sh" "$checker"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
}

@test "the superseded Deno checker is refused until removed" {
  make_family
  local legacy="$FAMILY/NEAT-AI-Lamarck/scripts/check-workflow-deno-pin.sh"
  printf '#!/usr/bin/env bash\nexit 0\n' > "$legacy"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED retired script NEAT-AI-Lamarck/scripts/check-workflow-deno-pin.sh"* ]]
  rm "$legacy"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
}

@test "a committed stale Deno pin is refused even after an uncommitted refresh" {
  make_family
  local pin="$FAMILY/NEAT-AI-Refinery/.deno-version"
  printf '2.9.8\n' > "$pin"
  commit_all NEAT-AI-Refinery stale-pin
  cp "$CORE/.deno-version" "$pin"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy NEAT-AI-Refinery/.deno-version (HEAD)"* ]]
  [[ "$output" != *"differing copy NEAT-AI-Refinery/.deno-version (working tree)"* ]]
  commit_all NEAT-AI-Refinery refresh-pin
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
}

@test "multipurpose workflow tests and the Examples composite action remain allowed and untouched" {
  make_family
  local entry repo path
  local files=(
    'NEAT-AI-Examples .github/setup_deno_env_action_test.ts'
    'NEAT-AI-Examples .github/actions/setup-deno-env/action.yml'
    'NEAT-AI-Explore tests/workflow_setup_deno_consistency_test.ts'
    'NEAT-AI-Explore tests/workflow_helpers_test.ts'
  )
  for entry in "${files[@]}"; do
    read -r repo path <<<"$entry"
    mkdir -p "$FAMILY/$repo/$(dirname "$path")"
    printf 'unrelated contract\n' > "$FAMILY/$repo/$path"
  done
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 0 ]
  [[ "$output" == *"PASS: every expected copy matches NEAT-AI-core byte for byte"* ]]
  for entry in "${files[@]}"; do
    read -r repo path <<<"$entry"
    [ "$(cat "$FAMILY/$repo/$path")" = 'unrelated contract' ]
  done
}

@test "a one-byte drift in any expected copy fails and names the repository and the script" {
  make_family
  local repo path
  while read -r repo path; do
    drift_one_byte "$FAMILY/$repo/$path"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"BLOCKED differing copy $repo/$path (working tree)"* ]]
    cp "$CORE/$path" "$FAMILY/$repo/$path"
  done < <(bash "$GUARD" --list-copies)
}

@test "a committed drift fails even when the working tree matches core" {
  make_family
  local repo path
  read -r repo path < <(bash "$GUARD" --list-copies)
  drift_one_byte "$FAMILY/$repo/$path"
  commit_all "$repo" drift
  cp "$CORE/$path" "$FAMILY/$repo/$path"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy $repo/$path (HEAD)"* ]]
  [[ "$output" != *"differing copy $repo/$path (working tree)"* ]]
}

@test "a symlink to core is not a copy" {
  make_family
  local repo path
  read -r repo path < <(bash "$GUARD" --list-copies)
  rm "$FAMILY/$repo/$path"
  ln -s "$(cd "$CORE" && pwd -P)/$path" "$FAMILY/$repo/$path"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy $repo/$path (working tree: a symlink)"* ]]
}

@test "a missing expected copy fails and names the repository and the script" {
  make_family
  local repo path
  while read -r repo path; do
    rm "$FAMILY/$repo/$path"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"BLOCKED missing copy $repo/$path (working tree)"* ]]
    cp "$CORE/$path" "$FAMILY/$repo/$path"
  done < <(bash "$GUARD" --list-copies)
}

@test "an untracked copy on disk does not establish a committed one" {
  make_family
  local repo path
  read -r repo path < <(bash "$GUARD" --list-copies)
  git -C "$FAMILY/$repo" rm -q --cached -- "$path"
  git -C "$FAMILY/$repo" -c user.name=Test -c user.email=test@example.invalid \
    commit -q -m untrack
  [ -f "$FAMILY/$repo/$path" ]
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED missing copy $repo/$path (HEAD)"* ]]
}

@test "a retired bump script still present fails and names the repository and the file" {
  make_family
  local repo path
  while read -r repo path; do
    printf '#!/usr/bin/env bash\n' > "$FAMILY/$repo/$path"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"BLOCKED retired script $repo/$path"* ]]
    rm "$FAMILY/$repo/$path"
  done < <(bash "$GUARD" --list-retired)
}

@test "a committed retired bump script fails even when deleted from the working tree" {
  make_family
  local repo path
  read -r repo path < <(bash "$GUARD" --list-retired)
  printf '#!/usr/bin/env bash\n' > "$FAMILY/$repo/$path"
  commit_all "$repo" legacy
  rm "$FAMILY/$repo/$path"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED retired script $repo/$path"* ]]
}

@test "a missing checkout fails closed and names the repository" {
  make_family
  local repo
  while IFS= read -r repo; do
    mv "$FAMILY/$repo" "$BATS_TEST_TMPDIR/aside"
    run bash "$GUARD" --workspace "$FAMILY"
    [ "$status" -eq 1 ]
    [[ "$output" == *"BLOCKED $repo: missing checkout"* ]]
    mv "$BATS_TEST_TMPDIR/aside" "$FAMILY/$repo"
  done < <(bash "$GUARD" --list-checkouts)
}

@test "an ordinary directory cannot masquerade as a checkout" {
  make_family
  local repo
  read -r repo < <(bash "$GUARD" --list-checkouts)
  rm -rf "$FAMILY/$repo/.git"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED $repo: not a checkout root"* ]]
}

@test "an unborn checkout cannot establish what has landed" {
  make_family
  local repo
  read -r repo < <(bash "$GUARD" --list-checkouts)
  rm -rf "$FAMILY/$repo"
  git init -q "$FAMILY/$repo"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED $repo: no committed HEAD"* ]]
}

@test "several findings are all reported in one run" {
  make_family
  local -a copies retired
  mapfile -t copies < <(bash "$GUARD" --list-copies)
  mapfile -t retired < <(bash "$GUARD" --list-retired)
  [ "${#copies[@]}" -ge 2 ]
  local drift_repo drift_path gone_repo gone_path old_repo old_path repo absent=''
  read -r drift_repo drift_path <<<"${copies[0]}"
  read -r gone_repo gone_path <<<"${copies[${#copies[@]} - 1]}"
  read -r old_repo old_path <<<"${retired[0]}"
  # A checkout that none of the three other findings live in.
  while IFS= read -r repo; do
    if [[ "$repo" != "$drift_repo" && "$repo" != "$gone_repo" && "$repo" != "$old_repo" ]]; then
      absent="$repo"
      break
    fi
  done < <(bash "$GUARD" --list-checkouts)
  [ -n "$absent" ]
  drift_one_byte "$FAMILY/$drift_repo/$drift_path"
  rm "$FAMILY/$gone_repo/$gone_path"
  printf '#!/usr/bin/env bash\n' > "$FAMILY/$old_repo/$old_path"
  rm -rf "${FAMILY:?}/$absent"
  run bash "$GUARD" --workspace "$FAMILY"
  [ "$status" -eq 1 ]
  [[ "$output" == *"BLOCKED differing copy $drift_repo/$drift_path (working tree)"* ]]
  [[ "$output" == *"BLOCKED missing copy $gone_repo/$gone_path (working tree)"* ]]
  [[ "$output" == *"BLOCKED retired script $old_repo/$old_path"* ]]
  [[ "$output" == *"BLOCKED $absent: missing checkout"* ]]
}

@test "usage errors exit 2" {
  run bash "$GUARD"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage: check-family-script-copies.sh --workspace DIR"* ]]
  run bash "$GUARD" --workspace
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage:"* ]]
  run bash "$GUARD" --workspace "$BATS_TEST_TMPDIR/does-not-exist"
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage:"* ]]
  run bash "$GUARD" --list-everything
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage:"* ]]
  run bash "$GUARD" --workspace "$FAMILY" extra
  [ "$status" -eq 2 ]
  [[ "$output" == *"Usage:"* ]]
}
