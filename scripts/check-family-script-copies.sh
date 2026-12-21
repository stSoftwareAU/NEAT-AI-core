#!/usr/bin/env bash
# Bounded canonical-copy and retired-script check for #1001 (Issue #1027) and
# the family Deno pin (Issue #1059).
# No network or mutations.
# Usage: check-family-script-copies.sh --workspace DIR
# Exit 0: every expected copy matches core byte for byte and no retired file is
# present; 1: blocked; 2: usage/dependency error.
# --list-copies / --list-retired / --list-checkouts print policy, not
# acceptance evidence.
# Contract: README "Canonical family scripts (Issue #1001)".
set -euo pipefail

# Expected copies, from the #1001 inventory: "<repository> <path>", where <path>
# is both the sibling's copy and the canonical file in this repository.
# Predict's spell-check.sh is a variant and stays off this list until Predict
# decides whether to adopt the canonical copy.
EXPECTED_COPIES=(
  'NEAT-AI-Backpropagation scripts/spell-check.sh'
  'NEAT-AI-Forests scripts/spell-check.sh'
  'NEAT-AI-Lamarck scripts/spell-check.sh'
  'NEAT-AI-Ockham scripts/spell-check.sh'
  'NEAT-AI-scorer scripts/spell-check.sh'
  'NEAT-AI-Forests scripts/auto-version.sh'
  'NEAT-AI-Ockham scripts/auto-version.sh'
  'NEAT-AI-Rebase scripts/auto-version.sh'
  'NEAT-AI-Refinery scripts/auto-version.sh'
  'NEAT-AI-Backpropagation scripts/auto-version.sh'
  'NEAT-AI-Lamarck scripts/auto-version.sh'
  'NEAT-AI-Forests scripts/test-build-cleanup.sh'
  'NEAT-AI-Lamarck scripts/test-build-cleanup.sh'
  # Issue #1059: the family Deno pin and its one checker. The siblings'
  # deno-pin-sync workflow refreshes these from core on every PR.
  'NEAT-AI .deno-version'
  'NEAT-AI scripts/check-deno-pin.sh'
  'NEAT-AI-Examples .deno-version'
  'NEAT-AI-Examples scripts/check-deno-pin.sh'
  'NEAT-AI-Explore .deno-version'
  'NEAT-AI-Explore scripts/check-deno-pin.sh'
  'NEAT-AI-Lamarck .deno-version'
  'NEAT-AI-Lamarck scripts/check-deno-pin.sh'
  'NEAT-AI-Refinery .deno-version'
  'NEAT-AI-Refinery scripts/check-deno-pin.sh'
)
# Files a canonical copy replaces: "<repository> <path>". The bump scripts give
# way to the shared auto-version.sh (#1001); the Deno pin checks give way to
# the shared check-deno-pin.sh (#1059).
RETIRED_FILES=(
  'NEAT-AI-Lamarck scripts/bump-lamarck-version.sh'
  'NEAT-AI-Backpropagation scripts/bump-backpropagation-version.sh'
  'NEAT-AI test/ci/DenoVersionPin.ts'
  'NEAT-AI-Lamarck scripts/check-workflow-deno-pin.sh'
  'NEAT-AI-Lamarck scripts/test-check-workflow-deno-pin.sh'
)

usage() {
  echo 'Usage: check-family-script-copies.sh --workspace DIR'
  echo '       check-family-script-copies.sh --list-copies | --list-retired | --list-checkouts'
}

# The checkouts are every repository the two lists name, so they have no third
# definition to drift from.
list_checkouts() {
  local entry
  for entry in "${EXPECTED_COPIES[@]}" "${RETIRED_FILES[@]}"; do
    printf '%s\n' "${entry%% *}"
  done | sort -u
}

if [[ $# -eq 1 ]]; then
  case "$1" in
    --list-copies) printf '%s\n' "${EXPECTED_COPIES[@]}"; exit 0 ;;
    --list-retired) printf '%s\n' "${RETIRED_FILES[@]}"; exit 0 ;;
    --list-checkouts) list_checkouts; exit 0 ;;
    -h | --help) usage; exit 0 ;;
  esac
fi
if [[ $# -ne 2 || "$1" != --workspace || ! -d "$2" ]]; then
  usage >&2
  exit 2
fi
command -v git >/dev/null || { echo 'git is required' >&2; exit 2; }
workspace="$(cd "$2" && pwd -P)"
core="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

# The canonical side must exist, or every comparison below is meaningless.
for entry in "${EXPECTED_COPIES[@]}"; do
  path="${entry#* }"
  if [[ -L "$core/$path" || ! -f "$core/$path" ]]; then
    echo "canonical copy missing from this repository: $path" >&2
    exit 2
  fi
done

blocked=0
mapfile -t checkouts < <(list_checkouts)
for repo in "${checkouts[@]}"; do
  checkout="$workspace/$repo"
  if [[ ! -d "$checkout" ]]; then
    echo "BLOCKED $repo: missing checkout"
    blocked=1
    continue
  fi
  actual="$(cd "$checkout" && pwd -P)"
  root="$(git -C "$checkout" rev-parse --show-toplevel 2>/dev/null)" || root=''
  if [[ -z "$root" || "$root" != "$actual" ]]; then
    echo "BLOCKED $repo: not a checkout root"
    blocked=1
    continue
  fi
  revision="$(git -C "$checkout" rev-parse --verify HEAD 2>/dev/null)" || revision=''
  if [[ -z "$revision" ]]; then
    echo "BLOCKED $repo: no committed HEAD"
    blocked=1
    continue
  fi
  echo "CHECK $repo $revision"

  # Check HEAD as well as disk: an uncommitted re-copy or deletion cannot
  # establish what a sibling has landed, and an untracked or edited file on
  # disk is still a copy that differs.
  for entry in "${EXPECTED_COPIES[@]}"; do
    [[ "${entry%% *}" == "$repo" ]] || continue
    path="${entry#* }"
    canonical="$core/$path"
    file="$checkout/$path"
    # Blob ids are hashes of the raw bytes, so equal ids mean equal bytes.
    # --no-filters keeps the sibling's attributes from rewriting either side.
    want="$(git -C "$checkout" hash-object --no-filters -- "$canonical")" || {
      echo "BLOCKED $repo: cannot hash canonical $path"
      blocked=1
      continue
    }
    if [[ -L "$file" ]]; then
      # A link is not a byte-for-byte copy, whatever it points at.
      echo "BLOCKED differing copy $repo/$path (working tree: a symlink)"
      blocked=1
    elif [[ ! -e "$file" ]]; then
      echo "BLOCKED missing copy $repo/$path (working tree)"
      blocked=1
    elif [[ ! -f "$file" ]]; then
      echo "BLOCKED differing copy $repo/$path (working tree: not a regular file)"
      blocked=1
    else
      have="$(git -C "$checkout" hash-object --no-filters -- "$file")" || have=''
      if [[ -z "$have" ]]; then
        echo "BLOCKED $repo: cannot read $path"
        blocked=1
      elif [[ "$have" != "$want" ]]; then
        echo "BLOCKED differing copy $repo/$path (working tree)"
        blocked=1
      fi
    fi
    tree="$(git -C "$checkout" ls-tree HEAD -- "$path")" || {
      echo "BLOCKED $repo: cannot inspect committed $path"
      blocked=1
      continue
    }
    if [[ -z "$tree" ]]; then
      echo "BLOCKED missing copy $repo/$path (HEAD)"
      blocked=1
    else
      # "<mode> <type> <object>\t<path>": only a regular-file blob is a copy.
      read -r mode kind object _ <<<"$tree"
      if [[ "$kind" != blob || "$mode" == 120000 || "$object" != "$want" ]]; then
        echo "BLOCKED differing copy $repo/$path (HEAD)"
        blocked=1
      fi
    fi
  done

  for entry in "${RETIRED_FILES[@]}"; do
    [[ "${entry%% *}" == "$repo" ]] || continue
    path="${entry#* }"
    tracked="$(git -C "$checkout" ls-tree --name-only HEAD -- "$path")" || {
      echo "BLOCKED $repo: cannot inspect committed $path"
      blocked=1
      continue
    }
    if [[ -e "$checkout/$path" || -L "$checkout/$path" || -n "$tracked" ]]; then
      echo "BLOCKED retired script $repo/$path"
      blocked=1
    fi
  done
done

if [[ "$blocked" -ne 0 ]]; then
  echo 'BLOCKED: a family checkout lacks a canonical copy, carries a differing one, or still carries a retired file.'
  exit 1
fi
echo 'PASS: every expected copy matches NEAT-AI-core byte for byte and no retired file remains.'
echo "This does not check each sibling's family-sync configuration."
