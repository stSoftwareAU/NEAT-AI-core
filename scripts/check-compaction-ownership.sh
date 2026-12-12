#!/usr/bin/env bash
# Bounded retired-source and retired-definition check for #780. No network or mutations.
# Usage: check-compaction-ownership.sh --workspace DIR
# Exit 0: listed paths and definitions absent; 1: blocked; 2: usage/dependency error.
# --list-checkouts / --list-retired / --list-retired-symbols print policy, not
# acceptance evidence.
# Scope and release procedure: docs/research/compaction-ownership-gate.md.
set -euo pipefail

# Live inventory follows the fourteen repositories in the #776 source audit.
# The test harness consumes these exact lists, then exercises the live checker.
CHECKOUTS=(
  NEAT-AI NEAT-AI-Backpropagation NEAT-AI-Discovery NEAT-AI-Examples
  NEAT-AI-Explore NEAT-AI-Forests NEAT-AI-Lamarck NEAT-AI-Ockham
  NEAT-AI-Predict NEAT-AI-Rebase NEAT-AI-Refinery NEAT-AI-Snapshot
  NEAT-AI-core NEAT-AI-scorer
)
RETIRED_PATHS=(
  src/compact/AggressivePrune.ts
  src/compact/ParallelBridgeMerge.ts
  src/compact/IfCollapse.ts
  src/compact/SimplifyLargeWeights.ts
  src/compact/ConstantMerge.ts
  src/compact/RemoveBackwardSynapses.ts
  src/compact/ConstantFold.ts
  src/compact/DeadSubgraphPruning.ts
)
# Functions the eight retired files exported (read from NEAT-AI 7c9b2bc, the parent of the deletion commit).
RETIRED_SYMBOLS=(
  aggressivePrune mergeParallelBridges collapseConstantIf simplifyLargeWeights
  calculateWeightBiasPenalty mergeRedundantConstants removeBackwardSynapses
  foldConstants computeConstantValues pruneDeadSubgraphs pruneDeadSubgraphsInCreature
)

usage() {
  echo 'Usage: check-compaction-ownership.sh --workspace DIR'
  echo '       check-compaction-ownership.sh --list-checkouts | --list-retired | --list-retired-symbols'
}

if [[ $# -eq 1 ]]; then
  case "$1" in
    --list-checkouts) printf '%s\n' "${CHECKOUTS[@]}"; exit 0 ;;
    --list-retired) printf '%s\n' "${RETIRED_PATHS[@]}"; exit 0 ;;
    --list-retired-symbols) printf '%s\n' "${RETIRED_SYMBOLS[@]}"; exit 0 ;;
    -h | --help) usage; exit 0 ;;
  esac
fi
if [[ $# -ne 2 || "$1" != --workspace || ! -d "$2" ]]; then
  usage >&2
  exit 2
fi
command -v git >/dev/null || { echo 'git is required' >&2; exit 2; }
workspace="$(cd "$2" && pwd -P)"
blocked=0

# One ERE for a definition (function declaration or const/let/var binding) of a
# retired name at line start, in any file. Imports, calls, comments and longer
# names do not match.
names="$(printf '%s|' "${RETIRED_SYMBOLS[@]}")"
names="${names%|}"
tail='([^A-Za-z0-9_$]|$)'
pattern="^[[:space:]]*(export[[:space:]]+)?(default[[:space:]]+)?(async[[:space:]]+)?function[[:space:]]*\\*?[[:space:]]*($names)$tail"
pattern+="|^[[:space:]]*(export[[:space:]]+)?(const|let|var)[[:space:]]+($names)$tail"
globs=('*.ts' '*.tsx' '*.mts' '*.cts' '*.js' '*.mjs' '*.cjs' '*.jsx')

for repo in "${CHECKOUTS[@]}"; do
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
  tracked="$(git -C "$checkout" ls-tree --name-only HEAD -- "${RETIRED_PATHS[@]}")" || {
    echo "BLOCKED $repo: cannot inspect committed paths"
    blocked=1
    continue
  }
  # These TS implementations belong in no runtime consumer or copied core tree.
  # Check HEAD as well as disk: sparse checkout and uncommitted removal cannot
  # establish that a release has retired a file. Untracked reintroduction fails.
  for path in "${RETIRED_PATHS[@]}"; do
    if [[ -e "$checkout/$path" || -L "$checkout/$path" ||
      $'\n'"$tracked"$'\n' == *$'\n'"$path"$'\n'* ]]; then
      echo "BLOCKED retired source $repo/$path"
      blocked=1
    fi
  done
  # A retired algorithm moved to a new file keeps its name: scan the committed
  # tree and the working tree (including untracked files) for its definition.
  found=''
  scan_ok=1
  for mode in head tree; do
    status=0
    if [[ "$mode" == head ]]; then
      out="$(git -C "$checkout" grep -n -I -E -e "$pattern" HEAD -- "${globs[@]}")" || status=$?
      out="${out//$'\n'HEAD:/$'\n'}"
      out="${out#HEAD:}"
    else
      out="$(git -C "$checkout" grep -n -I -E --untracked -e "$pattern" -- "${globs[@]}")" || status=$?
    fi
    if [[ "$status" -gt 1 ]]; then
      scan_ok=0
    elif [[ -n "$out" ]]; then
      found+="$out"$'\n'
    fi
  done
  if [[ "$scan_ok" -eq 0 ]]; then
    echo "BLOCKED $repo: cannot scan for retired definitions"
    blocked=1
  fi
  if [[ -n "$found" ]]; then
    while IFS=: read -r path line _; do
      echo "BLOCKED retired definition $repo/$path:$line"
    done < <(printf '%s' "$found" | sort -u)
    blocked=1
  fi
done

if [[ "$blocked" -ne 0 ]]; then
  echo 'BLOCKED: retired-path or retired-definition ownership evidence is incomplete; migration acceptance remains open.'
  exit 1
fi
echo 'PASS: bounded retired-path and retired-definition check passed; this is not family acceptance.'
echo 'Review other source paths, thin adapters, releases, parity, scoring and performance separately.'
