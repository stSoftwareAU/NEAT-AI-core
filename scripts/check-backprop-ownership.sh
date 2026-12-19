#!/usr/bin/env bash
# Bounded ownership check for #995: fails while a NEAT-AI family checkout still
# defines a name #995/#1007 moved into neat-core. No network or mutations.
# Usage: check-backprop-ownership.sh --workspace DIR
# Exit 0: no definition found; 1: a definition found, or a checkout missing or
# unscannable; 2: usage/dependency error.
# --list-checkouts / --list-owned-symbols print policy, not acceptance evidence.
# Contract: docs/research/backprop-ownership-gate.md. The matcher, the scan and
# the CLI live once in scripts/lib/rust-ownership.sh.
set -euo pipefail

# The per-creature learning primitives neat-core owns since #1007
# (propagate_layout, float_format). learn_one and split_numbers are test
# helpers, so a definition inside `#[cfg(test)] mod tests` counts as well.
OWNED_SYMBOLS=(
  PropagateLayout select_sparse learn_one split_numbers
  format_g trim_trailing_zeros_and_dot
)

# shellcheck source=scripts/lib/rust-ownership.sh
# CI checks this helper separately rather than following external sources.
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib/rust-ownership.sh"

rust_ownership_main "${OWNED_SYMBOLS[@]}" -- "$@"
