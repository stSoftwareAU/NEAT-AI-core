#!/usr/bin/env bash
# Bounded ownership check for #999: fails while a NEAT-AI family checkout still
# defines a name neat_core::incumbent or neat_cli::scorer owns since #1019. No
# network or mutations.
# Usage: check-incumbent-scorer-ownership.sh --workspace DIR
# Exit 0: no definition found; 1: a definition found, or a checkout missing or
# unscannable; 2: usage/dependency error.
# --list-checkouts / --list-owned-symbols print policy, not acceptance evidence.
# Contract: docs/research/incumbent-scorer-ownership-gate.md. The matcher, the
# scan and the CLI live once in scripts/lib/rust-ownership.sh.
set -euo pipefail

# neat_core::incumbent (creatures_equivalent, load_incumbent) and
# neat_cli::scorer (parse_scorer_output). A definition inside
# `#[cfg(test)] mod tests` counts as well. There are no retired paths: each
# trainer's incumbent.rs, scorer.rs and fixtures.rs keep its own policy.
OWNED_SYMBOLS=(creatures_equivalent load_incumbent parse_scorer_output)

# shellcheck source=scripts/lib/rust-ownership.sh
# CI checks this helper separately rather than following external sources.
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib/rust-ownership.sh"

rust_ownership_main "${OWNED_SYMBOLS[@]}" -- "$@"
