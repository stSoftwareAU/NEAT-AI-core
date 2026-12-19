#!/usr/bin/env bash
# Bounded ownership check for #998: fails while a NEAT-AI family checkout still
# defines a cancel name neat-cli owns (#1012), or still has a trainer cancel.rs
# or log.rs that neat-cli replaced. No network or mutations.
# Usage: check-cancel-log-ownership.sh --workspace DIR
# Exit 0: no definition and no retired file found; 1: a definition or a retired
# file found, or a checkout missing or unscannable; 2: usage/dependency error.
# --list-checkouts / --list-owned-symbols / --list-retired print policy, not
# acceptance evidence.
# Contract: docs/research/cancel-log-ownership-gate.md. The matcher, the scan and
# the CLI live once in scripts/lib/rust-ownership.sh.
set -euo pipefail

# neat_cli::cancel (#1012). A definition inside `#[cfg(test)] mod tests` counts
# as well.
OWNED_SYMBOLS=(install_cancel_signals CancelToken FORCE_QUIT_EXIT_CODE)

# The trainer copies neat_cli::cancel and neat_cli::log replaced. Any of these
# that still exists is a hit, whatever it holds.
RETIRED_PATHS=(
  NEAT-AI-Forests/forests/src/cancel.rs NEAT-AI-Forests/forests/src/log.rs
  NEAT-AI-Ockham/ockham/src/cancel.rs NEAT-AI-Ockham/ockham/src/log.rs
  NEAT-AI-Lamarck/lamarck/src/cancel.rs NEAT-AI-Lamarck/lamarck/src/log.rs
)

# shellcheck source=scripts/lib/rust-ownership.sh
# CI checks this helper separately rather than following external sources.
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib/rust-ownership.sh"

rust_ownership_main "${OWNED_SYMBOLS[@]}" --retired "${RETIRED_PATHS[@]}" -- "$@"
