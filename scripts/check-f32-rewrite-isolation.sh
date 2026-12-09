#!/usr/bin/env bash
# Compile a separate consumer: workspace feature unification would hide the very
# boundary this gate protects. The shared rewrite crate must not change f32 JSON
# input rounding by introducing neat-core's mandatory float_roundtrip feature.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir "$WORK/src"
cat >"$WORK/Cargo.toml" <<'TOML'
[package]
name = "f32-rewrite-isolation-probe"
version = "0.0.0"
edition = "2024"
[workspace]
[dependencies]
serde_json = "=1.0.157"
TOML
# Escape the checkout path as a TOML basic string.
CRATE_PATH="${ROOT//\\/\\\\}/neat-compact-f32"
CRATE_PATH="${CRATE_PATH//\"/\\\"}"
printf 'neat-compact-f32 = { path = "%s" }\n' "$CRATE_PATH" >>"$WORK/Cargo.toml"
cat >"$WORK/src/main.rs" <<'RS'
use neat_compact_f32 as _;

fn main() {
    // The decimal lies just above the f32 midpoint but rounds to that midpoint
    // in f64. Discovery's existing f64->f32 path rounds ties to even (1.0).
    // float_roundtrip instead parses directly to the next f32 (0x3f800001).
    let value: f32 = serde_json::from_str("1.0000000596046448").unwrap();
    assert_eq!(value.to_bits(), 1.0_f32.to_bits(), "shared rewrites changed consumer JSON rounding");
}
RS
# Seed the probe with the workspace lockfile so it resolves the exact versions
# the checkout already fetched. A fresh resolution refuses a version yanked
# since the lock was written (serde 1.0.229), which a locked build still allows.
cp "$ROOT/Cargo.lock" "$WORK/Cargo.lock"
# Reuse normal build artifacts; the temporary package itself is outside the core
# workspace, so Cargo cannot unify features with neat-core's serde_json.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cargo run --offline --quiet --manifest-path "$WORK/Cargo.toml"
# The reusable crate must stay dependency-free, even when all its features are
# enabled. Inspect Cargo's resolved graph rather than merely its manifest text.
TREE="$(cargo tree --offline --manifest-path "$ROOT/Cargo.toml" -p neat-compact-f32 --all-features --edges normal,build --prefix none)"
if [[ "$TREE" == *$'\n'* ]]; then
  printf 'The f32 rewrite crate must remain dependency-free:\n%s\n' "$TREE" >&2
  exit 1
fi
