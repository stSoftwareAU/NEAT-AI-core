#!/usr/bin/env bats
# Tests for scripts/check-downstream-consumers.sh (Issue #644).
#
# "What" tests: a stub `cargo` records the consumer it ran in, its arguments
# and RUSTFLAGS, and fails on demand; the script is driven in --workspace mode
# against throwaway sibling directories, so no network, toolchain or real
# consumer is needed. The last two tests read the committed registry and the
# CI wiring — the gate only protects consumers it knows about and only if it
# runs.

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  SCRIPT="${REPO_ROOT}/scripts/check-downstream-consumers.sh"
  WORKFLOW="${REPO_ROOT}/.github/workflows/ci.yml"
  RULESET="${REPO_ROOT}/.github/rulesets/develop.json"
  WORK="$(mktemp -d)"
  CORE="$WORK/NEAT-AI-core"
  mkdir -p "$CORE/neat-core"
  printf '[package]\nname = "neat-core"\n' >"$CORE/neat-core/Cargo.toml"
  BIN="$WORK/bin"
  mkdir -p "$BIN"
  CARGO_LOG="$WORK/cargo.log"
  cat >"$BIN/cargo" <<'STUB'
#!/bin/bash
# consumer|arguments|RUSTFLAGS — and a compile error for consumers named in
# FAKE_CARGO_FAIL (space-separated).
if [[ "$1" == metadata ]]; then
  printf '{"target_directory":"%s/target"}\n' "$PWD"
  exit 0
fi
if [[ "$1" == check ]]; then
  target="${CARGO_TARGET_DIR:-$PWD/target}"
  mkdir -p "$target"
  printf 'compiled output' > "$target/object"
  printf '%s\n' "$target" > "$PWD/used-target"
fi
printf '%s|%s|%s\n' "$(basename "$PWD")" "$*" "${RUSTFLAGS-<unset>}" >>"$CARGO_LOG"
case " ${FAKE_CARGO_FAIL:-} " in
  *" $(basename "$PWD") "*)
    if [[ "${FAKE_CARGO_NO_ERROR_PREFIX:-}" == 1 ]]; then
      echo 'compiler terminated unexpectedly' >&2
    elif [[ "${CARGO_TERM_COLOR:-}" == always ]]; then
      printf '\033[31merror[E0616]: field neurons is private\033[0m\n' >&2
    else
      echo 'error[E0616]: field `neurons` of struct `CompiledNetwork` is private' >&2
    fi
    exit 101
    ;;
esac
exit 0
STUB
  chmod +x "$BIN/cargo"
  REGISTRY="$WORK/registry.txt"
  printf '# test registry\nstSoftwareAU/Alpha\nstSoftwareAU/Beta\n' >"$REGISTRY"
  for consumer in Alpha Beta; do
    mkdir -p "$WORK/$consumer"
    printf '[workspace]\nmembers = []\n' >"$WORK/$consumer/Cargo.toml"
  done
}

teardown() {
  rm -rf "$WORK"
}

# run_gate [VAR=value ...] — run the script in --workspace mode with the stub
# cargo first on PATH and any extra environment the test needs.
run_gate() {
  run env PATH="$BIN:$PATH" CARGO_LOG="$CARGO_LOG" "$@" \
    "$SCRIPT" --registry "$REGISTRY" --core "$CORE" --workspace "$WORK"
}

@test "every registered consumer is compiled in its own checkout and the gate passes" {
  run_gate
  [ "$status" -eq 0 ]
  [[ "$output" == *"✅ stSoftwareAU/Alpha compiles"* ]]
  [[ "$output" == *"✅ stSoftwareAU/Beta compiles"* ]]
  [[ "$output" == *"all 2 registered consumers compile"* ]]
  [ "$(wc -l <"$CARGO_LOG" | tr -d ' ')" -eq 2 ]
  grep -q '^Alpha|check --workspace --all-targets|' "$CARGO_LOG"
  grep -q '^Beta|check --workspace --all-targets|' "$CARGO_LOG"
}

@test "a consumer that stops compiling fails the gate by name and cites the three-phase flow" {
  run_gate FAKE_CARGO_FAIL=Beta
  [ "$status" -eq 1 ]
  [[ "$output" == *"❌ stSoftwareAU/Beta no longer compiles"* ]]
  [[ "$output" == *"E0616"* ]]
  [[ "$output" == *"1 of 2 registered consumers broke"* ]]
  [[ "$output" == *"three-phase flow"* ]]
  [[ "$output" == *"✅ stSoftwareAU/Alpha compiles"* ]]
}

@test "every consumer is checked even after the first one fails" {
  run_gate FAKE_CARGO_FAIL="Alpha Beta"
  [ "$status" -eq 1 ]
  [[ "$output" == *"❌ stSoftwareAU/Alpha no longer compiles"* ]]
  [[ "$output" == *"❌ stSoftwareAU/Beta no longer compiles"* ]]
  [[ "$output" == *"2 of 2 registered consumers broke"* ]]
  [ "$(wc -l <"$CARGO_LOG" | tr -d ' ')" -eq 2 ]
}

@test "forced cargo colour does not hide compiler errors or stop the remaining consumers" {
  run_gate CARGO_TERM_COLOR=always FAKE_CARGO_FAIL="Alpha Beta"
  [ "$status" -eq 1 ]
  [[ "$output" == *"E0616"* ]]
  [[ "$output" == *"❌ stSoftwareAU/Beta no longer compiles"* ]]
  [[ "$output" == *"2 of 2 registered consumers broke"* ]]
}

@test "a failed command without an error prefix still reports its diagnostic and continues" {
  run_gate FAKE_CARGO_NO_ERROR_PREFIX=1 FAKE_CARGO_FAIL=Alpha
  [ "$status" -eq 1 ]
  [[ "$output" == *"compiler terminated unexpectedly"* ]]
  [[ "$output" == *"✅ stSoftwareAU/Beta compiles"* ]]
  [[ "$output" == *"1 of 2 registered consumers broke"* ]]
}

@test "RUSTFLAGS from the environment never reach a consumer build" {
  # -D warnings would turn a phase-1 #[deprecated], or a warning the consumer
  # already carries, into a failed gate; only "does not compile" may fail it.
  run_gate RUSTFLAGS="-D warnings"
  [ "$status" -eq 0 ]
  grep -q '|<unset>$' "$CARGO_LOG"
  ! grep -q -- '-D warnings' "$CARGO_LOG"
}

@test "a registered consumer missing from the workspace fails the gate by name" {
  rm -rf "$WORK/Beta"
  run_gate
  [ "$status" -eq 1 ]
  [[ "$output" == *"❌ stSoftwareAU/Beta: no checkout"* ]]
  [[ "$output" == *"missing from workspace"* ]]
  # The consumer that is present is still compiled.
  grep -q '^Alpha|' "$CARGO_LOG"
}

@test "a malformed registry line is a usage error" {
  printf 'stSoftwareAU/Alpha\nnot-a-repo\n' >"$REGISTRY"
  run_gate
  [ "$status" -eq 2 ]
  [[ "$output" == *"expected owner/name, got 'not-a-repo'"* ]]
  [ ! -f "$CARGO_LOG" ]
}

@test "an empty registry is a usage error, not a green gate" {
  printf '# nothing registered\n\n' >"$REGISTRY"
  run_gate
  [ "$status" -eq 2 ]
  [[ "$output" == *"lists no consumers"* ]]
}

@test "a duplicate registry entry is a usage error" {
  printf 'stSoftwareAU/Alpha\nstSoftwareAU/Alpha\n' >"$REGISTRY"
  run_gate
  [ "$status" -eq 2 ]
  [[ "$output" == *"duplicate entry"* ]]
}

@test "the workspace's NEAT-AI-core must be the core under test" {
  local other="$WORK/elsewhere/NEAT-AI-core"
  mkdir -p "$other/neat-core"
  printf '[package]\nname = "neat-core"\n' >"$other/neat-core/Cargo.toml"
  run env PATH="$BIN:$PATH" CARGO_LOG="$CARGO_LOG" \
    "$SCRIPT" --registry "$REGISTRY" --core "$other" --workspace "$WORK"
  [ "$status" -eq 2 ]
  [[ "$output" == *"must be the core under test"* ]]
  [ ! -f "$CARGO_LOG" ]
}

@test "--list validates the committed registry, which names every path-dependency consumer" {
  run "$SCRIPT" --list
  [ "$status" -eq 0 ]
  local line
  while IFS= read -r line; do
    [[ "$line" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]
  done <<<"$output"
  # The consumer whose break takes the production fleet down.
  [[ "$output" == *"stSoftwareAU/NEAT-AI-scorer"* ]]
}

@test "ci.yml runs the downstream gate unconditionally on every pull request, read-only" {
  require_python3
  run python3 - "$WORKFLOW" <<'PY'
import sys

import yaml

data = yaml.safe_load(open(sys.argv[1]))
job = (data.get("jobs") or {}).get("downstream-consumers")
assert job is not None, "no downstream-consumers job"
# The one condition allowed is the draft guard: draft PRs skip CI and it runs
# once the PR is marked ready (owner, 2026-10-23, VibeCoder#4152).
DRAFT_GUARD = "github.event_name != 'pull_request' || !github.event.pull_request.draft"
assert job.get("if", DRAFT_GUARD) == DRAFT_GUARD, f"the gate must be unconditional, got if: {job['if']!r}"
runs = [s.get("run", "") for s in job.get("steps") or []]
assert any("check-downstream-consumers.sh" in r for r in runs), runs
print(job["name"])
PY
  [ "$status" -eq 0 ]
  run assert_job_least_privilege "$WORKFLOW" downstream-consumers
  [ "$status" -eq 0 ]
}

@test "the Develop ruleset requires the downstream gate" {
  require_python3
  run python3 - "$WORKFLOW" "$RULESET" <<'PY'
import json
import sys

import yaml

name = yaml.safe_load(open(sys.argv[1]))["jobs"]["downstream-consumers"]["name"]
ruleset = json.load(open(sys.argv[2]))
contexts = {
    c["context"]
    for rule in ruleset["rules"]
    if rule["type"] == "required_status_checks"
    for c in rule["parameters"]["required_status_checks"]
}
assert name in contexts, f"{name!r} is not a required check; required: {sorted(contexts)}"
PY
  [ "$status" -eq 0 ]
}

# --- [patch] injection for git-tag-pinned consumers (Issue #681) -------------
#
# Once a consumer pins `neat-core = { git = …, tag = "v…" }` instead of taking
# the path dependency, the gate must still compile it against the *candidate*
# core. These tests use real git remotes on disk — reached through a
# `url.<base>.insteadOf` rewrite in a throwaway global git config — so the
# clone, the fetch and (in the first test) the compile are the real thing and
# nothing leaves the machine.

# A bare repository at $1 whose default branch is $2, built from the working
# tree at $3 with the tags named after it.
make_bare_repo() {
  local bare="$1" branch="$2" src="$3" tag
  shift 3
  git -C "$src" init -q
  git -C "$src" symbolic-ref HEAD "refs/heads/$branch"
  git -C "$src" add -A
  git -C "$src" -c user.email=fixture@example.com -c user.name=fixture \
    commit -q -m fixture
  for tag in "$@"; do
    git -C "$src" tag "$tag"
  done
  git clone -q --bare "$src" "$bare"
}

# Rewrite every family URL onto $WORK/remotes, for git and for cargo alike.
use_local_family_remotes() {
  mkdir -p "$WORK/remotes"
  export GIT_CONFIG_NOSYSTEM=1
  export GIT_CONFIG_GLOBAL="$WORK/gitconfig"
  cat >"$GIT_CONFIG_GLOBAL" <<EOF
[url "file://$WORK/remotes/"]
	insteadOf = https://github.com/stSoftwareAU/
EOF
  # libgit2 does not honour insteadOf; cargo's git CLI transport does.
  export CARGO_NET_GIT_FETCH_WITH_CLI=true
  export CARGO_HOME="$WORK/cargo-home"
}

# A candidate core at $WORK/candidate carrying `candidate_only()`, a symbol no
# release has — so "the consumer compiled" is proof the candidate was used.
# $1 is its version (default 0.15.9).
write_candidate_core() {
  mkdir -p "$WORK/candidate/neat-core/src"
  cat >"$WORK/candidate/neat-core/Cargo.toml" <<TOML
[package]
name = "neat-core"
version = "${1:-0.15.9}"
edition = "2021"
TOML
  printf 'pub fn candidate_only() -> u32 { 1 }\n' \
    >"$WORK/candidate/neat-core/src/lib.rs"
  printf '[workspace]\nmembers = ["neat-core"]\nresolver = "2"\n' \
    >"$WORK/candidate/Cargo.toml"
}

# The released core the consumer pins: same crate, without `candidate_only`,
# published at tag v$1 (default v0.15.9).
publish_released_core() {
  local version="${1:-0.15.9}"
  mkdir -p "$WORK/released/neat-core/src"
  cat >"$WORK/released/neat-core/Cargo.toml" <<TOML
[package]
name = "neat-core"
version = "$version"
edition = "2021"
TOML
  printf 'pub fn released_only() -> u32 { 0 }\n' \
    >"$WORK/released/neat-core/src/lib.rs"
  printf '[workspace]\nmembers = ["neat-core"]\nresolver = "2"\n' \
    >"$WORK/released/Cargo.toml"
  make_bare_repo "$WORK/remotes/NEAT-AI-core" main "$WORK/released" "v$version"
}

# A consumer repository pinning neat-core by git tag, published as a bare repo
# the gate can clone. $1 is extra text appended to its root manifest;
# $PIN_DEP_LINE and $APP_BODY override the pin and the code that exercises it,
# and $PIN_COMMIT_LOCK commits a Cargo.lock naming the release it pins.
publish_pinned_consumer() {
  local dep_line="${PIN_DEP_LINE-}" app_body="${APP_BODY-}"
  [ -n "$dep_line" ] ||
    dep_line='neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }'
  [ -n "$app_body" ] ||
    app_body='pub fn go() -> u32 { neat_core::candidate_only() }'
  mkdir -p "$WORK/pinned/app/src"
  cat >"$WORK/pinned/Cargo.toml" <<'TOML'
[workspace]
members = ["app"]
resolver = "2"
TOML
  [ "$#" -eq 0 ] || printf '%s\n' "$1" >>"$WORK/pinned/Cargo.toml"
  cat >"$WORK/pinned/app/Cargo.toml" <<TOML
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
$dep_line
TOML
  printf '%s\n' "$app_body" >"$WORK/pinned/app/src/lib.rs"
  if [ -n "${PIN_COMMIT_LOCK-}" ]; then
    (cd "$WORK/pinned" && cargo generate-lockfile) >"$WORK/pinned-lock.log" 2>&1 ||
      fail "could not generate the consumer's lockfile: $(cat "$WORK/pinned-lock.log")"
  fi
  make_bare_repo "$WORK/remotes/Pinned.git" Develop "$WORK/pinned"
  printf 'stSoftwareAU/Pinned\n' >"$REGISTRY"
}

@test "a consumer pinning neat-core by git tag is compiled against the candidate core" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  write_candidate_core
  publish_released_core
  publish_pinned_consumer
  # No stub cargo: this one really compiles. The consumer calls a function only
  # the candidate core defines, so a green check is proof the [patch] override
  # replaced the pinned release.
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 0 ]
  [[ "$output" == *"🩹 stSoftwareAU/Pinned: [patch] 1 git pin(s) of neat-core"* ]]
  [[ "$output" == *"✅ stSoftwareAU/Pinned compiles against this core"* ]]
}

@test "a consumer that already patches neat-core fails the gate instead of compiling some other core" {
  use_local_family_remotes
  write_candidate_core
  publish_released_core
  publish_pinned_consumer '[patch."https://github.com/stSoftwareAU/NEAT-AI-core"]
neat-core = { path = "/somewhere/else/neat-core" }'
  run env PATH="$BIN:$PATH" CARGO_LOG="$CARGO_LOG" \
    "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 1 ]
  [[ "$output" == *"already declares a [patch] for neat-core"* ]]
  [[ "$output" == *"[patch] injection failed"* ]]
  # It is never compiled: a green check against an unknown core is the failure
  # this gate exists to prevent.
  [ ! -f "$CARGO_LOG" ]
}

@test "--workspace mode writes nothing into the sibling checkouts you already have" {
  # Alpha has moved to the git-tag pin; its checkout is the developer's own
  # working tree, so the gate must leave it byte-for-byte alone.
  cat >>"$WORK/Alpha/Cargo.toml" <<'TOML'

[workspace.dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  cp "$WORK/Alpha/Cargo.toml" "$WORK/Alpha.before"
  run_gate
  [ "$status" -eq 0 ]
  diff "$WORK/Alpha.before" "$WORK/Alpha/Cargo.toml"
  [[ "$output" != *"🩹"* ]]
}

@test "a [patch] cargo ignored fails the gate rather than passing on the release the consumer pins" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  # The candidate is 0.16.0 and the consumer asks for 0.15: cargo keeps the
  # override out of the crate graph, compiles the release it pins, and exits 0.
  # A gate that only read the exit status would call that "compiles against
  # this core" for a core it never opened.
  write_candidate_core 0.16.0
  publish_released_core 0.15.9
  PIN_DEP_LINE='neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9", version = "0.15" }'
  APP_BODY='pub fn go() -> u32 { neat_core::released_only() }'
  export PIN_DEP_LINE APP_BODY
  publish_pinned_consumer
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 1 ]
  [[ "$output" == *"cargo ignored the [patch] override"* ]]
  [[ "$output" == *"was not used in the crate graph"* ]]
  [[ "$output" == *"([patch] not used)"* ]]
  [[ "$output" != *"✅ stSoftwareAU/Pinned compiles"* ]]
}

@test "a consumer whose committed lockfile names the release it pins is re-locked onto the candidate" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  # The candidate carries the next version — what `version-increment` does on
  # every PR here — while the consumer's committed Cargo.lock still names the
  # release its tag pins. Cargo keeps a locked version in preference to an
  # override whose number differs, so without the re-lock the [patch] goes
  # unused and the gate never looks at the candidate at all.
  write_candidate_core 0.16.0
  publish_released_core 0.15.9
  PIN_COMMIT_LOCK=1
  export PIN_COMMIT_LOCK
  publish_pinned_consumer
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 0 ]
  # The fixture calls `candidate_only()`, which no release defines: compiling
  # is proof the override — not the pinned 0.15.9 — is in the crate graph.
  [[ "$output" == *"✅ stSoftwareAU/Pinned compiles against this core"* ]]
  [[ "$output" != *"was not used in the crate graph"* ]]
}

@test "a consumer that locks two core releases is re-locked onto the candidate for both" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  # Forests' shape: it pins the newest core release and a Rebase release that
  # still pins the one before, so its Cargo.lock names both and a bare
  # `cargo update --package neat-core` is refused as ambiguous.
  write_candidate_core 0.16.0
  publish_released_core 0.15.9
  sed -i.bak 's/0\.15\.9/0.15.10/' "$WORK/released/neat-core/Cargo.toml"
  git -C "$WORK/released" -c user.email=fixture@example.com -c user.name=fixture \
    commit -q -a -m next
  git -C "$WORK/released" tag v0.15.10
  git -C "$WORK/released" push -q "$WORK/remotes/NEAT-AI-core" HEAD:main v0.15.10
  mkdir -p "$WORK/rebase/src"
  cat >"$WORK/rebase/Cargo.toml" <<'TOML'
[package]
name = "neat-ai-rebase"
version = "0.1.0"
edition = "2021"

[dependencies]
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }
TOML
  printf 'pub fn grafted() -> u32 { neat_core::candidate_only() }\n' >"$WORK/rebase/src/lib.rs"
  make_bare_repo "$WORK/remotes/NEAT-AI-Rebase" main "$WORK/rebase" v0.1.0
  PIN_DEP_LINE='neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.10" }
neat-ai-rebase = { git = "https://github.com/stSoftwareAU/NEAT-AI-Rebase", tag = "v0.1.0" }'
  APP_BODY='pub fn go() -> u32 { neat_core::candidate_only() + neat_ai_rebase::grafted() }'
  PIN_COMMIT_LOCK=1
  export PIN_DEP_LINE APP_BODY PIN_COMMIT_LOCK
  publish_pinned_consumer
  [ "$(grep -c '^name = "neat-core"$' "$WORK/pinned/Cargo.lock")" -eq 2 ]
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 0 ]
  [[ "$output" == *"✅ stSoftwareAU/Pinned compiles against this core"* ]]
}

@test "a --core path carrying a quote is refused rather than written into a [patch] string" {
  # The candidate path is interpolated into a TOML string; a quote in it would
  # produce a manifest cargo reads as something else entirely.
  local odd="$WORK/co\"re"
  mkdir -p "$odd/neat-core"
  printf '[package]\nname = "neat-core"\n' >"$odd/neat-core/Cargo.toml"
  run env PATH="$BIN:$PATH" CARGO_LOG="$CARGO_LOG" \
    "$SCRIPT" --registry "$REGISTRY" --core "$odd"
  [ "$status" -eq 2 ]
  [[ "$output" == *"contains a quote or a backslash"* ]]
  [ ! -f "$CARGO_LOG" ]
}

@test "consumer checks reclaim owned targets after success and failure" {
  run env -u CARGO_TARGET_DIR -u CARGO_BUILD_TARGET_DIR -u NEAT_CARGO_CLEANUP_ROOT \
    PATH="$BIN:$PATH" CARGO_LOG="$CARGO_LOG" FAKE_CARGO_FAIL=Beta \
    "$SCRIPT" --registry "$REGISTRY" --core "$CORE" --workspace "$WORK"
  [ "$status" -eq 1 ]
  [ ! -e "$(cat "$WORK/Alpha/used-target")" ]
  [ ! -e "$(cat "$WORK/Beta/used-target")" ]
  [ -f "$WORK/.downstream-logs/Alpha.log" ]
  [ -f "$WORK/.downstream-logs/Beta.log" ]
}

@test "a lightweight f32 consumer compiles the candidate package instead of its release" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  write_candidate_core 0.15.10
  cp -R "$WORK/candidate/neat-core" "$WORK/candidate/neat-compact-f32"
  sed -i.bak 's/name = "neat-core"/name = "neat-compact-f32"/' "$WORK/candidate/neat-compact-f32/Cargo.toml"
  rm -f "$WORK/candidate/neat-compact-f32/Cargo.toml.bak"
  sed -i.bak 's/\["neat-core"\]/["neat-core", "neat-compact-f32"]/' "$WORK/candidate/Cargo.toml"
  rm -f "$WORK/candidate/Cargo.toml.bak"
  mkdir -p "$WORK/released/neat-compact-f32/src"
  cat >"$WORK/released/neat-compact-f32/Cargo.toml" <<'TOML'
[package]
name = "neat-compact-f32"
version = "0.15.9"
edition = "2021"
TOML
  printf 'pub fn released_only() -> u32 { 0 }\n' >"$WORK/released/neat-compact-f32/src/lib.rs"
  printf '[workspace]\nmembers = ["neat-compact-f32"]\nresolver = "2"\n' >"$WORK/released/Cargo.toml"
  make_bare_repo "$WORK/remotes/NEAT-AI-core" main "$WORK/released" v0.15.9
  PIN_DEP_LINE='neat-compact-f32 = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9" }'
  APP_BODY='pub fn go() -> u32 { neat_compact_f32::candidate_only() }'
  PIN_COMMIT_LOCK=1 publish_pinned_consumer
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 0 ]
  [[ "$output" == *"✅ stSoftwareAU/Pinned compiles against this core"* ]]
}

@test "a [patch] cargo ignored for a neat-cli consumer fails the gate rather than passing on its release" {
  command -v cargo >/dev/null || skip "cargo is required to compile the fixture consumer"
  use_local_family_remotes
  # Same shape as the neat-core case above, for a package that is neither
  # neat-core nor neat-compact-f32: the candidate is 0.16.0 and the consumer
  # asks for 0.15, so cargo drops the override and compiles the release.
  write_candidate_core 0.16.0
  mkdir -p "$WORK/candidate/neat-cli/src"
  cat >"$WORK/candidate/neat-cli/Cargo.toml" <<'TOML'
[package]
name = "neat-cli"
version = "0.16.0"
edition = "2021"
TOML
  printf 'pub fn candidate_only() -> u32 { 1 }\n' >"$WORK/candidate/neat-cli/src/lib.rs"
  sed -i.bak 's/\["neat-core"\]/["neat-core", "neat-cli"]/' "$WORK/candidate/Cargo.toml"
  rm -f "$WORK/candidate/Cargo.toml.bak"
  mkdir -p "$WORK/released/neat-cli/src"
  cat >"$WORK/released/neat-cli/Cargo.toml" <<'TOML'
[package]
name = "neat-cli"
version = "0.15.9"
edition = "2021"
TOML
  printf 'pub fn released_only() -> u32 { 0 }\n' >"$WORK/released/neat-cli/src/lib.rs"
  printf '[workspace]\nmembers = ["neat-cli"]\nresolver = "2"\n' >"$WORK/released/Cargo.toml"
  make_bare_repo "$WORK/remotes/NEAT-AI-core" main "$WORK/released" v0.15.9
  PIN_DEP_LINE='neat-cli = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.15.9", version = "0.15" }'
  APP_BODY='pub fn go() -> u32 { neat_cli::released_only() }'
  export PIN_DEP_LINE APP_BODY
  publish_pinned_consumer
  run "$SCRIPT" --registry "$REGISTRY" --core "$WORK/candidate"
  [ "$status" -eq 1 ]
  [[ "$output" == *"cargo ignored the [patch] override"* ]]
  [[ "$output" == *"was not used in the crate graph"* ]]
  [[ "$output" == *"([patch] not used)"* ]]
  [[ "$output" != *"✅ stSoftwareAU/Pinned compiles"* ]]
}
