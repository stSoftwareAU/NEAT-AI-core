#!/usr/bin/env bats
# Issue #1105 — the family's one commit-and-push action, driven for real: each
# test runs the action's own script in a throwaway repository whose `origin` is
# a bare repository beside it, then looks at what reached that origin.
#
# It also carries Issue #745's contract, which ci.yml relies on: on a run
# Dependabot started GitHub withholds the secrets, so the change is left out
# with a warning, and for anyone else a missing secret fails. Issue #1161 adds
# that the push App's token is the only credential the action ever pushes with.

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  ACTION="${REPO_ROOT}/.github/actions/bot-push/action.yml"
  WORK="$BATS_TEST_TMPDIR"
  REPO="$WORK/work"
  ORIGIN="$WORK/origin.git"
  export GIT_CONFIG_GLOBAL="$WORK/gitconfig" GIT_CONFIG_NOSYSTEM=1
  require_python3
  python3 - "$ACTION" "$WORK/push.sh" <<'PY'
import sys

import yaml

steps = yaml.safe_load(open(sys.argv[1]))["runs"]["steps"]
(step,) = [s for s in steps if "run" in s]
assert step["shell"] == "bash", step["shell"]
assert "${{" not in step["run"], "an expression in the script lets a branch name inject shell"
open(sys.argv[2], "w").write(step["run"])
PY
  git init -q --bare --initial-branch=feature "$ORIGIN"
  git init -q --initial-branch=feature "$REPO"
  git -C "$REPO" config user.name fixture
  git -C "$REPO" config user.email fixture@example.invalid
  echo base >"$REPO/tracked.txt"
  echo lock >"$REPO/Cargo.lock"
  git -C "$REPO" add -A
  git -C "$REPO" commit -qm base
  git -C "$REPO" remote add origin "$ORIGIN"
  git -C "$REPO" push -q origin feature
}

# push [NAME=VALUE…] — run the action's script in $REPO under the shell GitHub
# gives a composite step.
push() {
  : >"$WORK/outputs"
  (cd "$REPO" && env BRANCH=feature COMMIT_MESSAGE="chore: bot change" \
    ADD_PATHS="" PATCH_FILE="" PUSH_TOKEN=tok \
    GITHUB_ACTOR=nleck GITHUB_OUTPUT="$WORK/outputs" "$@" \
    bash --noprofile --norc -eo pipefail "$WORK/push.sh")
}

# another_push <file> <text> — someone else pushes to the branch meanwhile.
another_push() {
  git clone -q "$ORIGIN" "$WORK/other"
  echo "$2" >"$WORK/other/$1"
  git -C "$WORK/other" add -A
  git -C "$WORK/other" -c user.name=o -c user.email=o@example.invalid \
    commit -qm "their change"
  git -C "$WORK/other" push -q origin feature
}

subject() { git -C "$ORIGIN" log -1 --format=%s feature; }
content() { git -C "$ORIGIN" show "feature:$1"; }
outcome() { tail -1 "$WORK/outputs"; }

@test "commits every tracked change, and leaves new files out" {
  echo changed >"$REPO/tracked.txt"
  echo scratch >"$REPO/new.txt"
  run push
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(subject)" = "chore: bot change" ]
  [ "$(content tracked.txt)" = changed ]
  run git -C "$ORIGIN" cat-file -e feature:new.txt
  [ "$status" -ne 0 ]
  [ "$(outcome)" = "pushed=true" ]
}

@test "add-paths commits only what it names, one per line or in a row" {
  echo changed >"$REPO/tracked.txt"
  echo moved >"$REPO/Cargo.lock"
  echo new >"$REPO/new.txt"
  run push ADD_PATHS=$'Cargo.lock\nnew.txt'
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(content Cargo.lock)" = moved ]
  [ "$(content new.txt)" = new ]
  [ "$(content tracked.txt)" = base ]
}

@test "add-paths '.' takes new and deleted files too" {
  echo new >"$REPO/new.txt"
  rm "$REPO/tracked.txt"
  run push ADD_PATHS=.
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(git -C "$ORIGIN" ls-tree --name-only feature | xargs)" = "Cargo.lock new.txt" ]
}

@test "nothing to commit is a notice, with or without a credential" {
  run push PUSH_TOKEN=
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"::notice::nothing to commit"* ]]
  [ "$(outcome)" = "pushed=false" ]
}

@test "a patch lands only the paths it was given" {
  mkdir -p "$REPO/src/deep"
  echo moved >"$REPO/Cargo.lock"
  echo smuggled >"$REPO/tracked.txt"
  echo 'fn main() {}' >"$REPO/src/deep/main.rs"
  git -C "$REPO" add -N src
  git -C "$REPO" diff --binary >"$WORK/change.patch"
  git -C "$REPO" reset -q --hard
  run push PATCH_FILE="$WORK/change.patch" ADD_PATHS="*.rs Cargo.lock"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(content Cargo.lock)" = moved ]
  [ "$(content src/deep/main.rs)" = "fn main() {}" ]
  [ "$(content tracked.txt)" = base ]
}

@test "a patch with no add-paths, or with nothing under them, fails" {
  echo smuggled >"$REPO/tracked.txt"
  git -C "$REPO" diff --binary >"$WORK/change.patch"
  git -C "$REPO" reset -q --hard
  run push PATCH_FILE="$WORK/change.patch"
  [ "$status" -ne 0 ]
  [[ "$output" == *"needs 'add-paths'"* ]]
  run push PATCH_FILE="$WORK/change.patch" ADD_PATHS=Cargo.lock
  [ "$status" -ne 0 ]
  [[ "$output" == *"changes nothing under 'add-paths'"* ]]
  [ "$(subject)" = base ]
}

@test "a head branch deleted meanwhile is a notice" {
  echo changed >"$REPO/tracked.txt"
  git -C "$ORIGIN" update-ref -d refs/heads/feature
  # A branch that merely ends in the same name is not this one.
  git -C "$REPO" push -q origin feature:refs/heads/other/feature
  run push
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"no longer exists"* ]]
  run git -C "$ORIGIN" rev-parse -q --verify refs/heads/feature
  [ "$status" -ne 0 ]
  [ "$(outcome)" = "pushed=false" ]
}

@test "an unreachable origin fails" {
  echo changed >"$REPO/tracked.txt"
  mv "$ORIGIN" "$WORK/gone"
  run push
  [ "$status" -ne 0 ]
  [[ "$output" == *"::error::could not reach origin"* ]]
  [[ "$output" != *"no longer exists"* ]]
}

@test "a refused push fails" {
  echo changed >"$REPO/tracked.txt"
  printf '#!/bin/sh\nexit 1\n' >"$ORIGIN/hooks/pre-receive"
  chmod +x "$ORIGIN/hooks/pre-receive"
  run push
  [ "$status" -ne 0 ]
  [ "$(outcome)" = "pushed=false" ]
}

@test "rebases onto a push that landed meanwhile, whatever else is modified" {
  another_push theirs.txt theirs
  echo moved >"$REPO/Cargo.lock"
  echo unrelated >"$REPO/tracked.txt"
  run push ADD_PATHS=Cargo.lock
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(content theirs.txt)" = theirs ]
  [ "$(content Cargo.lock)" = moved ]
  [ "$(git -C "$ORIGIN" rev-list --count feature)" -eq 3 ]
}

@test "a rebase conflict fails, overwrites nothing and leaves no rebase behind" {
  another_push tracked.txt theirs
  echo ours >"$REPO/tracked.txt"
  run push
  [ "$status" -ne 0 ]
  [[ "$output" == *"::error::could not rebase"* ]]
  [ "$(content tracked.txt)" = theirs ]
  [ ! -e "$REPO/.git/rebase-merge" ]
}

@test "no hook runs, and the token is in no argument, output or git file" {
  for hook in pre-commit commit-msg pre-rebase pre-push; do
    printf '#!/bin/sh\necho "%s ran" >>"%s/hooks.log"\n' "$hook" "$WORK" >"$REPO/.git/hooks/$hook"
    chmod +x "$REPO/.git/hooks/$hook"
  done
  echo changed >"$REPO/tracked.txt"
  run push PUSH_TOKEN=secret-token GIT_TRACE2_EVENT="$WORK/trace.json"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ ! -e "$WORK/hooks.log" ]
  # The trace holds the arguments of every git process the script started.
  grep -q '"push","origin"' "$WORK/trace.json"
  printf '%s\n' "$output" >"$WORK/printed"
  encoded="$(printf 'x-access-token:secret-token' | base64 -w0)"
  run grep -rlF -e secret-token -e "$encoded" "$WORK/trace.json" "$WORK/printed" "$REPO/.git"
  [ "$status" -eq 1 ] || { echo "the token is in: $output" >&2; return 1; }
}

@test "git gets the token for github.com and for no other host" {
  echo changed >"$REPO/tracked.txt"
  run push GIT_TRACE2_EVENT="$WORK/trace.json"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  # Ask git itself which credential the push's own options would send.
  run python3 - "$WORK/trace.json" <<'PY'
import json
import os
import subprocess
import sys

starts = [e["argv"] for e in map(json.loads, open(sys.argv[1])) if e["event"] == "start"]
(push,) = [a for a in starts if "push" in a and "origin" in a]
options = push[1:push.index("push")]


def credential(host):
    return subprocess.run(
        ["git", *options, "credential", "fill"],
        input=f"protocol=https\nhost={host}\n\n",
        env={**os.environ, "BOT_PUSH_TOKEN": "tok", "GIT_TERMINAL_PROMPT": "0"},
        capture_output=True,
        text=True,
    ).stdout.splitlines()


answer = credential("github.com")
assert "username=x-access-token" in answer and "password=tok" in answer, answer
assert credential("example.com") == []
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

@test "an earlier step cannot swap git through PATH" {
  mkdir "$WORK/bin"
  printf '#!/bin/sh\ntouch "%s/swapped"\nexit 1\n' "$WORK" >"$WORK/bin/git"
  chmod +x "$WORK/bin/git"
  echo changed >"$REPO/tracked.txt"
  run push PATH="$WORK/bin:$PATH"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ ! -e "$WORK/swapped" ]
}

@test "with no credential a person's run fails and Dependabot's leaves the change out" {
  echo changed >"$REPO/tracked.txt"
  run push PUSH_TOKEN=
  [ "$status" -ne 0 ]
  [[ "$output" == *"::error title=No push credential::"* ]]
  [ "$(outcome)" = "pushed=false" ]
  run push PUSH_TOKEN= GITHUB_ACTOR="dependabot[bot]"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"::warning title=Change not pushed::"* ]]
  [ "$(subject)" = base ]
  [ "$(git -C "$REPO" log -1 --format=%s)" = base ]
  [ "$(outcome)" = "pushed=false" ]
}

@test "a Dependabot run with an App token pushes the change" {
  echo changed >"$REPO/tracked.txt"
  run push GITHUB_ACTOR="dependabot[bot]"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(content tracked.txt)" = changed ]
  [ "$(outcome)" = "pushed=true" ]
}

@test "another token in the environment is never used in place of the App's" {
  echo changed >"$REPO/tracked.txt"
  run push PUSH_TOKEN= GITHUB_TOKEN=ambient GH_TOKEN=ambient \
    FALLBACK_TOKEN=ambient BOT_PUSH_TOKEN=ambient
  [ "$status" -ne 0 ]
  [[ "$output" == *"::error title=No push credential::"* ]]
  [ "$(subject)" = base ]
  [ "$(outcome)" = "pushed=false" ]
  # Positive control: the same run with an App token goes through.
  run push PUSH_TOKEN=tok GITHUB_TOKEN=ambient GH_TOKEN=ambient \
    FALLBACK_TOKEN=ambient BOT_PUSH_TOKEN=ambient
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [ "$(content tracked.txt)" = changed ]
  [ "$(outcome)" = "pushed=true" ]
}

# GitHub starts the pull request's checks on this SHA, so it must be the
# branch's head and not an orphan (Issue #1161).
@test "the branch's new head is exactly the commit the bot wrote, on top of what was there" {
  another_push theirs.txt theirs
  parent="$(git -C "$ORIGIN" rev-parse feature)"
  echo changed >"$REPO/tracked.txt"
  run push
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  head="$(git -C "$ORIGIN" rev-parse feature)"
  [ "$head" = "$(git -C "$REPO" rev-parse HEAD)" ]
  [ "$head" != "$parent" ]
  [ "$(git -C "$ORIGIN" rev-parse 'feature^')" = "$parent" ]
}

@test "the only credential is the App token, minted for this repository with contents: write" {
  run python3 - "$ACTION" <<'PY'
import re
import sys

import yaml

action = yaml.safe_load(open(sys.argv[1]))
steps = action["runs"]["steps"]
for step in steps:
    if "uses" in step:
        assert re.search(r"@[0-9a-f]{40}$", step["uses"]), step["uses"]

(mint,) = [s for s in steps if "create-github-app-token" in s.get("uses", "")]
options = mint["with"]
assert options["repositories"] == "${{ github.event.repository.name }}", mint
for name in ("owner", "enterprise", "skip-token-revoke"):
    assert name not in options, mint
scopes = {k: v for k, v in options.items() if k.startswith("permission-")}
assert scopes == {"permission-contents": "write"}, scopes
assert "continue-on-error" not in mint, mint

# A refused token has to fail the job.
(run,) = [s for s in steps if "run" in s]
assert run["env"]["PUSH_TOKEN"] == "${{ steps.%s.outputs.token }}" % mint["id"], run["env"]
assert "if" not in run and "continue-on-error" not in run, run

assert set(action["inputs"]) == {
    "branch", "commit-message", "add-paths", "patch-artifact",
    "app-client-id", "app-private-key",
}, sorted(action["inputs"])


def strings(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from strings(value)
    elif isinstance(node, str):
        yield node


for text in strings(action):
    for expression in re.findall(r"\$\{\{(.*?)\}\}", text, re.S):
        assert "github.token" not in expression, text
        assert "secrets." not in expression, text
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}
