#!/usr/bin/env bats
# The one credential check over every workflow and composite action.
# Bot commits are pushed with a short-lived GitHub App token for this repository
# (Issue #1161), never the shared org token ACTIONS_PUSH or a GITHUB_TOKEN
# fallback. The App's id and key, and the token minted from them, reach only the
# step that uses them, and no credential is left on disk while PR code runs
# (Issue #483). A bot commit must also start every required check by itself.
#
# The negative cases change one thing in a copy of `.github`, so each rule is
# shown to fail.

setup() {
  load helpers
  GITHUB_DIR="${BATS_TEST_DIRNAME}/../../.github"
  cat >"${BATS_TEST_TMPDIR}/check.py" <<'PY'
import pathlib
import re
import sys

import yaml

APP = {
    "app-client-id": "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
    "app-private-key": "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}",
}
LOCAL = "./.github/actions/bot-push"
PINNED = "stsoftwareau/neat-ai-core/.github/actions/bot-push@"
MINT = "actions/create-github-app-token@"
PR = "peter-evans/create-pull-request@"
SCOPES = {"permission-contents": "write", "permission-pull-requests": "write"}
S = r"(?<![\w.-])secrets\s*"
FORBIDDEN = {
    "reads the shared token ACTIONS_PUSH":
        S + r"(\.\s*ACTIONS_PUSH(?![\w-])|\[\s*'ACTIONS_PUSH'\s*\])",
    "reads every secret, or one by a computed name":
        r"toJSON\s*\(\s*secrets\s*\)|" + S + r"(\.\s*\*|\[(?!\s*'[^']*'\s*\]))",
}
APP_SECRET = S + r"(\.\s*|\[\s*')ACTIONS_PUSH_APP_"
problems = []


def expressions(node, bare=False):
    """The expression text of every string under node."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from expressions(value, key == "if")
    elif isinstance(node, list):
        for value in node:
            yield from expressions(value)
    elif isinstance(node, str):
        if bare:
            yield node
        elif "${{" in node:
            yield node[node.index("${{"):]


def reads(node, pattern):
    return any(re.search(pattern, e, re.I) for e in expressions(node))


def kind(step):
    uses = str(step.get("uses", "")).lower()
    if uses == LOCAL or uses.startswith(PINNED):
        return "bot-push"
    return "mint" if uses.startswith(MINT) else "pr" if uses.startswith(PR) else None


def check_job(where, job, workflow):
    """One job, or the `runs` block of a composite action (workflow is None)."""
    def bad(text):
        problems.append(f"{where}: {text}")

    for text, pattern in FORBIDDEN.items():
        if reads(job, pattern):
            bad(text)
    if job.get("secrets") == "inherit":
        bad("passes every secret with `secrets: inherit`")
    rest = {k: v for k, v in job.items() if k != "steps" and not (k == "secrets" and "uses" in job)}
    minted, held = set(), False
    for step in job.get("steps") or []:
        what = kind(step)
        with_ = {k.lower(): v for k, v in (step.get("with") or {}).items()}
        seen = {k: v for k, v in step.items() if not (k == "with" and what in ("bot-push", "mint"))}
        if reads(seen, APP_SECRET):
            bad("hands an App secret to something other than bot-push or the mint step")
        if not what:
            continue
        held = True
        if "continue-on-error" in step or "continue-on-error" in job:
            bad(f"{what} failure can be ignored (continue-on-error)")
        if what == "bot-push":
            for key, value in APP.items():
                if with_.get(key) != value:
                    bad(f"bot-push {key} must be {value}")
            if "push-pat" in with_:
                bad("bot-push is handed push-pat")
            if str(step["uses"]).lower() == LOCAL:
                if "allow-github-token" in with_:
                    bad("the local bot-push is handed allow-github-token")
            elif with_.get("allow-github-token") != "false":
                bad('the pinned bot-push needs allow-github-token: "false"')
            if "if" in step:
                bad("bot-push step is conditional")
        elif what == "mint":
            if with_.get("repositories") != "${{ github.event.repository.name }}":
                bad("token is not minted for this repository alone")
            if {"owner", "enterprise", "skip-token-revoke"} & set(with_):
                bad("token mint widens its reach or life")
            scopes = {k: v for k, v in with_.items() if k.startswith("permission-")}
            if not scopes or not scopes.items() <= SCOPES.items():
                bad("token permissions must be contents and/or pull-requests write only")
            minted.add(step.get("id"))
        else:
            match = re.fullmatch(r"\$\{\{ steps\.([\w-]+)\.outputs\.token \}\}", str(with_.get("token")))
            if not match or match[1] not in minted:
                bad("create-pull-request token must come from an earlier mint step")
            if "branch-token" in with_:
                bad("create-pull-request is handed a second token (branch-token)")
    if reads(rest, APP_SECRET):
        bad("exposes an App secret outside a step that uses it")
    if not held or workflow is None:
        return
    perms = job.get("permissions", workflow.get("permissions"))
    if not isinstance(perms, dict) or "write" in perms.values():
        bad("GITHUB_TOKEN must be read-only beside the App token")
    if "environment" in job:
        bad("an environment could wait for an approval")
    for step in job.get("steps") or []:
        with_ = step.get("with") or {}
        if str(step.get("uses", "")).startswith("actions/checkout@"):
            if with_.get("persist-credentials") is not False or "token" in with_:
                bad("checkout leaves a credential on disk")
        if "git push" in str(step.get("run", "")):
            bad("a run step pushes by itself; use bot-push")


def load(path, name):
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        data = None
    if not isinstance(data, dict):
        problems.append(f"{name}: file: does not parse as a YAML mapping")
        return None
    return data


root = pathlib.Path(sys.argv[1])
workflows = sorted(root.glob("workflows/*.y*ml"))
if not workflows:
    problems.append("workflows: file: no workflow found")
for path in workflows + sorted(root.glob("actions/**/action.y*ml")):
    name = path.relative_to(root).as_posix()
    data = load(path, name)
    if data is None:
        continue
    if "runs" in data:
        check_job(f"{name}: action", data["runs"], None)
    top = {k: v for k, v in data.items() if k not in ("jobs", "runs")}
    for text, pattern in {**FORBIDDEN, "exposes an App secret outside a step that uses it": APP_SECRET}.items():
        if reads(top, pattern):
            problems.append(f"{name}: workflow: {text}")
    triggers = data.get("on", data.get(True))
    call = (triggers.get("workflow_call") or {}) if isinstance(triggers, dict) else {}
    if any(k.upper() == "ACTIONS_PUSH" for k in call.get("secrets") or {}):
        problems.append(f"{name}: workflow: declares the shared token ACTIONS_PUSH")
    for job_id, job in (data.get("jobs") or {}).items():
        check_job(f"{name}: {job_id}", job, data)

print("\n".join(dict.fromkeys(problems)), end="")
sys.exit(1 if problems else 0)
PY
}

check() {
  python3 "${BATS_TEST_TMPDIR}/check.py" "${1:-$GITHUB_DIR}"
}

fresh_copy() {
  COPY="${BATS_TEST_TMPDIR}/github"
  rm -rf "$COPY"
  cp -R "$GITHUB_DIR" "$COPY"
}

# edit <file> <old> <new> — replace the first <old> in the copy, failing if the
# file did not change.
edit() {
  python3 - "${COPY}/$1" "$2" "$3" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
before = path.read_text()
after = before.replace(sys.argv[2], sys.argv[3], 1)
if after == before:
    sys.exit(f"edit changed nothing in {path.name}: {sys.argv[2]!r}")
path.write_text(after)
PY
}

# reports <expected line>… — the copy fails with exactly these problems.
reports() {
  run check "$COPY"
  if [ "$status" -ne 1 ] || [ "$(sort <<<"$output")" != "$(printf '%s\n' "$@" | sort)" ]; then
    printf 'status %s, output:\n%s\nexpected:\n' "$status" "$output" >&2
    printf '%s\n' "$@" >&2
    return 1
  fi
}

# rejects <file> <old> <new> <expected line>… — one change to a fresh copy.
rejects() {
  fresh_copy
  edit "$1" "$2" "$3"
  shift 3
  reports "$@"
}

CI=workflows/ci.yml
PIN=workflows/deno-pin-sync.yml
UP=workflows/upgrade-dependencies.yml
KEY='app-private-key: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}'
ID='app-client-id: ${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}'
TOKEN='token: ${{ steps.app-token.outputs.token }}'
SHARED="reads the shared token ACTIONS_PUSH"
EVERY="reads every secret, or one by a computed name"
FROM_MINT="create-pull-request token must come from an earlier mint step"
V="workflows/ci.yml: version-increment"

@test "every workflow and composite action keeps the push credential rules" {
  require_python3
  run check
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

@test "the writers the rules are about are all there" {
  require_python3
  run python3 - "$GITHUB_DIR/workflows" <<'PY'
import pathlib
import sys

import yaml

for file, job, action in [
    ("ci.yml", "version-increment", "/actions/bot-push"),
    ("ci.yml", "auto-format", "/actions/bot-push"),
    ("deno-pin-sync.yml", "push", "/actions/bot-push"),
    ("deno-outdated.yml", "open-pull-request", "peter-evans/create-pull-request@"),
    ("upgrade-dependencies.yml", "open-pull-request", "peter-evans/create-pull-request@"),
]:
    data = yaml.safe_load((pathlib.Path(sys.argv[1]) / file).read_text())
    steps = (data["jobs"].get(job) or {}).get("steps") or []
    found = [s for s in steps if action in s.get("uses", "")]
    assert len(found) == 1, f"{file}: {job}: {len(found)} steps use {action}"
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

@test "the shared token and wholesale secret access are refused" {
  require_python3
  rejects $CI "$KEY" "$KEY"$'\n          push-pat: ${{ secrets.ACTIONS_PUSH }}' \
    "$V: $SHARED" "$V: bot-push is handed push-pat"
  rejects $CI "$KEY" "$KEY"$'\n          Push-PAT: x' "$V: bot-push is handed push-pat"
  rejects $CI 'CARGO_TERM_COLOR: always' "X: \${{ secrets['ACTIONS_PUSH'] }}" \
    "$CI: workflow: $SHARED"
  rejects $CI 'CARGO_TERM_COLOR: always' $'X: >-\n    ${{ false ||\n    Secrets . actions_push }}' \
    "$CI: workflow: $SHARED"
  rejects $CI 'CARGO_TERM_COLOR: always' 'X: ${{ toJSON(secrets) }}' "$CI: workflow: $EVERY"
  rejects $CI 'CARGO_TERM_COLOR: always' 'X: ${{ secrets[matrix.name] }}' "$CI: workflow: $EVERY"
  rejects $CI 'uses: ./.github/workflows/security.yml' \
    $'uses: ./.github/workflows/security.yml\n    secrets: inherit' \
    "$CI: security: passes every secret with \`secrets: inherit\`"
  rejects $PIN $'    secrets:\n' $'    secrets:\n      ACTIONS_PUSH:\n        required: false\n' \
    "$PIN: workflow: declares the shared token ACTIONS_PUSH"
}

@test "a pull request opens only with this job's App token" {
  require_python3
  local job="$UP: open-pull-request"
  rejects $UP "$TOKEN" 'token: ${{ steps.app-token.outputs.token || secrets.GITHUB_TOKEN }}' \
    "$job: $FROM_MINT"
  rejects $UP "$TOKEN" 'token: ${{ github.token }}' "$job: $FROM_MINT"
  rejects $UP "$TOKEN" "$TOKEN"$'\n          branch-token: ${{ github.token }}' \
    "$job: create-pull-request is handed a second token (branch-token)"
  rejects $UP "$TOKEN" 'token: ${{ steps.other.outputs.token }}' "$job: $FROM_MINT"
  rejects $UP 'repositories: ${{ github.event.repository.name }}' \
    $'repositories: ${{ github.event.repository.name }}\n          owner: stSoftwareAU' \
    "$job: token mint widens its reach or life"
  rejects $UP 'repositories: ${{ github.event.repository.name }}' 'repositories: other' \
    "$job: token is not minted for this repository alone"
  rejects $UP 'permission-contents: write' \
    $'permission-contents: write\n          permission-workflows: write' \
    "$job: token permissions must be contents and/or pull-requests write only"
}

@test "the App secrets reach only the step that uses them" {
  require_python3
  rejects $CI "$ID" 'app-client-id: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}' \
    "$V: bot-push app-client-id must be \${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}"
  rejects $CI $'    timeout-minutes: 15 # version bump + push\n' \
    $'    timeout-minutes: 15\n    env:\n      K: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}\n' \
    "$V: exposes an App secret outside a step that uses it"
  rejects $CI 'run: git pull origin "$HEAD_REF"' \
    'run: echo "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}"' \
    "$V: hands an App secret to something other than bot-push or the mint step"
  rejects $CI 'CARGO_TERM_COLOR: always' 'X: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}' \
    "$CI: workflow: exposes an App secret outside a step that uses it"
}

@test "a writer job holds no write scope, stored credential or way to hide a failure" {
  require_python3
  local scope="GITHUB_TOKEN must be read-only beside the App token"
  local ignored="$V: bot-push failure can be ignored (continue-on-error)"
  local step='- name: Commit version and dependency changes'
  rejects $CI 'contents: read' 'contents: write' "$V: $scope"
  rejects $CI $'permissions:\n      contents: read' 'permissions: write-all' "$V: $scope"
  rejects $CI "$step" "$step"$'\n        continue-on-error: true' "$ignored"
  rejects $CI $'    timeout-minutes: 15 # version bump + push\n' \
    $'    timeout-minutes: 15\n    continue-on-error: true\n' "$ignored"
  rejects $CI "$step" "$step"$'\n        if: always()' "$V: bot-push step is conditional"
  rejects $CI '  persist-credentials: false' '  persist-credentials: true' \
    "$V: checkout leaves a credential on disk"
  rejects $CI '  persist-credentials: false' \
    $'  persist-credentials: false\n          token: ${{ github.token }}' \
    "$V: checkout leaves a credential on disk"
  rejects $CI 'run: git pull origin "$HEAD_REF"' 'run: git push origin "$HEAD_REF"' \
    "$V: a run step pushes by itself; use bot-push"
  rejects $CI $'    timeout-minutes: 15 # version bump + push\n' \
    $'    timeout-minutes: 15\n    environment: release\n' \
    "$V: an environment could wait for an approval"
}

@test "neither bot-push may fall back to GITHUB_TOKEN" {
  require_python3
  rejects $CI "$KEY" "$KEY"$'\n          allow-github-token: "false"' \
    "$V: the local bot-push is handed allow-github-token"
  local needs="$PIN: push: the pinned bot-push needs allow-github-token: \"false\""
  rejects $PIN 'allow-github-token: "false"' 'allow-github-token: "true"' "$needs"
  rejects $PIN 'allow-github-token: "false"' '' "$needs"
}

@test "a file that cannot be read as a workflow, or none at all, fails" {
  require_python3
  fresh_copy
  printf 'jobs:\n  a: "unclosed\n' >"$COPY/workflows/broken.yml"
  reports "workflows/broken.yml: file: does not parse as a YAML mapping"
  fresh_copy
  rm "$COPY"/workflows/*
  reports "workflows: file: no workflow found"
}

@test "mentioning the old name outside an expression is not a read of it" {
  require_python3
  fresh_copy
  edit $CI 'name: CI' $'# secrets.ACTIONS_PUSH\nname: CI'
  edit $CI 'run: git pull origin "$HEAD_REF"' 'run: echo secrets.ACTIONS_PUSH ACTIONS_PUSH'
  edit $CI 'CARGO_TERM_COLOR: always' 'X: ${{ vars.ACTIONS_PUSH_APP_CLIENT_ID }}'
  edit $CI 'uses: ./.github/workflows/security.yml' \
    $'uses: ./.github/workflows/security.yml\n    secrets:\n      ACTIONS_PUSH_APP_CLIENT_ID: ${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}'
  run check "$COPY"
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

# GitHub raises `synchronize` with the new head SHA for an App's push, so the
# required checks run on the bot's own commit:
# https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow#triggering-a-workflow-from-a-workflow
starts_checks() {
  python3 - "${1:-$GITHUB_DIR}" <<PY
$(github_glob_py)
import json
import pathlib
import sys

import yaml

root = pathlib.Path(sys.argv[1])
flows = {p.name: yaml.safe_load(p.read_text()) for p in sorted(root.glob("workflows/*.yml"))}
ruleset = json.loads((root / "rulesets/develop.json").read_text())
required = [c["context"] for r in ruleset["rules"] if r["type"] == "required_status_checks"
            for c in r["parameters"]["required_status_checks"]]
SKIPS = r"actor|sender|\[bot\]|head_commit|commit.*message|user\.type"


def chain(jobs, job_id):
    needs = jobs[job_id].get("needs") or []
    yield jobs[job_id]
    for need in [needs] if isinstance(needs, str) else needs:
        yield from chain(jobs, need)


HEADS = {None, "\${{ github.head_ref }}", "\${{ github.event.pull_request.head.ref }}",
         "\${{ github.event.pull_request.head.sha }}"}


def other_refs(job):
    """Refs a job checks this repository out at that are not the bot's commit.
    With no ref, a pull_request run checks out its merge candidate."""
    for step in job.get("steps") or []:
        with_ = step.get("with") or {}
        if not str(step.get("uses", "")).startswith("actions/checkout@"):
            continue
        if with_.get("repository", "\${{ github.repository }}") != "\${{ github.repository }}":
            continue
        if with_.get("ref") not in HEADS:
            yield with_["ref"]


def reports(data):
    """Each context a workflow reports, the job that reports it and the jobs
    that decide it runs."""
    jobs = data.get("jobs") or {}
    for job_id, job in jobs.items():
        name = job.get("name") or job_id
        used = str(job.get("uses", ""))
        if not used.startswith("./.github/workflows/"):
            yield name, job, list(chain(jobs, job_id))
            continue
        called = flows[used.rsplit("/", 1)[1]]["jobs"]
        for inner_id, inner in called.items():
            yield f"{name} / {inner.get('name') or inner_id}", inner, [*chain(jobs, job_id), *chain(called, inner_id)]


def blockers(data, job, jobs):
    on = data.get("on", data.get(True))
    if not isinstance(on, dict) or "pull_request" not in on:
        return ["does not run on pull_request"]
    pr = on["pull_request"] or {}
    found = []
    if "synchronize" not in pr.get("types", ["synchronize"]):
        found.append("does not run on synchronize")
    if "paths" in pr or "paths-ignore" in pr:
        found.append("is filtered by path")
    if "branches" in pr and not any(matches(p, "Develop") for p in pr["branches"]):
        found.append("does not run for Develop")
    if any(matches(p, "Develop") for p in pr.get("branches-ignore", [])):
        found.append("ignores Develop")
    if any(re.search(SKIPS, str(j.get("if", "")), re.I) for j in jobs):
        found.append("can skip a bot's commit")
    found.extend(f"checks out {ref}, not the bot's commit" for ref in other_refs(job))
    return found


problems = [] if required else ["no required check found"]
for context in required:
    found = [blockers(d, job, jobs) for d in flows.values() for c, job, jobs in reports(d) if c == context]
    if not found:
        problems.append(f"{context}: no workflow reports it")
    elif all(found):
        problems.extend(f"{context}: {b}" for b in found[0])
for name, data in flows.items():
    for job in (data.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            message = str((step.get("with") or {}).get("commit-message", ""))
            marker = re.search(r"\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|skip-checks:", message, re.I)
            if "/actions/bot-push" in step.get("uses", "") and marker:
                problems.append(f"{name}: commit message carries {marker[0]}")
print("\n".join(problems), end="")
sys.exit(1 if problems else 0)
PY
}

@test "a bot commit starts every required check on its own commit" {
  require_python3
  run starts_checks
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

# stops <file> <old> <new> <expected line> — one change stops a required check.
stops() {
  fresh_copy
  edit "$1" "$2" "$3"
  run starts_checks "$COPY"
  [ "$status" -eq 1 ] && grep -qxF -- "$4" <<<"$output" || {
    printf 'status %s, output:\n%s\nexpected: %s\n' "$status" "$output" "$4" >&2
    return 1
  }
}

@test "a change that would leave a bot commit unchecked is caught" {
  require_python3
  stops $CI 'types: [opened, synchronize,' 'types: [opened,' \
    "Quality Checks: does not run on synchronize"
  stops $CI $'    name: Quality Checks\n    runs-on: ubuntu-latest\n    timeout-minutes: 45 # cargo build + clippy + tests + docs\n    if: ' \
    $'    name: Quality Checks\n    runs-on: ubuntu-latest\n    timeout-minutes: 45\n    if: github.actor != \'github-actions[bot]\' && ' \
    "Quality Checks: can skip a bot's commit"
  stops $CI 'chore: apply rustfmt fixes' 'chore: apply rustfmt fixes [skip ci]' \
    "ci.yml: commit message carries [skip ci]"
  stops $CI 'name: Quality Checks' 'name: Quality' "Quality Checks: no workflow reports it"
  stops $CI $'on:\n  pull_request:\n' $'on:\n  pull_request_target:\n' \
    "Quality Checks: does not run on pull_request"
  stops $CI $'    branches:\n' $'    paths-ignore: [docs/**]\n    branches:\n' \
    "Quality Checks: is filtered by path"
  stops $CI $'      - Develop\n' $'      - main\n' "Quality Checks: does not run for Develop"
  stops $CI $'    branches:\n' $'    branches-ignore:\n' "Quality Checks: ignores Develop"
  stops rulesets/develop.json '"type": "required_status_checks"' '"type": "off"' \
    "no required check found"
}

@test "a required check that tests something other than the bot's commit is caught" {
  require_python3
  local quality=$'ref: ${{ github.head_ref }}\n          fetch-depth: 0\n          token:'
  stops $CI "$quality" "${quality/'${{ github.head_ref }}'/Develop}" \
    "Quality Checks: checks out Develop, not the bot's commit"
  stops workflows/security.yml 'ref: ${{ github.head_ref }}' \
    'ref: ${{ github.event.pull_request.base.sha }}' \
    "security / security: checks out \${{ github.event.pull_request.base.sha }}, not the bot's commit"
}

@test "the weekly updaters start by themselves" {
  require_python3
  run python3 - "$GITHUB_DIR/workflows" <<'PY'
import pathlib
import sys

import yaml

for file in ("deno-outdated.yml", "upgrade-dependencies.yml"):
    data = yaml.safe_load((pathlib.Path(sys.argv[1]) / file).read_text())
    schedule = data.get("on", data.get(True))["schedule"]
    assert [s["cron"] for s in schedule] == ["0 6 * * 1"], f"{file}: {schedule}"
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}
