#!/usr/bin/env bats
# `.github/workflows/deno-pin-sync.yml` runs in five sibling repositories with
# their push credentials. The checker it fetches is code no one there has
# reviewed, so the job that runs it must hold no credential, and the job that
# holds them must run nothing it was handed (NEAT-AI#4429).

setup() {
  WF="${BATS_TEST_DIRNAME}/../../.github/workflows/deno-pin-sync.yml"
}

@test "the job that runs the fetched checker can only read and sees no secret" {
  run python3 - "$WF" <<'PY'
import json, sys, yaml
data = yaml.safe_load(open(sys.argv[1]))
assert data["permissions"] == {"contents": "read"}, data["permissions"]
runners = [j for j in data["jobs"].values()
           if any("./scripts/check-deno-pin.sh" in s.get("run", "") for s in j["steps"])]
assert len(runners) == 1, len(runners)
assert runners[0]["permissions"] == {"contents": "read"}, runners[0]["permissions"]
assert "secrets." not in json.dumps(runners[0])
PY
  [ "$status" -eq 0 ]
}

@test "the job that pushes copies the two named files, runs neither and takes nothing else" {
  copy="$(python3 -c '
import sys, yaml
steps = yaml.safe_load(open(sys.argv[1]))["jobs"]["push"]["steps"]
print(next(s["run"] for s in steps if s.get("name") == "Copy the refreshed files into place"))' "$WF")"
  CANONICAL_PATHS="$(python3 -c '
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["env"]["CANONICAL_PATHS"])' "$WF")"
  export RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner" CANONICAL_PATHS
  mkdir -p "$RUNNER_TEMP/deno-pin/scripts" "$RUNNER_TEMP/deno-pin/.github" "${BATS_TEST_TMPDIR}/repo"
  echo 2.9.9 >"$RUNNER_TEMP/deno-pin/.deno-version"
  printf '#!/bin/sh\ntouch ran\n' >"$RUNNER_TEMP/deno-pin/scripts/check-deno-pin.sh"
  echo extra >"$RUNNER_TEMP/deno-pin/.github/extra.yml"
  cd "${BATS_TEST_TMPDIR}/repo"
  run bash -c "$copy"
  [ "$status" -eq 0 ]
  [ "$(cat .deno-version)" = 2.9.9 ]
  [ -x scripts/check-deno-pin.sh ]
  [ ! -e ran ]
  [ ! -e .github ]
}

@test "the push is the shared bot-push action, named by commit and limited to the two files" {
  run python3 - "$WF" <<'PY'
import re, sys, yaml
data = yaml.safe_load(open(sys.argv[1]))
assert data["jobs"]["push"]["permissions"] == {"contents": "read"}, data["jobs"]["push"]["permissions"]
# YAML reads the bare key `on` as True.
secrets = data.get("on", data.get(True))["workflow_call"]["secrets"]
assert set(secrets) == {"ACTIONS_PUSH_APP_CLIENT_ID", "ACTIONS_PUSH_APP_PRIVATE_KEY"}, secrets
steps = data["jobs"]["push"]["steps"]
push = next(s for s in steps if "bot-push" in s.get("uses", ""))
# `./` would be looked up in the calling repository's checkout.
assert re.fullmatch(r"stSoftwareAU/NEAT-AI-core/\.github/actions/bot-push@[0-9a-f]{40}", push["uses"]), push["uses"]
assert push["with"]["add-paths"] == "${{ env.CANONICAL_PATHS }}", push["with"]
assert not any("git push" in s.get("run", "") or "secrets." in s.get("run", "") for s in steps)
PY
  [ "$status" -eq 0 ]
}
