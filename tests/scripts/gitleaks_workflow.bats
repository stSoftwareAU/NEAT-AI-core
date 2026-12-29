#!/usr/bin/env bats
# Tests for the Gitleaks workflow, and for the composite action that it and the
# other family repositories run (Issue #1116).
#
# They run the action's real scripts. No test downloads anything: `curl` hands
# over an archive made here, whose `gitleaks` records what it is asked to do.

load helpers

setup() {
  REPO_ROOT="${BATS_TEST_DIRNAME}/../.."
  WF="${REPO_ROOT}/.github/workflows/gitleaks.yml"
  ACTION="${REPO_ROOT}/.github/actions/gitleaks/action.yml"
}

# Issue #328 — GitHub branch-filter globs treat `*` as "any chars except /", so
# ["*"] never matches milestone/<slug> and the scan skips those pull requests.
@test "gitleaks.yml pull_request filter matches milestone branches" {
  require_python3
  run assert_pr_branch_filter_matches "$WF" \
    "milestone/clean-up-23-jul" Develop main
  echo "$output"
  [ "$status" -eq 0 ]
}

@test "gitleaks.yml scans every commit of its own checkout through the shared action" {
  require_python3
  run python3 - "$WF" <<'PY'
import sys

import yaml

checkout, scan = yaml.safe_load(open(sys.argv[1]))["jobs"]["gitleaks"]["steps"]
assert checkout["uses"].startswith("actions/checkout@"), checkout
assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}, checkout
assert scan == {
    "uses": "./.github/actions/gitleaks",
    "with": {"checkout": "false", "base": ""},
}, scan
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

@test "a caller's checkout has every commit, and keeps no credentials" {
  require_python3
  run python3 - "$ACTION" <<'PY'
import sys

import yaml

checkout = yaml.safe_load(open(sys.argv[1]))["runs"]["steps"][0]
assert checkout["if"] == "inputs.checkout == 'true'", checkout
assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}, checkout
PY
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
}

@test "gitleaks is one release, pinned by version and checksum" {
  run assert_pinned_cli_install "$ACTION" GITLEAKS \
    'github\.com/gitleaks/gitleaks/releases/download/v\$\{GITLEAKS_VERSION\}/'
  echo "$output"
  [ "$status" -eq 0 ]
}

# This repository's own allow-list once had no rules, so nothing was ever found.
@test "the allow-list keeps gitleaks' own rules" {
  run grep -A1 -Fx '[extend]' "${REPO_ROOT}/.gitleaks.toml"
  [ "$status" -eq 0 ]
  [[ "$output" == *"useDefault = true"* ]]
}

# make_release — writes the archive that `curl` hands over.
make_release() {
  mkdir -p "${BATS_TEST_TMPDIR}/bin" "${BATS_TEST_TMPDIR}/temp" "${BATS_TEST_TMPDIR}/release"
  cat >"${BATS_TEST_TMPDIR}/release/gitleaks" <<'STUB'
#!/usr/bin/env bash
if [ "$1" = "stdin" ]; then
  # A GitHub token, as gitleaks' own rule for one has it.
  grep -qE '^ghp_[0-9a-zA-Z]{36}$' || exit 0
  exit "${TOKEN_EXIT:-1}"
fi
printf 'gitleaks'
printf ' [%s]' "$@"
echo
exit "${SCAN_EXIT:-0}"
STUB
  chmod +x "${BATS_TEST_TMPDIR}/release/gitleaks"
  tar -czf "${BATS_TEST_TMPDIR}/release.tar.gz" -C "${BATS_TEST_TMPDIR}/release" gitleaks
  cat >"${BATS_TEST_TMPDIR}/bin/curl" <<STUB
#!/usr/bin/env bash
while [ "\$1" != "-o" ]; do shift; done
cp "${BATS_TEST_TMPDIR}/release.tar.gz" "\$2"
echo "asked for \$3"
exit "\${CURL_EXIT:-0}"
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/curl"
}

# run_install [NAME=VALUE…] — runs the real install step on that archive.
run_install() {
  extract_step "$ACTION" "Install gitleaks" "$BATS_TEST_TMPDIR"
  make_release
  local sum
  sum="$(sha256sum "${BATS_TEST_TMPDIR}/release.tar.gz" | cut -d' ' -f1)"
  run env PATH="${BATS_TEST_TMPDIR}/bin:$PATH" RUNNER_TEMP="${BATS_TEST_TMPDIR}/temp" \
    GITLEAKS_VERSION=1.2.3 GITLEAKS_SHA256="$sum" "$@" \
    bash --noprofile --norc -eo pipefail "${BATS_TEST_TMPDIR}/step.sh"
}

@test "the pinned release is installed outside the checkout" {
  require_python3
  run_install
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"/v1.2.3/gitleaks_1.2.3_linux_x64.tar.gz"* ]]
  [ -x "${BATS_TEST_TMPDIR}/temp/gitleaks" ]
}

@test "a failed download fails the job" {
  require_python3
  run_install CURL_EXIT=22
  [ "$status" -eq 22 ]
  [ ! -e "${BATS_TEST_TMPDIR}/temp/gitleaks" ]
}

@test "an archive with another checksum fails the job and is not unpacked" {
  require_python3
  run_install GITLEAKS_SHA256="$(printf '0%.0s' {1..64})"
  [ "$status" -ne 0 ]
  [ ! -e "${BATS_TEST_TMPDIR}/temp/gitleaks" ]
}

# run_scan [NAME=VALUE…] — runs the real scan step in a repository of two
# commits. BASE defaults to the first.
run_scan() {
  extract_step "$ACTION" "Scan for secrets" "$BATS_TEST_TMPDIR"
  make_release
  cp "${BATS_TEST_TMPDIR}/release/gitleaks" "${BATS_TEST_TMPDIR}/temp/"
  REPO="${REPO:-${BATS_TEST_TMPDIR}/repo}"
  if [ ! -e "$REPO" ]; then
    git init -q "$REPO"
    for message in first second; do
      git -C "$REPO" -c user.name=t -c user.email=t@example.com \
        commit -q --allow-empty -m "$message"
    done
  fi
  FIRST="$(git -C "$REPO" rev-list HEAD | tail -1)"
  run env -C "$REPO" RUNNER_TEMP="${BATS_TEST_TMPDIR}/temp" BASE="$FIRST" "$@" \
    bash --noprofile --norc -eo pipefail "${BATS_TEST_TMPDIR}/step.sh"
}

@test "the commits after the base are scanned, merges too, and secrets are not printed" {
  require_python3
  run_scan
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"[git] [--redact] "*"[--log-opts=--diff-merges=first-parent ${FIRST}..HEAD] [.]"* ]]
}

@test "every commit is scanned when there is no base" {
  require_python3
  run_scan BASE=
  [ "$status" -eq 0 ] || { echo "$output" >&2; return 1; }
  [[ "$output" == *"[--log-opts=--diff-merges=first-parent] [.]"* ]]
}

@test "a secret fails the job" {
  require_python3
  run_scan SCAN_EXIT=1
  [ "$status" -eq 1 ]
  [[ "$output" == *"[git]"*"[--exit-code] [1]"* ]]
}

# gitleaks finds nothing, and passes, in each of these three.
@test "a base that git does not know fails the job" {
  require_python3
  run_scan BASE=0123456789012345678901234567890123456789
  [ "$status" -ne 0 ]
  [[ "$output" == *"There is no commit"* ]]
}

@test "a checkout without its history fails the job" {
  require_python3
  run_scan
  git clone -q --depth 1 "file://${REPO}" "${BATS_TEST_TMPDIR}/shallow"
  REPO="${BATS_TEST_TMPDIR}/shallow" run_scan BASE=
  [ "$status" -ne 0 ]
  [[ "$output" == *"missing commits"* ]]
}

@test "an allow-list that leaves gitleaks without rules fails the job" {
  require_python3
  run_scan TOKEN_EXIT=0
  [ "$status" -ne 0 ]
  [[ "$output" == *"has no rules"* ]]
}
