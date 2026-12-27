#!/usr/bin/env bats
# CodeQL scans milestone sub-issue PRs, not only their rollup into Develop
# (NEAT-AI-Discovery#2651).

load helpers

@test "codeql workflow pull_request filter matches milestone branches" {
  require_python3
  run assert_pr_branch_filter_matches \
    "${BATS_TEST_DIRNAME}/../../.github/workflows/codeql.yml" \
    "milestone/clean-up-23-jul" Develop
  echo "$output"
  [ "$status" -eq 0 ]
}
