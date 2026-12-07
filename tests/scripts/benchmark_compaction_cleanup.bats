#!/usr/bin/env bats

setup() {
  SCRIPT="${BATS_TEST_DIRNAME}/../../scripts/benchmark_compaction_scorer.py"
  WORK="$(mktemp -d)"
  mkdir -p "$WORK/scorer/.rust-build-targets/run-abandoned" "$WORK/bin" "$WORK/artifacts"
  printf 'neat-ai-cargo-build-v1\n' > "$WORK/scorer/.rust-build-targets/run-abandoned/owner"
  : > "$WORK/scorer/.rust-build-targets/run-abandoned/lock"
  printf compiled > "$WORK/scorer/.rust-build-targets/run-abandoned/output"
  cat > "$WORK/bin/cargo" <<'STUB'
#!/bin/bash
printf '{"target_directory":"%s/target"}\n' "$PWD"
STUB
  cat > "$WORK/bin/git" <<'STUB'
#!/bin/bash
printf 'wrong-revision\n'
STUB
  chmod +x "$WORK/bin/cargo" "$WORK/bin/git"
}

teardown() { rm -rf "$WORK"; }

@test "a failed benchmark preflight reclaims abandoned owned compiler output" {
  run env -u CARGO_TARGET_DIR -u CARGO_BUILD_TARGET_DIR -u NEAT_CARGO_CLEANUP_ROOT \
    PATH="$WORK/bin:$PATH" python3 "$SCRIPT" "$WORK/scorer" "$WORK/artifacts" "$WORK/report.json"
  [ "$status" -ne 0 ]
  [[ "$output" == *"not the frozen revision"* ]]
  [ ! -e "$WORK/scorer/.rust-build-targets/run-abandoned" ]
  [ -d "$WORK/artifacts" ]
}
