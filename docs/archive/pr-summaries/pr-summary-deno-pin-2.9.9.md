# PR summary — CI: pin Deno 2.9.9 from `.deno-version`

## Summary

Every `denoland/setup-deno` step now reads its version from one file,
`.deno-version` at the repository root, which holds `2.9.9`. Before this, each
of the six steps carried its own `deno-version: "2.9.3"` literal, and they had
to be bumped together by hand. This is phase 0 ("freeze") of the Deno
migration: CI and the hosts install the same exact Deno, read from the same
file, and moving to a new Deno is a one-line change.

- **New file:** `.deno-version` (`2.9.9` and a newline). `.gitignore` ignores
  dotfiles (`.*`), so it gets a `!.deno-version` exception, or the file would
  never be committed.
- **Workflows:** `ci.yml` (`typescript-gate`, `wasm64-memory64-smoke`,
  `wasm-score-verified-parity`), `deno-outdated.yml`, `markdown-lint.yml` and
  `wasm-bundle.yml` replace `deno-version: "2.9.3"` with
  `deno-version-file: .deno-version`. The action's SHA pin and its comment are
  unchanged; that SHA supports `deno-version-file`. Each of these jobs already
  checks the repository out before setup-deno, so the file is there when the
  action reads it.
- No application code changes.

## Tests

TDD: both tests were written first and failed against the old workflows.

- **New:** `tests/scripts/workflow_deno_version_pin.bats`. One checker
  (`DENO_PIN_CHECKER`, AGENTS.md oracle rule 4) sweeps every workflow and the
  real `.deno-version`, and the same checker runs over synthetic good and bad
  literals. It asserts:
  - `.deno-version` holds exactly one `2.9.x` release and a newline;
  - every setup-deno step reads `deno-version-file: .deno-version`, and none
    passes `deno-version:`;
  - each such job checks the repository out before setup-deno;
  - the sweep saw at least six setup-deno steps, and an empty sweep fails.

  A second test checks that the ignore rules do not swallow `.deno-version`.
- **Updated:** `deno_outdated_workflow.bats`, "the Deno toolchain is pinned
  exactly, matching the other Deno jobs". It asserted an inline exact
  `deno-version`; it now asserts that the updater and every `ci.yml` Deno job
  read the same `.deno-version`, which holds one exact release. No test was
  removed.
