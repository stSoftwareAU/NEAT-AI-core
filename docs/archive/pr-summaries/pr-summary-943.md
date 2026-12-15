# PR Summary — Issue #943

## Summary

This PR deletes code and docs in the prune paths that nothing has reached since
the HYPOT squash was removed (#832):

- `TargetOutcome::Folded` no longer carries the `Option<SquashConversion>` that
  was always `None`, and the two `converted_neurons.extend(conversion)` branches
  that read it are gone.
- `fold_bare_aggregate` reads `compensation.*` directly instead of copying it
  into leftover locals.
- The `fold_policy` doc no longer lists "the root of the sum of squares".
- The `prune_rewrite` test `TABLE` loses its unused `f64` bias column.

The fifth finding, the `#[allow(deprecated)]` in `unsquash.rs`, had already been
removed by #982. Closes #943.

## Spec

### Intent and Rationale

- The family rule is to delete anything left without a caller. The field,
  locals, prose and test column are all leftovers that no code path reads.

### Essential Design Decisions

- `PruneResult::converted_neurons` and the `SquashConversion` imports stay.
  `convert_single_edge_aggregates` still produces into `converted_neurons` in
  both `prune_neuron` and `prune_synapse` (the single-edge MINIMUM/MAXIMUM →
  IDENTITY rewrite), so only the dead `TargetOutcome` channel goes.
- The issue says the aggregate set is "min / max / mean / IF". #982 (`2a62273`)
  removed `SquashType::Mean` after the issue was opened, so the `fold_policy`
  doc now says "the smallest or the largest". `IF` keeps its own bullet in that
  doc. The newer contract wins over the issue's older wording.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@6e066e9a62f2 — since
  2026-12-12T03:49:10Z (issue opened) — 6 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **partially
  superseded**. #982 (`2a62273`) already removed the `unsquash.rs`
  `#[allow(deprecated)]` and `SquashType::Mean`, which I confirmed with
  `gh api repos/stSoftwareAU/NEAT-AI-core/commits/2a62273b3d51`. The record
  marked the three bare file names as NOT checked; I checked them by hand at
  their real paths under `neat-core/src/`. The other listed commits (#964 frozen
  topology, #979 Mean deprecation, NEAT-AI #4241, #895) do not touch the five
  sites this issue names.
- I first dispatched the `spec-reviewer` and `standards-reviewer` agents, and
  both failed with `HTTP 429 … You've reached your Fable limit`. The verdicts
  below come from general-purpose reviewers I dispatched with the same brief on
  another model.

## Evidence

This is a backend-only refactor with no change to behaviour or public API
(`TargetOutcome` is `pub(crate)`).

- `./quality.sh < /dev/null` exited 0 on head `5ecc6ed`.
- `./scripts/check-downstream-consumers.sh` (clone mode, `Develop` refs) exited
  0: "all 7 registered consumers compile against this core". The consumers are
  scorer, Backpropagation, Rebase, Forests, Ockham, Lamarck and Discovery.
- The Spec reviewer ran `cargo test` on all 10 prune integration suites: 317
  tests, 0 failed. It also found that `git diff 6e066e9 HEAD -- neat-core/tests`
  is empty, so no expected value changed.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `TargetOutcome::Folded` carries no conversion field, and nothing
  reads one. — evidence: `neat-core/src/prune_neuron.rs` (`Folded(BiasFold)`,
  both match arms now `TargetOutcome::Folded(fold) => bias_folds.push(fold)` in
  `neat-core/src/prune_neuron.rs` and `neat-core/src/prune_synapse.rs`) —
  reviewer: met
- **met** — No leftover locals, stale `HYPOT` prose or dead
  `#[allow(deprecated)]` remains at the sites above. — evidence:
  `neat-core/src/prune_neuron.rs` (`fold_bare_aggregate`, `fold_policy` doc),
  `neat-core/src/prune_rewrite.rs` (`TABLE`); the `neat-core/src/unsquash.rs`
  allow was already removed by #982 (`2a62273`) — reviewer: met
- **met** — The existing prune tests pass with unchanged expected values, and
  `./quality.sh` exits 0. — evidence: `./quality.sh` exit 0 on head; 317 prune
  integration tests plus `cargo test -p neat-core --lib prune_rewrite` (4
  passed) — reviewer: partial — reason: the reviewer confirmed the tests and the
  unchanged expectations but did not run the full gate itself; I ran it on head
  `5ecc6ed` and it passed
- **met** — `scripts/check-downstream-consumers.sh` passes (`TargetOutcome` is
  `pub(crate)`, so no public-API change is expected). — evidence:
  `./scripts/check-downstream-consumers.sh` exit 0, all 7 registered consumers
  compile — reviewer: met
- **unrequested** — "the mean" also dropped from the `fold_policy` aggregate
  list — reviewer: unrequested — reason: #982 removed `SquashType::Mean` after
  the issue was filed, so leaving it would be stale prose of the same kind the
  issue removes

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer used
  `AGENTS.md` and the fleet rules and found no violations. It checked:
  - `converted_neurons` keeps its real producer.
  - The refactored values and the order of operations are unchanged.
  - There is no public-API change (the Issue #644 three-PR rule does not apply).
  - No stale `HYPOT`/sum-of-squares prose is left in the prune files.
  - The edited `the_rule_table_answers_what_it_claims_to` test still asserts
    hand-written expected values against `replacement`.
  - Review-enforced rules: "what" not "how" tests, no vacuous oracles,
    independent oracles, no test-only members, Australian English, and one owner
    (`fold_policy`/`fold_bare_aggregate`).

## Test Plan

- Edited
  `neat-core/src/prune_rewrite.rs::tests::the_rule_table_answers_what_it_claims_to`:
  - **Removed:** the `f64` bias column, which only appeared in the failure
    message. `replacement` stopped taking a bias in #832, so no assertion reads
    it.
  - **Unchanged:** every expected value (`Minimum`/`Maximum` → `Some(Identity)`,
    `If` → `None`) and the `assert_eq!(replacement(squash), expected)`
    assertion.
  - **Still guarded:** `every_aggregate_the_crate_carries_is_named_in_the_table`
    reads only the squash column and still passes.
- No new test was added. The change deletes unreachable code, and the existing
  prune suites, which pass with unchanged expectations, cover every path that
  remains.
- Results on head `5ecc6ed`:
  - `cargo clippy -p neat-core --all-targets -- -D warnings`: clean.
  - `cargo test -p neat-core --lib prune_rewrite`: 4 passed.
  - The `prune_neuron`, `prune_synapse`, `prune_parity`, `prune_json`,
    `prune_cleanup`, `prune_splice` and `prune_corpus_if` suites all passed.
  - `./quality.sh`: exit 0.
  - `./scripts/check-downstream-consumers.sh`: exit 0.

## Not checked

- No WASM build (`cargo check --target wasm32-unknown-unknown`). The change
  touches no wasm-gated code.
- The `spec-reviewer` and `standards-reviewer` agents could not be dispatched
  (HTTP 429). Their replacements were general-purpose agents running the same
  brief.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
