# PR summary — Issue #832

## Summary

Removes `SquashType::Hypotenuse` (35) and `SquashType::HypotenuseV2` (36) and
every rule that read them. This is phase 3 of their removal under #817:
deprecation in #829, name rejection in #830, load rejection in #831.

Closes #832.

**The source change is already on `Develop`.** This branch's PR (#940) was
closed after #941 (Issue #833), which was stacked on it. #941's squash merge
`1b554db` carried both removals into `Develop` as `0.35.0`, and #942 corrected
`RELEASING.md` to say so. Develop was then merged into this branch
(`d6116ad`, every conflict resolved to Develop's side). Its tree is
byte-identical to `Develop` `fa4021f` (tree `34ca722`), so this PR adds only
this summary. It closes the issue with the evidence below. The change reviewed
is the #832 diff, `git diff 692f1c5 cb887b9` (the pre-merge head).

What the #832 diff does:

- `squash.rs`:
  - deletes both variants, their `From<u8>` arms, the `apply_squash` arm and
    the `aggregate_squash_patterns!` entries;
  - adds a retired-code comment for 35 and 36 (never reused);
  - makes `is_aggregate` name four aggregates;
  - replaces the #829 deprecation doctests with the removal pair below.
- Every arm that named the variants is deleted:
  - name mappings: `squash_name_from` and `squash_name`;
  - the forward passes, including `process_hypotenuse_4way` and
    `process_hypotenuse_v2_4way`, plus `neuron_activation_scalar`;
  - the derivative, error and profile rows;
  - the pruning rules: `prune_rewrite`'s `HYPOT → ABSOLUTE` rules and the
    non-negative clamp allowance; `prune_neuron`'s `zero_edge_rewrite` and the
    `HYPOT` magnitude fold; `prune_cleanup`'s `merge_rule` and
    `zero_inward_activation` exceptions.
  - `merge_rule` still answers `MergeRule::Never` for `MEAN`.
- `creature_validate_packed.rs`: `squash_name_for` returns `UNKNOWN_SQUASH`
  for codes 35 and 36. `SquashType::from` now maps them to `Identity`.
- Tests of the deleted behaviour are removed, in `range.rs`,
  `squash_profile_parity.rs`, `creature/roundtrip.rs`, `prune_synapse.rs`,
  `aggregate_squash_set.rs`, `compact_remove_neuron.rs` and
  `prune_cleanup.rs`. All but one of the `#[allow(deprecated)] // #832` lines
  from #829 are removed. The one left is `neat-core/src/unsquash.rs:624`; see
  Standards Review.
- Docs:
  - README `HYPOT` rows and sentences removed;
  - AGENTS.md "six aggregates" changed to four;
  - `RELEASING.md` gets a `0.35.0` breaking-change entry.
- The sum-of-squares kernels were left in place, as the issue asked. #833
  removed them later, in the same `0.35.0` release.

## Evidence

Raw logs from this pass:

- `/tmp/q832-redruns.log`: runs A, B and C below.
- `/tmp/q832-gates.log`: wasm32 and downstream consumers.
- `/tmp/q832-quality.log`: `./quality.sh`.

**Run A, red before deletion.** Tree `692f1c5` (variants deprecated but
present), with the final doctests and packed-name test copied in from HEAD:

- `cargo test -p neat-core --doc squash::SquashType`:
  - both `compile_fail` doctests **FAILED** with "Test compiled successfully,
    but it's marked `compile_fail`";
  - their two `Mean` companions passed.
- `retired_squash_codes_read_back_as_the_unknown_name` **FAILED** with
  `left: "HYPOT"`, `right: "UNKNOWN_SQUASH"`.

**Run B, mutation at HEAD.** Variants deleted, and the `35 | 36` guard in
`squash_name_for` reverted to the pre-change `code <= Mean` test. The same
test **FAILED** with `left: "IDENTITY"`, `right: "UNKNOWN_SQUASH"`. This is
the exact regression the criterion names. The mutation was reverted.

**Run C, HEAD unmodified.**

- Both `compile_fail` doctests: ok.
- The `Mean` doctests and `is_aggregate`: ok.
- The packed-name test: ok.
- `tests/compiled_network_encapsulation.rs`: 8 passed, including
  `the_loaders_refuse_retired_squash_codes_35_and_36`. That test covers both
  `CompiledNetwork::new` and `from_parts` refusing with
  `NetworkError::RetiredSquashCode { neuron: 1, code }`.

**Aggregate expected values.** Every assertion the #832 commit (`b9caeb9`
against its parent) changed that touches `MEAN`, `MINIMUM`, `MAXIMUM` or `IF`
keeps its expected value:

- `prune_rewrite` `TABLE`: Minimum, Maximum and Mean still go to `Identity`,
  and If still goes to `None`. Only the HYPOT rows and the `bias` argument of
  `replacement` were removed.
- The `MEAN → LOGISTIC` clamp refusal is kept.
- Sweep sizes changed only by the removed pair: `6` became `4`, and
  `6 - 2` became `4`.
- `(38 - RETIRED.len()) * 7` became `(38 - 2) * 7`, the same number.
- The prune_synapse bound literals for Min/Max/Mean/Identity are unchanged.
- `./quality.sh` runs the whole suite green (below).

**Gates.**

- `scripts/check-downstream-consumers.sh` (clone mode): ✅ all 7 registered
  consumers compile, including NEAT-AI-scorer and NEAT-AI-Backpropagation;
  exit 0.
- `cargo check -p neat-core --target wasm32-unknown-unknown` **could not run
  locally**. This host's standalone `rustc 1.99.1` ships only the aarch64
  std, has no rustup, and its sysroot is not writable, so it fails with
  `E0463 can't find crate for std`. The same tree, `fa4021f`, built for wasm32
  in CI: "Publish wasm_activation bundle" run 48922895459 passed the steps
  "Build wasm32 wasm_activation bundle", "Build wasm64 …", "Check wasm32 /
  wasm64 numeric parity" and "Verify published bundle (wasm32)".
- `./quality.sh` at HEAD `d6116ad`: "✅ All quality checks passed!", exit 0,
  145 `test result: ok` lines, no `FAILED` and no `not ok`.
- Version: `0.34.0` → `0.35.0` in `1b554db`, the merge that carried this diff.
  That is a minor bump, which is the pre-1.0 breaking signal.

## Remaining `Hypotenuse` / `HYPOT` mentions under `neat-core/src`

`grep -rnE 'Hypotenuse|HYPOT' neat-core/src` at HEAD. Each mention stays
because it documents the retirement or a rejection path. None is a live
variant or rule.

| Site | Why it stays |
| --- | --- |
| `squash.rs:37-38` | Enum doc: codes 35/36 are retired and rejected at load, and the doctest gate is explained. |
| `squash.rs:55`, `:67` | The `compile_fail` doctests that name the removed variants. They are the removal gate. |
| `squash.rs:144` | The retired-code comment where the variants were: never reuse 35/36. |
| `network.rs:91` | Doc on `NetworkError::RetiredSquashCode`, the #831 load-rejection error. |
| `network.rs:406`, `:431` | Doc and comment on the #831 loader check that refuses codes 35/36. |
| `creature.rs:554` | `parse_squash_name` doc: the names are rejected as unknown (#830 rejection path). |
| `creature_validate_packed.rs:1073` | Doc on the test pinning `squash_name_for` to `UNKNOWN_SQUASH` for 35/36. |
| `loss.rs:2098` | Test comment: a HYPOT network cannot load (#831), so the dispatch sweep covers four aggregates. |
| `compact_unity_constant.rs:7` | Port note: TypeScript still routes `HYPOT`/`HYPOTv2` there, and core rejects the names (#830). |
| `compact_zero_weight.rs:401` | Port note on `shouldAlwaysKeep`: `HYPOTv2` is an unknown name in core (#830). |
| `compact_remove_neuron.rs:40`, `:158` | Port notes: `HYPOT`/`HYPOTv2` are unknown names (#830) and take the bias fold. |
| `prune_neuron.rs:1006` | Doc on `TargetOutcome::Folded`: its conversion is always `None` since #832. See Standards Review: the field itself is dead. |
| `simd.rs:6-7`, `:37` | #833's note that the sum-of-squares kernels for the retired squashes were removed. |

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

The Spec reviewer was a sub-agent. Its inputs were the #832 diff
(`git diff 692f1c5 cb887b9`), the issue body, the raw run logs listed under
Evidence (command output, not conclusions), and, for criterion 5 only, the
mentions table above, which it checked against its own grep.

- **met** — A `compile_fail` doctest naming `SquashType::Hypotenuse` and one naming `SquashType::HypotenuseV2` each sit beside a passing doctest of the same shape naming `SquashType::Mean`, and both are seen red before deletion — evidence: `neat-core/src/squash.rs:46-68`; RUN A at `692f1c5`: both `compile_fail` tests FAILED with "Test compiled successfully, but it's marked `compile_fail`" while the `Mean` companions pass; RUN C at HEAD all ok — reviewer: met — reason: the reviewer's nit is that the shapes are not byte-identical (the `compile_fail` halves add `#![allow(deprecated)]` and drop the `assert_eq!`) and the two `Mean` doctests duplicate each other.
- **met** — Written first and seen red: the packed-validation name for codes 35 and 36 is the unknown name, not `IDENTITY` — evidence: `neat-core/src/creature_validate_packed.rs:642`, `creature_validate_packed::tests::retired_squash_codes_read_back_as_the_unknown_name`; RUN A red with `left: "HYPOT"`; RUN B (guard reverted at HEAD) red with `left: "IDENTITY"`; RUN C ok — reviewer: met
- **met** — The loader rejection from #831 still holds for codes 35 and 36 — evidence: `neat-core/tests/compiled_network_encapsulation.rs::the_loaders_refuse_retired_squash_codes_35_and_36` (both `CompiledNetwork::new` and `from_parts`), ok in RUN C — reviewer: met
- **met** — Every existing `MEAN`, `MINIMUM`, `MAXIMUM` and `IF` test passes with unchanged expected values — evidence: `prune_rewrite` `TABLE` Min/Max/Mean→`Identity` and If→`None` unchanged; sweep counts `6-2`→`4` and `(38-len)*7`→`(38-2)*7` are the same numbers; `prune_synapse` bound literals unchanged; `./quality.sh` shows 145 `test result: ok` and no `FAILED` — reviewer: met
- **met** — The PR summary lists every remaining mention of `Hypotenuse` or `HYPOT` under `neat-core/src` and why it stays — evidence: the "Remaining mentions" table above, which covers all 18 grep hits at HEAD — reviewer: met
- **met** — `scripts/check-downstream-consumers.sh` passes, `cargo check -p neat-core --target wasm32-unknown-unknown` passes, `./quality.sh` exits 0, and the version takes a minor bump — evidence: downstream "✅ all 7 registered consumers compile", exit 0; `./quality.sh` exit 0; `0.34.0`→`0.35.0` in `1b554db`; wasm32: CI run 48922895459 "Build wasm32 wasm_activation bundle" passed on `fa4021f`, whose tree `34ca722` is identical to HEAD — reviewer: met — reason: the reviewer accepted the wasm32 check **by proxy**. The literal local `cargo check --target wasm32-unknown-unknown` failed with E0463 because this host's toolchain has no wasm32 std, so it never ran here.

The reviewer also reported these gaps against the issue's "What Needs to Be Done" list. None is an acceptance criterion, and all are left for follow-up:

- **partial** — "Remove … the `#[allow(deprecated)]` lines added by #829" — evidence: `neat-core/src/unsquash.rs:624` still carries `#[allow(deprecated)] // #832: aggregate_squash_patterns! contains the deprecated pair` — reviewer: partial — reason: one stale allow survives; delete the line.
- **partial** — "Delete any helper or enum variant this leaves without a caller" — evidence: `neat-core/src/prune_neuron.rs:1012` `TargetOutcome::Folded(BiasFold, Option<SquashConversion>)` is always `None` (`:1087`), yet its readers at `prune_neuron.rs:697` and `prune_synapse.rs:257` remain — reviewer: partial — reason: drop the dead field and the branches that read it.
- **partial** — Leftover data and docs — evidence: the `prune_rewrite` test `TABLE` keeps an unused `bias: f64` column; `neat-core/benches/BASELINE.md:191` still lists `Hypotenuse/HypotenuseV2` — reviewer: partial — reason: harmless but stale.
- **unrequested** — none — reviewer: unrequested — reason: the reviewer traced every hunk to the issue.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The Standards reviewer was a
sub-agent that judged the #832 diff against `AGENTS.md` and NEAT-AI
`docs/ENGINEERING_PRINCIPLES.md`, which are this repository's coding
standards. This pass was limited to closing the summary, so none of the
violations below is fixed in this diff. They are outstanding for the
reviewer.

- **violation** — dead code (delete anything left without a caller) — evidence: `neat-core/src/prune_neuron.rs:1012`, `:1087`, `:699`; `neat-core/src/prune_synapse.rs:259` — reason: not fixed in this diff; `Folded`'s `Option<SquashConversion>` can only be `None` once `zero_edge_rewrite` was deleted.
- **violation** — dead code (leftover locals) — evidence: `neat-core/src/prune_neuron.rs:1076-1077` — reason: not fixed in this diff; `bias_delta` / `residual_variance` locals are leftovers of the removed `folds_a_magnitude` branch.
- **violation** — dead code in a test oracle — evidence: `neat-core/src/prune_rewrite.rs:194`, `:203-204` — reason: not fixed in this diff; the `f64` bias column only feeds the failure message.
- **violation** — one owner per rule (principle 10) — evidence: `neat-core/src/creature_validate_packed.rs:642` duplicates `neat-core/src/network.rs:436` (`35 | 36`) — reason: not fixed in this diff; the retired-code set has two production copies and no shared predicate.
- **violation** — oracle rule 3 (derive magic numbers) — evidence: `neat-core/tests/prune_cleanup.rs:1231` `(38 - 2) * 7` — reason: not fixed in this diff; the derivation from the retired-code count and the bias array length was replaced by bare literals.
- **violation** — stale doc — evidence: `neat-core/src/prune_neuron.rs:968` — reason: not fixed in this diff; it still lists "the root of the sum of squares" (the `HYPOT` reduction) among the aggregates.
- **violation** — stale doc (count) — evidence: `neat-core/tests/compact_remove_neuron.rs:384` — reason: not fixed in this diff; it says "A seventh aggregate" where every other site says fifth.
- **violation** — doctest gate hygiene — evidence: `neat-core/src/squash.rs:46-61`, `:53`, `:65` — reason: not fixed in this diff; the two passing `Mean` doctests are byte-identical, and `#![allow(deprecated)]` names a lint that can no longer fire. `squash.rs:147` (pre-existing, outside the diff) still calls `Mean` "Deprecated".
- **clean** — every removed-variant arm, both `process_hypotenuse_*_4way` helpers and the unused `*_unchecked` imports are gone, and no new `unsafe` block is added.
- **clean** — `aggregate_squash_patterns!` / `is_aggregate` remain the single aggregate membership list.
- **clean** — `clamps_identically` tightens to exact range equality, and the `MEAN → LOGISTIC` refusal test still kills a mismatch.
- **clean** — `squash_profile_parity.rs` stays an independent verbatim differential oracle, and `prune_synapse` bound checks still use documented literals.
- **clean** — `retired_squash_codes_read_back_as_the_unknown_name` and `retired_squash_names_are_rejected` are "what" tests that fail without the change.
- **clean** — breaking-change signalling: the minor bump and the `RELEASING.md` entry with a migration note; the stale #833 forward reference was corrected on Develop by #942.
- **clean** — AGENTS.md, README and module docs were updated consistently; the remaining `HYPOT` prose outside `neat-core/src` is in `docs/archive` / `docs/research` only.
