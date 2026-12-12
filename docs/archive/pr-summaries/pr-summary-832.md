# PR summary — Issue #832

## Summary

Removes `SquashType::Hypotenuse` (35) and `SquashType::HypotenuseV2` (36) and
every rule that read them. This is phase 3 of their removal under #817:
deprecation in #829, name rejection in #830, load rejection in #831.

Part of #832.

**The source change is already on `Develop`.** This branch's PR (#940) was
closed after #941 (Issue #833), which was stacked on it. #941's squash merge
`1b554db` carried both removals into `Develop` as `0.35.0`, and #942 corrected
`RELEASING.md` to say so. Develop was then merged into this branch (`d6116ad`,
every conflict resolved to Develop's side). Its tree is byte-identical to
`Develop` `fa4021f` (tree `34ca722`), so this PR adds only this summary. It
closes the issue with the evidence below. The change reviewed is the #832 diff,
`git diff 692f1c5 cb887b9` (the pre-merge head).

What the #832 diff does:

- `squash.rs`:
  - deletes both variants, their `From<u8>` arms, the `apply_squash` arm and the
    `aggregate_squash_patterns!` entries;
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
- `creature_validate_packed.rs`: `squash_name_for` returns `UNKNOWN_SQUASH` for
  codes 35 and 36. `SquashType::from` now maps them to `Identity`.
- Tests of the deleted behaviour are removed, in `range.rs`,
  `squash_profile_parity.rs`, `creature/roundtrip.rs`, `prune_synapse.rs`,
  `aggregate_squash_set.rs`, `compact_remove_neuron.rs` and `prune_cleanup.rs`.
  All but one of the `#[allow(deprecated)] // #832` lines from #829 are removed.
  The one left is `neat-core/src/unsquash.rs:624`; see Standards Review.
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
`squash_name_for` reverted to the pre-change `code <= Mean` test. The same test
**FAILED** with `left: "IDENTITY"`, `right: "UNKNOWN_SQUASH"`. This is the exact
regression the criterion names. The mutation was reverted.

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

- `prune_rewrite` `TABLE`: Minimum, Maximum and Mean still go to `Identity`, and
  If still goes to `None`. Only the HYPOT rows and the `bias` argument of
  `replacement` were removed.
- The `MEAN → LOGISTIC` clamp refusal is kept.
- Sweep sizes changed only by the removed pair: `6` became `4`, and `6 - 2`
  became `4`.
- `(38 - RETIRED.len()) * 7` became `(38 - 2) * 7`, the same number.
- The prune_synapse bound literals for Min/Max/Mean/Identity are unchanged.
- `./quality.sh` runs the whole suite green (below).

**Gates.**

- `scripts/check-downstream-consumers.sh` (clone mode): ✅ all 7 registered
  consumers compile, including NEAT-AI-scorer and NEAT-AI-Backpropagation;
  exit 0.
- `cargo check -p neat-core --target wasm32-unknown-unknown` **could not run
  locally**. This host's standalone `rustc 1.99.1` ships only the aarch64 std,
  has no rustup, and its sysroot is not writable, so it fails with
  `E0463 can't find crate for std`. The same tree, `fa4021f`, built for wasm32
  in CI: "Publish wasm_activation bundle" run 48922895459 passed the steps
  "Build wasm32 wasm_activation bundle", "Build wasm64 …", "Check wasm32 /
  wasm64 numeric parity" and "Verify published bundle (wasm32)".
- `./quality.sh` at HEAD `d6116ad`: "✅ All quality checks passed!", exit 0, 145
  `test result: ok` lines, no `FAILED` and no `not ok`.
- Version: `0.34.0` → `0.35.0` in `1b554db`, the merge that carried this diff.
  That is a minor bump, which is the pre-1.0 breaking signal.

## Remaining `Hypotenuse` / `HYPOT` mentions under `neat-core/src`

`grep -rnE 'Hypotenuse|HYPOT' neat-core/src` at HEAD. Each mention stays because
it documents the retirement or a rejection path. None is a live variant or rule.

| Site                                  | Why it stays                                                                                                                |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `squash.rs:37-38`                     | Enum doc: codes 35/36 are retired and rejected at load, and the doctest gate is explained.                                  |
| `squash.rs:55`, `:67`                 | The `compile_fail` doctests that name the removed variants. They are the removal gate.                                      |
| `squash.rs:144`                       | The retired-code comment where the variants were: never reuse 35/36.                                                        |
| `network.rs:91`                       | Doc on `NetworkError::RetiredSquashCode`, the #831 load-rejection error.                                                    |
| `network.rs:406`, `:431`              | Doc and comment on the #831 loader check that refuses codes 35/36.                                                          |
| `creature.rs:554`                     | `parse_squash_name` doc: the names are rejected as unknown (#830 rejection path).                                           |
| `creature_validate_packed.rs:1073`    | Doc on the test pinning `squash_name_for` to `UNKNOWN_SQUASH` for 35/36.                                                    |
| `loss.rs:2098`                        | Test comment: a HYPOT network cannot load (#831), so the dispatch sweep covers four aggregates.                             |
| `compact_unity_constant.rs:7`         | Port note: TypeScript still routes `HYPOT`/`HYPOTv2` there, and core rejects the names (#830).                              |
| `compact_zero_weight.rs:401`          | Port note on `shouldAlwaysKeep`: `HYPOTv2` is an unknown name in core (#830).                                               |
| `compact_remove_neuron.rs:40`, `:158` | Port notes: `HYPOT`/`HYPOTv2` are unknown names (#830) and take the bias fold.                                              |
| `prune_neuron.rs:1006`                | Doc on `TargetOutcome::Folded`: its conversion is always `None` since #832. See Standards Review: the field itself is dead. |
| `simd.rs:6-7`, `:37`                  | #833's note that the sum-of-squares kernels for the retired squashes were removed.                                          |

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A compile_fail doctest naming SquashType::Hypotenuse , and one
  naming SquashType::HypotenuseV2 , each sit beside a passing doctest of the
  same shape naming SquashType::Mean . Both compile_fail tests are seen red
  before the variants are deleted. — evidence:
  `neat-core/src/squash.rs:46-68 (doctests at lines 46/52/58/64: two compile_fail ok and two Mean ok at HEAD); /tmp/q832-redruns.log:99,101 shows both compile_fail doctests red at 692f1c5 with "Test compiled successfully, but it's marked compile_fail "`
  — reviewer: met
- **met** — Written first and seen red: the packed-validation name for codes 35
  and 36 is the unknown name, not IDENTITY . — evidence:
  `neat-core/src/creature_validate_packed.rs::tests::retired_squash_codes_read_back_as_the_unknown_name (ok at HEAD); /tmp/q832-redruns.log:123 red with left: "HYPOT" before the change, and :161 red with left: "IDENTITY" when the guard is reverted`
  — reviewer: met
- **met** — The loader rejection from #831 still holds for codes 35 and 36. —
  evidence:
  `neat-core/tests/compiled_network_encapsulation.rs::the_loaders_refuse_retired_squash_codes_35_and_36 (ok at HEAD, 8/8 passed in that file)`
  — reviewer: met
- **met** — Every existing MEAN , MINIMUM , MAXIMUM and IF test passes with
  unchanged expected values. — evidence:
  `neat-core/src/prune_rewrite.rs TABLE (Min/Max/Mean→Identity, If→None unchanged); neat-core/tests/prune_cleanup.rs:1231 count is the same number; /tmp/q832-quality.log shows ./quality.sh green with no FAILED`
  — reviewer: met
- **met** — The PR summary lists every remaining mention of Hypotenuse or HYPOT
  under neat-core/src and why it stays (the retired-code comment and the
  rejection paths). — evidence:
  `docs/archive/pr-summaries/pr-summary-832.md "Remaining Hypotenuse / HYPOT mentions" table covers all 19 grep hits at HEAD ( grep -rnE 'Hypotenuse|HYPOT' neat-core/src )`
  — reviewer: met
- **partial** — scripts/check-downstream-consumers.sh passes, cargo check -p
  neat-core --target wasm32-unknown-unknown passes, ./quality.sh exits 0, and
  the version takes a minor bump. — evidence:
  `/tmp/q832-gates.log (all 7 consumers compile, exit 0); /tmp/q832-quality.log ("All quality checks passed", exit 0); version 0.34.0→0.35.0 in 1b554db; CI run 48922895459 "Build wasm32 wasm_activation bundle" passed on the identical tree fa4021f`
  — reviewer: partial — reason: the literal local cargo check --target
  wasm32-unknown-unknown fails with E0463 because this host's toolchain has no
  wasm32 std, so wasm32 is shown only through the CI build of the same tree

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — dead code (delete anything left without a caller):
  TargetOutcome::Folded 's Option<SquashConversion> is always None once
  zero_edge_rewrite was deleted, yet its readers remain — evidence:
  `neat-core/src/prune_neuron.rs:1012` — reason: pre-existing, filed #943
- **violation** — dead code (leftover locals): bias_delta / residual_variance
  locals left over from the removed folds_a_magnitude branch — evidence:
  `neat-core/src/prune_neuron.rs:1076` — reason: pre-existing, filed #943
- **violation** — dead code in a test oracle: the f64 bias column of the
  prune_rewrite TABLE only feeds the failure message — evidence:
  `neat-core/src/prune_rewrite.rs:194` — reason: pre-existing, filed #943
- **violation** — stale doc: the aggregate list still includes "the root of the
  sum of squares" (the HYPOT reduction) — evidence:
  `neat-core/src/prune_neuron.rs:968` — reason: pre-existing, filed #943
- **violation** — dead [allow(deprecated)] // #832 that can no longer fire —
  evidence: `neat-core/src/unsquash.rs:624` — reason: pre-existing, filed #943
- **violation** — one owner per rule (principle 10): the retired-code set 35 36
  has two production copies and no shared predicate — evidence:
  `neat-core/src/creature_validate_packed.rs:642` — reason: pre-existing, filed
  #944
- **violation** — oracle rule 3 (derive magic numbers): sweep count (38 - 2) 7
  is bare literals instead of a derivation — evidence:
  `neat-core/tests/prune_cleanup.rs:1231` — reason: pre-existing, filed #945
- **violation** — stale doc (count): "A seventh aggregate" where every other
  site says fifth — evidence: `neat-core/tests/compact_remove_neuron.rs:384` —
  reason: pre-existing, filed #945
- **violation** — doctest gate hygiene: the two passing Mean doctests are
  byte-identical, ![allow(deprecated)] names a lint that can no longer fire, and
  Mean is still documented as "Deprecated" — evidence:
  `neat-core/src/squash.rs:53` — reason: pre-existing, filed #945
- **clean** — this branch's diff against Develop adds only
  docs/archive/pr-summaries/pr-summary-832.md: no new code, no unsafe, no
  public-API change. Breaking-change signalling (minor bump plus RELEASING.md
  entry), the single aggregate membership list ( is_aggregate /
  aggregate_squash_patterns! ), the independent
