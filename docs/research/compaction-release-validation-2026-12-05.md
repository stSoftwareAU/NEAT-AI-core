# Compaction release validation, 2026-12-05

Core [PR #910](https://github.com/stSoftwareAU/NEAT-AI-core/pull/910) is merged
as `ca0a73d326567799f5bf024bb17f68c9d7339ce4`, and its normal release workflows
published [v0.30.2](https://github.com/stSoftwareAU/NEAT-AI-core/releases/tag/v0.30.2)
and the
[immutable WASM bundle](https://github.com/stSoftwareAU/NEAT-AI-core/releases/tag/wasm-bundle-ca0a73d326567799f5bf024bb17f68c9d7339ce4).
This record verifies those downloaded release assets. It does not declare
[family acceptance #780](https://github.com/stSoftwareAU/NEAT-AI-core/issues/780)
or [tracker #775](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775) complete.

The earlier [implementation and performance record](compaction-migration-validation-2026-12-05.md)
and [family inventory snapshot](compaction-family-evidence-2026-12-05.md) remain
historical evidence. Their local development bundle is not the released asset.

## Published identity and verification

The semver release was published at `2026-12-05T04:02:33Z`; the per-commit bundle
was published at `2026-12-05T04:05:17Z`. The
[semver workflow](https://github.com/stSoftwareAU/NEAT-AI-core/actions/runs/47476402322)
and [bundle workflow](https://github.com/stSoftwareAU/NEAT-AI-core/actions/runs/47476402297)
both completed successfully. Both downloaded archives matched their separately
published SHA-256 files. Both embedded revision files name the merged commit.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `wasm_activation-wasm64-pkg.tar.gz` | 511535 | `3de6ae6402991a73b187d251a550dbdc68bbad8e369acee8e161d20c888bf623` |
| wasm64 `wasm_activation_bg.wasm` | 1551064 | `99397e612fec910bfdbb8c96dfc8dc1df653ef36f16defb3ca60e4508e290607` |
| `wasm_activation-pkg.tar.gz` | 473779 | `26a3c714d45b7afe0ba9839ab65cca51e944924a7e791083a42e58580a003e22` |
| wasm32 `wasm_activation_bg.wasm` | 1231019 | `67c91aa0f2ed030760b07f050ab5942bf99ec2e353899d6abdce13868f50dd5b` |

The existing gates were executed against the extracted published archives:

- Both binaries validate and expose the required activation, backpropagation,
  compaction, indexed traced-constant and duplicate-preflight exports in the
  binary and JavaScript glue.
- The wasm64 binary declares i64-indexed memory. Its actual memory grew to
  65,552 pages, beyond the 4 GiB wasm32 ceiling.
- The wasm32 rollback binary declares i32-indexed memory.
- The architecture parity fixture agrees bit-for-bit on all 485 observed
  values between the published binaries.
- All 109 native/WASM compaction golden cases pass against the published
  wasm64 bundle. Structural values are compared exactly; floating-point values
  use the existing comparator's `1e-9` relative tolerance.

To reproduce from the merged core checkout, download all four archive/checksum
assets from the immutable release above into an empty directory, then run:

```sh
sha256sum -c wasm_activation-pkg.tar.gz.sha256
sha256sum -c wasm_activation-wasm64-pkg.tar.gz.sha256
mkdir wasm32 wasm64
tar -xzf wasm_activation-pkg.tar.gz -C wasm32
tar -xzf wasm_activation-wasm64-pkg.tar.gz -C wasm64
```

From the core checkout, with `ARTIFACTS` pointing to that directory:

```sh
deno run --allow-read scripts/check_wasm64_bundle.ts \
  "$ARTIFACTS/wasm64/pkg" --arch wasm64
deno run --allow-read scripts/check_wasm64_bundle.ts \
  "$ARTIFACTS/wasm32/pkg" --arch wasm32
deno run --allow-read scripts/check_wasm_arch_parity.ts \
  "$ARTIFACTS/wasm32/pkg" "$ARTIFACTS/wasm64/pkg"
deno run --allow-read scripts/check_wasm_compact_parity.ts \
  "$ARTIFACTS/wasm64/pkg"
```

These architecture checks do not replace the consumer's compaction parity,
quality or performance gates against its actual published pin.

The core checkout's complete `./quality.sh` also passed after adding this
documentation: 787 shell-harness tests and 1,814 Rust tests across 134 targets
(including doctests), with zero failures and one existing manually invoked
production differential excluded by its normal ignored marker. The earlier
implementation record reports that differential's explicit successful run.
The normal quality run also passed TypeScript checks, lint, formatting, Mermaid,
advisories, native build, all-feature Clippy, documentation and release build.
Markdown lint and spelling checks passed separately. The first sandboxed
attempt could not fetch live JSR metadata; the complete rerun with network
access passed without changing tests or dependency pins.

## Published-bundle performance and score check

The same public driver and 5,292-neuron / 87,096-edge synthetic fixture from the
[implementation record](compaction-migration-validation-2026-12-05.md) were rerun
through NEAT-AI's adapter with the published wasm64 bundle. This used the same
host, seed 1910, one warm-up and three measured repetitions, with competing
builds paused. The [raw report and scorer results](compaction-published-measurements-2026-12-05.json)
are archived alongside this record.

Measured durations were 6,393.852, 6,408.880 and 6,237.690 ms; the median was
6,393.852 ms, compared with the recorded TypeScript baseline median of
9,817.958 ms: a 34.88% latency reduction on this fixture and host. The warm-up
took 8,019.141 ms. This is not a universal latency claim.

Both complete candidate JSON graphs exactly matched the previous canonical
Rust snapshots. The native scorer's 32 synthetic MSE records also reproduced
the earlier scores exactly: original `-14.375502682875526`, safe
`-14.375233601334582`, aggressive `-14.375335800991945`. Both candidates improve
the original score. This does not claim byte-identical TypeScript candidates
or whole-process seeded random-stream equivalence.

The saved published-bundle graphs were also scored with native debug and
optimized release scorers built against released core v0.30.2. Their score,
error, complexity penalty, counts and cost name exactly matched the preceding
scorer results for all three graphs. The raw `scoresCore0302` and
`scoresCore0302Release` sections record these checks. That scorer
consumer was still an unmerged dependency-update candidate at this checkpoint;
the check establishes compatibility and score non-regression, not publication
of its consumer release.

## NEAT-AI published-artifact gate

The final NEAT-AI full quality run passed cleanly against the released artifact:
**10,745 passed, five nested steps, zero failed, 55 existing ignored tests** in
26 minutes 46 seconds. The immutable source snapshot was
`56c98ba386345b0b3574c2f1aa74ce2bcaffc68b`; candidate PR #4211 at `dd781c2`
differs only in the automated version metadata and documentation/comments.
The production code and published artifact are unchanged between them.

This run enabled the static checks, WASM verification and real native Rust
scorer default test lane. Only the optional Discovery library build was
excluded. All three release parity-gate steps passed without skips, including
five dependency-policy tests and eight score tests. The additional published
API, native JSON, typed-transport and semver controls passed 141 tests.
All 26 remote checks on candidate `dd781c2` also passed, including the real
Discovery GPU-off verification that was not built in the local run.

The WASM binary retained the digest recorded above throughout the run; its
generated JavaScript glue SHA-256 was
`bcf481d970b74fd4e292ffff2ea358c8eec1b3dd9197d9912607dc68757b83d8`.
No source or artifact was modified during execution. This replaces the earlier
development-bundle runs as the release-quality evidence; those historical
attempts are retained rather than retroactively described as clean passes.

## Remaining acceptance evidence

### Candidate checkout inventory

The bounded ownership guard passed against the following committed candidate
checkouts. This is an **unmerged candidate inventory**, not a production-release
inventory. The eight named retired TypeScript paths are absent from both HEAD
and disk in all fourteen checkouts. Other paths and algorithms remain outside
that guard's scope.

| Checkout | Inspected HEAD |
| --- | --- |
| NEAT-AI | `dd781c2d34685dd09b46b5d275256d1129435080` |
| NEAT-AI-Backpropagation | `afdc243838bea19ffac1e2d961a86c3b3c81b233` |
| NEAT-AI-Discovery | `378974a11768dd0432fb08c5089fdd1c4e1f37f9` |
| NEAT-AI-Examples | `18d16a7e4a81ad4fd29f69d042b8b3185af2e4e3` |
| NEAT-AI-Explore | `7fc1443a231b93dacbd4c13b0f8d0390e5ab7761` |
| NEAT-AI-Forests | `e98fcc79389fedbd7b8ab228693b783208ca8dc3` |
| NEAT-AI-Lamarck | `3a12bceb9057178e6b965ce249581c86dbd3f1e3` |
| NEAT-AI-Ockham | `7073629114afab215d9d7bdbac856ef53ae98f26` |
| NEAT-AI-Predict | `15ddf53ad448dcadee2f21f1d6d9fc654eadf157` |
| NEAT-AI-Rebase | `68a9ac92e35af8f52e324b159073da37631cfb68` |
| NEAT-AI-Refinery | `07222f4c0a1150c8b8f33ebcf2b2760f38ee016f` |
| NEAT-AI-Snapshot | `b141c326cdb4a602eda0f1bb0e2f01709aa8eda9` |
| NEAT-AI-core | `a88fb1d5fe3c6938b4a97048d59d541ed53f8720` |
| NEAT-AI-scorer | `379ac7d7b930fcd26a0458409995427262ceb979` |

The core candidate adds documentation only; its runtime tree is the published
`ca0a73d` tree. The scorer row is its validated local pin-update candidate,
with all remote checks passed at this checkpoint. Neither row implies the
associated acceptance work is finished. The untouched audit checkouts retain their earlier verification;
this report does not claim a fresh complete test run for every historical row.

### Published dependency updates under review

| Consumer PR | Candidate dependencies | Verification at this checkpoint |
| --- | --- | --- |
| [Ockham #305](https://github.com/stSoftwareAU/NEAT-AI-Ockham/pull/305) | core v0.30.2 | Full quality; 949 tests, real scorer enabled |
| [Rebase #151](https://github.com/stSoftwareAU/NEAT-AI-Rebase/pull/151) | core v0.30.2 | Full quality; 359 Rust tests/doctests |
| [Forests #167](https://github.com/stSoftwareAU/NEAT-AI-Forests/pull/167) | core v0.30.1 + Rebase v0.1.17 | Full quality; 309 Rust tests/doctests and seven real-scorer tests |
| [Predict #64](https://github.com/stSoftwareAU/NEAT-AI-Predict/pull/64) | core v0.30.2 | Full quality; 19 remote checks passed |
| [Lamarck #302](https://github.com/stSoftwareAU/NEAT-AI-Lamarck/pull/302) | core v0.30.2 | Full quality; 1,032 Rust tests, one existing ignored case; 21 remote checks passed |
| [Backpropagation #221](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/pull/221) | core v0.30.2 | Full quality; 382 Rust tests; 13 remote checks passed |
| [scorer #693](https://github.com/stSoftwareAU/NEAT-AI-scorer/pull/693) | core v0.30.2 | Full quality; 717 shell tests, 682 Rust tests, four Python tests; debug and release score parity; all remote checks passed |

All ready consumer PRs listed above have green remote checks, including the
scorer quality and required-check aggregate at `379ac7d`. NEAT-AI #4211 also
has all 26 remote checks passed as recorded above. These PRs still require
their normal reviews and release sequence. Forests
preserves a compatible published core/Rebase pair; once the Rebase update is
released, family sync and Forests verification must run again to consume core
v0.30.2 through the same pair. Do not replace just one side with an unmerged
reference. Examples remains on its production release until the NEAT-AI adapter
release is available.

At this checkpoint, the core release prerequisite is satisfied. Acceptance
still requires the consumer rollout and its evidence:

1. NEAT-AI [PR #4211](https://github.com/stSoftwareAU/NEAT-AI/pull/4211) now pins
   the released revision and archive digest, regenerated through the normal
   build path, with its release parity and full quality gates passed as above.
   It still requires review, merge and publication. Removal sign-off follows NEAT-AI's
   [parity release checklist](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/PARITY_GATE.md#release-checklist).
2. Examples [PR #901](https://github.com/stSoftwareAU/NEAT-AI-Examples/pull/901)
   must consume a published NEAT-AI release exposing the thin adapter, retaining
   its exact graph/report and performance checks. Local development imports
   are not production dependency pins.
3. Every active family repository must use the latest compatible released
   dependencies through standard family sync, including compatible paired
   native dependencies. Each changed consumer needs its own green verification;
   a previously closed audit is not evidence that its current pins are updated.
4. Re-run the ownership guard against the final committed family checkout
   inventory and record the exact revisions, consumer results and remaining
   release steps. The bounded filename guard does not prove arbitrary algorithm
   absence or replace the active-entry-point audit.

Rollback remains versioned: restore the last known-good published dependency
pin and associated digest/bundle together, then rerun that consumer's gates.
Do not restore a second TypeScript implementation as a runtime fallback.
