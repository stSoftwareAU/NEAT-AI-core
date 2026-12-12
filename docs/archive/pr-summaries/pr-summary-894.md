# PR summary — Issue #894

## Summary

`compact_creature` (`neat-core/src/compact_creature.rs`) used to run its safe
sequence once, so a simplification exposed late in a pass, such as a constant
`IF` condition that cleanup creates after `collapse_constant_if` has already
run, was left in place. The safe sequence (rules 1–9 plus cleanup) now repeats
until a pass records no content change:

- `Aggressive` re-runs that sequence to stability after its speculative prune.
- `PostPrune` repeats its cleanup stage to stability.
- The Issue #814 exactness probe judges **every** pass, so an exact earlier pass
  is kept when a later pass is rejected.
- `CompactReport.passes` counts the passes, and the JSON/WASM ABI now reports it
  as `"passes"`.
- Rules 1 (`ComplementBypass`) and 2 (`IdentityChainFold`) rewrite at most one
  neuron per call. Each now repeats **within** a pass until it reports no
  change, so K independent bypasses or relays settle in one changing pass. They
  no longer need K + 1 full passes of the whole sequence.

This is a breaking change (documented runtime behaviour plus a new public
field): the branch is `0.32.0`, the commit carries a `BREAKING CHANGE:` footer,
and `RELEASING.md` has a `0.32.0` breaking-change log entry. Closes #894.

## Spec

### Intent and Rationale

- Iteration wraps the existing pipeline, `safe_pass_to_stability` around
  `safe_pass` and `cleanup_to_stability` around `cleanup_step`. No rule or
  traversal is duplicated, and orphan removal stays the shared
  `cleanup_creature` primitive.
- Both wrappers run through one private loop, `iterate_to_stability`.
- A pass that changes only ordering counts as stable, and the steps it recorded
  are dropped. As a result `steps` lists only real rewrites, and a second call
  on the result is a `NoOp` with `passes == 1`. There is one exception. The
  probe is armed per call, from the creature that call receives. Suppose a later
  pass was rejected and the accepted passes had removed every role-typed `IF`
  and discontinuous neuron. Then a further call is unarmed and applies the
  rejected rewrite, as it would for any creature without those structures. That
  behaviour is pinned by
  `a_further_call_on_a_disarmed_result_applies_the_rewrite_the_probe_rejected`
  and documented in `RELEASING.md`, `CompactReport::passes` and the module doc.

### Essential Design Decisions

- **Non-progress bound.** Each loop's pass cap is
  `8 + 4 · (neurons +
  synapses)` of the creature entering it, the cleanup
  engine's own shape. A fixed cap would refuse a long cascade still making
  progress, because a rewrite one rule exposes for another still settles one
  pass at a time. Only a rewrite cycle reaches the cap, and it fails as
  `CleanupError::NotStable` with no creature.
- **Rules 1 and 2 repeat within a pass.** `bypass_complement_with_tags` and
  `fold_identity_chain_with_tags` each remove at most one neuron per call. In
  `safe_pass`, each is now called in a loop until it reports no change. The
  deadline is consulted before every call, and each rewrite is recorded as one
  step. Every changing call removes a neuron, so each loop ends. The pre-PR
  verifier found the cost of the earlier form: one full pass (ten rules plus
  three `canonical_order` clone-and-sorts) per independent rewrite.
- **Deadlines and incumbent.** The deadline is consulted before every rule of
  every pass (and before every repeated rule-1/rule-2 call), and expiry is
  `CompactError::DeadlineExceeded` with no creature.
  `compact_creature_variants_until` reports aggressive-stage failures in its
  `aggressive` field and keeps the safe result.
- **Exactness probe per pass.** When the reference carries a role-typed `IF` or
  a discontinuous squash, a pass whose probe outputs move is discarded and ends
  the loop. Its creature and tag transfers are rolled back, and the last
  accepted pass is kept with its steps. A rejected first pass is a `NoOp` with
  `passes == 1`, as on the base. `Safe` and the safe stage of `Aggressive` probe
  against the input. The `Aggressive` continuation probes against the post-prune
  creature it starts from. It is armed when **either** the call's input or that
  creature carries the structure. The callers decide arming through
  `probe_armed`, at both continuation sites (`compact_pipeline` and
  `compact_creature_variants_until`). The safe stage's accepted passes can
  remove the very `IF` or STEP that armed the probe. An unarmed continuation
  would then re-apply the rewrite the safe stage had just rejected, and the
  pre-PR verifier found that on this branch. Unarmed, no clone is taken. One
  probe at the end would discard an exact first pass the base accepted; the
  pre-PR verifier found that on #934.
- **MCMC and edges.** Only the first pass receives the caller's
  `McmcAcceptance`, so a call still makes one proposal round. No rewrite here
  creates exact-zero or tiny edges; producer constructors are #908's scope, and
  this PR does not depend on it.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@45b519791fe0 — since
  2026-12-03T08:55:29Z (issue opened). The worker's check was **not verified**
  because the issue names `compact_creature.rs` without its directory. I ran
  `gh api "repos/…/commits?sha=Develop&since=…&path=neat-core/src/compact_creature.rs"`.
  It lists only `ca0a73d326` (#910), which does not iterate the pipeline. The
  repository has no `INTENT.md`. Classification: **actionable**.
- #893 (the dependency) is closed. #908 is open and deliberately not a
  prerequisite, as the issue's no-cycle note asks.
- NEAT-AI-scorer pins `neat-core` by git tag (`v0.31.10`). The authoritative
  scorer runs under Evidence use two throwaway clones of its `Develop` head
  (`396d576`) in `/tmp`. One has its dependency repointed by path at this
  branch, and the other at base `Develop` (`45b5197`, `0.31.13`). The host's
  shared scorer checkout was left untouched.

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    S["safe_pass: rules 1–9 + cleanup"] --> P{"probe armed and outputs moved?"}
    P -- "yes" --> R["restore pre-pass creature and tags; stop"]
    P -- "no" --> C{"content changed?"}
    C -- "yes, below the size-derived cap" --> S
    C -- "yes, cap reached" --> E["Err(CleanupError::NotStable)"]
    C -- no --> D["drop order-only steps, return"]
    A["Aggressive: aggressive_prune + cleanup"] --> S
```

- Measured pass counts:
  - 2 at both large scale classes, and 3 in Aggressive mode;
  - 2 for the multi-hop orphan chain;
  - 4 for the exposed-`IF` fixture, and 2 for the five-relay chain;
  - 2 for an `n`-relay IDENTITY chain (`n` = 70 and 200 in the tests), whatever
    its length;
  - 2 for K independent COMPLEMENT bypasses (K = 1, 12 and 40 in the tests);
  - 2 for the late-constant STEP fixture, where pass 1 is accepted and pass 2 is
    rejected by the probe;
  - 1 for a no-op, and 1 for a probe-rejected first pass.
- The example
  `cargo run --release -p neat-core --example compact_fixed_point_measure`
  measures pass count, allocation, runtime, before/after size and output error.
  It wraps `System` in a counting global allocator; output MSE is against the
  original over 64 probe records. These figures were re-run at the head after
  the in-pass repetition of rules 1 and 2. Passes, sizes, allocation and MSE are
  unchanged from the previous head, because the scale fixture holds no
  COMPLEMENT or relay. Runtime is indicative only, on a shared, parallel host.

  | Class      | Mode       | Passes | Neurons     | Synapses      | Allocated  | Alloc calls | Peak live | Runtime | Output MSE |
  | ---------- | ---------- | ------ | ----------- | ------------- | ---------- | ----------- | --------- | ------- | ---------- |
  | Medium     | Safe       | 2      | 1054 → 1004 | 12938 → 12438 | 109.5 MiB  | 1,345,614   | 16.4 MiB  | 93 ms   | 2.8e-15    |
  | Medium     | Aggressive | 3      | 1054 → 1004 | 12938 → 12038 | 177.0 MiB  | 2,172,917   | 16.4 MiB  | 134 ms  | 1.3e-13    |
  | Production | Safe       | 2      | 5292 → 5092 | 85836 → 83436 | 728.5 MiB  | 8,631,472   | 109.8 MiB | 811 ms  | 8.4e-15    |
  | Production | Aggressive | 3      | 5292 → 5092 | 85836 → 81436 | 1169.9 MiB | 13,969,298  | 109.8 MiB | 1154 ms | 4.2e-13    |

- Independent COMPLEMENT bypasses at production scale (the pre-PR verifier's
  finding). I used the production scale fixture plus K chains
  `input -> COMPLEMENT -> LOGISTIC -> output-0`, in Safe mode with a release
  build, via a throwaway example that is not committed. Before is the previous
  head (`2a752b4`); after is this head:

  | K  | Passes before | Runtime before | Passes after | Runtime after | Result (neurons / synapses), both |
  | -- | ------------- | -------------- | ------------ | ------------- | --------------------------------- |
  | 0  | 2             | 0.78 s         | 2            | 0.76 s        | 5092 / 83436                      |
  | 10 | 11            | 3.44 s         | 2            | 0.81 s        | 5102 / 83456                      |
  | 40 | 41            | 12.57 s        | 2            | 1.04 s        | 5132 / 83516                      |

- Authoritative scorer at production scale. This run used NEAT-AI-scorer's
  `compaction_bench`, with its defaults: the production shape, a 200 MB corpus
  of 19,904 records, the plain base plus 8 compactable variants, and 3
  alternating repeats. Both modes ran through the scorer's own directory-mode
  scoring (CPU, MSE, full corpus), once against base `Develop` and once against
  this branch after the continuation-arming fix:

  | Mode       | Core         | Changed | Hidden / synapses (variant-00) | Max rel. error delta vs original | Score vs base candidate      | Compaction ms (9 creatures) |
  | ---------- | ------------ | ------- | ------------------------------ | -------------------------------- | ---------------------------- | --------------------------- |
  | Safe       | base 0.31.13 | 9/9     | 7809/65701 → 7526/63765        | 8.40e-9 (within tolerance)       | —                            | 3,922                       |
  | Safe       | head 0.32.0  | 9/9     | 7809/65701 → 7525/63764        | 8.45e-9 (within tolerance)       | ≥ base on 9/9, up to +1.1e-7 | 9,085                       |
  | Aggressive | base 0.31.13 | 9/9     | 7809/65701 → 7511/63452        | 6.03e-4                          | —                            | 5,095                       |
  | Aggressive | head 0.32.0  | 9/9     | 7809/65701 → 7510/63451        | 6.03e-4                          | ≥ base on 9/9, up to +1.1e-7 | 12,583                      |

  - The fixed point removes one more hidden neuron and one more synapse on each
    of the 8 variants: a second `complementBypass` that pass 1 exposed. On the
    plain base it changes nothing.
  - The head candidate's authoritative error stays within 2.6e-9 (relative) of
    the base candidate's.
  - The head candidate's score is never below the base candidate's. In Safe mode
    it beats the original on all 9 creatures, by 4.8e-5 to 5.8e-5.
  - Aggressive's 6.03e-4 relative error delta is identical on the base, because
    the speculative prune is unchanged.
  - Compaction takes 2.3–2.5× longer, because of the extra passes. Scoring time
    is unchanged.
  - This scorer run predates the in-pass repetition of rules 1 and 2 and was not
    re-run after it, so its compaction times and candidates are not evidence for
    the head. The repetition only lets a rule-1 or rule-2 rewrite happen in an
    earlier pass. Whether these candidates or their timings changed was not
    checked on the scorer.
- The scorer's own suites, compiled against this branch after the fix:
  `rust_scorer/tests/compaction_score_parity.rs` passed 6/6 (among them
  `safe_candidates_keep_error_and_never_raise_structural_cost`,
  `noop_candidate_scores_bit_identically` and
  `native_and_wasm_abi_candidates_are_identical_and_score_identically`), and
  `compaction_bench_smoke.rs` passed 3/3.
- Native/WASM parity: the WASM `compact_creature` export is
  `compact_creature_json`. Its golden record
  `neat-core/tests/golden/compact_wasm_parity.json` gained `"passes"` keys and
  six multi-pass cases: `fixed_point_exposed_if`, `fixed_point_relay_chain` and
  `fixed_point_late_constant_step`, each in Safe and Aggressive mode. No
  existing answer changed. The in-pass repetition of rules 1 and 2 changed only
  `fixed_point_relay_chain`'s `passes`, from 6/7 to 2/3 (Safe/Aggressive), and
  its `note` text. Its creature and steps are unchanged; the record was
  regenerated with `UPDATE_COMPACT_GOLDEN=1`.
  `scripts/check_wasm_compact_parity.ts` grades the built bundle against this
  record in `wasm-bundle.yml`.
- Both bundles were built from `4cb06bc` and graded locally, so the multi-pass
  golden cases have now run on a real wasm runtime, not only natively. This host
  has no `wasm-pack`, nightly or wasm target. I used the official
  `rust-std-1.99.1-wasm32-unknown-unknown` and `rust-src-1.99.1` components from
  `static.rust-lang.org`, both checked against their published `.sha256`, in a
  private sysroot under `/tmp`. I also built `wasm-bindgen-cli` 0.2.130 from
  crates.io, matching `Cargo.lock`, because no aarch64 binary is published. The
  rustc toolchain itself was not changed.
  - wasm32:
    `RUSTFLAGS="--sysroot <private>" cargo build -p neat-core --release --target wasm32-unknown-unknown`,
    then `wasm-bindgen --target web --out-name wasm_activation`.
  - wasm64:
    `RUSTC_BOOTSTRAP=1 cargo build -p neat-core --release --target wasm64-unknown-unknown -Z build-std=std,panic_abort`
    on stable 1.99.1 with `rust-src`, then the same `wasm-bindgen` step.
  - These differ from CI in two ways: `wasm-pack` was not used, so `wasm-opt`
    was not run, and wasm64 used stable with `RUSTC_BOOTSTRAP` rather than
    nightly.

  Results, gate by gate, with the same scripts `wasm-bundle.yml` runs:

  - `check_wasm64_bundle.ts`: wasm32 passed with an i32 memory; wasm64 passed
    with an i64 memory grown past 4 GiB. The export surface is present in the
    module and the glue for both.
  - `check_wasm_compact_parity.ts`: **117 cases agree** on wasm32 and on wasm64.
    That covers both golden records, including all six multi-pass cases. Their
    `passes` values at `4cb06bc` were Safe/Aggressive 4/5
    (`fixed_point_exposed_if`), 6/7 (`fixed_point_relay_chain`) and 2/3
    (`fixed_point_late_constant_step`).
  - **This grading predates the head.** The in-pass repetition of rules 1 and 2
    changed `fixed_point_relay_chain` to 2/3. The bundles were **not** rebuilt
    and re-graded against the regenerated record, because the private toolchain
    is no longer on this host. The record is graded natively by
    `the_wasm_golden_record_is_what_the_native_abi_answers_today`, and against
    the built bundles by `wasm-bundle.yml` on push to `Develop`.
  - Mutation check: the gate goes red (exit 1) when one multi-pass case's
    recorded `passes` is incremented. Tried for `safe/fixed_point_exposed_if`,
    `aggressive/fixed_point_relay_chain` and
    `safe/fixed_point_late_constant_step`, against wasm32; the last also against
    wasm64. Each run reported, for example, `$.passes: native 5, wasm 4`. So the
    comparison reaches the new cases and is not vacuous.
  - `check_wasm_arch_parity.ts`: wasm32 and wasm64 agree bit-for-bit on 485
    values.
  - `check_wasm_prune_parity.ts`: 27 cases agree on each bundle.
- `scripts/check-downstream-consumers.sh` was not run locally. The required
  `downstream-consumers` CI job passed on #934 at `015b56b`. The later
  continuation-arming fix (`469cb66`) changes no public signature or type.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Reuse the canonical Rust rules and cleanup; no duplicate graph
  logic. Iterate safe zero pruning, dead-subgraph cleanup, constant/identity
  folding and eligible IF simplifications until structural/parameter stability —
  evidence: `neat-core/src/compact_creature.rs::iterate_to_stability`,
  `neat-core/tests/compact_fixed_point.rs::a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`
  — reviewer: met
- **met** — Keep existing exactness, role, aggregate, recurrence, ordering,
  validation and metadata/cache contracts — evidence:
  `neat-core/tests/compact_fixed_point.rs::a_probe_rejected_later_pass_keeps_the_exact_first_pass_result`,
  `::an_aggressive_continuation_keeps_the_exact_first_pass_result`,
  `::an_aggressive_continuation_stays_probed_after_the_safe_stage_removes_the_step`,
  `::a_rejected_later_pass_rolls_back_its_tag_transfers`,
  `::a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop` —
  reviewer: met
- **met** — Detect rewrite cycles/nonprogress, impose explicit resource/deadline
  bounds, and return a valid result according to the existing deadline contract.
  Do not turn a timeout into a silently accepted partial result — evidence:
  `neat-core/src/compact_creature.rs::fixed_point_loop_tests::a_rewrite_cycle_fails_as_not_stable_at_the_size_derived_cap`,
  `neat-core/tests/compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`
  — reviewer: met
- **met** — Test cascading removal (including an exact signed-zero edge
  stranding hidden neurons), rewrites exposing earlier rules, no-op and
  idempotence, recurrent and discontinuous edge cases, native/WASM parity, and
  realistic scale performance — evidence:
  - Cascade, including signed-zero stranding:
    - `neat-core/tests/compact_creature.rs::a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away`
    - `neat-core/tests/compact_fixed_point.rs::a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives`
    - `::a_last_zero_inbound_with_zero_bias_removes_the_neuron`
    - `::a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`
    - `::aggressive_pruning_cascades_the_neurons_it_strands`
  - Rewrites exposing earlier rules:
    - `::a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`
    - `neat-core/tests/compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`
    - `::a_probe_rejected_later_pass_keeps_the_exact_first_pass_result`
  - No-op and idempotence:
    - `compact_creature.rs::a_no_op_records_no_steps`
    - `::a_second_safe_pass_over_a_changed_result_is_a_no_op`
    - `::a_single_pass_reaches_the_fixed_point`
    - the second-call `NoOp` with `passes == 1` in `assert_compacted_shape`
    - the documented per-call-arming exception, pinned by
      `::a_further_call_on_a_disarmed_result_applies_the_rewrite_the_probe_rejected`
  - Recurrent:
    `::a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop`.
  - Discontinuous:
    - `::a_discontinuous_output_and_an_isolated_neuron`
    - `::an_aggressive_continuation_stays_probed_after_the_safe_stage_removes_the_step`
  - Native/WASM parity: the multi-pass golden cases in
    `neat-core/tests/golden/compact_wasm_parity.json`. Built wasm32 and wasm64
    bundles from `4cb06bc` pass `check_wasm_compact_parity.ts` (117 cases each),
    and a mutated `passes` value is caught (Evidence). They were not re-graded
    after the relay-chain record changed `passes` from 6/7 to 2/3.
  - Realistic scale: `neat-core/tests/compact_creature_large.rs`,
    `neat-core/examples/compact_fixed_point_measure.rs` and the scorer
    `compaction_bench`. The pass count no longer grows with independent rule-1
    and rule-2 rewrites:
    `neat-core/tests/compact_fixed_point.rs::independent_complement_bypasses_settle_in_one_changing_pass`
    (added after this review, for the pre-PR verifier's finding).

  Reviewer: met. The reviewer re-ran the compaction parity gate against both
  bundles, plus the mutated golden. On the disarmed-result case, it found the
  exception needs an adversarial 1-ulp `ConstantMerge` drift amplified by a 1e6
  TANH gain, after the accepted pass removed the STEP that armed the probe.
  Closing it would mean changing Issue #814's per-call probe arming or making
  `ConstantMerge` bit-exact, both outside the issue's "keep existing contracts"
  requirement. The exception is pinned by a test and documented, and idempotence
  is asserted on every other fixture.
- **met** — Measure pass count, allocation, runtime, before/after
  neurons/synapses and authoritative score — evidence:
  `neat-core/examples/compact_fixed_point_measure.rs` (pass count, allocation,
  runtime, size), NEAT-AI-scorer `compaction_bench` at production scale (the
  authoritative score, base against head; both tables under Evidence) —
  reviewer: met
- **met** — Do not weaken legacy tests — evidence: the changed expectations
  listed under Test Plan are multi-pass updates or replaced derivations; no
  coverage is deleted — reviewer: met
- **met** — No per-rule full dataset scoring for proven exact rewrites; validate
  end-to-end behavior and authoritative scorer non-regression. Preserve
  incumbent on failure — evidence: the probe scores synthetic probe records
  only; the scorer's `compaction_bench` scores the head ≥ base on 9/9 creatures
  in both modes; scorer `compaction_score_parity.rs` passes 6/6 and
  `compaction_bench_smoke.rs` passes 3/3, both against this branch;
  `neat-core/tests/compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`
  — reviewer: met
- **met** — Whenever a removed synapse was the last **outgoing** connection of a
  hidden or constant neuron, remove that now-unused neuron and all of its
  incoming connections, recursively — evidence:
  `neat-core/tests/compact_fixed_point.rs::a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives`,
  `::a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`,
  `::a_declared_output_fed_only_by_a_zero_edge_is_preserved`,
  `::aggressive_pruning_cascades_the_neurons_it_strands` — reviewer: met
- **met** — If removal leaves a hidden neuron with no incoming synapses but live
  outgoing connections, fold its contribution to an equivalent constant before
  removing it — evidence:
  `neat-core/tests/compact_fixed_point.rs::a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`,
  `::a_last_zero_inbound_with_zero_bias_removes_the_neuron` — reviewer: met
- **met** — Run this cleanup after both exact pruning and speculative candidate
  pruning; repeat compaction to a fixed point — evidence:
  `neat-core/tests/compact_fixed_point.rs::aggressive_pruning_cascades_the_neurons_it_strands`,
  `assert_compacted_shape` — reviewer: met
- **met** — Any rewrite introduced by this issue must not fabricate exact-zero
  support edges or random/tiny replacement connections — evidence:
  `assert_compacted_shape` (`zero_edges`) in
  `neat-core/tests/compact_fixed_point.rs` — reviewer: met
- **unrequested** — The exactness probe judges each pass, and the `Aggressive`
  continuation is probed against its post-prune entry state, armed by the input
  or by that state — reviewer: unrequested — reason: iterating forced the
  choice. One probe at the end threw away exact passes the base accepted, and an
  unprobed continuation closed a STEP
  (`a_zero_inward_fold_that_would_close_a_step_is_not_made`)
- **unrequested** — MCMC draws only on the first pass of a call — reviewer:
  unrequested — reason: keeps the pre-existing one-proposal-round contract
  (`neat-core/tests/compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`)
- **unrequested** — The public `CompactReport::passes` field, JSON `"passes"`,
  and `PostPrune` iterating its cleanup stage — reviewer: unrequested — reason:
  the issue asks to measure pass count, and cleanup is part of the fixed point
- **unrequested** — `0.32.0` bump, `RELEASING.md` log entry, lockfiles —
  reviewer: unrequested — reason: the repository's release process for a
  breaking change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — PR summary contradicted the head (64-pass diagram, STEP
  `passes == 2`, deadline prefix via the deadline API, 8 tests) — evidence:
  `docs/archive/pr-summaries/pr-summary-894.md:72` — reason: fixed in this diff
- **violation** — TDD: the tag rollback on a rejected pass had no test reaching
  it — evidence: `neat-core/src/compact_creature.rs:743` — reason: fixed in this
  diff (`a_rejected_later_pass_rolls_back_its_tag_transfers`, red with the line
  removed)
- **violation** — doc made false: `compact_creature_with_tags_until` said any
  exactness rejection leaves metadata unchanged — evidence:
  `neat-core/src/compact_creature.rs:474` — reason: fixed in this diff
- **violation** — doc made false: the constant-merge module doc said the probe
  returns the input unchanged — evidence:
  `neat-core/src/compact_constant_merge.rs:66` — reason: fixed in this diff
- **violation** — doc made false: "runs after the safe pass" — evidence:
  `RELEASING.md:492` — reason: fixed in this diff
- **violation** — doc made false: a test comment named the deleted
  `exactness_probe` — evidence: `neat-core/tests/compact_creature.rs:2210` —
  reason: fixed in this diff
- **clean** — the continuation-arming fix (`469cb66`), reviewed separately
  against AGENTS.md (the repository has no `CODING-STANDARDS.md`):
  - Undoing either arming site turns
    `an_aggressive_continuation_stays_probed_after_the_safe_stage_removes_the_step`
    red.
  - The expected values `tanh(2^-6)` and `0` are derived by hand, and the
    reviewer re-checked that derivation with `f32` rounding.
  - The oracle is the plain `activate` forward pass, not the probe.
  - The tests are "what" tests.
  - The `RELEASING.md`, README, native-API note and module/field docs match the
    code.
  - One module-doc sentence ("one call never re-applies a rewrite it rejected")
    claimed more than the code guarantees. It is reworded in this diff.
- **clean** — the probe has one home (`safe_pass_to_stability`) and every call
  site is reached by a test; rejection returns the pre-pass state and counts the
  pass; single MCMC draw; error paths drop candidate tags; independent oracles
  (hand-derived 1.0 at each probe record); no vacuous oracles; "what" tests; no
  duplicated rule logic; Australian English. Optional notes not acted on:
  `#[allow(clippy::too_many_arguments)]` on `safe_pass_to_stability`, and long
  unwrapped lines in `README.md:1779` and
  `neat-core/src/compact_behaviour_guard.rs`.

## Test Plan

New test file `neat-core/tests/compact_fixed_point.rs` (14 tests). Its shape
tests check the following through `assert_compacted_shape`:

- the result compiles;
- no dangling edges remain;
- every hidden or constant neuron has an outgoing edge, and every hidden neuron
  has an incoming edge;
- declared outputs are kept;
- no zero edge was manufactured;
- the structure strictly shrank;
- a second call is a `NoOp` with `passes == 1` (true for these fixtures; the
  disarmed-result exception has its own test below).

The tests:

- `a_multi_hop_orphan_chain_cascades_and_a_shared_upstream_survives`: a
  signed-zero edge strands h3, then h2, then h1. The `LOGISTIC` h0 survives
  because `output-0` still reads it. 2 passes; the outputs match hand-computed
  logistic values.
- `a_last_zero_inbound_with_zero_bias_removes_the_neuron` and
  `a_last_zero_inbound_with_nonzero_bias_keeps_its_contribution`: in the nonzero
  case, 2·logistic(0.5) is folded into `output-0`'s bias.
- `a_declared_output_fed_only_by_a_zero_edge_is_preserved`.
- `a_recurrent_creature_reaches_a_fixed_point_without_breaking_its_loop`: the
  self-loop survives, and outputs over 4 stateful records are bit-identical.
- `a_discontinuous_output_and_an_isolated_neuron`.
- `aggressive_pruning_cascades_the_neurons_it_strands`.
- `a_relay_chain_longer_than_sixty_four_folds_completely_in_one_call`: 70- and
  200-relay chains fold to `input-0 -> output-0` in one call through native
  Safe, JSON and `compact_creature_variants_until`, with `passes == 2` and `n`
  steps. Rule 2 now repeats within a pass, so this test expected `n + 1` passes
  before that change.
- `independent_complement_bypasses_settle_in_one_changing_pass`: K = 1, 12 and
  40 independent chains `input-i -> COMPLEMENT -> LOGISTIC -> output-0` give
  `passes == 2` and K `ComplementBypass` steps. Each `l_i` has the hand-derived
  bias `-0.5 + 1.5·(1 - 0.25)` and inbound weight `-1.5·0.8`. The output matches
  a plain-`f64` `Σ 0.1·logistic(0.625 - 1.2·x_i)` within 1e-3, and a second call
  is a `NoOp`. It was red against the previous head (`k = 12`, `left: 13`,
  `right: 2`).
- `a_probe_rejected_later_pass_keeps_the_exact_first_pass_result`: on the
  late-constant STEP fixture, Safe, variants-safe and JSON variants are
  `Changed`, with `passes == 2`. `d` and the zero edges are gone and the
  rejected merge is not applied (`a -> h` stays). The output is the hand-derived
  1.0 at x = -1, 0, 0.1 and 0.5, and a second call is a `NoOp`. Red against the
  pre-fix head (`left: NoOp, right: Changed`).
- `an_aggressive_continuation_keeps_the_exact_first_pass_result`: the same
  fixture through Aggressive, variants-aggressive and JSON. It was red with the
  continuation unprobed (output 0.0 instead of 1.0 at x = -1).
- `an_aggressive_continuation_stays_probed_after_the_safe_stage_removes_the_step`:
  a recurrent STEP `d` arms the probe. Pass 1 removes it through the
  dead-subgraph walk after cleanup kept `c` at 0.7. Pass 2's `ConstantMerge`
  then moves `h` by one ulp, and a TANH with weight 1e6 amplifies that to
  0.0156. Safe, Aggressive, variants-safe, variants-aggressive and JSON variants
  all keep `c` and `c -> h` at 0.3, with outputs equal to the hand-derived
  `tanh(2^-6)` at x = -1, 0 and 0.1. It goes red with either continuation site
  reverted to post-prune-only arming: `compact_pipeline` fails at "aggressive",
  and `compact_creature_variants_until` fails at "variants aggressive".
- `a_further_call_on_a_disarmed_result_applies_the_rewrite_the_probe_rejected`:
  pins the corrected doc. A second Safe call on that result is `Changed`, `c` is
  replaced, and the output is `tanh(0) = 0`.
- `a_rejected_later_pass_rolls_back_its_tag_transfers`: a non-freezing tag on
  `a -> h` survives `compact_creature_with_tags_until`. It was red with
  `*tags = saved_tags;` removed (`left: None`).

Other new tests:

- `neat-core/src/compact_creature.rs` unit module `fixed_point_loop_tests`: a
  synthetic pass that flips a bias forever fails as `NotStable { passes: cap }`
  at exactly the size-derived cap (12 and 32). A pass that settles returns, and
  `passes` accumulates across loops.
- `neat-core/tests/compact_mcmc.rs::a_multi_pass_call_draws_once_for_a_rejected_worsening_rescale`:
  Safe and Aggressive each draw exactly once. It was red (3 draws) with the
  per-pass reborrow.
- `neat-core/tests/compact_creature.rs::a_single_pass_reaches_the_fixed_point`
  and `::a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away`.
- `neat-core/tests/compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`:
  4 passes, matching native. Its fixture is now the shared
  `exposed_if_fixture()`, and its assertions are unchanged.
- `neat-core/tests/compact_creature_json.rs::the_wasm_golden_record_covers_the_shapes_the_bundle_is_graded_on`
  now also requires a Safe answer of at least 3 passes.

Existing tests changed. Most single-pass expectations are obsolete because the
issue requires that "Newly exposed simplifications should be revisited until the
creature is stable":

- `compact_creature.rs::a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant`
  and
  `::the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop`
  each gain the `identityChainFold` step that pass 2 performs, and their final
  structure assertion is updated. The `steps[0]` and `steps[1]` assertions are
  kept.
- `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`:
  - The first-pass prefix is the longest prefix of the full report's steps whose
    `SAFE_RULE_ORDER` positions strictly increase. It no longer comes from the
    deadline API.
  - With `Deadline::check` mutated to report `steps_completed: 0`, it goes red.
  - The late-expiry check takes the first budget that completes and asserts its
    report equals the unlimited run.
- `compact_creature.rs::safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`:
  - `passes` is now `1`, because the rejected first pass ends the loop.
  - `NoOp`, the empty steps, the unchanged creature and the output assertions
    are kept.
- `compact_input_relay_fold.rs`: `assert_folds` is unchanged from the base.
  `ockham_recursive_relay_chain_composes_to_one_observation_edge` takes `step1`
  from `fold_identity_chain` directly, and asserts one safe call reaches the
  composed form.
- `compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`:
  the expiry point is derived from the safe pass count.
- `compact_creature_large.rs`: adds a `passes <= 8` bound; all existing
  assertions are kept.

Results at the head:

- `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!") at
  the head, after the in-pass repetition of rules 1 and 2.
- After the in-pass repetition,
  `cargo test --workspace --release
  --no-fail-fast` passed with no failure.
  That includes every `compact*` suite, with `compact_fixed_point` at 14 tests.
- `deno test --allow-read tests/wasm_compact_parity_test.ts` passed (22 tests)
  against the regenerated golden record.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt` are
  clean.
- The fixed-point and cascade tests in `compact_fixed_point.rs` were run only at
  the head. Several cascades may already hold on the base, because cleanup
  recursed there too.
- The wasm32 and wasm64 bundles built from `4cb06bc` (before the in-pass
  repetition, see Evidence) pass `check_wasm64_bundle.ts`,
  `check_wasm_compact_parity.ts` (117 cases each), `check_wasm_arch_parity.ts`
  and `check_wasm_prune_parity.ts`. The build commands, the differences from CI
  and the mutation check are under Evidence.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
