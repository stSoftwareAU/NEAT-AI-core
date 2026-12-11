# PR summary — Issue #894

## Summary

`compact_creature` (`neat-core/src/compact_creature.rs`) used to run its safe
sequence once, so a simplification exposed late in a pass, such as a constant
`IF` condition that cleanup creates after `collapse_constant_if` has already
run, was left in place. The safe sequence (rules 1–9 plus cleanup) now repeats
until a pass records no content change:

- `Aggressive` re-runs that sequence to stability after its speculative prune.
- `PostPrune` repeats its cleanup stage to stability.
- `CompactReport.passes` counts the passes, and the JSON/WASM ABI now reports it
  as `"passes"`.

Allocation and authoritative-scorer measurements are still outstanding (see
below). Part of #894.

## Spec

### Intent and Rationale

- Iteration wraps the existing pipeline, `safe_pass_to_stability` around
  `safe_pass` and `cleanup_to_stability` around `cleanup_step`. No rule or
  traversal is duplicated, and orphan removal stays the shared
  `cleanup_creature` primitive.
- A pass that changes only ordering counts as stable, and the steps it recorded
  are dropped. As a result `steps` lists only real rewrites, and a second call
  on the result is a `NoOp` with `passes == 1`.

### Essential Design Decisions

- **Non-progress bound.** After 64 passes without stabilising (the private
  `FIXED_POINT_PASS_CAP`), the call fails as `CleanupError::NotStable` and
  returns no creature. A rewrite cycle therefore fails loud instead of looping.
- **Deadlines.** The deadline is still consulted before every rule of every
  pass. Expiry is `CompactError::DeadlineExceeded` with no creature, so a
  timeout never becomes an accepted partial result.
  `compact_creature_variants_until` reports aggressive-stage failures in the
  `aggressive` field and keeps the safe result as the incumbent.
- **MCMC draws.** `McmcAcceptance` is reborrowed for each pass, and draws stay
  lazy.
- **No fabricated edges.** No new rewrite creates exact-zero or tiny replacement
  edges; every pass reuses the existing rules. Removing existing producer
  constructors is #908's scope, and this PR does not depend on it.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@45b519791fe0 — since
  2026-12-03T08:55:29Z (issue opened). The worker's check was **not verified**
  because the issue names `compact_creature.rs` without its directory. I ran the
  check myself with
  `gh api "repos/…/commits?sha=Develop&since=…&path=neat-core/src/compact_creature.rs"`.
  It lists only `ca0a73d326` ("Add remaining canonical compaction migration APIs
  (#910)"), which does not iterate the pipeline. The repository has no
  `INTENT.md`. Classification: **actionable**.
- #893 (the dependency, role-aware signed-zero pruning) is closed. #908 is open
  and deliberately not a prerequisite, as the issue's no-cycle note asks.
- Measured pass counts:
  - 2 at both large scale classes (`compact_creature_large.rs`);
  - 2 for the multi-hop orphan chain;
  - 4 for the exposed-`IF` JSON fixture;
  - 1 to 3 across every WASM golden case;
  - 1 for every no-op.

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    S["safe_pass: rules 1–9 + cleanup"] --> C{"content changed?"}
    C -- yes, passes < 64 --> S
    C -- "yes, cap reached" --> E["Err(CleanupError::NotStable)"]
    C -- no --> D["drop order-only steps, return"]
    A["Aggressive: aggressive_prune + cleanup"] --> S
```

- Pass counts, before/after neuron and synapse counts, output tolerance and
  idempotence at scale are covered by
  `neat-core/tests/compact_creature_large.rs::safe_compaction_of_a_large_creature_removes_exactly_the_planted_dead_structure`
  and `::safe_compaction_holds_at_the_production_size_class`. The medium class
  has 1,000 hidden neurons and the production class has 5,088.
- Runtime is indicative only, taken on a shared, parallel host with
  `cargo bench -p neat-core --bench compact_creature` (10 samples):

  | Mode       | Medium  | Production |
  | ---------- | ------- | ---------- |
  | Safe       | 87.3 ms | 967 ms     |
  | Aggressive | 166 ms  | 1.53 s     |

- Native/WASM parity: the WASM `compact_creature` export is
  `compact_creature_json`. Its golden records
  (`neat-core/tests/golden/compact_wasm_parity.json` and
  `compact_unused_wasm_parity.json`) were regenerated, and the regeneration
  added only `"passes"` keys: 99 lines, no other value changed.
  `scripts/check_wasm_compact_parity.ts` grades the built bundle against these
  records in `wasm-bundle.yml`.

## Acceptance Criteria

- **missing** — Measure pass count, allocation, runtime, before/after
  neurons/synapses and authoritative score — reason: allocation counts and the
  NEAT-AI-scorer score were not measured. Pass count, before/after counts and
  indicative runtime are covered under Evidence.
- **missing** — validate end-to-end behavior and authoritative scorer
  non-regression — reason: end-to-end outputs are checked by forward-pass parity
  in the tests, but the NEAT-AI-scorer itself was not run against a dataset.

## Test Plan

New test file `neat-core/tests/compact_fixed_point.rs` (7 tests). Each test
checks these invariants:

- the result compiles;
- no dangling edges remain;
- every hidden or constant neuron has an outgoing edge, and every hidden neuron
  has an incoming edge;
- declared outputs are kept;
- no zero edge was manufactured;
- the structure strictly shrank;
- a second call is a `NoOp` with `passes == 1`.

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

Other new tests:

- `neat-core/tests/compact_creature.rs::a_single_pass_reaches_the_fixed_point`:
  the exposed-`IF` collapse needs at least 2 passes.
- `neat-core/tests/compact_creature.rs::a_signed_zero_edge_stranding_a_hidden_neuron_cascades_away`.
- `neat-core/tests/compact_creature_json.rs::json_reports_the_passes_a_fixed_point_needed`:
  4 passes, matching native; a no-op reports 1.
- `neat-core/tests/compact_creature_json.rs::the_response_creature_equals_the_native_result_for_the_same_request`
  now also asserts that JSON `passes` equals native `passes`.

Existing tests changed. In each case the single-pass result is obsolete because
the issue requires that "Newly exposed simplifications should be revisited until
the creature is stable":

- `compact_creature.rs::a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant`
  and
  `::the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop`:
  - Each gains the `identityChainFold` step that pass 2 now performs, and its
    final structure assertion is updated to match.
  - The collapse and back-edge assertions on `steps[0]` and `steps[1]` are kept.
- `compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`:
  - The expected step prefix is now the first-pass steps, measured through the
    deadline API.
  - The late-expiry check now looks for the first budget that completes and
    still asserts that its report equals the unlimited run.
- `compact_input_relay_fold.rs`:
  - The single-relay case now asserts that the Safe and JSON entry points agree
    with each other, and that outputs are unchanged. Before, it asserted that
    both equalled the one-relay primitive result. The primitive's own result is
    still pinned by the primitive tests in the same file.
  - `ockham_recursive_relay_chain_composes_to_one_observation_edge` asserts that
    one safe call reaches the composed form and that the form is stable.
- `compact_variants.rs::native_variants_draw_once_and_keep_safe_when_aggressive_deadline_expires`:
  the expiry point is now derived from the safe pass count.
- `compact_creature_large.rs`: adds a `passes <= 8` bound; all existing
  assertions are kept.

Results on the final code commit:

- `cargo test -p neat-core --test compact_fixed_point --test compact_creature_json --test compact_legacy_unused --test compact_variants`
  passed (7, 25, 9 and 4 tests).
- `./quality.sh < /dev/null` passed (exit 0).
- The base-branch red run is in the earlier commit on this branch: the
  exposed-`IF` and signed-zero stranding fixtures. The 7 new
  `compact_fixed_point.rs` tests were run only at the head. Several of their
  cascades may already hold on the base, because cleanup recursed there too.
