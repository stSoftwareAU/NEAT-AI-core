# Ockham targeted IDENTITY-collapse assertion map

This supplementary #779 inventory maps all **seven tests and 27 explicit
assertion macro calls** in the frozen Ockham `collapse.rs` test module. It
records the requested-neuron, cost, refusal and reporting obligations that an
adapter must preserve. The original-suite execution below establishes the frozen
Ockham baseline. The comparison with current core remains source inspection, not
fixture replay, native/WASM parity, a consumer cutover or acceptance of #779.

## Additional input-relay numerical boundaries (#864)

The input-fed relay gap tracked in [core #864][input-relay-issue] cannot be
resolved by simply admitting observation inputs to the existing chain fold.
At core revision `d80aa363ba99e85d61b140f2f124b7e519449dfe` (v0.27.2), the
native forward pass rounds each neuron's activation to `f32` and clamps an
overflowing IDENTITY result to the finite `f32` range. Removing that neuron can
remove an observable rounding or clamping boundary.

The new [input-relay boundary tests][input-relay-tests] use two synthetic
one-input, one-output graphs with a single IDENTITY relay. They are additional
probes, **not original Ockham fixtures or captured Ockham outputs**. Both graphs
compile, have finite weights and biases, use forward edges and an IDENTITY
consumer, and have no duplicate edges or IF/aggregate consumers.

| Relay and algebraic candidate | Probe | Original native result | Direct candidate result |
|---|---|---|---|
| `0.25 * (0.5 + 2*x)` versus `0.125 + 0.5*x` | `x = ±f32::MAX` | `±f32::MAX / 4` | `±f32::MAX / 2` |
| `2 * (0.5*x)` versus `x` | `x = 2^-149` (smallest positive `f32`) | `0` | `2^-149` |

In the first case, `2*x` overflows at the relay. Clamping precedes the
outgoing division by four; the direct graph never overflows. The nonzero bias
does not change either extreme result. In the second case, the intermediate
`2^-150` rounds to even (zero), and the outgoing multiplication cannot recover
the lost subnormal. Expected values follow these operations independently of
the rewrite; tests compile and activate both handwritten graphs. Assertions
are exact. The tiny second difference is a rounding counterexample, not a
claim that it violates the original Ockham suite's `1e-5` activation bound.
No original tolerance is changed or applied to a broader input domain.

The unchanged chain helper, native Safe entry point and host JSON entry point
retain these graphs and their outputs. The JSON check is **not execution of
a WASM artifact**. Mutation evidence temporarily admitted implicit sources as
IDENTITY neurons ordered before the relay, leaving the existing algebraic
rewrite intact. Both tests then failed on numerical output, before the
unchanged-graph assertions: `1.7014117e38` instead of `8.5070587e37`, and
`2^-149` instead of zero. Restoring the source guard made both tests pass.
This is evidence against that proposed broadening, not a newly fixed defect
in the released input-source guard.

The probes ran on Linux x86_64 with Rust 1.100.0 (`0ef1bc386`, 2026-11-09):

```sh
CARGO_INCREMENTAL=0 cargo test --locked -p neat-core --test compact_input_relay_boundaries
```

These probes stay true: each relay above has a non-unit inbound weight or a
non-zero bias, and stays refused. They were the evidence for choosing the
narrow subset in the next subsection. The existing opt-in cleanup splice is a
separate contract; these tests do not certify it. The original suite and the
historical static comparison below retain their stated scope.

### Exact observation-fed subset (#864)

Since #864, `fold_identity_chain` (and so `compact_creature` Safe step 2) also
folds a hidden IDENTITY relay fed directly by an observation input `input-N`.
This is a deliberate departure from TypeScript `buildSafeCompact`, and it
applies only when all of these hold:

- `N` is a canonical index below the declared `input` width;
- the inbound weight is exactly +1 or -1;
- the relay bias is -0 (any consumer), **or** the relay bias is +0, the relay's
  outgoing edge is the consumer's only inbound synapse and the consumer's bias
  is not -0 in `f32`;
- every existing guard holds: one untyped inbound and one untyped outbound,
  hidden IDENTITY relay, non-aggregate consumer, relay listed before consumer,
  no IF-condition or discontinuous-squash reachability, no self loop and a
  finite merged weight;
- no synapse of any type already runs from that input to the consumer;
- the merged term keeps its place after cleanup's sort: every other synapse into
  the consumer comes from an observation of a lower index than `N`, or from a
  listed `hidden` / `output` neuron placed after the relay.

The merged edge (`w_in·w_out`, untyped) replaces the outgoing edge in its
slot, so the consumer's summation order is unchanged, and the consumer bias is
left untouched. A listed-source fold is unchanged: the merged edge is appended
at the end and `w_out·b` is added to the consumer bias, as in TypeScript.
Through `compact_creature` the later cleanup step sorts a target's synapses by
source index, and an `f32` sum is not associative, so the slot alone is not
enough: the merged edge sorts at the observation's index, ahead of every other
term whose source lies between the observation and the relay. The last
condition above refuses exactly those folds (for example `input-0 -> relay`
beside a direct `input-1` term into a bias of 2^24: `(2^24 + -2^24) + 1 = 1`,
but in sorted order `(2^24 + 1) + -2^24 = 0`). The tests compare outputs
bitwise before and after the fold through `compact_creature` and
`compact_creature_json`, on `CompiledNetwork::activate` and the 4-record batch
path.

**Proof.** With `w_in = ±1` and a relay bias of -0, the relay's value is
bit-for-bit ±x for every finite `x` (`-0 + y = y`, zero signs included). The
consumer's term `w_out·relay` and the merged `(±w_out)·x` are therefore the
same `f32` product, in the same slot, for every kernel (scalar, SIMD lanes,
FMA), whatever the accumulator holds.

With a relay bias of +0 the relay turns an `x` of -0 into +0, so the two terms
can differ in the sign of a zero, and a zero's sign changes a sum only when the
accumulator is -0 at that point. That is not limited to a -0 bias: an FMA kernel
rounds an exact tiny negative result (an underflowing product, or one cancelling
a subnormal bias) to -0, so any earlier term of a fan-in consumer can leave the
accumulator at -0. A consumer whose only term is the relay's has no earlier
term: its sum is `bias + term`, which is the same bits for either zero when the
bias is not -0. Hence the sole-inbound and bias-not-`-0` conditions for a +0
relay. A +0 relay into a fan-in consumer is refused; its counterexample is
`a_positive_zero_relay_into_a_fan_in_consumer_is_refused_because_fma_can_reach_negative_zero`.

**Domain.** Bit-exact for every finite observation. NaN and infinite
observations are outside the contract (the relay limit maps NaN to 0 and
±inf to ±`f32::MAX`). The zero-weight prune already makes the same
finite-observation assumption when it drops a `0·x` input edge.

The Ockham `collapse.rs` cases #864 names, plus two of their neighbours, are
restored as core regression fixtures in
`neat-core/tests/compact_input_relay_fold.rs`:

| Ockham case | Core verdict | Test |
|---|---|---|
| Unit inbound, zero bias, input to IDENTITY to output | Folds to one observation edge | `a_unit_input_relay_with_zero_bias_folds_into_one_observation_edge` |
| `non_zero_bias_updates_downstream_exactly` (bias 0.5, in 2, out 3) | Refused: at x = 1e-8 the relay graph gives 1.5 and the algebraic candidate (weight 6, bias 1.5) gives 1.5 + 2^-23 | `ockham_non_zero_bias_relay_is_refused_because_the_fold_rounds_differently` |
| `zero_bias_one_in_one_out_collapses_to_the_product_synapse` (in 2, out 1, bias 0) | Refused: with an output bias of -`f32::MAX`, x = `f32::MAX` gives 0 through the relay (it clamps 2·MAX to MAX) but `f32::MAX` direct | `ockham_zero_bias_doubling_relay_is_refused_because_the_relay_clamps` |
| `parallel_synapses_merge_by_adding_weights` | Refused: no existing edge may be merged; at x = 2^-149 the relay graph gives 2^-149 and the merged weight-1.5 edge gives 2^-148 | `ockham_parallel_direct_edge_is_refused_because_merging_reassociates` |
| Recursive composition input to r1 to r2 to output (weights 1, -1, 2.5, zero biases) | Two successive folds reach one input-to-output edge of weight -2.5 | `ockham_recursive_relay_chain_composes_to_one_observation_edge` |
| `cost_increasing_automatic_collapse_is_rejected` and multiple-in-multiple-out shapes | Refused: only one-in/one-out folds, and each fold removes one neuron and one net synapse, so growth never increases | `ockham_cost_increasing_fan_in_fan_out_is_refused` |
| `an_aggregate_target_is_a_finding_about_the_collapse_not_a_category` (aggregate target) | Refused as before: an aggregate reads each input on its own | `an_input_relay_into_an_aggregate_consumer_is_not_folded` |

Downstream Ockham adoption (Ockham #295 / PR #297) and its score-adoption
guard are unchanged by this core change. This is a native-only verification:
no WASM artefact was executed.

[input-relay-issue]: https://github.com/stSoftwareAU/NEAT-AI-core/issues/864
[input-relay-tests]: ../../neat-core/tests/compact_input_relay_boundaries.rs

## Pinned evidence and counting boundary

The Ockham source is revision
`febc59d836bcb165e99aaa149a13f52bdcad431e`, the same snapshot recorded in the
[family inventory](compaction-family-inventory.md). Core comparison is revision
`d1019e5c3e7d54515f9ae22db63b273b38c29254` (v0.26.5). These are historical,
immutable references, not a claim about subsequent consumer changes.

| Ockham file | SHA-256 |
|---|---|
| [ockham/src/collapse.rs][collapse] | `d03734fcdd5a01a9e68aa4acbc0115a3e0a42c8f54b33dad82ca31d636beab91` |
| [ockham/src/fixtures.rs][fixtures] | `f0b6c51a35ec612ee04d4626876263210e47911d5a58b13c41b429efa4e7208d` |

The count includes each lexical `assert!` / `assert_eq!` call once. Loops repeat
some assertions. `unwrap`, `unwrap_err`, `expect_err`, validation/compilation
results and the unexpected-error `panic!` are additional pass/fail conditions,
not additional entries in the count. The table records these conditions too.
It does not count the separate canonicalisation, sweep or cleanup test suites.

## Original assertions

Line numbers below refer only to the pinned [collapse source][collapse]. The
structural scalar predicate is `close(a, b)` from lines 378–380:
`abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1)`. Activation checks instead use the
original absolute **1e-5** bound on `f32` outputs. Neither becomes a new native
policy or a tolerance for every consumer.

| Original test | Assertion call lines | Required observation and other pass/fail conditions |
|---|---|---|
| `zero_bias_one_in_one_out_collapses_to_the_product_synapse` | 425, 426, 427, 428, 434, 436 | `h1` has bias 0, inbound weight 2 and outbound weight 1. Default collapse of `h1` must succeed, report `Exact`, remove `h1`, produce input-to-output weight 2 and output bias 0. Incumbent and result validate; both compile. Inputs `[0, 1, -3]` produce outputs within 1e-5. The final incumbent check is only `neurons.len() == 2`, not full graph/byte immutability. |
| `non_zero_bias_updates_downstream_exactly` | 443, 444, 449 | Bias 0.5, inbound 2, outbound 3: successful default collapse gives output bias `0.5 * 3 = 1.5` and bypass weight `2 * 3 = 6`, using `close`. Both graphs compile and agree within 1e-5 for inputs `[-1, 0, 2]`. This test does not separately invoke `validate_creature`. |
| `multiple_in_multiple_out_preserves_outputs` | 472, 473, 474, 475, 476, 477, 485 | Two inputs, two outputs, relay bias 0.5, inbound weights 1/3 and outbound 2/4. Output biases become 1 and `0.1 + 2 = 2.1`; bypass weights are 2, 4, 6 and 12. Incumbent/result validate and compile; both outputs agree within 1e-5 over the Cartesian product `[0, 1, -0.5] × [0, 2, -1]` (nine input rows). |
| `parallel_synapses_merge_by_adding_weights` | 509, 510, 511 | Unit inbound/outbound weights and a direct edge of weight 0.5 produce one remaining edge of weight 1.5; at least one bypass report has `merged == true`. Default collapse succeeds; incumbent and result validate. There is no activation probe in this test. |
| `cost_increasing_automatic_collapse_is_rejected` | 539, 540, 552 | Five observation inputs feed one relay, which feeds five outputs, all with unit weights. Valid incumbent plus default options must return `CostIncrease`, with `after > before` and the reported `before` close to the incumbent snapshot's growth units; any other error panics. With `allow_cost_increase: true`, the same collapse must succeed, report increased growth units and yield a valid graph. No activation probe is present. |
| `an_aggregate_target_is_a_finding_about_the_collapse_not_a_category` | 580, 581, 582, 586 | The zero-bias IDENTITY relay feeds `h_mean` (`MEAN`), which also reads the observation input directly. Collapse must fail with `AggregateTarget`; its blocked reason is `Other`, is not retired, and formats exactly as ``aggregate target `h_mean` (`MEAN`); skipped``. The test has no activation/validation call. |
| `non_identity_is_skipped` | 606 | A TANH relay with unit inbound/outbound edges returns `NotIdentity` under default options. This test has no activation/validation call. |

The shared [fixture constructors][fixtures] set `forward_only: true`. The
one-input helper gives both relay and output the IDENTITY squash. Its weight
lookup returns zero for a missing edge; the expected weights above are positive,
so absence cannot satisfy those checks. The bias lookup and compilation helpers
unwrap their results. Finite activation probes do not establish equivalence for
all inputs; the returned `Exact` classification does not enlarge the measured
probe set.

## Original-suite execution

On 2026-12-01, the seven unchanged `collapse::tests::` tests above passed at the
pinned Ockham revision. The checkout was clean before and after execution; the
source hashes above matched, and `Cargo.lock` was unchanged. The run used the
repository's Rust 1.99.0 toolchain (`b940084d7`, 2026-09-28), Cargo 1.99.0
(`5f94df478`, 2026-08-27), Linux x86_64, the test profile with the repository's
`line-tables-only` debug setting, and `CARGO_INCREMENTAL=0`.

From the root of that frozen Ockham checkout:

```sh
CARGO_INCREMENTAL=0 cargo test --locked -p neat_ai_ockham --lib collapse::tests:: -- --nocapture
```

The existing Ockham `target` directory was used; no core dependency patch or pin
upgrade was applied. The locked dependency was **neat-core v0.23.7**, revision
`3759355634b1cabc8034cd76df5dbd44a867d18c`, not the v0.26.5 source comparison
above or the later v0.27.0 release. The SHA-256 of Ockham's `Cargo.lock` was
`50afccdf6f312f1df31855feb2a5b655cf10bf67cfee54ef9bf2219364255e53`.

The command exited 0 and reported:

```text
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 764 filtered out
```

Each of the seven exact names in the assertion table appeared once with `ok`.
The filter selected only this library test module; the other 764 library tests,
integration tests, scorer acceptance, canonicalisation/sweep suites and WASM
execution were not run by this command. These are the original Ockham rewrite
and activation checks against its original dependency, not replays through the
new compaction API. No output graphs or per-probe values were captured. The
original tolerances and assertions were not changed, and this run makes no new
mutation-coverage claim.

## Requested operation and current core surfaces

[Ockham's API][collapse] takes one UUID and `CollapseOptions`. It constructs
bypasses for each inbound/outbound pair, merges existing untyped edges, clears
memetic state, performs its own cascade cleanup, sorts, computes the resulting
structure snapshot and validates the candidate. The default cost gate rejects
`after.growth_units >= before.growth_units`; the explicit override admits a
cost-increasing candidate. That gate is applied after cleanup.

Success includes the requested UUID, transform classification, bias changes,
bypass weights/merge flags, before/after snapshots and creature. Refusal is a
structured `CollapseSkip`. Typed incident edges, self-loop bypasses, unknown or
non-hidden neurons, aggregate targets and non-IDENTITY squashes have distinct
paths. The seven tests above do **not** individually exercise every refusal,
memetic clearing or every report field; these remain separate replay obligations.

Core already has two relevant implementations. A cutover must assess reuse of
them before adding another graph rewriter:

| Boundary | Ockham `collapse_identity` | Core [IDENTITY chain fold][chain] | Core [cleanup with IDENTITY splicing][cleanup] |
|---|---|---|---|
| Selection | Requested UUID; one requested collapse followed by cascade cleanup | First eligible chain in listing order; at most one fold | Opt-in `CleanupOptions.splice_identity`; considers eligible hidden IDENTITY neurons across cleanup, not a requested UUID |
| Shape | Multiple inbound/outbound pairs; observation-input sources supported | Exactly one inbound and one outbound; source must be a listed IDENTITY neuron, so an unlisted observation input is skipped | Multi-edge splicing exists; enabled only for forward-only creatures |
| Existing bypass | Adds to existing untyped edge and reports the merge | Existing untyped bypass prevents this fold | Uses cleanup's squash/role-aware collision rules |
| Aggregate target | Refuses the collapse | Refuses the fold | Aggregate guard permits a one-inbound, zero-bias relay shape, subject to the remaining collision/representability guards |
| Cost policy | Strict decrease after cleanup unless caller explicitly overrides | No Ockham cost override or targeted refusal contract | At most nine net new synapses per splice; no equivalent cost override |
| Outcome | Target-specific success report or structured refusal | Creature and optional removed neuron | Cleanup result/report; different scope and refusal/report semantics |

Since #864 the chain fold also admits the exact observation-fed subset
described above; the table rows are pinned to the historical revision.

The chain fold additionally guards ordering, role types, non-finite arithmetic
and paths reaching IF conditions or discontinuous squashes. Cleanup splicing
has its own IF bias/support-constant, merged-weight and `f32` representability
guards. These are comparisons of source contracts, **not measured results for
the seven Ockham fixtures**. In particular, the aggregate test cannot be called
native parity merely because both libraries expose IDENTITY removal.

[Whole-creature `CompactOptions`][compact] exposes mode and feedback-loop policy,
not a requested collapse UUID or `allow_cost_increase`. Its pipeline has other
rewrites: a chain-helper refusal alone does not predict the whole pipeline's
result. Replacing a targeted call with whole-creature compaction requires explicit
candidate-scope and reporting decisions, not just a function-name substitution.

## Caller obligations and remaining evidence

The frozen [sweep caller][sweep] tries the targeted exact collapse before the
merge/prune/substitution ladder. A successful collapse becomes an Identity
candidate. A refusal is retained as a finding and the ladder continues; it is
not automatically a terminal blocked visit. Preserving only a returned graph
would lose that distinction.

The [canonicalisation caller][canonical] applies default collapse to eligible
UUIDs, records removed neurons/synapses and rule counts, and participates in a
fixed-point pre-pass. In [run.rs][run], canonicalisation precedes authoritative
baseline scoring. A changed graph also updates retained metadata and the
incumbent identity. That ordering is not evidence of a pre/post authoritative
score comparison for each collapse. This map does not cover all canonicalisation
or sweep assertions.

With the original collapse suite now executed at its pinned dependency, the
next acceptance evidence must replay its prepared inputs through the chosen
native interface, then through
the real WASM boundary where applicable. It must preserve or explicitly justify
candidate scope, cost override, aggregate refusal, metadata and report differences,
and exercise the caller's scorer/acceptance path. Existing core cleanup should
be reused or extended at its canonical owner when a required contract is missing.
This document changes no algorithms, fixtures, pins or tolerances and establishes
none of that runtime parity. GitHub closed #779 automatically after the
documentation-only performance PR #852 merged; that closure does not establish
the remaining acceptance evidence. The downstream Ockham cutover remains open.

[collapse]: https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/collapse.rs
[fixtures]: https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/fixtures.rs
[sweep]: https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/sweep.rs#L815
[canonical]: https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/canonical.rs#L598
[run]: https://github.com/stSoftwareAU/NEAT-AI-Ockham/blob/febc59d836bcb165e99aaa149a13f52bdcad431e/ockham/src/run.rs#L311
[chain]: https://github.com/stSoftwareAU/NEAT-AI-core/blob/d1019e5c3e7d54515f9ae22db63b273b38c29254/neat-core/src/compact_identity_chain.rs
[cleanup]: https://github.com/stSoftwareAU/NEAT-AI-core/blob/d1019e5c3e7d54515f9ae22db63b273b38c29254/neat-core/src/prune_cleanup.rs
[compact]: https://github.com/stSoftwareAU/NEAT-AI-core/blob/d1019e5c3e7d54515f9ae22db63b273b38c29254/neat-core/src/compact_creature.rs
