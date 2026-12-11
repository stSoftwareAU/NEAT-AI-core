# PR summary — Issue #893

## Summary

Teaches the canonical safe zero-weight pass
(`neat-core/src/compact_zero_weight.rs`) the role-aware exact-zero rule: a
role-typed synapse (`condition`, `positive`, `negative`) of exactly `±0.0`
weight is redundant and is dropped when the shared guards permit. The decision
lives in one new primitive, `redundant_zero_role_edges`, which the
creature-level pass applies and which producers (NEAT-AI-Forests grafting) can
call per role **before emitting**, so the redundant edge is never built.

Closes #893.

- `ZeroEdgeSource::{Input, Constant, Unbounded}` classifies a role edge's
  source. A `±0.0` weight times a finite activation adds `±0.0` to the role
  sum, but `0 × ±∞` is `NaN`, so only an edge whose source activates provably
  finite is removable: inputs (finite under the family data contract the
  untyped half of the pass already assumes) and constants (validation rule 8
  keeps every non-input bias finite, and a constant activates to exactly its
  bias). Hidden and output sources keep their zero edges.
- `redundant_zero_role_edges(&[(ZeroEdgeSource, f64)]) -> Vec<usize>` is the
  single owner of the decision. `+0.0` and `-0.0` are treated identically
  (`weight == 0.0`). Indices ascend, so survivors keep their listing order.
- The **last role edge stays**: when every edge of a role qualifies, the last
  qualifying edge in listing order survives, because validation rule 12
  requires one edge per role and this pass never repairs one back into
  existence.
- `prune_zero_weight_synapses` groups each `IF` target's typed inbound edges
  per role in listing order and applies the shared decision. Untyped (or
  unknown-type) edges into an `IF` feed the positive sum, so they join the
  positive bucket as unbounded survivors — they are never this rule's to drop,
  and the frozen untyped contract (aggregate targets, output inbound, late
  reads, non-finite repair) is untouched.

## Spec

### Intent and Rationale

`compact_zero_weight.rs` unconditionally protected every typed synapse and
every `IF` target. A valid `IF` condition with an input term of weight `1` and
an additional unity-constant condition term of weight `-0.0` (or `+0.0`) then
kept a redundant edge, and the scorer's structural penalty paid for it. The
same applies to eligible positive/negative branch terms. Removing the
redundant edge is an exact rewrite on finite activations:

- the condition sum feeds only the strict `> 0` test, and both signs of zero
  compare identically there (`+0.0 > 0` and `-0.0 > 0` are both false), so the
  branch selection can never change;
- the branch sums see `x + ±0.0`, which is `x` exactly (IEEE round-to-nearest;
  the only observable change would be the sign of a zero sum, which no
  downstream comparison distinguishes — the same property the frozen untyped
  rule has had since the TypeScript port);
- non-finite weights keep their existing unconditional repair, and a source
  that can activate `±∞` keeps its zero edge because `0 × ±∞ = NaN` would
  otherwise replace a defined term.

The new rule lands in the shared Rust primitive only — no consumer-specific
copy. No epsilon is used; the pass stays exact and idempotent.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@861187cf7aa7 (v0.31.11) —
  since 2026-12-11, 0 overlapping, 0 cited by an owner, 0 delivered by this
  issue. Classification: **actionable**.
- `HYPOTv2` retired with Issue #830 before this rule landed, so the aggregate
  guard here covers `MINIMUM`, `MAXIMUM` and `MEAN` (and would cover
  `HYPOTv2` again via `a_zero_term_counts` if the name ever returns).
- Signed zeros are **not** rewritten anywhere by this change: a kept `-0.0`
  weight still exports as `-0.0`. The rule only removes edges; it never
  canonicalises the sign of a weight.
- The untyped half of the pass is byte-for-byte the pre-existing behaviour:
  every pre-existing test (native and doctest) is untouched and green.

## Evidence

Backend-only Rust library change; no UI files touched.

```mermaid
flowchart LR
    P["producer (grafting)"] -->|"(kind, weight) per role"| D["redundant_zero_role_edges"]
    C["creature"] -->|"IF targets, role buckets"| D
    D -->|"drop indices"| R["emit / prune"]
    R --> V["creature_validate rule 12 holds"]
```

Representative demonstration: a depth-2 grafted-tree shape (child `input-1 >
0.5` with a zero positive leaf, root `input-0 > 0` whose threshold rides a
unity-constant condition edge of weight `-0.0`). The pass removes exactly the
root's `-0.0` condition edge, keeps the child's zero positive leaf (it is the
last edge of its role), and the compiled creature activates identically to the
unpruned one on every boundary record — including `±0.0` and
`±f32::MIN_POSITIVE` inputs. See
`neat-core/tests/compact_zero_weight_roles.rs::a_representative_grafted_tree_loses_only_redundant_edges`.

Structural/scorer effect: removed weights are exactly zero, so the
magnitude-average weight penalty is unchanged by construction; the scorer's
structural penalty drops by one synapse per removed edge. (Authoritative
scorer fitness on a live corpus is demonstrated by the consumer PR,
NEAT-AI-Forests #160, which runs the real scorer against the emitted
candidate.)

## Requirements Coverage

- **met** — `+0.0` and `-0.0` treated identically; exact-zero role-typed terms
  removed only where target semantics (the target is `IF`), remaining role
  cardinality (one edge per role survives), ordering (survivors keep listing
  order), finite-activation assumptions (input/constant sources only),
  recurrent/forward-only constraints (no back-edge or late-read retention is
  weakened; outputs and late-read targets keep their guards) and validity
  (every pruned fixture clears `creature_validate`) permit — evidence:
  `compact_zero_weight.rs` and `neat-core/tests/compact_zero_weight_roles.rs`.
- **met** — necessary last role edges preserved, never repaired back into
  existence — evidence:
  `::the_last_edge_of_a_role_survives`, `::a_representative_grafted_tree_loses_only_redundant_edges`.
- **met** — aggregate protections, non-finite/IEEE cases, memetic
  consistency, frozen-edge contracts retained — evidence:
  `::aggregate_targets_keep_their_zero_edges`,
  `::a_zero_role_edge_from_a_hidden_neuron_survives`,
  `::memetic_rows_of_removed_edges_are_pruned`,
  `::kept_signed_zero_weights_export_unchanged`. No epsilon in the exact pass.
- **met** — the shared Rust primitive is the sole owner; a reusable producer
  entry point is exposed — evidence: `redundant_zero_role_edges` +
  `ZeroEdgeSource`, exported from `lib.rs`, applied by
  `prune_zero_weight_synapses` and (in the consumer PR) by Forests' emitter.
  Signed zeros are not globally rewritten; only removal happens, and only
  where the sign is immaterial (branch selection) or the edge's source is
  provably finite.
- **met** — native and WASM/TS parity: the rule is scalar code on the shared
  `CreatureExport` path with no wasm-only branches; the parity records
  (`deno test --allow-read tests/wasm_prune_parity_test.ts` and the compaction
  parity record) pass under `./quality.sh`, and all existing tests are
  untouched and green. Synthetic regressions cover `+0`/`-0` in each `IF`
  role, remaining vs last role, the strict `> 0` boundary, a zero source
  (zero-bias constant and zero-weight input term), the non-finite-activation
  case (hidden source), aggregate exceptions, export stability and
  idempotence.
- **met** — equal outputs under the existing safe contract on representative
  data, with the magnitude-average penalty unchanged (removed weights are
  exactly zero) and floating-point summation untouched (`x + ±0.0 = x`
  exactly); the incumbent is preserved on any failed check because the pass
  removes edges only when the guards hold and never rewrites weights.

## Test Plan

- Added `neat-core/tests/compact_zero_weight_roles.rs` (14 tests, no existing
  test edited).
  - Role rule: `+0.0`/`-0.0` condition edges from the unity constant drop
    identically; zero positive and negative edges drop when their role
    survives; zero condition edges from an input and from a zero-bias
    constant drop.
  - Guards: the last edge of a role survives (and validates); a zero role
    edge from a hidden neuron survives (not provably finite); untyped zero
    edges into `IF` targets stay kept (frozen contract); typed zero edges
    into non-`IF` targets stay kept; `MINIMUM`/`MAXIMUM`/`MEAN` targets keep
    their zero edges.
  - Stability: idempotence and survivor order; memetic rows of removed edges
    are pruned while surviving rows stay; a kept `-0.0` weight exports with
    its sign and round-trips equal.
  - The shared decision: table tests over role lists, including all-zero
    roles (last edge stays), unbounded sources, and non-finite weights.
  - A representative depth-2 grafted-tree shape: exact removal, retained zero
    branch, validation, and compile-and-activate equality on the strict
    boundary.
- All 143 pre-existing test targets pass under `cargo test --workspace`;
  `./quality.sh` is green; clippy reports no warnings on the new code.
