# PR Summary — stSoftwareAU/NEAT-AI#4281 and #4283

## Summary

**Before:** cleanup's `IF` repair (`Engine::repair_if_neurons`,
`neat-core/src/prune_cleanup.rs`) scanned every synapse once per `IF` neuron:
`inward_roles` for the downgrade policy, `static_condition_branch` (two scans,
a `fixed_activation` scan per condition source and a fresh listing-position
map) for the rewrite policy, and each rewrite flatten rebuilt the whole synapse
list. A cleanup pass was
O(`IF` neurons x synapses). Fleet creatures carry about 9,000 `IF` neurons and
64,000 synapses, and every NEAT-AI `fix()`, breed and seed import ends in the
`exactZero` compact mode, which runs this cleanup even when it answers `noOp`.
NEAT-AI measured that on a real fleet creature (13,284 neurons, 64,300
synapses, 9,110 `IF`): native cleanup 3.85-4.4 s, of which `repair_if_neurons`
was 3.66 s, and 20 s for one `finaliseExactZero` in the WASM bundle
(NEAT-AI `docs/archive/pr-summaries/pr-summary-4281.md`). That is the
main-thread stall behind `repair-fix`, `population-repair` and
`seed-finalise` in stSoftwareAU/NEAT-AI#4281 and #4283.

**After:** each pass reads every `IF` through an `InwardIndex` built once (rows
of `synapses` by `to_uuid`, in storage order, plus listing positions). A
rewrite flatten strips roles in place and leaves its dropped rows where they
are; the index forgets them at once, so a later `IF` reads the creature the
flatten left, and the pass removes every flatten's dropped rows in one sweep
when the loop ends. On a fleet-size `IF`-heavy creature a no-op
`finalise_exact_zero` goes from 4.4-4.9 s to 0.24 s, and the rewrite policy
from 18-55 s to 0.16-0.26 s (table below). Results are bit-identical to the
pre-change algorithm.

**How:**

- `InwardIndex` (private) answers `inward_roles`, the neuron's listing index and
  `static_condition_branch`. The rule itself is not copied:
  `fixed_activation_from` and `decide_static_branch` take the two lookups as
  closures, and both the scan (`fixed_activation` / `static_condition_branch`,
  still used by `prune_neuron` and the corpus flatten) and the index call
  through them.
- `flatten_branch_edges` is now the one home of which edges a flatten keeps.
  `flatten_static_if_with_tags` (compaction's constant-`IF` collapse and the
  corpus flatten) calls it and removes the rows at once with `remove_rows`; the
  cleanup calls it and defers the removal to its end-of-pass sweep.
- `InwardIndex::forget` and `remove_rows` fail loud (panic) if handed a row
  that is not the flattened `IF`'s or rows out of order, rather than answer
  from an index that no longer describes the creature.
- No public item changed (everything touched is private or `pub(crate)`), so
  this is a patch bump. No production creature was changed.

Part of stSoftwareAU/NEAT-AI#4281 and stSoftwareAU/NEAT-AI#4283. NEAT-AI still
needs its `neatCore` pin bump, and #4283's yield-between-seeds and per-seed
operation label are NEAT-AI work.

## What dominated, and what is left

- On the base, almost all of a no-op finalise is the `IF` repair: changing
  only the repair takes the fleet-size fixture's no-op `finalise_exact_zero`
  from 4.4-4.9 s to 0.24 s, which matches NEAT-AI's 3.66 s of 4.4 s on the real
  creature. The rewrite policy was worse still because
  `static_condition_branch` also rebuilt the listing-position map (every
  neuron's uuid, cloned and hashed) once per `IF`.
- After the change nothing in `finalise_exact_zero` scales with `IF` x
  synapses. The remaining 0.24 s (native) is linear work spread over many
  steps: cloning the creature, the canonical sorts, string hashing, the two
  result validators (`creature_validate`, `validate_creature_topology`) and
  the frozen gate's content comparison. No single step dominates.
- An intermediate version of this branch rebuilt the index after every
  flatten. That kept the rewrite policy at 3.1 s on 3,000 decided `IF`s
  (O(flattens x synapses), because each flatten also rebuilt the synapse
  list), which is why the flatten now defers its removal to one sweep.
- A creature with no `IF` neurons gains nothing here: #4283's all-`TANH`
  fixture's cost is the linear work above.

## Evidence

### Timings

Native, release profile (`opt-level = 3`, fat LTO, one codegen unit), x86_64,
4 vCPU shared container, `rustc 1.99.0`. Fixture:
`neat-core/tests/common/if_heavy_scale.rs` `FLEET_SCALE` (13,010 listed
neurons, 9,000 `IF`, 64,000 synapses), `_BROKEN` (every tenth `IF` missing its
negative arm: 900 repairs) and `_DECIDED` (every third `IF` reads a constant
condition: 3,000 flattens). "Before" is the base `Develop` @ c93d6ed with the
same fixture, two runs of one sample each (each takes seconds to minutes);
"after" is the best of 5. Indicative only; nothing gates on them.

| Case | Before | After | Speed-up |
| --- | --- | --- | --- |
| `cleanup/downgrade/fixed_point` (what `exactZero` runs) | 4,227-4,780 ms | 196 ms | ~22x |
| `cleanup/downgrade/broken` | 6,769-9,300 ms | 262 ms | ~26x |
| `cleanup/rewrite/fixed_point` | 17,657-18,604 ms | 162 ms | ~109x |
| `cleanup/rewrite/broken` | 39,545-43,416 ms | 264 ms | ~150x |
| `cleanup/rewrite/decided` | 55,161 ms | 253 ms | ~218x |
| `finalise_exact_zero/fixed_point` (`noOp`) | 4,386-4,890 ms | 244 ms | ~18x |
| `compact_creature_json` `exactZero`, JSON in and out (`noOp`) | 4,510-5,093 ms | 322 ms | ~14x |

The committed bench (`neat-core/benches/if_repair_cleanup.rs`, public API
only, so it also runs on the base) reports the same order on the change:
`cargo bench -p neat-core --bench if_repair_cleanup` gave 235 ms, 497 ms,
271 ms, 450 ms, 333 ms and 379 ms for the six cases above it covers, on the
same host under some load. WASM was not measured here (no `wasm32` target in
this environment); NEAT-AI's bench `bench/IfHeavyFinaliseLargeCreature.ts`
measures it after the pin bump.

### Bit-identical: differential oracle

`neat-core/src/prune_cleanup/if_repair_index_tests.rs` keeps the
**pre-change** repair, its scans and the pre-change `flatten_static_if_with_tags`
**verbatim** (only `reference_` names), so the oracle shares none of the index,
`flatten_branch_edges` or `remove_rows` code. Over 4,000 generated `IF`-dense
creatures (conditions from observations, fed neurons, constants on forward and
back edges and unfed hidden neurons; missing, doubled and untyped arms; exact
duplicate rows; frozen marks; tags that merge when a role is stripped), under
both policies:

- `indexed_repair_cleans_every_generated_creature_exactly_as_the_scan_did`:
  the whole cleanup loop with the production repair vs the reference must be
  equal in everything observable: creature, tags, every outcome list in
  order, pass count, or the error. Coverage floors guard the generator (5,642
  downgrades, 330 positive and 3,988 negative flattens, 3,219 restored arms,
  2,737 tagged repairs, 2,553 errors at 4,000 seeds; floors are a tenth).
- `indexed_repair_rewrites_each_pass_exactly_as_the_scan_did`: one repair call
  at a time, state for state, through four passes; 1,634 calls flatten two or
  more `IF`s, the only place the deferred sweep and `forget` matter.
- `the_free_flatten_rewrites_every_neuron_as_the_pre_change_flatten_did`: the
  free flatten, for every neuron, both branches, with and without tags (85,374
  edges dropped, 3,650 tag changes).
- `static_condition_and_fixed_activation_answer_as_the_scan_did`: the scan and
  the index readers against the pre-change readers for every neuron and
  observation.
- `an_if_flattened_to_nothing_decides_a_later_if_in_the_same_call`: a flatten
  that leaves an `IF` with no inward edge makes it a fixed source for a later
  `IF` in the same call (expected values derived in the test).

Fleet-size behaviour tests (`neat-core/tests/prune_cleanup_if_heavy.rs`)
derive their expectations from how the creature was built: the whole creature
settles to a no-op; downgrade retypes exactly the 900 short `IF`s; rewrite
restores exactly their negative arms in listing order; rewrite flattens exactly
the 3,000 decided `IF`s, each to the branch its condition weight's sign picks
(both branches occur), and the deciding constant goes with them.

### Mutation evidence

Each mutation applied alone to `prune_cleanup.rs`, `cargo test -p neat-core
--lib prune_cleanup` run, mutation reverted:

| Mutation | Result |
| --- | --- |
| end-of-pass sweep removed (dropped rows never removed) | killed (4 tests) |
| `forget` keeps an emptied `IF` as a key | killed (4) |
| `forget` is a no-op | killed (4) |
| downgrade skips the first inward row when stripping roles | killed (3) |
| `inward_roles` undercounts edges | killed (4) |
| indexed `fixed_activation`: nothing has inward edges | killed (4) |
| first tick reads every edge as forward | killed (4) |
| `InwardIndex::of` reverses storage order | killed (4) |
| `InwardIndex::of` drops the last synapse | killed (4) |
| indexed neuron lookup returns the first listed neuron | killed (4) |
| a negative flatten also keeps untyped edges | killed (4) |
| survivors' tags not normalised | killed (4) |
| `remove_rows` removes the row after each one named | killed (5) |
| the cleanup's flatten retypes nothing | killed (3) |
| downgrade retypes the neuron after the `IF` | killed (4) |
| `inward_roles` overcounts edges (`+ 1`) | survived: equivalent, because `IF_MINIMUM_INWARD` is 3 and three distinct roles already need three edges |

### Gates

`cargo +1.99.0 fmt --check`, `cargo +1.99.0 clippy --workspace --all-targets
-- -D warnings` and `cargo +1.99.0 test --workspace` pass. `./quality.sh`
fails only the six bats cases that already fail on untouched `Develop` in this
environment (five in `runlib.bats`, one in `bump_deps.bats`); with those and
the missing `cargo-deny` / `codespell` skipped, every later step passes,
including the lockfile freshness check, `--all-features` clippy and tests,
doctests and `cargo doc` with `-D warnings`.
