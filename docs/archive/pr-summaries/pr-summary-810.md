# PR summary — Issue #810

## Summary

Cleanup's constant cap (`MAX_SUPPORT_CONSTANTS = 3` bias-1 constants per
creature, `IF` roles included) now also merges a surplus constant whose edge
would land a second time on a `MEAN` target. The two edges' weights are summed,
and every inward weight of that `MEAN` is multiplied by `(n - 1) / n`, where `n`
is its inward edge count before the merge. `MEAN` computes `Σ w·a / n + bias`,
so its output is unchanged in real arithmetic. A `HYPOT` / `HYPOTv2` collision
still keeps the constants apart and names the surplus on
`CleanupOutcome::surplus_constants`; #817 removes those squashes.

Closes #810.

## Spec

### Intent and Rationale

- `merge_rule` returns `Never` for `MEAN`, so `can_repoint_onto` used to refuse
  any cap merge that put a second edge on a `MEAN`. More than three constants
  then survived compaction.
- The `(n - 1) / n` rescale is the rewrite the issue agreed on (Round 3): one
  merged edge, with the divisor's change folded into the weights.

### Essential Design Decisions

- The rewrite runs **only** inside `enforce_constant_cap` (Round 4).
  `can_repoint_onto` takes a new private `MeanCollision` argument: the fold path
  passes `Refuse`, and the cap passes `Rescale`. `merge_rule`, `merge_weights`,
  `insert_edge` and the splice path are unchanged, so fold, rewire and
  duplicate-edge merges onto a `MEAN` still keep both edges.
- `Engine::merge_onto_mean_rescaled` handles the surplus constant's `MEAN` edges
  one at a time, recomputing `n` for each merge. The rewrite therefore stays
  exact even when one constant feeds several `MEAN`s or has duplicate edges into
  one. Merged edges are recorded on `removed_synapses`, as `insert_edge` does.
- There is no per-merge skip for a `MEAN` that feeds an `IF` condition (Round
  5). The `f32` drift is within tolerance, and in `Safe` mode
  `compact_creature`'s exactness probe (#814) still discards a result that moves
  beyond `max(1e-5, 1e-4 * scale)`.

### Undiscoverable Facts

- The owner accepts float-level drift from the rescale (Round 5): "within the
  tolerances of normal floats".
- `HYPOT` / `HYPOTv2` keep the exception until #817, because the owner says no
  production creature uses them (Round 2).

## Evidence

Backend-only Rust change; no UI files are touched.

```mermaid
flowchart LR
    S["surplus constant S"] --> C{"can_repoint_onto(S, host, Rescale)"}
    C -- "HYPOT collision" --> K["keep S, name it on surplus_constants"]
    C -- ok --> M["merge_onto_mean_rescaled:<br/>sum S's MEAN edge into host's,<br/>scale MEAN inward weights by (n-1)/n"]
    M --> R["repoint_outward(S, host, 1.0)"]
    R --> D["remove S, record on merged_constants"]
```

- `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`
  covers the issue's "Done means" end to end. The fixture has five bias-1
  constants feeding the positive and negative roles of two `IF`s, plus a `MEAN`
  read by both `IF` conditions. Safe `compact_creature` returns `Changed`, with
  at most 3 constants, all at bias `1`. Outputs at five probes are within
  `max(1e-5, 1e-4 * scale)` of the input's, and the hand-derived value at
  `x = 0` is `1.4`. `cleanup_creature` on the result reports `changed == false`
  with `surplus_constants` empty, and a second compaction is `NoOp`.
- `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`
  checks the rewrite's weights against values derived by hand: `2/3`, `2/3`,
  `0.2·2/3` and `0.3·2/3`, with 4 inward edges. It also checks the merged and
  surplus lists and the `MEAN` value `(x + 1.5) / 6`, and that a second cleanup
  changes nothing.

## Test Plan

- **Rewritten:**
  `neat-core/tests/prune_cleanup.rs::a_budget_the_maths_will_not_allow_is_reported_rather_than_forced`
  is now `surplus_constants_on_a_mean_merge_and_rescale_its_inward_weights`, on
  the same fixture.
  - The issue retires the old behaviour: "Existing tests … that assert the
    `MEAN` cap exception … are rewritten to assert the merge".
  - Removed assertions: 5 constants survive, and
    `surplus_constants == ["c-4","c-5"]`. The issue makes both untrue for a
    `MEAN`.
  - Kept assertion: `assert_same_function` on the same fixture, so the "no
    change to what it computes" guard remains.
  - The "surplus is named, not silently left" behaviour moves to the new test
    below.
- **Added:**
  `neat-core/tests/prune_cleanup.rs::surplus_constants_on_a_hypot_are_still_reported_rather_than_forced`.
  - It is the old test's assertions on a `HYPOT` target: 5 constants,
    `surplus_constants == ["c-4","c-5"]`, nothing merged, and the same function.
  - It is green on base as well, by design: it pins the exception that remains.
- **Added:**
  `neat-core/tests/compact_creature.rs::safe_compaction_caps_constants_feeding_if_roles_and_a_mean_at_three`.
- **Red against the unfixed base source** (base `prune_cleanup.rs` restored, new
  tests kept):
  - The compaction test failed with `4 constants survived`.
  - The rewritten cleanup test failed with `left: 5, right: 3`. The executor
    observed this; my own re-run stopped at the first failing test binary.
- **Green after the fix:**
  `cargo test -p neat-core --test prune_cleanup --test compact_creature` gave 62
  and 54 passed. `a_mean_target_keeps_one_edge_per_folded_source` and the other
  fold-path `MEAN` tests still pass unchanged.
- **Full gate:** `./quality.sh < /dev/null` passed on the final head
  (`✅ All quality checks passed!`). That covers fmt, clippy `-D warnings`, the
  full workspace tests, docs and the release build.

Not checked: `cargo check -p neat-core --target wasm32-unknown-unknown`. The
diff touches no wasm-gated code. No downstream consumer was compiled, because no
public API changed. Remaining risk: a direct `cleanup_creature` / `PostPrune`
call runs no exactness probe, so an ulp-level `IF` flip from the rescale is
accepted there, as the issue agreed (Round 5).
