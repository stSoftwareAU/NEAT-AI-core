# PR summary — Issue #823

## Summary

`prune_zero_weight_synapses` kept an exact-zero untyped synapse only when its
target was an `IF`. For four aggregate squashes a zero-weight term is not a
no-op in the forward pass (`CompiledNetwork::activate`):

- `MINIMUM` / `MAXIMUM` take the extreme over every term, so a `0` term can be
  the extreme;
- `MEAN` divides by the inward edge count;
- `HYPOTv2` computes `sqrt(Σ(bias + w·a)²)`, so each synapse adds `bias²`.

Dropping such an edge changed the neuron's activation, and `compact_creature` in
`Safe` mode reported the changed creature as `Changed`. The prune now keeps an
exact-zero untyped edge into an `IF`, `MINIMUM`, `MAXIMUM`, `MEAN` or `HYPOTv2`
target. `HYPOT` (`sqrt(Σ(w·a)²) + bias`) and point-wise squashes still lose it.

Closes #823.

## Spec

### Intent and Rationale

- The issue's suggested fix: treat the four aggregates the way `always_keep`
  already treats an `IF` target. The `if_targets` set became
  `zero_term_targets`, and its membership is one private predicate,
  `a_zero_term_counts(SquashType)`, which documents why each squash is in or
  out.

### Essential Design Decisions

- `HYPOT` is deliberately left out, as the issue says, so a zero edge into it is
  still pruned.
  `an_exact_zero_into_a_hypot_is_still_removed_and_the_output_is_unchanged`
  shows that the guard does not cover every aggregate.
- A target's squash is read through `parse_squash_name` (a missing squash is
  `IDENTITY`). An unparsable name is not in the set, as before.
- Keeping these edges is a departure from TypeScript `shouldAlwaysKeep`, which
  guards only `IF`. It is recorded in the module rustdoc, the README's
  canonical-compaction section and `docs/research/compaction-native-api.md`.
- The output and back-edge last-inbound guard (Issue #815) and the non-finite
  repair are unchanged. A kept aggregate edge counts as a kept inbound, as a
  kept `IF` edge already did.

### Undiscoverable Facts

None.

## Evidence

Backend-only change, with no UI files. The tests below verify the fix.

```mermaid
flowchart LR
    Z["finite, exactly 0, untyped synapse"] --> T{"target squash"}
    T -- "IF, MINIMUM, MAXIMUM,<br/>MEAN, HYPOTv2" --> K["kept: the term counts"]
    T -- "HYPOT or point-wise" --> G{"last inbound of an output<br/>or back-edge-read neuron?"}
    G -- yes --> K
    G -- no --> R["removed: algebraic no-op"]
```

## Test Plan

The fixture is the one from the issue: two inputs, hidden `m` (the squash under
test), `input-0 -> m` 1.0, `input-1 -> m` 0.0, `m -> output-0` 1.0. Expected
values are literals, with the derivation written beside each one.

- `neat-core/tests/compact_zero_weight.rs` (new):
  - `an_exact_zero_into_a_maximum_stays_and_the_output_is_unchanged`: `[-1, 5]`
    gives `max(-1, 0) = 0`.
  - `an_exact_zero_into_a_minimum_stays_and_the_output_is_unchanged`: `[1, 5]`
    gives `min(1, 0) = 0`.
  - `an_exact_zero_into_a_mean_stays_and_the_output_is_unchanged`: `[2, 5]`
    gives `(2 + 0) / 2 = 1`.
  - `an_exact_zero_into_a_hypotenuse_v2_stays_and_the_output_is_unchanged`: bias
    `0.5`, `[1, 5]` gives `sqrt(2.5)`.
  - Each of the four asserts that the original gives the stated value, that the
    prune removes nothing and returns the creature unchanged, and that the
    output is unchanged. All four were red on the unfixed code: the prune
    removed the edge (`removed_zero_synapses` was `1`, expected `0`).
  - `an_exact_zero_into_a_hypot_is_still_removed_and_the_output_is_unchanged`:
    the control. The edge is removed and `[3, 5]` gives `3.5` before and after.
    It passes on both the unfixed and the fixed code.
- `neat-core/tests/compact_creature.rs` (new):
  - `a_zero_edge_into_a_maximum_keeps_its_output_in_safe_mode`, the issue's
    `compact_creature` `Safe` fixture. It was red on the unfixed code with
    `-1.0` against the expected `0.0`.
  - `a_zero_edge_into_a_mean_keeps_its_output_in_safe_mode`. It was red with
    `2.0` against the expected `1.0`.
- No existing test was edited or removed. The golden and legacy compaction
  captures and the large-creature tests (`compact_creature_large.rs`) still
  pass.

Results on the final code:

- `cargo test -p neat-core --test compact_zero_weight --test compact_creature --test compact_creature_large`:
  15, 51 and 5 tests passed (after merging the latest `Develop`).
- `cargo test -p neat-core --doc prune_zero_weight_synapses` passed.
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean.
- markdownlint and `scripts/check_mermaid.ts` passed on the edited docs.
- `./quality.sh < /dev/null` exited 0 ("All quality checks passed!").

Not checked:

- The `wasm32` build was not run. The change touches no wasm-only code.
- `scripts/check-downstream-consumers.sh` was not run; CI runs it. No public
  signature changed. The behaviour of the public `prune_zero_weight_synapses`
  changed only for the four aggregate targets, where it now keeps the edge.
- `aggressive_prune` uses a similar `IF`-only guard for tiny weights. That pass
  is approximate by design, so it was left out of scope.
