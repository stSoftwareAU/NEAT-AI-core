# PR Summary — Issue #1035

## Summary

**Before:** `sort_synapses_canonically` (`neat-core/src/if_graft.rs`) gave
listed neuron `j` the index `input + j` with plain `usize` addition. The
function is public and documented as safe on a creature whose width has not
been validated (Issue #1030), so a Rust caller could build a `CreatureExport`
whose `input` is within `neurons.len()` of `usize::MAX`. With overflow checks
(the dev and test profiles) the sort panicked; in a release build the index
wrapped, so listed neurons took small indices that collided with real inputs
and the synapses came out in the wrong order.

**After:** the index is `input.saturating_add(j)`. A neuron whose index cannot
be represented sorts last, exactly like an endpoint that names no neuron
(`usize::MAX`), and ties keep their input order because the sort is stable.
Every representable index is unchanged, so the order of any creature that did
not overflow is unchanged.

**How:** one line in the sort, a comment beside it, and one sentence in the
public doc comment. No public signature changed. `input + j` was the only
addition in this entry point: `input-N` endpoints resolve through
`canonical_input_index`, whose `str::parse` returns `None` (sorted last) on
overflow rather than wrapping. `index_map` keeps its own `creature.input + j`;
it sits behind `validate_creature_width`, which caps `input` at
`MAX_NODE_COUNT`, so it cannot overflow and is out of scope.

Closes #1035.

## Evidence

Two tests in `neat-core/tests/canonical_synapse_order.rs`. The pre-change
reference sort in that file cannot be the oracle here, because it walks the
declared width, so each expected order is derived by hand from the documented
key and written beside the assertion.

- `sort_places_a_neuron_past_usize_max_last_instead_of_overflowing` —
  `input = usize::MAX` with two neurons, the case the issue names. `n0` sits at
  `usize::MAX`, `n1` overflows and sorts as `usize::MAX`. Expected weights
  `[3.0, 2.0, 1.0]`.
- `sort_keeps_representable_neurons_in_place_and_ties_the_overflowed_one_with_unknowns`
  — `input = usize::MAX - 1` with three neurons and an unknown `ghost`, so a
  representable listed index (`usize::MAX - 1`) is shown sorting ahead of the
  saturated group, and the overflowed neuron ties with `h1` and `ghost` in
  input order. Expected weights `[5.0, 3.0, 1.0, 2.0, 4.0, 6.0]`.

Red first, on the base source (test profile): both tests panicked with
`attempt to add with overflow` at `if_graft.rs:1247`. In a release build of the
base (overflow checks off) both failed on the order instead, with exactly the
wrapped orders the test comments predict: `[1.0, 3.0, 2.0]` and
`[5.0, 2.0, 6.0, 3.0, 4.0, 1.0]`.

Mutation sweep on the fix (each applied alone, suite run, reverted):

| Mutation of `input.saturating_add(j)` | Test 1 | Test 2 |
| --- | --- | --- |
| `input + j` (the base) | panics | panics |
| `input.wrapping_add(j)` | red (order) | red (order) |
| `input.checked_add(j).unwrap_or(0)` | red (order) | red (order) |
| `input.checked_add(j).unwrap_or(input)` | green | red (order) |

The last row is why the second test exists: at `input = usize::MAX` every
fallback that lands on `input` equals the sentinel, so only the
`usize::MAX - 1` fixture tells a wrong fallback from the right one.

## Test Plan

- [x] `cargo test --workspace` — 187 suites, 2540 passed, 0 failed, 1 ignored.
- [x] `cargo fmt --all -- --check` — clean.
- [x] `cargo clippy --workspace --all-targets -- -D warnings` — clean for this
  change. The local toolchain is rustc 1.97 (the workspace declares 1.99, so the
  local runs used `--ignore-rust-version`), and its clippy flags
  `manual_range_contains` in `compact_simplify_large_weights.rs`, a file this PR
  does not touch; with that one lint allowed the workspace is clean. CI runs
  the declared toolchain.
- [ ] `./quality.sh` in full — not run locally: shellcheck, bats and Deno are
  not installed here. CI runs them; this PR changes no shell, bats, Deno or
  Mermaid content.
