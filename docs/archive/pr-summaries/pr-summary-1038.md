# PR Summary — Issue #1038

## Summary

**Before:** `compile_creature` gave each listed neuron's `uuid` a node index
without checking whether the uuid was already taken. Two listed neurons sharing
a uuid compiled. The later one silently took the mapping and every synapse
naming the uuid, while both stayed listed. `drop_saturated_inputs` then reported
one removed synapse once per listed neuron, so its `dropped` list was longer
than the number of synapses it removed. A listed neuron named like one of the
creature's own inputs (`input-0`) took over that observation's edges the same
way.

**After:** a listed uuid that is already taken is refused with the new
`CreatureError::DuplicateNeuronUuid { uuid }`, naming the first repeat in
declaration order. Taken means an earlier listed neuron carries it, or it is one
of the creature's own input wire uuids (`input-N` with `N < input`, in the
spelling core writes). An input-shaped uuid past the declared width names no
observation and still compiles. A creature whose listed uuids are distinct
compiles exactly as before. `drop_saturated_inputs` and every other caller that
compiles first now answer `InvalidCreature("Duplicate neuron UUID: <uuid>")` for
such a creature.

Closes #1038.

## How

- `neat-core/src/creature.rs`: new private `unique_listed_uuids`, called in
  `compile_creature_impl` right after `validate_creature_width` and before
  `validate_no_duplicate_synapses`. Two neurons sharing a uuid also turn their
  edges into a repeated triple, and the shared name is the cause, so it is what
  the refusal names. The returned set replaces the one the destination check
  (Issue #682) used to build, so no extra allocation. New variant with `Display`
  (`Duplicate neuron UUID: <uuid>`) and no `source()`.
- `neat-core/src/compact_saturated_input.rs`: the monotonic drain of dropped
  synapse indices is now the `pub(crate)` helper `retain_undropped`, so the
  repeated-index case stays testable now that the public entry point can no
  longer produce it. Behaviour is unchanged.
- Docs: module docs and `compile_creature` docs, a README section "One neuron per
  UUID (Issue #1038)", and a `0.47.0` breaking-change log entry in
  `RELEASING.md`.

### Breaking signal and downstream consumers

`CreatureError` is not `#[non_exhaustive]`, so adding a variant breaks an
exhaustive `match`, and refusing creatures that used to compile changes
documented behaviour. The commit carries `feat(creature)!:` and a
`BREAKING CHANGE:` footer, so `version-increment` takes the minor (0.46.16 to
0.47.0). This follows the `0.19.0` precedent (`UnknownTargetUuid`, Issue #682):
an additive variant on a non-`#[non_exhaustive]` enum, not a three-phase
removal. A code search across the registered consumers found no exhaustive
`match` on `CreatureError`; the `downstream-consumers` job is the proof.

## Test change (replaced base test)

- **Base test replaced:**
  `compact_saturated_input_differential::repeated_drop_indices_from_neurons_sharing_a_uuid_match_the_reference`.
- **Obsolete base behaviour:** a creature with two listed neurons sharing a uuid
  compiled, and `drop_saturated_inputs` reported five drops for three removed
  synapses (one per listed neuron). Issue #1038 asks for exactly this change.
  Its suggested fix reads "Refuse a creature with a repeated neuron uuid at
  compile time with a named `CreatureError`, in the same fail-closed style as
  `CreatureError::DuplicateSynapse`, with a test for the refusal." and ends
  "Either way, update the differential test above, which pins the current
  double report." So the fixture can no longer reach the drain loop with a
  repeated index. The issue's own failure scenario names this test:
  "its differential test `repeated_drop_indices_from_neurons_sharing_a_uuid_match_the_reference`
  ... records it: a fixture with three removed synapses reports five drops."
- **Remaining behaviour and covering tests:**
  - the same fixture must now be refused identically by production and the
    verbatim pre-change reference:
    `neat-core/src/compact_saturated_input_differential.rs::neurons_sharing_a_uuid_are_refused_identically`
    (exact `InvalidCreature("Duplicate neuron UUID: h")`, nothing dropped);
  - the property the old test protected, that a repeated drop index is consumed
    whole and cannot stall the cursor and retain a later drop, is kept by
    `neat-core/src/compact_saturated_input_differential.rs::repeated_drop_indices_are_consumed_whole_and_do_not_stall_the_cursor`.
    It drives `retain_undropped` directly with the old drop list (0, 0, 1, 1, 4)
    over six synapses, asserts the hand-derived survivors (weights 2, 3, 5) and
    equality with the pre-change binary-search filter. Mutation: `while` → `if`
    in the drain makes it fail;
  - the refusal itself: `neat-core/tests/creature_compile_neuron_uuid.rs` (7
    tests below).

## Test plan

- New `neat-core/tests/creature_compile_neuron_uuid.rs` (7 "what" tests):
  distinct uuids still compile every declared edge (3 synapses, against
  over-refusal); two listed neurons sharing a uuid are refused as
  `DuplicateNeuronUuid`, not `DuplicateSynapse`; a listed neuron reusing
  `input-0` is refused; `input-1` past a width of 1 is not a repeat and
  compiles; the first repeat in declaration order is named (fixture
  `b, a, b, a`, where reading backwards or in hash order would give `a`); a
  repeated output uuid is refused when the output count matches; and the
  `Display` text, with `source()` returning `None`.
- Red first: with the variant added but no check, 4 of the 7 failed (the
  shared-uuid case returned `DuplicateSynapse`, the rest compiled). The updated
  differential test fails on Develop's behaviour.

### Mutation evidence

Each mutation was applied on its own and reverted before commit.

| Mutation | Result |
|---|---|
| Listed repeats no longer refused (`!listed.insert(uuid)` replaced by insert-then-`false`) | red: 3 new tests plus the differential test |
| All refusals removed | red: 4 new tests plus the differential test |
| Input-wire check removed (`names_an_input = false`) | red: `a_listed_neuron_reusing_an_input_wire_uuid_is_refused` |
| Off-by-one width (`index <= creature.input`) | red: `an_input_shaped_uuid_past_the_declared_width_is_not_a_repeat` |
| Neurons walked in reverse (`.iter().rev()`) | red: `the_refusal_names_the_first_repeat_in_declaration_order` |
| Uuid rule moved after `validate_no_duplicate_synapses` | red: `two_listed_neurons_sharing_a_uuid_are_refused` |
| `Display` wording changed | red: the display test plus the differential test |
| Drain `while pending.next_if_eq(&i)` replaced by `if` | red: `repeated_drop_indices_are_consumed_whole_and_do_not_stall_the_cursor` |

My first declaration-order fixture (`a, b, b, a`) is a palindrome, so the
reverse-walk mutation survived it. The fixture is now `b, a, b, a`, and that
mutation fails.

### Gates

- [x] `cargo test --workspace` — 2548 passed, 0 failed, 1 ignored.
- [x] `cargo fmt --all -- --check` — clean.
- [x] `cargo clippy --workspace --all-targets -- -D warnings` — clean for this
  diff. The local clippy (1.97) flags `manual_range_contains` in
  `compact_simplify_large_weights.rs`, which this PR does not touch; it was
  allowed for the run. Local runs used `--ignore-rust-version` (the crate needs
  1.99).
- [ ] `./quality.sh` in full, the bats suites, shellcheck, the Deno gate and
  `scripts/check-downstream-consumers.sh` — not run locally (tools not
  installed); CI runs them.
