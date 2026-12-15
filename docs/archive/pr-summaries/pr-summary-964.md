# PR summary — Issue #964: round-trip frozen neurons and synapses and keep their topology fixed

## Summary

`NeuronExport` and `SynapseExport` now carry `frozen: Option<bool>`. It round
trips through `parse_creature_json` / `creature_to_json`: an absent key stays
absent, and an explicit `false` comes back as `false`. A new owner module,
`neat-core/src/frozen_topology.rs`, holds the topology rule
(`check_frozen_topology`) and the one weight lever for a frozen synapse
(`refit_frozen_synapse`).

Where the rule is enforced:

- **Compaction** seeds `CompactionTags` from the struct marks and admits each
  rule's rewrite through `frozen_gated`. A rewrite that would break the rule is
  narrowed or skipped, and the rest of the pass still runs. It keeps frozen
  synapses, and synapses touching a frozen neuron, out of the aggressive prune.
  It writes the marks back onto the result, and returns
  `CompactError::FrozenTopology` as a backstop.
- **`prune_neuron` / `prune_synapse`** refuse frozen targets.
- **`squash_trial`** honours the struct marks.

Several entry points still don't run the check (listed under Acceptance
Criteria). Part of #964.

This is a signalled breaking change: the commit carries a `BREAKING CHANGE:`
footer, and RELEASING.md has a `0.39.0` breaking-change log entry.

## Spec

### Intent and Rationale

- A worker that loaded a creature through the Rust structs and wrote it back
  dropped `frozen`. Putting the field on the structs fixes the round trip at the
  one serde boundary every entry point shares.
- One function, `check_frozen_topology`, owns the rule. Compaction, pruning and
  the backstops all call it, so the rule is never restated in each pass.

### Essential Design Decisions

- `Option<bool>` with `skip_serializing_if = "Option::is_none"` is what keeps an
  absent key absent, so a creature written before the field existed is
  unchanged. A plain `bool` would print `false`.
- **Compaction enforces the rule one rewrite at a time, not one pass at a
  time.** An earlier revision of this branch discarded a whole safe or cleanup
  pass when any rewrite in it touched frozen structure. `iterate_to_stability`
  then saw no change and stopped, so every unrelated rewrite was lost too — a
  regression for JSON callers who already sent `frozen: true` as a tag (pre-PR
  verifier finding 2). Now `frozen_gated` (`compact_creature.rs`) wraps every
  rule in `safe_pass` and the cleanup step:
  - with nothing frozen the rule runs as before, with no clone taken;
  - a rewrite that keeps `check_frozen_topology` is admitted;
  - a removal-only rewrite (zero-weight prune, backward-synapse removal) is
    narrowed: the removed synapses touching frozen structure are put back and
    the other removals are kept (`restore_frozen_synapses`);
  - a cleanup step that removed a dead frozen neuron gets it back with its
    inbound synapses, but only when every restored synapse ends at a frozen
    neuron, so no survivor changes value (`restore_frozen_neurons`);
  - anything else is skipped, with the tags restored, and the next rule runs.
    The complement bypass and identity-chain fold pass over a candidate whose
    neighbourhood is frozen (`CompactionTags::neighbourhood_frozen`) and move on
    to the next candidate. Synapse keys compare roles through
    `parse_synapse_type`, so cleanup's spelling-only role normalisation is not
    read as removing a frozen synapse. The Issue #814 exactness probe still
    judges a pass as a whole, as before.
- **The six standalone narrow JSON modes keep their existing parity contracts:**
  `simplify`, `tracedConstants`, `repairInward`, `cleanupOrphans`,
  `removeHidden` and `mergeDuplicates`.
  `neat-core/tests/compact_narrow_cleanup_json.rs` and the WASM golden pin those
  contracts with frozen fixtures. For example, `cleanupOrphans` turns a frozen
  orphan into a constant and now clears its struct mark as well as its tag. This
  conflicts with the issue's "do not change its squash or its type" and is
  recorded as `missing` below.
- **Unresolved contradiction with AGENTS.md's three-phase public-API rule.** A
  new public field on two structs that are not `#[non_exhaustive]` breaks every
  struct literal. There is no phase-1 alternative for a field, because a
  consumer cannot name `frozen` before a core that has it exists.
  NEAT-AI-scorer, NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and
  NEAT-AI-Lamarck build these structs with literals; I checked their `Develop`
  heads. The `downstream-consumers` check stays red for them until each adds
  `frozen: None`. The pre-PR verifier proposes the phase-1 route RELEASING.md
  describes: add `#[derive(Default)]` or constructors to the two structs in a
  first PR, migrate each consumer's literals to `..Default::default()`, and only
  then land this field. That route exists and was not taken on this branch, so
  the three-phase finding stays open for the reviewer: merge this as is with the
  consumers migrated in step, or split it. The issue line it rests on: "Persist
  `frozen` on the neuron export and the synapse export."

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@c05c7bbce787 — since
  2026-12-12T23:22:22Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- Literal counts in each consumer's `Develop` head, from `grep` on a shallow
  clone this run: scorer 18, Rebase 6, Forests 43, Ockham 7, Lamarck 47,
  Backpropagation 0, Discovery 0.

## Evidence

Backend/library change only, with no UI files.

```mermaid
flowchart LR
    J["creature JSON<br/>frozen: true / false / absent"] --> P["parse_creature_json<br/>NeuronExport.frozen / SynapseExport.frozen"]
    P --> C["compact_creature_with_tags_until<br/>absorb_frozen_marks"]
    C --> S{"rule's rewrite breaks<br/>check_frozen_topology?"}
    S -- yes --> D["narrow or skip that rewrite<br/>next rule still runs"]
    S -- no --> K["keep rewrite"]
    K --> B["apply_frozen_marks<br/>backstop check"]
    D --> B
    B --> W["creature_to_json<br/>marks written back"]
```

## Acceptance Criteria

- **missing** — "do not remove it" — reason: compaction, `prune_neuron` and
  `prune_synapse` enforce it, but these do not: direct `cleanup_creature*`
  calls, the `graft_*` functions, `score_verified_prune`'s speculative trials
  (which read only the caller's `frozen_synapses` keys), and the narrow JSON
  modes. `removeHidden` deliberately removes a named frozen neuron under its
  pinned parity contract.
- **missing** — "do not change its squash or its type" — reason: enforced in
  compaction and `squash_trial`. The narrow `cleanupOrphans` mode still converts
  a frozen orphan into a constant (its pinned parity contract and WASM golden),
  and direct `cleanup_creature*` calls are not checked.
- **missing** — "do not add or remove a synapse that touches it" — reason: the
  `graft_*` functions can add a synapse touching a frozen neuron without the
  check, and the narrow JSON modes and direct `cleanup_creature*` calls can
  remove one.
- **missing** — "A frozen synapse keeps its endpoints and its role" — reason:
  same uncovered entry points as above. Compaction and `prune_synapse` enforce
  it.

## Standards Review

<!-- vibe-standards-review inputs="diff+AGENTS.md+RELEASING.md" -->

- **violation** — AGENTS.md three-phase public-API rule (a change that breaks a
  registered downstream does not merge) — evidence:
  `neat-core/src/creature.rs:161` — reason: required by #964. The issue asks for
  the field on the public export structs, and a field cannot be phased. The
  conflict and its consequence are recorded under Essential Design Decisions and
  in the RELEASING.md `0.39.0` entry.
- **violation** — doc claims must match code: wrong consumer-migration wording,
  and incomplete lists of entry points that skip the check — evidence:
  `RELEASING.md:233` — reason: fixed in this diff.
- **violation** — no vacuous oracle:
  `caller_frozen_tags_and_struct_marks_form_one_contract` passed before the
  change — evidence: `neat-core/tests/frozen_topology.rs:423` — reason: fixed in
  this diff. It now asserts that both the struct-marked and the tag-marked
  neuron survive and carry `frozen == Some(true)`, with an unfrozen control.
- **violation** — TDD: cleanup-stage rejection and the variants path were
  untested — evidence: `neat-core/src/compact_creature.rs:861` — reason: fixed
  in this diff (`post_prune_cleanup_keeps_a_frozen_dead_end_neuron`,
  `variants_keep_a_frozen_neuron_in_the_safe_and_aggressive_reports`).
- **violation** — no regression for existing callers: the whole-pass frozen
  discard lost unrelated rewrites for `compact_creature_until`,
  `compact_creature_json`, `compact_creature_variants_until` and
  `score_verified_prune`'s safe compactions (pre-PR verifier finding 2) —
  evidence: `neat-core/src/compact_creature.rs` (`frozen_gated`) — reason: fixed
  in this diff; the five tests listed under Test Plan were red before it.
- **clean** — "what" not "how" tests, independent oracles (hand-written JSON and
  literal values), and an unfrozen control beside every refusal; the
  `#[non_exhaustive]` claims in RELEASING.md are correct; the breaking signal
  and log entry are present; no expected value in an existing test changed,
  since existing tests only gained `frozen: None` literals.

## Test Plan

- `neat-core/tests/frozen_round_trip.rs` (new) checks four things. `true` round
  trips on a neuron and a synapse. An explicit `false` round trips. An absent
  key stays absent on output. A non-boolean `frozen` is refused.
- `neat-core/tests/frozen_topology.rs` (new, 30 tests):
  - Each `FrozenTopologyError` variant is triggered from a hand-built `after`.
    The refit succeeds, and refuses non-finite, f32-overflow, missing, unfrozen
    and ambiguous targets.
  - Compaction keeps a frozen COMPLEMENT neuron, a zero-weight synapse touching
    a frozen neuron, and a frozen zero-weight synapse. The aggressive prune
    leaves frozen synapses alone. The tags-plus-marks contract, the PostPrune
    cleanup and the variants path are covered.
  - The JSON round trip through `compact_creature_json` is covered.
    `prune_neuron` and `prune_synapse` refuse, and `squash_trial` refuses a
    struct-marked frozen neuron.
  - Frozen synapses are matched one-to-one (reviewer finding on
    `check_frozen_topology`): a surviving row answers for one original only.
    `one_surviving_row_cannot_answer_for_two_frozen_synapses` checks the guard
    directly with two identical frozen rows, and
    `post_prune_cleanup_never_coalesces_two_frozen_synapses_into_one` drives
    PostPrune over two identical frozen constant-to-MINIMUM rows (cleanup merges
    them to one row of the same weight when unfrozen) and asserts both stay.
    Both were red against the previous one-survivor-per-key match (2 FAILED,
    checked by restoring the old `frozen_topology.rs`) and pass now.
  - Each refusal test has an unfrozen control.
- `neat-core/tests/compact_narrow_cleanup_json.rs::cleanup_orphans_json_preserves_uuid_tags_f64_and_reports_conversion`
  (unchanged) went red after the field landed (the converted orphan kept
  `frozen: true`). It is green again now that `cleanupOrphans` clears the struct
  mark too.
- Five tests (`neat-core/tests/frozen_topology.rs`) pin the per-rewrite gate and
  the callers the verifier named. Each one failed at `cb59afd`, the head with
  the whole-pass discard (5 FAILED, checked in a scratch worktree), and passes
  now:
  - `a_frozen_neuron_does_not_hold_back_unrelated_safe_rewrites` covers `Safe`,
    `Aggressive` and `compact_creature_with_tags_until`;
  - `..._through_json` covers `compact_creature_json`;
  - `..._in_variants` covers both reports of `compact_creature_variants_until`;
  - `a_complement_beside_a_frozen_neuron_is_passed_over_and_the_next_is_bypassed`;
  - `post_prune_cleanup_removes_an_unfrozen_dead_end_beside_a_frozen_one`. Each
    asserts that the unrelated COMPLEMENT bypass, zero-weight prune or dead-end
    removal ran and that `check_frozen_topology` holds against the input.
    `score_verified_prune`'s safe compactions call the same
    `compact_creature_with_tags_until`; no frozen-input test drives it directly.
- `cargo test --workspace < /dev/null`: no failures.
  `cargo clippy -p neat-core --all-targets -- -D warnings`: clean.
- `CompactError::FrozenTopology` and `PruneError::FrozenTopology` are backstops.
  They can't be reached while the pass-level rejection and the prune pre-checks
  are complete. `check_frozen_topology` itself is tested directly.
- Existing tests and doctests only gained `frozen: None` in struct literals. No
  assertion was removed or changed.
- `./quality.sh < /dev/null` on the working tree after the one-to-one frozen
  synapse match: exit 0.

**Not done or not checked:** the `downstream-consumers` CI check was not run
locally, and it is expected to be red for the five consumers named above.
`wasm32`/`wasm64` builds were not checked; no wasm-only code changed. The entry
points listed under Acceptance Criteria remain uncovered.
