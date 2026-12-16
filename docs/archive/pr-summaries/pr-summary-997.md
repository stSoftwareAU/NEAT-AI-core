# PR summary — Issue #997: `NeuronExport` round-trips neuron tags

## Summary

`neat_core::NeuronExport` now has a `tags: Option<Vec<CompactTag>>` field. A
creature that core reads and writes keeps its neuron tags. Before this change
core dropped them, which is why five family repos each keep a `CreatureMeta`
sidecar that re-reads the tags and attaches them again on write.

- **Reading** uses one tolerant rule, `compact_tags::deserialize_wire_tags`. It
  is the rule all five sidecars use:
  - a `tags` value that is not an array counts as absent;
  - each object entry with a string `name` is kept;
  - a `value` that is not a string becomes its JSON text, and a missing `value`
    becomes `""`;
  - any other entry is dropped.

  So a creature that parses today still parses.
- **Writing:** a missing `tags` key stays missing, and `[]` is written back as
  `[]`. String-valued tags come back byte for byte.
- **Compaction JSON is unchanged.** `creature_value` still treats the compaction
  request's tag sidecar as the source of truth. A neuron with no sidecar entry
  is written without `tags`, so the new field does not reach any compaction
  response.
- **Breaking change:** the field breaks struct literals that list every field.
  The commit uses `feat!:`, and `RELEASING.md` has a `0.46.0` entry. Every
  `NeuronExport` literal in this repository now adds `tags: None`.

The consumer cut-overs (step 3) belong to five other repositories, and
creature-level tags are still missing (see below). Part of #997

## Spec

### Intent and Rationale

- Core is the right owner of the creature wire format. Five copies of the same
  parse, re-attach and serialise code exist only because core dropped neuron
  tags.
- The read is tolerant, not strict. If `CompactTag`'s strict `Deserialize` were
  used for the field, `parse_creature_json` would refuse a creature that parses
  today (for example a tag with `"value": 3`, which the Forests fixture uses).

### Essential Design Decisions

- **Only neuron tags.** `CreatureExport` has no `Default`, so consumers build it
  with literals that name every field. A new creature-level `tags` field would
  break all of them in one PR. AGENTS.md forbids that: a public-API change needs
  three PRs (add the alternative, migrate every consumer, then remove). So
  creature-level `tags` are not modelled here, and the consumers' `upsert` of
  creature tags still needs them.
- **No `uuid`/`memetic` option.** `CreatureExport` does not model the creature
  `uuid`, so it is already dropped on write. A caller that must drop `memetic`
  sets `creature.memetic = None`. The issue asked for a core option only "if
  callers need it", and one assignment does not need an option.
- **Two tag read rules in core.** `CompactTag`'s derived `Deserialize` stays
  strict, because `parse_request_tags` refuses invalid tag shapes in compaction
  requests. The new field uses the tolerant rule. Making the two agree would
  change compaction's refusal contract, which is outside this issue.
- **`[]` stays `[]`.** The issue asks for byte-for-byte round trips. The
  sidecars dropped an empty list, so a consumer fixture with `"tags": []` will
  get `[]` back after its cut-over.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@5ebe5f115c0b — since
  2026-12-15T23:10:41Z (issue opened). The worker's check was unverified, and
  the five consumer paths it named are not in this repository. I listed the
  commits on `Develop` since that date with
  `gh api
  "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-15T23:10:41Z&path=<file>"`.
  For `neat-core/src/creature.rs` that returned `5ebe5f1` (#1006, squash maths)
  and `447f43a` (#1005, the score formula); for `RELEASING.md` it returned
  `447f43a`. Neither touches tags. There is no `INTENT.md`. Classification:
  **actionable**.
- The five sidecars each apply the same read rule: Forests
  `forests/src/meta.rs`, and Ockham, Rebase, Lamarck and Backpropagation
  `*/src/tags.rs`. I read Forests in a local checkout and the other four through
  `gh api …/contents`.
- This repository's manifests do not declare any of those five repositories, so
  this run cannot push to them or declare a cross-repo PR there.
- The defined `spec-reviewer` and `standards-reviewer` agents failed with HTTP
  429 ("You've reached your Fable limit"). Both reviews were run by read-only
  general-purpose agents on Opus, with the same brief and inputs.

## Evidence

This is a library change with no UI files.

- **Red then green.** I wrote `neat-core/tests/neuron_tags_round_trip.rs` first.
  Against the unchanged struct it failed to compile with
  `error[E0609]: no field 'tags' on type 'NeuronExport'`. With the change it
  passes 3 tests.
- **Compaction JSON unchanged.** `cargo test -p neat-core --tests` passed with
  no edit to any golden file (`neat-core/tests/golden/*.json`), including the
  tagged compaction fixtures.
- **Consumer cut-over, per repository (step 3).** Once this has merged and
  `release.yml` has tagged it:
  1. Move the pin with `scripts/family-pins.sh`.
  2. Read neuron tags from `neuron.tags` and add them with
     `neuron.tags.get_or_insert_with(Vec::new).extend(…)`.
  3. Delete the neuron half of `parse_tags`/`tags_value`/`CreatureMeta`.

```mermaid
flowchart LR
    J["creature JSON<br/>neurons[].tags"] -->|"parse_creature_json<br/>deserialize_wire_tags"| N["NeuronExport.tags"]
    N -->|"creature_to_json<br/>(absent stays absent)"| O["creature JSON"]
    N -.->|"compaction JSON ABI:<br/>CompactionTags sidecar wins"| C["creature_value"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Only NEAT-AI-core parses neuron tags; no other family repo
  defines `parse_tags` or `CreatureMeta`. — reviewer: partial — reason:
  external: each of NEAT-AI-Forests, -Ockham, -Rebase, -Lamarck and
  -Backpropagation must move its pin to the release this PR cuts and delete its
  sidecar. This repository's manifests declare none of them, so no run here can
  push there. Deleting `CreatureMeta`/`upsert` completely also needs
  creature-level `tags` in core. That is a `CreatureExport` field and needs the
  three-PR flow: first add `Default` to `CreatureExport`, then move every
  consumer's literals to `..Default::default()`, then add the field. I departed
  from `partial` because no consumer has changed yet. Core's half is in
  `neat-core/src/creature.rs` (`NeuronExport::tags`).
- **missing** — Each repo's existing tag tests pass with unchanged JSON output.
  — reviewer: partial — reason: external: those tests live in the five consumer
  repositories and run with their cut-overs. One known difference: a neuron with
  `"tags": []` now gets `[]` back, where the sidecars dropped it. That follows
  the issue's byte-for-byte requirement. I departed from `partial` because none
  of those tests has run against this change yet.
- **partial** — `./quality.sh` passes everywhere touched. — evidence:
  `./quality.sh < /dev/null` exited 0 in this repository on `1fdb94d` —
  reviewer: missing — reason: external: the consumer repositories' gates run
  with their cut-overs. The reviewer saw no run in the diff; the gate was run
  here and passed.
- **unrequested** — `creature_value` writes no `tags` for a neuron the
  compaction sidecar has no entry for, pinned by
  `the_sidecar_is_authoritative_for_neuron_tags_in_compaction_output` —
  reviewer: unrequested — reason: without it, the new field would leak struct
  tags into compaction JSON responses and change their output.
- **unrequested** — `tags: None` added to every `NeuronExport` literal and
  doctest in this repository — reviewer: unrequested — reason: the reviewer
  called this required by the new field, not scope creep; the field does not
  compile without it.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer used
  `AGENTS.md` and `RELEASING.md`. It found no violations and checked:
  - the breaking signal: the `feat!:` subject and the `0.46.0` log entry;
  - the three-phase flow: this adds a field to a struct that already derives
    `Default`, as in the `0.39.0` `frozen` precedent;
  - every in-repo literal is updated;
  - one owner for the tolerant tag read rule;
  - compaction JSON output is unchanged;
  - "what not how" tests;
  - oracle rules 1–3: hand-written literal expected values, no vacuous oracles;
  - no expected value changed in any existing test.

## Test Plan

- Added `neat-core/tests/neuron_tags_round_trip.rs`:
  - `tagged_neurons_round_trip_byte_for_byte`: an exact string round trip, the
    typed view, and pretty output;
  - `absent_tags_stay_absent_and_an_empty_list_stays_empty`;
  - `tag_values_are_read_as_the_family_sidecars_read_them`: a non-array `tags`
    is absent; numbers, booleans, objects, `null` and a missing value become
    strings; entries with no string `name` are dropped.
- Added `the_sidecar_is_authoritative_for_neuron_tags_in_compaction_output` in
  `neat-core/src/compact_tags.rs`. The struct and the sidecar carry different
  tags, so the test can tell which one won.
- Existing tests and doctests changed only to add `tags: None` to `NeuronExport`
  literals. No assertion was removed or changed.
- `cargo test -p neat-core --test neuron_tags_round_trip`: 3 passed.
- `cargo test -p neat-core --lib compact_tags`: 3 passed.
- `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core --no-deps`: clean.
- `./quality.sh < /dev/null`: exited 0 on `1fdb94d`, the PR's last code commit.

## Not checked

- `cargo check -p neat-core --target wasm32-unknown-unknown` was not run,
  because the target is not installed here. No wasm-only code changed.
- `scripts/check-downstream-consumers.sh` was not run locally. Only
  NEAT-AI-Forests was inspected: its `NeuronExport` literals use
  `..Default::default()`. The `downstream-consumers` CI job compiles all
  registered consumers.
- The consumer cut-overs and creature-level `tags` are not done (see the missing
  criteria).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
