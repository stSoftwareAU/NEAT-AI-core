# Releasing NEAT-AI-core

This document defines how `neat-core` is versioned and released so that
downstream consumers (notably
[NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer), which pins a
`neat-core` release tag) can **discover breaking changes through
semantic versioning** rather than being broken silently (Issue #251, part of the
release-process redesign epic #248).

## Versioning policy

Versioning is how this crate makes rollback possible without a second copy of
anything:
[principle 8 — rollback is versioning and pinning, not duplicate code](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#8-rollback-is-versioning-and-pinning-not-duplicate-code)
of the family-wide
[engineering principles](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md).
NEAT-AI recovers from a bad release by re-pinning the last known-good revision
— its `neatCore.rev` and `assetSha256` — and each Rust consumer, NEAT-AI-scorer
included, recovers by re-pinning the last known-good release tag. Neither reaches for a superseded
implementation kept alive as a fallback.
[`AGENTS.md`](AGENTS.md#family-wide-engineering-principles) reads those
principles for this crate.

`neat-core` follows [Semantic Versioning](https://semver.org/). The single
source of truth is `[workspace.package].version` in the root `Cargo.toml`; the
`neat-core` crate inherits it via `version.workspace = true`.

The repository is **pre-1.0**, so the *major-equivalent* slot is the **minor**:

| Change kind  | Bump (pre-1.0)        | Bump (post-1.0) | Example                    |
|--------------|-----------------------|-----------------|----------------------------|
| Breaking     | minor (`0.1.x → 0.2.0`) | major (`1.x → 2.0.0`) | public type narrowing |
| Non-breaking | patch (`0.1.4 → 0.1.5`) | patch           | new additive API, perf fix |

A **breaking change is a major-equivalent bump**; everything else is a patch.

### What counts as breaking

A change is breaking if it can stop a downstream consumer that compiled and ran
against the previous version from compiling or behaving correctly, for example:

- Narrowing or changing a **public type**, including struct field types — e.g.
  `SynapseData::from_index` changing from `u32` to `u16` (neat-core #177, the
  change that motivated this policy).
- Changing a **public function/method signature**, return type, or trait bound.
- **Removing or renaming** any public item (function, type, field, module,
  feature flag).
- Changing the **serialised layout** or wire/binary format of data shared with
  consumers (e.g. the `.bin` training-stream format).
- Changing documented runtime **behaviour** in a way callers may rely on.

Additive, backwards-compatible changes (new public items, internal refactors,
performance work that preserves behaviour, doc fixes) are **non-breaking** and
bump the patch.

## How a version bump happens

Bumping is automated by the `version-increment` job in
`.github/workflows/ci.yml`, which runs on every pull request:

- By default it bumps the **patch**.
- When a **breaking signal** is present it bumps the **minor** (pre-1.0) instead,
  via `scripts/next-version.sh`.
- It skips the bump only when the head version **already satisfies the policy**
  for that signal, decided by `scripts/version-bump-needed.sh`. A bump commit
  already sitting on the branch is not proof on its own: a milestone branch
  collects patch bumps from its sub-PRs and may then acquire a breaking commit,
  so the branch still owes a minor bump.
- On a run Dependabot triggers, GitHub withholds Actions secrets, so the bump
  is computed but not pushed (a warning annotation says so) and the PR merges
  on its current version — the version gate accepts that for a non-breaking
  change, and the next PR bumps; missing push App secrets for any other actor
  fail the job (Issue #745, `tests/scripts/bot_push_action.bats`). A human
  push to the Dependabot branch (e.g. merging `Develop` in) re-runs CI with
  secrets and the bump is pushed as usual.
- Without the App, bump the version in your own push: see the
  [recovery steps](SECURITY.md#bot-push-credential).

### Signalling a breaking change

Signal a breaking change in **either** of these ways:

- Add the **`breaking-change` label** to the pull request; **or**
- Use a [Conventional Commit](https://www.conventionalcommits.org/) breaking
  marker in any commit on the PR — a `type!:` / `type(scope)!:` subject (e.g.
  `perf(network)!: narrow from_index to u16`) or a `BREAKING CHANGE:` footer.

`scripts/detect-breaking.sh` reads the commit markers; the label is read from the
PR metadata. Either signal triggers the major-equivalent bump. Its single
argument is a revision range and nothing else: an option-shaped value exits 2
with a diagnostic on stderr rather than reaching `git log` as a flag, and the
range is passed behind `--end-of-options` so git would refuse it even then
(Issue #608). `tests/scripts/detect_breaking.bats` is the gate. Both CI callers
capture the answer and the exit status separately and fail the step when the
script exits non-zero or prints anything other than `true` / `false`, so a
failed detector can never be read as "not breaking" (Issue #634);
`tests/scripts/ci_detect_breaking_exit_status.bats` drives the real step bodies
against a failing stub to pin that.

## Enforcement: breaking cannot ship on a patch-only bump

The `version-gate` job in `.github/workflows/ci.yml` is a **required check** that
fails the PR if a breaking change is shipping on a patch-only (or no) bump. It
compares the base-branch version against the head version using
`scripts/check-version-bump.sh`:

- a **breaking** PR must increase the minor (pre-1.0) or major (post-1.0);
- a downgrade is always rejected;
- a non-breaking PR may bump the patch (over-bumping is allowed).

These scripts are pure and unit-tested under `tests/scripts/`
(`next_version.bats`, `check_version_bump.bats`, `detect_breaking.bats`,
`version_bump_needed.bats`), so the policy logic is verified independently of
CI.

## Tags and GitHub releases

On every push to `Develop`, the `release` job in `.github/workflows/release.yml`
reads the workspace version and, if no `v<major.minor.patch>` tag/release exists
yet, cuts a **git tag + GitHub release** named `v<version>` (e.g. `v0.2.0`). It is
idempotent and **decoupled from the per-commit `wasm-bundle-<sha>` artifacts**:

- `wasm-bundle-<sha>` releases address **commits by SHA** (immutable bundles).
- `v<version>` releases address **versions** so consumers can pin and compare
  semver and react to breaking bumps.

## Changing or removing public API: the three-phase flow

This is a working system. **A change to core that breaks a registered
downstream consumer does not merge until that consumer is fixed** — however
good the idea (Issue #644). That covers every shape of break in
[What counts as breaking](#what-counts-as-breaking): removing or renaming a
public item, making a field or function private, narrowing a type, changing a
signature or documented behaviour. The rule is the same for all of them —
**add the alternative → migrate every consumer → remove the old surface** — as
three separate PRs, in that order, as #386 → #408 → #409 did for the
per-record scoring wrappers.

| Phase | What lands | Bump | Proof |
|-------|------------|------|-------|
| 1 — add | The replacement in core (an accessor, a new signature, a new module). The old surface keeps working; where the language allows, it carries `#[deprecated]` naming the deletion issue. | patch | `downstream-consumers` stays green — nothing broke |
| 2 — migrate | One PR per registered consumer moving it onto the replacement; each merges and moves its `neat-core.expected-version` if it needs to. | consumer's own | each consumer's own CI |
| 3 — remove | Delete the old surface or make the field private, with the breaking signal, the minor bump and a [breaking-change log](#breaking-change-log) entry. | minor (major-equivalent) | `downstream-consumers` is green **because** phase 2 is complete |

**The consumer list is a registry, not prose.**
[`scripts/downstream-consumers.txt`](scripts/downstream-consumers.txt) names
every repository that depends on this crate. Every registered consumer now
pins a release tag,
`neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v<semver>" }`
(Issue #681); the gate still accepts the older
`../../NEAT-AI-core/neat-core` path dependency.
[`scripts/check-downstream-consumers.sh`](scripts/check-downstream-consumers.sh)
clones each of them at `Develop` beside the candidate core and runs
`cargo check --workspace --all-targets`; the `downstream-consumers` job in
`ci.yml` runs it on every pull request and is a required check on `Develop`,
and `tests/scripts/check_downstream_consumers.bats` pins the gate's own
behaviour. A consumer that no longer compiles fails the core PR by name. A
repository is added to the registry in the same PR that gives it the
dependency — an unlisted consumer is an unprotected one. Locally,
`scripts/check-downstream-consumers.sh --workspace ..` compiles the sibling
checkouts you already have against the core you are editing.

**A git-tag pin is overridden, not trusted.** A consumer that pins a release
would otherwise compile that release and report the candidate core green
without ever looking at it, so in clone mode the gate appends
`[patch."<the git url the consumer declares>"] neat-core = { path = "<candidate>/neat-core" }`
to the clone's root manifest before `cargo check`. The patch is keyed by the
URL that consumer actually declares; a consumer whose manifest already carries
a `[patch]` for `neat-core` fails the gate rather than compiling a core this
repository cannot identify. `--workspace` mode writes nothing into the sibling
checkouts you already have, so it compiles them against the candidate core only
where they still use the path dependency. Consumers keep their pins current with
[`scripts/family-pins.sh`](scripts/family-pins.sh), the canonical helper each
one copies byte-for-byte and runs in its own PR — see
[Canonical `family-pins.sh`](README.md#canonical-family-pinssh-issue-681).

Why the order matters: `0.12.0` (#633) shipped phase 3 with phase 1 folded into
the same PR and no phase 2 at all. It was signalled correctly and `version-gate`
passed — until Issue #644 the policy only checked *how* a break was labelled,
never *whether anyone still depended on the old surface*. The production fleet
then built the Rust consumers from this repository's `Develop` at head, so
`rust_scorer` stopped compiling on every host within minutes of the merge, and
the prose consumer list this section used to carry named two of the six
repositories that broke.

Four properties of this repo shape the flow:

- **`#[deprecated]` is a hard error in-repo.** CI builds with
  `RUSTFLAGS="-D warnings"`, so the deprecating PR must migrate **every in-repo
  caller in the same PR** — a missed one fails the build rather than warning.
  A test that must keep calling the old API (a parity oracle, typically) carries
  an explicit `#[allow(deprecated)]` whose comment **names the deletion issue**.
  The downstream gate deliberately compiles consumers **without** `-D warnings`:
  a phase-1 deprecation must warn them, not break them.
- **There is no `CHANGELOG.md`.** The `v<version>` GitHub release cut by
  `release.yml` is the release note, so a deprecation is recorded by the version
  bump plus a note in `README.md` and the module docs. Adding the alternative is
  additive, so it ships on a **patch**; only the removal is breaking.
- **Removal preconditions**, all verified before the phase-3 PR (as #409 did):
  the replacement shipped in a **prior released version** and, where it could
  be expressed, the old item carried `#[deprecated]` there (a field going
  private cannot be deprecated — its phase 1 is the accessor, and its phase 2
  is every consumer reading through it); at most one in-repo caller remains;
  and `downstream-consumers` is green with every registered consumer already
  on the replacement. A `gh` code search across the consumer repos in the
  registry is a useful preview of phase 2; the gate is the proof.
- **Sibling removals take successive minors.** Several breaking removals on one
  milestone branch must be **rebased in sequence** so each takes the next
  major-equivalent slot (`0.6.0` → `0.7.0` → `0.8.0`) instead of colliding on a
  single version, which the `version-gate` job would otherwise let through as one
  bump covering several breaks.

```mermaid
flowchart LR
    A["Phase 1 — add the alternative<br/>#deprecated where possible<br/>migrate in-repo callers, patch bump"]
    B["Phase 2 — migrate every registered consumer<br/>one PR per consumer repo"]
    C{"downstream-consumers green<br/>+ prior release carries phase 1<br/>+ no in-repo caller?"}
    D["Phase 3 — remove or privatise<br/>breaking signal, minor bump<br/>+ breaking-change log entry"]
    E["wait — migrate the consumer first"]
    A --> B --> C
    C -- "yes" --> D
    C -- "no" --> E
```

A removal with **no** consumer at all (a dead module) still ends at phase 3 and
still needs a log entry — `0.4.0` and `0.5.0` below are that shape — and the
gate still runs, which is what proves there was no consumer.

## Breaking-change log

Each major-equivalent bump is recorded here so downstream consumers can see what
changed without diffing the API. The generated `v<version>` GitHub release notes
point back at this file.

### `0.51.0` — `CreatureError::WrongRecordWidth` (NEAT-AI#4653)

- **`CreatureError` gains a variant**, which the new `Creature::activate`
  answers for a record with another number of values than the creature has
  inputs. The enum is not `#[non_exhaustive]`, so a downstream exhaustive
  `match` on it stops compiling until it handles
  `WrongRecordWidth { expected, found }`.

No function that existed before answers the new variant. Every registered
consumer compiles against it (the `downstream-consumers` job).

**Migration** — add an arm, or a `_ =>` catch-all, for the new variant.

### `0.50.0` — Mish has its true slope (Issue #1103)

- **`apply_derivative` answers the slope of core's own Mish**, negative part
  included. It was wrong at most inputs, and 0 wherever the true slope is
  negative. Training results change for creatures with Mish neurons.

No name or signature changed.

**Migration** — none for a caller that only passes the slope on. One that relied
on Mish's slope never being negative must handle that now.

### `0.49.0` — `mutate_creature` and the outlier exports are deleted (NEAT-AI#4453)

- **`mutate_creature_json`** (deprecated in `0.48.2`) and its JS export
  `mutate_creature` are deleted, with the module `mutate_json`.
- **`shrink_outlier` and `pick_outlier`** are no longer JS exports. The Rust
  functions stay: `Creature::mutate` calls them.

Only NEAT-AI called these, and it calls `mutate_creature_turn` since its 9.1.111.

**Migration** — send the mutation as a turn of one, in `mutate_turn_json` or the
JS `mutate_creature_turn`, and read what became of it from `mutations[0]`:

```jsonc
// Before
{ "operator": "SUB_CONN", "focus": ["a"], "creature": {}, "options": {} }
// After
{ "mutations": [{ "operator": "SUB_CONN", "focus": ["a"] }], "creature": {}, "options": {} }
```

### `0.48.0` — `Mutation` is `#[non_exhaustive]` and carries `resquash` (NEAT-AI#4453)

- **`Mutation` has a `resquash` field**: what to record once the creature is
  scored, when the mutation gave a neuron another squash.
- **`Mutation` is `#[non_exhaustive]`**, so the next field is not a break.

**Migration** — only `Creature::mutate` and its siblings make a `Mutation`. Code
that takes one apart ends its pattern with `..`:

```rust,ignore
// Before
let Mutation { site } = mutation;
// After
let Mutation { site, .. } = mutation;
```

### `0.47.0` — `CreatureError::DuplicateNeuronUuid` (Issue #1038)

Two breaking counts, both on `compile_creature`'s UUID map:

1. **`CreatureError` gains a variant.** The enum is not `#[non_exhaustive]`, so a
   downstream exhaustive `match` on it stops compiling until it handles
   `DuplicateNeuronUuid { uuid: String }`.
2. **Documented runtime behaviour.** A creature listing a neuron whose `uuid` is
   already taken — by an earlier listed neuron, or as one of its own input wire
   UUIDs (`input-N`, `N < input`) — used to **compile**; it is now refused,
   naming the first repeat in declaration order. The check runs before the
   duplicate-synapse rule, so such a creature whose shared name also made two
   edges one repeated triple now reports `DuplicateNeuronUuid` where it used to
   report `DuplicateSynapse`.

The later neuron used to take the UUID's index silently, so every synapse naming
it was wired to that one neuron while both stayed listed, and every edit walking
`neurons` by UUID saw those synapses twice: `drop_saturated_inputs` reported one
removed synapse once per listed neuron. Through it and every other caller that
compiles first, such a creature is now refused (`drop_saturated_inputs` answers
`SaturatedInputError::InvalidCreature("Duplicate neuron UUID: <uuid>")`).

No registered consumer matches exhaustively on `CreatureError`: a GitHub code
search found only `matches!` and `.to_string()` uses (NEAT-AI-scorer,
NEAT-AI-Forests), and Backpropagation and Lamarck record that they match on no
variant. Nothing on the JSON wire changed, and a creature whose listed UUIDs are
distinct compiles byte-identically to `0.46.x`.

**Migration** — add an arm (or a `_ =>` catch-all) for the new variant, and give
every listed neuron its own UUID:

```rust
match err {
    // … existing arms …
    CreatureError::DuplicateNeuronUuid { uuid } => {
        eprintln!("two neurons share the UUID {uuid}");
    }
}
```

### `0.46.0` — `NeuronExport` carries `tags` (Issue #997)

One break, of **signature**: `NeuronExport` gains the public field
`tags: Option<Vec<CompactTag>>`. It is not `#[non_exhaustive]`, so a struct
literal that omits the field stops compiling. The registered consumers already
end their literals with `..Default::default()` since the `0.39.0` migration, so
they keep compiling.

Behaviour: a creature read and written by core keeps its neuron tags byte for
byte (absent stays absent, `[]` stays `[]`). The read is tolerant, exactly as
the family sidecars read it: `tags` that is not a JSON array is treated as
absent; an entry that is not an object with a string `name` is dropped; a string
`value` is kept, any other JSON `value` becomes its compact JSON text and a
missing `value` is `""`. Tags are written back as strings. The compaction JSON
ABI's output is unchanged, because its request sidecar (`CompactionTags`) stays
authoritative for neuron tags.

Not covered: creature-level `tags` are not modelled by `CreatureExport` (it has
no `Default`, so a new field there would break every consumer literal and needs
the three-phase flow), and creature `uuid` is not modelled, so it is still
dropped on write. A caller that must drop `memetic` sets `creature.memetic =
None` before writing.

Migration: end struct literals with `..Default::default()`, and replace a
sidecar's neuron-tag read and re-attach with `neuron.tags`.

### `0.45.0` — `ScoreError::InvalidObservationWidth` carries the width check's `CreatureError` (Issue #994)

Two breaking counts, both on `compute_score_components`'s width refusal:

1. **A variant changes shape.** `ScoreError::InvalidObservationWidth` was a unit
   variant and is now `InvalidObservationWidth(CreatureError)`, so a consumer
   that names it stops compiling until it matches the payload.
2. **Documented behaviour.** `compute_score_components` now applies the shared
   `validate_creature_width` rule. A creature declaring more than
   `MAX_NODE_COUNT` (65 536) inputs is refused with
   `CreatureError::TooManyNodes` where it used to be scored, and the message for
   a widthless creature is now the reference wording ("Must have at least one
   input neurons was: 0") instead of "creature has no inputs or no outputs".

Why: there is one width rule (Issue #550), and re-inlining the comparison let
this function drift from it. It also lets NEAT-AI-scorer delete its own
`compute_score_components` and import this one while keeping its typed width
refusal (Issue #994).

Migration: match `ScoreError::InvalidObservationWidth(_)` (or the inner
`CreatureError`). No registered consumer names `ScoreError`; a GitHub code
search found none outside this repository. NEAT-AI-Ockham calls
`compute_score_components` and formats the error as a string, so for it only the
wording of a widthless refusal changes; it still compiles against this release.

### `0.44.0` — the `Mean` variant and the no-bias kernels are removed (Issue #978)

A **signature** break: the last phase of the `MEAN` removal under #975
(deprecation `0.42.1` #976, name and load rejection `0.43.0` #977), the same
step `HYPOT` took in `0.35.0` (#832, #833), taken together for `MEAN`.

- `SquashType::Mean` (37) no longer exists. Every `match` arm, name mapping
  (`squash_name_from`, `squash_name`), derivative/error/profile row,
  forward-pass and batch-scoring arm (including the 4-way `process_mean_4way`
  helper) and pruning rule that named it is deleted. Code 37 stays in
  `squash::RETIRED_SQUASH_CODES` beside 35 and 36 and is never reused:
  `SquashType::from` maps it to `Identity` as it maps every unassigned code,
  but a compiled network declaring it is rejected at load before that mapping
  runs (#977), and `squash_name_for` in the packed validator reads it back as
  `UNKNOWN_SQUASH`.
- `SquashType::is_aggregate` now names **three** aggregates: `Minimum`,
  `Maximum`, `If`. Dispatch, hint semantics and the pruning rules that read
  the set follow it.
- `prune_cleanup` loses the rules that existed only for `MEAN`: `merge_rule`'s
  `MergeRule::Never`, the `MeanCollision` choice in `can_repoint_onto`, and the
  constant cap's `(n - 1) / n` rescale onto a `MEAN` target
  (`merge_onto_mean_rescaled`, Issue #810). The `MEAN` rows go from
  `prune_rewrite`'s single-edge conversion table and from
  `zero_inward_activation`.
- Deleted public kernels, which only the `MEAN` arms called:
  `simd::weighted_sum_no_bias_simd` and
  `simd::weighted_sum_no_bias_simd_unchecked` (wasm in `simd.rs`, native in
  `simd_native.rs`) and the reference kernel `simd::scalar::weighted_sum_no_bias`.
  The benchmark example and the `hot_paths` bench drop their no-bias cases.

**Migration:** a consumer that names `SquashType::Mean` stops compiling —
remove the arm or classify through `SquashType::is_aggregate()`. A consumer
calling a no-bias kernel passes a bias of `0.0` to `weighted_sum_simd` /
`scalar::weighted_sum` instead. Stored creatures and compiled networks were
already refused by #977, so no data change rides with this release.
NEAT-AI-Ockham named `SquashType::Mean` and moves off it before this release
is taken; no registered consumer called the no-bias kernels.

### `0.43.0` — core rejects the `MEAN` squash by name and by code (Issue #977)

No public item's signature changed except one addition: this is a
**documented runtime behaviour** break, the same pair of steps `HYPOT` took in
`0.31.0` (#830) and `0.33.0` (#831), taken together for `MEAN`.

- `parse_squash_name` answers `CreatureError::UnknownSquash` for `"MEAN"`, so a
  creature naming it is refused by `compile_creature`,
  `validate_creature_topology`, `prune_neuron`, `prune_synapse` and
  `cleanup_creature`, and every compaction pass treats it like any unknown
  squash.
- `CompiledNetwork::new` and `CompiledNetwork::from_parts` refuse a neuron whose
  squash byte is 37 with `NetworkError::RetiredSquashCode`, as they already did
  for 35 and 36.
- New: `squash::RETIRED_SQUASH_CODES` (`[35, 36, 37]`) and
  `squash::is_retired_squash_code`, the one home of the retired set (#944) that
  the loader and packed validation both ask.

**Decision** — core rejects and does not migrate. NEAT-AI stopped offering
`MEAN` and no longer loads it, and the owner confirmed no production creature
still uses it.

**Migration:**

- stop naming `MEAN` in creatures and fixtures; use `MINIMUM`, `MAXIMUM` or a
  summing squash instead;
- `SquashType::Mean` (deprecated since `0.42.1`, #976) remains until Issue #978
  removes it with its no-bias weighted-sum kernels. NEAT-AI-Ockham names it
  and moves off it before then.

### `0.42.0` — `cost_fx` removed; FX creatures train on `weighted_mse`

A **signature** break: the `cost_fx` module and its re-exports
`COST_FX_OUTPUTS`, `CostFxShapeError`, `cost_fx_record` and
`cost_fx_sum_batch_packed` are gone.

- **Why.** GRQ's FX creatures now train and score with the per-horizon
  weighted MSE in `weighted_mse` (added in `0.37.9`, #959), so CostFX has no
  caller. GRQ deleted its TypeScript CostFX, and the backprop trainer dropped
  its `CostFX` cost.
- **Migrate.** Replace `cost_fx_record` / `cost_fx_sum_batch_packed` with
  `weighted_mse_record` / `weighted_mse_sum_batch_packed`, passing one weight
  per output (GRQ uses `1/E[target²]`, normalised to mean 1). The weighted MSE
  accepts any output count, so `CostFxShapeError` has no replacement.
- **Tests.** `tests/cost_fx_parity.rs` and its fixture
  `tests/fixtures/cost_fx_golden.json` go with the module; they pinned the
  Rust port to GRQ's TypeScript, which no longer exists.

### `0.41.0` — the host-driven rewrites refuse a frozen-topology break (Issue #964)

Two kinds of break: **signature** and **documented behaviour**.

- **New variants.** `IdentityTargetError::FrozenTopology`,
  `SignatureMergeError::FrozenTopology`, `ObservedConstantError::FrozenTopology`,
  `AggregateDominanceError::FrozenTopology` and `CorpusIfError::FrozenTopology`.
  None is `#[non_exhaustive]`, so an exhaustive `match` on them stops compiling.
  Each also implements `Error::source` for the new variant.
- **`Eq` dropped.** `SignatureMergeError` and `ObservedConstantError` no longer
  derive `Eq` (`FrozenTopologyError` is not `Eq`); they keep `PartialEq`.
- **Behaviour.** `collapse_identity_target`, `merge_shared_signature_neurons`
  (on a merge that is kept), `fold_observed_constants`,
  `drop_dominated_aggregate_inputs`, `score_dominated_aggregate_inputs` and
  `flatten_corpus_decided_ifs` now refuse where they used to rewrite frozen
  structure. `score_observed_constants` surfaces the refusal as
  `ObservedFoldScoreError::Observation(ObservedConstantError::FrozenTopology(_))`
  before any score, and `score_dominated_aggregate_inputs` wraps it in
  `AggregateDominanceScoreError::Dominance`. `flatten_corpus_decided_ifs` used to
  surface a cleanup cascade that would remove frozen structure as
  `CorpusIfError::Cleanup(CleanupError::FrozenTopology(_))`; it now answers
  `CorpusIfError::FrozenTopology`. `propose_smooth_synapse_deletions` and
  `delete_smooth_synapse` widen what they treat as frozen: a synapse with its own
  `frozen` mark, or touching a frozen neuron (struct mark or tags) at either
  endpoint, is no longer proposed and `delete_smooth_synapse` returns `None`;
  before, only the tags' frozen synapse set and a frozen destination were
  honoured. No error type changes there.

**Migration.** Add a match arm (or a wildcard) for the new variants, and stop
relying on `Eq` for `SignatureMergeError` and `ObservedConstantError`; match
`CorpusIfError::FrozenTopology` where `CorpusIfError::Cleanup` was inspected for a
frozen break. Downstream check: NEAT-AI-Rebase `rebase/src/ockham.rs` and
NEAT-AI-Ockham `ockham/src/collapse.rs` match `IdentityTargetError` with a
wildcard arm; NEAT-AI-Forests `forests/src/readout/dead.rs` handles
`flatten_corpus_decided_ifs` errors through `to_string()`; a GitHub code search
found no downstream use of the other error types, so they keep compiling.

- **Behaviour, single-rule primitives.** Called directly, `bypass_complement*`,
  `fold_identity_chain*`, `collapse_constant_if*`, `fold_constants*`,
  `merge_redundant_constants*`, `merge_parallel_bridges*`,
  `remove_backward_synapses`, `simplify_large_weights` and
  `prune_zero_weight_synapses*` now skip frozen structure, and return their
  "changed nothing" result (the input, zero counts) where the rewrite would
  still break the frozen-topology rule. `aggressive_prune` pins a synapse that
  is marked `frozen` or touches a `frozen` neuron as if its index were passed.
  `fold_recorded_constant_f32` and `collapse_recorded_branches_f32` leave the
  creature as it was where the replay would break the rule. No signature
  changes; a creature with nothing frozen is rewritten exactly as before.

**Not covered:** `fold_traced_constants_indexed` (index buffers, no creature or
marks) and the `discovery_compensation` row operations (bias and weight writes
only, no topology change). See AGENTS.md, "One frozen-topology rule".

### `0.40.0` — every public rewrite entry point refuses a frozen-topology break (Issue #964)

Two kinds of break: **signature** and **documented behaviour**.

- **New variants.** `CleanupError::FrozenTopology`,
  `GraftError::FrozenTopology`, `RemoveNeuronError::FrozenTopology` and
  `TracedConstantError::FrozenTopology`. `CleanupError`, `GraftError` and
  `RemoveNeuronError` are not `#[non_exhaustive]`, so an exhaustive `match` on
  them stops compiling. `TracedConstantError` becomes `#[non_exhaustive]` and
  loses its `Eq` derive (it keeps `PartialEq`).
- **`SimplifyError`** changes from a struct with a `reason` field to a
  `#[non_exhaustive]` enum, `Refused { reason }` / `FrozenTopology(..)`, and
  **`TargetTransformError`** from a tuple struct to a `#[non_exhaustive]` enum,
  `Refused(String)` / `FrozenTopology(..)`. Both drop `Eq` (they keep
  `PartialEq`).
- **Behaviour.** `cleanup_creature`, `cleanup_creature_with`,
  `cleanup_creature_with_tags`, `cleanup_orphaned_neurons`,
  `prune_dead_subgraphs`, every `graft_*`,
  `merge_duplicate_synapses`, `repair_inward_synapses`, `remove_hidden_neuron`,
  `remove_neuron_by_bias_fold`, `remove_neuron`, `simplify_creature`,
  `fold_traced_constants`, `merge_affine_target`, `substitute_constant_target`
  and `ablate_mean_target` now refuse where they used to rewrite frozen
  structure. The JSON narrow modes (`simplify`, `tracedConstants`,
  `repairInward`, `cleanupOrphans`, `removeHidden`, `mergeDuplicates`,
  `exactZero`) answer `FROZEN_TOPOLOGY`; the golden record's `cleanupOrphans`,
  `removeHidden` and `mergeDuplicates` `narrow_operation` cases and its
  `repairInward/clear_roles_true` case now record the refusal, with unfrozen
  counterparts added. `score_verified_prune` no longer removes struct-marked
  frozen structure. `prune_neuron` / `prune_synapse` are unchanged: a cleanup
  cascade that would remove frozen structure still answers
  `PruneError::FrozenTopology` / `FROZEN_TOPOLOGY`, not `PruneError::Cleanup`.

**Migration.** Add the new arms; `SimplifyError { reason }` becomes
`SimplifyError::Refused { reason }`; `TargetTransformError(s)` becomes
`TargetTransformError::Refused(s)`. A GitHub code search over stSoftwareAU found
no registered consumer naming `CleanupError`, `GraftError`, `RemoveNeuronError`,
`SimplifyError`, `TracedConstantError` or `TargetTransformError` from neat-core
(NEAT-AI-Forests and NEAT-AI-Ockham define their own types of the same name).

**Still not covered:** the single-rule compaction primitives re-exported from
`lib.rs` when called directly (compaction composes some under `frozen_gated`;
`collapse_identity_target`, `merge_shared_signature_neurons`,
`fold_observed_constants`, `drop_dominated_aggregate_inputs`,
`delete_smooth_synapse` and `flatten_corpus_decided_ifs` are host-driven and
unchecked, the last only in its own IF flattening),
`fold_traced_constants_indexed` (buffers, no creature), the `compact_recorded_f32`
replays (`fold_recorded_constant_f32`, `collapse_recorded_branches_f32`, whose
`()` return cannot carry a refusal without a three-phase signature change) and
the `discovery_compensation` row operations. See AGENTS.md, "One frozen-topology
rule".

### `0.39.0` — creature exports carry `frozen`, and frozen topology is fixed (Issue #964)

Three breaks: two of **signature** and one of **documented behaviour**.

- **`NeuronExport` and `SynapseExport` gain the public field
  `frozen: Option<bool>`.** Neither struct is `#[non_exhaustive]`, so a struct
  literal that omits the field stops compiling. Absent stays absent on the wire
  and an explicit `false` round trips.
- **`CompactError` gains `FrozenTopology`, and `PruneError` gains `Frozen`,
  `FrozenSynapse` and `FrozenTopology`.** Neither enum is `#[non_exhaustive]`, so
  an exhaustive `match` stops compiling.
- **Frozen structure is now kept.** Compaction used to rewrite a neuron or
  synapse marked `frozen: true` on the struct alone (only `CompactionTags`
  protected it); it now seeds the tags from the marks, skips or narrows each rewrite
  that would break them (unrelated rewrites in the same pass still run) and returns `CompactError::FrozenTopology` if a result still does.
  `prune_neuron` and `prune_synapse` refuse a frozen target, or one touching a
  frozen neuron. Direct `cleanup_creature*` calls and the `graft_*` functions do
  not run the check. `score_verified_prune` is covered in part: its safe
  compactions can return `CompactError::FrozenTopology`, but its speculative
  aggressive trials read only the caller's `frozen_synapses` keys, not the
  struct marks. The standalone narrow JSON modes `simplify`, `tracedConstants`,
  `repairInward`, `cleanupOrphans`, `removeHidden` and `mergeDuplicates` do not
  run it either and keep their existing parity contracts.

Five registered consumers build these structs with literals: NEAT-AI-scorer,
NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck.
NEAT-AI-Backpropagation and NEAT-AI-Discovery do not. The `downstream-consumers`
gate compiles each registered consumer's `Develop` with the candidate core
patched in over its git-tag pin, so it stays green only once each consumer has
moved its literals to `..Default::default()` (phase 2, after the phase-1
`Default` derives below) and added the new error arms, if it matches
exhaustively.

**Migration:** end every literal with `..Default::default()`.

```rust
NeuronExport { id: None, neuron_type: "hidden".into(), uuid: "h".into(), bias: 0.0, squash: None, ..Default::default() }
```

A consumer matching exhaustively on `CompactError` or `PruneError` adds the new
arms.

### Phase-1 note — `Default` derives on `NeuronExport` and `SynapseExport` (Issue #964)

Additive only; no consumer behaviour changes. The `frozen` field (phase 3,
Issue #964) lands after every registered consumer has migrated its struct
literals to `..Default::default()` in its own PR, so the downstream-consumers
gate stays green through the whole flow.

### `0.38.0` — one backprop entry point; `PropagateOutcome::Special` and the WASM propagate ABI removed (NEAT-AI #4240)

Phase 3 of Issue #930 for the backprop loop, and the core step of
NEAT-AI #4240, which deleted NEAT-AI's TypeScript back-propagation path.
Removed:

- **`propagate_topological_loop`** (deprecated since `0.35.0`) and
  **`propagate_topological_loop_checked`**. `propagate_topological_loop_with_roles`
  is the one entry point. Every registered consumer that trains
  (NEAT-AI-Backpropagation, NEAT-AI-Lamarck) already calls it.
- **`PropagateOutcome::Special`**. The loop trains IF / MINIMUM / MAXIMUM /
  MEAN neurons itself (Issue #929), so no outcome is handed back to a caller
  to train.
- **The `propagate_codec` module** and the WASM **`propagate_topological`**
  export: the byte-packed ABI existed only for NEAT-AI's TypeScript trainer.
  `scripts/wasm64_bundle_gate.ts` no longer requires the export.

**Migration:** call `propagate_topological_loop_with_roles(input, roles)` with
one `SynapseType` per synapse (all `SynapseType::Standard` for a creature with
no role-typed synapses) and handle its `PropagateError`. Drop any
`PropagateOutcome::Special` match arm.

### `0.37.0` — the checked backprop loop refuses every fault it still hid (Issue #930)

One break: **`PropagateError` gains variants and becomes `#[non_exhaustive]`**,
and `propagate_topological_loop_checked` refuses more inputs (a documented
behaviour change). Phase 1 (`0.35.4`) gave the checked loop a refusal for the
unknown synapse reference only; the same loop still skipped or zeroed every
other fault. No registered consumer calls the checked loop yet (phase 2 has
not started), so nothing downstream matches on the enum.

- **New `PropagateError` variants**, each naming the neuron and, where there is
  one, the synapse: `NeuronIndexOutOfRange` (a `reverse_topo_order` entry past
  the neuron table, which was skipped), `OutputCountExceedsNeurons` (outputs
  past the table were dropped), `MissingExpected` (seeded as `0.0`),
  `InwardListOutOfRange` (a panic or a phantom unknown synapse),
  `SynapseSourceOutOfRange` (an unnamed panic), `NonFiniteTarget`,
  `NonFiniteValue { neuron, synapse, field }` (a non-finite activation,
  weight or bias, or a weight or bias update that comes out non-finite, which
  contributed nothing) and `NonFiniteUpstreamTarget` (an f32 overflow through a
  small weight, which was dropped). `NonFiniteValue` reuses
  `accumulate::AccumulateField` to say which value.
- The enum is now `#[non_exhaustive]`, so the next fault (Issue #929 handles
  IF / MAXIMUM / MINIMUM in the loop) can be named without another break.
- The deprecated `propagate_topological_loop` is unchanged: it still skips
  every one of these, until phase 3 removes it.
- Each refusal is per call, which is one record; the caller names the record
  beside the error.

**Migration:** a consumer matching on `PropagateError` adds a wildcard arm. A
consumer already on the checked loop may now see an error where it used to get
a silently skipped update; that error is the fault, and the fix belongs in the
input or in core.

### `0.36.0` — speculative pruning reaches IF roles, runs on safe no-ops and keeps exact zeros (Issue #895)

Three breaks of **documented behaviour**, and one additive surface. No
signature changed.

- **`aggressive_prune` removes role-typed edges into an `IF`.** An edge whose
  role is `condition`, `positive` or `negative` into an `IF` neuron is now a
  candidate under the same `|weight| < threshold` rule, provided each role keeps
  at least one inbound edge (the first tiny one in order survives when every
  edge of a role would otherwise go). Previously every typed edge and every
  edge into an `IF` target was pinned. Still pinned: frozen edges, non-finite
  weights, untyped or unrecognised-role edges into an `IF`, and role-typed
  edges into a non-`IF` target.
- **`aggressive_prune` no longer removes exact `±0.0` edges.** They belong to
  the exact pass (Issues #893 and #908), so the speculative pass never
  duplicates it. A pinned zero counts as a kept inbound edge for the
  output-keeps-one-inbound and `IF`-role guards.
- **The aggressive prune runs even when the safe stage changed nothing.**
  `CompactMode::Aggressive`, `compact_creature_variants_until` and the JSON
  `aggressive` / `variants` modes used to return `NoOp` when the safe stage
  recorded no step; they now still prune, and report `NoOp` only when neither
  stage changes anything. This is a deliberate departure from the frozen
  TypeScript `compactCreatureVariants`.
- **Additive: `score_verified_prune`** with `ScoreVerifiedOptions`,
  `CandidateScore`, `ScoreVerifiedReport` and `ScoreVerifiedError`. The caller
  supplies the scorer; core tries the nominated edges as one batch, splits a
  rejected batch at its midpoint, and keeps a removal only when the score
  strictly improves on a baseline taken from the input after one Safe
  compaction (a no-op returns the input unchanged, memetic record included; a
  `Changed` result always drops the memetic record). There is no separate
  scoring budget: a search costs at most `2n - 1` trial scores for `n`
  candidates, and the caller's existing deadline bounds it in time.

**Migration:**

- nothing stops compiling;
- a caller relying on the old `NoOp` from an aggressive run over a creature the
  safe stage left alone, or on exact zeros being pruned by the aggressive
  stage, scores the aggressive variant as before and sees the new result;
- a caller comparing against the TypeScript `compactCreatureVariants` capture
  sees the extra prune on safe no-ops as a new divergence.

### `0.35.4` — the backprop fault-hiding fallbacks are deprecated (Issue #930, phase 1)

No break: the legacy entry points keep their exact behaviour, but every
fault-hiding path now has a checked alternative, and the legacy ones are
`#[deprecated]` with a note naming the replacement. The removal (phase 3)
follows once the registered consumers have migrated to the checked forms.

- **`propagate_topological_loop`** — deprecated in favour of
  `propagate_topological_loop_checked`, which returns
  `Result<(PropagateOutput, PropagateFallbackCounts), PropagateError>` and
  refuses an unknown synapse reference
  (`PropagateError::UnknownSynapseReference { neuron, synapse_ref }`) instead
  of answering it as a zeroed self-loop. The counts report how often each
  numerical fallback (safe-zone collapse, weight² split, equal split, plank
  floor) fired, for the training journal to report per run.
  `PropagateOutput` itself is unchanged and now derives `Default`.
- **`accumulate_weight_batch_4way` / `_8way` and
  `accumulate_bias_batch_4way` / `_8way`** — deprecated in favour of the
  `_checked` forms, which refuse a short slice
  (`AccumulateBatchError::ShortSlice`) and a non-finite input or computed
  value at a lane (`AccumulateBatchError::NonFinite` /
  `NonFiniteComputed`, naming the lane) instead of the empty-`Vec` sentinel
  and the silent zero contribution.
- **`calculate_weight_batch_4way` / `calculate_bias_batch_4way`** —
  deprecated in favour of the `_checked` forms, which refuse a short
  `packed_state` instead of the empty-`Vec` sentinel.
- **`apply_distribute_elastic_error` / `distribute_elastic_error`** —
  deprecated in favour of `apply_distribute_elastic_error_checked` (typed
  refusal naming the short slice) and `apply_distribute_elastic_error_counted`
  (which also reports which secondary sharing rule answered).
- **`apply_fused_error_distribution`** — deprecated in favour of
  `apply_fused_error_distribution_checked` / `_counted`.

**Migration:** a consumer that wants the faults named switches to the
`_checked` entry points (a `match` on the new error types, or a `?` into its
own error). The legacy forms are unchanged until phase 3 removes them.

### `0.35.0` — the sum-of-squares kernels are removed (Issue #833)

One break: **removal of the public sum-of-squares SIMD and scalar kernels**,
which implemented only the retired `HYPOT` / `HYPOTv2` squashes removed in the
same release (Issue #832, below) and had no caller left. Both removals shipped
together in `0.35.0` (squash of #941, which was stacked on #940).

- Deleted: `weighted_sum_of_squares_simd`,
  `weighted_sum_of_squares_simd_unchecked`, `weighted_sum_of_squares_v2_simd`
  and `weighted_sum_of_squares_v2_simd_unchecked` in `simd.rs` (wasm) and
  `simd_native.rs` (native, including the `_fma` and `_neon` forms); the
  reference kernels `weighted_sum_of_squares`, `weighted_sum_of_squares_v2`
  and the tail helpers `tail_sum_of_squares`, `tail_sum_of_squares_v2` in
  `simd/scalar.rs`; the `gather4_products` scaffold helper, whose only callers
  were the two wasm squares kernels.
- The `simd` module doc, the "Unsafe & SIMD invariants" section of `AGENTS.md`
  (kernel lists and the chunk-walk Mermaid diagram) and the benchmark example
  now describe the two remaining single-record kernels.

**Migration:** a consumer calling any of these kernels stops compiling. They
had no consumer outside this repository (a `gh` code search over every
registered downstream found no use), which is what the `downstream-consumers`
gate proves.

### `0.35.0` — the `Hypotenuse` and `HypotenuseV2` variants are removed (Issue #832)

One break: **removal of the two deprecated `SquashType` variants**, the last
phase of their removal under #817 (deprecation `0.28.0` #829, name rejection
`0.31.0` #830, load rejection `0.33.0` #831).

- `SquashType::Hypotenuse` (35) and `SquashType::HypotenuseV2` (36) no longer
  exist. Every `match` arm, `From<u8>` arm, name mapping (`squash_name_from`,
  `squash_name`), derivative/error/profile row, forward-pass arm (including the
  4-way `process_hypotenuse_*` helpers) and pruning rule that named them is
  deleted. Codes 35 and 36 are retired and never reused; `SquashType::from`
  maps them to `Identity` as it maps every unassigned code, but a compiled
  network declaring either is rejected at load before that mapping runs
  (#831), and `squash_name_for` in the packed validator reads them back as
  `UNKNOWN_SQUASH`.
- `SquashType::is_aggregate` now names **four** aggregates: `Minimum`,
  `Maximum`, `If`, `Mean`. Dispatch, hint semantics and the pruning rules that
  read the set follow it.
- `prune_cleanup`'s `merge_rule` answers `MergeRule::Never` for `MEAN` only;
  the `HYPOT` / `HYPOTv2` exceptions are gone, as are the
  `zero_edge_rewrite` (`HYPOTv2 → ABSOLUTE`) and the `HYPOT` magnitude-fold
  special case in `prune_neuron`, and the `HYPOT → ABSOLUTE` rules in
  `prune_rewrite`'s single-edge conversion table.
- The public sum-of-squares kernels in `simd.rs`, `simd_native.rs` and
  `simd/scalar.rs` are removed in the same release (Issue #833, above).

**Migration:** a consumer that names either variant stops compiling — remove
the arms or classify through `SquashType::is_aggregate()`. Stored creatures and
compiled networks were already refused by #830 / #831, so no data change rides
with this release.

### `0.34.0` — compaction never manufactures an exact signed-zero synapse (Issue #908)

The zero-weight reconnect and every computed path that could create an exact
signed-zero synapse are gone; several public surfaces are removed or changed
behaviour.

- **`CompactError`** loses the `ReconnectDrawsExhausted` variant (and its
  `Display` / `source` arms). Callers matching on the enum exhaustively must
  drop the arm.
- **`remove_neuron`** (`compact_unity_constant.rs`) drops the reconnect-draw
  closure parameter. A stranded hidden target converts to a constant at the
  exact `f32` value the runtime already read (`zero_inward_activation`), moved
  into the constants section; an output target keeps no new edge. The `draw`
  parameters on the TypeScript ABI (`TraceDependentPass.reconnect_draws`, JSON
  `reconnectDraws`) stay accepted but are never consumed, so frozen callers
  keep working unchanged.
- **Computed-zero refusals.** Every site that derives a new weight —
  `merge_redundant_constants`, the parallel-bridge merge, the identity-chain
  fold, the complement bypass, `merge_weights` splices and `can_repoint_onto`
  — refuses a result that cancels or rounds to exactly zero, so no compaction
  mode returns a creature carrying a zero edge the input did not carry.
- **Cleanup support constants.** `restore_if_role` and `feed_with_zero_weight`
  write a unit-weight edge from a zero-valued support constant (`1.0 · 0.0`)
  instead of a zero-weight edge from a bias-1 constant; `normalise_constants`
  never rescales a bias-0 constant. Recurrent tick-late reads keep their
  semantics.

**Migration:**

- a caller matching `CompactError` drops the `ReconnectDrawsExhausted` arm
  (none of the registered consumers does);
- a caller passing reconnect draws to `remove_neuron` drops the argument;
  the ABI still accepts the draws and ignores them.

### `0.33.0` — compiled networks declaring squash codes 35 and 36 are rejected on load (Issue #831)

One break: **new load-time rejection**, a documented runtime behaviour change.

- **`NetworkError::RetiredSquashCode { neuron, code }`** — a new variant of the
  public `NetworkError` enum. `CompiledNetwork::new` and
  `CompiledNetwork::from_parts` refuse a neuron whose `squash_type` byte is 35
  or 36 — the retired `HYPOT` / `HYPOTv2` codes — instead of silently computing
  the `IDENTITY` fallback that `SquashType::from` maps an unknown code to. The
  error names the offending neuron and code. Codes 34 (`IF`) and 37 (`MEAN`)
  still load unchanged; codes 38 and above keep today's `IDENTITY` fallback.
- `From<u8> for SquashType` is unchanged: 35 and 36 still decode to the
  deprecated variants for callers that use the type directly.

**Migration:** a consumer that stored compiled networks using squash codes 35
or 36 can no longer load them; re-save from a creature that no longer names the
removed squashes (their names have been rejected since `0.31.0`, Issue #830).

### `0.32.0` — `compact_creature` iterates to a fixed point and reports `passes` (Issue #894)

Two breaks: a **documented runtime behaviour** change and a new public field.

- **Fixed point.** `compact_creature` (and `compact_creature_with_tags_until`,
  `compact_creature_with_mcmc_until`, `compact_creature_variants_until` and the
  JSON/WASM `compact_creature` export) used to run the safe sequence once. It now
  repeats it — and `PostPrune`'s cleanup stage — until a pass records no content
  change, and `Aggressive` revisits the safe sequence after its prune. A creature
  with a simplification exposed late in a pass (a constant `IF` condition created
  by cleanup, a relay chain) now comes back smaller, with more `steps`, in one
  call. A second call on that result is a `NoOp`, with one exception: when a
  later pass was rejected by the exactness probe (below) and the accepted
  passes had removed every role-typed `IF` and discontinuous neuron, the result
  no longer arms the probe, so a further call applies the rewrite the first
  call rejected — as it would for any creature without those structures.
- **`CompactReport::passes: usize`** (JSON `"passes"`) counts the passes run: `1`
  when the first pass changes nothing; a pass the Issue #814 exactness probe
  rejects ends the loop and is counted too, so a rejected first pass is a `NoOp`
  with `passes == 1` and a rejected later pass leaves a `Changed` result.
- **The exactness probe judges each pass.** Where the input carries a role-typed
  `IF` or a discontinuous squash, a pass whose probe outputs move is discarded
  and the last accepted pass's result is kept with its steps, so an exact
  earlier pass survives a later rejected one. The `Aggressive` continuation is
  probed against its post-prune entry state, armed when either the call's
  input or that state carries such a structure — so it never re-applies a
  rewrite the safe stage rejected after removing the structure that armed the
  probe. `PostPrune` does not probe.
- **`CleanupError::NotStable`** (as `CompactError::Cleanup`) is a new failure of
  these entry points, reached only by a rewrite cycle: each loop's pass cap is
  `8 + 4 · (neurons + synapses)` of the creature entering it, so steady progress
  never reaches it.
- **MCMC draws are unchanged in count:** only the first pass of a call receives
  the caller's `McmcAcceptance`, so a call still makes one proposal round and a
  rejected worsening rescale is not re-drawn by a later pass.

**Migration:**

- a caller building a `CompactReport` struct literal adds `passes` (none of the
  registered consumers does — NEAT-AI-scorer only receives one);
- a caller that called `compact_creature` repeatedly to reach a fixed point can
  call it once;
- a caller comparing against the single-pass TypeScript `buildSafeCompact`
  capture sees the extra folds as new divergences.

### `0.31.0` — core rejects the squash names `HYPOT` and `HYPOTv2` (Issue #830)

No public item's signature changed: this is a **documented runtime behaviour**
break, the kind [What counts as breaking](#what-counts-as-breaking) lists last.

`parse_squash_name` now answers `CreatureError::UnknownSquash` for `"HYPOT"` and
`"HYPOTv2"`, so a creature naming either is refused on load:

- `compile_creature`, `validate_creature_topology`, `prune_neuron`,
  `prune_synapse` and `cleanup_creature` return the error;
- every compaction pass (`simplify_large_weights`, `remove_neuron`, zero-weight
  pruning and the rest) treats either name exactly like an unknown squash;
- `creature_validate` reads either as "not `IF`", as it does any unknown name;
- `squash_code_for` (and so `encode_packed_request`) now packs either name as
  `SQUASH_UNKNOWN` (255) instead of 35 / 36; validation reads that, like the old
  codes, as "not `IF`", so its answers do not change.

**Decision** — core rejects on load and does **not** migrate. The migration for a
stored creature is NEAT-AI's `upgradeTwo` (`src/upgrade/UpgradeTwo.ts`), which
rewrites a 1.x creature into `SQUARE` + `SQRT` + `IDENTITY` neurons; core has no
exact single-neuron stand-in for a `HYPOT` over two or more edges, so a rewrite
here would silently change the function. The registered consumers that fed either
name were migrated first (phase 2): NEAT-AI-scorer#692, NEAT-AI-Backpropagation#219
and NEAT-AI-Ockham#300.

**Migration:**

- run a stored creature through NEAT-AI's `upgradeTwo` before handing it to core;
- stop naming either squash in fixtures;
- the `SquashType::Hypotenuse` / `HypotenuseV2` variants (codes 35 and 36) remain,
  deprecated, until Issue #832 removes them, and a compiled `.bin` network
  carrying either code still loads until Issue #831. Until #832,
  `squash_name_from` still names them, so it is no longer a 1:1 inverse of
  `parse_squash_name` for those two.

### `0.30.0` — `compact_creature` folds exact observation-fed IDENTITY relays (Issue #864)

No public item changed: this is a **documented runtime behaviour** bump, the
kind [What counts as breaking](#what-counts-as-breaking) lists last.

`fold_identity_chain` (and so `compact_creature`'s Safe step 2) used to skip a
hidden IDENTITY relay fed straight by an observation input, because an input is
not a listed neuron. It now folds one when the inbound weight is exactly ±1,
no synapse already runs from that input to the consumer, every existing guard
holds, and either the relay bias is -0 (any consumer) or the relay bias is +0,
the relay's edge is the consumer's only inbound synapse and the consumer's bias
is not -0 in `f32`. The fold is also refused when cleanup's source-index sort
would move the merged term past another of the consumer's terms.
Outputs are bit-identical for every finite observation; NaN and infinite
observations are outside the contract.

**Migration** — none compiles differently. What moves is the content of a
result a caller already handles:

- a creature with such a relay now comes back with one neuron and one synapse
  fewer;
- the merged edge sits in the outgoing edge's slot rather than at the end, and
  the consumer bias is unchanged (a listed-source fold is unchanged);
- a caller comparing against the TypeScript `buildSafeCompact` capture sees
  this as a new divergence.

### `0.29.0` — no public-API or behaviour change (#896)

Recorded so the log has no gap. `v0.29.0` was tagged at the milestone rollup
PR #896 (milestone #817, `HYPOT` removal), whose diff against `v0.28.0` touches
only the version in `Cargo.toml`, `Cargo.lock` and `wasm-bench/Cargo.lock`. No
migration is required.

### `0.28.0` — `HYPOT` and `HYPOTv2` are deprecated (Issue #829)

`v0.28.0` was tagged at PR #884, phase 1 of the three-phase flow:
`SquashType::Hypotenuse` and `SquashType::HypotenuseV2` carry `#[deprecated]`.
Behaviour is unchanged: both names and both numeric codes (35, 36) still load
and run. The same range also added the signature-merge pass
`merge_shared_signature_neurons` (milestone #811, PR #888), which is additive
and not called by `compact_creature`.

Migration: stop naming either variant, and use `SquashType::is_aggregate()`
where the code asks "is this an aggregate". A consumer that builds with
`deny(deprecated)` or `-D warnings` sees the deprecation as an error until it
does.

Recorded so the log has no gap; that PR's own description expected a patch
bump.

### `0.27.0` — the constant cap merges onto a `MEAN` (Issue #810)

No public item changed: this is a **documented runtime behaviour** bump, the
kind [What counts as breaking](#what-counts-as-breaking) lists last.

`cleanup_creature` (and every caller that runs it: `prune_neuron`,
`prune_synapse`, and `compact_creature`'s cleanup step) used to keep two bias-1
constants apart whenever merging them would put a second edge on a `MEAN`
target, and named the one over budget on `CleanupOutcome::surplus_constants`.
The cap now merges there: the two edges' weights are summed, and every inward
weight of that `MEAN` is multiplied by `(n - 1) / n`, `n` being its inward edge
count before the merge. The output is unchanged in real arithmetic; in `f32` it
can move by a few ulps.

**Migration** — none compiles differently. What moves is the content of a
result a caller already handles:

- a creature with more than three bias-1 constants feeding a shared `MEAN` now
  comes back with three, so the surplus constant appears on
  `CleanupOutcome::merged_constants` instead of `surplus_constants`, and the
  absorbed edge appears on `removed_synapses` under the host constant's key;
- the weights of **every** edge into that `MEAN` change — including edges from
  inputs, hidden neurons and a constant kept at its own bias under Issue #819 —
  so a caller that compares weights before and after cleanup sees them all
  scaled;
- `HYPOT` / `HYPOTv2` collisions are unaffected and still fill
  `surplus_constants`.

### `0.26.0` — `compact_creature` folds IDENTITY chains and removes backward synapses (Issue #779)

Two breaking counts, both consequences of the same port:

1. **New public enum variants.** `CompactRule` gains `IdentityChainFold` (wire
   name `identityChainFold`) and `BackwardSynapseRemoval` (wire name
   `backwardSynapseRemoval`). The enum is not `#[non_exhaustive]`, so a consumer
   that matches on `CompactRule` exhaustively stops compiling until it names the
   new arms. No repository in `scripts/downstream-consumers.txt` calls
   `compact_creature` yet.
2. **Documented runtime behaviour.** `CompactMode::Safe` now runs the last two
   `buildSafeCompact` steps.
   - `fold_identity_chain` (step 2) runs after the COMPLEMENT bypass and before
     `collapse_constant_if`. It folds at most one hidden IDENTITY relay per call:
     one untyped inbound and one untyped outbound synapse, a listed IDENTITY
     source (an observation input is not listed) and a non-aggregate consumer.
     The two synapses become one untyped synapse of weight `w_in·w_out`, and
     `w_out·b` is added to the consumer's bias. It is skipped when an untyped
     from-to synapse already exists, on a self loop, and when the combined weight
     or consumer bias is not finite (TypeScript throws; core leaves the creature
     unchanged). It is stricter than TypeScript in two ways: source, relay and
     consumer must be listed in that order (Issue #815), and a relay or consumer
     that reaches an `IF` condition is skipped, since an `f32` ulp difference can
     flip the selector at zero (Issue #814); the same holds for a relay or
     consumer that is, or reaches, a neuron with a discontinuous squash (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`).
   - `remove_backward_synapses` (step 7) runs after `merge_parallel_bridges` and
     before `simplify_large_weights`, and only when `feedback_loop` is `false`,
     which declares stateless activation where a backward edge reads 0. A synapse
     whose source is listed strictly after its target is dropped; a self loop is
     kept and an input is never backward. It is stricter than TypeScript in
     three ways: a backward edge into an aggregate target (MAXIMUM, MINIMUM,
     MEAN, HYPOT, HYPOTv2, IF or an unparsable squash) is kept, a non-finite
     weight is kept, and the last inbound synapse of an output is kept.

   The memetic record is dropped when either step changes the creature, as for
   the other steps. A caller that reads the structure, or counts `steps` and
   synapses, sees a different creature.

**Migration** — name the new rules where you match on them:

```rust
let label = match step.rule {
    CompactRule::IdentityChainFold => "identityChainFold",
    CompactRule::BackwardSynapseRemoval => "backwardSynapseRemoval",
    // ...the existing arms, unchanged...
};
```

A caller that only reads `report.creature` or `report.outcome` needs no change.

The same release also adds a trace-dependent mode and a deadline, which are
breaking for the same reason (new variants on enums that are not
`#[non_exhaustive]`, and a new field on a struct):

- `CompactMode::TraceDependent(TraceDependentPass)` (provenance mode
  `"traceDependent"`, JSON mode `"traceDependent"` with a `traceDependent`
  block), `CompactRule::UnusedNeuronRemoval` (wire name `unusedNeuronRemoval`),
  and `CompactReport::unity_constant`, which names the unity constant a
  removal added so the caller can write its slot tag back.
- `compact_creature_until(creature, &options, expired)`, and the
  `CompactError` variants `UnusedChoice`, `NeuronRemoval`,
  `ReconnectDrawsExhausted` and `DeadlineExceeded`. The JSON ABI maps them to
  `UNUSED_CHOICE_REFUSED`, `NEURON_REMOVAL_REFUSED`,
  `RECONNECT_DRAWS_EXHAUSTED` and `DEADLINE_EXCEEDED`. The JSON ABI carries no
  deadline, so the last of those cannot be reached over the wire.

A consumer that builds a `CompactReport` literal adds `unity_constant: None`,
and an exhaustive `match` on `CompactMode` or `CompactError` names the new arms.

### `0.25.0` — `compact_creature` merges redundant constants (Issue #779)

Two breaking counts, both consequences of the same port:

1. **New public enum variant.** `CompactRule` gains `ConstantMerge` (wire name
   `constantMerge`). The enum is not `#[non_exhaustive]`, so a consumer that
   matches on `CompactRule` exhaustively stops compiling until it names the new
   arm. No repository in `scripts/downstream-consumers.txt` calls
   `compact_creature` yet.
2. **Documented runtime behaviour.** `CompactMode::Safe` now runs TypeScript
   `mergeRedundantConstants` (step 5 of `buildSafeCompact`) after
   `fold_constants` and before `merge_parallel_bridges`, as
   `merge_redundant_constants`. A constant the fold cannot absorb, because it
   feeds an aggregate consumer such as `IF`, `MAXIMUM`, `MINIMUM` or `HYPOT`, is
   re-pointed at one of up to three canonical bias-`1` constants
   (`constant-0`..`constant-2`), its bias moved onto the weight (`b · w` becomes
   `1 · (w · b)`). An `IF`'s inbound edges are summed per role, an untyped edge
   counting as positive. An additive consumer's edges are summed per role; any
   other aggregate keeps one edge per synapse. A consumer takes at most three
   canonical slots and surplus constants are kept. An existing canonical
   constant is reused only when it is a `constant` with bias exactly `1`; a slot
   held by any other neuron counts as taken. A non-finite product is left
   alone, and a merged-away constant with no outbound edges is removed. The
   memetic record is dropped when the creature changes, and outputs are
   unchanged to `f32` rounding. The contribution guard below keeps the branch of
   the one consumer it judges, and the `IF` exactness probe (Issue #814), which
   runs after each safe pass, discards a pass that moves a role-typed `IF`
   creature's output further downstream. Called on its own,
   `merge_redundant_constants` is exact to that one hop only.

   **Deliberate deviation from TypeScript.** A `MEAN` consumer, and an
   unparsable squash, keep one edge per synapse. TypeScript's aggregate list
   does not include `MEAN`, and summing two edges into a `MEAN` would change its
   average. A caller that reads the structure, or counts `steps` and synapses,
   sees a different creature.

   **Second deviation: a contribution guard.** TypeScript merges every group
   unconditionally, and discards a result that moves a role-typed `IF`
   creature's output through `verifyExactBehaviour`, which `compact_creature`
   ports as the #814 probe and runs after each safe pass. Here a group is merged
   only when the value the forward pass forms at its consumer survives the
   merge. That value is read in `f32` from the consumer's
   constant-sourced terms and its own bias, including terms from existing
   canonical constants. For an `IF` it is three values: the condition, and each
   arm plus the `IF`'s bias. For any other non-aggregate consumer it is one
   value: the sum starts at its bias and adds every role group's terms in
   compiled order, as the forward pass does, since `(bias + a) + b` is not
   `(a + b) + bias` in `f32`. A consumer with four or more inbound synapses is
   summed by a vector kernel whose order differs by target, so a merge there is
   accepted only when the sign is the same under every `f32` summation order, and
   an exact cancellation, or a sum near it, is refused. Every value must be finite
   before and after. The condition must select the same branch (`> 0` for the
   positive arm, otherwise the negative one), and each arm or additive sum must
   keep its zero-ness and sign, because it may feed an `IF` condition one hop
   downstream. An aggregate consumer reads each edge on its own, so the group's
   own term is judged the same way. A one-ulp difference that keeps the branch or
   the sign is allowed. Otherwise the constants are left in place, because a
   merged term that reads non-zero (two terms summing to exactly `0` in `f32`
   but to `5.55e-17` in `f64`, or a sum that cancels the consumer's bias exactly
   but is one ulp off after the merge) would flip the branch on every record
   that takes it. The guard judges one consumer, so an `IF` two or more hops
   downstream is left to the probe. A term from a record-dependent source is not
   part of the value, so the guard cannot see an `f32` reordering against it;
   that residual is the sign boundary the forward pass itself has. The same
   caller caveat applies: the structure, and the `steps` and synapse counts, can
   differ from TypeScript.

**Migration** — name the new rule where you match on it:

```rust
let label = match step.rule {
    CompactRule::ConstantMerge => "constantMerge",
    // ...the existing arms, unchanged...
};
```

A caller that only reads `report.creature` or `report.outcome` needs no change.

### `0.24.0` — `compact_creature` collapses constant-condition `IF` neurons (Issue #779)

Two breaking counts, both consequences of the same port:

1. **New public enum variant.** `CompactRule` gains `ConstantIfCollapse` (wire
   name `constantIfCollapse`). The enum is not `#[non_exhaustive]`, so a
   consumer that matches on `CompactRule` exhaustively stops compiling until it
   names the new arm. No repository in `scripts/downstream-consumers.txt` calls
   `compact_creature` yet.
2. **Documented runtime behaviour.** `CompactMode::Safe` now rewrites an `IF`
   whose every condition input is constant into an `IDENTITY` neuron fed by the
   taken branch, matching TypeScript `collapseConstantIf`. The condition edges
   and the untaken branch's edges are removed, and the memetic record is dropped
   as it is for every other rewrite. Outputs are unchanged, since the collapsed
   neuron computes the same value as the `IF` did. An `IF` whose selector
   differs in sign between `f64` and the forward pass's `f32` (the sources'
   compiled activations) is left in place, as is an `IF` whose condition is
   reached through a back edge (a source listed at or after it) and a creature
   that does not compile. A caller that reads the
   structure, or counts `steps` and synapses, sees a different creature.

**Migration** — name the new rule where you match on it:

```rust
let label = match step.rule {
    CompactRule::ComplementBypass => "complementBypass",
    CompactRule::ConstantIfCollapse => "constantIfCollapse",
    // ...the existing arms, unchanged...
};
```

A caller that only reads `report.creature` or `report.outcome` needs no change.

### `0.23.0` — neat-core declares `rust-version = "1.99"` (Issue #749)

Raises neat-core's declared MSRV floor to Rust `1.99`, matching the family
floor already enforced informally via `scripts/runlib.sh`'s
`_RUNLIB_FAMILY_MIN_RUST_DEFAULT`. It is a breaking change because any
consumer building this crate on an older toolchain now fails to compile where
it previously may have succeeded.

All six registered downstream consumers — NEAT-AI-scorer,
NEAT-AI-Backpropagation, NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Lamarck — already pin `channel = "1.99.0"` as of Issue #748's consumer
migration, so no further consumer migration is needed before this merges.

### `0.22.0` — pruning splices out `IDENTITY` pass-throughs (Issue #688)

Two breaking counts, both consequences of the same optimisation:

1. **Documented runtime behaviour.** `prune_neuron` and `prune_synapse` now ask
   cleanup to splice, so a `forwardOnly` creature that came back carrying a
   hidden `IDENTITY` neuron — the shape the `IF` rewrite and the single-edge
   aggregate conversion both leave behind — now comes back without it. Its
   sources are wired straight into its targets at `w_in · w_out`, and its bias
   is folded into each summing target as `w_out · bias` (at an `IF`, ridden into
   the same role on a bias-`1` support constant, because an `IF` adds its bias
   to whichever branch runs). A caller that reads the result by neuron UUID, or
   reconciles a prune by counting neurons, sees a different creature.
2. **Four public structs gain a field.** None is `#[non_exhaustive]`, so a
   consumer that builds `CleanupOptions`, `CleanupOutcome`, `PruneResult` or
   `PruneResponse` with a struct literal, or destructures one exhaustively,
   stops compiling until it names the new field. Every repository in
   `scripts/downstream-consumers.txt` was checked and none does.

**Every splice computes the same number on every record** — that is what makes
it legal at all — so the scored network does not move and `TransformClass` is
unchanged. The splice is **off** in `cleanup_creature`'s parity default, so the
`prune_fixtures` captures and every caller grading against them are byte for
byte what they were, and it is off in a recurrent creature whatever the caller
asks: a back edge is read one tick late, and the rewire would remove that delay.

**Migration** — name the new field where you construct the options:

```rust
let options = CleanupOptions {
    if_repair: IfRepair::Rewrite,
    splice_identity: true,
};
```

A caller that only *reads* a `PruneResult` or a `PruneResponse` needs no change:
the new `splicedNeurons` key is omitted when empty, like every other report
list.

### `0.21.0` — no public-API or behaviour change (#698)

Recorded so the log has no gap. The `Scan 20260911` milestone collected
behaviour-preserving internal work — chiefly the `loss.rs` packed batch-scan
parameter clump collapsed into an internal config type (Issue #671), whose PR
states the `#[cfg_attr(wasm_bindgen)]` signatures are unchanged — and took a
minor bump without a break to record. No migration is required.

### `0.20.0` — no public-API or behaviour change (Issue #680)

Recorded so the log has no gap. `scripts/runlib.sh` became the canonical
build-install-clean helper every NEAT-AI Rust sibling copies; nothing under
`neat-core/src` changed and the crate's surface is identical to `0.19.1`. No
migration is required.

### `0.19.0` — `CreatureError::UnknownTargetUuid` (Issue #682)

Two breaking counts, both on `compile_creature`'s destination handling:

1. **`CreatureError` gains a variant.** The enum is not `#[non_exhaustive]`, so a
   downstream exhaustive `match` on it stops compiling until it handles
   `UnknownTargetUuid(String)`.
2. **Documented runtime behaviour.** A creature carrying a synapse whose
   `toUUID` names no neuron in `neurons` used to **compile**; it is now refused.

`compile_creature` resolved a synapse's source through the UUID map and refused
an unresolvable one with `CreatureError::UnknownSourceUuid`, while its
destination had no check at all: synapses are grouped by `toUUID` and read back
per listed neuron, so a destination the creature does not carry was never looked
up. The edge was **silently dropped** — `Ok`, with a compiled network one synapse
smaller than the creature declared, in the one function that turns a creature
into the network the fleet scores. The check now runs over the whole synapse
list before the neuron walk, so the variant names the first offending row in
declaration order, and it is what speaks when both endpoints of a row dangle.

Three shapes of edge are covered: a typo, a transposed `fromUUID`/`toUUID` pair,
and an edge pointing at an **input** neuron — `input-N` resolves as a *source*
but is never a listed neuron, so it can never be a destination. Nothing on the
JSON wire changed, and a creature whose every `toUUID` names a listed neuron —
every creature this crate and NEAT-AI emit — compiles byte-identically to
`0.18.x`.

**Migration** — add an arm (or a `_ =>` catch-all) for the new variant, and stop
sending an edge you expected to be ignored:

```rust
match err {
    // … existing arms …
    CreatureError::UnknownTargetUuid(uuid) => {
        eprintln!("synapse targets {uuid}, which is not a listed neuron");
    }
}
```

A creature that earns the new error was never compiled the way it read: the edge
was already absent from the scored network, so the refusal names a defect that
was previously silent rather than removing a working capability.

### `0.18.0` — a target left with no inward edge takes the bias fold (Ockham #196)

No public item changed: this is a **documented behaviour** bump, the kind
[What counts as breaking](#what-counts-as-breaking) lists last. A caller that
reads `PruneResult` gets different — better — answers for one shape of request,
so it is signalled rather than slipped out on a patch.

`prune_neuron` and `prune_synapse` used to refuse a bias fold to **every**
aggregate target (`MINIMUM`, `MAXIMUM`, `MEAN`, `HYPOT`, `HYPOTv2`, `IF`),
naming it on `PruneResult::uncompensated` with
`UncompensatedReason::AggregateTarget`. That is right only while the target
still has terms to aggregate. Once the cut leaves it with **no inward edge**,
the forward pass reads it from its bias alone, so the fold is the closest
creature there is and is now applied:

| Squash | one inward term | no inward term | the fold |
|---|---|---|---|
| `MINIMUM` / `MAXIMUM` / `MEAN` | `W·a + bias` | `bias` | `bias += W·μ` |
| `HYPOT` | `\|W·a\| + bias` | `bias` | `bias += \|W·μ\|` |
| `HYPOTv2` | `\|bias + W·a\|` | `0`, bias never read | `bias += W·μ`, **squash rewritten to `ABSOLUTE`** |

`IF` is excluded whatever it is left with — what it lost is a role, and
`IfRepair` owns that repair.

**Migration** — none compiles differently. What moves is the content of a
result a caller already handles:

- such a target now appears on `PruneResult::bias_folds` instead of
  `PruneResult::uncompensated`, so a caller counting uncompensated targets to
  decide whether to accept a candidate sees fewer of them;
- `PruneResult::transform` can now be `Exact` for a removal that used to be
  `Approximate`, where the source's value was fixed by the creature;
- a `HYPOTv2` target left bare comes back declaring `ABSOLUTE`, and the rewrite
  is named on `PruneResult::converted_neurons` (`convertedNeurons` on the
  wire), exactly as the single-edge conversion is — so a caller reading the
  report sees every squash that moved. The two forms share the
  `[0, f32::MAX]` activation range, so nothing the original could produce is
  clamped away by the replacement;
- where such a target is left bare and **no** statistics were supplied, the
  `PruneResult::uncompensated` entry now carries
  `UncompensatedReason::NoStatistics` where it carried
  `UncompensatedReason::AggregateTarget`. The target is still reported; only
  the reason changed, because what is missing is now the number rather than the
  permission. This reaches the JSON and WASM surface as `"NO_STATISTICS"` in
  place of `"AGGREGATE_TARGET"`, so a consumer that switches on the reason code
  needs the new arm.

`IF` is unaffected on every point above: it is excluded whatever it is left
with, and still reports `AggregateTarget` per role.

### `0.17.0` — `prune_neuron` rewrites an `IF` short a role (Ockham #198)

No public item moved: this is a **documented runtime behaviour** change callers
rely on.

`prune_neuron` ran cleanup under the TypeScript-parity `IfRepair::Downgrade`
policy, so an `IF` the removal left short of a role came back as the `IDENTITY`
sum of everything still reaching it — cleanup's one inexact rewrite — and was
named on `PruneResult::downgraded_if_neurons`. It now asks for
`IfRepair::Rewrite`, the exact repair `prune_synapse` has used since Issue #591:
the `IF` is flattened onto the arm a statically decided condition always takes,
or given back the emptied arm on a zero-weight support edge.

Two consequences reach a caller:

- **the creature is different.** For the shape `prune_fixtures`'s
  `IF_REPAIR_COALESCES_ROLES` captures, the old answer summed both arms into one
  untyped row; the new answer keeps the arm the forward pass would have read and
  drops the other. A caller grading `prune_neuron` byte-for-byte against that
  capture must re-grade on the numbers, or drive `cleanup_creature` — whose
  default policy is **unchanged** — to reproduce it.
- **`downgraded_if_neurons` is now always empty**, on both entry points and on
  the JSON/WASM `downgradedIfNeurons` key. `staticIfNeurons` and
  `restoredIfRoles` carry what happened instead. That key is serialised with
  `skip_serializing_if = "Vec::is_empty"`, so in practice it is **no longer
  emitted at all**: a consumer that requires it to be present will not find it,
  and must treat its absence as normal. The field itself stays, so the shape
  stays parseable and a future policy change that reinstated the downgrade would
  cross the wire rather than be dropped in silence.

`PruneResult::transform` also reaches `Exact` in one shape it could not before:
an `IF` whose condition **the creature itself decided the same way before and
after the cut** never read the term the removal took away, so the shortfall it is
still named for costs nothing. Both entry points ask the same predicate, so a
neuron removal and the synapse removal that takes the same term away agree.

**Migration** — nothing to compile. A caller that asserted on
`downgradedIfNeurons` should read `staticIfNeurons` / `restoredIfRoles`; a caller
that compared a neuron prune to the `IF_REPAIR_COALESCES_ROLES` capture should
compare activations, or call `cleanup_creature` for the parity form.

### `0.16.0` — the pruning report gains fields, and a single-edge aggregate is rewritten (Ockham #197)

Two breaking shapes, both in the pruning surface:

1. **Public structs gain public fields.** `PruneResult` gains
   `converted_neurons: Vec<SquashConversion>` and `UncompensatedTarget` gains
   `dropped_mean: Option<f64>`; on the wire, `PruneResponse` gains
   `converted_neurons` (`convertedNeurons`) and `UncompensatedJson` gains
   `dropped_mean` (`droppedMean`). None of the four is `#[non_exhaustive]`, so a
   downstream struct literal or exhaustive destructure of any of them stops
   compiling — `prune_json::PruneResponse::from_result` destructures
   `PruneResult` for exactly that reason and is updated here.
2. **Documented runtime behaviour moved.** `prune_neuron` and `prune_synapse`
   used to return a target's squash exactly as the caller wrote it. A non-`IF`
   aggregate the cut leaves with a **single** inward edge is now rewritten to the
   point-wise squash that computes the same number — `MINIMUM`/`MAXIMUM`/`MEAN`
   to `IDENTITY`, `HYPOTv2` (and `HYPOT` at bias `0`) to `ABSOLUTE`, bias
   unchanged — because reducing one term is that term. The rewrite is reported
   rather than silent, and `transform` is unmoved by it. `neat-core/src/prune_rewrite.rs`
   owns the rule, names the two boundaries where the equality stops, and keeps
   its hands off `IF` (`IfRepair` owns a lost role).

Additive on the JSON wire: both new keys are `skip_serializing_if`, so a payload
with neither is byte-identical to the one `0.15.x` wrote, and a reader that
ignores unknown keys is unaffected.

**Migration** — read the new fields, or ignore them:

```rust
// A struct literal or exhaustive destructure needs the new fields.
let PruneResult { converted_neurons, .. } = result;
for conversion in &converted_neurons {
    println!("{} rewritten from {} to {}", conversion.uuid, conversion.from, conversion.to);
}
// An aggregate the cut left bare of all but one edge now reports a magnitude.
for target in &result.uncompensated {
    if let Some(dropped) = target.dropped_mean {
        println!("{} lost a term worth {dropped}", target.target_uuid);
    }
}
```

A consumer that only reads `PruneResult` field by field — which is every
registered consumer today — needs no change.

### `0.15.0` — `NetworkError::InvalidInputCount` (Issue #601)

`NetworkError` gains a variant. The enum is not `#[non_exhaustive]`, so a
downstream exhaustive `match` on it stops compiling until it handles
`InvalidInputCount { num_inputs: usize, num_neurons: usize }`.

`CompiledNetwork::new` read `num_neurons` and `num_inputs` from the 8-byte
header and computed `num_neurons - num_inputs` without comparing them. That is a
`usize` subtraction, so a buffer declaring more inputs than nodes — minimally
`num_neurons = 0`, `num_inputs = 1` — wrapped to a value near `usize::MAX` under
the release profile's Cargo-default `overflow-checks = false`, and the following
`Vec::with_capacity` aborted the whole WASM module. The header is now validated
before anything is allocated from it, and the new variant is what such a buffer
returns. A buffer whose `num_inputs <= num_neurons` — every buffer this crate
emits — is unaffected.

**Migration** — add an arm (or a `_ =>` catch-all) for the new variant:

```rust
match err {
    // … existing arms …
    NetworkError::InvalidInputCount {
        num_inputs,
        num_neurons,
    } => {
        eprintln!("header declares {num_inputs} inputs but only {num_neurons} nodes");
    }
}
```

### `0.14.0` — the declared observation width carries a ceiling (Issue #622)

`validate_creature_width` refuses a declared `input` above `MAX_NODE_COUNT`, so
`parse_creature_json`, `compile_creature`, `creature_to_json`,
`creature_to_json_pretty`, `validate_creature_topology` and
`cleanup_creature_with` reject creature JSON they previously accepted, with
`CreatureError::TooManyNodes`.

The declared width has no backing data, and those entry points each built one
owned UUID per declared input before anything bounded it — so a sub-100-byte
creature declaring a hundred million inputs cost a hundred million map entries,
and a large enough literal aborted on the allocation. The ceiling sits in
`validate_creature_width`, the single home of the width rule, so every caller
gained it at once.

**Migration** — a creature declaring more inputs than `MAX_NODE_COUNT` was never
compilable; it now fails at the boundary instead of during allocation. Handle
`CreatureError::TooManyNodes` from these entry points, and cap any generated
`input` at `MAX_NODE_COUNT`.

### `0.13.0` — `GraftError::CountNotRepresentable` (Issue #606)

`GraftError` gains a variant. The enum is not `#[non_exhaustive]`, so a
downstream exhaustive `match` on it stops compiling until it handles
`CountNotRepresentable { field: &'static str, found: u64 }`.

`validate_creature_topology` passed `creature.input` / `creature.output` to the
index gates through `as u32`, so a declared `output` of `4_294_967_297` arrived
as `1` and a creature no compiler could accept passed the gate. The counts are
now checked with `u32::try_from` before anything reads them, and the new variant
is what a count past `u32::MAX` returns. A creature whose declared widths fit
`u32` — every creature this crate can compile, which caps at `MAX_NODE_COUNT` —
is unaffected.

The same change made `training_state`'s packed-record indexing checked. A record
index whose start offset overflows `usize` is now out of range rather than
wrapping onto a live record, and `init_training_state` panics rather than
silently allocating a wrapped, far-too-small buffer.

**Migration** — add an arm (or a `_ =>` catch-all) for the new variant:

```rust
match err {
    // … existing arms …
    GraftError::CountNotRepresentable { field, found } => {
        eprintln!("declared {field} count {found} is past the u32 index space");
    }
}
```

### `0.12.0` — `CompiledNetwork`'s fields are private (Issue #625)

Every field of `CompiledNetwork` becomes private. The forward and batched-scoring
paths call the `simd::*_unchecked` kernels and discharge their index contract
from the load-time `InvalidSynapseIndex` check in `new`; while the fields were
`pub`, safe code could rewrite `synapses` / `hot_from` / `activations` after that
check and turn the next `activate()` into an out-of-bounds read. Closing them is
what makes the discharge hold for the life of the value rather than only at
construction.

`NetworkError` gains an `InvalidSynapseSpan` variant, and `CreatureError` gains
`InvalidNetwork(NetworkError)` — both are additional breaks for a consumer that
matches either enum exhaustively.

**Affected consumers.** **NEAT-AI-scorer** reads `neurons` / `synapses` /
`num_neurons` / `num_inputs` on its GPU upload path (`rust_scorer/src/gpu/
forward_mse_batched.rs`, `if_tree_fixture.rs`, `dual_role_fixture.rs`) and
mutates them in its own tests. **NEAT-AI-Backpropagation** reads `activations`
(`backpropagation/src/propagate_layout.rs`).

**Migration** — reads become accessor calls; writes and struct literals are
replaced by a rebuild through `from_parts`:

```rust
// Before (0.11.x)
let n = net.num_neurons;
for s in &net.synapses { /* … */ }
let net = CompiledNetwork { num_neurons, num_inputs, neurons, synapses, /* … */ };

// After (0.12.0)
let n = net.num_neurons();
for s in net.synapses() { /* … */ }
let net = CompiledNetwork::from_parts(num_inputs, neurons, synapses)?;
```

`from_parts` derives every hot view and scratch buffer and re-runs the same
validation as `new`, plus a span check rejecting a neuron whose
`start_synapse + num_synapses` overruns the synapse table. The full read surface
is `neurons()`, `synapses()`, `hot_weights()`, `hot_from()`, `activations()`,
`hint_values()`, `trace_data()`, `num_neurons()`, `num_inputs()` and
`num_synapses()` — every one hands out a shared borrow, never `&mut`.

**Postscript (Issue #644).** The two consumers named above were not the only
two that broke: NEAT-AI-scorer, NEAT-AI-Lamarck, NEAT-AI-Forests, NEAT-AI-Ockham
and NEAT-AI-Backpropagation all read the fields directly, none had been migrated
when this merged, and the production fleet — which builds them from this
repository's `Develop` at head — stopped compiling `rust_scorer` within minutes.
Each was migrated after the fact. This release is why the three-phase flow above
now covers every public-API change, why the consumer list is a registry, and why
`downstream-consumers` is a required check.

### `0.11.0` — an untyped `IF` row reads as the positive arm (Issue #591)

`canonical_role` folds `Standard` and `Positive` to one answer at an `IF`
target, matching what the forward pass and `IfRoles::tally` already do with an
untyped inward edge. Before this, asking `prune_synapse` for the positive arm of
a creature that wrote that arm untyped came back `Err(UnknownSynapse)` — a
blanket refusal of exactly the removal the API exists to perform. `PruneResult`
and the `IfRepair::Rewrite` cleanup policy landed in the same milestone.

**Migration** — no signature changed; the behaviour did. A caller that relied on
the refusal (treating `UnknownSynapse` as "this IF row is untouchable") now gets
a successful, exact rewrite instead and should drop that special case.

**Recorded retrospectively** in the Issue #625 PR: the `0.11.0` bump
(commit `c15ac0e`, PR #619) shipped without a log entry, and the completeness
gate in `tests/scripts/releasing_breaking_change_log.bats` only surfaced the gap
once `0.12.0` gave it a newer neighbour.

### `0.10.0` — `MemeticExport::weights` is a two-form enum

`MemeticExport::weights` changes type from
`BTreeMap<String, Vec<MemeticWeightExport>>` to the new `MemeticWeights` enum.
NEAT-AI writes `memetic.weights` two ways and **both are current**: a
UUID-keyed array of `{fromUUID, toUUID, weight}` rows
(`src/creature/MemeticWireExport.ts`, the form every creature that leaves a
NEAT-AI process carries) and the id-keyed map
(`{"<fromId>": [{toId, weight}, …]}`). Modelling only the map caused
production creatures carrying the row form to fail parsing with
`invalid type: sequence, expected a map`, which exited a production backpropagation stage.

The enum is deliberately not flattened into one canonical shape: a creature is
written back out in the form it was read, so this crate never rewrites one
valid form into the other. `MemeticExport::biases` keys and the map form's keys
now also resolve as wire UUIDs, not just as id text.

**Migration** — reach the map through `by_id()` (or match, and handle rows):

```rust
// Before (0.9.x)
let entries = memetic.weights.get("0");

// After (0.10.0) — `None` when the creature carried the row form
let entries = memetic.weights.by_id().and_then(|by_id| by_id.get("0"));

// or handle both forms explicitly
match &memetic.weights {
    MemeticWeights::Rows(rows) => { /* {fromUUID, toUUID, weight} */ }
    MemeticWeights::ById(by_id) => { /* {"<fromId>": [{toId, weight}]} */ }
}
```

`MemeticWeightExport` is unchanged; the row form has its own
`MemeticWeightRowExport`.

### `0.9.0` — struct-of-arrays hot synapse fields (Issue #533)

`CompiledNetwork` gains two public fields — `hot_weights: Vec<f32>` and
`hot_from: Vec<u16>` — a parallel struct-of-arrays view built by `hot_synapse_soa`
at every construction path. The interleaved gather kernels
(`weighted_sum_interleaved` / `weighted_sum_interleaved_8`) now take those two
slices instead of `&[SynapseData]`.

**Superseded by `0.12.0`** — struct-literal construction is no longer possible;
use `CompiledNetwork::from_parts`, which derives both fields for you. The
snippet below is kept as the historical record of the 0.9.0 break.

**Migration** — callers constructing `CompiledNetwork` literals must supply
the two fields; `hot_synapse_soa` is exported for that:

```rust
// Before (0.8.x)
let net = CompiledNetwork {
    synapses: vec![...],
    neurons: vec![...],
    // ...
};

// After (0.9.0)
let net = CompiledNetwork {
    synapses: vec![...],
    neurons: vec![...],
    hot_weights: hot_synapse_soa(&synapses).0,
    hot_from: hot_synapse_soa(&synapses).1,
    // ...
};
```

The fields are public and must stay in sync with `synapses`; `debug_assert_hot_soa`
runs at every interleaved entry point and panics in debug builds if they drift.
Consumers only using the aggregated and single-record paths are unaffected — those
paths still take the full `SynapseData` and the struct-of-arrays view never
changes their results, only the bandwidth to the interleaved hot path.

### `0.8.0` — `get_training_state_num_neurons` / `get_training_state_num_synapses` removed (Issue #424)

The public `neat_core::get_training_state_num_neurons` and
`neat_core::get_training_state_num_synapses` — and the WASM exports of the same
names — are **removed**. A dead-code audit (Issue #416, from #413) found no
caller in NEAT-AI, NEAT-AI-Discovery, NEAT-AI-scorer, NEAT-AI-Examples or
NEAT-AI-Explore; `WasmModuleLoader.ts` never bound either export. Both accessors
survive inside `training_state.rs` as `#[cfg(test)]` helpers, so the
init-and-free assertions on the recorded counts are unchanged.

**Migration** — track the sizes you passed to `init_training_state` yourself, or
derive them from the state readers:

```rust
// Before (0.7.x)
let num_synapses = get_training_state_num_synapses();
let num_neurons = get_training_state_num_neurons();

// After (0.8.0) — the caller already owns these values
init_training_state(num_synapses, num_neurons);
```

The rest of `training_state.rs` is untouched: `init_training_state`,
`free_training_state`, `reset_training_state`, the `read_*_state` readers and
the `accumulate_*_persistent_*way` exports are all live.

### `0.7.0` — `apply_calculate_error_batch_4way` / `calculate_error_batch_4way` removed (Issue #423)

The public `neat_core::apply_calculate_error_batch_4way` (both the `wasm32` SIMD
arm and the scalar fallback) and the `calculate_error_batch_4way` WASM export
that wrapped it are **deleted**. A dead-code audit (Issue #416, from #413) found
no caller in NEAT-AI, NEAT-AI-Discovery, NEAT-AI-scorer, NEAT-AI-Examples or
NEAT-AI-Explore — `WasmModuleLoader.ts` never bound the export.

**Migration** — call the scalar `apply_calculate_error` per lane; the numerics
are identical (the scalar fallback arm was exactly this, and the SIMD arm's
non-trivial squash types already delegated to it):

```rust
// Before (0.6.x)
let (e0, e1, e2, e3) =
    apply_calculate_error_batch_4way(squash_type, &curr_acts, &tgt_acts, &curr_vals);

// After (0.7.0)
let e0 = apply_calculate_error(squash_type, curr_acts[0], tgt_acts[0], curr_vals[0]);
let e1 = apply_calculate_error(squash_type, curr_acts[1], tgt_acts[1], curr_vals[1]);
let e2 = apply_calculate_error(squash_type, curr_acts[2], tgt_acts[2], curr_vals[2]);
let e3 = apply_calculate_error(squash_type, curr_acts[3], tgt_acts[3], curr_vals[3]);
```

The sibling `accumulate_*_batch_4way` and `calculate_{weight,bias}_batch_4way`
exports are live and unchanged.

### `0.6.0` — `apply_derivative_simd_4way` / `derivative_batch_4way` removed (Issue #422)

The public `neat_core::apply_derivative_simd_4way` (both the `wasm32` SIMD arm
and the scalar fallback) and the `derivative_batch_4way` WASM export that
wrapped it are **deleted**. A dead-code audit (Issue #416, from #413) found no
caller in NEAT-AI, NEAT-AI-Discovery, NEAT-AI-scorer, NEAT-AI-Examples or
NEAT-AI-Explore — `WasmModuleLoader.ts` never bound the export.

**Migration** — call the scalar `apply_derivative` per lane; the numerics are
identical (the SIMD arm's non-trivial squash types already delegated to it):

```rust
// Before (0.5.x)
let (d0, d1, d2, d3) = apply_derivative_simd_4way(squash_type, x0, x1, x2, x3);

// After (0.6.0)
let d0 = apply_derivative(squash_type, x0);
let d1 = apply_derivative(squash_type, x1);
let d2 = apply_derivative(squash_type, x2);
let d3 = apply_derivative(squash_type, x3);
```

The sibling `accumulate_*_batch_4way` and `calculate_{weight,bias}_batch_4way`
exports are live and unchanged.

This list also named `calculate_error_batch_4way`, which was still present at
`0.6.0`; the `0.7.0` entry above removed it one release later.

### `0.5.0` — `wasm_dataset` training-data offload removed (Issue #415)

The public `neat_core::wasm_dataset` module, the crate-root re-exports
`DatasetError`, `DatasetRegistry` and `TrainingDataset`, and the seven
`training_data_load` / `_free` / `_num_records` / `_byte_len` / `_evaluate_mse` /
`_live_bytes` / `_peak_bytes` WASM exports are **removed**. The offload shipped
as lane (c) of the wasm64 milestone (#295) on the understanding that the
`Learn.ts` adoption was owned upstream by NEAT-AI#3410; that issue closed without
the wiring, and no consumer ever bound an export.

**Migration** — none needed: the module had no caller in any repository, so no
downstream code can break. Training data still reaches the crate through the flat
batched scoring path (Issue #386) — `score_records_flat` /
`score_records_parallel_flat` — which is public, tested and unchanged. See
[README § Training-data offload](README.md#training-data-offload-wasm-linear-memory--removed-issue-415).

### `0.4.0` — `PredictiveCodingEngine` (`pc_inference` / `pc_learning`) removed (Issue #414)

The public `neat_core::pc_inference` and `neat_core::pc_learning` modules, the
crate-root re-exports `PredictiveCodingEngine` and `PcEngineError`, and the
`predictivecodingengine_infer_wasm` / `_infer_batch_wasm` /
`_compute_gradients_wasm` WASM exports are **removed**. A consumer sweep
(Issue #416, from #413) found no caller outside the engine's own tests in
NEAT-AI, NEAT-AI-Discovery, NEAT-AI-scorer, NEAT-AI-Examples or NEAT-AI-Explore.

**Migration** — none needed: the engine had no caller in any repository.
Predictive coding is implemented in TypeScript in NEAT-AI
(`src/predictiveCoding/`), which never called the Rust engine and is unaffected.

### `0.3.0` — per-record scoring entry points removed (Issue #409)

`CompiledNetwork::score_records` and `CompiledNetwork::score_records_parallel`
(both `cfg` arms) are **deleted**, along with the internal
`RecordBatch::PerRecord` variant only they constructed. They were deprecated in
`0.2.28` by Issue #408.

**Migration** — pack the records into one contiguous buffer and call the `_flat`
entry points (Issue #386); only the input layout changes, the output layout and
the numerics are unchanged:

```rust
// Before (0.2.x)
let outputs = net.score_records(&records, num_outputs);
let outputs = net.score_records_parallel(&records, num_outputs);

// After (0.3.0)
let stride = net.num_inputs();
let inputs: Vec<f32> = records.iter().flat_map(|r| r.iter().copied()).collect();
let outputs = net.score_records_flat(&inputs, stride, num_outputs);
let outputs = net.score_records_parallel_flat(&inputs, stride, num_outputs);
```

## Retroactive decision for #177

neat-core #177 (`SynapseData::from_index` `u32 → u16`) was breaking but shipped on
patch bumps (`0.1.43 → 0.1.46`) with no signal, silently breaking the scorer. The
decision is to **retro-bump**, not apply the policy forward-only: this PR sets the
workspace version to **`0.2.0`** so the current breaking state is reflected by a
`0.2.0`-class version, and the `release` workflow will cut `v0.2.0` on merge to
`Develop`. The #177 `u16` narrowing itself is **not** reverted.

## Release flow

```mermaid
flowchart TD
    A[Open PR against Develop] --> B{Breaking signal?<br/>label or commit marker}
    B -- "yes" --> C[version-increment:<br/>bump minor pre-1.0]
    B -- "no" --> D[version-increment:<br/>bump patch]
    C --> E[version-gate:<br/>check-version-bump.sh]
    D --> E
    E -- "breaking on patch-only" --> F[CI fails]
    E -- "ok" --> G[Merge to Develop]
    G --> H[release.yml:<br/>cut v&lt;version&gt; tag + GitHub release]
    H --> I[Downstream discovers the bump]
```

A release ships **source**, not a compiled artefact: this repo's
`[profile.release]` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`) governs
its own builds only, because cargo takes profiles from the crate being built. A
consumer that wants the same optimisation must declare it in its own manifest —
see [Build profiles](README.md#build-profiles-issue-546) in the README.

## Canonical sibling scripts

`scripts/runlib.sh` — the build → install → clean helper every NEAT-AI Rust
sibling runs — has its single home in this repository (Issue #680). Siblings
copy it from `Develop` unchanged; behaviour changes are made here and re-copied
outward, never edited downstream, so a fleet host cannot end up installing an
artefact a forked copy produced. The contract it implements is documented once,
in [Canonical `runlib.sh`](README.md#canonical-runlibsh-issue-680).
