# Security policy

This document covers operational security procedures for NEAT-AI-core. It
complements the automated supply-chain defences described in
[`README.md`](README.md#dependency-updates-two-channels) — the weekly
quarantine-aware bump, the weekly Dependabot version-updates channel, and
`cargo audit` detection.

## Reporting a vulnerability

If you discover a vulnerability — in this code or in one of its dependencies —
report it privately so a fix can be prepared before any public disclosure:

- **Email** [security@stsoftware.com.au](mailto:security@stsoftware.com.au)
  with the affected version, a description, and reproduction steps where
  practical.
- **Or** open a private advisory via **GitHub Security Advisories**
  (*Security → Advisories → Report a vulnerability* on this repository).

Please **do not file a public issue** for an embargoed or unpatched
vulnerability — a public issue leaks the advisory before a fix is available.
Public issues are fine once an advisory is published and remediated.

We aim to acknowledge a report within two working days and to agree a
disclosure timeline with the reporter.

## Memory safety of compiled-network loading

Untrusted compiled-network input (a `.bin` buffer) is made safe for the native
and wasm SIMD forward passes by a single load-time validation. The SIMD
kernels index the activation buffer — sized to exactly `num_neurons` — with
**unchecked** indexing (`get_unchecked(from_index)`) for speed, at three
sites:

- `neat-core/src/simd_native.rs` — the native SSE2/AVX2/NEON kernels;
- `neat-core/src/simd.rs` — the wasm `gather4` scaffold helper, which reads
  four synapses and four indirect activations unchecked in the default build
  (the `checked-gather4` feature restores the bounds-checked control, Issue
  #509);
- `neat-core/src/simd/scalar.rs` — the `tail_*` helpers both kernel families
  delegate their 0..3 remainder to.

A synapse whose `from_index >= num_neurons` would therefore be an out-of-bounds
read (undefined behaviour: heap information disclosure or a fault) on every
`activate()`.

`CompiledNetwork::new` upholds the precondition once, at deserialisation time:
it rejects any synapse referencing an index outside `0..num_neurons` with
`NetworkError::InvalidSynapseIndex` (`neat-core/src/network.rs`, Issue #207).
A network that loads successfully is guaranteed to have every `from_index` in
range, which is what makes the downstream `get_unchecked` calls sound.

The same entry point also validates the 8-byte header before it allocates:
`num_inputs > num_neurons` is rejected with `NetworkError::InvalidInputCount`
(Issue #601). Without it the `num_neurons - num_inputs` subtraction wrapped near
`usize::MAX` under the release profile's `overflow-checks = false` and aborted
the whole WASM module in `Vec::with_capacity` — WASM has no `catch_unwind`, so a
malformed buffer took the host session with it.

**This `from_index < num_neurons` check must never be removed or bypassed.**
It is the whole memory-safety guarantee for the SIMD hot path — deleting it as
"redundant" reintroduces the out-of-bounds read. See the engineering-facing
statement of this invariant in
[`AGENTS.md`](AGENTS.md#unsafe--simd-invariants).

Claims here name **symbols**, never line numbers, which rot as the file moves.
`tests/scripts/unsafe_simd_invariants.bats` enforces that: no tracked Markdown
outside `docs/archive/` (historical, never rewritten) may cite
`network.rs:<line>`, the cited `CompiledNetwork::new` /
`NetworkError::InvalidSynapseIndex` symbols must still exist in
`neat-core/src/network.rs`, and the bullet list above must name exactly the
files under `neat-core/src` that read unchecked — so a new unchecked-read site
in the crate's sources fails the gate until it is documented here.

### Callers that hold no loaded network (Issue #613)

The load-time validation covers callers holding a `CompiledNetwork`. It cannot
cover a downstream crate that calls `neat_core::simd` with slices of its own, so
the public kernels are split in two:

- The **safe** kernels (`weighted_sum_simd`, `weighted_sum_simd_8records`,
  `weighted_sum_interleaved`, and the rest of the family) validate the span
  through `neat_core::simd::bounds` before dispatching and **panic** when it
  does not hold — both halves of the contract, an out-of-range `from_index` and
  an `end` past the synapse slice, are refused the same way rather than answered
  from a truncated span. No combination of safe arguments reaches an unchecked
  read, on either the native or the `wasm` target.
- The **`unsafe`** `*_unchecked` kernels carry the index precondition as a
  `# Safety` contract for callers — `CompiledNetwork` among them — that have
  already discharged it, so the forward-pass hot path is unchanged.

`neat-core/tests/simd_public_bounds.rs` pins the safe half: the out-of-range
reproducer from Issue #613 fails loud on every kernel instead of reading past
the activation buffer, an over-long `end` is refused rather than truncated, and
each safe entry point is asserted bit-identical to its `*_unchecked` twin on
spans that do satisfy the precondition.

### The struct itself holds the invariant (Issue #625)

That split left one residual path: `CompiledNetwork`'s fields were `pub`, so
safe code could write `synapses` / `hot_from` / `activations` after `new` had
validated them and then call `activate*`, which reaches the `*_unchecked`
kernels on the strength of the now-stale check. Issue #625 closed it **by
construction** rather than by prose:

- Every field is private, so no safe caller outside the crate can write one, and
  no struct literal can skip the validation.
- Consumers read the same state through borrow-only accessors
  (`neurons()`, `synapses()`, `hot_weights()`, `hot_from()`, `activations()`,
  `hint_values()`, `trace_data()`, `num_neurons()`, `num_inputs()`), which hand
  out `&[T]` and never `&mut`.
- `CompiledNetwork::from_parts` is the one way to build a network from parts
  already in memory. It re-runs the `from_index < num_neurons` check and also
  rejects a neuron whose `start_synapse + num_synapses` runs past the synapse
  table (`NetworkError::InvalidSynapseSpan`) — the other half of the kernels'
  contract, which `new` could never violate but a caller-supplied span could.

The gate is the `compile_fail` doctest pair on `CompiledNetwork`
(`neat-core/src/network.rs`). A doctest is compiled as its own crate linking
`neat_core`, so it is an out-of-crate safe caller — the exact threat model. One
half performs the Issue #625 mutation and must not compile; the other reads the
same fixture through the accessors and compiles **and runs**, so a refusal can
never come from a broken fixture. Widening either field back to `pub` makes the
first half fail, which is what proves the gate can fail at all.

The consumers this closed API break reaches are **NEAT-AI-scorer** (reads
`neurons` / `synapses` / `num_neurons` / `num_inputs` on its GPU upload path) and
**NEAT-AI-Backpropagation** (reads `activations`); both move to the accessors.
The migration is recorded in [`RELEASING.md`](RELEASING.md#0120--compilednetworks-fields-are-private).

## Dependency bump quarantine

Dependency bumps honour a release-age **quarantine window**
(`VIBE_BUMP_QUARANTINE_HOURS`, default 24h — Issue #76). Crates.io versions
published less than that many hours ago are deferred, which defends against
fast-flagged malicious publishes that are later yanked. `bump-deps.sh` applies
the window, and the *Upgrade Cargo Dependencies* workflow feeds it from the
`VIBE_BUMP_QUARANTINE_HOURS` repository variable.

Deferring a version is not enough on its own: `cargo update` is free to move
crates the bump plan never named. Both update passes therefore snapshot
`Cargo.lock` and verify it afterwards — an update that drags a deferred crate
off the version it was held at, or any planned crate off its approved target,
is reverted and named in the log rather than left in the lock (Issue #614).

Crates the plan never named are held to the same window (Issue #627). cargo
stays free to shift an out-of-plan transitive dependency to satisfy the
versions it was asked for, but the version it lands on is looked up through
crates.io and age-checked like any other: one inside the window, or one whose
release age the run could not establish at all, reverts the update that
produced it. Refusing an unverifiable version is the safe default — otherwise
a crate published minutes ago reaches `Cargo.lock` having passed no check.
The lookups are memoised for the run, so a resolution change that moves dozens
of crates costs one query per version rather than one per update.

Packages the lockfile records with no `source` — the workspace members and
path dependencies — are exempt, because crates.io has no release age to give
for them. That is not a gap: nothing publishes them, so nothing can slip a
fresh version past the window. It matters because `ci.yml`'s
*version-increment* step rewrites this crate's own version in `Cargo.toml` and
then runs `bump-deps.sh`, so the first `cargo update` carries that version into
`Cargo.lock`; demanding a release age for it would revert every bump on the PR
path.

```mermaid
flowchart TD
    U["cargo update pass"] --> D{"deferred crate moved?"}
    D -->|yes| R["revert + name the breach"]
    D -->|no| P{"planned crate off its approved target?"}
    P -->|yes| R
    P -->|no| T{"out-of-plan crate moved?"}
    T -->|no| K["keep the update"]
    T -->|yes| A{"landed version older than the window?"}
    A -->|yes| K
    A -->|no, or age unknown| R
    T -->|"yes, but a workspace / path package"| K
```

## Supply-chain audit scope

Three Cargo lockfiles live in this repository, and **all** are audited. The root
`Cargo.toml` is a virtual workspace that `exclude`s `wasm-bench` (the research
harness, Issue #607) and `wasm-bundle-check` (the bundle checker, Issue #1090),
so each resolves its own dependency graph — packages the root lockfile never
names, and which a root-only audit therefore never reads.

| Lockfile | Crates | Audit | Licence / source policy | Version bumps |
| --- | --- | --- | --- | --- |
| `Cargo.lock` | the `neat-core` workspace | `cargo audit` (`security.yml`) | `cargo deny check` | Dependabot `directory: "/"` |
| `wasm-bench/Cargo.lock` | the Issue #509 wasm A/B harness | `cargo audit --file wasm-bench/Cargo.lock` (`security.yml`) | `cargo deny --manifest-path wasm-bench/Cargo.toml check` | Dependabot `directory: "/wasm-bench"` |
| `wasm-bundle-check/Cargo.lock` | the Issue #1090 CI bundle checker (embeds wasmtime; never shipped) | `cargo audit --file wasm-bundle-check/Cargo.lock` (`security.yml`) | `cargo deny --manifest-path wasm-bundle-check/Cargo.toml check` | Dependabot `directory: "/wasm-bundle-check"` |

All `cargo deny` passes read the one root `deny.toml`, so the licence
allow-list and `unknown-registry = "deny"` apply identically to each graph.

```mermaid
flowchart LR
    R["Cargo.lock<br/>neat-core workspace"] --> A["cargo audit"]
    W["wasm-bench/Cargo.lock<br/>research harness"] --> AW["cargo audit --file"]
    C["wasm-bundle-check/Cargo.lock<br/>bundle checker"] --> AC["cargo audit --file"]
    R --> D["cargo deny check"]
    W --> DW["cargo deny --manifest-path"]
    D --> P["deny.toml — one policy"]
    DW --> P
    C --> DC["cargo deny --manifest-path"]
    DC --> P
    R --> B["Dependabot /"]
    W --> BW["Dependabot /wasm-bench"]
    C --> BC["Dependabot /wasm-bundle-check"]
```

These audits run on pull requests. `cargo-advisory-tracking.yml` covers the time
between them: each week it reads every `Cargo.lock` in the tree and keeps one
open issue per advisory and crate, which it closes once the advisory no longer
applies. `deno-audit.yml` does both for `deno.lock`. Advisory feeds do not cover
JSR packages, so only npm packages can be found there.

Freshness is the fourth concern, and it needs no per-lockfile wiring: a
lockfile outside the root workspace records the workspace version for the
`neat-core` path dependency it resolves, so the CI version bump stales it unless
something re-locks it. `scripts/lockfile-freshness.sh` sweeps every `Cargo.lock`
in the tree — `--check` fails when one no longer resolves against the manifest
beside it (the `quality` CI job and `quality.sh`), and `--update` re-locks them
inside `version-increment`, after the bump and before the commit (Issue #695).
The re-lock moves local path packages only, so the release-age quarantine's
remote choices survive it.

A new crate kept out of the root workspace brings its own lockfile: wire it
into all three channels and add it to the table above in the same change.
`tests/scripts/wasm_bench_supply_chain.bats` fails while a lockfile in the tree
is missing from this table, or while the table names a lockfile `security.yml`
does not audit.

### Orphaned transitive crates (Issues #676, #677, #720)

An audit covers *known advisories*; it says nothing about a crate whose
maintainers have stopped answering. Three such crates are in this graph, and
none is a choice made here — all three arrive through `criterion`, the benchmark
harness `neat-core` declares as a dev-dependency.

[`winapi`](https://crates.io/crates/winapi) is the legacy raw-FFI Windows
bindings crate — last release `0.3.9` on 2020-06-26, superseded by
`windows-sys`. It arrives as `winapi ← page_size ← criterion`, and **no version
or feature choice in this repository removes that edge**: criterion `0.8.x`
declares `page_size ^0.6` as a plain, non-optional, non-target-gated
dependency, and every published `page_size` release (`0.1.0` through the
current `0.6.0`) depends on `winapi` rather than `windows-sys`.

[`tinytemplate`](https://crates.io/crates/tinytemplate) is the templating engine
criterion renders its local HTML benchmark reports with — last release `1.2.1`
on 2021-03-04, with the upstream issues *"Project dead?"* (2023-07-11),
*"Maintenance?"* (2021-08-24) and a `CVE-2023-38497` report (2023-08-06) all
still open and unanswered. It arrives as `tinytemplate ← criterion`, one edge
shorter than the `winapi` chain and just as unremovable: criterion `0.8.2`
declares `tinytemplate` as a plain, non-optional dependency, and its
`html_reports` feature carries an **empty** feature list. Turning that feature
off — the mitigation the finding suggested — stops the HTML reports being
rendered and leaves the crate resolved exactly as before, so the feature stays
on and the exposure is bounded instead.

[`alloca`](https://crates.io/crates/alloca) is the dynamic stack-allocation
helper criterion declares for native targets — last release `0.4.0` in January
2021, with the upstream repository dormant since 2023-08 and two issues still
open and unanswered by the owner: *"Undefined behavior when `size` is `0`"* and
*"Compilation fails on wasm32-wasi"*. It arrives as `alloca ← criterion`, the
same one-edge shape as `tinytemplate` and just as unremovable: criterion `0.8.2`
declares it non-optional for `cfg(any(windows, unix))`, so **every native build
resolves it whatever features are chosen here**. No replacement is available to
this manifest either — the choice belongs to criterion — so, as with the other
two, the exposure is bounded rather than removed.

What *is* controlled is the blast radius, and it is pinned rather than assumed:

- `criterion` is a **dev-dependency** of `neat-core`, so none of the three
  crates reaches the published library or the wasm bundles.
- `page_size`'s `winapi` edge is `cfg(windows)`-gated, so it is not even
  compiled by the Linux and macOS gates, and `alloca`'s
  `cfg(any(windows, unix))` gate keeps it out of the wasm target entirely.
- `deny.toml` `[bans]` denies all four crates except through their one
  legitimate wrapper (`winapi` through `page_size`, and `page_size`,
  `tinytemplate` and `alloca` through `criterion`), so `cargo deny check` — run
  by `quality.sh` and the CI `deny` job — **fails the build** the moment a
  second path into any of them appears.
- `neat-core/tests/cargo_orphan_containment.rs` fails if that policy is dropped from
  `deny.toml`, if `Cargo.lock` grows a new dependent of any of them, or if
  `criterion` stops being a dev-dependency.

```mermaid
flowchart LR
    Core["neat-core<br/>[dev-dependencies]"] --> Crit[criterion 0.8]
    Crit --> PS[page_size 0.6]
    PS -->|"cfg(windows)"| Win["winapi 0.3.9<br/>unmaintained"]
    Crit --> TT["tinytemplate 1.2.1<br/>unmaintained"]
    Crit -->|"cfg(any(windows, unix))"| AL["alloca 0.4.0<br/>unmaintained"]
    Other["any other crate"] -.->|new path| Win
    Other -.->|new path| PS
    Other -.->|new path| TT
    Other -.->|new path| AL
    Win --> Bans["cargo deny check bans<br/>deny.toml wrappers"]
    PS --> Bans
    TT --> Bans
    AL --> Bans
    Bans -->|second path| Fail["build fails"]
    Bans -->|chain unchanged| Pass[bans ok]
```

Each edge disappears with no source change here once criterion drops the
dependency upstream — or, for `winapi`, once `page_size` migrates to
`windows-sys`: re-bump, then delete that crate's `deny.toml` entry and the
wrapper assertion that names it. Until then these are tracked, bounded
exposures, not unnoticed ones.

## Emergency quarantine override

This is the single authoritative home for the emergency override / out-of-cycle
**emergency dependency bump** procedure; other docs link here rather than
restate it.

The quarantine window is a deliberate trade-off: it defers brand-new crate
versions for 24h. That same delay can *block* the urgent case — when the only
patched version of a vulnerable crate was published minutes ago and the
advisory is being actively exploited now. When an advisory needs an
out-of-cycle fix an approver may run the upgrade with the window disabled,
following the runbook below rather than waiting for the weekly bump.

The window is disabled with either lever:

- **Via the workflow** — dispatch *Upgrade Cargo Dependencies*
  (`workflow_dispatch`) with the `emergency_bypass` input set to `true`. This
  collapses the effective window to `VIBE_BUMP_QUARANTINE_HOURS=0` for that run
  so the freshly-published fix is applied immediately.
- **Locally** — run `./bump-deps.sh --quarantine-hours 0`.

### Runbook

1. **Triage.** Confirm the advisory affects a crate in `Cargo.lock` and that a
   patched version exists. `cargo audit` (run locally or via the `security`
   job) names the advisory and the fixed version.
2. **Dispatch the bump.** Trigger the *Upgrade Cargo Dependencies* workflow
   ([`upgrade-dependencies.yml`](.github/workflows/upgrade-dependencies.yml))
   via `workflow_dispatch` (or the local `./bump-deps.sh` equivalent), using
   either lever above to collapse the window to 0h when the patched version is
   newer than the `VIBE_BUMP_QUARANTINE_HOURS` window.
3. **Verify.** After bypassing the window you **must** confirm `cargo audit`
   reports no advisories against the bumped tree and that the native and WASM
   builds pass. The bypass relaxes only the release-age deferral — never the
   audit or build gates.
4. **Fast-track the PR.** Mark the upgrade PR as security-driven, get an
   approver review, and merge to `Develop` ahead of the routine queue.
5. **Close the loop.** Once merged and released, the advisory may be discussed
   publicly; update or publish the GitHub Security Advisory accordingly.

```mermaid
flowchart TD
    Adv[Actively-exploited advisory<br/>fix published &lt; window] --> Approver{Approver decision}
    Approver -->|emergency_bypass=true| Zero[Effective window = 0h]
    Approver -->|--quarantine-hours 0| Zero
    Zero --> Bump[bump-deps.sh applies fix immediately]
    Bump --> Audit{cargo audit clean?}
    Audit -->|yes| Merge[Merge fix]
    Audit -->|no| Revert[Revert — do not merge]
```

Use this path only for an actively-exploited advisory whose fix falls inside
the quarantine window. Routine bumps must continue to honour the default
window. For the routine (non-urgent) refresh channels, see
[`README.md`](README.md#dependency-updates-two-channels).

## Bot push credential

Bot jobs push, and open pull requests, only with a short-lived GitHub App token
(Issue #1161). There is no `ACTIONS_PUSH` or `GITHUB_TOKEN` fallback. GitHub
starts no workflow run for a `GITHUB_TOKEN` push, or holds the run for a
person's approval, so the new head would have no checks. An App's push raises
`pull_request: synchronize`, and the required checks run on that commit.

A new token is minted on every run, for the calling repository alone. The
[`bot-push`](.github/actions/bot-push/action.yml) action asks for
`contents: write`. The two weekly update workflows also ask for
`pull-requests: write`, in a second job on a fresh runner that applies only the
dependency files from the first job's patch. GitHub expires the token within an
hour, and the mint action revokes it when the job ends. The mint retries a
network error or a GitHub 5xx three times. A refusal is not retried.

**Setup.** Install the App on the repository with **Contents: read and write**.
This repository's weekly workflows also need **Pull requests: read and write**.
Set `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY` as
repository or organisation Actions secrets. As of 2 January 2027 neither is set
for this repository.

| Case | Outcome |
|------|---------|
| `bot-push`: secrets missing, something to push | Job fails with "No push credential". Nothing is pushed. |
| `bot-push`: secrets missing, nothing to push | Job passes. |
| `bot-push`: App refused | Mint step fails, even with nothing to push. Nothing is pushed. |
| Weekly workflow has a change: secrets missing or App refused | Mint step fails. No pull request is opened. |
| Run started by Dependabot | No Actions secrets: the change is left out with a warning and the job passes (Issue #745). |

```mermaid
flowchart TD
    Bot[Bot job has a change] --> Keys{App secrets set?}
    Keys -->|yes| Mint{App grants a token?}
    Keys -->|no| Fail[Job fails, nothing pushed]
    Mint -->|yes| Push[Push with the App token]
    Mint -->|no| Fail
    Push --> Checks[Required checks run on the new commit]
```

**Recovery without the App.** *Auto-increment Versions* and *Auto-format Code*
are required checks on `Develop`, so a pull request that needs a bot commit
cannot merge until the App is set up. To leave the bot nothing to commit, put
the change in your own push:

1. Set the workspace version in `Cargo.toml` to what
   `scripts/next-version.sh <Develop's version> <true|false>` prints (`true` for
   a breaking change).
2. Run `./bump-deps.sh --skip-build`.
3. Run `./scripts/lockfile-freshness.sh --update`.
4. Run `cargo fmt --all`, then commit and push.

This covers unset secrets. A refused App still fails the job, so fix the App.

## Review governance (CODEOWNERS + branch protection)

The workflows in [`.github/workflows/`](.github/workflows/) are privileged:
`wasm-bundle.yml` runs with `id-token: write` (OIDC keyless Sigstore signing),
and `ci.yml`, `deno-outdated.yml` and `upgrade-dependencies.yml` use the push
App's private key ([Bot push credential](#bot-push-credential)). An unreviewed
edit to any of them is a secret-exfiltration / artefact-signing attack path, so
those paths have designated owners, who are asked to review every change to
them.

A leaked App private key reaches every repository the App is installed on, so
it is still wider than a one-repository event. The two `ci.yml` jobs that push,
*Auto-increment Versions* and *Auto-format Code*, check out the **PR head** and
then execute code from it (`./bump-deps.sh`, `cargo fmt`). They therefore run
with `persist-credentials: false` on the checkout. The key reaches only the
pushing step, and neither it nor the token is ever written to `.git/config`
(Issue #483), where PR-authored code could read it for the whole job.
`tests/scripts/push_credentials.bats`, `tests/scripts/bot_push_action.bats` and
`tests/scripts/dependency_update_hand_over.bats` pin these rules.

Two files hold the review rules:

- **[`.github/CODEOWNERS`](.github/CODEOWNERS)** assigns the repo admins
  `@Green-Beret` and `@nleck` as owners of the privileged CI paths
  (`.github/workflows/`, `.github/actions/`, `.github/scripts/`,
  `.github/rulesets/`, and the CODEOWNERS file itself). Concrete accounts are used rather than a team
  because no team holds write access to this repository, so a team owner would
  be silently ignored by GitHub. GitHub auto-requests an owner review on any
  matching change, but the merge does not wait for it.
- **[`.github/rulesets/develop.json`](.github/rulesets/develop.json)** is a
  settings-as-code mirror of the live branch-protection ruleset on the default
  branch (`Develop`). It requires at least one approval and the listed status
  checks, blocks force-pushes (`non_fast_forward`), and requires linear history.
  A push dismisses earlier approvals, every review thread must be resolved, a
  change GitHub marks as unattributed needs one more approval, and a branch must
  be up to date with `Develop` to merge. Repository admins can bypass the
  ruleset.

**Code-owner review is off** (`require_code_owner_review: false`), as on every
fleet repository except VibeCoder. The fleet's reviewer is a GitHub App, and an
App can never be a code owner, so requiring one would stop its approval from
merging any change to these paths. The accepted risk is that a change to a
privileged workflow can merge on that reviewer's approval alone. The decision and
the controls that remain are in VibeCoder's
[threat model](https://github.com/stSoftwareAU/VibeCoder/blob/main/docs/THREAT-MODEL.md),
risk R14. VibeCoder's setup switches the setting off again wherever it finds it
on, so turning it back on here needs an exception there first.

Two settings follow the live ruleset rather than the file's earlier values
(Issue #1146): there is no Copilot review rule, and the required checks are not
enforced when a branch is created (`do_not_enforce_on_create`).

Required **signed commits** are deliberately *not* enabled: the *Auto-format
Code* and *Auto-increment Versions* CI jobs push unsigned commits with the push
App's token, and a signed-commit rule would reject them.

```mermaid
flowchart LR
    A[PR edits .github/workflows/] --> B{CODEOWNERS match}
    B -->|"@Green-Beret / @nleck"| C[Owner review requested]
    C -.->|does not block the merge| D{Ruleset on Develop}
    D -->|required_approving_review_count| E[One approval required]
    D -->|non_fast_forward| F[Force-push blocked]
    D -->|required_linear_history| G[Linear history]
    E --> H[Merge allowed]
    F --> H
    G --> H
```

**Applying the ruleset is an admin action.** Editing `develop.json` does not
change the live ruleset. A `PUT` to
`/repos/stSoftwareAU/NEAT-AI-core/rulesets/15236989` replaces the whole `rules`
list, so sending `develop.json` as it stands would undo any live setting that is
stricter than the file. Compare the two first. To add the required checks the
live ruleset lacks and leave every other setting alone, a repository admin runs,
from the repository root:

```bash
(
  set -euo pipefail
  ruleset=repos/stSoftwareAU/NEAT-AI-core/rulesets/15236989
  payload="$(mktemp)"
  gh api "$ruleset" | jq --slurpfile want .github/rulesets/develop.json '
    def checks: .rules[]
      | select(.type == "required_status_checks")
      | .parameters.required_status_checks;
    ($want[0] | checks) as $file
    | {rules: (.rules | map(
        if .type == "required_status_checks"
        then .parameters.required_status_checks |= . + ($file - .)
        else . end))}' > "$payload"
  gh api -X PUT "$ruleset" --input "$payload"
)
```

The equivalent settings are under *Settings → Rules → Rulesets* in the GitHub
UI.
