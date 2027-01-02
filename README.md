# NEAT-AI-core

<p align="center">
  <img width="720" src="https://raw.githubusercontent.com/stSoftwareAU/NEAT-AI/Develop/docs/brand/social-previews/neat-ai-core.png" alt="NEAT-AI-core — the shared native Rust core of NEAT-AI">
</p>

**Native shared Rust** for [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) — an implementation of [**NEAT** (NeuroEvolution of Augmenting Topologies)](https://en.wikipedia.org/wiki/Neuroevolution_of_augmenting_topologies): the **`neat-core`** crate (tests included) lives here as a Cargo workspace member.

## Glossary

First-use definitions for the project's core terms, an acronym, and its
internal automation name. Standard terms link out; the project's own
vocabulary carries a plain-English gloss.

- <a id="glossary-neat"></a>**NEAT** — [NeuroEvolution of Augmenting Topologies](https://en.wikipedia.org/wiki/Neuroevolution_of_augmenting_topologies), the algorithm that evolves both the weights *and* the topology of a neural network. NEAT-AI is a project built on this idea; this repo is its shared native core.
- <a id="glossary-creature"></a>**creature** — the project's term for a single evolved individual: a [genome](https://en.wikipedia.org/wiki/Artificial_neural_network) compiled to a runnable network. Scoring pushes many records through one creature.
- <a id="glossary-squash"></a>**squash** — a neuron's [activation function](https://en.wikipedia.org/wiki/Activation_function) (the non-linearity applied to its weighted input sum). "Standard-squash" neurons use the project's default activation.
- <a id="glossary-vibe-coder"></a>**Vibe Coder** — the automated agent that raises the routine dependency-bump and quality PRs (it runs `bump-deps.sh` on every such PR; the CI `quality` job then applies the same gates `quality.sh` runs locally).

## Test-driven development

Development in this repository follows **TDD**, the first of the family-wide [engineering principles](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md) that govern every NEAT-AI repository: do not merge behaviour changes unless **`cargo test --workspace`** already covers them (extend tests first when fixing bugs or adding APIs). Run **`./quality.sh`** before every commit/PR.

Those principles — one implementation owner per capability, the TypeScript → Rust migration rules, and rollback by re-pinning a published revision rather than keeping a duplicate implementation — are canonical for humans and coding agents alike, and are linked rather than restated here. [`AGENTS.md`](AGENTS.md#family-wide-engineering-principles) carries what they mean for this crate, alongside the Rust/core invariants that are specific to it.

## WebAssembly

**`wasm_activation`** and **`pkg/`** remain in the **NEAT-AI** repo on `Develop` — not in this repository.

### wasm64 (Memory64) bundle — dual-ship, Issue #541

Every push to `Develop` publishes **two** bundles on the per-commit
`wasm-bundle-<sha>` Release:

| Asset | Target | Role |
|-------|--------|------|
| `wasm_activation-wasm64-pkg.tar.gz` | `wasm64-unknown-unknown` | Genuine Memory64 `(memory i64 …)` build — **the pin new `neatCore.rev` revisions take**. Linear memory grows past the wasm32 65536-page (4 GiB) ceiling. |
| `wasm_activation-pkg.tar.gz` | `wasm32-unknown-unknown` | Unchanged wasm32 build, retained as the rollback window until NEAT-AI's Memory64 loader lands. |

Each carries its own `.sha256` sidecar and a CycloneDX SBOM resolved against
its own target triple, and both are covered by the build-provenance attestation.

The July 2026 spike recorded the production `wasm-bindgen` path as a wasm64
**NO-GO**. That was **CLI skew, not a permanent gap**: CLI `0.2.108` exited 0
while stripping the bindings, and CLI ≥ `0.2.120` ships Memory64 codegen
([wasm-bindgen#5004](https://github.com/wasm-bindgen/wasm-bindgen/pull/5004)).
Re-measured **2026-08-14** against CLI `0.2.127` — the production path emits the
full activation/backprop surface. See
[`docs/research/wasm64-lane-b-build-lane-feasibility.md`](docs/research/wasm64-lane-b-build-lane-feasibility.md).

This does **not** fix V8 exit-133 JS-heap aborts: that ceiling is the JS heap,
not WASM linear memory, and `--max-old-space-size` remains its lever (lane (a),
Issue #296).

A second check of both bundles runs without Deno: `wasm-bundle-check/` loads
them in wasmtime, in pull-request CI and before every publish, beside the Deno
checks, and either one can refuse the bundle. It reads the generated glue but
never runs it. What it covers, what it cannot see and why both run is in
[`docs/research/wasm-bundle-check-without-deno.md`](docs/research/wasm-bundle-check-without-deno.md).

```mermaid
flowchart TD
    S["neat-core sources<br/>cfg(target_family = &quot;wasm&quot;)"] --> A["wasm-pack<br/>wasm32"]
    S --> B["cargo +nightly -Z build-std<br/>wasm64 (Tier 3)"]
    B --> C["wasm-bindgen CLI<br/>pinned = Cargo.lock"]
    A --> G1["check_wasm64_bundle.ts<br/>memory type + export surface"]
    C --> G1
    G1 --> G2["check_wasm_arch_parity.ts<br/>bit-identical f32/f64"]
    G2 --> G3["wasm-bundle-check<br/>wasmtime, no Deno"]
    G3 --> R["Release wasm-bundle-&lt;sha&gt;<br/>wasm64 = pin · wasm32 = rollback"]
```

Building locally:

```bash
# wasm32 (needs wasm-pack)
./scripts/build-wasm-bundle.sh --arch wasm32 --rev "$(git rev-parse HEAD)"

# wasm64 (needs nightly + rust-src + the wasm-bindgen CLI matching Cargo.lock)
rustup toolchain install nightly --profile minimal --component rust-src
./scripts/build-wasm-bundle.sh --arch wasm64 --rev "$(git rev-parse HEAD)" \
  --out wasm_activation-wasm64-pkg.tar.gz
```

Both invocations gate the built `pkg/` before packaging, so a stripped glue or
a wrong-arch memory type fails the build instead of shipping.

## Training-data offload (WASM linear memory) — removed, Issue #415

wasm64 milestone #295, lane (c) — Issue #298 — shipped a `wasm_dataset` module
that held the large numeric training arrays in neat-core's own linear memory,
handing JS a `u32` handle instead of the bytes. The `Learn.ts` adoption that
would have consumed it was never done: the milestone and its upstream adoption
issue both closed with the seven `training_data_*` exports unbound, so the module
was **removed as dead code in Issue #415**. Nothing in NEAT-AI or
NEAT-AI-scorer referenced it.

The performance work it carried lives on independently: the flat batched scoring
path (Issue #386, [below](#flat-record-input-issue-386)) is the contract any
future offload lane would drive, and lane (a)'s finding stands — the ~4 GB Learn
ceiling is the **V8 JS heap** (exit-133 / "Reached heap limit"), not WASM linear
memory. Re-adopting the offload means re-landing the module against a live
consumer, not resurrecting an unbound export surface.

Lane (d) — Issue #299 — verifies the downstream adoption end-to-end: the
production trainer's launch script injects a **RAM-aware**
`--v8-flags=--max-old-space-size` (sized by its memory-budget helper, floored
safely below the 8 GB tier) and fails **loud** on a V8 heap abort (exit 133);
see
[`docs/research/wasm64-lane-d-learn-wiring-verification.md`](docs/research/wasm64-lane-d-learn-wiring-verification.md).

## Layout

| Path | Role |
|------|------|
| `neat-core/` | Shared computation library; **140+** unit tests in `src/**/*.rs` plus integration tests in `neat-core/tests/` (>350 total). |
| `Cargo.toml` | Virtual workspace root; `[workspace.package]` holds semver for release automation. |
| `RELEASING.md` | Single source of truth for the versioning/release policy (Issue #251) — semver, what counts as breaking, and `v<version>` tags/releases on `Develop`. |
| `deny.toml` | `cargo deny` (licences, advisories, bans). The `[bans]` wrappers bound the unmaintained `winapi ← page_size ← criterion`, `tinytemplate ← criterion` and `alloca ← criterion` chains to their one dev-dependency path — see [Orphaned transitive crates](SECURITY.md#orphaned-transitive-crates-issues-676-677-720); `neat-core/tests/cargo_orphan_containment.rs` is the gate that fails if the policy or the chain changes. |
| `neat-core/benches/` | Opt-in Criterion harnesses: `hot_paths` (core hot paths) and `parallel_scoring` (data-parallel scoring, needs `--features parallel`); see `neat-core/benches/README.md`. |
| `scripts/runlib.sh` | Canonical build → install → clean helper for the NEAT-AI Rust siblings (Issue #680). It lives here and is copied byte-for-byte downstream — see [Canonical `runlib.sh`](#canonical-runlibsh-issue-680). Gated by `tests/scripts/runlib.bats`. |
| `scripts/family-pins.sh` | Canonical helper that moves a consumer's NEAT-AI family git-tag pins to the latest release (Issue #681). It lives here and is copied byte-for-byte downstream — see [Canonical `family-pins.sh`](#canonical-family-pinssh-issue-681). Gated by `tests/scripts/family_pins.bats`. |
| `scripts/auto-version.sh` | Canonical crate-version bumper so unattended machines rebuild, with a changed-paths mode (`--base-ref`, exit 0/1/2) for Backpropagation and Lamarck (Issue #1001) — see [Canonical family scripts](#canonical-family-scripts-issue-1001). Gated by `tests/scripts/auto_version.bats`. |
| `scripts/spell-check.sh` | Canonical local codespell preflight (Issue #1001) — see [Canonical family scripts](#canonical-family-scripts-issue-1001). Gated by `tests/scripts/spell_check.bats`. |
| `scripts/test-build-cleanup.sh` | Canonical build-cleanup harness (Issue #1001) — see [Canonical family scripts](#canonical-family-scripts-issue-1001). Runs in the sibling, so it has no gate here beyond CI's shellcheck and `bash -n` over `scripts/`. |
| `scripts/check-deno-pin.sh` | Canonical Deno-pin check for workflows and composite actions (Issue #1059) — see [Canonical family scripts](#canonical-family-scripts-issue-1001). Gated by `tests/scripts/workflow_deno_version_pin.bats`. |
| `scripts/lockfile-freshness.sh` | Lockfile-freshness gate and re-lock (Issue #695). `--check` fails when any committed `Cargo.lock` no longer resolves against the manifest beside it; `--update` re-locks them, which is what the CI `version-increment` job runs after its version bump so the lockfiles outside the root workspace stop naming a superseded `neat-core`. Both modes sweep every `Cargo.lock` in the tree, so a third lockfile is covered without being wired in by hand. Gated by `tests/scripts/lockfile_freshness.bats`. |
| `quality.sh` | Local gate (fmt, clippy, tests, doc, deny, bats). `bats` is required, not optional: it is the only gate that *runs* the shell scripts (`bash -n` and shellcheck only read them), so a missing binary — or a missing/empty `tests/scripts` suite — fails the run rather than warning and continuing (Issue #631). Install with `brew install bats-core` or `sudo apt-get install -y bats`. |
| `.github/workflows/ci.yml` | CI gate. Runs on **pull requests** and `workflow_dispatch` only — `Develop` is PR-only, so a push to it is the merge of an already-gated PR and re-running there duplicated the gating run (Issue #580). On pull requests the `quality` job — the full PR pipeline — runs the lint gate (`cargo clippy -D warnings`), which compiles the workspace; the `rust-gates` job carries the same lint gate plus the explicit compile/syntax gate (`cargo check --all-targets`) and is skipped on PRs rather than compiling the workspace twice (Issue #337), leaving `workflow_dispatch` as its on-demand lane. |
| `.github/actions/` | The composite actions the whole family runs, each pinned by its callers to a commit here: `markdown-lint` (Issue #1060) and `bot-push`, which commits a bot job's changes and pushes them to a pull request's branch with the [push App's short-lived token](SECURITY.md#bot-push-credential) (Issue #1105). |
| `bump-deps.sh` | Cargo dep refresh + advisory scan (`cargo deny check advisories`, falling back to `cargo audit`) + native/WASM build ([Vibe Coder](#glossary-vibe-coder) hook). Exits non-zero only when the tree it produced must not be kept — see [Dependency updates](#dependency-updates-two-channels). |
| `.github/dependabot.yml` | Weekly Cargo **version-updates** channel for all three lockfiles (7-day `cooldown`, 10-PR limit) — see [Dependency updates](#dependency-updates-two-channels). |
| `deno.json` | Deno/JSR supply-chain config (Issue #603): a 24h `minimumDependencyAge` release-age quarantine for external JSR/npm specifiers (internal `@stsoftware/*` scopes excluded, they bump at 0h), a **frozen** `deno.lock`, and the `imports` map holding the pinned version of every JSR dependency the `.ts` gates use (Issue #646) — see [JSR (Deno) dependencies](#jsr-deno-dependencies). |
| `.github/workflows/family-dry.yml` | Weekly run of the three ownership checks and `check-family-script-copies.sh` against every sibling's `Develop` (Issue #1104). Fails when a sibling keeps or regains its own copy of shared code. Read-only. |
| `.github/workflows/deno-outdated.yml` | Weekly JSR/Deno dependency-update PR (Issue #646) — `deno outdated --update --latest` under the `deno.json` quarantine, verified against the frozen lockfile before the PR is opened. The Deno counterpart of `upgrade-dependencies.yml`. |
| `.github/workflows/cargo-advisory-tracking.yml`, `.github/workflows/deno-audit.yml` | Weekly, each keeps one open issue per known advisory in the committed `Cargo.lock` files and in `deno.lock`, and closes it once the advisory no longer applies. `deno-audit.yml` also audits `deno.lock` on every pull request. |
| `.github/scripts/ensure-ubuntu-security-floors.sh` | Brings a runner's Ubuntu packages up to their security fixes before a job that holds a write token does anything else. Copied unchanged from stSoftwareAU/VibeCoder, which raises an issue here when it has a newer one. |
| `.github/actions/semgrep/` | The family's one Semgrep scan and version (Issue #1106). Each repository's `semgrep.yml` runs it, pinned to a commit here, so raising the version is one change in this file. |
| `.github/actions/gitleaks/` | The family's one scan for leaked secrets, and its one gitleaks version (Issue #1116). Each repository's workflow runs it, pinned to a commit here. The allow-list stays in the repository and must keep `useDefault = true` under `[extend]`: without it gitleaks has no rules, and the action fails. |
| `deno.lock` | Committed integrity pin for every JSR dependency the `.ts` gates import. Frozen: `deno check`/`deno test` fail rather than re-resolve a floating range. |
| `tests/scripts/` | `bats` suites for shell helpers (e.g. `bump-deps.sh`) and for the CI workflow contracts. Shared assertions live in `tests/scripts/helpers.bash` (loaded with `load helpers`, unit-tested by `helpers_shared.bats`) — put a new assertion there rather than copying it between suites (Issue #477). Any suite that parses YAML must `load helpers`, which is what makes `import yaml` work everywhere (next row). |
| `tests/scripts/lib/yaml_fallback/` | Vendored YAML subset parser, used **only** when `import yaml` fails (Issue #642). The workflow-contract suites parse YAML with PyYAML, which the unattended worker container's python3 does not ship: 121 of 535 tests failed with `ModuleNotFoundError` instead of running, and `./quality.sh` never reached its later stages. `helpers.bash` puts this directory on `PYTHONPATH` when PyYAML is missing — loudly, on stderr — so the assertions are still *made* rather than skipped; where PyYAML is installed (CI included) it is still what parses. `yaml_fallback.bats` pins the parser against PyYAML — over every YAML file in the repository, and over a corpus of constructs the workflows here do not yet contain — so a divergence fails the suite; on CI, where PyYAML is the oracle, that sweep fails rather than skips if PyYAML ever goes missing. |
| `.gitleaks.toml` | What this repository's secret scan lets through. |
| `LICENSE` | Inherited from NEAT-AI `Develop`. |

## Build

```bash
export RUSTFLAGS="-D warnings"
cargo test --workspace
# or full gate:
./quality.sh
# opt-in performance benchmarks (not part of the test gate):
cargo bench -p neat-core --bench hot_paths
```

The committed TypeScript helpers under `tests/` carry their own basic-validity
gate (Issue #307): `./scripts/typescript-check.sh` type-checks every `.ts` file
with `deno check`. It runs inside `./quality.sh` and as the CI `typescript-gate`
job on every push and pull request, so a syntax or type error fails the build.
It requires [Deno](https://docs.deno.com/runtime/getting_started/installation/).

Style is gated beside it (Issue #647): the same `typescript-gate` job and the
same `./quality.sh` run `deno lint` and `deno fmt --check`, so an unformatted or
lint-broken helper cannot land either. `fmt.include` in `deno.json` gives the
formatter JavaScript and TypeScript only: Markdown keeps its single
implementation owner in the `markdown-lint` workflow's markdownlint-cli2, and
two formatters never fight over the same file. The top-level `exclude` drops the
generated wasm-pack output under `neat-core/wasm_activation/pkg/`, which
`.gitignore` does not cover, so a local bundle build does not redden the gate
with code nobody wrote. Fix a formatting failure with `deno fmt`.

Markdown follows the same rule from the other side (Issue #728):
`.markdownlint-cli2.jsonc` sets `"gitignore": true`, so the `markdown-lint`
workflow lints a fresh checkout and a local run lints the same set — tracked
files. Without it, a tool cache written into the worktree (the `graft/`
code-graph mirror is one generated Markdown file per source file) was linted
locally and never in CI, leaving the gate red on an untouched default branch
while every PR run stayed green. markdownlint-cli2 reads `.gitignore` only, never
`.git/info/exclude`, so anything that must be out of scope belongs in the
committed `.gitignore`. `tests/scripts/markdown_lint_workflow.bats` also asserts
the run still covers every tracked Markdown file the config does not explicitly
ignore, so the narrowing cannot quietly swallow a real file. `.codespellrc`
carries the same cache in its `skip` list for the same reason, with
`tests/scripts/codespell_config.bats` proving it still catches a misspelling in
a file that is in scope.

### Build profiles (Issue #546)

Fleet build-profile decision: **dev builds compile as fast as possible;
release builds produce the most optimised artefact possible and compile time
is irrelevant.** Stable Rust only — no nightly, no `-Zthreads`, no Cranelift.
The root `Cargo.toml` carries both profiles workspace-wide:

| Profile | Settings | Why |
|---------|----------|-----|
| `[profile.dev]` | `debug = "line-tables-only"` (plus cargo's defaults: `opt-level = 0`, incremental on) | Keeps panic and backtrace `file:line`, drops the rest of the DWARF. Measured here: rebuild after a one-line edit **1.87s → 1.50s**, clean `cargo build --workspace --all-targets` **8.37s → 6.72s**, `target/debug` **1.4G → 1.1G**. |
| `[profile.release]` | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1` | One codegen unit per crate with fat LTO across the whole graph — the most optimised artefact, whatever it costs to compile. |

**Cargo profiles come from the crate being built.** `neat-core` is a library, so
its `[profile.*]` tables govern only this workspace's own tests, benches and
`cargo build --release` — they never reach a consumer. Every binary crate
downstream (the scorer, the Lamarck and backpropagation consumers, the private
trainer) must carry the same release settings in its own manifest, or it links
`neat-core` unoptimised no matter what is written here.

```mermaid
flowchart LR
    P["root Cargo.toml<br/>[profile.dev] + [profile.release]"] --> W["this workspace's builds<br/>tests, benches, release"]
    P -. "never inherited" .-> C["consumer binary crate"]
    C --> O["consumer's own [profile.release]<br/>+ its own target-cpu choice"]
```

**`-C target-cpu=native` is consumer-owned and deliberately absent here.**
Recommended for a binary built and run on the same host (the fleet pattern:
`cargo build --release` on the machine that runs the artefact); never for a
published crate and never for the `wasm32`/`wasm64` bundles, which must stay
portable. Stable Cargo has no per-profile rustflags, so a consumer sets it in
its own `.cargo/config.toml` under a target-scoped key —
`[target.'cfg(not(target_arch = "wasm32"))'] rustflags = ["-C", "target-cpu=native"]`
— or in the build invocation's `RUSTFLAGS`; note that an exported `RUSTFLAGS`
**replaces** config rustflags entirely rather than adding to them.

`tests/scripts/rust_build_profiles.bats` is the gate: it asserts the manifest's
values and then splices the live `[profile.*]` tables into a throwaway crate to
check the flags **cargo itself** passes rustc (`-C debuginfo=line-tables-only`;
`-C opt-level=3 -C lto=fat -C codegen-units=1`), and fails if any build input
under `.cargo/`, `scripts/` or `.github/workflows/` pins `target-cpu=native`.

### Canonical `runlib.sh` (Issue #680)

`scripts/runlib.sh` is the one build → install → clean helper the NEAT-AI Rust
siblings run, and it lives **here**. Every sibling copies this file
byte-for-byte into its own `scripts/runlib.sh`, together with the adjacent
`scripts/cargo-build-cleanup.sh`; behaviour changes are made on
`Develop` in this repository and re-copied outward, never edited downstream. A
downstream edit forks the contract silently — the next copy overwrites it, and
the divergence surfaces only when a fleet host installs the wrong artefact.

Run it as a subprocess from a sibling's repository root and take the path off
stdout:

```bash
artefact="$(./scripts/runlib.sh)"   # stdout is the installed path, and nothing else
```

It is also sourceable (`. scripts/runlib.sh` then `runlib_install`), but
sourcing applies `set -euo pipefail` to the calling shell, prepends
`$CARGO_HOME/bin` to its `PATH`, clears any `EXIT`/`INT`/`TERM` trap the caller
had set, and turns any failure into an `exit` of that shell rather than a
return — the subprocess form above is the contract.

A caller that runs `cargo` **itself** — `cargo run --example …` inline in a
checkout, say — cannot use install mode, and needs the gate rather than a
build. `--toolchain-only` (Issue #701) is that entry point:

```bash
set -euo pipefail                   # a failed gate must stop the caller, not
                                    # read as "no override needed"
override="$(./scripts/runlib.sh --toolchain-only)"
[[ -z "$override" ]] || export RUSTUP_TOOLCHAIN="$override"
cargo run --release --example generate_snapshot
```

It runs the same chain install mode runs — the rustup bootstrap, the
unrunnable-`rustc` repair, the resolved dependency graph and the toolchain gate
— builds nothing, installs nothing, and prints **only** the override toolchain
the gate selected on stdout: a bare name such as `1.93.1`, or an empty line
when the active toolchain already satisfies the requirement. Every gate
diagnostic goes to stderr, so that stdout is safe to export verbatim. The
already-installed skip is never consulted — it answers "is the artefact
current?", and a caller running its own cargo needs a good toolchain whatever
the stamp says. Failures exit non-zero with install mode's own stderr messages;
any **other** argument exits `2` with a one-line usage on stderr, having run no
`cargo` at all, so a stale copy downstream cannot silently run a full build for
a caller that asked only for the gate. Sourced, the same mode is
`runlib_ensure_toolchain`.

| Step | Behaviour |
|------|-----------|
| Resolve | The single workspace member — the root crate, or the one `[workspace] members` entry — via `cargo metadata --no-deps`. Zero members, or more than one, fails loud. The skip below must decide without running cargo at all, so it reads the crate name, version and declared target shape straight from the manifests. Anything it cannot read unambiguously — a globbed `members` entry, a `crate-type` array split over several lines, `[[bin]]` tables that name only other binaries (cargo may still autodiscover one named after the package beside them), or `autobins` — makes it decline outright and fall through to `cargo metadata`, which is always the authority. A `[[bin]]` table that names the crate *is* unambiguous and is read, whether it stands alone or beside other tables, so both common sibling shapes — a CLI plus a cdylib, and a CLI plus bench binaries — skip with no cargo call at all. Declining is the safe direction: a target the reader failed to notice would otherwise let a half-installed crate report itself complete. |
| Skip | With every artefact the crate's shape calls for present, and `.<crate>.version` matching the crate semver beside each, it runs **no** `cargo` command and prints `[<crate>] already installed v<x>` on stderr, plus any abandoned-output cleanup log. The whole shape is checked, so a crate shipping both a bin and a cdylib does not report "already installed" once one half has been removed. There is no force flag: delete the stamp to force a rebuild. |
| Gate | Once a rebuild is due, the toolchain is checked against the **highest `rust-version` in the resolved dependency graph** — the crate's own included. At or above it the build proceeds with no `rustup` call; below it the toolchain is updated, or an exact-version toolchain installed and overridden for this run, and only then does it fail loud. See the gate table below. |
| Install | The bin target named after the crate to `$CARGO_HOME/bin/<crate>`; a `cdylib` target to `$CARGO_HOME/lib/lib<crate>.{so,dylib}` — both with `-` → `_` in the crate name. A crate carrying both installs both. The installed names come from the **crate**, never from the cargo target name, so a crate whose `[lib] name` differs from its package name is not installed under one name and looked up under another. `CARGO_HOME` defaults to `~/.cargo`. |
| Stamp | `.<crate>.version` is written beside every installed artefact, and written **last** — until it exists, a half-finished install still reads as "needs building". |
| Clean | The canonical `scripts/cargo-build-cleanup.sh` routes default builds into unique `.rust-build-targets/run-*/target` directories and reclaims them after success, failure or interruption. It logs reclaimed bytes (`du -sk`) or the reason for preserving output. An inherited kernel lock protects active descendants even after the parent is killed. A later invocation, including the already-installed fast path, reclaims at most 32 abandoned runs. Caller targets (`CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR`), Cargo-configured shared targets and unmarked legacy `target/` directories are preserved, even inside the checkout. Installed artefacts, toolchains, data and checkpoints are outside the cleanup scope. |
| Fail | Any failure reclaims owned scratch output, leaves the installed artefacts and their stamps untouched, and exits non-zero. Every artefact is staged beside its destination and moved into place only once all of them are ready; the binary it replaces is held aside until the library is in place too, and restored if that step fails, so a cdylib that fails to build — or to sign on macOS — cannot leave the new binary installed beside the old library. An install is confirmed rather than assumed: a directory sitting at an install path is refused instead of being moved into, and every commit is checked to have produced a regular file. |

Direct build and run scripts use the same lifecycle without replacing their own
traps:

```bash
bash scripts/cargo-build-cleanup.sh "$PWD" -- cargo test --workspace
```

An enclosing script can source the helper and call
`cargo_build_cleanup_init "$PWD"` once, then retain `CARGO_TARGET_DIR` through
all build and run commands. Callers with existing traps should use the command
wrapper. The helper uses `flock`, or Perl's kernel locking on macOS. If neither
is available, it logs a skip and preserves the configured target. Copy both
canonical files together when updating downstream repositories.

It needs `cargo`, `rustc` and `jq` on the host; `jq` is what reads
`cargo metadata` and `rustc` is what the toolchain gate reads. `rustup` is not
a precondition, so a distro-packaged toolchain is fine — it is invoked only
where the toolchain is missing or too old for the graph (see the gate below),
and never to replace a toolchain that already satisfies it. The bootstrap path
below additionally needs `curl`, `mktemp` and `sha256sum` (or `shasum`) — each
is checked by name before anything is fetched, so a missing one reads as the
missing tool rather than as a network failure.

With **no `rustc` at all** the toolchain is bootstrapped rather than demanded
(Issue #699): the script downloads the pinned `rustup-init` for the detected
host target over `--proto "=https" --tlsv1.2`, and executes it — as
`-y --no-modify-path --profile minimal` — only once its SHA-256 matches the
digest inlined in the script for that target. It is never
`curl https://sh.rustup.rs | sh`: that runs whatever the distribution point
served, and what it installs then compiles every `build.rs` in the dependency
graph. The bootstrap fails **closed** — an unknown host target, no pinned
digest for it, no `sha256sum`/`shasum`, a failed download, or a digest mismatch
each exit non-zero with one stderr line naming the cause (the mismatch names
the URL and both digests), having executed nothing; a toolchain still missing
afterwards exits non-zero naming <https://rustup.rs>. The download lands in a
`mktemp -d` the cleanup trap reaps, no shell rc file is edited — the new
toolchain reaches the run through `PATH` alone — and with `rustc` present
nothing is downloaded at all. To bump rustup, change `_RUNLIB_RUSTUP_VERSION`
and every digest in `_runlib_pinned_rustup_digest` together: they are one pin.

The one thing it deliberately does **not** do is edit `RUSTFLAGS`: the caller's
value reaches `cargo` unchanged and it sets no defaults of its own, so
`-C target-cpu=native` stays consumer-owned exactly as above.

The **toolchain gate** (Issue #700) runs on the build path only — a matching
stamp still runs no `cargo`, no `rustc` and no `rustup` at all. The required
version is the **highest `rust-version` across the crate's resolved dependency
graph** (`cargo metadata --filter-platform <host>`), the crate's own included:
the crate manifest alone could not catch what stopped a Discovery build —
`serial_test@4.0.1 requires rustc 1.93.1` with no family crate declaring
`rust-version` at all. Two-part values such as `1.85` compare as `1.85.0`.

**The family floor (Issue #747).** The requirement is never lower than
`_RUNLIB_FAMILY_MIN_RUST_DEFAULT` (currently **1.99**), whatever the graph
declares. The gate can only enforce a version something declares, and
NEAT-AI-Discovery#2395 proved that is not enough. A std API stable from 1.95,
in a graph whose highest declared `rust-version` was 1.93.1, passed every
host on 1.93/1.94 into a build that died with `E0658` on every fleet host.
With the floor, nothing in the family builds below it, and a host that is
older is moved forward by the gate's own `rustup` rules below, unattended. A
crate that needs more than the floor declares its own `rust-version`, and the
higher value wins, so `rust-version = "1.100"` in any sibling installs 1.100
on every host that builds it. Raise the floor here; family-sync carries it to
every sibling. Raise neat-core's own `rust-version` in the root `Cargo.toml`
with it — the crate declares the floor too (Issue #749), and
`tests/scripts/rust_version_floor.bats` fails while the two differ.
`RUNLIB_FAMILY_MIN_RUST` overrides it for tests and must be a plain version.

**An `E0658` build is healed once (Issue #747).** When `cargo build` fails
with `error[E0658]` (an API newer than the active stable compiler) on an
unpinned or channel-pinned crate, the script runs `rustup update <channel>`
and retries the build **once**, then tells you which `rust-version` to
declare. A second `E0658` exits non-zero. An exact pin, a gate override or a
nightly toolchain is never moved. Those exit non-zero naming the bump, which
is a `rust-toolchain.toml` `channel` plus a matching `rust-version`. Any other
build failure keeps cargo's own exit status, apart from the one retry below.

**A lost crate source is retried once (NEAT-AI#4674).** Cargo's
`could not parse/generate dep info` error names a `.d` file that is usually
still there. What vanished is a directory cargo resolves beside it, in practice
the crate's own source under `$CARGO_HOME`, deleted while the build was
compiling it. The script runs the same build once more in the same target
directory, so the sources are fetched again and finished crates are reused.
There is one retry per run. If it fails too, the script exits with cargo's own
status. Other failures do not get this retry.

| Active `rustc` vs the requirement | What happens |
|------|------|
| At or above it | Passes. No `rustup` call, and never a downgrade. |
| Below it, no `rustup` on `PATH` | Exits non-zero naming the required version and <https://rustup.rs>. A distro toolchain is never replaced. |
| Below it, crate unpinned | `rustup update stable`, then re-reads `rustc`; still below exits non-zero naming the version and <https://rustup.rs>. |
| Below it, crate pinned to a **channel** (`stable`, `nightly`, `nightly-2025-06-01`, or a two-part `1.93`) | `rustup update <channel>` — a moving pin is moved, never swapped for an exact version. Still below afterwards exits non-zero naming the version and <https://rustup.rs>. |
| Below it, **exact** pin (`1.98.0`) satisfies it | Passes — rustup's own proxies honour the pin — with one stderr line saying which toolchain is building. |
| Below it, exact pin below it too | `rustup toolchain install <required>` and a `RUSTUP_TOOLCHAIN` override passed to **that one `cargo build`** (never exported, so a sourced caller's shell is untouched), with one stderr line naming the pin, the requirement and `rust-toolchain.toml` as the file to bump. The pin file is a repository commit and is left untouched. |

A `rustc` that cannot run at all is repaired before the metadata calls rather
than at the gate — a rustup proxy whose pinned toolchain is not installed
cannot run `cargo` either — by installing the pin, or by `rustup default
stable` when unpinned; with no `rustup` the unreadable version still fails
loud. Every value handed to `rustup` (the pin, the required version) is
validated against `^[A-Za-z0-9][A-Za-z0-9._+-]*$` first: `rust-toolchain.toml`
and `cargo metadata` are repository input, not shell. The selected override is
recorded in `_RUNLIB_TOOLCHAIN_OVERRIDE` (empty when none); install mode prints
only the artefact path on stdout, `--toolchain-only` prints only that override,
and every gate diagnostic goes to stderr.

```mermaid
flowchart TD
    A["runlib.sh, from the repository root"] --> Z{"argument"}
    Z -- "neither of the two below" --> Y["one-line usage on stderr,<br/>exit 2, no cargo call"]
    Z -- "none (install mode)" --> B{"artefact and stamp match<br/>the crate semver?"}
    Z -- "--toolchain-only" --> T{"rustc on PATH?"}
    B -- "yes" --> C["one stderr line: already installed<br/>print the path, run no cargo"]
    B -- "no" --> T
    T -- "no" --> U["download the pinned rustup-init<br/>for the host target"]
    U --> V{"SHA-256 matches<br/>the inlined digest?"}
    V -- "no, or no target, digest tool<br/>or download at all" --> F
    V -- "yes" --> W["rustup-init -y --no-modify-path<br/>--profile minimal, then PATH"]
    W --> R
    T -- "yes" --> R["rustc runnable? if not, rustup<br/>installs the pin, or selects stable"]
    R --> D["cargo metadata --no-deps:<br/>the single member and its manifest"]
    D --> K{"install mode, and the shape is<br/>complete and stamped at this version?"}
    K -- "yes" --> C
    K -- "no, or --toolchain-only" --> M["cargo metadata --filter-platform:<br/>required = highest rust-version<br/>in the resolved graph"]
    M --> N{"active rustc<br/>&gt;= required?"}
    N -- "yes, or an exact pin satisfies it" --> S{"which mode?"}
    N -- "no, no rustup" --> F
    N -- "no, unpinned or a channel pin" --> O["rustup update stable, or update<br/>the pinned channel; re-read rustc"]
    N -- "no, exact pin below it too" --> P["rustup toolchain install required,<br/>record the RUSTUP_TOOLCHAIN override,<br/>one stderr line"]
    O --> Q{"&gt;= required?"}
    Q -- "yes" --> S
    Q -- "no" --> F
    P --> S
    S -- "--toolchain-only" --> X["print the override name or an<br/>empty line; build and install nothing"]
    S -- "install" --> E["cargo build --release,<br/>retried once after E0658<br/>or a lost crate source"]
    E -- "fails or an artefact is missing" --> F["reclaim owned scratch, keep the old<br/>artefact and stamp, exit non-zero"]
    E -- "succeeds" --> G["stage every artefact,<br/>then move them all into CARGO_HOME"]
    G --> H["write the version stamps last"]
    H --> I["reclaim owned scratch,<br/>report the bytes freed"]
    I --> J["print the installed path"]
```

`tests/scripts/runlib.bats` is the gate. It runs the real script against fixture
crates with a `cargo` shim on `PATH`, so the skip, the rebuild triggers, the bin
/ cdylib / both shapes, the failure path and owned-output reclamation are asserted
as observable outcomes — the shim records every invocation, which is what makes
"runs no `cargo` command" an assertion rather than an inference. The `rustup`
and `rustc` shims record theirs the same way, so "no `rustup` call on a pass",
"exactly `toolchain install <required>` on a pin below the requirement" and the
`RUSTUP_TOOLCHAIN` override the `cargo` shim saw are assertions over logs. The
rustup bootstrap is covered the same way and without a network: a `curl` shim serves a
*fake* `rustup-init` that writes a marker when executed, so "the unverified
download is never executed" is asserted by that marker's absence.

### Canonical `family-pins.sh` (Issue #681)

`scripts/family-pins.sh` is the other file every NEAT-AI family repository
copies byte-for-byte, and it lives **here** under the same copy contract as
`runlib.sh`: behaviour changes are made on `Develop` in this repository and
re-copied outward, never edited downstream.

Run it from a consumer's repository root, in that consumer's own PR — that is
the only way a pin moves, and running it on every PR is what keeps the family
on current versions:

```bash
./scripts/family-pins.sh
```

It reads the root manifest and every `[workspace] members` manifest (or the
manifests named with `--manifest`), finds each dependency declared as
`{ git = "https://github.com/stSoftwareAU/NEAT-AI-<x>", tag = "v<semver>" }`,
or on `NEAT-AI` itself — the inline form and the `[dependencies.<name>]` table
form both — resolves that repository's newest **released**
`v<major>.<minor>.<patch>` tag with `git ls-remote --tags` (the family
repositories are public, so no credential is needed), rewrites the pin when the remote carries a newer release, and runs
`cargo update --workspace` once so `Cargo.lock` follows and every other package
stays where it is. One stderr line is printed per pin moved and nothing is
written to stdout.

A workflow that bumps crates another way passes its old lockfile to
`./scripts/family-pins.sh --hold-fresh <old Cargo.lock>`, which applies the same
24-hour hold to whatever that bump newly locked and fails when it cannot.

| Property | Behaviour |
|----------|-----------|
| Idempotent | A pin already on the newest release is left byte-for-byte alone; the run exits 0 having run no `cargo` command at all. |
| Holds fresh crates, never the family | A crates.io version the move newly locks is held at the newest one that has been public for 24 hours (`VIBE_BUMP_QUARANTINE_HOURS`). Family pins have no wait. When the new family release itself needs a younger crate, the pin still moves and a warning names it. |
| Releases only | A pre-release tag such as `v1.0.0-rc1` is never what a pin is moved onto. On an equal version triple a release supersedes a pre-release pin. |
| Fails loud | A remote that cannot be listed, a remote with no released tag, a manifest that does not come back rewritten, or a failing `cargo update` exits non-zero. A pin the reader cannot rewrite — one spread over several lines — is refused by name rather than passed over as "already current". |
| Leaves the rest alone | A dependency outside the family, a commented-out declaration, and a family dependency pinned by `rev` or `branch` are untouched. |

```mermaid
flowchart TD
    A["family-pins.sh, from the consumer repository root"] --> B["read the root manifest<br/>and every workspace member"]
    B --> C{"a family git-tag pin?"}
    C -- "no" --> D["leave the line exactly as it is"]
    C -- "yes" --> E["git ls-remote --tags:<br/>newest released v-tag"]
    E -- "remote cannot be listed" --> F["exit non-zero, pin left stale"]
    E --> G{"newer than the pin?"}
    G -- "no" --> D
    G -- "yes" --> H["rewrite the tag,<br/>one stderr line per pin moved"]
    H --> I["cargo update --workspace<br/>so Cargo.lock follows"]
```

`tests/scripts/family_pins.bats` is the gate. It runs the real script against
fixture checkouts whose family remote is a real local bare repository carrying
real `v*` tags, reached through a `url.<base>.insteadOf` rewrite, so the tag
resolution is real `git ls-remote` output rather than a mock; `cargo` is a shim
that records its invocations, which is what makes "ran `cargo update` for the
moved pin" and "ran no `cargo` command at all" assertions rather than
inferences.

The core side of the same move is in
[`RELEASING.md`](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow):
`scripts/check-downstream-consumers.sh` appends a cargo `[patch]` override to
each cloned consumer, so a consumer that pins a release is still compiled
against the candidate core.

### Canonical family scripts (Issue #1001)

Four more scripts share the copy contract of `runlib.sh` and `family-pins.sh`:
each has one home on `Develop` in this repository, is copied byte-for-byte
downstream, and is changed here, never in a sibling.

| Script | What it does | Copied by | Gate |
|--------|--------------|-----------|------|
| `scripts/auto-version.sh` | Keeps a crate version moving so unattended machines rebuild. `--print <manifest>` prints the `[package]` version; `<manifest> <base-version> [lockfile]` fails loud on a downgrade against the base branch, leaves a version already ahead alone, and bumps the patch (the manifest and, when given, that crate's own `Cargo.lock` entry) when equal. A third, changed-paths mode, `--base-ref <ref> [--check] [--lockfile <file>] <manifest> <path>...`, reads the base version from git `<ref>`, refuses a downgrade, skips when already ahead or when nothing under the `<path>...` pathspecs changed in `git diff <ref>...HEAD`, and otherwise bumps the patch (`--check` only reports); it exits 0 bumped (or would bump), 1 no bump needed, 2 usage, parse or git error or downgrade. Generic over crate: name and version come from the manifest given. | Forests, Ockham, Rebase, Refinery; Backpropagation and Lamarck use the changed-paths mode. | `tests/scripts/auto_version.bats`, the one shared test replacing each sibling's `<crate>/tests/auto_version.rs` |
| `scripts/spell-check.sh` | Local codespell preflight using the repository's own `.codespellrc`; `--root <dir>` sets the tree. Exits 1 on typos or a missing codespell. | Backpropagation, Forests, Lamarck, Ockham, scorer (Predict carries a variant). | `tests/scripts/spell_check.bats` |
| `scripts/test-build-cleanup.sh` | Harness that exercises the sibling's own `quality.sh` and `scripts/report-experiments.sh` against `scripts/cargo-build-cleanup.sh` with stubbed tools. | Forests, Lamarck. | None here: it runs in the sibling (core has neither file), beyond CI's shellcheck and `bash -n` over `scripts/`. |
| `scripts/check-deno-pin.sh` | Checks that every `denoland/setup-deno` step in `.github/workflows/` and in local composite actions (`.github/actions/*/action.yml`) reads `deno-version-file: .deno-version`, passes no inline `deno-version`, and (in a workflow job) checks the repository out first, and that `.deno-version` holds one `2.9.x` line. `--root <dir>` sweeps a checkout (default the current directory); `--pin <file> <yaml>...` checks named files. Exits 0 clean, 1 violations, 2 usage error or a sweep that found no setup-deno step. Needs python3 with PyYAML. The canonical pair includes this repository's `.deno-version` (Issue #1059); the pin remains `2.9.9`. | Expected in NEAT-AI, Examples, Explore and Refinery, refreshed on their PRs by this repository's reusable `.github/workflows/deno-pin-sync.yml`, which each calls from its own few-line `deno-pin-sync.yml`; [downstream adoption is pending](docs/research/deno-pin-adoption.md). | `tests/scripts/workflow_deno_version_pin.bats` |

```mermaid
flowchart LR
    C["NEAT-AI-core Develop:<br/>scripts/*.sh + .deno-version"] --> S["each sibling's<br/>family-sync job"]
    S --> D["byte-for-byte copy<br/>in the sibling"]
```

The README flag contract has a shared helper too: the `readme_contract` module
of `neat-cli` (`neat-cli/src/readme_contract.rs`) offers `long_flags`,
`section`, `SELF_FLAGS`, `undocumented_flags(readme, help)`,
`unknown_flags(readme, help, foreign)` and `help_text(bin, subcommands)`, which
fails loud on a non-zero `--help`. It replaces the copies of `long_flags`,
`readme_documents_every_cli_flag` and `readme_mentions_no_unknown_flags` in
Forests' and Ockham's `tests/readme_contract.rs`; each consumer keeps its own
foreign-flag list, subcommand list and charter/layout checks. Gate:
`neat-cli/tests/readme_contract.rs`.

The sibling side is done in each sibling, not here: the `family-sync` job is
each sibling's own (its workflow or sync helper lists the canonical names it
fetches from NEAT-AI-core `Develop`), so adding these names to that list,
re-copying, deleting the local variants, and Backpropagation and Lamarck
moving to the changed-paths mode of `auto-version.sh` all happen there.

Whether those cut-overs have landed is one local, read-only command run from
this repository against a workspace holding the sibling checkouts (Issue #1027):

```sh
scripts/check-family-script-copies.sh --workspace ..
```

It fails (exit 1) for every listed sibling whose expected canonical file is
missing or differs in any byte from this repository's, in the working tree or
in the committed `HEAD`; while a helper listed by `--list-retired` remains;
and for a checkout that is missing, is not a
checkout root or has no commit. Every finding is listed, not just the first.
Exit 0 means all copies match; exit 2 is a usage or dependency error. The
policy lists live once, in the script (`--list-copies`, `--list-retired`,
`--list-checkouts`), and `tests/scripts/family_script_copies.bats` builds its
synthetic workspaces from them. A pull request runs only that suite: the check
against the real siblings, together with the three ownership checks
(`check-backprop-ownership.sh`, `check-cancel-log-ownership.sh` and
`check-incumbent-scorer-ownership.sh`), runs every Monday in
`.github/workflows/family-dry.yml` against fresh `Develop` checkouts, and that
run fails when any of the four does (Issue #1104). The check does not read any
sibling's `family-sync` list.

The policy includes `.deno-version` and `scripts/check-deno-pin.sh` in the four
Deno siblings, plus the superseded standalone pin helpers. Multipurpose
workflow tests and Examples' composite action are retained. This diagnostic
reports incomplete adoption; it does not synchronise files or establish that
CI runs the checker. The [Deno adoption record](docs/research/deno-pin-adoption.md)
separates those requirements and names each sibling's remaining migration.

`.cargo/config.toml` (`target-cpu=native`) is deliberately not a canonical file
here, because this repository never pins `target-cpu=native`; see
[Build profiles](#build-profiles-issue-546).

## Cargo features

| Feature | Default | Effect |
|---------|---------|--------|
| `parallel` | off | Native-only data-parallel record scoring via `rayon` (Issue #179). Adds `CompiledNetwork::score_records_parallel_flat`, which chunks records across the rayon pool. Off by default, so the default build and the `wasm32` build pull in **no** `rayon` symbols and keep their single-thread path. |
| `test-fixtures` | off | Exposes `neat_core::fixtures` (the `neuron`, `synapse` and `typed_synapse` creature-JSON builders, Issue #999) for a consumer's tests. Enable it from `[dev-dependencies]` only. |
| `checked-gather4` | off | Restores bounds-checked indexing in the `wasm32` `gather4` scaffold helper (Issue #509). By default that helper elides the checks under the load-time `InvalidSynapseIndex` invariant — worth ~20% on the isolated kernel and ~2% on production-sized end-to-end inference, bit-identical either way. This is the A/B control and the one-flag way back out; no effect on native builds. See [`docs/research/wasm-gather4-unchecked-loads.md`](docs/research/wasm-gather4-unchecked-loads.md). |

Scoring a production-size dataset pushes many records through one [creature](#glossary-creature) — an
embarrassingly parallel workload *across records*. Both `score_records_flat`
and `score_records_parallel_flat` drive the forward pass through the **8-record
batched SIMD path** (Issue #230): records are grouped into 8s (then a 4-record group,
then a scalar tail) and forwarded through
`weighted_sum_simd_8records_unchecked` /
`weighted_sum_simd_4records_unchecked`, loading each synapse weight once and
applying it across the lanes. On the gather-bound production topology this cut single-core
scoring time by **~39%** (see `docs/archive/pr-summaries/pr-summary-230.md`).
With the `parallel` feature the throughput additionally scales with core count.

Every kernel in `neat_core::simd` ships in two forms (Issue #613). The plain
name — `weighted_sum_simd`, `weighted_sum_simd_8records`,
`weighted_sum_interleaved`, … — is a **safe** `pub fn` that validates the span
through `neat_core::simd::bounds` and **panics** if it does not hold, so no safe
caller can drive an out-of-bounds read. The `*_unchecked` twin is an `unsafe fn`
whose `# Safety` contract is the load-time `InvalidSynapseIndex` invariant; use
it only where that invariant is already held — as `CompiledNetwork`'s own
forward and scoring paths do, which is why the hot path pays nothing for the
safe half. The pre-pass is `O(end - start)` and is not free: on the committed
64-synapse bench it costs **+68%** over the unchecked kernel
(`weighted_sum_simd/single_checked` beside `weighted_sum_simd/single`), so a
downstream consumer with its own load-time validation should call the
`*_unchecked` form on its hot path.

### `CompiledNetwork` is read-only after construction (Issue #625)

The `*_unchecked` kernels above are sound in `CompiledNetwork`'s own forward and
scoring paths because `new` validated every source index at load time. That
discharge only holds while nothing can rewrite the validated values afterwards,
so **every field is private** and the state is read through borrow-only
accessors:

```rust
let net = CompiledNetwork::new(&bytes)?;

net.num_neurons();   // usize            net.num_inputs();  // usize
net.neurons();       // &[NeuronData]    net.synapses();    // &[SynapseData]
net.hot_weights();   // &[f32]           net.hot_from();    // &[u16]
net.activations();   // &[f32]
net.hint_values();   // &[f32]           net.trace_data();  // &[f32]
```

To build a network from parts already in memory — rather than from a serialised
buffer — use `CompiledNetwork::from_parts(num_inputs, neurons, synapses)`. It
runs the same validation as `new` and additionally rejects a neuron whose
`start_synapse + num_synapses` overruns the synapse table
(`NetworkError::InvalidSynapseSpan`). To change a network, rebuild it; there is
no in-place edit.

```mermaid
flowchart LR
    B[".bin buffer"] --> N["CompiledNetwork::new"]
    P["neurons + synapses"] --> F["CompiledNetwork::from_parts"]
    C["CreatureExport JSON"] --> G["compile_creature"]
    N --> V{"validate: from_index &lt; num_neurons<br/>span within synapses"}
    F --> V
    G --> V
    V -- no --> E["Err(NetworkError)"]
    V -- yes --> K["CompiledNetwork — private fields"]
    K --> R["read-only accessors"]
    K --> A["activate / scoring → *_unchecked kernels"]
```

**Consumer break.** Reads that were `net.synapses` become `net.synapses()`, and
writes are no longer expressible — the semver bump for this change is a
`0.11.x → 0.12.0` minor (major-equivalent pre-1.0). It reaches
**NEAT-AI-scorer** (reads `neurons` / `synapses` / `num_neurons` / `num_inputs`
on its GPU upload path) and **NEAT-AI-Backpropagation** (reads `activations`).
`NetworkError` also gains an `InvalidSynapseSpan` variant and `CreatureError` an
`InvalidNetwork` variant, which break an exhaustive `match` on either. The full
migration is in
[`RELEASING.md`](RELEASING.md#0120--compilednetworks-fields-are-private-issue-625).

On the exact committed production topology the native lane beats the wasm32 lane
**1.78×** per core (NEON + FMA vs `simd128` + relaxed-madd) and **4.75×** at 12
cores versus a single-threaded wasm32 creature — so where the native `rust_scorer`
is built, production per-creature scoring should use
`score_records_parallel_flat`.
See the native-vs-wasm32 decision, numbers, and the generation-end idle-core
"win zone" in [`neat-core/benches/BASELINE.md`](neat-core/benches/BASELINE.md)
(Issue #288).

Standard-[squash](#glossary-squash) neurons now sum **across records** rather than across synapses,
so their `f32` results match the per-record `activate` reference within a small
tolerance (SIMD re-association), while the sequential and parallel paths agree
bit-for-bit. Output order always matches input order.

```rust
// Off-feature / wasm: transparently runs sequentially (still batched SIMD).
let outputs = net.score_records_flat(&inputs, stride, num_outputs);

// With `--features parallel` on native: batches scored across the rayon pool,
// same results, in input order.
let outputs = net.score_records_parallel_flat(&inputs, stride, num_outputs);
```

### `HYPOT` and `HYPOTv2` squashes are removed (Issues #829, #830, #831, #832)

The `SquashType::Hypotenuse` (`HYPOT`) and `SquashType::HypotenuseV2`
(`HYPOTv2`) variants are gone from `neat-core/src/squash.rs`, completing the
removal planned under Issue #817: deprecated in `0.28.0` (Issue #829, phase 1
of the [three-phase flow](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow)),
their names rejected on JSON load in `0.31.0` (Issue #830), their compiled
networks rejected at load in `0.33.0` (Issue #831), and the variants themselves
deleted here.

- `parse_squash_name` answers `CreatureError::UnknownSquash` for `"HYPOT"` /
  `"HYPOTv2"`, and a compiled `.bin` network declaring squash code 35 or 36 is
  refused with `NetworkError::RetiredSquashCode`. Codes 35 and 36 are retired
  and never reused.
- Core does not migrate: the migration for a stored creature is NEAT-AI's
  `upgradeTwo`, which rewrites it into `SQUARE`, `SQRT` and `IDENTITY` neurons,
  because core has no exact single-neuron stand-in for a `HYPOT` over two or
  more edges.
- `SquashType::Mean` outlived them, and went the same way later (see below).

### `MEAN` squash is removed (Issues #976, #977, #978)

The `SquashType::Mean` (`MEAN`, code 37) variant is gone from
`neat-core/src/squash.rs`, completing the removal planned under Issue #975 by
the [three-phase flow](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow)
that `HYPOT` took: deprecated in `0.42.1` (Issue #976, phase 1), its name and
its compiled networks rejected on load in `0.43.0` (Issue #977, phase 2), and
the variant deleted in `0.44.0` (Issue #978, phase 3). NEAT-AI no longer offers
`MEAN` either.

- `parse_squash_name` answers `CreatureError::UnknownSquash` for `"MEAN"`, and
  a compiled `.bin` network declaring squash code 37 is refused with
  `NetworkError::RetiredSquashCode`, like codes 35 and 36.
  `squash::RETIRED_SQUASH_CODES` is the one list of retired codes (35, 36, 37);
  none is ever reused.
- The aggregate squashes are now `MINIMUM`, `MAXIMUM` and `IF`. Classify them
  with `SquashType::is_aggregate()` instead of listing them.
- The no-bias weighted-sum kernels that only `MEAN` used are gone with it:
  `simd::weighted_sum_no_bias_simd`, `simd::weighted_sum_no_bias_simd_unchecked`
  and `simd::scalar::weighted_sum_no_bias`. A caller wanting the plain sum
  passes a bias of `0.0` to `weighted_sum_simd` / `scalar::weighted_sum`.
- Core does not migrate a stored creature: use `MINIMUM`, `MAXIMUM` or a
  summing squash instead.

### Flat record input (Issue #386)

Both the input and the output of a scoring batch have a flat, contiguous
contract. Record `i`'s inputs are `inputs[i * stride .. i * stride + stride]`
and its outputs are `out[i * num_outputs .. (i + 1) * num_outputs]`. Callers
that already hold a contiguous buffer — anything reading a packed `.bin` shard,
for instance — pass it straight through,
skipping the one-heap-allocation-per-record the `&[Vec<f32>]` signature forces
(4,096 allocations for a ~40 MiB production shard). A `stride` narrower than the
network's input arity zero-fills the uncovered inputs, exactly as a short `Vec`
does.

```rust
// One contiguous buffer of records * stride values — no per-record Vec.
let outputs = net.score_records_flat(&inputs, stride, num_outputs);

// Same, into a caller-owned buffer, or across the rayon pool.
net.score_records_flat_into(&inputs, stride, num_outputs, &mut out);
let outputs = net.score_records_parallel_flat(&inputs, stride, num_outputs);
```

The flat layout is the **only** one supported. The per-record `&[Vec<f32>]`
wrappers (`score_records`, `score_records_parallel`), deprecated in `0.2.28` by
Issue #408, were **removed** in `0.3.0` (Issue #409) — a breaking change; pack
your records into one contiguous buffer and call the `_flat` entry points.
Scoring is asserted against an independent per-record reference (each record
scored on its own through `activate`) across the 8-record group boundary and
both dispatch arms by
[`tests/flat_record_scoring_parity.rs`](neat-core/tests/flat_record_scoring_parity.rs).
A malformed batch (zero `stride`, or a buffer that is not a whole number of
records) **panics** rather than silently mis-slicing every record.

```mermaid
flowchart LR
    R[records] --> S{parallel feature?}
    S -- off / wasm32 --> Q[score_records_flat<br/>sequential, batched SIMD]
    S -- on, native --> P[score_records_parallel_flat<br/>rayon chunks]
    P --> W1[worker 1<br/>own lane scratch]
    P --> Wn[worker N<br/>own lane scratch]
    subgraph B[batched forward per chunk]
        direction TB
        E8[8-record SIMD] --> E4[4-record SIMD] --> E1[scalar tail]
    end
    Q --> B
    W1 --> B
    Wn --> B
    B --> O[outputs in input order]
```

### Fused-loss record tile (Issue #530)

The `*_sum_batch_packed` functions — the fused activate + loss entry points
production scoring calls — walk forward-only records in **record-interleaved
tiles** of `loss::MSE_TILE_LANES` (`32`), not the 8 the scoring lane uses. The
interleaved kernel re-streams the network's whole synapse array once per *tile*,
so a wider tile divides per-record synapse traffic by `MSE_TILE_LANES / 8`; the
cost is a proportionally larger `mse_inter` scratch buffer, `num_neurons *
MSE_TILE_LANES * 4` bytes **per compiled network** (~528 KB on the production
creature at 32 lanes, ~132 KB at 8). Directory scoring holds one compiled
network per worker, so budget that against the worker-count RAM ceiling before
raising it.

`MSE_TILE_LANES` is a single constant, must be a non-zero multiple of 8 and at
most `simd::MAX_INTERLEAVED_LANES` (`64`) — both checked at compile time — and
every width is **bit-identical**: each lane accumulates its own
`bias + Σ w·a` in synapse order and every tier reduces in record order.
The `< MSE_TILE_LANES` remainder steps down the unchanged ladder.

```mermaid
flowchart LR
    R["packed records"] --> T{"records left"}
    T -- "&ge; MSE_TILE_LANES" --> A["R-record interleaved tile<br/>one synapse sweep per R records"]
    T -- "8..R-1" --> B["8-record interleaved tile"]
    T -- "4..7" --> C["4-record scattered group"]
    T -- "&lt; 4" --> D["scalar tail — exact activate"]
    A --> T
    B --> T
    C --> S["running f64 sum_error<br/>in record order"]
    D --> S
    A --> S
    B --> S
```

### Streaming directory MSE (Issue #538)

`mse_mean_streaming` scores a whole `.bin` training directory without loading
it into memory, so consumers stop re-implementing the chunk → packed-buffer →
`mse_sum_batch_packed` loop around this crate's MSE maths. It returns
`(mean_mse, record_count)` for
`(1/N) * Σ_records mse_record(targets, outputs)` — the same semantics as
`mse_mean_record` and NEAT-AI's `Costs.MSE` — and `(0.0, 0)` when the directory
yields no whole records, leaving the fail-loud decision to the caller. A
malformed corpus is **not** silent: a missing directory, an unreadable file, or
a trailing partial record returns `Err`.

Records are buffered into packed chunks so the fused SIMD tile above still
does the work; a record straddling a read-chunk or file boundary is carried in
a residual buffer and scored with the next chunk. `max_records` truncates both
the file list and the final chunk, so a capped scan never opens a file it
cannot use.

`mse_record` is the per-record reduction those paths share — the mean over a
record's outputs of `(target - output)^2`, accumulated in `f64`. Both scalar
MSE closures in `loss.rs` call it, and it is exported for consumers (such as a
backpropagation trace pass) that already hold activations and cannot use a
fused batch path. The SIMD tile kernels keep their own bit-parity-critical
reductions. Neither helper is on the `wasm_bindgen` export surface — they are
native-host conveniences.

```rust
use neat_core::mse_mean_streaming;

// (mean per-record MSE, records scored); `None` = the whole corpus.
let (mse, records) = mse_mean_streaming(
    &mut network,
    std::path::Path::new("./training"),
    input_size,
    num_outputs,
    /* forward_only */ true,
    /* max_records */ None,
)?;
```

Chunk boundaries decide which records land in an 8-way SIMD group, so the
result matches `mse_sum_batch_packed(all_records) / N` to floating-point
tolerance rather than bit-for-bit.

```mermaid
flowchart LR
    D["training .bin directory"] --> F["find_bin_files<br/>numeric order"]
    F --> C["for_each_read_chunk_with_mode"]
    C --> P["pending residual<br/>+ whole records → packed f32"]
    P --> M["mse_sum_batch_packed<br/>per chunk — fused SIMD"]
    M --> A["Σ per-record MSE / N"]
    P -. "cap reached" .-> T["truncate final chunk"]
    T --> A
```

### Struct-of-arrays hot synapse view (Issue #533)

The interleaved gather reads only two of `SynapseData`'s three fields, so
`CompiledNetwork` also carries a parallel **struct-of-arrays** view of them —
`hot_weights: Vec<f32>` and `hot_from: Vec<u16>`, in the same order as
`synapses`. The interleaved kernels take those two slices, streaming 6 B per
synapse instead of the struct's 8 B; `synapse_type` stays on `SynapseData` for
the aggregate/IF and single-record paths, which are unchanged. Values and
accumulation order are identical, so every result stays bit-identical.

Both views are built by `hot_synapse_soa` at every construction path
(`CompiledNetwork::new`, `CompiledNetwork::from_parts`, `compile_creature`), and
cost **+6 B per synapse per compiled network** — ~126 KB on the production
creature, cloned once per directory-scoring worker. Since Issue #625 the fields
are private, so a caller outside the crate cannot drift them at all; they are
still two vectors, so `debug_assert_hot_soa` runs at every interleaved entry
point and panics in debug builds if an in-crate edit has let them drift.

```mermaid
flowchart LR
    C["compile_creature / CompiledNetwork::new"] --> S["synapses: Vec&lt;SynapseData&gt;<br/>weight + from_index + synapse_type"]
    S --> H["hot_synapse_soa"]
    H --> W["hot_weights: Vec&lt;f32&gt;"]
    H --> F["hot_from: Vec&lt;u16&gt;"]
    W --> G["weighted_sum_interleaved::&lt;R&gt;<br/>6 B per synapse"]
    F --> G
    S --> A["aggregate / IF / single-record paths<br/>unchanged, 8 B per synapse"]
```

```bash
# Run the data-parallel scoring throughput bench (1 vs all cores).
cargo bench -p neat-core --features parallel --bench parallel_scoring

# A/B the fused-MSE tile width (edit MSE_TILE_LANES, rebuild, compare medians).
cargo bench -p neat-core --bench hot_paths -- mse_sum_production
```

### Creature JSON observation-width contract (Issue #550)

`CreatureExport` (`neat-core/src/creature.rs`) is the Rust mirror of the
TypeScript `CreatureExport` interface: top-level `input` / `output` integers,
then `neurons` and `synapses`. The two counts are the **width contract** for
the whole fleet — `input` is the observation count and `output` the target
count — and `neurons` deliberately lists only *non-input* neurons, so **`input`
cannot be re-derived from the neuron list**: lose it and the width is gone.

`input < 1` or `output < 1` is therefore never accepted anywhere in this crate.
`validate_creature_width` is the single home of the rule and every entry point
calls it:

| Entry point | `input: 0` / `output: 0` | missing key | `-1` |
|-------------|--------------------------|-------------|------|
| `parse_creature_json` | `CreatureError::InvalidInputCount { found }` / `InvalidOutputCount { found }` | `CreatureError::Json` (no `#[serde(default)]`) | `CreatureError::Json` |
| `compile_creature` | same typed error, checked **before** any other validation | — | — |
| `creature_to_json` / `creature_to_json_pretty` | same typed error — a widthless creature is never *written* | — | — |

**The rule is bounded at the top as well (Issue #622).** `input` is a *declared*
count with no backing data in the JSON, and three of the callers that trust it
go on to turn it into one owned `String` UUID per declared input —
`compile_creature`, `validate_creature_topology` (and so every `graft_*` helper)
and `cleanup_creature_with` each build that map. The other three
(`parse_creature_json` and the two serialisers) allocate nothing per input, and
take the ceiling so that a width no site can honour is never parsed in or
written back out. Sizing an allocation by
a number the payload never backed is what lets `{"input": 100000000, …}` — under
100 bytes — cost a hundred million map entries, and a large enough literal abort
the process on the allocation instead of returning. So the ceiling lives in
`validate_creature_width`, ahead of them all: a declared `input` above
`MAX_NODE_COUNT` (65 536, the widest network a `u16` source index can address)
is `CreatureError::TooManyNodes { count }`, the same typed error a creature
whose *total* node count overflows the index space already earns (Issue #177).
The ceiling is inclusive, and `count` is the declared **node** count — the
declared width plus the listed neurons, added with a saturating sum because the
declaration is untrusted — so the shared `Display` ("Creature has N nodes,
exceeding the maximum of 65536…") says the same thing whichever of the two
checks spoke. Counting the listed neurons costs nothing: they are a real vector,
already in memory. It is the *declared* width, which backs no data, that is
never walked. `output` needs no companion bound: it sizes no allocation, and the
output neurons it declares are counted from `neurons`, so an unreachable value
is already `CreatureError::OutputCountMismatch`.

`creature_validate` walks the declared width the same way but is deliberately
**not** a caller: it reports rule violations in NEAT-AI's wording rather than a
typed width error. It therefore carries the same ceiling as a rule of its own,
ahead of the walk, reading it from `oversized_detail` / `MAX_REQUEST_NEURONS` —
the one home the WASM and `prune_json` boundaries already ask (Issue #639). A
native Rust caller handing a `CreatureExport { input: 100_000_000, .. }`
straight to `creature_validate`, or to its standalone synapse half
`validate_synapse_and_memetic_rules`, is refused in bounded time with
`ValidationError` / `OTHER` carrying that boundary's wording, instead of buying
one `NeuronView` per declared input. The JSON boundaries still refuse the same
creature first, as a *malformed request* rather than a verdict — see the
boundary table in `creature_validate_json`. `MemeticExport::prune_to` — and so
`CreatureExport::prune_memetic` — answers with `()`, so a refusal has nowhere
to go without a public signature change; it is bounded the other way instead
(Issue #650). The implicit input neurons take their own index as their runtime
id, so that half of the id lookup is the identity function: `NeuronIdIndex`
stores only the listed neurons and derives the input range arithmetically. The
prune therefore costs what the payload costs, needs no ceiling of its own, and
resolves every reference exactly as it did before.

The Display text (`Must have at least one input neurons was: 0`) mirrors
NEAT-AI `src/architecture/CreatureValidate.ts` so logs line up across the TS
and Rust stacks. A valid creature round-trips `input` / `output` byte-identically
through parse → serialise (`neat-core/tests/creature_width_contract.rs`).

Consumers (NEAT-AI-scorer, -Backpropagation, -Lamarck, -Discovery and the
downstream trainers) read
the top-level counts and never re-derive them from `neurons`; a hand-built
`CreatureExport` should go through `validate_creature_width` at the boundary.

```mermaid
flowchart LR
    J["creature JSON"] --> P["parse_creature_json<br/>serde → validate_creature_width"]
    E["CreatureExport (hand-built)"] --> C["compile_creature<br/>validate_creature_width first"]
    P --> C
    E --> S["creature_to_json / _pretty<br/>validate_creature_width first"]
    P --> S
    P -. "input &lt; 1 / output &lt; 1" .-> X["Err(InvalidInputCount / InvalidOutputCount)"]
    C -. "input &lt; 1 / output &lt; 1" .-> X
    S -. "input &lt; 1 / output &lt; 1" .-> X
    P -. "input &gt; MAX_NODE_COUNT" .-> Y["Err(TooManyNodes)"]
    C -. "input &gt; MAX_NODE_COUNT" .-> Y
    S -. "input &gt; MAX_NODE_COUNT" .-> Y
```

The ceiling is what makes that check order load-bearing rather than tidy — the
width is bounded before anything is sized by it:

```mermaid
flowchart TD
    W["declared input"] --> V{"validate_creature_width<br/>1 &lt;= input &lt;= MAX_NODE_COUNT"}
    V -- "refused" --> E["Err(InvalidInputCount / TooManyNodes)<br/>O(1) — nothing allocated"]
    V -- "accepted" --> M["build the input-N UUID map<br/>at most MAX_NODE_COUNT entries"]
    M --> N{"input + neurons &lt;= MAX_NODE_COUNT"}
    N -- "no" --> T["Err(TooManyNodes)"]
    N -- "yes" --> O["compiled network"]
```

### Duplicate `(fromUUID, toUUID, type)` synapses are rejected (Issues #556, #577)

NEAT-AI's TypeScript loader keys synapses by the `(fromUUID, toUUID, type)`
triple, so a creature carrying that triple twice loses every copy but one before
it is scored. `compile_creature` used to resolve each synapse independently and
**sum** them, so the same JSON scored differently under the two engines —
observed in production as `rust_scorer` 0.356183 against `Creature.scoreDir`
0.353147.

Which copy TypeScript keeps falls out of its map insertion order, so there is
no value this crate could reproduce and no safe way to dedupe.
`validate_no_duplicate_synapses` is the single home of the rule and
`compile_creature` calls it right after `validate_creature_width`: a repeated
triple is `CreatureError::DuplicateSynapse { from_uuid, to_uuid }`, naming the
first one that repeats in declaration order. Distinct pairs that share one
endpoint — fan-out from a source, fan-in to a target — are untouched.

**The role is part of the key, and only an `IF` target may use it**
(Issue #577). An `IF` neuron keeps a sum per role, so one source may feed two of
its branches: the contribution that must apply whichever way the node branches
lands in both sums from one neuron, where it used to need an IDENTITY relay
purely to be a second distinct source. Measured on a production creature, 455
such relays had accumulated; removing 415 of them was worth **+4.96e-5** of
score for behaviour identical to 1.5e-9. Every other squash sums its inward
synapses regardless of role, so two synapses from one source there are exactly
one with the summed weight — redundancy with no meaning, rejected as
`CreatureError::TypedDuplicateSynapse { from_uuid, to_uuid }`. The two variants
are deliberately distinct: a caller can tell "you repeated yourself" from "that
target cannot mean what you wrote".

Many synapses may still carry the same role into one neuron — two `condition`
edges into an `IF` neuron are what a decision stump is built from — as long as
their sources differ (Issue #572). The wire format is unchanged: `type` is
already in the JSON, and every previously valid creature stays valid.

Consumers that assemble a `CreatureExport` in Rust rather than parsing one
should call `validate_no_duplicate_synapses` at their own boundary
(NEAT-AI-Forests already guards this itself).

```mermaid
flowchart LR
    J["creature JSON"] --> R["compile_creature"]
    R --> V["validate_no_duplicate_synapses<br/>keyed by (from, to, type)"]
    V -. "same triple twice" .-> X["Err(DuplicateSynapse)<br/>fail closed"]
    V -. "two roles, non-IF target" .-> Y["Err(TypedDuplicateSynapse)<br/>fail closed"]
    V -- "two roles, IF target" --> C["CompiledNetwork<br/>one sum per role"]
    V --> C
```

### Both endpoints of a synapse must resolve (Issue #682)

`compile_creature` resolved a synapse's **source** through the UUID map and
refused an unresolvable one with `CreatureError::UnknownSourceUuid`. Its
**destination** had no check at all: synapses are grouped by `toUUID` and read
back **per listed neuron**, so a `toUUID` naming no entry in `neurons` was never
looked up — the edge was **silently dropped** and `compile_creature` returned
`Ok` with a network one synapse smaller than the creature declared. The creature
and the network the fleet scores then disagreed with nothing saying so, in the
one function that turns a creature into that network.

The destination now earns the mirror variant,
`CreatureError::UnknownTargetUuid(String)`, raised over the whole synapse list
before the neuron walk, so it names the first offending row in **declaration
order** rather than whichever a hash map yielded. Three shapes of edge are
covered: a typo, a transposed `fromUUID`/`toUUID` pair, and an edge pointing at
an **input** neuron — `input-N` resolves as a *source* but is never a listed
neuron, so it can never be a destination. Every neighbouring route already
refused the same input loudly (`creature_validate` reports a dangling `toUUID`;
`cleanup_creature_with` has `CleanupError::UnknownEndpoint` and
`CleanupError::SynapseTargetsInput`), which is what made the compile path the
outlier. A creature whose every `toUUID` names a listed neuron — every creature
this crate and NEAT-AI emit — compiles exactly as before.

```mermaid
flowchart LR
    J["creature JSON"] --> R["compile_creature"]
    R --> S{"every toUUID a listed neuron?"}
    S -. "no — typo, transposed pair,<br/>or an input target" .-> X["Err(UnknownTargetUuid)<br/>fail loud"]
    S -- "yes" --> F{"every fromUUID resolves?"}
    F -. "no" .-> Z["Err(UnknownSourceUuid)"]
    F -- "yes" --> C["CompiledNetwork<br/>one synapse per declared edge"]
```

### One neuron per UUID (Issue #1038)

`compile_creature` maps every UUID to one node index, and it used to take each
listed neuron's `uuid` without looking. Two listed neurons sharing a UUID
therefore compiled: the later one silently took the mapping, every synapse
naming the UUID was wired to it, and both stayed listed. Every edit that walks
`neurons` by UUID then saw those synapses twice — `drop_saturated_inputs`
reported one removed synapse once per listed neuron.

A listed UUID that is already taken is now
`CreatureError::DuplicateNeuronUuid { uuid }`, naming the first repeat in
declaration order. Taken means an earlier listed neuron carries it, or it is
one of the creature's own input wire UUIDs (`input-N` with `N` below `input`,
in the spelling core writes). An input-shaped UUID past the declared width
names no observation and is not a repeat. The check runs right after the width
rule and before the duplicate-synapse rule, because a shared neuron UUID is what
makes two edges look like one. `cleanup_creature_with` already refused the same
shape (`CleanupError::DuplicateUuid`), so the compile path was the outlier. A
creature whose listed UUIDs are distinct — every creature this crate and
NEAT-AI emit — compiles exactly as before.

### Creature weights parse to the exact `f64`

`serde_json`'s **default** number parser is a fast approximation that can land
1 ULP from the `f64` a decimal literal names; the exact algorithm is behind its
opt-in `float_roundtrip` feature. JavaScript `JSON.parse` — and Rust's own
`f64::from_str` — are always exact, so without that feature the Rust engines
(Backpropagation, scorer, Lamarck) trained and scored a *slightly different
network* from the one NEAT-AI's TypeScript loaded. Unlike the duplicate-synapse
gap above, nothing failed: the number was just marginally wrong.

`neat-core` therefore builds `serde_json` with `float_roundtrip` **always on**
(`neat-core/Cargo.toml`). It is not a Cargo feature of this crate and must not
become one — a consumer that turned it off would get the silent drift back.
Round-tripping a production trainer sampler creature (24,232 synapses) is the
measure: exactly one synapse weight differed before
(`2.2985736498644322e-8` loaded as `2.298573649864432e-8`), none after, and
`parse -> serialise -> parse` is now an identity as the `creature.rs` module
docs have always claimed. The cost is ~0.7 ms on a one-off 3 MB creature load
(5.4 ms → 6.1 ms best-of-25, release build).

`neat-core/tests/creature_float_roundtrip.rs` is the gate: ten literals the
fast parser gets wrong across the exponent range, every `f64` field on the wire
(synapse weight, neuron bias, `memetic` weights and biases), the round-trip
contract, and a 4,000-value sweep asserting that the shortest-form text of
**any** finite `f64` parses back to that same `f64`. The oracles are the bit
pattern the sweep started from and `f64::from_str` — neither shares a code path
with `serde_json`.

```mermaid
flowchart LR
    J["creature JSON<br/>weight: 2.2985736498644322e-8"] --> T["TypeScript JSON.parse<br/>exact"]
    J --> R["parse_creature_json"]
    R --> F{"serde_json<br/>float_roundtrip?"}
    F -- "off (was)" --> D["…4432e-8 — 1 ULP low<br/>silent parity gap"]
    F -- "on (now)" --> E["…44322e-8 — exact"]
    T --> E
```

### Canonical IF decision trees and the graft helper (Issue #555)

`neat-core` owns the fleet's one interpretation of a decision tree built from
the `IF` aggregate. **NEAT-AI-Forests and every other consumer read it from
here** rather than inventing their own reading of the synapse roles.

An `IF` neuron sums its `Condition` inputs. When that sum is **strictly**
greater than zero it emits the sum of its `Positive` inputs, otherwise the sum
of its `Negative` inputs; the neuron's bias is added either way. So a split test
`x > t` is a condition sum of `x * 1.0 + 1.0 * (-t)`, with a constant neuron
supplying the `1.0`. A creature may not carry two synapses between the same
ordered pair of neurons, so one node cannot take all three roles from a single
constant — each grafted node brings its own trio of `1.0` constants, leaving the
threshold and the leaf values in the trainable **weights**.

**Fixtures** — `neat-core/src/decision_tree.rs`, with documented expected
outputs beside each builder:

| Builder | Shape | Covers |
|---------|-------|--------|
| `stump_creature()` | `x > 0.5 ? 3.0 : 0.0` | single split, zero/default branch (`STUMP_CASES`) |
| `depth2_tree_creature()` | root on `x0 > 0.5`, both children on `x1 > 0.25` | nested depth-2, all four leaves (`DEPTH2_CASES`) |
| `linear_base_creature()` | `2x`, no `IF` at all | the pre-graft base |
| `residual_correction_creature()` | `2x + (x > 0.75 ? 1.5 : 0)` | non-zero residual/correction leaf (`RESIDUAL_CASES`) |

**Graft helper** — `neat-core/src/if_graft.rs`. A caller describes the node
(`IfNodeSpec`, or `IfCorrectionSpec` for the common depth-1 correction) and
`graft_if_node` / `graft_if_nodes` / `graft_if_tree` / `graft_if_correction`
return a **new** validated `CreatureExport`; the source is never mutated. Placement is chosen so
the node is evaluated after every source and before every target, which is what
preserves the `forwardOnly` reading order the compiled forward pass relies on.
Every rejection is a typed `GraftError` and **no creature is produced** —
unknown or duplicate UUID, a missing `IF` role, no outward edge, an edge to an
input or a constant, a self edge, a duplicate edge (same pair in the same role,
or two roles into a target that is not an `IF` neuron), a non-finite weight or
bias,
or no position that keeps every edge pointing forwards. `graft_if_correction`
on `linear_base_creature()` reproduces `residual_correction_creature()` exactly,
which is how the helper and the fixture keep each other honest.

**Whole trees and both-branch corrections** (NEAT-AI-Forests #48) —
`graft_if_nodes` grafts a post-order batch as one all-or-nothing change, where a
node may leave its outward edge to a later node in the same batch (the nested
child feeding a parent that does not exist yet); only the assembled creature is
validated. `IfNodeSpec::with_target_role` emits a **typed** outward edge, which
is how a correction reaches one named branch of an `IF` destination, and
a node reaches **both** branches of one `IF` destination by listing it once per
role (Issue #577) — the IDENTITY relay `graft_relay_node` adds is no longer
needed for that, and remains only for a caller that wants the relayed sum
itself.

`validate_creature_topology` is the shared gate both ends run: it reuses
`validate_creature_width`, `validate_topology_typed`,
`validate_structural_integrity` and `validate_no_duplicate_synapses` rather than
restating their rules. The ordering gate only runs for `forwardOnly` creatures,
because a recurrent creature legitimately carries backward edges.

Those gates read `u32` widths and `u32` neuron indices, so a declared count is
bounded **before** the UUID map names one entry per declared input. A count past
`u32::MAX` earns `GraftError::CountNotRepresentable` and is never narrowed
(Issue #606, which is what a declared `output` of `4_294_967_297` read as `1`
before). Since Issue #622 the narrower `MAX_NODE_COUNT` ceiling on `input` runs
ahead of it, so through a creature only `output` still reaches that gate:
an over-wide `input`, and the node count it drives, come back as
`GraftError::Creature(CreatureError::TooManyNodes)` instead.

```mermaid
flowchart LR
    B["base CreatureExport"] --> V["validate_creature_topology"]
    S["IfNodeSpec / IfCorrectionSpec"] --> K{"names new?<br/>all three roles?<br/>edges resolve?"}
    V --> K
    K -- no --> E["Err(GraftError) — no creature"]
    K -- yes --> P{"position after every source,<br/>before every target?"}
    P -- none exists --> E
    P -- yes --> G["build creature"]
    G --> V2["validate_creature_topology"]
    V2 -- fails --> E
    V2 -- passes --> O["Ok(CreatureExport)"]
```

### Pruning parity fixtures (Issue #588)

`neat-core/src/prune_fixtures.rs` captures NEAT-AI's battle-tested **removal**
semantics — remove a hidden neuron or one synapse, then repair whatever the
removal broke — as `(before, request, after)` triples where `after` is the
creature the TypeScript operators actually produced. It is step 1 of the
canonical pruning rewrite engine (Issue #587): the fixtures are the acceptance
oracle the shared Rust helpers (Issues #590 / #591) are graded against, so a
rewrite has a recorded "before" to be graded on.

Nothing in this module prunes. `PRUNE_PARITY_CASES` is walked by
`neat-core/tests/prune_parity.rs`, which asserts the rules each capture
encodes: the orphan cascade to a fixed point, a target that loses its last
inward edge becoming a constant whose bias is its own squash of its old bias, a
source left with nothing to feed being removed, typed edge identity (only the
requested `(from, to, role)` triple goes), `IF` repair with its coalesced rows
summed, constants-then-hiddens ordering with the synapses re-sorted, the
content-derived `memetic` record dropped, and the discovery bias fold that
leaves a creature scoring identically. Every pair is re-checked through
`creature_validate`, `validate_creature_topology` and `compile_creature` —
a successful rewrite never returns an invalid creature.

The full mapping from each TypeScript behaviour and test to its fixture, how
the captures were taken, and what is deliberately **not** captured are in
[`docs/research/pruning-parity-matrix.md`](docs/research/pruning-parity-matrix.md).

### Canonical pruning cleanup (Issue #589)

`neat-core/src/prune_cleanup.rs` is the cleanup engine every prune operation
calls after its requested deletion. `cleanup_creature(&creature)` takes the
creature **as the caller left it** — one neuron or one typed edge short, and
very possibly invalid because of it — repairs it to a fixed point, and validates
the stable result before returning it. A successful call never returns an
invalid creature.

```rust
pub fn cleanup_creature(creature: &CreatureExport)
    -> Result<CleanupOutcome, CleanupError>;
```

```mermaid
flowchart TD
    I["creature, straight after<br/>the caller's deletion"] --> R["repair: an IF short a role<br/>→ IDENTITY, roles stripped"]
    R --> D["remove dead structure:<br/>non-output nodes with<br/>no outward edge"]
    D --> C["constant support invariants:<br/>bias 1, at most three,<br/>none unreferenced<br/>(a constant reaching an IF condition or a discontinuous-squash neuron (STEP, BIPOLAR, StdInverse, Exponential, LogSigmoid or TAN) whose rescale would round keeps its bias)"]
    C --> F["fold: hidden with no inward edge<br/>→ bias-1 support constant,<br/>squash(bias) into its weights<br/>(not if read through a back edge)"]
    F --> N["canonicalise: constants, hiddens,<br/>outputs; edges sorted by (from, to, role)"]
    N --> S["splice (opt-in): hidden IDENTITY<br/>→ sources wired into targets,<br/>bias folded as w_out · bias"]
    S --> Q{"anything change?"}
    Q -- yes --> R
    Q -- no --> M["prune the memetic record<br/>of references the edits stranded"]
    M --> V["creature_validate"]
    V -- fails --> E["Err(CleanupError)"]
    V -- passes --> O["Ok(CleanupOutcome)"]
```

The stable creature is put through **both** shared gates before it is
returned — `creature_validate` (the TypeScript rule table) and
`validate_creature_topology` (the index-space and order-independent legs,
including `validate_no_duplicate_synapses`) — so a creature that fails either is
reported as a `CleanupError`, never handed back.

`CleanupOutcome` carries the creature plus what the cleanup cost: the neurons
and synapses removed, the hidden neurons folded into constant support, the
constants rescaled or merged, the `IF` neurons downgraded (or, under
`IfRepair::Rewrite`, flattened and role-restored), the `IDENTITY` pass-throughs
spliced out, and how many passes the fixed point took. Callers own *which* neuron or synapse to try and any
statistical compensation (Issues #590 / #591); cleanup owns the exact structural
repair.

#### Every rewrite is exact

Cleanup removes only structure nothing reads, or rewrites structure into a form
that computes the **same number on every record** in real arithmetic (the `f32`
forward pass can round a rewritten term differently by one ulp, which is why the
constant rescale, the zero-inward fold and the sum merge below are guarded). It never approximates — the
one deliberate exception is the `IF` repair, where a neuron that has lost a
required role can no longer branch at all.

| Rewrite | Why it is exact |
|---------|-----------------|
| dead structure removed | nothing reads it, so no output depends on it |
| hidden with no inward edge → constant | it sums nothing, so its activation is `squash(bias)` on every record; that value moves into its outward **weights**. In `f32` that can move a term by one ulp, so a neuron whose value reaches an `IF` condition or a discontinuous-squash neuron instead becomes a constant kept at its own (`f32`) value, edges unchanged, unless every moved term is bit-identical (Issue #826) |
| hidden with no inward edge, read through a back edge, stays hidden (Issue #815) | an outward edge into a target listed at or before it is read one tick late, so a constant listed ahead would arrive a tick early; it gets a zero-weight untyped edge from a support constant, so `bias + 1 · 0` leaves its value as it was (exact for every squash whose empty-input value is not `0`; a zero-inward `IF` never gets here: cleanup's own `IF` repair flattens it to `IDENTITY` first, which is then fed or folded like any `IDENTITY`). The fold and the zero-weight prune keep the last inbound edge of such a neuron, so a safe pass does not strip the edge again |
| constant of value `b` → bias-1 constant | `1 · (w · b)` is the term `b · w` was in real arithmetic; in `f32` it can move a term by one ulp, so a constant whose value reaches an `IF` condition or a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`; `SquashType::is_discontinuous`) keeps its bias unless every rescaled term is bit-identical (Issues #819, #820) |
| two edges from one constant merged | summed at a summing target; the smaller/larger weight at `MINIMUM`/`MAXIMUM` for a constant of bias `b >= 0` (the terms are `b · w`), swapped for `b < 0`, so a constant kept at its own bias merges exactly too (Issue #819). A sum merge into a target whose value reaches a decision, or into an `IF` condition, is made only when the two edges are that sum's only terms and the target's `f32` sum, seeded with its bias as the forward pass seeds it (`0` for an `IF` role sum), is bit-identical in either order: `b + f32(w1) + f32(w2)` equals `b + f32(w1 + w2)`. Otherwise the constants stay apart (Issue #826) |
| roles stripped at a non-`IF` target | only an `IF` keeps a sum per role; anywhere else the role is unread |
| hidden `IDENTITY` spliced out | it forwards `bias + Σ w·a` and nothing else, so each `(source → target)` pair it sat between is the one edge `w_in · w_out` and the constant it added is `w_out · bias` at each target |

#### Two `IF` repair policies (Issue #591)

The inexact `IF` repair above is a **policy**, not a fixed rule.
`cleanup_creature` keeps TypeScript parity (`IfRepair::Downgrade`), which is what
the `prune_fixtures.rs` captures record and what
`neat-core/tests/prune_cleanup.rs` grades against them.
`cleanup_creature_with(&creature, CleanupOptions { if_repair: …, .. })` lets a caller
ask for `IfRepair::Rewrite` instead — the exact rewrites described under
[Synapse pruning](#synapse-pruning-issue-591). Under that policy
`CleanupOutcome::downgraded_if_neurons` is always empty and `static_if_neurons` /
`restored_if_roles` carry the rewrites that replaced it.

**Both pruning entry points ask for `IfRepair::Rewrite`** — synapse pruning from
the start (Issue #591), neuron pruning since Ockham #198 — so an `IF` short a
role is rewritten exactly whichever way the caller asked for the removal, and
`PruneResult::downgraded_if_neurons` is always empty. The downgrade stays as the
`cleanup_creature` default so the parity captures keep a caller that reproduces
them.

#### Flattening an `IF` the corpus decides (Issue #898)

The cleanup flattens an `IF` only when the creature alone proves its branch, and
`fixed_activation` deliberately still treats an observation `input-N` as
varying: a value constant on one corpus is not constant on another. A worker
that holds the corpus can prove more, and hands the proof back:

```rust
pub fn flatten_corpus_decided_ifs(
    creature: &CreatureExport,
    decided: &[StaticIfRewrite],
    splice_identity: bool,
) -> Result<CleanupOutcome, CorpusIfError>
```

Each entry asserts that the `IF`'s `f32` condition selector is `> 0` on every
record it will be scored on (`SynapseType::Positive`) or `<= 0` on every record
(`SynapseType::Negative`; exactly zero takes the negative arm). The proof must
cover the forward pass as the scorer runs it, back-edge reads on a reset tick
included. The function cannot check the corpus; it refuses a request it
cannot carry out (`NotAnIf`, `NotABranch`, `RepeatedIf`), a claim the creature
itself contradicts (`ContradictsCreature`), and a creature the shared
width/cleanup rules reject (`Cleanup`). No creature is produced on any refusal.

It reuses the one flatten (`flatten_static_if`) and then the canonical cleanup
cascade, so the untaken branch's feeders are removed the ordinary way. A worker
runs it before search, so evolution stops spending time on a branch the
condition never takes.

```mermaid
flowchart LR
    W["worker: condition keeps one sign on the corpus"] --> F["flatten_corpus_decided_ifs"]
    F --> V{"entries valid and not contradicted?"}
    V -- no --> E["CorpusIfError, no creature"]
    V -- yes --> S["flatten_static_if per entry"]
    S --> C["cleanup_creature_with, IfRepair::Rewrite"]
    C --> O["CleanupOutcome"]
```

#### Splicing out `IDENTITY` pass-throughs (Issue #688)

An `IDENTITY` hidden neuron forwards `bias + Σ w·a` and nothing else, so it can
be removed exactly: each `(source → target)` pair it sat between becomes the one
edge `w_in · w_out`, keeping the target-side role it replaces, and the constant
it contributed is folded into each target's bias as `w_out · bias`. The `IF`
rewrite above leaves exactly that shape behind, and `Score.ts` charges a hidden
neuron `growthCost` against a synapse's `growthCost / 10`, so retiring one is
worth up to nine net new synapses.

`CleanupOptions { splice_identity: true }` switches it on for a `forwardOnly`
creature. It is **off by default**, so `cleanup_creature`'s parity answer is byte for byte what it always
was; **both pruning entry points switch it on** alongside `IfRepair::Rewrite`,
and every spliced neuron is named on `CleanupOutcome::spliced_neurons` /
`PruneResult::spliced_neurons` (`splicedNeurons` on the wire), in removal order.
The splice runs inside the fixed point as a whole-creature sweep, so a chain of
relays — and an `IF` a splice has just made statically decidable — collapse in
the same call.

The neuron is **kept**, not spliced, wherever the rewire would not be exact or
would not pay for itself:

| Refusal | Why |
|---|---|
| a **recurrent** creature (`forwardOnly: false`), whatever the caller asked for | a back edge is read one tick late, and the rewire would deliver the value in the same tick — a different function of the record stream |
| a relay on both ends of one edge (it feeds itself) | the rewire would emit an edge naming the neuron it has just removed; only a recurrent creature can carry one |
| a target that does not sum its inward terms (`MINIMUM`, `MAXIMUM`), unless the neuron has exactly one inward edge and bias `0` | those reduce their whole inward range, so two terms — or one term plus a bias — cannot become the single term one edge carries |
| an `IF` target and a non-zero bias, in a creature carrying no support constant | an `IF` adds its bias to **whichever** branch runs, so the relay's constant rides a **role-scoped** edge from a bias-1 support constant instead of the target's bias; with no constant to hang it on, minting a node to retire one is no gain |
| a rewired edge colliding with an existing one that cleanup's own `merge_weights` will not merge | an extreme merge at a `MINIMUM` / `MAXIMUM` needs a constant source, and a sum that cancels to exactly zero is never manufactured |
| a product, bias fold or merged weight the forward pass cannot carry | the compiled network computes in `f32`, so a value past that range reaches it as an infinity however finite the `f64` export looked |
| more than `MAX_NET_NEW_SYNAPSES_PER_SPLICE` (`9`) net new synapses | past nine, the score's 10:1 neuron-to-synapse ratio stops paying for the trade |

Observation, output and constant neurons are never spliced: the declared widths
are the fleet's contract and a constant is a support node, not a pass-through.
The edges a splice consumed are **replaced** by the rewired ones rather than
listed as removals, so they do not appear on `cascadeSynapses`: the creature
that comes back is the record of what they became.

#### Constants are support nodes

Constants exist to carry a fixed value into the legal synapse roles, not to be
optimised (Ockham #180). Cleanup holds four invariants: every constant has bias
exactly `SUPPORT_CONSTANT_BIAS` (`1.0`), a fold **reuses** an existing
compatible constant rather than minting one, a constant nothing references is
removed, and a creature carries at most `MAX_SUPPORT_CONSTANTS` (`3`) of them.

There is one exception (Issues #819, #820, #826). A constant whose value reaches an
`IF` condition or a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`; `SquashType::is_discontinuous`) keeps its **own bias** when its
rescale would not be bit-identical in `f32`, because rounding one term by an
ulp can flip a branch or a threshold. Such a constant is never merged by the
cap, is not listed on `CleanupOutcome::rescaled_constants`, and is named on
`CleanupOutcome::surplus_constants` when it is left over, so a consumer must
read its edge weight as `w`, with the constant still delivering its own bias.
The same holds for a hidden neuron with no inward edge (Issue #826): where its
fold would move a term, it becomes a constant at its own `f32` value rather
than a bias-1 support constant, and is still listed on
`CleanupOutcome::folded_neurons`.

A constant kept under Issue #819, or kept apart by the Issue #826 sum-merge
rule, still leaves a surplus, named on `CleanupOutcome::surplus_constants`. An
edge a cap merge absorbs is reported on `CleanupOutcome::removed_synapses` under
the host's key. (The cap's `(n - 1) / n` rescale onto a `MEAN` target, from
Issue #810, went with that squash in Issue #978.)

That is a **deliberate divergence** from the TypeScript captures in
`prune_fixtures.rs`, which carry the folded value in the constant's *bias*
(`LOGISTIC(0.4)` and friends). The two forms are the same function of the
inputs, and `neat-core/tests/prune_cleanup.rs` proves it by activating both
halves — but only this one holds the support-node invariants, so parity with the
captures is asserted on the numbers the creatures produce rather than on their
bytes. The cascade and `IF`-repair captures carry no constants, and cleanup
reproduces those byte for byte.

### Hidden-neuron pruning (Issue #590)

`neat-core/src/prune_neuron.rs` is the shared answer to "remove this hidden
neuron and give me back something I can score". It cuts the requested neuron
out, optionally compensates the targets that read it with the **caller's** own
statistics, runs the Issue #589 cleanup fixed point over the wreckage, and
validates the stable result before returning it.

```rust
pub fn prune_neuron(
    creature: &CreatureExport,
    neuron_uuid: &str,
    stats: Option<&PruneStats>,
) -> Result<PruneResult, PruneError>;
```

```mermaid
flowchart TD
    Q["prune_neuron(creature, uuid, stats?)"] --> C{"what is uuid?"}
    C -- "observation / output / constant" --> P["Err(Protected)"]
    C -- "not in the creature" --> U["Err(UnknownNeuron)"]
    C -- hidden --> S{"statistics supplied?"}
    S -- "yes, and not numbers" --> N["Err(NonFiniteStatistic /<br/>NegativeVariance / DegenerateProxy)"]
    S -- ok --> X["cut the neuron and<br/>every edge naming it"]
    X --> F["compensate each target:<br/>structural value, or the<br/>caller's mean and proxy"]
    F --> L["cleanup (IfRepair::Rewrite) —<br/>exact IF rewrites, cascade,<br/>fold, canonicalise, validate"]
    L -- fails --> E["Err(Cleanup)"]
    L -- passes --> R["Ok(PruneResult) —<br/>Exact or Approximate"]
```

**Only a hidden neuron is a direct target.** Observation (input) and output
neurons carry the declared widths (Issue #550) and a constant is canonical
support structure (Ockham #180), so all three are refused with
`PruneError::Protected` before anything is rewritten. They still *disappear* as
a consequence — a constant nothing references any more is dead structure the
cascade removes — but never on request.

#### The compensation, spelled out

Write `a` for the removed neuron's activation, `μ` and `σ²` for the mean and
variance the caller measured, and `W` for the total weight the neuron carried
into one target.

| Compensation | Rewrite | Residual |
|---|---|---|
| mean bias fold (`DiscoveryNeuronRemoval.ts::applyMeanBiasFold`) | `target.bias += W · μ` | variance `W² σ²` |
| correlated survivor `s`, `β = cov / σₛ²` (`removeNeuronCompensation`) | `weight(s → target) += β · W`, `target.bias += W · (μ − β μₛ)` | variance `W² (σ² − cov²/σₛ²)` |

Every fold, share and residual is reported per target on `PruneResult`, so a
caller sees exactly what it accepted. A proxy must have `σₛ² > 0`, must survive
the removal, and must already feed each target it has a non-zero share to carry
into, or the request is refused rather than half-applied. Statistics that break
the Cauchy–Schwarz bound `cov² <= σ² σₛ²` cannot have come from one sample, so
they are refused too rather than turned into a negative residual variance.

**Where a bias fold means nothing, it is not attempted.** A point-wise squash
computes `squash(bias + Σ w·a)`, so `W · μ` in the bias stands where the removed
term was. An aggregate that still has terms to aggregate does not — `MINIMUM`
takes the smallest inward term, and an
`IF` reads its condition sum to pick a branch — so
those targets are named on `PruneResult::uncompensated` instead, with the same
entry recording a target left bare because no statistics were supplied at all.
The entry is per **readable key**, not per target: an `IF` fed on two roles is
reported once per role, because it never sums its arms into the single term a
total would imply.

#### A target left with no inward edge takes the fold (Ockham #196)

Once the cut leaves a target with **nothing** inward, the forward pass stops
reading a set of terms and evaluates the neuron from its bias alone
(`prune_cleanup::zero_inward_activation`) — a point-wise reading again — so the
fold is the closest creature there is rather than a number nobody can justify.
`prune_neuron::fold_policy(target_squash, remaining_inward_edges)` is the single
rule, asked by **both** entry points so a neuron removal and a synapse removal
can never disagree about what a target is owed. The shape of the fold follows
the empty form:

| Squash | one inward term | no inward term | the fold |
|---|---|---|---|
| point-wise (`IDENTITY`, `LOGISTIC`, …) | `squash(bias + W·a)` | `squash(bias)` | `bias += W·μ`, whatever it is left with |
| `MINIMUM` / `MAXIMUM` | `W·a + bias` | `bias` | `bias += W·μ` |

An `IF` is excluded whatever it is left with: rule 12 means an `IF` short an
edge is short a **role**, and `IfRepair` owns that repair, not a number. Where
an aggregate is left bare and no statistics were supplied it is still reported,
now with `UncompensatedReason::NoStatistics` rather than `AggregateTarget` —
what is missing is the number, not the permission.

No correlated survivor helps a bare **aggregate** — a share can only land on an
edge into it, and there is none — so the fold there is mean-only and a supplied
proxy goes unused. It is still *checked*: a proxy that is not a number, not a
survivor, or not consistent with the variances refuses the whole prune as it
always did. A **point-wise** target left bare is unchanged by this rule and
still takes the ordinary path, so a proxy with a non-zero share into it is
refused with `PruneError::MissingProxyEdge` — there is no edge left to carry
it.

A **hidden** aggregate left bare takes the fold first and then meets cleanup's
own `fold_zero_inward_hidden`, which moves that now-fixed value into its outward
weights exactly and leaves a bias-1 support constant behind. When such an
aggregate is read through a back edge (an outward edge into a target listed at
or before it), cleanup keeps it hidden and feeds it a zero-weight edge, which is
exact for `MINIMUM` and `MAXIMUM`. A
zero-inward `IF` never reaches cleanup in that state: both `IfRepair` policies
flatten it to `IDENTITY` first (Issue #815).

#### An aggregate that keeps its edges (Ockham #197)

Naming the target is not the whole answer: what the cut left behind decides what
can still be said about it. `neat-core/src/prune_rewrite.rs` is the rule, asked
by both entry points after the cut and before cleanup, and it only ever looks at
the targets the request itself touched — cleanup owns the canonical form of
everything else.

| What the cut left the aggregate | What comes back |
|---|---|
| exactly **one** inward edge | the squash is rewritten to the point-wise one that computes the same number, and the rewrite is named on `PruneResult::converted_neurons` (`convertedNeurons` on the wire) |
| **two or more** inward edges | the squash stands — it is still reducing a range, and no point-wise form says the same thing |
| either way | the target is named on `PruneResult::uncompensated`, carrying `UncompensatedTarget::dropped_mean` (`droppedMean`) — the magnitude of the term that went |

The conversions are read straight off the aggregate arms of
`CompiledNetwork::activate`, so each is **exact**: reducing one term is that
term, and `transform` is untouched by the rewrite. "The same number" means what
it means for the structural fold above — the same number to the `f32` precision
the forward pass works in, for every finite term it can represent without
overflow. `prune_rewrite`'s module documentation names the two boundaries
outside that (a non-finite term, and a term whose square overflows `f32`)
rather than leaving them implied.

| Aggregate | With one term the forward pass computes | Replacement |
|---|---|---|
| `MINIMUM` / `MAXIMUM` | the extreme of one term, `w·a + bias` | `IDENTITY`, same bias |
| `IF` | the branch its condition sum picks | **kept** — `IfRepair` owns what a lost role means (validation rule 12) |

The forward pass puts every activation through `apply_limit_range`, whose bounds
depend on the squash, so each rule is checked against those ranges before it is
taken and a rule whose clamp moved is skipped rather than applied.

**`dropped_mean` is reported, never enforced.** It is `W · μ` where the caller
supplied statistics and `W · a` where the creature itself fixes the source's
activation — the same precedence the compensation takes — and `None` where
neither proves a number, so no magnitude is invented. Nothing in this crate
refuses a prune for the size of what it dropped: judging the loss is the
caller's half of the Issue #587 boundary. Statistics this crate cannot make
sense of are a different matter and still refuse outright.

```mermaid
flowchart TD
    T["a target the request touched"] --> E{"inward edges left?"}
    E -- "two or more" --> K["keep the squash"]
    E -- "exactly one" --> A{"an aggregate, and not IF?"}
    A -- no --> K
    A -- yes --> R{"a replacement that<br/>computes the same number,<br/>and clamps the same?"}
    R -- no --> K
    R -- yes --> W["rewrite the squash,<br/>report it on convertedNeurons"]
    K --> U["name the target on uncompensated,<br/>with droppedMean"]
    W --> U
```

#### `Exact` is earned, never assumed

`PruneResult::transform` is the honest label on what came back. It is `Exact`
only where the creature itself proves the removal changed nothing: either
nothing read the neuron, or the neuron had **no inward edge**, so it activated to
one value on every record and that value folds into each target's bias. In a
recurrent creature that holds only where every target reads it through a
forward edge (or the value is `0`): a target listed at or before it reads it
one tick late, so the fold is not offered and the removal is not `Exact`
(Issue #822). A supplied mean never buys the label and never overrides the
structural value — though a bad one is still *refused*, so the same request
cannot succeed here and fail on every other neuron. "Same number" means to the
`f32` precision the forward pass itself works in: the folded value is the very
value that pass would have produced, but the fold re-associates the sum.
There is one further route to the label, and it is a proof about an `IF` rather
than a fold (Ockham #198). A shortfall named on `uncompensated` normally ends any
`Exact` claim, but where the rewrite flattened an `IF` **onto the arm the
caller's own creature always took** — because that creature decided its condition
itself, on every tick, and the cut left the decision where it was — the term the removal took
away was never read: a condition term only picks an arm, and a term out of the
arm the pick discards is read on no record at all. `shortfall_costs_nothing` is
the single home of that proof and both entry points ask it, so a neuron removal
and the synapse removal that takes the same term away can never disagree.
"Every tick" matters in a recurrent creature: a fixed condition source read
through a back edge is `0` on a fresh or reset tick and its fixed value after,
so the creature decided the arm only when both readings pick it. A `-0.5` source
read late picks the negative arm both ways, and cutting it is `Exact`; a `0.5`
source read late picks the negative arm first and the positive arm after, so
cutting it is `Approximate` (Issue #822).
Everything else is `Approximate` — including an `IF` whose condition varied, so
that the arm it now flattens onto is not the arm the forward pass used to read.

#### An `IF` short a role is rewritten, not downgraded (Ockham #198)

Removing a neuron can leave an `IF` without a `condition`, a `positive` or a
negative arm. `prune_neuron` asks cleanup for `IfRepair::Rewrite`, the same exact
repair `prune_synapse` uses and tabled under
[Synapse pruning](#synapse-pruning-issue-591): the `IF` is flattened onto the arm
a statically decided condition always takes, or given back the emptied arm on a
zero-weight support edge. It never asks for the downgrade, so a neuron prune and
a synapse prune that break the same `IF` come back as the same creature, and
`PruneResult::downgraded_if_neurons` is always empty.

The **output** case is the one worth naming: an output carrying the `IF` squash
can never be removed or reordered, because the declared target width is the
fleet's contract (Issue #550), so the repair happens in place — the output keeps
its position and the declared width never moves.

**The memetic record is pruned, not dropped** — Issue #590's call on the choice
`docs/research/pruning-parity-matrix.md` left open. TypeScript drops `memetic`
wholesale on every removal; this crate applies rule 31's inverse
(`CreatureExport::prune_memetic`, NEAT-AI-Lamarck#197) through cleanup, so every
entry that still names live structure survives and exactly the dangling ones go.

### Synapse pruning (Issue #591)

`neat-core/src/prune_synapse.rs` is the shared answer to "remove this one edge
and give me back something I can score". It cuts exactly the requested
`(from, to, role)` triple, compensates the target that read it with the
**caller's** statistics, rewrites whatever `IF` structure the removal made
statically decidable, runs the Issue #589 cleanup fixed point, and validates the
stable result before returning it.

```rust
pub fn prune_synapse(
    creature: &CreatureExport,
    key: &SynapseKey,
    stats: Option<&PruneStats>,
) -> Result<PruneResult, PruneError>;
```

```mermaid
flowchart TD
    Q["prune_synapse(creature, key, stats?)"] --> F{"does the creature carry<br/>that (from, to, role)?"}
    F -- no --> U["Err(UnknownSynapse)"]
    F -- yes --> S{"statistics supplied?"}
    S -- "yes, and not numbers" --> N["Err(NonFiniteStatistic /<br/>NegativeVariance / DegenerateProxy)"]
    S -- ok --> X["cut that one triple —<br/>never the rest of the pair"]
    X --> C["compensate the target:<br/>structural value, or the<br/>caller's mean and proxy;<br/>an aggregate with edges left gets neither,<br/>one with none takes the fold"]
    C --> R["cleanup (IfRepair::Rewrite) —<br/>exact IF rewrites, cascade,<br/>fold, canonicalise, validate"]
    R -- fails --> E["Err(Cleanup)"]
    R -- passes --> O["Ok(PruneResult) —<br/>Exact or Approximate"]
```

**The role is part of what names an edge.** An `IF` keeps a sum per role, so one
source may feed two of its branches (Issue #577, NEAT-AI #3873); removing "the
`h-a → if-1` synapse" would delete a branch the caller never mentioned. The
request therefore names the triple and only that triple goes. At an `IF`,
`positive` and an **untyped** row are one branch rather than two — the forward
pass adds an untyped inward edge to the positive accumulator and `IfRoles::tally`
counts it as positive — so either spelling of the request names the same edge.
Everywhere else a role means nothing: every other squash sums whatever reaches
it, so the readable key is the pair. All of that is the same reading cleanup
takes (`canonical_role`), so a request and a canonicalisation can never
disagree. An edge sourced at an observation neuron, or targeting an output
neuron, is an ordinary candidate.

#### `IF` structure is rewritten, never refused

NEAT-AI's `SubConnection.ts::#wouldBreakIfNeuron` declines to remove an edge that
would leave an `IF` short a role, so a whole class of typed structure is
unreachable to the mutation operators. This crate rewrites instead
(`CleanupOptions { if_repair: IfRepair::Rewrite, .. }`), and both rewrites compute
the **same number on every record**:

| What the removal left | Rewrite | Why it is exact |
|---|---|---|
| no condition edge, or every condition source structurally fixed and the condition picking the same branch on every tick — a source read through a back edge (listed at or after the `IF`) reads `0` on a fresh or reset tick and its fixed value after, so both readings must pick that branch (Issue #822) | the branch the condition always takes, as an `IDENTITY` sum; the condition edges and the unreachable branch go, and their feeders cascade | the forward pass could never take the other branch |
| a `positive` / `negative` branch with nothing left in it, condition still varying | a **zero-weight** edge from a support constant into that role | an empty branch sum is `0`, and so is `0 · 1` |

Both are reported, on `CleanupOutcome` and again on `PruneResult`:
`static_if_neurons` names the `IF` and the branch that survived,
`restored_if_roles` names the support edges added — including the constant a
rewrite had to mint when the creature carried none, so new structure is never
left to be discovered. `downgraded_if_neurons` is correspondingly always empty
for a synapse prune. Neither rewrite is a compensation: they restore what the
creature already computed once the requested edge was gone, so
`PruneResult::transform` still grades only the loss of the term itself.
`cleanup_creature` keeps the TypeScript-parity `IfRepair::Downgrade` default for
the captures; `prune_neuron` asks for this same `IfRepair::Rewrite` policy
(Ockham #198), so the two entry points repair an `IF` identically.

#### What the removal cost

The edge carried `w · a` into its target, where `a` is the **source's**
activation, so the same compensation table as Issue #590 applies with `W = w`:

| Case | What happens |
|---|---|
| the creature fixes `a` (a constant, or a source with nothing to sum) and the target reads it through a forward edge, or `a` is `0` | `target.bias += w · a`, exactly; no statistic is needed and a supplied mean never overrides it — `TransformClass::Exact` |
| the creature fixes a non-zero `a` but the target reads it through a back edge (the source listed at or after the target) | the target reads `0` on a fresh or reset tick and `a` after, so no single bias stands in for it: the row below applies (statistics, or `uncompensated` with `NoStatistics`), and the removal is not `Exact` (Issue #822) |
| `a` varies and `PruneStats` are supplied | `w · μ` folds into the bias, and a supplied correlated survivor takes `β · w` on its own edge |
| the target aggregates and the cut leaves it something to aggregate (`MINIMUM`, `MAXIMUM`, or an `IF` reading one role's sum) | no fold stands in for the term, so none is attempted and the target is named on `PruneResult::uncompensated` with the **role** it lost and the magnitude of what went on `dropped_mean` ([above](#an-aggregate-that-keeps-its-edges-ockham-197)) |
| the cut leaves the target with **no inward edge at all** | the forward pass reads it from its bias alone, so it takes the fold after all — the prune itself still folds whatever the target's outward edges are; only cleanup's next step changes when the target is read through a back edge, where it keeps the neuron hidden with a zero-weight edge instead of turning it into a support constant (Issue #815) — see [A target left with no inward edge takes the fold](#a-target-left-with-no-inward-edge-takes-the-fold-ockham-196). `IF` is still excluded |

`PruneResult::removed_neuron` is `None` for a synapse prune and
`removed_synapses` carries the one requested triple; for `prune_neuron` it is
`Some(uuid)` and every edge naming that neuron.

### Pruning over the WASM boundary (Issue #592)

The rewrites above are one Rust implementation with **two entry surfaces**.
Rust consumers call `prune_neuron` / `prune_synapse` directly; NEAT-AI calls the
same code over the existing WASM boundary as
`prune_neuron(request: string) -> string` and
`prune_synapse(request: string) -> string`. Nothing about pruning is decided on
the wasm side: `neat-core/src/prune_json.rs` parses the request, calls the
native function and writes the answer down, and `wasm_exports.rs` is a
`#[wasm_bindgen]` rename over it.

```mermaid
flowchart LR
    TS["NEAT-AI (TypeScript)"] -->|"JSON request"| W["wasm_exports<br/>prune_neuron / prune_synapse"]
    W --> J["prune_json<br/>parse, call, write"]
    R["Rust consumer"] --> P["prune_neuron / prune_synapse<br/>the one implementation"]
    J --> P
    P --> J
    J -->|"JSON response"| TS
```

The ABI is **JSON in, JSON out**, on the `CreatureExport` wire shape NEAT-AI
already exchanges — a creature file goes in and a creature file comes out:

```jsonc
// in — a neuron removal, with the caller's optional statistics
{ "creature": { /* CreatureExport */ }, "uuid": "h-1",
  "stats": { "meanActivation": 0.5, "variance": 0.04,
             "proxy": { "uuid": "h-2", "meanActivation": 0.4,
                        "variance": 0.02, "covariance": 0.01 } } }

// in — a synapse removal; `type` is optional and defaults to the untyped role
{ "creature": { /* CreatureExport */ },
  "synapse": { "fromUUID": "h-a", "toUUID": "if-1", "type": "negative" } }

// out — one of
{ "ok": true, "creature": { /* CreatureExport */ }, "transform": "exact", "passes": 2,
  "removedNeuron": "h-1", "removedSynapses": [ /* … */ ], "cascadeNeurons": [ /* … */ ],
  "staticIfNeurons": [ /* … */ ], "biasFolds": [ /* … */ ], "weightShares": [ /* … */ ],
  "uncompensated": [ { "targetUUID": "h-agg", "type": "standard", "weightSum": 0.5,
                       "squash": "MAXIMUM", "reason": "AGGREGATE_TARGET", "droppedMean": 0.3 } ],
  "convertedNeurons": [ { "uuid": "h-agg", "from": "MINIMUM", "to": "IDENTITY" } ],
  "splicedNeurons": [ "if-1" ] }
{ "ok": false, "failure": { "reason": "PROTECTED_NEURON",
                            "message": "Neuron output-0 is a output node and is protected from direct removal",
                            "malformed": false } }
```

Empty report lists are omitted rather than written as `[]`. `transform` is the
same honest `"exact"` / `"approximate"` label `PruneResult::transform` carries
natively, and a successful call always answers with a creature the shared
`creature_validate` accepts — there is **no scorer and no acceptance policy**
here or in the native crate, because deciding whether to keep the result is the
caller's half of the Issue #587 boundary.

`ok: false` covers two different things and the wire keeps them apart:
`malformed: false` is a request that was understood and **refused** (an unknown
UUID, a protected neuron, an unusable statistic), carrying one of the stable
`reason` codes; `malformed: true` is a payload that never reached the rewrite,
led by `MALFORMED_REQUEST:` — the same convention `creature_validate` uses, and
for the same reason: a panic on wasm aborts the module and `catch_unwind` is
unavailable there. A role spelling the wire does not carry (`"POSITIVE"`) is a
boundary fault rather than a silent `"standard"`, so a typo can never delete an
edge the caller did not name.

#### Native / WASM parity, and what it means exactly

`neat-core/tests/golden/prune_wasm_parity.json` is the shared record: the
Issue #588 fixtures — the same creatures Issues #589-#591 were graded on,
including the `IF`/typed edge cases and the cascade — plus the request shapes
only a boundary has (a refusal, a malformed payload, a static-`IF` rewrite, the
correlated-survivor statistics payload), each with the answer **native** gives
it. Regenerate it with
`UPDATE_PRUNE_GOLDEN=1 cargo test -p neat-core --test prune_json`.

It also carries a named case for **every corner case the pruning guarantee is
stated in** (Ockham #201), so no shape of rewrite reaches a caller over WASM
ungraded: the last edge into an output from a hidden, constant or observation
source; one removal leaving two outputs bare and one leaving only one of
several; an **output** carrying `IF` repaired in place; a removal with no
statistics at all; the one-edge conversion to `IDENTITY`; an
aggregate still reducing two terms, reporting `droppedMean`; every aggregate
squash left with no inward edge; and a three-deep hidden
chain collapsing on one cut. `neat-core/tests/prune_json.rs` drives each of
them through the JSON entry point *and* the native call and asserts the two
answer the same `PruneResponse` — which is what `impl From<&PruneResult> for
PruneResponse` is public for — then asserts the numbers the documented
forward-pass forms require. The first half pins the **round trip** (both sides
run the same conversion, so a fault in the rewrite moves both); the second is
what catches a rewrite that answers the wrong number, and the record compared
against the built bundle is what catches a bundle that answers something else
entirely.

| Gate | Where | What it proves |
|---|---|---|
| `neat-core/tests/prune_json.rs` | `cargo test` | the native ABI answers exactly what the native call answers, and still answers the record |
| `tests/wasm_prune_parity_test.ts` | `quality.sh`, every PR | the record still covers the wire shapes, and the comparator still reports a difference when there is one |
| `scripts/check_wasm_prune_parity.ts` | `wasm-bundle.yml`, both arches | the **published bytes** answer the same requests the same way |
| `wasm-bundle-check/` | `ci.yml` and `wasm-bundle.yml`, both arches | the built modules answer the same record in wasmtime, without Deno |

Parity is byte-exact where the representation allows: the keys present, the
array lengths, every uuid, role, squash name, reason code, message, boolean and
integer must match character for character. Floats are compared to
`1e-9 · max(1, |native|)` — relative above `1`, an absolute `1e-9` floor below
it — which absorbs f64-level rounding only. A fold of a fixed neuron's
activation runs its squash in f32 and widens the result to f64, and a
transcendental is resolved by the host libm natively and by the bundle's own
implementation on wasm; one f32 ulp of such a value is about 6e-8 to 1.2e-7
between 0.5 and 2, so a one-ulp f32 libm difference between the two is not
absorbed and turns the gate red.
Every structural claim stays exact.

### Canonical compaction entry point (Issue #779)

`neat-core/src/compact_creature.rs` exposes
`compact_creature(creature, &CompactOptions) -> Result<CompactReport, CompactError>`
with four modes: `Safe`, `Aggressive { weight_threshold, frozen_synapses }`,
`PostPrune` and `TraceDependent(TraceDependentPass)`. `TraceDependent` is
`compactUnused`: `choose_unused_neuron` over the caller's traces and visit order,
then `remove_neuron` with the caller's unity slots and reconnect draws, recorded
as one `unusedNeuronRemoval` step. `compact_creature_until(creature, &options,
expired)` is the same pass with a deadline: `expired` is consulted before every
rule, and once it answers `true` the pass returns
`CompactError::DeadlineExceeded` and no creature. It composes the already-ported primitives (`bypass_complement`,
`fold_identity_chain`, `collapse_constant_if`, `fold_constants`, `merge_redundant_constants`,
`merge_parallel_bridges`, `remove_backward_synapses`,
`simplify_large_weights`, `prune_zero_weight_synapses`, `aggressive_prune`,
`cleanup_creature`) in the
order the frozen TypeScript `buildSafeCompact` runs them, and adds no rule of
its own beyond the recorded deviations. The sequence repeats until a pass
changes nothing (Issue #894). Each loop's pass cap is derived from the creature
entering it (`8 + 4 · (neurons + synapses)`), so steady progress — a long
cascade settling one pass at a time — always completes, and only a rewrite cycle
fails, as `CleanupError::NotStable`. COMPLEMENT bypass and the identity-chain
fold each rewrite one neuron per call and repeat within a pass until neither
changes, so K independent bypasses or relays settle in one changing pass. Only the first pass of a call draws MCMC
acceptances, so a call still makes one proposal round. The report carries `outcome`
(`Changed` or `NoOp`), the per-rule `steps`, `old_neurons`, `passes` (the
pipeline passes the fixed point took) and `provenance`. NEAT-AI reaches it over WASM as
`compact_creature(request: string) -> string`, implemented in
`neat-core/src/compact_creature_json.rs`.

Compaction requests can set `omitNoOpCreature: true` to omit the creature from
successful no-op reports, including nested variants. The default still echoes
it; changed reports carry their candidate. Opaque memetic history is borrowed
at the JSON boundary rather than copied through structural rewrites. The
[`memetic ownership contract`](docs/research/compaction-native-api.md#memetic-ownership-and-no-op-json-responses)
and `cargo bench -p neat-core --bench compact_memetic` describe the response
option, allocation evidence and consumer adoption sequence.

The published bundle's `compact_creature` export is graded against the native
answers by `scripts/check_wasm_compact_parity.ts`, run from `wasm-bundle.yml`
against both arches over the golden records in
`neat-core/tests/golden/compact_wasm_parity.json` and
`compact_unused_wasm_parity.json`, and again, without Deno, by
`wasm-bundle-check/`. The `score_verified_prune` export has its own gate,
`scripts/check_wasm_score_verified_parity.ts`. See
[`docs/research/compaction-native-api.md`](docs/research/compaction-native-api.md#json-and-wasm).

Every TypeScript `buildSafeCompact` step is now composed. `fold_identity_chain`
folds at most one hidden IDENTITY relay per call and, beyond TypeScript, skips a
back edge (Issue #815) and a relay or consumer that reaches an `IF` condition
(Issue #814) or is, or reaches, a neuron with a discontinuous squash (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`; `SquashType::is_discontinuous`). `remove_backward_synapses` runs only when `feedback_loop` is
`false` (stateless activation, where a backward edge reads 0) and, beyond
TypeScript, keeps a backward edge into an aggregate target, a non-finite weight
and the last inbound synapse of an output. `feedback_loop` is read by the
COMPLEMENT bypass and by that removal. The role-typed `IF` exactness probe is ported
(Issue #814). When the input has a role-typed `IF`
structure, or a discontinuous-squash (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`) neuron (a deliberate
departure from TypeScript, Issue #820), `Safe`, and the safe stage of
`Aggressive`, judge every safe pass against the input, and a pass whose probe outputs move is discarded and ends the loop; the last accepted pass's result is kept with its steps. A rejected first pass is a `NoOp` (`passes == 1`) on its own, but `Aggressive` still runs the speculative prune on that unchanged creature (Issue #895, a deliberate departure from the frozen TypeScript `compactCreatureVariants`, which skips it when the safe pass changed nothing) and is a `NoOp` only when the prune removes nothing either; a rejected later pass leaves a `Changed` result, and `passes` counts it too. The `Aggressive` continuation after the speculative prune judges each pass against the post-prune creature it starts from, armed when either the call's input or that creature carries such a structure, and `PostPrune` does not probe. Arming is decided per call, so when the accepted passes removed every role-typed `IF` and discontinuous neuron, a further call on the result is unarmed and applies the rewrite the first call rejected. `fold_constants`
also refuses a fold that would change the f32 activation of a neuron feeding an
`IF` condition or a discontinuous-squash neuron, directly or through other
neurons, and refuses any fold into such a neuron whose value depends on the
inputs (Issues #814, #820). The values it folds are read from the forward pass, not emulated in `f64`
(Issue #820). It also respects the back-edge
boundary: an edge whose source is listed at or after its target is read one tick
late, so the fold neither treats a neuron fed through one as constant nor folds
along one, and it keeps the last inbound edge of a neuron read through a back
edge (Issue #815). The zero-weight prune also keeps an exact-zero untyped
edge into a `MINIMUM` or `MAXIMUM` target as well as an
`IF`, because a zero term still counts there (it can be the extreme); TypeScript guards only `IF`, so this is a deliberate
departure (Issue #823). The recorded deviations mean the safe
result is not byte-identical to TypeScript for every creature, and no consumer
has switched to it yet. The rule table and parity captures are in
[`docs/research/compaction-native-api.md`](docs/research/compaction-native-api.md).

**Score-verified pruning (Issue #895).** `score_verified_prune` (`neat-core/src/compact_score_verified.rs`) is a native Rust driver that takes a caller-owned scorer closure returning `CandidateScore { score, out_of_sample }` (higher is better). Its candidates are exactly what `aggressive_prune` would remove, ordered by `|weight|` with every `IF` `condition` edge last (the condition compares with zero, so a tiny change can flip the branch); `score_verified_prune_ranked` also takes caller-measured `SynapseContribution`s, nominating an edge only when its contribution is below the threshold too and ordering by contribution where given: `aggressive_prune` pins (never offers) frozen edges, non-finite weights and exact `0.0`/`-0.0` weights (those belong to the exact passes), untyped edges into an `IF`, and role-typed edges into a non-`IF` neuron. A `condition`/`positive`/`negative` edge into an `IF` is a candidate, but each `IF` role and each output keeps at least one inbound edge. The input is first compacted once with `CompactMode::Safe` and that creature is the baseline (and where candidates are nominated), so a score gain the Safe rewrite alone brings is never credited to a pruned batch. A batch is pruned with `aggressive_prune`, recursively compacted with `CompactMode::Safe` (the Issue #894 fixed point) and scored, and is accepted only on a strictly higher score than that like-for-like baseline (or the best so far) with no worse out-of-sample score. When nothing is accepted the input is returned unchanged as a `NoOp`. A rejected batch is bisected depth-first; there is no separate scoring budget, because the search costs at most `2n - 1` trial scores for `n` candidates and the caller's existing deadline bounds it in time. A `Changed` result always drops the memetic record, as every changing compaction does. A deadline or scorer error leaves the caller's tags untouched and returns no creature. The result is approximate and is never claimed exact. The same search is reachable over JSON as `score_verified_prune_json` (`neat-core/src/compact_score_verified_json.rs`), where the caller's scorer receives each trial creature as JSON and answers `{"score", "outOfSample"}`; it accepts an optional `contributions` array, and `score_verified_prune_json_until` takes the caller's deadline as an `expired` callback (an expired deadline answers `DEADLINE_EXCEEDED` with no creature); it is natively tested for parity with the Rust driver. WASM callers reach it as `score_verified_prune(request: string, scorer: (creature: string) => string, expired: () => boolean) -> string`, a thin shim in `wasm_exports.rs` over `score_verified_prune_json_until`: a non-string scorer return or a throw becomes `SCORER_FAILED`, and an `expired` callback that throws or answers a non-boolean stops the search as an expired deadline does (`DEADLINE_EXCEEDED`, no creature). `scripts/check_wasm_score_verified_parity.ts` replays `neat-core/tests/golden/score_verified_wasm_parity.json` against freshly built wasm32 and wasm64 bundles in the `wasm-score-verified-parity` job of `ci.yml` (every pull request, before merge); `wasm-bundle-check/` replays it too, there and before publishing. The `score_verified` bench group in `neat-core/benches/compact_creature.rs` times both the accept-everything path and a `*_one_harmful` case that forces bisection down to a single harmful edge.

**Smooth-synapse deletion candidates (Issue #917).** `propose_smooth_synapse_deletions` (`neat-core/src/compact_smooth_deletion.rs`) emits its own candidate class: one uncompensated synapse deletion per candidate. Core proposes; the caller scores, and core scans no corpus. A synapse is proposed only when it is untyped, its weight is finite and non-zero and outside the skipped band `SKIPPED_WEIGHT_BAND_LOW`..=`SKIPPED_WEIGHT_BAND_HIGH` (one-millionth to three-millionths, inclusive, the band that lost when scored as one sweep), its destination is a listed neuron with a smooth squash (neither aggregate nor discontinuous, so STEP, BIPOLAR, MINIMUM, MAXIMUM, IF, StdInverse, Exponential, LogSigmoid and TAN edges stay with the passes that own them), the destination keeps at least one other inward synapse, a hidden or constant source keeps at least one other outward synapse, neither the synapse nor the destination is frozen in the caller's `CompactionTags`, and the caller supplied a `SourceRange` for its source. A missing range means no proposal, because nothing is removed on weight alone; a NaN, infinite or negative range, or a source named twice, is refused. Candidates are ordered by `|weight|` times the caller-supplied source range, smallest first, with ties in synapse order. `delete_smooth_synapse` builds the trial: the creature minus exactly that one synapse, every neuron and bias unchanged, no compaction, and the memetic record dropped as every changing compaction does; it answers `None` when the candidate is no longer eligible on that creature. `score_smooth_synapse_deletions` is the optional driver: it scores the input as given, then each candidate in order in its own creature (never batched, since one losing edge in a batch hides a smaller edge that wins alone), and keeps a deletion only when the caller's score is strictly higher than the creature the synapse was removed from (out-of-sample no worse, the same rule `score_verified_prune` uses). A rejected candidate drops only itself. A deadline or scorer error returns no creature and leaves the caller's tags untouched. No JSON or WASM export exists yet.

**Caller-observed constant inputs (Issue #899).** `fold_observed_constants(creature, &[ObservedConstant { input, value }])` (`neat-core/src/compact_observed_constants.rs`) folds synapses from observation inputs the caller proved take one value on every record of the corpus it scores, through the same constant fold as `fold_constants`; plain `fold_constants` never treats an observation as constant, and core scans no corpus. A nonzero value folds `weight · value` into the bias of a non-aggregate consumer and drops the edge; a zero value drops it; the consumer always keeps one inward edge; a fold whose bias would not be finite in f32 is refused; and the IF-condition/discontinuous-squash decision guard applies unchanged. A zero value also drops edges into an `IF` while it keeps a condition, a positive, a negative and three inward edges; a nonzero term into an `IF` is merged into an existing edge of the same role from a `constant` neuron (weight `w + t / c`, the producer edge dropped; exact-only on the condition role or into an `IF` that reaches a decision), and `MINIMUM` and `MAXIMUM` targets keep every observed edge. A hidden neuron whose remaining sources are observed inputs and constants becomes constant at its forward-pass f32 value and folds onward (the upstream cascade); when it feeds an `IF` role with no constant anchor, its edge is rewired in place onto a `constant` neuron listed before the `IF` only when the term stays bit-identical, so the neuron and the edges that only fed it are removed. A hidden neuron whose every inbound weight is zero is constant at `squash(bias)` and folds the same way. Errors are `ObservedConstantError::InvalidObservation` (index out of range, non-finite value, or an input listed twice) and `InvalidCreature`. The result is a corpus-specific candidate: `score_observed_constants(creature, observed, scorer, expired)` scores the creature as given and the candidate on the caller's paired scorer and keeps the candidate only when its score is strictly higher and its out-of-sample score no lower (the `score_verified_prune` rule), returning an `ObservedFoldReport`.

**Flat squashes on the scored corpus (Issue #900).** `fold_flat_squashes(creature, &[ObservedRange])` returns a `ConstantFold` (or a `FlatSquashError`: `InvalidRange`, `InvalidCreature`, `FrozenTopology`; non-exhaustive). The caller's `ObservedRange` claims (Issue #902) bound each observation input; a hidden or constant source with no claim is bounded by its squash's output range (`activation_bound`), and an observation with no claim is not bounded, so a neuron reading it is not proven. Core scans no corpus. A hidden, non-frozen neuron with only untyped inward synapses and squash RELU, RELU6, HARD_TANH, STEP, BIPOLAR, SELU, ELU or LOGISTIC is proven constant when its f32 preactivation interval (bias + Σ weight·source bound, using the f32 weights and bias), widened by a rounding margin of `(n + 2) · 2^-23 · (|bias| + Σ |weight|·max|source|)` for n inward terms (covering any summation order, with or without FMA), lies on a flat side: RELU at or below 0 gives 0; RELU6 at or below 0 gives 0 and at or above 6 gives 6; HARD_TANH at or below -1 gives -1 and at or above 1 gives 1; STEP and BIPOLAR above 0 give 1, and at or below 0 give 0 (STEP) or -1 (BIPOLAR); SELU and ELU at or below -28 give their negative-tail constant (SELU `-(SELU_ALPHA · SELU_LAMBDA)` rounded to f32, ELU -1), and LOGISTIC at or above 28 gives 1. The value is the scorer's own activation at both widened ends — the scalar `inline_squash` (which defers to `apply_squash`) and the vectorised `squash_simd::squash_xn`, each through the range clamp — and all four must agree bit for bit. Past 28 on a smooth tail the exponential term is below 2^-25, far under half an ulp of the constant, so every path rounds to it; `neat-core/tests/flat_squash_tails.rs` sweeps every f32 the vectorised exponential can see on each tail, and the scalar path relies on libm's sub-ulp accuracy. The proven constants go through the #899 corpus fold (`fold_observed`): `weight · value` moves into the bias of each non-aggregate consumer and the edge is dropped; a zero product is dropped; MINIMUM / MAXIMUM targets keep the edge; a consumer that reaches an IF condition or a discontinuous squash keeps a nonzero edge unless it is itself constant (decision guard); a zero term into an IF is dropped while the IF keeps a condition, a positive, a negative and three inward edges; no zero-weight edge is ever created; a back edge from a flat neuron is not folded; and the flat neuron, once it has no outward edge, is removed with every feeder left without an outward edge (canonical orphan cascade, #894). A neuron fed by a flat neuron is never read as constant off the forward pass through it. When no neuron is proven flat the creature comes back unchanged (none of #899's other corpus rewrites run). GAUSSIAN is never proven: far out the scalar exp underflows to 0 while the vectorised exp clamps its argument and stays a tiny nonzero value, so the scorer's paths have no single constant. The LOGISTIC negative tail is declined for the same reason. A fold that would break the frozen-topology rule is refused as `FlatSquashError::FrozenTopology` (checked with `check_frozen_topology` against the input), and a frozen neuron is never proven flat. The result is a corpus-specific candidate: the caller keeps it only on a strictly higher paired authoritative score; core scores nothing.

**Saturated-squash inputs (Issue #904).** `drop_saturated_inputs(creature, &[ObservedRange])` returns a `SaturatedInputDrop` (`creature`, `dropped: Vec<DroppedSaturatedInput { from_uuid, to_uuid, corpus_dependent }>`, `removed_neurons`, with `changed()`, `corpus_dependent()` and `requires_scoring()`, which is `changed() && corpus_dependent()`) or a `SaturatedInputError` (`InvalidRange`, `InvalidCreature`, `FrozenTopology`; non-exhaustive). `InvalidRange` is an unknown uuid, a non-finite, reversed or repeated `ObservedRange`; `InvalidCreature` is a creature that does not compile. It is distinct from #900: that removes the whole flat hidden neuron, while this keeps the saturated neuron and drops only inputs that cannot change it, so it also applies to output neurons, which #900 never folds. For each listed hidden or output, non-frozen neuron with squash RELU, RELU6, HARD_TANH, STEP or BIPOLAR and at least two inward synapses, all untyped, core proves with the #900 machinery (`flat_constant` in `compact_flat_squash.rs`: the bias plus the interval of each inward weight times its source's `activation_bound`, computed in f32 terms and widened by the rounding margin for any reduction order, the same flat sides as #900, and the scorer's scalar and vectorised activations agreeing bit for bit) that the neuron sits on one flat side for every record. Then, greedily in synapse order, it drops an inward synapse when the remaining preactivation, re-proven with its own margin, still gives the same constant bit for bit; it always leaves at least one inward synapse. A synapse that is frozen or touches a frozen neuron is never dropped, and a frozen neuron is never a target. Each dropped source that is a hidden or constant neuron left with no outward synapse is removed through the canonical orphan cascade (`remove_with_orphan_cascade`, #908), so no zero-weight placeholder is created, and the memetic record is cleared on a change. The neuron's activation is the same f32 constant before and after, so the drop is exact wherever the evidence holds: a drop proven from squash and constant bounds alone is globally exact (`requires_scoring()` is false), while a drop whose proof used any caller `ObservedRange` is corpus-dependent and the caller keeps it only on a strictly higher paired authoritative score. A rewrite that would break the frozen-topology rule is refused as `SaturatedInputError::FrozenTopology` (`check_frozen_topology` against the input). Core scans no corpus and scores nothing, and the rewrite is not part of the Safe compaction pipeline.

**Single-input MINIMUM / MAXIMUM bypass (Issue #905).** `bypass_single_input_aggregates(creature, AggregateBypassScope)` in `compact_aggregate_bypass.rs` returns an `AggregateBypass` (`creature`, `bypassed: Vec<BypassedAggregate { uuid, exact }>`, `removed_neurons`, `removed_synapses`, with `changed()` and `exact()`) or an `AggregateBypassError` (`InvalidCreature`, `FrozenTopology`; non-exhaustive). The scope is `Exact` or `Candidates` (non-exhaustive). A hidden, non-frozen MINIMUM or MAXIMUM with exactly one inward synapse computes `w_in·x + bias`, so it is bypassed only when its source is listed before it (or is an observation), every outward synapse goes forward to a listed hidden or output consumer that is not an aggregate (IF, MINIMUM, MAXIMUM), and no frozen neuron or synapse is touched (struct marks are read, and `check_frozen_topology` against the input is the backstop, answering `AggregateBypassError::FrozenTopology`). **Exact** covers the identity case (weight 1, bias ±0, the #903 case): every outward synapse must be its consumer's only inward synapse, and either the bias is -0 (so `x·1 + -0` is bit for bit `x`) or the consumer's f32 bias is not -0 (a +0 bias turns an `x` of -0 into +0, which only changes a sum whose accumulator is -0). The outward synapse is retargeted to the source in place, keeping its weight and role, and no bias changes; any non-aggregate consumer qualifies, STEP and BIPOLAR included, because the consumer's sum is the same bits. **Candidates** (scope `Candidates` only) covers the general affine case and the identity cases that fail the exact check, into untyped edges whose consumers are not discontinuous (STEP, BIPOLAR and the other discontinuous squashes are left alone, since an ulp can flip them). Each edge becomes source to consumer with weight `f32(out·in)` and the consumer bias gains `f32(out·bias)`; if the consumer already has an untyped edge from the source the weights are added, and an exact cancellation removes that edge rather than leaving a zero weight, unless that would leave a hidden consumer with no inward synapse, in which case the bypass is declined. `compose_affine(out_weight, scale, offset) -> Option<AffineComposition { weight, bias_delta }>` is the one affine composition helper (#906 reuses it): the factors are read as f32, the product is rounded once to f32, and it answers `None` for a non-finite input or output or a zero composed weight, so no zero-weight synapse is ever created (#908). The aggregate and its inward synapse are then removed with the canonical #894 orphan cascade (a source left with no outward synapse goes too). The result's synapses are re-sorted into canonical `(from, to, type)` order, so it passes `creature_validate`. Neurons are applied one at a time in listing order and re-checked on the updated creature. The domain is finite observations, like the IDENTITY relay fold. The `Candidates` result is rounding-changing: the caller keeps it only on a strictly higher paired authoritative score, one paired batched score for the whole result; core scores nothing. `neat-core/tests/aggregate_bypass.rs` is the gate.

**Squashes proven affine on caller ranges (Issue #906).** `bypass_affine_squashes(creature, ranges: &[ObservedRange])` in `compact_affine_squash.rs` returns an `AffineSquashBypass` (`creature`, `bypassed: Vec<BypassedAffineSquash { uuid, squash, scale }>`, `removed_neurons`, `removed_synapses`, with `changed()`) or an `AffineSquashError` (`InvalidRange`, `InvalidCreature`, `FrozenTopology`; non-exhaustive). A hidden, unfrozen ABSOLUTE, RELU, SELU, LeakyReLU or HARD_TANH neuron whose preactivation `bias + Σ w·x`, bounded from the caller's `ObservedRange`s with the same interval and f32 rounding margin as the #900 flat proof (`preactivation_bounds` in `compact_flat_squash.rs`), lies in one linear region computes `k · preactivation`: ABSOLUTE strictly positive k=1 and strictly negative k=-1; RELU strictly positive k=1; SELU strictly positive and at or below the scorer's 709 input cap (`SELU_PREACTIVATION_CAP`; above it the scorer holds the input at 709, so a range reaching past the cap is declined) k=`SELU_LAMBDA`; LeakyReLU strictly negative k=`LEAKY_RELU_ALPHA` (0.01); HARD_TANH inside [-1, 1] k=1. Each k is read from the canonical constants in `squash.rs`, and the scaled interval must also stay inside the squash's limit range. A source with no range (an observation) or a non-hidden source listed after the neuron is not bypassed. Every outward synapse must be untyped and go forward to a listed hidden or output consumer that is not IF, MINIMUM, MAXIMUM or a discontinuous squash (STEP, BIPOLAR and the rest), since an ulp can flip those; a hard tanh consumer is allowed. For a consumer edge of weight `o`, each inward source gets an edge of weight `f32(f32(o·k)·w)` and the consumer bias gains `f32(f32(o·k)·bias)`, through #905's `compose_affine` (no second composition helper). An existing untyped edge from the same source is merged, and an exact cancellation removes it rather than leaving a zero-weight synapse (#908), unless that would leave a hidden consumer with no inward synapse, which declines the bypass. A bypass that would add more synapses than it removes is declined, so the synapse count never grows (the neuron goes). The neuron and its inward synapses are removed with the canonical #894 orphan cascade and the synapses are re-sorted into canonical order. Frozen structure is never touched, and `check_frozen_topology` against the input is the backstop (`AffineSquashError::FrozenTopology`). Neurons are processed in listing order on the updated creature, so a chain is bypassed in one call. Core scores nothing: a changed result is rounding-changing and corpus-dependent, so the caller keeps it only on a strictly higher paired authoritative score, one paired batched score for the whole result. It is not part of `compact_creature`. `neat-core/tests/affine_squash_bypass.rs` is the gate.

**Dominated MINIMUM / MAXIMUM inputs (Issue #902).** `drop_dominated_aggregate_inputs(creature, &[ObservedRange { uuid, min, max }], &[AggregateTrace { target, sources, records }], feedback_loop)` (`neat-core/src/compact_aggregate_dominance.rs`) removes a MINIMUM input whose f32 product bound lies above the smallest upper bound among the other inputs (MAXIMUM: below the largest lower bound), or ties it at a nonzero value; a tie at zero is kept because the two zeros could differ in sign, and the kept input with the smallest upper bound (largest lower bound) is never dropped, so at least one input stays. NaN products never win the comparison, so the aggregate value is unchanged bit for bit when the bounds hold. An observation is bounded only by the caller's `ObservedRange`; a `constant` neuron by its clamped bias; any other neuron by its squash profile range widened to include 0 (NaN clamps to 0), intersected with a caller range when given (a range that contradicts the profile makes the source unbounded); a backward or self read is widened to include the initial 0; an unbounded source never drops and never dominates. After the drop, Safe compaction (`CompactMode::Safe`, the #894 fixed point) removes what the drop orphans, such as a hidden neuron whose only outward synapse was a dropped input; with no drop the creature is returned unchanged and compaction is not run, and a drop clears the memetic record. `validate_observed_ranges` (`neat-core/src/compact_observed_range.rs`) refuses an unknown uuid, a non-finite or reversed bound, or a uuid listed twice (`ObservedRangeError::InvalidRange`, naming the uuid); the errors are `AggregateDominanceError::{InvalidCreature, Range, Trace, Compact}`. The trace route proves a drop with a full pass instead of bounds: an `AggregateTrace` lists, for one MINIMUM or MAXIMUM neuron, the `f32` value each inbound source read on every record of the caller's corpus (`sources` is exactly the set of the neuron's inbound `from_uuid`s, each once; `records` has one row per record, in `sources` order). Core simulates the forward pass per record in `f32` (`value * (weight as f32)`, MINIMUM keeps the first strictly smaller product from `+INFINITY`, MAXIMUM mirrors, the sentinel leaves the bias alone) and, per neuron after the bounds route, visits the remaining inputs in synapse order, keeping a removal only if on every record the aggregate of the remaining kept inputs is bit-identical to the aggregate of the full original inbound set; ties, signed zero and NaN are decided by that comparison, and the last input is never removed. A trace drop is always corpus-dependent, so the trace must cover every record of the scorer's corpus. A refused trace is `AggregateDominanceError::Trace`, naming the target: an unknown, non-aggregate or constant target, a target traced twice, sources that are missing, extra or repeated, no records, or a record whose length differs from `sources`. Each `DroppedAggregateInput` carries `from_uuid`, `to_uuid`, `dominated_by` (`Some` kept input for a bounds drop, `None` for a trace drop) and `corpus_dependent`. `ObservedRange` is the range evidence other corpus-dependent rewrites can reuse; core scans no corpus. `AggregateDominanceDrop::corpus_dependent()` is true when any drop used a caller range or a trace, and `AggregateDominanceDrop::requires_scoring()` is true when that holds or when Safe compaction rewrote anything after the drop (`AggregateDominanceDrop::compaction` lists the rules; the identity-chain fold and constant rewrites can move an `f32` term by an ulp, and they act on structure unrelated to the drop); such a candidate must go through `score_dominated_aggregate_inputs(creature, ranges, traces, feedback_loop, scorer, expired)`, which scores the creature as given and the candidate and keeps the candidate only on a strictly higher score with no lower out-of-sample score (the `score_verified_prune` rule), returning an `AggregateDominanceReport`. A drop proven by profile and constant bounds alone, with no compaction rewrite after it, is exact for every input (`requires_scoring()` is false) but is not part of the Safe pipeline. There is no JSON or WASM entry point yet.

### Signature merge (Issues #847, #848, #849 and #850)

`merge_shared_signature_neurons` (part of #811) merges hidden neurons that share
the same inward sources and synapse roles with proportional weights, folding the
removed neuron's outward weights and biases into the earliest member. These
relations apply: exact twins (any squash, bit-identical weights and bias),
`IDENTITY` (`B = k*A + c`) and `COMPLEMENT` (`B = k*A + 1 - k - c`), plus, when
`c = 0` within tolerance (Issue #848): scale (`RELU`/`LeakyReLU` at `k > 0`,
`B = k*A`; `SQRT` at `k > 0`, `B = sqrt(k)*A`), `ABSOLUTE` (`B = |k|*A`),
threshold (`STEP`/`BIPOLAR` at `k > 0`, `B = A`), and mirrors at `k = -1` (odd
squashes `B = -A`, even squashes `B = A`, `LOGISTIC` `B = 1 - A`). `STEP` and
`BIPOLAR` are declined at `k < 0` because both map 0 to their low value; every
other point-wise squash (`RELU6`, `SELU`, `ELU`, `Softplus`, `Swish`, `Mish`,
`GELU`, `BENT_IDENTITY`, `Exponential`, `LogSigmoid`, `StdInverse`) stays
exact-twin only. Issue #849 adds `IF`: two hidden `IF` neurons reading the same
sources in each role, whose condition weights share one positive factor and whose
positive and negative weights share one factor `k` (a standard edge counts as
positive), merge as `B = k*A + bias_B - k*bias_A`. It declines
a group with any recurrent or self-loop member (the whole group is left unmerged) and any removed neuron feeding an aggregate other than `IF`
(`MAXIMUM`, `MINIMUM`), a constant or an unparsable-squash target.
Issue #850 lets a removed neuron feed an `IF` target: the survivor's edge in the
same role absorbs `alpha * w_B`, the `IF` bias is untouched, and `beta * w_B`
rides a bias-1 support constant's edge in that role (the first bias-1 constant
listed before the `IF`, else a minted `constant-N` while fewer than three
constants exist, else the merge is declined). It
iterates to a fixed point, then self-guards: if the exactness probe sees an output
move beyond its tolerance (`max(1e-5, 1e-4 * scale)`), the input comes back unchanged. It is **not** wired into
`compact_creature` or `cleanup_creature` (the #775 freeze, #779 parity
unchanged) and has no WASM export yet.

### Creature validation contract (Issue #559)

`neat-core/src/creature_validate.rs` is the Rust home of NEAT-AI's
`src/architecture/CreatureValidate.ts` — the fleet's one definition of a valid
creature. NEAT-AI-Forests shipped an invalid creature that `Creature.validate()`
would have caught; the fix is a single definition Rust consumers call natively
and NEAT-AI calls over the existing WASM boundary.

**This issue lands the contract only** — the types, the error model, the rule
order and the input format — so the two rule ports can be worked in parallel
against a fixed interface.

```rust
pub fn creature_validate(creature: &CreatureExport, options: &ValidateOptions)
    -> Result<ValidationStats, ValidationFailure>;
```

| Piece | What it fixes |
|-------|---------------|
| `ValidateOptions` | `forward_only` forces `feedback_loop` to `Some(false)`; otherwise only an explicit `Some(false)` rejects `from > to`. `neurons: Some(0)` is **skipped** (TypeScript truthiness) while `connections: Some(0)` **is** checked (`Number.isInteger`) |
| `ValidationStats` | the `stats` object `creatureValidate` returns: `input`, `constant`, `hidden`, `output`, `connections` |
| `ValidationFailure` | `class` (`TopologyError` / `ValidationError`), the verbatim `reason`, the human-readable `message`, and the `neuron_index` / `synapse_index` it stopped on |
| `VALIDATION_REASONS` / `TOPOLOGY_REASONS` | the `ValidationErrorName` and `TopologyErrorReason` unions verbatim, so NEAT-AI rehydrates the right error type with no translation table |

The reason lists are the single home of the permitted `reason` values and are
checked at **compile time**: each list is internally distinct and the two are
disjoint, so a name copied into the wrong union fails the build. The failure
constructors reject a reason outside their class rather than sending NEAT-AI a
string it cannot rehydrate. Rule evaluation order is part of the contract — the
numbered table in the module documentation is what both ports implement, first
failure wins.

**Input format.** A creature arrives as the `CreatureExport` this crate already
parses, extended by two optional fields — `NeuronExport::id` (signed: output
neurons carry negative ids, NEAT-AI #1958) and `CreatureExport::memetic`
(`biases`, `weights`, with every other key preserved verbatim). Both default to
absent and are skipped on output, so existing `parse_creature_json` callers and
already-written creature files round trip byte-identically. The export form is
index-free, so indices are derived exactly as `compile_creature` derives them:
`0..input` are the implicit input neurons (`input-N`, `id == index`), and
`input + i` is `neurons[i]`.

**What stays host-side** (NEAT-AI#3802): `neuron.creature !== creature`, the
`neuron.index` vs loop-position check, `neuron.validate()` and the `debugWrite` diagnostics
dump all depend on JavaScript object identity or the host filesystem. The
failure's neuron/synapse index is what lets the host run those against the same
neuron the shared rules stopped on.

Both halves of the table are ported, so `creature_validate` evaluates every
rule and returns `ValidationStats` for a creature that breaks none of them. It
is reachable natively and over the WASM boundary, and replayed against the
TypeScript conformance corpus — Issue #562, below.

### Neuron rules ported (Issue #560)

Rules 1–22 — everything `CreatureValidate.ts` evaluates before its synapse walk
— now run in Rust, in the TypeScript's own order, with the message text
reproduced verbatim so NEAT-AI's error-message tests keep passing across the
boundary. Rules 23–31 (synapses, `forwardOnly`, memetic) are Issue #561 and run
straight after them.

Two derivations make the port work on the index-free, id-optional export form:

| Derivation | Rule |
|------------|------|
| Indices — `0..input` are the implicit input neurons, `input + i` is `neurons[i]` (as `compile_creature` derives them) | the walk position every rule reads |
| Ids — input `= index`, output `= -(outputIndex + 1)`, everything else its exported `id` or a deterministic hash of its UUID | rules 4–7, mirroring NEAT-AI's loader, which assigns ids *before* `creatureValidate` runs |

Without the id derivation every modern export — NEAT-AI writes UUIDs, not ids —
would fail rule 4. Because inputs and outputs take derived ids, rules 7, 10 and
21 cannot fail for a `CreatureExport`, and rule 19 is unreachable in both stacks
behind rule 8; all four are ported and covered anyway so the two files stay
line-for-line comparable.

**One implementation per invariant.** `creature_validate` and
`validate_structural_integrity` ask the same wiring questions but answer them
differently — a TypeScript message here, a numeric code and neuron index there —
so neither can call the other. What they share now lives in
`neat-core/src/topology_invariants.rs`: `ConnectionIndex` (inward/outward degree
and the inward synapse list, built once in `O(neurons + synapses)` so no caller
rescans the synapse list per neuron), `hidden_wiring_fault` and
`if_neuron_fault`. Mutating any of the three fails tests on **both** sides.

```mermaid
flowchart TD
    CE["CreatureExport"] --> D["derive indices + ids"]
    D --> W["neuron walk<br/>rules 1-22"]
    D --> CI["ConnectionIndex"]
    CI --> W
    CI --> VSI["validate_structural_integrity"]
    SI["topology_invariants<br/>hidden_wiring_fault / if_neuron_fault"] --> W
    SI --> VSI
    W -->|"first violated rule"| F["Err(ValidationFailure)<br/>TypeScript message"]
    VSI -->|"first violated rule"| C["[code, neuron index]"]
    W -->|"rules 1-22 pass"| N["synapse walk<br/>rules 23-31 (#561)"]
```

```mermaid
flowchart LR
    C["CreatureExport<br/>+ id, + memetic"] --> V["creature_validate"]
    O["ValidateOptions<br/>forward_only → feedback_loop = false"] --> V
    V -->|"no rule broken"| S["Ok(ValidationStats)"]
    V -->|"first violated rule"| F["Err(ValidationFailure)<br/>class + reason + message + index"]
    F --> T["NEAT-AI rehydrates<br/>TopologyError / ValidationError"]
    F --> H["host-only checks<br/>identity, neuron.validate(), debugWrite"]
```

#### Synapse, forward-only and memetic rules (Issue #561)

Rules 23–31 of that table run behind `creature_validate` and are callable on
their own:

```rust
pub fn validate_synapse_and_memetic_rules(
    creature: &CreatureExport,
    options: &ValidateOptions,
    stats: &mut ValidationStats,
) -> Result<(), ValidationFailure>;
```

`stats` is the same object the neuron walk fills — this half adds the
connection tally and leaves the neuron counters alone, exactly as the
TypeScript threads one `stats` literal through both halves. It evaluates, first
failure wins: the single synapse pass (no synapse into an input neuron; no self
connection under `forward_only`; sorted by `(from, to, type)`; no duplicate
triple, and a pair repeated only into an `IF` target; no
`from > to` when `feedback_loop` is an explicit `Some(false)`), then the
`connections` count, then — for a forward-only creature — `topology_ops`'
`validate_topology_typed`, `validate_structural_integrity` and `detect_cycles`,
and
finally the memetic cross-references.

Two details a caller can trip over:

- **`feedback_loop` is a tri-state.** `None` and `Some(true)` both allow a
  recursive synapse; only `Some(false)` rejects one, and `forward_only: true`
  forces that `Some(false)` whatever the caller asked for.
- **Memetic entries match on neuron identity, not position.** A reference names
  its neuron by runtime **id** or by wire **UUID** (see below), never by array
  index, so a creature whose ids differ from its positions still resolves.

##### Both memetic weight forms

`memetic.weights` is written by NEAT-AI in **two** shapes, and neither is
legacy:

| Form | Shape | Written by |
|------|-------|------------|
| `MemeticWeights::Rows` | `[{ "fromUUID": …, "toUUID": …, "weight": … }, …]` | `MemeticWireExport.ts` — any JSON that leaves the process |
| `MemeticWeights::ById` | `{ "<fromId>": [{ "toId": …, "weight": … }, …] }` | the in-memory `MemeticWeightsInterface` `creatureValidate` sees host-side |

`MemeticWeights` is the single home of that either/or: it dispatches on the
JSON shape (so a value that is neither names both shapes it could have been),
and serialises back in **whichever form was read**, keeping the byte-identical
round trip. Rule 31 resolves the rows by wire UUID — `input-N`, `output-N`, or
the stable `uuid`, the same vocabulary the synapses use — and the map by
runtime id. `biases` keys are read in both vocabularies for the same reason. A
reference that resolves in neither is still `Validation` / `MEMETIC`: accepting
both forms never accepts a neuron that does not exist.

Modelling only the map caused a production failure where a sampler creature
carrying the row form could not parse, exiting with `Creature JSON error:
invalid type: sequence, expected a map`. Supporting both forms resolved the
issue.

##### Pruning — rule 31's inverse (NEAT-AI-Lamarck#197)

Rule 31 refuses a creature whose memetic record names structure that is gone,
so **any** consumer pass that removes a neuron or a synapse must prune the
record with it. That prune lives here, beside the rule:

| Call | Use |
|------|-----|
| `CreatureExport::prune_memetic()` | prune the record the creature carries |
| `MemeticExport::prune_to(&creature)` | prune a record held separately |

Both drop **only dangling** references — a bias whose neuron is gone, a weight
whose synapse is gone — resolved through the same id-or-UUID vocabulary rule 31
reads. Everything else survives: `MemeticExport::extra` (`generation`, `score`,
`ancestry`) verbatim, every still-resolving delta, and the record itself even
when it empties. A *malformed* row or entry (missing `toUUID`, `toId` or
`weight`) is a defect in the record as supplied rather than something a removal
caused, so it is left for rule 31 to report instead of being silently deleted.
Adding structure resolves every existing key, so a prune after a pure append is
a no-op; the operation is idempotent.

Without a shared prune every downstream repo hand-rolls one, and the blunt
version (`memetic = None`) throws away the fine-tuning history the record
exists to carry — which is what NEAT-AI-Lamarck#197 hit when an unpruned
synapse removal made rule 31 refuse the rewire and a whole candidate strategy
silently produced nothing.

```mermaid
flowchart LR
    R["consumer removes a<br/>neuron or synapse"] --> P["CreatureExport::prune_memetic()"]
    P --> K["kept: extra, resolving<br/>biases and weights"]
    P --> D["dropped: dangling<br/>references only"]
    K --> V{"creature_validate<br/>rule 31"}
    D --> V
    V --> OK["Ok — the record still<br/>describes real structure"]
```

```mermaid
flowchart LR
    W["synapse walk<br/>rules 23–27"] --> N["connections count<br/>rule 28"]
    N --> FWD{"forward_only?"}
    FWD -- yes --> T["topology_ops<br/>validate_topology_typed →<br/>validate_structural_integrity →<br/>detect_cycles"]
    FWD -- no --> M["memetic rules<br/>rule 31"]
    T --> M
    M --> S["Ok(()) — stats.connections tallied"]
```

#### Both consumers, and conformance (Issue #562)

The ported rules are now reachable by both consumer kinds, and proven to agree
with the TypeScript they replace.

**Rust consumers** call `creature_validate` straight off the crate root
(NEAT-AI-Forests and friends); the entry point carries worked doctests for a
valid creature and a rejected one, and `cargo test --doc` is part of the gate.

**NEAT-AI** calls the same code over the WASM boundary as
`creature_validate(request: string) -> string`. The ABI is **JSON in, JSON
out** — the other exports take scalar arguments or flat arrays, and neither
fits a whole creature in and a structured failure out:

```jsonc
// in
{ "creature": { /* CreatureExport */ },
  "options": { "neurons": 3, "connections": 2, "feedbackLoop": false, "forwardOnly": true } }

// out — one of
{ "ok": true,  "stats": { "input": 1, "constant": 0, "hidden": 1, "output": 1, "connections": 2 } }
{ "ok": false, "failure": { "class": "ValidationError", "reason": "NO_INWARD_CONNECTIONS",
                            "message": "hidden neuron h1 has no inward connections",
                            "neuronIndex": 1, "synapseIndex": null, "malformed": false } }
```

Keys the creature carries beyond `CreatureExport` are ignored, but an **unknown
option key is a failure** — silently ignoring `forwardonly` would validate a
production creature under the wrong rules and call it healthy. The creature is
deserialised with serde alone, deliberately not through `parse_creature_json`,
whose width check would shadow rules 2 and 3.

**Malformed input cannot panic.** A panic in WASM aborts the module and
`catch_unwind` is unavailable there, so the boundary is built not to panic:
anything that is not a request comes back as an ordinary structured failure
carrying `"malformed": true` and a `MALFORMED_REQUEST:` message — the JSON twin
of `topology_ops`' `MALFORMED_BUFFER`. Two faults are refused before a rule
runs: a payload serde cannot read, and a creature declaring more than
`MAX_REQUEST_NEURONS` neurons (the ceiling `compile_creature` already enforces),
because the walk allocates one entry per neuron before the first rule. The whole
ABI lives in `neat-core/src/creature_validate_json.rs`, so it is covered by
`cargo test` rather than only in a browser; `wasm_exports.rs` is a rename over
it.

```mermaid
flowchart LR
    JS["NEAT-AI TypeScript"] -->|request JSON| W["wasm_exports<br/>creature_validate"]
    RS["Rust consumers"] -->|CreatureExport| V["creature_validate"]
    W --> J["creature_validate_json"]
    J -->|"not a request,<br/>or too many neurons"| MF["failure<br/>malformed: true"]
    J --> V
    V -->|"Ok(stats)"| OK["ok: true + stats"]
    V -->|"Err(failure)"| ERR["ok: false + class,<br/>reason, message, indices"]
```

**Conformance.** NEAT-AI's language-neutral corpus (NEAT-AI#3801) is vendored
under `neat-core/tests/fixtures/creature_validate/` — bytes, source commit and
checksums recorded there — and replayed by
`neat-core/tests/creature_validate_conformance.rs`. Every replayed case must
produce the same error class, the same `reason` and the same message text; the
happy paths must produce the same five counters.

Ten of the 47 cases describe something the wire shape cannot express, all of
them consequences of the input format Issue #559 fixed rather than of a rule
that was dropped: a non-integer count or id serde rejects at the parse
boundary, an input neuron carrying its own id (inputs are implicit), an output
neuron's declared id (ids are derived), and the host-only `neuron.index` check.
None is skipped — each is declared in the runner with why it diverges *and*
what this crate does instead, and that behaviour is asserted too, so a stale
declaration or a changed outcome fails the test.

**What stays host-side** is unchanged: `neuron.creature !== creature`,
`neuron.index`, `neuron.validate()` and the `debugWrite` diagnostics dump all
read JavaScript object identity or the host filesystem. The failure's
`neuronIndex` / `synapseIndex` is what lets NEAT-AI run those against the same
neuron the shared rules stopped on.

### The whole creature (NEAT-AI#4452)

`CreatureExport` is what the arithmetic needs. A creature on disk holds more:
its own tags, tags on its synapses, a training trace, a memetic record in the
order the file chose. `Creature` (`neat-core/src/creature_type.rs`) is all of
it, and is the type the steps of NEAT-AI#4449 move onto.

```rust
let mut creature = Creature::from_json(&text)?;          // or Creature::load, with options and a report
creature.set_weight("input-0", "output-0", SynapseType::Standard, 0.5)?;
creature.tags_mut().set("approach", "trained");
creature.validate(&ValidateOptions::default())?;         // the same rules as creature_validate
let pruned = cleanup_orphaned_neurons(creature.structure())?;
creature.replace_structure(pruned.creature);             // tags, traces and memetic follow their neurons
let text = creature.to_json()?;                          // or to_trace_json, with the training trace
let outputs = creature.activate(&[0.25, 1.0])?;          // one record; compile_creature is for many
```

- **Neurons are named by UUID** in every call and everything saved. No index and
  no runtime id leaves the type.
- **What is saved is what `JSON.stringify(creature.exportJSON())` prints** in
  NEAT-AI, byte for byte. `js_json` holds JavaScript's number and key-order
  rules, which `serde_json` does not follow.
- **Loading does what NEAT-AI's `fromJSON` does**: old files are brought up to
  date, weights are clamped, duplicate synapses are merged, and a forward-only
  creature is repaired. `LoadReport` counts what changed. The few places where
  the two differ on purpose are listed at the top of `creature_load.rs`.

Over the WASM boundary it is `creature_round_trip(request) -> response`
(`creature_round_trip_json.rs`): a creature in, the same creature or the reason
it was refused out. `neat-core/tests/creature_round_trip.rs` replays recorded
TypeScript answers, and NEAT-AI's parity gate runs both languages over its own
fixtures.

### The first creature of a run (Issue #1148)

`Creature::new` (`neat-core/src/first_creature.rs`) makes a random creature with
every input connected to every output. `Creature::with_layers` puts hidden layers
between them. Its weights are as often negative as positive, with hidden layers or
without. `Creature::for_problem` chooses the layer and the squashes from what
is known about the problem, and `Creature::for_dataset` also looks at the records.

```rust
let hints = ProblemHints { cost: Some("MSE".into()), ..Default::default() };
let creature = Creature::for_dataset(&records, &hints, &mut || rng.random())?;
write_training_dir(dir, &TrainingDataConfig::new(2, 1), &records, 1_000)?;
```

`write_training_dir` writes records as the files that the training readers read.
`neat-core/tests/first_creature.rs` holds these to creatures that NEAT-AI's
TypeScript made of the same random numbers. Where they differ on purpose is listed
at the top of `first_creature.rs`.

### One random change (NEAT-AI#4453)

`Creature::mutate` (`neat-core/src/mutate.rs`) makes one of NEAT-AI's random
changes to a creature. The caller supplies the random numbers, so a seeded or
recorded run makes the same choice every time.

```rust
let mutation = creature.mutate(MutationOperator::SubSelfConnection, None, &mut || rng.random())?;
// Some(mutation) says which neuron changed; None says nothing could be
```

`SubSelfConnection` removes a neuron's connection to itself, and
`SubBackConnection` a connection from a neuron to an earlier one.
`AddSelfConnection` and `AddBackConnection` add what those two remove.
`AddConnection` adds one from any neuron to a later one, and `AddSkipConnection`
one around the longest run of neurons in single file. `ModifyWeight` and
`ModifyBias` move one number a random step, and one beyond its limit back
towards it. `ModifySquash` gives a neuron another squash, and `SwapNeurons`
swaps the squash and bias of two. Both fit the neurons' connections to what they
now compute, and change nothing where that cannot be done. `AddNeuron` adds a
neuron between two others, and `SubNeuron` and `SubConnection` take a neuron or
a connection away, with whatever that strands. `Creature::mutate_with` takes
`MutationOptions`, which tune them. Where these differ from the TypeScript on
purpose is listed at the top of `mutate.rs`.

`Creature::repair` then makes every neuron one that can be computed: it removes
what feeds nothing, connects what hears nothing, and can leave the creature
running only forward.

Over the WASM boundary `mutate_creature_turn(request, random) -> response`
(`mutate_turn_json.rs`) gives a creature its whole turn, every mutation and the
repair, because copying a large creature costs far more than changing it. `random`
is the host's own `() => number`. `neat-core/tests/mutate.rs` replays recorded
TypeScript mutations and repairs.

### Setting a training run up (NEAT-AI#4488)

`depth::Wiring` (`neat-core/src/depth.rs`) is which neurons feed which, by index.
From it come each neuron's depth, which is its longest path from an input, the
serial chains, where one neuron after another is alone at its depth, and whether
a neuron is near the inputs, near the outputs or between them.

```rust
let wiring = Wiring::from(&creature);
let depths = wiring.depths();
let chains = wiring.serial_chains();
```

`synthetic_connections` chooses the connections a creature lacks between one depth
and the next, for training to try at weight 0, and `untrained_connections` says
which of them it left there. `TrainingConfig` fills in the settings NEAT-AI's
training options leave out, and `TrainingOptions::from_json` refuses an option
NEAT-AI no longer has.

`probe_gradient_depth` measures how much gradient reaches the hidden neurons of
each depth, and of the longest serial chain, and counts what stopped it where it is 0:
a flat squash, a lost `MINIMUM` or `MAXIMUM`, an `IF`, a weight of 0. It changes
nothing and draws no random number, and no trainer calls it.

Over the WASM boundary these are `neuron_depths`, `serial_chains`, `layer_bucket`,
`synthetic_connections`, `untrained_connections`, `training_config` and
`gradient_depth`. `neat-core/tests/training_support.rs` and
`neat-core/tests/gradient_depth.rs` replay the TypeScript's recorded answers.

### How alike two parents are (NEAT-AI#4477)

`genetic_distance::genetic_compatibility` (`neat-core/src/genetic_distance.rs`) is
the share of the smaller parent's hidden neurons that the other one has too, from
0 to 1. A neuron is shared when it has the same UUID in both. A
`legacy-neuron-…` name never is: it is made up for a neuron from a file older
than UUIDs, so two unrelated files can both hold it. NEAT-AI's TypeScript counted
such a match.

```rust
let alike = mother.genetic_compatibility(&father);
```

Over the WASM boundary this is `genetic_compatibility`, which takes each parent's
hidden UUIDs as a JSON array. `neat-core/tests/genetic_distance.rs` replays the
TypeScript's recorded answers.

### Giving a father his mother's names (NEAT-AI#4478)

Crossover pairs neurons by UUID, and parents that grew apart can hold the same
neuron under two names. `Creature::aligned_to` gives a father neuron the UUID of
the mother neuron it matches. When the parents share too few hidden neurons, the
match is by location: the same number of steps from the same input, output or
shared neuron, the same sign of the strongest incoming weight, and the same rank
by it. After that, hidden neurons with the same connections match.

```rust
let aligned = father.aligned_to(&mother, 0.2);
```

`father_renames` gives only the pairs of names, and so does the WASM export of the
same name, as `[["his","hers"]]`: the caller has the father, and copying him back
costs more than matching him. For the same reason the export takes the synapses
as numbers, `from, to, weight` by position, beside the JSON of the names. A `legacy-neuron-…` name is not shared here either, and is
never given to the father. `neat-core/tests/father_alignment.rs` replays the
TypeScript's recorded answers.

### Making a child of two parents (NEAT-AI#4479)

`Creature::breed` (`neat-core/src/crossover.rs`) crosses a mother and a father, who
should first have her names. Each neuron comes from one of them, with all that it
hears. Parents less alike than `genetic_compatibility_threshold` are grafted: his
neurons take the places of those of hers they are most like. Below
`inter_species_crossover_threshold` too, a piece of the father is planted in the
mother, or his weights are blended into hers.

```rust
let child = mother.breed(&father, &options, &mut random, &mut fresh_uuid)?;
```

The answer is `None` when the parents have no child this time: it would be a copy of
one of them, no neuron order fits both, or something frozen would be lost. The
caller gives the random numbers and the UUIDs of new neurons. A `legacy-neuron-…`
name in both parents is two neurons, and when both reach the child one gets a new
UUID. The child has no memetic record: see [What a creature remembers](#what-a-creature-remembers-neat-ai4490).

Over the WASM boundary `breed` (`breed_json.rs`) makes a child in one call. The
creatures go in and out as JSON, and their many plain synapses as numbers beside it,
which halves the time for large parents. `neat-core/tests/crossover.rs` replays
the TypeScript's 90 recorded children, draw for draw.

### What a creature remembers (NEAT-AI#4490)

A memetic record holds the biases and weights that a creature had before they were
changed, and the score it had with them. `neat-core/src/memetic.rs` has what is done
with one:

```rust
// A creature that was just made from `parent` takes up its record, or starts one.
if !child.inherit_memetic(&parent) {
    child.start_memetic(&parent, parent_score);
}
// The creature that a record describes. `source` stays as it is.
let whole = source.restored(&record, source_score)?;
```

Neither gives a record to a creature of another shape than its parent, nor
`restored` a creature that lacks a neuron the record names. `memetic_momentum` says
where each bias and weight has been heading, and `next_ancestry` is what the next
generation's record keeps of this one, for fine-tuning.

Over the WASM boundary `breed` and `mutate_creature_turn` keep the record
themselves. A mutation does it when the request has `remember`. `restore_memetic` and
`memetic_history` (`memetic_json.rs`) are the other two. `neat-core/tests/memetic.rs`
replays the TypeScript's recorded answers.

### Choosing the parents (NEAT-AI#4480)

`parent_choice` (`neat-core/src/parent_choice.rs`) works on numbers, never on
creatures. A candidate is its position in the caller's order, and so is the answer.

```rust
let ranking = FitnessRanking::new(&scores)?;
let size = tournament_size(scores.len(), &TournamentBounds::default());
let mother = ranking.tournament(size, 0.5, &mut random)?;
```

- `FitnessRanking` ranks the candidates once and chooses many times: `power` by
  rank, `fitness_proportionate` by score, `tournament` from a few drawn at random.
- `shared_fitness` and `group_relative_advantages` make the scores to rank by when
  a species should not win by its size, or is measured against its own members.
- `soft_compatibility_gate` and `most_diverse` choose a father by how alike he and
  the mother are. They ask the caller about one candidate at a time, because
  comparing large creatures is slow.

The caller gives the random numbers. A power of 0 or less chooses the last
candidate, where the TypeScript chose nobody. The WASM exports have the same names.
`neat-core/tests/parent_choice.rs` replays the TypeScript's 89 recorded answers,
draw for draw.

## Related Repositories

The NEAT-AI project is split across seven public repositories. Each focuses on one concern and composes with the others as shown below.

`neat-core` keeps the **per-sample** training primitives (`propagate_topological_loop_with_roles`, `mse_mean_streaming`, the topology helpers); the `trainDir` **epoch** loop and its journal, CLI apply policy and `traceStore` layout stay in NEAT-AI-Backpropagation. The rule and the gate that enforces it live in [`AGENTS.md`](AGENTS.md#ownership-fence-issue-544) (Issue #544).

| Repository | Role |
|------------|------|
| [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) | Primary Deno/TypeScript neural-network engine (evolution, training, WASM activation). |
| [NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core) | Shared native Rust library (`neat-core`) with numerics, topology helpers, and the chunked `.bin` training stream. |
| [NEAT-AI-Discovery](https://github.com/stSoftwareAU/NEAT-AI-Discovery) | Rust discovery module invoked by NEAT-AI via Deno FFI to search architectures and hyper-parameters. |
| [NEAT-AI-Snapshot](https://github.com/stSoftwareAU/NEAT-AI-Snapshot) | Creature/genome snapshot format and fixtures produced by NEAT-AI and consumed by downstream tools. |
| [NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer) | Production forward-only scoring application built on `neat-core` through a pinned release tag. |
| [NEAT-AI-Explore](https://github.com/stSoftwareAU/NEAT-AI-Explore) | Visualiser for creatures that reads NEAT-AI-Snapshot data. |
| [NEAT-AI-Examples](https://github.com/stSoftwareAU/NEAT-AI-Examples) | Worked examples and tutorials that depend on NEAT-AI. |

### Dependency graph

```mermaid
graph TD
    Core[NEAT-AI-core<br/>Rust shared lib]
    Main[NEAT-AI<br/>Deno/TypeScript engine]
    Discovery[NEAT-AI-Discovery<br/>Rust, via Deno FFI]
    Snapshot[NEAT-AI-Snapshot<br/>creature data]
    Scorer[NEAT-AI-scorer<br/>Rust scorer app]
    Explore[NEAT-AI-Explore<br/>visualiser]
    Examples[NEAT-AI-Examples<br/>tutorials]

    Main -->|Deno FFI| Discovery
    Main -->|produces| Snapshot
    Scorer -->|release tag pin| Core
    Explore -->|reads| Snapshot
    Examples -->|depends on| Main
```

## Propagation to downstream repositories

Once an enhancement merges to `Develop` here, it flows automatically to the
next pull request raised in a consumer repository — no manual SHA bump is
required. The two consumer paths differ in mechanism but share the same Vibe
Coder hook (`bump-deps.sh` runs on every PR; the CI `quality` job then applies
the same gates `quality.sh` runs locally). The flow is guarded in the other
direction too: every pull request here compiles each registered consumer
against the candidate core, overriding its release-tag pin (the
`downstream-consumers` job, Issue #644), so a change that would break one cannot
merge before that consumer is migrated — see
[`RELEASING.md`](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow).

### NEAT-AI (Deno + WASM consumer)

- On every push to `Develop`, [`.github/workflows/wasm-bundle.yml`](.github/workflows/wasm-bundle.yml)
  builds `wasm_activation-pkg.tar.gz` and publishes a per-commit GitHub
  Release tagged `wasm-bundle-<SHA>`. Each Release carries three assets: the
  tarball, its `wasm_activation-pkg.tar.gz.sha256` sidecar, and the CycloneDX
  SBOM `wasm_activation-pkg.cdx.json`.
- The workflow's concurrency group is keyed on the **commit**
  (`${{ github.workflow }}-${{ github.ref }}-${{ github.sha }}`, Issue #717)
  with `cancel-in-progress: false`, so a later push never cancels an earlier
  commit's build: every `Develop` commit still gets its own Release, and only a
  duplicate run of the *same* SHA is deduplicated. `release.yml` carries the
  same group for the same reason — a cancelled run would leave a semver tag
  whose release never appears.
  `tests/scripts/workflow_concurrency_groups.bats` is the gate that fails if
  either drifts, or if a push-triggered workflow added later declares no group
  at all.
- NEAT-AI's `bump-deps.sh` invokes `./build.sh`, which downloads the matching
  bundle, verifies it against the `.sha256` sidecar, and updates `deno.json`'s
  `neatCore.rev` field in lock-step. The sidecar is the per-revision hash
  anchor: it ships with the revision it describes, so a `neatCore.rev` bump
  has a trustworthy hash for the *new* bundle rather than only the pin
  recorded for the old one.
- A fresh PR in NEAT-AI is therefore sufficient to pick up the latest
  `Develop` of NEAT-AI-core.
- The published bundle (and its CycloneDX SBOM) carries a Sigstore-backed
  build-provenance attestation, so a consumer can cryptographically confirm
  the tarball was produced by this workflow from the pinned commit before
  trusting it. Verify in the bump flow with:

  ```bash
  gh attestation verify wasm_activation-pkg.tar.gz \
    --repo stSoftwareAU/NEAT-AI-core
  ```

  Pinning by SHA and the post-publish content re-verification prove the
  bundle's *shape*; the attestation proves its *origin*, closing the
  published-artefact-substitution attack class.

### NEAT-AI-scorer (Rust + release tag pin)

- NEAT-AI-scorer is one of the registered consumers in
  [`scripts/downstream-consumers.txt`](scripts/downstream-consumers.txt) —
  with NEAT-AI-Backpropagation, NEAT-AI-Rebase, NEAT-AI-Forests, NEAT-AI-Ockham,
  NEAT-AI-Lamarck and NEAT-AI-Discovery — that the `downstream-consumers` gate compiles against
  every pull request here before it can merge (Issue #644).
- Like every other registered Rust consumer, `rust_scorer/Cargo.toml` pins a
  release tag:
  `neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v<semver>" }`
  (Issue #630). A consumer picks up a new core only when its own PR moves the
  pin with [`scripts/family-pins.sh`](scripts/family-pins.sh)
  ([Canonical `family-pins.sh`](#canonical-family-pinssh-issue-681)).
- A bad release is rolled back by re-pinning the last known-good tag.
- The `downstream-consumers` gate does not trust the pin: it appends a
  `[patch]` that points the pinned URL at the candidate core, so every pull
  request here compiles the consumer against the change it carries.

### End-to-end flow

```mermaid
sequenceDiagram
    actor Dev as Maintainer
    participant Core as NEAT-AI-core/Develop
    participant CI as wasm-bundle.yml
    participant Rel as GitHub Release<br/>wasm-bundle-{SHA}
    participant Main as NEAT-AI PR
    participant Scorer as NEAT-AI-scorer PR

    Dev->>Core: merge enhancement
    Core->>CI: push to Develop
    CI->>CI: attest build provenance (Sigstore, keyless)
    CI->>Rel: build & publish wasm_activation-pkg.tar.gz + .sha256 + SBOM
    CI->>Rel: re-download & sha256sum -c (fails job on mismatch)
    Dev->>Main: open PR
    Main->>Rel: bump-deps.sh -> build.sh download
    Main->>Rel: verify tarball against .sha256 sidecar
    Main->>Rel: gh attestation verify (origin proof)
    Note over Main: deno.json neatCore.rev advances
    Dev->>Scorer: open PR
    Scorer->>Core: family-pins.sh moves the release tag pin
    Note over Scorer: neat-core resolves the pinned tag
```

### Wiring reference

| Consumer | Trigger | Script / workflow |
|----------|---------|-------------------|
| NEAT-AI-core | push to `Develop` | [`.github/workflows/wasm-bundle.yml`](.github/workflows/wasm-bundle.yml) |
| NEAT-AI | PR opened (Vibe Coder hook) | `NEAT-AI/bump-deps.sh` → `NEAT-AI/build.sh` |
| NEAT-AI-scorer | PR opened | `NEAT-AI-scorer/scripts/family-pins.sh` (moves the `neat-core` release tag pin) |

### Race window

`wasm-bundle.yml` typically takes ~30–60 seconds to build and publish the
release after a merge to `Develop`. PRs raised in NEAT-AI inside that
window may transiently fail the bundle download in `build.sh` because the
release tag for the latest `Develop` SHA does not yet exist. Re-run the
PR's checks once the bundle workflow has completed, or wait a minute
before opening the PR.

## Dependency updates: two channels

Two committed channels raise routine dependency-bump PRs. Both are weekly;
the quarantine-aware workflow is the authoritative one, because it is the only
channel that applies this project's release-age quarantine before proposing a
bump:

- **Routine bump (authoritative)** — [`.github/workflows/upgrade-dependencies.yml`](.github/workflows/upgrade-dependencies.yml)
  runs `bump-deps.sh` every Monday (`cron "0 6 * * 1"`), applying the
  `VIBE_BUMP_QUARANTINE_HOURS` release-age quarantine, the advisory scan
  (`cargo deny check advisories`, falling back to `cargo audit`), and
  dual native/WASM builds before raising a general upgrade PR. A second job opens
  that PR with the [push App's token](SECURITY.md#bot-push-credential), so its
  checks start by themselves. The same script runs on every PR from the `ci.yml`
  `version-increment` job.

  `bump-deps.sh` is deliberately resilient (Issue #621), because a run that
  exits non-zero has its whole bump reverted by the caller and, repeated,
  disables dependency updates for the repository. A crate that cannot be
  bumped **safely** — rejected by `cargo update`, still inside the quarantine
  window, of a release age the registry would not name, or reverted because
  its update dragged an out-of-plan transitive crate onto a version that had
  not itself cleared the window (Issue #627) — is reported as a **deferral**,
  left on the version it is already on, and the run carries on.
  A release age nobody could establish is counted apart from a quarantine wait
  (`… , N release age unknown`), because that is a host or registry fault
  rather than a routine hold — a run where every crate lands there has quietly
  stopped bumping anything, and the summary has to say so.
  Non-zero is reserved for a tree that must not be kept: `cargo` missing, an
  advisory found, a build failure, or a `Cargo.lock` that could not be
  restored. With **no** advisory scanner installed the scan cannot vouch for
  the bump, so the run warns, restores the `Cargo.lock` it started with and
  reports the resulting no-op. The restore is driven by comparing the file
  against a pre-run snapshot rather than by the bump counter, so a transitive
  entry `cargo update` rewrote on its own way past the plan is dropped too —
  nothing lands unscanned, and a missing tool never fails the run:

  ```mermaid
  flowchart TD
      Plan["cargo update --dry-run"] -->|plan unread| Report["external: plan unavailable — exit 0"]
      Plan -->|plan read| Crate{"crate bumpable safely?"}
      Crate -->|no| Defer["defer: crate — left as it is"]
      Crate -->|yes| Bump["bump: crate -> target"]
      Defer --> Scan
      Bump --> Scan{"advisory scanner on PATH?"}
      Scan -->|no| Revert["warn, revert this run's bumps — exit 0"]
      Scan -->|yes, clean| Build{"native + wasm build"}
      Scan -->|yes, advisory| Fail["audit: FAILED — exit 1"]
      Build -->|ok| Done["exit 0"]
      Build -->|broken| Fail
  ```

- **Dependabot version updates** — [`.github/dependabot.yml`](.github/dependabot.yml)
  configures one Cargo **version-updates** entry per lockfile — the workspace
  root, the excluded `wasm-bench` harness (Issue #607) and the excluded
  `wasm-bundle-check` crate (Issue #1090) — each with
  `interval: weekly`, a 7-day `cooldown` (newly published crates are not
  proposed until they have aged), and `open-pull-requests-limit: 10`. They
  overlap the workflow above rather than replacing it; their PRs go through the
  same CI gates. The `version-increment` bump is not pushed on a
  Dependabot-triggered run because GitHub withholds Actions secrets there, as
  described in [`RELEASING.md#how-a-version-bump-happens`](RELEASING.md#how-a-version-bump-happens)
  (Issue #745).

Dependabot **security updates** — the advisory-triggered fast lane — are a
repository-level setting rather than anything the committed tree configures, so
this README cannot state whether the repository has it switched on. See GitHub's
[about Dependabot security updates](https://docs.github.com/en/code-security/dependabot/dependabot-security-updates/about-dependabot-security-updates)
for what that setting does and how to enable it.

Advisory *detection* is committed and verifiable: it lives in
[`security.yml`](.github/workflows/security.yml) and the `ci.yml` `security`
job (`cargo audit` / `rustsec/audit-check`), which fail the build on a
`Cargo.lock` crate with a known advisory. All three committed lockfiles are in
scope — the root one, `wasm-bench/Cargo.lock` and
`wasm-bundle-check/Cargo.lock`; the per-lockfile wiring is
tabulated in [`SECURITY.md`](SECURITY.md#supply-chain-audit-scope).

When an actively-exploited advisory's fix is newer than the
`VIBE_BUMP_QUARANTINE_HOURS` window, an approver can take the documented
**emergency quarantine override**. The full procedure (both bypass levers, the
runbook, and the mandatory `cargo audit` re-check) lives in
[`SECURITY.md`](SECURITY.md#emergency-quarantine-override).

### JSR (Deno) dependencies

The two channels above cover **Cargo**. The `.ts` gates in this repository
(`typescript-gate`, the wasm64 smoke tests) pull a second
ecosystem — **JSR** — and it gets the same two defences, expressed in Deno's own
tooling rather than in `bump-deps.sh` (Issue #603):

- **Release-age quarantine** — [`deno.json`](deno.json) sets
  `minimumDependencyAge` to `P1D` (24 hours, the `VIBE_BUMP_QUARANTINE_HOURS`
  default), so a freshly published external JSR/npm release is not resolvable
  until it has aged. Internal `jsr:@stsoftware/*` / `npm:@stsoftware/*` scopes
  are excluded and bump immediately.
- **Single declaration point** — the helpers import the bare specifier
  `@std/assert`, which [`deno.json`](deno.json) maps to `jsr:@std/assert@1`
  (Issue #647). One place records the range, `deno lint`'s `no-import-prefix`
  rule keeps an inline `jsr:` URL from reintroducing a second, unquarantined
  one, and the quarantine and pin below apply to it.
- **Integrity pin** — [`deno.lock`](deno.lock) is committed and the config marks
  it **frozen**, so every `deno check` / `deno test` resolves the exact,
  integrity-verified versions recorded there. A specifier the lockfile does not
  pin fails the run (`The lockfile is out of date`) instead of silently
  re-resolving a floating `@1` range on the runner.
- **Managed versions** — the versions live in `deno.json`'s `imports` map and
  the `.ts` gates import the mapped name (`@std/assert`), never an inline
  `jsr:` specifier. `deno outdated` only sees dependencies the config declares,
  so an inline specifier would be invisible to the updater below and never bump
  (Issue #646).

Bumping is scheduled, not remembered —
[`.github/workflows/deno-outdated.yml`](.github/workflows/deno-outdated.yml)
runs every Monday (`cron "0 6 * * 1"`, the slot `upgrade-dependencies.yml`
uses) and on `workflow_dispatch`:

```bash
deno outdated --update --latest --minimum-dependency-age=P1D --frozen=false
deno install --frozen=true        # the refreshed lockfile must satisfy the gate
```

`--frozen=false` is load-bearing: the lockfile is frozen, so without it the
update rewrites `deno.json` and then refuses to write `deno.lock`, leaving a
tree whose every Deno gate fails while the step still exits 0. The workflow
verifies the refreshed lockfile before opening its PR, and commits `deno.json`
and `deno.lock` only. A second job opens that PR with the
[push App's token](SECURITY.md#bot-push-credential), so its checks start by
themselves. Run the same two commands by hand for an out-of-band bump.

`tests/deno_supply_chain_test.ts` is the gate — run by `quality.sh` and by the
CI `typescript-gate` job, it fails if the quarantine, the frozen lockfile or the
import map is removed or weakened.
`tests/scripts/deno_outdated_workflow.bats` executes the workflow's own refresh
step against a throwaway workspace, so a bump that would leave the lockfile
stale fails there rather than on `Develop`.

```mermaid
flowchart LR
    Src["tests/*.ts<br/>@std/assert"] --> Map["deno.json imports<br/>jsr:@std/assert@1"]
    Map --> Res{deno resolves}
    Lock["deno.lock (frozen)<br/>exact version + integrity"] --> Res
    Res -->|pinned version| Pass[Gate runs]
    Res -->|specifier not pinned| Fail["Fails: lockfile is out of date"]
    Cron["deno-outdated.yml<br/>weekly cron"] --> Bump["deno outdated --update --latest"]
    Bump --> Age{"minimumDependencyAge<br/>P1D"}
    Age -->|"external release &lt; 24h old"| Defer[Deferred]
    Age -->|"aged, or internal @stsoftware/*"| Map
```

```mermaid
flowchart TD
    Adv[RustSec/OSV advisory disclosed] --> Detect[cargo audit detects<br/>security.yml / ci.yml]
    Detect -->|fails PR / scheduled job| Alert[Maintainer alerted]
    Alert --> FixPR[Advisory fix PR]
    Cron[Weekly cron Mon 06:00] --> Bump[upgrade-dependencies.yml<br/>bump-deps.sh + quarantine]
    Bump -->|authoritative refresh| GenPR[Weekly upgrade PR]
    DepCron[Dependabot weekly<br/>7-day cooldown] --> DepPR[Version-update PR]
    FixPR --> Develop[Develop]
    GenPR --> Develop
    DepPR --> Develop
```

## License

Apache-2.0 — see `LICENSE`.

### Parser-independent f32 structural rewrites

`neat-compact-f32` is a dependency-free workspace crate for Discovery's already
accepted constant-fold and dominated-branch proposals. Its record traits expose
only UUIDs, f32 biases/weights and plain-edge construction. The caller retains
proposal evaluation and every other record field. `neat-core` keeps its existing
`compact_recorded_f32` public API as thin wrappers over this implementation.

Discovery consumes this package from the same published core git tag. Depending
on all of `neat-core` would enable its mandatory `serde_json/float_roundtrip`
feature in Discovery too, changing existing f32 JSON input rounding. The separate
crate shares the rewrite without changing either parser contract. The normal
quality gate builds an isolated consumer and checks midpoint parsing, and checks
that the rewrite package's resolved dependency graph remains empty.

It also holds the squash maths (`squash`) and the matching slopes
(`derivative::apply_derivative`), so Discovery can use core's formulas instead of
its own. `neat-core` re-exports both under their existing paths.

### Shared CLI cancellation and logging (Issue #998)

`neat-cli` is a native-only workspace crate holding the one copy of the
Ctrl-C/SIGTERM cancel handling and the coloured stderr run logger that
NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck each carry (`cancel.rs`,
`log.rs`) until they add a `neat-cli` pin and import it. `neat_cli::cancel`
provides `CancelToken` (clones share one flag) and `install_cancel_signals`:
the first SIGINT/SIGTERM only sets the flag, so the caller's loop polls it and
exits through its normal path, and a second signal force-quits with exit code
130 (`FORCE_QUIT_EXIT_CODE`). `neat_cli::log` provides `info`, `ok`, `warn`,
`detail`, `progress`, `progress_done`, `flush` and `Spinner`, all on stderr so
stdout stays clean. Colour is on only when stderr is a terminal and neither
`NO_COLOR` nor the application's own opt-out variable is set.

It is a separate crate, not a `neat-core` module, because `neat-core` is compiled
into the wasm bundle and linked by every native consumer (the scorer included),
and signal handling cannot live in wasm. Keeping it apart leaves the wasm bundle
and `neat-core`'s dependency graph unchanged; `signal-hook` is a dependency of
`neat-cli` alone. It was first released in `v0.46.3`. It does not depend on
`neat-core`, so a consumer can take it from that tag or later without moving its
`neat-core` pin first. After that, `scripts/family-pins.sh` moves the two pins
together, because it matches every dependency on this repository's URL:

```toml
neat-cli = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "vX.Y.Z" }
```

At start-up, call `neat_cli::log::init("<APP>_NO_COLOR")` before the first log
line, then `neat_cli::cancel::install_cancel_signals(&token)?`. Treat an `Err` as
fatal and stop the run: without the handlers cancellation would silently do
nothing. `scripts/check-downstream-consumers.sh` patches every package a consumer
takes from this repository, so a consumer of `neat-cli` is compiled against the
candidate too.

`scripts/check-cancel-log-ownership.sh --workspace ..` (Issue #1017) is the
read-only check that the trainers have switched over. It exits 1, listing each
one, while a family checkout other than core still defines
`install_cancel_signals`, `CancelToken` or `FORCE_QUIT_EXIT_CODE`, or still has
`forests/src/cancel.rs`, `ockham/src/log.rs` or another of the six trainer files
`neat-cli` replaced. It is run by hand, not in CI, until the three cut-overs
land. Contract:
[`docs/research/cancel-log-ownership-gate.md`](docs/research/cancel-log-ownership-gate.md).

### Shared incumbent loading and scorer runner (Issue #999)

Two more copies that NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase each
carry now live here. Consumers migrate after a release (phase 2 of
[`RELEASING.md`](RELEASING.md#changing-or-removing-public-api-the-three-phase-flow));
this change does not touch them.

**`neat_core::incumbent`** (`neat-core/src/incumbent.rs`) loads the creature a
run starts from. It does file IO, so it is compiled only off wasm
(`cfg(not(target_family = "wasm"))`) and adds one native-only dependency,
`sha2` 0.10. It provides `sha256_hex`, `IncumbentError` (`Io`, `Creature`,
`RoundTrip`, `CopyDrift`), `Incumbent` (`source_path`, `text`, `checksum`,
`creature`, with `from_creature`, `short_checksum` and `write_copy`),
`validate_creature`, `creatures_equivalent`, `load_incumbent` and `now_unix`.
`load_incumbent` reads the source once and never writes it. `write_copy` writes
`incumbent.json` into a workspace byte for byte and verifies its checksum.
`validate_creature` compiles the creature, refuses duplicate synapses and
requires the serialise-then-parse round trip to be equivalent;
`creatures_equivalent` compares structure, allows a `1e-12` relative tolerance on
biases and weights, and compares `frozen` marks exactly. Each consumer keeps its
own policy on top (Ockham's forward-only, `creature_validate` and frozen guards;
Forests' trailing-output rule) and its own `incumbent.meta.json`.

**`neat_core::fixtures`** (`neat-core/src/fixtures.rs`) holds the `neuron`,
`synapse` and `typed_synapse` creature-JSON builders, behind the new
off-by-default `test-fixtures` feature. A consumer enables it from
`[dev-dependencies]`:

```toml
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "vX.Y.Z", features = ["test-fixtures"] }
```

**`neat_cli::scorer`** (`neat-cli/src/scorer.rs`) is the `rust_scorer`
directory-mode runner and its fail-closed output parsing. It lives in
`neat-cli`, not `neat-core`, because it spawns a process: that keeps it native
only and keeps it out of the wasm bundle. `ScorerMode` is `Full`, `Cohort` or
`Sample { rate, phase }`; only `Full` is authoritative, and `args()` renders the
flags. `parse_scorer_output` refuses a missing `baseline`, malformed JSON,
duplicate stems, trailing data and non-finite numbers, as `ScorerError`
(`Spawn`, `Failed`, `Malformed`, `MissingBaseline`, `NonFinite`); `check_finite`
and `BASELINE_STEM` are exported with it. `ExternalScorer` (`binary`,
`extra_args`) spawns the binary with stdin null, turns a non-zero exit into
`Failed` carrying the last 2000 characters of stderr, and
`score_directory` returns a `ScorerRun { results, stderr }` so a consumer can
read its own `[cohort]` note. Each consumer keeps its `DirectoryScorer` trait,
its reserved-flag and cohort policy, its scorer identity and any result check of
its own (Forests' `validate_scores`).

`neat-cli` gains `serde` and `serde_json` for this — the same crates `neat-core`
already uses, with the same `float_roundtrip` parser — and still does not depend
on `neat-core`.

`scripts/check-incumbent-scorer-ownership.sh --workspace ..` (Issue #1022) is
the read-only check that the consumers have switched over. It exits 1, listing
each one, while a family checkout other than core still defines
`creatures_equivalent`, `load_incumbent` or `parse_scorer_output`. A trainer's
own `incumbent.rs`, `scorer.rs` or `fixtures.rs` is not a hit, because it keeps
that trainer's policy. It is run by hand, not in CI, until the Forests, Ockham
and Rebase cut-overs land. Contract:
[`docs/research/incumbent-scorer-ownership-gate.md`](docs/research/incumbent-scorer-ownership-gate.md).
