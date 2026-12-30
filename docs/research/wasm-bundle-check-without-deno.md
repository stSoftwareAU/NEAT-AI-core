# Checking the WebAssembly bundle without Deno (Issue #1090)

## Purpose

The `wasm32` and `wasm64` `wasm_activation` bundles were checked by Deno scripts
only. Deno's runtime fixes end about October 2027. `wasm-bundle-check/` is a
Rust program that loads both bundles in wasmtime and checks them again, so the
bundle keeps a check if it outlives Deno.

It is excluded from the root workspace, has its own `Cargo.lock` and is never
shipped. It uses Wasmtime 48, a long-term support line. Dependabot ignores
routine Wasmtime major updates for this crate; patch updates remain eligible,
and a move to another major needs an explicit support-policy review.

## How to run

Build both bundles with `scripts/build-wasm-bundle.sh`, unpack each tarball into
its own directory, then:

```bash
cargo run --locked --manifest-path wasm-bundle-check/Cargo.toml -- \
  <wasm32-pkg> <wasm64-pkg>
```

It exits `0` when everything agrees, `1` on any difference and `2` on bad usage.
`wasm-bundle-check/tests/changed_result.rs` shows that it refuses a changed
result.

It runs in two places:

- `ci.yml`, job `wasm-score-verified-parity`, on every pull request;
- `wasm-bundle.yml`, on the published tarballs, before the Release is created.

## Decision: keep both until the bundle is retired

The NEAT-AI board
([NEAT-AI#4449](https://github.com/stSoftwareAU/NEAT-AI/issues/4449), last step
[NEAT-AI#4458](https://github.com/stSoftwareAU/NEAT-AI/issues/4458)) plans to
retire the TypeScript package and with it the WebAssembly bundle. No date is set
on those issues. Issue #1090 says that if the package will be retired before
October 2027, the Deno checks stay until the bundle itself is retired.

So both run. The Deno checks stay, the Rust check runs beside them, and either
one refuses the bundle.

```mermaid
flowchart LR
    B["wasm32 and wasm64 bundles"] --> D["Deno checks<br/>run the glue in V8"]
    B --> R["wasm-bundle-check<br/>runs the modules in wasmtime<br/>reads the glue"]
    D --> G{"both pass?"}
    R --> G
    G -- yes --> P["publish"]
    G -- no --> X["refused"]
```

## What is checked, and by whom

Every row is checked on both bundles unless it says otherwise.

| Check | Deno script | Rust module |
|---|---|---|
| memory index type and required exports (`scripts/wasm_bundle_exports.json`, shared) | `scripts/check_wasm64_bundle.ts` | `surface.rs` |
| `wasm64` memory grows past 4 GiB | `scripts/check_wasm64_bundle.ts` | `surface.rs` |
| generated glue against the module | required bindings only; the glue is run | `glue.rs` |
| pruning golden record | `scripts/check_wasm_prune_parity.ts` | `golden.rs` |
| compaction golden records (two) | `scripts/check_wasm_compact_parity.ts` | `golden.rs` |
| score-verified golden record | `scripts/check_wasm_score_verified_parity.ts` (pull requests only) | `golden.rs` |
| `wasm32` / `wasm64` bit parity over `tests/wasm_arch_parity_fixture.json` (shared) | `scripts/check_wasm_arch_parity.ts` | `arch_parity.rs` |

`host.rs` loads a bundle and stands in for the glue.

The glue check reads the text of the JavaScript. It requires that:

- the exported bindings are present;
- each module import has a glue definition with the right parameter count;
- each `wasm.<name>` the glue uses is a module export, called with the right
  number of arguments;
- a `wasm64` glue has no `>>> 0` straight after a call whose name ends in
  `malloc` or `realloc`.

The `.d.ts` files are checked by neither.

## What the new way cannot see that the old one can

- **The glue is never executed.** So copying in and out of memory, the non-ASCII
  and re-allocation path of string passing, cached views going stale after memory
  growth, `init()` and `fetch` loading, class wrappers, getters, `free()` and
  finalisers are not exercised.
- **V8 itself.** Its compiler, its choice of fused or unfused relaxed-SIMD
  multiply-add, its Memory64 support and limits, and the JavaScript
  `WebAssembly` API (`BigInt` `Memory.grow`).
- **Other ways to cut a pointer.** `| 0`, `>>>= 0`, a `>>> 0` applied later to
  a saved pointer, one on a call not named `malloc` or `realloc`, and typed-array
  or `DataView` 32-bit reads of a pointer all pass the glue check.
- **An export reached as `wasm["name"]`.** The glue check reads only
  `wasm.<name>`.
- **Real JavaScript values.** The score callback, thrown errors and throwing
  accessors are a Rust model of them.
- **A V8 or Deno upgrade that breaks the bundle**
  (`tests/wasm64_memory64_smoke_test.ts`).

## What it sees that the old way does not

- A mismatch between glue and module in a binding no fixture calls: a wrong
  argument count or a missing import.
- A 32-bit glue packed with the 64-bit module. Tested on real bundles on
  29 December 2026: every Deno check the publish job runs passes such a bundle;
  only the score-verified replay, which runs on pull requests, breaks on it. The
  Rust check refuses it by name.

## When the Deno checks go

If the bundle outlives Deno, the Deno steps can be deleted; the Rust check
already covers every parity fixture. What it cannot see, listed above, goes
unchecked from then on. When the bundle is retired, both go together.
