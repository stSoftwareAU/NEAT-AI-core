# PR summary: deprecate `SquashType::Mean` (Issue #976)

Phase 1 of #975, the removal of the `MEAN` squash. Same shape as #829 for
`HYPOT`.

## What changed

- `SquashType::Mean` carries `#[deprecated]`, naming #978 as the issue that
  deletes it.
- Every in-crate use has the narrowest `#[allow(deprecated)]` that compiles,
  with a `#978` comment: a match arm or a statement where one fits, the
  enclosing function or `const` where the use sits inside an expression or a
  test. There is no crate-wide or module-wide allow.
- The stale `#832` allow on the aggregate arm in `unsquash.rs` now names
  `#978`, since `Mean` is what it allows again.
- A doctest pair on `SquashType` gates the deprecation from outside the crate:
  the passing half allows the lint, the `compile_fail` half denies it.
- The retired `HYPOT` doctests used `Mean` as their passing half. They now use
  `If` (34), so they keep working once `Mean` is gone. The `is_aggregate`
  example uses `Minimum` for the same reason.
- README notes the deprecation and the next two phases.

## What did not change

Run-time behaviour. A creature naming `MEAN` loads, scores and trains exactly
as before. No test was dropped.

## Consumers

The downstream gate compiles consumers without `-D warnings`, so this stays
green. NEAT-AI-Ockham names `SquashType::Mean` in `ockham/src/scan.rs` and
must move off it before #978 lands.
