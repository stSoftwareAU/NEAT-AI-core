# PR Summary — Issue #1013

## Summary

`neat-core/src/propagate_layout.rs` now pins NEAT-AI-Backpropagation's
`MIXED_AGGREGATES` golden as well as Lamarck's, so the shared layout, sparse
selection and signal accumulation are checked against both trainers' recorded
outputs.

- `MIXED_AGGREGATES_IDENTITY_ME`: the Backpropagation fixture (`me` is an
  `IDENTITY` neuron with weights 0.3 / −0.4), with its doc comment explaining
  the `MEAN` → `IDENTITY` re-recording.
- `MIXED_AGGREGATES_IDENTITY_ME_SIGNAL`: the learning signal Backpropagation
  recorded for it.
- `aggregates_train_exactly_as_backpropagation_recorded`: feeds the six records
  through `learn_records` and checks the `{:?}` dump with `assert_debug_close`.
- `pr-summary-995.md` now says the golden lives in core, and its cut-over runbook
  says Backpropagation's copy can be deleted with the rest.

Closes #1013. Part of #995.

## Spec

### Intent and Rationale

- #1007 ported only Lamarck's golden (`me` weights 0.6 / −0.8). A core change
  that kept Lamarck's numbers but moved Backpropagation's passed every core test,
  and Backpropagation's switch-over would have had to keep a private golden over
  code it no longer owns.

### Essential Design Decisions

- The fixture JSON and the signal string are copied byte for byte from
  NEAT-AI-Backpropagation `Develop` @ `39ff513`,
  `backpropagation/src/propagate_layout.rs`: the fixture and its doc comment
  are lines 706–751, the signal is line 758. Only the constant names changed
  (and the doc comment's link to the signal now names the renamed constant). A
  script compared the two literals with the source: both identical (1 821 and
  5 578 bytes).
- The signal was not regenerated from core. It was recorded with the pre-#929
  trainer, so it is an oracle independent of the code under test.
- Non-test code, `backprop_signal.rs` and the public API are unchanged. The
  existing Lamarck golden test is unchanged.

### Undiscoverable Facts

- The copied golden matched core's current output on the first run: no recorded
  number was touched.
- Backpropagation's test feeds the records through its own
  `accumulate_creature_learning` with `StdRng::seed_from_u64(11)`. With
  `BackpropConfig::default()` (`sparse_ratio` 1.0) the selection draws nothing,
  so core's `learn_records`, whose picker panics if called, reproduces it.

## Evidence

This is a test-only change with no UI. Mutation evidence, each mutation
reverted before commit:

- Fixture weight `me→o1` 0.9 → 0.91: the new test fails (`number 1 differs:
  -13.836461320519447 vs -13.571812763810158`); the Lamarck test passes.
- Shared code, `topological_backprop.rs`: floor the effective weight at 0.5
  instead of `plank` for synapses into `IDENTITY` neurons. Lamarck's `me`
  weights (0.6 / −0.8) are above the floor, Backpropagation's (0.3 / −0.4) are
  not. The new test fails (`number 3 differs: -2.3768569827079773 vs
  -1.4761449694633484`); the Lamarck golden stays green. This is the kind of
  drift the issue describes, which no core test caught before.
- Shared code, other mutations (raising the `raw_error_abs < plank` or
  upstream-move thresholds, raising the weight-accumulation activation
  threshold to 0.05): both goldens fail.

## Test Plan

- `cargo test -p neat-core --lib propagate_layout`: 17 passed, including the
  new test and the unchanged Lamarck golden.
- `cargo test --workspace --all-features`: 2 539 passed, 0 failed.
- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: clean
  apart from one `manual_range_contains` lint in
  `neat-core/src/compact_simplify_large_weights.rs`, which the local rustc 1.97
  toolchain also reports on unchanged `Develop`.

Not run locally: `./quality.sh` (it needs shellcheck, bats and Deno, which
this environment does not have), and the toolchain was older than the
workspace's `rust-version` 1.99, so cargo ran with `--ignore-rust-version`. CI
runs the full gate.
