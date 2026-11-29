## Summary

Stops two exact-in-real-arithmetic rewrites from flipping an `IF` branch
through f32 rounding.

- `fold_constants` now folds into a consumer that feeds an `IF` condition,
  directly or through other neurons, only when two things hold. The consumer
  must be fully constant, and its compiled f32 activation must stay
  bit-identical after the fold.
- `compact_creature` gains a port of the TypeScript role-typed `IF` exactness
  probe (`verifyExactBehaviour`). It runs in `Safe` mode and in the safe stage
  of `Aggressive` mode. When the input has a role-typed `IF`, it discards a
  safe result whose probe outputs move. That covers the second instance
  reported in the issue comments: `cleanup_creature`'s one-ulp constant
  rescale.

Closes #814.

## Spec

### Intent and Rationale

- The f64 bias fold (`consumer.bias += w · v`) rounds once to f32, but the
  forward pass rounded `f32(bias) + f32(v) · f32(w)`. Through an `IF` selector
  that cancels to exactly `0`, the one-ulp difference changes the branch on
  every record. The fold guard fixes this at the primitive the issue names.
- `normalise_constants` cannot simply be skipped. Cleanup's merges and
  constant cap rely on the bias-1 canonical form (`prune_cleanup.rs`
  `is_support_constant`, and the fold and role-scoped hosts). So the second
  instance is caught by the probe, the alternative both reviewer comments
  suggested, which also covers the fold instance in `compact_creature`.

### Essential Design Decisions

- The guard uses the real forward pass. It compiles the creature before and
  after the fold, runs a zero input twice, and compares
  `activations()[index].to_bits()`. This catches whatever summation order or
  FMA the kernel uses, and also compares the state a backward edge carries.
  Each check compiles only for a consumer in the reaches-an-`IF`-condition set.
  That set is computed once per `fold_constants` call, at O(V+E). Folding only
  removes edges, so the set stays a superset and errs towards refusing a fold.
- Assumption: a consumer in that set whose value depends on the inputs is
  never folded into. Its exactness cannot be proved for every input. This, and
  the guard itself, depart from the frozen `ConstantFold.ts`; both are recorded
  in its module doc.
- The probe is a faithful port. It uses 24 rows and seed `1_234_567`, with the
  JavaScript LCG reproduced step for step (f64 multiply-add, then `ToInt32`
  masking). It cycles the scales `[1, 3, 0.25]` and allows
  `max(1e-5, 1e-4 · scale)`. The gate is `hasRoleTypedIfStructure` on the
  input. Rust adds one rule: a creature that fails to compile counts as not
  preserved. A discarded result is a `NoOp` with the input returned, as in
  TypeScript's "nothing compacted". `PostPrune` is not probed, as in
  TypeScript.
- Signalled as a patch, not a breaking change. No public item changes, and the
  only behaviour change is that results which changed outputs are no longer
  returned.

### Undiscoverable Facts

- The TypeScript semantics were read from NEAT-AI at
  `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`:
  `src/architecture/BehaviourGuard.ts` and the end of `buildSafeCompact` in
  `src/compact/CompactCreature.ts`. The four pinned probe rows were computed
  with Deno from that TypeScript code, as an independent oracle.
- Calling `cleanup_creature` directly, or through `PostPrune`, still applies
  the one-ulp rescale. A test pins that, with the comment's fixture, it
  returns 0.6 where the original gives 1.1. The doc comments that called the
  rescale exact now say it is exact only in real arithmetic.

## Evidence

Backend library change only, with no UI.

```mermaid
flowchart LR
    I["input creature"] --> S["safe_pass<br/>(fold_constants refuses IF-flipping folds)"]
    S --> G{"role-typed IF<br/>and steps recorded?"}
    G -- no --> R["result"]
    G -- yes --> P{"exact_behaviour_preserved<br/>24 probe rows"}
    P -- yes --> R
    P -- no --> N["NoOp: input unchanged"]
```

## Test Plan

- Added the following to `neat-core/tests/compact_constant_fold.rs`:
  - `a_fold_that_moves_an_if_selector_off_zero_in_f32_is_refused` uses the
    issue's creature.
  - `a_partly_varying_consumer_that_feeds_an_if_condition_is_not_folded_into`
    covers the input-dependent consumer.
  - `a_fold_two_neurons_upstream_of_an_if_condition_is_refused` covers the
    transitive case.
  - Two allowed controls:
    `an_exact_fold_into_a_neuron_feeding_an_if_condition_still_folds` and
    `a_partly_varying_consumer_that_feeds_only_an_if_arm_still_folds`.
- Added the following to `neat-core/tests/compact_creature.rs`:
  - `an_untyped_constant_feeding_an_if_condition_source_keeps_the_original_output_in_safe_mode`
    uses the issue's creature through `Safe`.
  - `a_constant_rescale_that_flips_an_if_arm_is_discarded_in_safe_mode` uses
    the comment's fixture. It asserts `NoOp`, an unchanged creature and
    1.1/4.1. It also pins that `cleanup_creature` alone gives 0.6.
  - `a_discarded_safe_result_leaves_the_aggressive_mode_unchanged_too`.
  - Allowed control
    `a_role_typed_if_creature_whose_safe_rewrite_is_exact_is_still_compacted`.
    It asserts `Changed`, that the dead neuron was removed, and that outputs
    are kept.
- Added unit tests in `neat-core/src/compact_behaviour_guard.rs`:
  - The first four probe rows match the TypeScript oracle bit for bit.
  - A delta just inside the relative tolerance is preserved, and one just
    outside is a violation.
  - Tiny outputs are held to the noise floor.
  - A non-finite candidate value where the original is finite is a violation,
    while a non-finite original value is skipped.
  - Empty and mismatched row sets are violations.
  - Three cases for `has_role_typed_if_structure`.
- Red runs against the unfixed code:
  - Before the fold guard:
    - The three fold refusals failed with `assertion failed: !folded.changed()`.
    - The `Safe` fold test failed at `(at(&report.creature, 0.5) - 1.1).abs() <= 1e-6`,
      because the output became 0.6.
    - Both fold controls were green.
  - Before the probe was wired in:
    - The rescale test failed at the 1.1 output assertion.
    - The aggressive test failed with `left: Changed, right: NoOp`.
    - The probe's allowed control was green.
  - All of these pass on the final head.
- No existing test assertion was removed or edited. The golden structure
  replay `structure_matches_typescript_except_for_the_unported_rules` and the
  probe-output replay
  `every_capture_answers_the_probes_the_typescript_recorded` both still pass.
  That shows the probe discards no frozen capture.
- `./quality.sh < /dev/null` passed (exit 0) on the final code commit
  (`8752a68`).
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the change has no wasm-only code, and `scripts/check-downstream-consumers.sh`,
  which the `downstream-consumers` CI job runs.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
