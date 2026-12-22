# PR Summary — #1069, bind the publishing jobs to the production Environment

## Summary

**Before:** the `production` Environment admits only branch `Develop`, but
`release.yml` job `release` and `wasm-bundle.yml` job `publish` declared no
Environment, so that policy never governed them.

**After:** both jobs declare `environment: production`.
`tests/scripts/workflow_production_environment.bats` sweeps every workflow: a job
that cuts or uploads to a GitHub release, pushes a tag or signs a
build-provenance attestation must be bound to `production`, and its workflow
must run only on push to `Develop`, so the branch-only policy fits the trigger.

**How:**

- Both workflows already run only on push to `Develop` (no tag or manual
  trigger), so nothing they publish is refused by the policy.
- Permissions, concurrency, the release gate, signing and the attestation are
  unchanged.
- `wasm-bundle.yml` signs with GitHub's OIDC token. The token's subject becomes
  `repo:stSoftwareAU/NEAT-AI-core:environment:production`. The documented
  consumer check, `gh attestation verify --repo stSoftwareAU/NEAT-AI-core`,
  checks the repository and is unaffected, and no external registry or cloud
  trust keys on the subject, so no operational follow-up is needed.
- Six fixture tests prove the sweep accepts both forms of the binding and
  refuses a missing Environment, a tag trigger, a manual trigger, and an
  unbound attestation job.

The workflow edits are in the PR description: this connection cannot push files
under `.github/workflows/`.
