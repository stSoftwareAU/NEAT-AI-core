# Incident learning records

> **Summary** — Blameless reviews of significant failures and near misses in
> NEAT-AI-core. The policy — when a review is due, what it records, what it must
> not do — is
> [principle 13](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/ENGINEERING_PRINCIPLES.md#13-learn-from-significant-failures-without-blame)
> of the family engineering principles. This page holds only the location.

## Where records go

- One Markdown file per incident in this directory, named
  `YYYY-MM-DD-short-slug.md`, written once the failure is contained.
- Use the
  [template in NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/incidents/README.md#-template)
  and record as provenance the `neat-core` crate version and commit, plus the
  wasm bundle and its SHA-256 where the bundle is involved.
- Link the record from the issue that reported the failure and from each
  preventive-action issue.
- Describe the failure in library terms and scrub private downstream evidence
  (product names, data, accounts, figures) before committing — this repository
  is public.
- An ordinary isolated defect gets a failing regression test and the normal
  issue and PR evidence, not a record here.

No records have been filed yet.
