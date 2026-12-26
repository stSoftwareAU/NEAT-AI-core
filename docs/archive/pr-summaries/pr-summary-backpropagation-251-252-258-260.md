# Keep push credentials away from fetched scripts, and hold day-old crates

Findings of the NEAT-AI-Backpropagation security scan, for the parts whose
source is this repository:
[#251](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/251),
[#252](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/252),
[#258](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/258),
[#260](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/issues/260) and
[NEAT-AI#4429](https://github.com/stSoftwareAU/NEAT-AI/issues/4429).

## Summary

- **The Deno pin sync runs the checker it fetched in a read-only job.** A second
  job holds the push credentials, copies the two named files into place and
  commits them. It runs neither.
- **The push header is masked.** GitHub masks a secret, not its base64 form.
- **`family-pins.sh` holds crates.io versions under 24 hours old.** Moving a
  family pin re-locks whatever the new release needs, with no wait. Each version
  that newly enters `Cargo.lock` is now held at the newest compatible one that is
  old enough. The family's own pins never wait: when a family release itself
  needs a younger crate, the pin still moves and a warning names the crate.
- **`family-pins.sh --hold-fresh <old lock>`** applies the same hold after any
  other bump, so siblings need no copy of it.
- **Semgrep no longer has `SEMGREP_APP_TOKEN` in scope.** `semgrep ci` refuses
  `--config` when it is set.

## Not changed

Siblings still follow core `Develop`: pinning these scripts to a commit would
put a wait on every shared fix.
