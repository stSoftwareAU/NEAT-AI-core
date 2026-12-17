//! Native-only command-line helpers shared by the NEAT-AI trainers (Issue #998).
//!
//! NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck each carried their own
//! copy of the cooperative cancel-signal handling and the coloured stderr run
//! logger, and Forests, Ockham and Rebase each copied the external scorer
//! runner (Issue #999). This crate is the one copy:
//!
//! - [`cancel`] — a shared [`cancel::CancelToken`] and the `SIGINT`/`SIGTERM`
//!   handlers that set it.
//! - [`log`] — coloured stderr logging with a spinner.
//! - [`scorer`] — the external `rust_scorer` directory-mode runner and its
//!   fail-closed output parsing (Issue #999).
//! - [`readme_contract`] — the README-as-contract flag check (Issue #1001): every
//!   long flag the binary's `--help` lists is documented, and the README names no
//!   flag the binary lacks.
//!
//! It is native-only and deliberately lives outside `neat-core`, so the wasm
//! bundle and core's dependency graph are unchanged. Consumers depend on it by
//! the same released git tag as `neat-core`.

pub mod cancel;
pub mod log;
pub mod readme_contract;
pub mod scorer;
