//! Native-only command-line helpers shared by the NEAT-AI trainers (Issue #998).
//!
//! NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck each carried their own
//! copy of the cooperative cancel-signal handling and the coloured stderr run
//! logger. This crate is the one copy:
//!
//! - [`cancel`] — a shared [`cancel::CancelToken`] and the `SIGINT`/`SIGTERM`
//!   handlers that set it.
//! - [`log`] — coloured stderr logging with a spinner.
//!
//! It is native-only and deliberately lives outside `neat-core`, so the wasm
//! bundle and core's dependency graph are unchanged. Consumers depend on it by
//! the same released git tag as `neat-core`.

pub mod cancel;
pub mod log;
