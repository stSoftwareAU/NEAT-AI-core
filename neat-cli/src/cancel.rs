//! Graceful cancellation for a trainer's run loop (Issue #998).
//!
//! `SIGINT`/`SIGTERM` must not kill a run mid-stage: the journal and
//! `best.json` are written after the loop. The signal handler therefore only
//! sets the flag in a [`CancelToken`]; the caller's loop polls it between
//! stages and leaves through its normal path so it can still write them. A
//! second signal force-quits with exit code 130.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A shared "stop as soon as it is safe to" flag.
///
/// Cloning shares the flag, so a signal handler, a test, or any other thread
/// can cancel a run the loop is executing.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// A token that has not been cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Safe to call from a signal handler.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// The underlying flag, for registering with a signal handler.
    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

/// Exit code used when a second signal force-quits an unresponsive run.
///
/// Any second `SIGINT` or `SIGTERM` force-quits with this code, whichever
/// signal it is. `128 + SIGINT`, the shell convention for "terminated by
/// signal 2".
#[cfg(unix)]
pub const FORCE_QUIT_EXIT_CODE: i32 = 130;

/// Route `SIGINT`/`SIGTERM` into `token` so the run stops gracefully.
///
/// The flag is shared by both signals, so a **second** signal of either kind
/// (`SIGINT` or `SIGTERM`), or the first one after [`CancelToken::cancel`] has
/// already been called, force-quits with [`FORCE_QUIT_EXIT_CODE`] (always 130),
/// so a run wedged inside a long batch can still be killed without `SIGKILL`.
///
/// # Errors
///
/// Returns the OS error when a handler cannot be installed — an uninstallable
/// handler means cancellation would silently do nothing, so the caller must
/// fail rather than continue.
#[cfg(unix)]
pub fn install_cancel_signals(token: &CancelToken) -> Result<(), String> {
    use signal_hook::consts::{SIGINT, SIGTERM};

    for signal in [SIGINT, SIGTERM] {
        // Registered first so it runs first: it fires only once the flag is
        // already set, i.e. on the second signal.
        signal_hook::flag::register_conditional_shutdown(
            signal,
            FORCE_QUIT_EXIT_CODE,
            token.flag(),
        )
        .map_err(|e| format!("cannot install force-quit handler for signal {signal}: {e}"))?;
        signal_hook::flag::register(signal, token.flag())
            .map_err(|e| format!("cannot install cancellation handler for signal {signal}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_token_is_not_cancelled() {
        assert!(!CancelToken::new().is_cancelled());
    }

    #[test]
    fn cancel_sets_the_flag() {
        let token = CancelToken::new();
        token.cancel();
        assert!(token.is_cancelled());
    }

    #[test]
    fn cancelling_is_idempotent() {
        let token = CancelToken::new();
        token.cancel();
        token.cancel();
        assert!(token.is_cancelled());
    }

    #[test]
    fn clones_share_one_flag() {
        let token = CancelToken::new();
        let clone = token.clone();
        clone.cancel();
        assert!(
            token.is_cancelled(),
            "a clone must cancel the original token"
        );
    }

    #[test]
    fn another_thread_can_cancel() {
        let token = CancelToken::new();
        let worker = token.clone();
        std::thread::spawn(move || worker.cancel()).join().unwrap();
        assert!(token.is_cancelled());
    }

    #[cfg(unix)]
    #[test]
    fn the_force_quit_exit_code_is_128_plus_sigint() {
        assert_eq!(FORCE_QUIT_EXIT_CODE, 128 + signal_hook::consts::SIGINT);
    }
}
