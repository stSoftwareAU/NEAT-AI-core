//! A real `SIGTERM` must set the token instead of killing the process (Issue #998).
//!
//! This file raises exactly one signal: a second one after the flag is set
//! force-quits the process, so each signal gets its own test binary.
#![cfg(unix)]

use neat_cli::cancel::{CancelToken, install_cancel_signals};

#[test]
fn sigterm_cancels_the_token_instead_of_terminating() {
    let token = CancelToken::new();
    install_cancel_signals(&token).expect("handlers install");
    assert!(!token.is_cancelled());

    signal_hook::low_level::raise(signal_hook::consts::SIGTERM).expect("raise SIGTERM");

    // Delivery is asynchronous; the process is still alive either way.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !token.is_cancelled() && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(
        token.is_cancelled(),
        "SIGTERM must set the cancellation flag"
    );
}
