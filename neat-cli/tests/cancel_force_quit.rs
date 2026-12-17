//! A second signal must force-quit the process with exit code 130 (Issue #998).
//!
//! Raising two signals kills the process that raises them, which would take the
//! test binary down with it. Each scenario therefore re-runs this same test
//! binary as a child, selecting its own test with `--exact` and marking it with
//! `NEAT_CLI_FORCE_QUIT_CHILD`. The child raises both signals; the parent only
//! observes the child's exit status.
#![cfg(unix)]

use neat_cli::cancel::{CancelToken, FORCE_QUIT_EXIT_CODE, install_cancel_signals};
use signal_hook::consts::{SIGINT, SIGTERM};
use std::process::Command;
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "NEAT_CLI_FORCE_QUIT_CHILD";

fn wait_until(deadline_secs: u64, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(deadline_secs);
    while !done() && Instant::now() < deadline {
        std::thread::yield_now();
    }
}

/// Child: raise `first`, wait for the cancel, raise `second`, expect to die.
fn run_child(first: i32, second: i32) {
    let token = CancelToken::new();
    install_cancel_signals(&token).expect("handlers install");

    signal_hook::low_level::raise(first).expect("raise first signal");
    wait_until(5, || token.is_cancelled());
    assert!(
        token.is_cancelled(),
        "the first signal must set the cancellation flag"
    );

    signal_hook::low_level::raise(second).expect("raise second signal");
    // The process should already be gone; surviving is the failure.
    wait_until(5, || false);
    panic!("second signal did not force-quit");
}

/// Parent: re-run this binary as the child and check how it exited.
fn run_parent(scenario: &str) {
    let output = Command::new(std::env::current_exe().expect("current exe"))
        .args(["--exact", scenario, "--test-threads=1", "--nocapture"])
        .env(CHILD_ENV, scenario)
        .output()
        .expect("spawn child test binary");

    // 130 is 128 + SIGINT (2); compared literally so a wrong constant is caught.
    assert_eq!(
        output.status.code(),
        Some(130),
        "child must exit 130 (FORCE_QUIT_EXIT_CODE = {FORCE_QUIT_EXIT_CODE}); status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn scenario(name: &str, first: i32, second: i32) {
    if std::env::var(CHILD_ENV).as_deref() == Ok(name) {
        run_child(first, second);
    } else {
        run_parent(name);
    }
}

#[test]
fn a_second_sigint_force_quits_with_130() {
    scenario("a_second_sigint_force_quits_with_130", SIGINT, SIGINT);
}

#[test]
fn sigterm_after_sigint_force_quits_with_130() {
    // The flag is shared, so any second signal force-quits.
    scenario("sigterm_after_sigint_force_quits_with_130", SIGINT, SIGTERM);
}
