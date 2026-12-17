//! Lightweight coloured stderr logging for interactive trainer runs (Issue #998).
//!
//! Everything goes to **stderr** so stdout stays clean for machine-readable
//! output. Colour is enabled only when stderr is a terminal and neither
//! `NO_COLOR` nor the app-specific opt-out named in [`init`] (for example
//! `FORESTS_NO_COLOR`) is set. A variable counts as set when it is present at
//! all, even with an empty value.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

static COLOUR_ENABLED: AtomicU8 = AtomicU8::new(2); // 0=off 1=on 2=undecided

/// The colour rule: a terminal, and no opt-out variable set.
fn colour_wanted(
    stderr_is_terminal: bool,
    app_no_color_var: Option<&str>,
    is_set: impl Fn(&str) -> bool,
) -> bool {
    stderr_is_terminal && !is_set("NO_COLOR") && !app_no_color_var.is_some_and(&is_set)
}

fn decide(app_no_color_var: Option<&str>) -> bool {
    colour_wanted(std::io::stderr().is_terminal(), app_no_color_var, |n| {
        std::env::var_os(n).is_some()
    })
}

/// Decide colour now, honouring `NO_COLOR` and the app's own opt-out variable.
///
/// Call this before the first log line: without it the first line decides
/// lazily and honours `NO_COLOR` only.
pub fn init(app_no_color_var: &str) {
    let enabled = decide(Some(app_no_color_var));
    COLOUR_ENABLED.store(u8::from(enabled), Ordering::Relaxed);
}

fn colour_enabled() -> bool {
    match COLOUR_ENABLED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let enabled = decide(None);
            COLOUR_ENABLED.store(u8::from(enabled), Ordering::Relaxed);
            enabled
        }
    }
}

fn paint(code: &str, text: &str, colour: bool) -> String {
    if colour {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

#[derive(Clone, Copy)]
enum Status {
    Info,
    Ok,
    Warn,
}

fn render_status(status: Status, msg: &str, colour: bool) -> String {
    let (code, glyph) = match status {
        Status::Info => ("1;36", "●"),
        Status::Ok => ("1;32", "✓"),
        Status::Warn => ("1;33", "⚠"),
    };
    format!("{} {msg}", paint(code, glyph, colour))
}

fn render_detail(msg: &str, colour: bool) -> String {
    format!("  {}", paint("2", msg, colour))
}

fn render_progress(spinner: char, msg: &str, colour: bool) -> String {
    format!(
        "\r{} {msg}                    ",
        paint("1;35", &spinner.to_string(), colour)
    )
}

fn render_progress_done(msg: &str, colour: bool) -> String {
    format!("\r{} {msg}                    ", paint("1;32", "✓", colour))
}

/// Informational line (`●`).
pub fn info(msg: &str) {
    eprintln!("{}", render_status(Status::Info, msg, colour_enabled()));
}

/// Success line (`✓`).
pub fn ok(msg: &str) {
    eprintln!("{}", render_status(Status::Ok, msg, colour_enabled()));
}

/// Warning line (`⚠`).
pub fn warn(msg: &str) {
    eprintln!("{}", render_status(Status::Warn, msg, colour_enabled()));
}

/// Indented, dimmed detail line.
pub fn detail(msg: &str) {
    eprintln!("{}", render_detail(msg, colour_enabled()));
}

/// Bright progress update with a spinner glyph, rewriting the current line.
pub fn progress(spinner: char, msg: &str) {
    eprint!("{}", render_progress(spinner, msg, colour_enabled()));
    let _ = std::io::stderr().flush();
}

/// Finish a progress line (newline after `\r` updates).
pub fn progress_done(msg: &str) {
    eprintln!("{}", render_progress_done(msg, colour_enabled()));
}

/// Flush stderr (for example before spawning a child so interleaving is tidy).
pub fn flush() {
    let _ = std::io::stderr().flush();
}

/// Spinner state for periodic progress.
#[derive(Debug)]
pub struct Spinner {
    frames: &'static [char],
    idx: usize,
    last: Instant,
    every: Duration,
}

impl Spinner {
    /// Create a spinner that advances at most every `every` duration.
    pub fn new(every: Duration) -> Self {
        Self {
            frames: &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'],
            idx: 0,
            last: Instant::now()
                .checked_sub(every)
                .unwrap_or_else(Instant::now),
            every,
        }
    }

    /// Advance and return the current glyph when enough time has elapsed.
    pub fn tick(&mut self) -> Option<char> {
        if self.last.elapsed() < self.every {
            return None;
        }
        self.last = Instant::now();
        let ch = self.frames[self.idx % self.frames.len()];
        self.idx = self.idx.wrapping_add(1);
        Some(ch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_renders_coloured_and_plain() {
        assert_eq!(
            render_status(Status::Info, "hello", true),
            "\x1b[1;36m●\x1b[0m hello"
        );
        assert_eq!(render_status(Status::Info, "hello", false), "● hello");
    }

    #[test]
    fn ok_renders_coloured_and_plain() {
        assert_eq!(
            render_status(Status::Ok, "done", true),
            "\x1b[1;32m✓\x1b[0m done"
        );
        assert_eq!(render_status(Status::Ok, "done", false), "✓ done");
    }

    #[test]
    fn warn_renders_coloured_and_plain() {
        assert_eq!(
            render_status(Status::Warn, "careful", true),
            "\x1b[1;33m⚠\x1b[0m careful"
        );
        assert_eq!(render_status(Status::Warn, "careful", false), "⚠ careful");
    }

    #[test]
    fn detail_renders_coloured_and_plain() {
        assert_eq!(render_detail("note", true), "  \x1b[2mnote\x1b[0m");
        assert_eq!(render_detail("note", false), "  note");
    }

    #[test]
    fn progress_renders_coloured_and_plain() {
        assert_eq!(
            render_progress('⠋', "msg", false),
            "\r⠋ msg                    "
        );
        assert_eq!(
            render_progress('⠋', "msg", true),
            "\r\x1b[1;35m⠋\x1b[0m msg                    "
        );
    }

    #[test]
    fn progress_done_renders_coloured_and_plain() {
        assert_eq!(
            render_progress_done("msg", false),
            "\r✓ msg                    "
        );
        assert_eq!(
            render_progress_done("msg", true),
            "\r\x1b[1;32m✓\x1b[0m msg                    "
        );
    }

    fn set_of<'a>(names: &'a [&'a str]) -> impl Fn(&str) -> bool + 'a {
        move |n| names.contains(&n)
    }

    #[test]
    fn colour_is_on_for_a_terminal_with_nothing_set() {
        assert!(colour_wanted(true, Some("OCKHAM_NO_COLOR"), set_of(&[])));
        assert!(colour_wanted(true, None, set_of(&[])));
    }

    #[test]
    fn colour_is_off_when_stderr_is_not_a_terminal() {
        assert!(!colour_wanted(false, Some("OCKHAM_NO_COLOR"), set_of(&[])));
        assert!(!colour_wanted(false, None, set_of(&[])));
    }

    #[test]
    fn colour_is_off_when_no_color_is_set() {
        assert!(!colour_wanted(
            true,
            Some("OCKHAM_NO_COLOR"),
            set_of(&["NO_COLOR"])
        ));
        assert!(!colour_wanted(true, None, set_of(&["NO_COLOR"])));
    }

    #[test]
    fn colour_is_off_when_the_named_app_variable_is_set() {
        assert!(!colour_wanted(
            true,
            Some("OCKHAM_NO_COLOR"),
            set_of(&["OCKHAM_NO_COLOR"])
        ));
    }

    #[test]
    fn colour_ignores_an_app_variable_that_was_not_named() {
        let set = ["FORESTS_NO_COLOR"];
        assert!(colour_wanted(true, Some("OCKHAM_NO_COLOR"), set_of(&set)));
        assert!(colour_wanted(true, None, set_of(&set)));
    }

    #[test]
    fn a_zero_interval_spinner_cycles_through_the_ten_frames() {
        let mut spinner = Spinner::new(Duration::ZERO);
        let frames: Vec<char> = (0..11).map(|_| spinner.tick().unwrap()).collect();
        let expected: Vec<char> = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏⠋".chars().collect();
        assert_eq!(frames, expected);
    }

    #[test]
    fn a_slow_spinner_yields_its_first_frame_then_waits() {
        let mut spinner = Spinner::new(Duration::from_secs(3600));
        assert_eq!(spinner.tick(), Some('⠋'));
        assert_eq!(spinner.tick(), None);
    }
}
