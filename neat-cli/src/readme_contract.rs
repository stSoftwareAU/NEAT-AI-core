//! The README-as-contract flag check (Issue #1001).
//!
//! A trainer's README documents the tool as built: every long flag the binary's
//! `--help` lists must appear in it, and the README must not advertise a flag
//! the binary lacks. NEAT-AI-Forests and NEAT-AI-Ockham each carried a copy of
//! this check; this module is the one copy.
//!
//! The consumer keeps what is genuinely its own: the list of subcommands whose
//! `--help` it passes to [`help_text`], its `FOREIGN` list of other tools' flags
//! the README legitimately quotes (`--release`, `--workspace`, ...), and its
//! charter, literature and repository-layout checks. A consumer's test reads its
//! README, builds the help text, and asserts that [`undocumented_flags`] and
//! [`unknown_flags`] are empty.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Stdio};

/// Flags every clap binary answers that a README need not document.
pub const SELF_FLAGS: &[&str] = &["--help", "--version"];

/// Every `--long-flag` token in `text`.
///
/// A flag starts with `--` followed by a lower-case ASCII letter, at a boundary
/// (the start of the text, or a byte that is neither alphanumeric nor `-`), and
/// continues over lower-case letters, digits and `-`. Trailing `-` is trimmed.
/// A bare `--`, a mid-word `a--b` and an upper-case `--Upper` are not flags.
pub fn long_flags(text: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i + 2 < bytes.len() {
        let boundary = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'-');
        if boundary && bytes[i] == b'-' && bytes[i + 1] == b'-' && bytes[i + 2].is_ascii_lowercase()
        {
            let mut j = i + 2;
            while j < bytes.len()
                && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'-')
            {
                j += 1;
            }
            out.insert(text[i..j].trim_end_matches('-').to_string());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// The body of a `## `-level section from `heading` up to the next `\n## `
/// (or the end of the document), or `None` when the heading is absent.
pub fn section<'a>(doc: &'a str, heading: &str) -> Option<&'a str> {
    let start = doc.find(heading)?;
    let rest = &doc[start..];
    let skip = heading.len().min(3);
    let end = rest[skip..].find("\n## ").map_or(rest.len(), |i| i + skip);
    Some(&rest[..end])
}

/// Flags in `help` (minus [`SELF_FLAGS`]) the README does not mention, sorted.
pub fn undocumented_flags(readme: &str, help: &str) -> Vec<String> {
    let documented = long_flags(readme);
    long_flags(help)
        .into_iter()
        .filter(|f| !SELF_FLAGS.contains(&f.as_str()))
        .filter(|f| !documented.contains(f))
        .collect()
}

/// Flags the README names that `help` does not list and `foreign` (other tools'
/// flags the README legitimately quotes) does not excuse, sorted.
pub fn unknown_flags(readme: &str, help: &str, foreign: &[&str]) -> Vec<String> {
    let known = long_flags(help);
    long_flags(readme)
        .into_iter()
        .filter(|f| !known.contains(f))
        .filter(|f| !foreign.contains(&f.as_str()))
        .collect()
}

/// The concatenated stdout of `<bin> --help` and `<bin> <sub> --help` for each
/// subcommand, each followed by a newline.
///
/// A flag that only exists under a subcommand is invisible to the top-level
/// `--help`, so the consumer lists its subcommands here. Fails loud: any run
/// that cannot start, exits non-zero or prints non-UTF-8 is an `Err` naming the
/// arguments and the exit status or stderr, never a partial text.
pub fn help_text(bin: &Path, subcommands: &[&str]) -> Result<String, String> {
    let mut text = String::new();
    let runs = std::iter::once(None).chain(subcommands.iter().map(|s| Some(*s)));
    for sub in runs {
        let mut args: Vec<&str> = sub.into_iter().collect();
        args.push("--help");
        let out = Command::new(bin)
            .args(&args)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("run {} {args:?}: {e}", bin.display()))?;
        if !out.status.success() {
            return Err(format!(
                "{} {args:?} failed ({}): {}",
                bin.display(),
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let stdout = String::from_utf8(out.stdout)
            .map_err(|e| format!("{} {args:?} printed non-UTF-8 stdout: {e}", bin.display()))?;
        text.push_str(&stdout);
        text.push('\n');
    }
    Ok(text)
}
