//! External `rust_scorer` directory-mode runner (Issue #999).
//!
//! The scorer binary is invoked as
//! `rust_scorer [--cohort | --sample-rate R --sample-phase P] <creatures> <training-dir>`
//! and prints one JSON object keyed by creature file stem. Any failure —
//! non-zero exit, malformed JSON, duplicate stems, trailing data, a missing
//! `baseline` entry, a non-finite score — is an error. Nothing here ever
//! guesses a score.
//!
//! Forests, Ockham and Rebase each carried a copy of this. Each consumer keeps
//! its own `DirectoryScorer` trait, its reserved-flag and cohort policy and its
//! scorer identity; only the runner and the output parsing are shared.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde::{Deserialize, Serialize};

/// Reserved result stem every scorer output must carry.
pub const BASELINE_STEM: &str = "baseline";

/// One scorer result. `score` is the acceptance metric — **larger is better**.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ScoreResult {
    /// `1 - error - complexityPenalty - versionPenalty`.
    pub score: f64,
    /// Mean cost over scored records.
    pub error: f64,
    /// Structural penalty (includes `3e-9` per `IF` neuron).
    #[serde(default)]
    pub complexity_penalty: f64,
    /// Records scored (the sampled count in sample mode).
    #[serde(default)]
    pub record_count: u64,
    /// Sample rate when the scorer ran in sample mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    /// Scorer-reported backend label (`cpu-fallback`, `metal`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_backend: Option<String>,
    /// Scorer-reported cost function name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_name: Option<String>,
    /// Scorer wall time in seconds.
    #[serde(default, rename = "timeTaken")]
    pub time_taken: f64,
}

/// How the scorer is asked to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScorerMode {
    /// Full canonical corpus — the only authoritative mode.
    Full,
    /// Exact cohort ranking (`--cohort`); not authoritative for acceptance.
    Cohort,
    /// Record sub-sampling — a cheap, explicitly non-authoritative screen.
    Sample {
        /// Rate in `(0, 1)`.
        rate: f64,
        /// Stride phase so successive screens see different records.
        phase: u64,
    },
}

impl ScorerMode {
    /// `true` only for [`ScorerMode::Full`].
    pub fn is_authoritative(self) -> bool {
        matches!(self, Self::Full)
    }

    /// Label used in journals.
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Cohort => "cohort",
            Self::Sample { .. } => "sample",
        }
    }

    /// Command-line arguments this mode adds ahead of the directories.
    pub fn args(self) -> Vec<String> {
        match self {
            Self::Full => Vec::new(),
            Self::Cohort => vec!["--cohort".to_string()],
            Self::Sample { rate, phase } => vec![
                "--sample-rate".to_string(),
                format!("{rate}"),
                "--sample-phase".to_string(),
                phase.to_string(),
            ],
        }
    }
}

/// Scorer failure — always fail closed.
#[derive(Debug, Clone, PartialEq)]
pub enum ScorerError {
    /// Could not spawn the binary.
    Spawn(String),
    /// Non-zero exit.
    Failed {
        /// Exit status description.
        status: String,
        /// Tail of stderr.
        stderr: String,
    },
    /// Output was not the expected JSON.
    Malformed(String),
    /// Reserved `baseline` stem missing from output.
    MissingBaseline,
    /// A score or error was NaN or infinite.
    NonFinite(String),
}

impl fmt::Display for ScorerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(m) => write!(f, "cannot run scorer: {m}"),
            Self::Failed { status, stderr } => write!(f, "scorer failed ({status}): {stderr}"),
            Self::Malformed(m) => write!(f, "scorer output malformed: {m}"),
            Self::MissingBaseline => write!(f, "scorer output has no `baseline` entry"),
            Self::NonFinite(k) => write!(f, "scorer returned a non-finite result for `{k}`"),
        }
    }
}

impl std::error::Error for ScorerError {}

/// Parse scorer stdout; every entry must be finite and `baseline` must exist.
///
/// # Errors
///
/// [`ScorerError::Malformed`] for invalid JSON, a duplicate stem or trailing
/// data; [`ScorerError::MissingBaseline`] without a `baseline` entry;
/// [`ScorerError::NonFinite`] for a NaN or infinite score or error.
pub fn parse_scorer_output(stdout: &str) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
    struct UniqueScores;
    impl<'de> serde::de::Visitor<'de> for UniqueScores {
        type Value = BTreeMap<String, ScoreResult>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a map of unique creature stems to scorer results")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut scores = BTreeMap::new();
            while let Some((id, result)) = map.next_entry::<String, ScoreResult>()? {
                if scores.insert(id.clone(), result).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate scorer result for `{id}`"
                    )));
                }
            }
            Ok(scores)
        }
    }
    let mut de = serde_json::Deserializer::from_str(stdout.trim());
    let parsed = serde::Deserializer::deserialize_map(&mut de, UniqueScores)
        .map_err(|e| ScorerError::Malformed(e.to_string()))?;
    de.end()
        .map_err(|e| ScorerError::Malformed(e.to_string()))?;
    if !parsed.contains_key(BASELINE_STEM) {
        return Err(ScorerError::MissingBaseline);
    }
    check_finite(&parsed)?;
    Ok(parsed)
}

/// Reject any non-finite score or error.
///
/// # Errors
///
/// [`ScorerError::NonFinite`] naming the first offending stem.
pub fn check_finite(results: &BTreeMap<String, ScoreResult>) -> Result<(), ScorerError> {
    for (k, v) in results {
        if !v.score.is_finite() || !v.error.is_finite() {
            return Err(ScorerError::NonFinite(k.clone()));
        }
    }
    Ok(())
}

/// A successful scorer run: the parsed results and the raw stderr.
#[derive(Debug, Clone, PartialEq)]
pub struct ScorerRun {
    /// Results keyed by creature file stem.
    pub results: BTreeMap<String, ScoreResult>,
    /// The scorer's stderr, kept so a consumer can read its own `[cohort]` note.
    pub stderr: String,
}

/// The real `rust_scorer` binary.
#[derive(Debug, Clone)]
pub struct ExternalScorer {
    /// Path (or `$PATH` name) of the scorer binary.
    pub binary: PathBuf,
    /// Backend and cost arguments passed verbatim after the mode's own.
    pub extra_args: Vec<String>,
}

impl ExternalScorer {
    /// Scorer at `binary` with no extra arguments.
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
            extra_args: Vec::new(),
        }
    }

    /// Run `cmd` with stdin closed and stdout/stderr captured.
    ///
    /// # Errors
    ///
    /// [`ScorerError::Spawn`] when it cannot start; [`ScorerError::Failed`]
    /// (with the last 2000 characters of stderr) on a non-zero exit.
    pub fn run(&self, cmd: &mut Command) -> Result<Output, ScorerError> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        crate::log::flush();
        let out = cmd
            .output()
            .map_err(|e| ScorerError::Spawn(format!("{}: {e}", self.binary.display())))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: String = stderr
                .chars()
                .rev()
                .take(2000)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            return Err(ScorerError::Failed {
                status: out.status.to_string(),
                stderr: tail.trim().to_string(),
            });
        }
        Ok(out)
    }

    /// Score every creature in `creature_dir` against `training_dir` in `mode`.
    ///
    /// # Errors
    ///
    /// Any [`ScorerError`] from running the binary or parsing its output.
    pub fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<ScorerRun, ScorerError> {
        let mut cmd = Command::new(&self.binary);
        cmd.args(mode.args())
            .args(&self.extra_args)
            .arg(creature_dir)
            .arg(training_dir);
        let out = self.run(&mut cmd)?;
        Ok(ScorerRun {
            results: parse_scorer_output(&String::from_utf8_lossy(&out.stdout))?,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}
