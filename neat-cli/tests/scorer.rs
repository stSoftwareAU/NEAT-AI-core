//! Scorer runner and fail-closed output parsing (Issue #999).

use std::collections::BTreeMap;

use neat_cli::scorer::{
    ExternalScorer, ScoreResult, ScorerError, ScorerMode, check_finite, parse_scorer_output,
};

#[test]
fn parses_a_two_stem_output() {
    let s = r#"{"baseline":{"score":0.9,"error":0.1,"complexityPenalty":1e-8,"recordCount":4,"timeTaken":0.1,"costName":"MSE"},
                "candidate-000":{"score":0.95,"error":0.05}}"#;
    let m = parse_scorer_output(s).unwrap();
    assert_eq!(m.len(), 2);
    assert_eq!(m["baseline"].record_count, 4);
    assert_eq!(m["candidate-000"].score, 0.95);
    assert_eq!(m["baseline"].cost_name.as_deref(), Some("MSE"));
}

#[test]
fn missing_baseline_and_malformed_fail_closed() {
    assert_eq!(
        parse_scorer_output(r#"{"x":{"score":1,"error":0}}"#),
        Err(ScorerError::MissingBaseline)
    );
    assert!(matches!(
        parse_scorer_output("not json"),
        Err(ScorerError::Malformed(_))
    ));
    assert_eq!(parse_scorer_output("{}"), Err(ScorerError::MissingBaseline));
}

#[test]
fn duplicate_stems_are_malformed_instead_of_overwriting_a_score() {
    let raw = r#"{"baseline":{"score":0.9,"error":0.1},"baseline":{"score":0.1,"error":0.9}}"#;
    assert!(
        matches!(parse_scorer_output(raw), Err(ScorerError::Malformed(ref m)) if m.contains("duplicate"))
    );
    assert_eq!(
        parse_scorer_output(r#"{"baseline":{"score":0.9,"error":0.1}}"#).unwrap()["baseline"].score,
        0.9
    );
}

#[test]
fn trailing_data_is_malformed() {
    let raw = r#"{"baseline":{"score":0.9,"error":0.1}} {"x":1}"#;
    assert!(matches!(
        parse_scorer_output(raw),
        Err(ScorerError::Malformed(_))
    ));
}

#[test]
fn non_finite_is_rejected() {
    // serde_json refuses the literal before `check_finite` ever runs.
    assert!(
        matches!(
            parse_scorer_output(r#"{"baseline":{"score":1e999,"error":0}}"#),
            Err(ScorerError::Malformed(ref m)) if m.contains("out of range")
        ),
        "{:?}",
        parse_scorer_output(r#"{"baseline":{"score":1e999,"error":0}}"#)
    );
    let result = |score: f64| ScoreResult {
        score,
        error: 0.0,
        complexity_penalty: 0.0,
        record_count: 0,
        sample_rate: None,
        gpu_backend: None,
        cost_name: None,
        time_taken: 0.0,
    };
    let mut m = BTreeMap::new();
    m.insert("baseline".to_string(), result(f64::NAN));
    assert_eq!(
        check_finite(&m),
        Err(ScorerError::NonFinite("baseline".into()))
    );

    let mut m = BTreeMap::new();
    m.insert("baseline".to_string(), result(0.5));
    m.insert("candidate-007".to_string(), result(f64::INFINITY));
    assert_eq!(
        check_finite(&m),
        Err(ScorerError::NonFinite("candidate-007".into()))
    );
}

#[test]
fn modes_map_to_arguments_labels_and_authority() {
    assert!(ScorerMode::Full.is_authoritative());
    assert!(!ScorerMode::Cohort.is_authoritative());
    let sample = ScorerMode::Sample {
        rate: 0.25,
        phase: 3,
    };
    assert!(!sample.is_authoritative());
    assert_eq!(ScorerMode::Full.label(), "full");
    assert_eq!(ScorerMode::Cohort.label(), "cohort");
    assert_eq!(sample.label(), "sample");
    assert!(ScorerMode::Full.args().is_empty());
    assert_eq!(ScorerMode::Cohort.args(), ["--cohort"]);
    assert_eq!(
        sample.args(),
        ["--sample-rate", "0.25", "--sample-phase", "3"]
    );
}

#[test]
fn spawn_failure_names_the_binary() {
    let sc = ExternalScorer::new("/definitely/not/a/scorer");
    let tmp = tempfile::tempdir().unwrap();
    match sc.score_directory(tmp.path(), tmp.path(), ScorerMode::Full) {
        Err(ScorerError::Spawn(m)) => assert!(m.contains("/definitely/not/a/scorer"), "{m}"),
        other => panic!("expected Spawn, got {other:?}"),
    }
}

#[cfg(unix)]
mod stub {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const OK_JSON: &str =
        r#"{"baseline":{"score":0.9,"error":0.1},"candidate":{"score":0.95,"error":0.05}}"#;

    fn stub(dir: &Path, body: &str) -> PathBuf {
        let path = dir.join("scorer.sh");
        // Mirrors the real scorer: creatures and training directories are the
        // last two arguments and must exist.
        let guard = r#"for a in "$@"; do prev=$last; last=$a; done
for d in "$prev" "$last"; do
  [ -d "$d" ] || { echo "rust_scorer: $d is not a directory" >&2; exit 2; }
done"#;
        // `cp` writes the file that is run. If this process did, a test that
        // forks meanwhile would hold it open for writing, and Linux refuses to
        // run such a file ("Text file busy", Issue #1098).
        let source = dir.join("scorer.txt");
        std::fs::write(&source, format!("#!/bin/sh\n{guard}\n{body}\n")).unwrap();
        let copied = Command::new("cp").arg(&source).arg(&path).status().unwrap();
        assert!(copied.success(), "cp: {copied}");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// Real `creatures` and `training` directories inside `dir`.
    fn dirs(dir: &Path) -> (PathBuf, PathBuf) {
        let creatures = dir.join("creatures");
        let training = dir.join("training");
        std::fs::create_dir(&creatures).unwrap();
        std::fs::create_dir(&training).unwrap();
        (creatures, training)
    }

    #[test]
    fn a_successful_run_returns_results_stderr_and_the_expected_argv() {
        let tmp = tempfile::tempdir().unwrap();
        let log = tmp.path().join("argv.log");
        let bin = stub(
            tmp.path(),
            &format!(
                "echo \"$*\" >> '{}'\necho '[cohort] hosted 2 creatures' >&2\necho '{OK_JSON}'",
                log.display()
            ),
        );
        let mut sc = ExternalScorer::new(&bin);
        sc.extra_args = vec!["--gpu".into(), "off".into()];
        let (creatures, training) = dirs(tmp.path());
        let run = sc
            .score_directory(
                &creatures,
                &training,
                ScorerMode::Sample {
                    rate: 0.5,
                    phase: 1,
                },
            )
            .unwrap();
        assert_eq!(run.results.len(), 2);
        assert_eq!(run.results["candidate"].score, 0.95);
        assert!(run.stderr.contains("[cohort] hosted 2 creatures"));
        let logged = std::fs::read_to_string(&log).unwrap();
        assert_eq!(
            logged.trim(),
            format!(
                "--sample-rate 0.5 --sample-phase 1 --gpu off {} {}",
                creatures.display(),
                training.display()
            )
        );
    }

    #[test]
    fn a_failing_scorer_reports_status_and_stderr() {
        let tmp = tempfile::tempdir().unwrap();
        let (creatures, training) = dirs(tmp.path());
        let bin = stub(tmp.path(), "echo boom >&2\nexit 3");
        match ExternalScorer::new(&bin).score_directory(&creatures, &training, ScorerMode::Full) {
            Err(ScorerError::Failed { status, stderr }) => {
                assert!(status.contains('3'), "{status}");
                assert_eq!(stderr, "boom");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[test]
    fn stderr_is_truncated_to_its_last_2000_characters() {
        let tmp = tempfile::tempdir().unwrap();
        let (creatures, training) = dirs(tmp.path());
        let a = "a".repeat(3000);
        let bin = stub(tmp.path(), &format!("printf '{a}END' >&2\nexit 1"));
        match ExternalScorer::new(&bin).score_directory(&creatures, &training, ScorerMode::Full) {
            Err(ScorerError::Failed { stderr, .. }) => {
                assert_eq!(stderr.chars().count(), 2000);
                assert!(stderr.ends_with("END"));
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[test]
    fn a_run_without_baseline_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let (creatures, training) = dirs(tmp.path());
        let bin = stub(tmp.path(), r#"echo '{"candidate":{"score":1,"error":0}}'"#);
        assert_eq!(
            ExternalScorer::new(&bin)
                .score_directory(&creatures, &training, ScorerMode::Full)
                .unwrap_err(),
            ScorerError::MissingBaseline
        );
    }

    #[test]
    fn a_missing_training_directory_is_refused_by_the_scorer() {
        let tmp = tempfile::tempdir().unwrap();
        let (creatures, _) = dirs(tmp.path());
        let missing = tmp.path().join("absent");
        let bin = stub(tmp.path(), &format!("echo '{OK_JSON}'"));
        match ExternalScorer::new(&bin).score_directory(&creatures, &missing, ScorerMode::Full) {
            Err(ScorerError::Failed { stderr, .. }) => {
                assert!(stderr.contains("is not a directory"), "{stderr}");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }
}
