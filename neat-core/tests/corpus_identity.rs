//! Pins the fleet corpus identity (Issue #996) against a fixed corpus.

use neat_core::corpus::{corpus_info, write_bin_file};
use neat_core::training_data::TrainingDataConfig;
use serde_json::json;

/// `0.bin` holds records 0..10 (120 bytes: head and tail both mixed) and
/// `1.bin` holds records 10..13 (36 bytes: head only). Each record is inputs
/// `[i, -i]` and target `[2 * i]`.
fn write_fixture(dir: &std::path::Path) {
    let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..13)
        .map(|i| (vec![i as f32, -(i as f32)], vec![2.0 * i as f32]))
        .collect();
    write_bin_file(&dir.join("0.bin"), &recs[..10]).unwrap();
    write_bin_file(&dir.join("1.bin"), &recs[10..]).unwrap();
}

// Derivation of the literal: FNV offset 0xcbf29ce484222325, prime
// 0x100000001b3; mix the widths as u64 LE, then per file the length as u64 LE,
// the name bytes, the head (up to 64 bytes) and, when len > 64, the last 64
// bytes. It was computed outside Rust, so a change to the digest fails here.
// The family copies produce the same value because this module is their code
// moved verbatim.
const FIXTURE_IDENTITY: &str = "2a0b70a1dd58babd";

#[test]
fn the_fleet_corpus_identity_is_unchanged_for_a_fixed_corpus() {
    let tmp = tempfile::tempdir().unwrap();
    write_fixture(tmp.path());
    let info = corpus_info(tmp.path(), &TrainingDataConfig::new(2, 1)).unwrap();
    assert_eq!(info.identity, FIXTURE_IDENTITY);
    assert_eq!(info.record_count, 13);
    assert_eq!(info.file_count, 2);
    assert_eq!(info.input_count, 2);
    assert_eq!(info.output_count, 1);
}

#[test]
fn serialised_corpus_info_uses_camel_case_keys() {
    let tmp = tempfile::tempdir().unwrap();
    write_fixture(tmp.path());
    let info = corpus_info(tmp.path(), &TrainingDataConfig::new(2, 1)).unwrap();
    assert_eq!(
        serde_json::to_value(info).unwrap(),
        json!({
            "identity": "2a0b70a1dd58babd",
            "recordCount": 13,
            "fileCount": 2,
            "inputCount": 2,
            "outputCount": 1,
        })
    );
}
