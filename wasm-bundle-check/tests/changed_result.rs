//! A bundle with one changed result is refused.

mod common;

use std::process::Command;

use common::{Answers, Package, exports_list, fixtures, names, package, write};
use wasm_bundle_check::surface::Arch;
use wasm_bundle_check::{ArchReport, Report, check_bundles};

fn check(p32: &Package, p64: &Package) -> Result<Report, Vec<String>> {
    let (d32, d64) = (write(p32), write(p64));
    check_bundles(d32.path(), d64.path(), &fixtures())
}

#[test]
fn an_unchanged_pair_passes_and_every_fixture_ran_on_both_arches() {
    let answers = Answers::default();
    let report = check(
        &package(Arch::Wasm32, &answers),
        &package(Arch::Wasm64, &answers),
    )
    .expect("the unchanged pair passes");

    let listed = exports_list();
    let ran = ArchReport {
        exports: (names(&listed["wasm"]).len(), names(&listed["glue"]).len()),
        prune: 2,
        compact: 1,
        compact_unused: 1,
        score_verified: 1,
        // shape 3, activate 2, view 2, trace 3, loss 1, squash and derivative 2.
        parity_values: 13,
    };
    assert_eq!(report.wasm32, ran);
    assert_eq!(report.wasm64, ran);
    assert!(ran.exports.0 > 0 && ran.exports.1 > 0);
}

fn f32_pair(key: &str, a: f32, b: f32) -> (String, String) {
    (
        format!("{key}: 0x{:08x} vs 0x{:08x}", a.to_bits(), b.to_bits()),
        format!("{key}: 0x{:08x} vs 0x{:08x}", b.to_bits(), a.to_bits()),
    )
}

fn f64_pair(key: &str, a: f64, b: f64) -> (String, String) {
    (
        format!("{key}: 0x{:016x} vs 0x{:016x}", a.to_bits(), b.to_bits()),
        format!("{key}: 0x{:016x} vs 0x{:016x}", b.to_bits(), a.to_bits()),
    )
}

#[test]
fn one_changed_golden_answer_on_either_arch_is_refused_naming_the_path() {
    type Change = fn(&mut Answers);
    let table: [(Change, &[&str]); 5] = [
        (
            |a| a.prune_neuron = r#"{"ok":true,"bias":0.6}"#.into(),
            &["prune: p1: $.bias: native 0.5, wasm 0.6"],
        ),
        (
            |a| a.prune_synapse = r#"{"ok":true,"weight":0.35}"#.into(),
            &["prune: p2: $.weight: native 0.25, wasm 0.35"],
        ),
        (
            |a| a.compact = a.compact.replace("\"n\":3", "\"n\":4"),
            &[
                "compact: c1: $.n: native 3, wasm 4",
                "compact unused: u1: $.n: native 3, wasm 4",
            ],
        ),
        (
            |a| a.score = r#"{"ok":true,"score":-1.6}"#.into(),
            &["score verified: s1: $.score: native -1.5, wasm -1.6"],
        ),
        (
            |a| a.scorer_calls = 2,
            &["score verified: s1: scorer called 2 time(s), native called it 1"],
        ),
    ];
    for arch in [Arch::Wasm32, Arch::Wasm64] {
        for (change, expected) in table {
            let good = Answers::default();
            let mut bad = good.clone();
            change(&mut bad);
            let pick = |a: Arch| package(a, if a == arch { &bad } else { &good });

            let failures = check(&pick(Arch::Wasm32), &pick(Arch::Wasm64))
                .expect_err("a changed answer is refused");

            let expected: Vec<String> = expected.iter().map(|e| format!("{arch}: {e}")).collect();
            assert_eq!(failures, expected);
        }
    }
}

#[test]
fn one_changed_numeric_result_on_either_arch_breaks_arch_parity() {
    type Change = fn(&mut Answers);
    let table: [(Change, (String, String)); 7] = [
        (
            |a| a.num_neurons = 4,
            ("shape[0]: 0x3 vs 0x4".into(), "shape[0]: 0x4 vs 0x3".into()),
        ),
        (
            |a| a.activate[1] = 2.5,
            f32_pair("activate[0][1]", 2.0, 2.5),
        ),
        (
            |a| a.activate_view[0] = 3.5,
            f32_pair("activate_view[0][0]", 3.0, 3.5),
        ),
        (
            |a| a.trace[2] = 7.5,
            f32_pair("activate_and_trace[0][2]", 7.0, 7.5),
        ),
        (
            |a| a.loss = 0.875,
            f64_pair("mse_sum_batch_packed[0]", 0.75, 0.875),
        ),
        (
            |a| a.squash = 0.625,
            f64_pair("squash_derivative_sweep[0]", 0.5, 0.625),
        ),
        (
            |a| a.derivative = 0.25,
            f64_pair("squash_derivative_sweep[1]", 0.125, 0.25),
        ),
    ];
    for arch in [Arch::Wasm32, Arch::Wasm64] {
        for (change, (on_64, on_32)) in &table {
            let good = Answers::default();
            let mut bad = good.clone();
            change(&mut bad);
            let pick = |a: Arch| package(a, if a == arch { &bad } else { &good });

            let failures = check(&pick(Arch::Wasm32), &pick(Arch::Wasm64))
                .expect_err("a changed value is refused");

            let line = if arch == Arch::Wasm64 { on_64 } else { on_32 };
            // The shape marker is decimal, not a bit pattern.
            assert_eq!(failures, [format!("wasm32/wasm64: arch parity: {line}")]);
        }
    }
}

fn binary(args: &[&std::ffi::OsStr]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_wasm-bundle-check"))
        .args(args)
        .output()
        .expect("the binary runs");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_binary_exits_1_and_reports_a_broken_pair() {
    let answers = Answers::default();
    let d32 = write(&package(Arch::Wasm32, &answers));
    let d64 = write(&package(Arch::Wasm64, &answers));

    // Synthetic answers cannot satisfy the repository's real golden records.
    let (code, stderr) = binary(&[d32.path().as_os_str(), d64.path().as_os_str()]);

    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("wasm32: prune: "), "{stderr}");
    assert!(stderr.contains(" more"), "failures are capped: {stderr}");
}

#[test]
fn the_binary_exits_2_on_bad_usage() {
    let (code, stderr) = binary(&["only-one".as_ref()]);

    assert_eq!(code, Some(2));
    assert!(stderr.contains("usage: wasm-bundle-check"), "{stderr}");
}
