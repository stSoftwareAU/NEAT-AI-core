//! Checks the built wasm32 and wasm64 `wasm_activation` bundles without Deno
//! (Issue #1090).

pub mod arch_parity;
pub mod glue;
pub mod golden;
pub mod host;
pub mod surface;

use std::fmt;
use std::path::Path;

use host::Bundle;
use surface::{Arch, ExportLists};

/// Everything a bundle is checked against.
pub struct Fixtures {
    /// The required exports.
    pub exports: ExportLists,
    /// Pruning golden record.
    pub prune: Vec<golden::PruneCase>,
    /// Compaction golden record.
    pub compact: Vec<golden::CompactCase>,
    /// Unused-input compaction golden record.
    pub compact_unused: Vec<golden::CompactCase>,
    /// Score-verified pruning golden record.
    pub score_verified: Vec<golden::ScoreVerifiedCase>,
    /// The wasm32/wasm64 numeric parity fixture.
    pub arch: arch_parity::Fixture,
}

/// Where each fixture lives, relative to the repository root.
const EXPORTS_PATH: &str = "scripts/wasm_bundle_exports.json";
const PRUNE_PATH: &str = "neat-core/tests/golden/prune_wasm_parity.json";
const COMPACT_PATH: &str = "neat-core/tests/golden/compact_wasm_parity.json";
const COMPACT_UNUSED_PATH: &str = "neat-core/tests/golden/compact_unused_wasm_parity.json";
const SCORE_PATH: &str = "neat-core/tests/golden/score_verified_wasm_parity.json";
const ARCH_PATH: &str = "tests/wasm_arch_parity_fixture.json";

impl Fixtures {
    /// Read every fixture from a repository checkout.
    pub fn load(root: &Path) -> Result<Self, String> {
        let read = |path: &str| {
            std::fs::read_to_string(root.join(path)).map_err(|e| format!("cannot read {path}: {e}"))
        };
        let compact = golden::parse_compact(&read(COMPACT_PATH)?, COMPACT_PATH)?;
        let compact_unused =
            golden::parse_compact(&read(COMPACT_UNUSED_PATH)?, COMPACT_UNUSED_PATH)?;
        golden::refuse_duplicate_names(compact.iter().chain(&compact_unused))?;
        Ok(Self {
            exports: ExportLists::parse(&read(EXPORTS_PATH)?, EXPORTS_PATH)?,
            prune: golden::parse_prune(&read(PRUNE_PATH)?, PRUNE_PATH)?,
            compact,
            compact_unused,
            score_verified: golden::parse_score_verified(&read(SCORE_PATH)?, SCORE_PATH)?,
            arch: arch_parity::Fixture::parse(&read(ARCH_PATH)?, ARCH_PATH)?,
        })
    }
}

/// What ran against one bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchReport {
    /// Required module exports and glue bindings found.
    pub exports: (usize, usize),
    /// Pruning cases.
    pub prune: usize,
    /// Compaction cases.
    pub compact: usize,
    /// Unused-input compaction cases.
    pub compact_unused: usize,
    /// Score-verified cases.
    pub score_verified: usize,
    /// Numeric values observed for arch parity.
    pub parity_values: usize,
}

/// What a passing pair was checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    /// The wasm32 bundle.
    pub wasm32: ArchReport,
    /// The wasm64 bundle.
    pub wasm64: ArchReport,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (arch, r) in [("wasm32", self.wasm32), ("wasm64", self.wasm64)] {
            writeln!(
                f,
                "✅ {arch}: memory index type and export surface ({} exports, {} glue bindings)",
                r.exports.0, r.exports.1
            )?;
            writeln!(f, "✅ {arch}: glue agrees with the module")?;
            writeln!(f, "✅ {arch}: {} pruning cases agree", r.prune)?;
            writeln!(
                f,
                "✅ {arch}: {} + {} compaction cases agree",
                r.compact, r.compact_unused
            )?;
            writeln!(
                f,
                "✅ {arch}: {} score-verified cases agree",
                r.score_verified
            )?;
        }
        write!(
            f,
            "✅ wasm32 and wasm64 agree bit-for-bit on {} values",
            self.wasm64.parity_values
        )
    }
}

/// One bundle's checks, with every failure collected.
fn check_one(
    pkg: &Path,
    arch: Arch,
    fixtures: &Fixtures,
    failures: &mut Vec<String>,
) -> (ArchReport, Option<arch_parity::Observations>) {
    let mut report = ArchReport {
        exports: (fixtures.exports.wasm.len(), fixtures.exports.glue.len()),
        prune: 0,
        compact: 0,
        compact_unused: 0,
        score_verified: 0,
        parity_values: 0,
    };
    let mut add = |check: &str, found: Vec<String>| {
        failures.extend(found.into_iter().map(|f| format!("{arch}: {check}: {f}")));
    };
    let base = match Bundle::load(pkg) {
        Ok(bundle) => bundle,
        Err(e) => {
            add("load", vec![format!("{e:#}")]);
            return (report, None);
        }
    };
    add("surface", surface::check(&base, arch, &fixtures.exports));
    add(
        "glue",
        match std::fs::read_to_string(pkg.join("wasm_activation.js")) {
            Ok(source) => glue::check(&source, base.module(), arch, &fixtures.exports.glue),
            Err(e) => vec![format!("cannot read wasm_activation.js: {e}")],
        },
    );

    // A fresh instance per check: a trap leaves an instance unusable.
    let mut run = |check: &str, f: &mut dyn FnMut(&mut Bundle) -> Vec<String>| {
        let found = match base.fresh() {
            Ok(mut bundle) => f(&mut bundle),
            Err(e) => vec![format!("{e:#}")],
        };
        add(check, found);
    };
    run("prune", &mut |b| {
        report.prune = fixtures.prune.len();
        golden::check_prune(b, &fixtures.prune)
    });
    run("compact", &mut |b| {
        report.compact = fixtures.compact.len();
        golden::check_compact(b, &fixtures.compact)
    });
    run("compact unused", &mut |b| {
        report.compact_unused = fixtures.compact_unused.len();
        golden::check_compact(b, &fixtures.compact_unused)
    });
    run("score verified", &mut |b| {
        report.score_verified = fixtures.score_verified.len();
        golden::check_score_verified(b, &fixtures.score_verified)
    });
    let mut observed = None;
    run(
        "arch parity",
        &mut |b| match arch_parity::observe(b, &fixtures.arch) {
            Ok(values) => {
                report.parity_values = values.values().map(Vec::len).sum();
                observed = Some(values);
                Vec::new()
            }
            Err(e) => vec![format!("{e:#}")],
        },
    );
    (report, observed)
}

/// Check both bundles, then the numeric parity between them.
pub fn check_bundles(
    pkg32: &Path,
    pkg64: &Path,
    fixtures: &Fixtures,
) -> Result<Report, Vec<String>> {
    let mut failures = Vec::new();
    let (wasm32, left) = check_one(pkg32, Arch::Wasm32, fixtures, &mut failures);
    let (wasm64, right) = check_one(pkg64, Arch::Wasm64, fixtures, &mut failures);
    if let (Some(left), Some(right)) = (left, right) {
        failures.extend(
            arch_parity::compare(&left, &right)
                .into_iter()
                .map(|f| format!("wasm32/wasm64: arch parity: {f}")),
        );
    }
    if failures.is_empty() {
        Ok(Report { wasm32, wasm64 })
    } else {
        Err(failures)
    }
}
