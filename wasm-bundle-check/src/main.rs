//! `wasm-bundle-check <wasm32-pkg> <wasm64-pkg>`

use std::path::Path;
use std::process::ExitCode;

use wasm_bundle_check::{Fixtures, check_bundles};

/// Failures printed before the rest are only counted.
const SHOWN: usize = 40;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [pkg32, pkg64] = args.as_slice() else {
        eprintln!("usage: wasm-bundle-check <wasm32-pkg> <wasm64-pkg>");
        return ExitCode::from(2);
    };
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    let outcome = Fixtures::load(root)
        .map_err(|e| vec![e])
        .and_then(|f| check_bundles(Path::new(pkg32), Path::new(pkg64), &f));
    match outcome {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(failures) => {
            eprintln!("❌ wasm-bundle-check: {} failure(s):", failures.len());
            for failure in failures.iter().take(SHOWN) {
                eprintln!("   {failure}");
            }
            if failures.len() > SHOWN {
                eprintln!("   … and {} more", failures.len() - SHOWN);
            }
            ExitCode::FAILURE
        }
    }
}
