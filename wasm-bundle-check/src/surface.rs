//! The module's memory index type, required exports and, on wasm64, growth
//! past 4 GiB.

use std::fmt;

use serde_json::Value;
use wasmtime::ExternType;

use crate::host::Bundle;

/// Which bundle is being checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// The 32-bit rollback asset.
    Wasm32,
    /// The Memory64 bundle.
    Wasm64,
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Arch::Wasm32 => "wasm32",
            Arch::Wasm64 => "wasm64",
        })
    }
}

/// The shared list in `scripts/wasm_bundle_exports.json`.
#[derive(Debug, Clone)]
pub struct ExportLists {
    /// Names the module must export.
    pub wasm: Vec<String>,
    /// Bindings the glue must export.
    pub glue: Vec<String>,
}

impl ExportLists {
    /// Parse the list, refusing an empty one.
    pub fn parse(text: &str, path: &str) -> Result<Self, String> {
        let json: Value = serde_json::from_str(text).map_err(|e| format!("{path}: {e}"))?;
        let list = |key: &str| -> Result<Vec<String>, String> {
            let names: Option<Vec<String>> = json[key]
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_str().map(str::to_owned)).collect());
            match names {
                Some(names) if !names.is_empty() => Ok(names),
                _ => Err(format!(
                    "{path}: \"{key}\" must be a non-empty list of names"
                )),
            }
        };
        Ok(Self {
            wasm: list("wasm")?,
            glue: list("glue")?,
        })
    }
}

/// wasm32 memory is capped at this many 64 KiB pages: exactly 4 GiB.
const WASM32_MAX_PAGES: u64 = 65_536;

/// Check the memory index type, the exports and, for wasm64, growth.
pub fn check(bundle: &Bundle, arch: Arch, exports: &ExportLists) -> Vec<String> {
    let mut failures = Vec::new();
    let module = bundle.module();
    let memory = module.exports().find_map(|e| match e.ty() {
        ExternType::Memory(m) => Some(m),
        _ => None,
    });
    let is_64 = memory.as_ref().map(|m| m.is_64());
    match is_64 {
        None => failures.push("the module exports no linear memory".to_owned()),
        Some(true) if arch == Arch::Wasm32 => failures.push(
            "linear memory has the i64 index type; the wasm32 asset must stay i32".to_owned(),
        ),
        Some(false) if arch == Arch::Wasm64 => failures
            .push("linear memory has the i32 index type; a Memory64 bundle must be i64".to_owned()),
        Some(_) => {}
    }
    let missing: Vec<&str> = exports
        .wasm
        .iter()
        .filter(|name| module.get_export(name).is_none())
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        failures.push(format!(
            "wasm module is missing exports: {}",
            missing.join(", ")
        ));
    }
    if arch == Arch::Wasm64
        && is_64 == Some(true)
        && let Err(e) = grows_past_4_gib(bundle)
    {
        failures.push(format!("cannot use memory beyond 4 GiB: {e}"));
    }
    failures
}

fn grows_past_4_gib(bundle: &Bundle) -> Result<(), String> {
    let mut grown = bundle.fresh().map_err(|e| format!("{e:#}"))?;
    let target = WASM32_MAX_PAGES + 16;
    let pages = grown.grow_to(target).map_err(|e| format!("{e:#}"))?;
    if pages <= WASM32_MAX_PAGES {
        return Err(format!("grew only to {pages} pages"));
    }
    let offset = WASM32_MAX_PAGES * 65_536 + 1;
    let back = grown
        .round_trip_byte(offset, 0xA5)
        .map_err(|e| format!("{e:#}"))?;
    if back != 0xA5 {
        return Err(format!("read {back:#x} back from byte {offset}"));
    }
    Ok(())
}
