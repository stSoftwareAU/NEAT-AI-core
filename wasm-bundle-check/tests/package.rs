//! Bundles that are broken in shape rather than in an answer.

mod common;

use std::sync::Arc;

use common::{Answers, GLUE_MODULE, Package, fixtures, package, write};
use wasm_bundle_check::check_bundles;
use wasm_bundle_check::host::{Bundle, Callback, JsValue, coerce};
use wasm_bundle_check::surface::Arch;
use wasmtime::ValType;

/// Failures of a pair in which only the `arch` bundle was edited.
fn failures_after(arch: Arch, edit: impl Fn(&mut Package)) -> Vec<String> {
    let build = |a: Arch| {
        let mut p = package(a, &Answers::default());
        if a == arch {
            edit(&mut p);
        }
        write(&p)
    };
    let (d32, d64) = (build(Arch::Wasm32), build(Arch::Wasm64));
    check_bundles(d32.path(), d64.path(), &fixtures()).expect_err("a broken pair is refused")
}

fn assert_reported(failures: &[String], expected: &str) {
    assert!(
        failures.iter().any(|f| f.contains(expected)),
        "no failure says {expected:?}: {failures:#?}"
    );
}

#[test]
fn a_module_of_the_other_address_size_is_refused_in_either_slot() {
    for (slot, other, expected) in [
        (
            Arch::Wasm64,
            Arch::Wasm32,
            "wasm64: surface: linear memory has the i32 index type",
        ),
        (
            Arch::Wasm32,
            Arch::Wasm64,
            "wasm32: surface: linear memory has the i64 index type",
        ),
    ] {
        let failures = failures_after(slot, |p| *p = package(other, &Answers::default()));
        assert_reported(&failures, expected);
    }
}

#[test]
fn a_missing_wasm_export_is_named() {
    let failures = failures_after(Arch::Wasm64, |p| {
        p.wat = p.wat.replace("(export \"unsquash\")", "(export \"gone\")");
    });
    assert_reported(
        &failures,
        "wasm64: surface: wasm module is missing exports: unsquash",
    );
}

#[test]
fn a_missing_parity_surface_is_named() {
    let failures = failures_after(Arch::Wasm32, |p| {
        p.wat = p
            .wat
            .replace("(export \"prune_neuron\")", "(export \"gone\")");
    });
    assert_reported(
        &failures,
        "wasm32: prune: the bundle exports no prune_neuron() — the pruning surface never reached wasm",
    );
}

#[test]
fn a_glue_that_disagrees_with_its_module_is_refused_naming_the_symbol() {
    let table: [(&str, &str, &str); 6] = [
        (
            "export function squash() {}\n",
            "",
            "generated glue is missing the binding squash",
        ),
        (
            "wasm.__wbindgen_free(ptr, arg.length, 1);",
            "wasm.__wbindgen_free(ptr, f(1, 2));",
            "the glue calls wasm.__wbindgen_free with 2 arguments, the export takes 3",
        ),
        (
            "wasm.__wbindgen_free(",
            "wasm.__wbindgen_gone(",
            "the glue uses wasm.__wbindgen_gone, which the module does not export",
        ),
        (
            "__wbindgen_init_externref_table: function()",
            "renamed: function()",
            "the glue defines no import __wbindgen_init_externref_table",
        ),
        (
            "function (arg0, arg1, arg2, arg3)",
            "function (arg0, arg1)",
            "import __wbg_call_e35ef524529c760f: the glue takes 2 parameters, the module passes 4",
        ),
        (
            "function __wbg_get_imports",
            "function other",
            "cannot read __wbg_get_imports",
        ),
    ];
    for (from, to, expected) in table {
        let failures = failures_after(Arch::Wasm32, |p| {
            assert!(p.glue.contains(from), "the fixture glue has {from:?}");
            p.glue = p.glue.replace(from, to);
        });
        assert_reported(&failures, &format!("wasm32: glue: {expected}"));
    }
}

#[test]
fn a_glue_the_reader_loses_its_place_in_is_refused() {
    let table = [
        // The quote in the regex would otherwise blank the bad call after it.
        (
            "const r = /'/;\nwasm.__wbindgen_gone();\n",
            "a string does not end on its line",
        ),
        ("const t = `left open;\n", "a string is never closed"),
        ("/* left open\n", "a comment is never closed"),
        ("const u = f(1;\n", "a bracket has no partner"),
    ];
    for (tail, expected) in table {
        let failures = failures_after(Arch::Wasm32, |p| p.glue.push_str(tail));
        let glue = package(Arch::Wasm32, &Answers::default()).glue;
        let line = glue.matches('\n').count() + 1;
        assert_reported(
            &failures,
            &format!("wasm32: glue: line {line}: cannot read the glue: {expected}"),
        );
    }
}

#[test]
fn a_glue_that_never_touches_the_module_is_refused() {
    let failures = failures_after(Arch::Wasm64, |p| p.glue = p.glue.replace("wasm.", "w_"));
    assert_reported(
        &failures,
        "wasm64: glue: the glue refers to no wasm.<export>",
    );
}

#[test]
fn the_wasm32_glue_packed_with_the_wasm64_module_is_refused() {
    let wasm32 = package(Arch::Wasm32, &Answers::default()).glue;
    let failures = failures_after(Arch::Wasm64, |p| p.glue.clone_from(&wasm32));
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert_reported(&failures, "malloc(…) >>> 0 truncates a 64-bit pointer");
}

fn bundle(wat: &str) -> Bundle {
    Bundle::from_bytes(&wat::parse_str(wat).expect("valid WAT")).expect("instantiates")
}

#[test]
fn an_unimplemented_import_traps_naming_itself() {
    for (import, signature, arguments) in [
        ("__wbg_mystery_0123456789abcdef", "", ""),
        (
            "__wbg_call_b51a1c7f745e08a9",
            "(param i32 i32 i32)",
            "(i32.const 0) (i32.const 0) (i32.const 0)",
        ),
    ] {
        let mut subject = bundle(&format!(
            "(module (import \"{GLUE_MODULE}\" \"{import}\" (func $f {signature}))
               (func (export \"__wbindgen_start\"))
               (func (export \"go\") (call $f {arguments})))"
        ));

        let error = subject.call("go", &[]).expect_err("the import traps");

        assert!(
            format!("{error:#}").contains(&format!("the bundle called the import {import}")),
            "{error:#}"
        );
    }
}

/// `describe(text, thrower)` calls the thrower, then reads what it threw the way
/// the real shim does: the `message` of the stored value, as a string.
const DESCRIBE: &str = r#"(module
  (import "./wasm_activation_bg.js" "__wbg_call_1ea987555ea1988c"
    (func $call (param externref externref) (result externref)))
  (import "./wasm_activation_bg.js" "__wbg_message_20492c76c7eefad4"
    (func $message (param externref) (result externref)))
  (import "./wasm_activation_bg.js" "__wbg___wbindgen_string_get_7ce8eee7fd327545"
    (func $string_get (param i32 externref)))
  (memory (export "memory") 2)
  (table (export "__wbindgen_externrefs") 1100 externref)
  (global $thrown (mut i32) (i32.const 0))
  (global $heap (mut i32) (i32.const 4096))
  (func (export "__wbindgen_start"))
  (func (export "__externref_table_alloc") (result i32) (i32.const 3))
  (func (export "__externref_table_dealloc") (param i32))
  (func (export "__wbindgen_exn_store") (param i32) (global.set $thrown (local.get 0)))
  (func (export "__wbindgen_malloc") (param i32 i32) (result i32)
    (global.get $heap)
    (global.set $heap (i32.add (global.get $heap) (i32.const 256))))
  (func (export "__wbindgen_free") (param i32 i32 i32))
  (func (export "describe") (param i32 i32 externref) (result i32 i32)
    (drop (call $call (local.get 2) (ref.null extern)))
    (call $string_get (i32.const 1024)
      (call $message (table.get 0 (global.get $thrown))))
    (i32.load (i32.const 1024))
    (i32.load (i32.const 1028))))"#;

#[test]
fn a_thrown_value_is_stored_where_the_bundle_reads_it() {
    let table = [
        (JsValue::Error("boom".into()), "boom"),
        (JsValue::Object, ""),
        // Reading `message` throws too, so there is no text to read.
        (JsValue::ObjectWithThrowingMessage, ""),
    ];
    for (thrown, expected) in table {
        let callback: Callback = Arc::new(move |_| Err(thrown.clone()));

        let text = bundle(DESCRIBE)
            .call_text("describe", "x", &[JsValue::Function(callback)])
            .expect("the throw is caught");

        assert_eq!(text, expected);
    }
}

#[test]
fn a_scalar_that_does_not_fit_its_declared_type_is_refused() {
    for (value, ty) in [
        (1.5, ValType::I32),
        (4_294_967_296.0, ValType::I32),
        (f64::MAX, ValType::F32),
    ] {
        assert!(coerce(value, &ty).is_err(), "{value} fitted {ty}");
    }
    let pointer = coerce(4_294_967_295.0, &ValType::I32).expect("a u32 pointer fits");
    assert_eq!(pointer.i32(), Some(-1));
    let wide = coerce(4_294_967_296.0, &ValType::F64).expect("a wasm64 pointer fits");
    assert_eq!(wide.f64(), Some(4_294_967_296.0));
}
