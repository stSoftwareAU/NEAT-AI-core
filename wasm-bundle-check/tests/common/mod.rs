//! Complete synthetic bundles: a WAT module and matching glue text, with
//! constant answers, for both address sizes.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tempfile::TempDir;
use wasm_bundle_check::Fixtures;
use wasm_bundle_check::surface::Arch;

/// The constant answers a synthetic bundle gives.
#[derive(Clone)]
pub struct Answers {
    pub prune_neuron: String,
    pub prune_synapse: String,
    pub compact: String,
    pub score: String,
    pub scorer_calls: usize,
    pub num_neurons: u32,
    pub activate: [f32; 2],
    pub activate_view: [f32; 2],
    pub trace: [f32; 3],
    pub loss: f64,
    pub squash: f32,
    pub derivative: f32,
}

impl Default for Answers {
    fn default() -> Self {
        Self {
            prune_neuron: r#"{"ok":true,"bias":0.5}"#.into(),
            prune_synapse: r#"{"ok":true,"weight":0.25}"#.into(),
            compact: r#"{"ok":true,"n":3,"provenance":{"mode":"safe","crateVersion":"9"}}"#.into(),
            score: r#"{"ok":true,"score":-1.5}"#.into(),
            scorer_calls: 1,
            num_neurons: 3,
            activate: [1.0, 2.0],
            activate_view: [3.0, 4.0],
            trace: [5.0, 6.0, 7.0],
            loss: 0.75,
            squash: 0.5,
            derivative: 0.125,
        }
    }
}

/// A synthetic package before it is written out.
pub struct Package {
    pub wat: String,
    pub glue: String,
}

pub const GLUE_MODULE: &str = "./wasm_activation_bg.js";

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

pub fn exports_list() -> Value {
    let text = std::fs::read_to_string(repo_root().join("scripts/wasm_bundle_exports.json"))
        .expect("the shared export list");
    serde_json::from_str(&text).expect("valid JSON")
}

pub fn names(list: &Value) -> Vec<String> {
    list.as_array()
        .expect("a list")
        .iter()
        .map(|v| v.as_str().expect("a name").to_owned())
        .collect()
}

fn escaped(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("\\{b:02x}")).collect()
}

/// The WAT of a bundle giving `answers`.
fn module(arch: Arch, answers: &Answers) -> String {
    let (p, address, memory64) = match arch {
        Arch::Wasm32 => ("i32", "i32", ""),
        Arch::Wasm64 => ("f64", "i64", "i64"),
    };
    let to_p = |v: &str| match arch {
        Arch::Wasm32 => v.to_owned(),
        Arch::Wasm64 => format!("(f64.convert_i32_u {v})"),
    };
    let from_p = |v: &str| match arch {
        Arch::Wasm32 => v.to_owned(),
        Arch::Wasm64 => format!("(i32.trunc_f64_u {v})"),
    };

    let mut data = String::new();
    let mut offset = 2048usize;
    let mut place = |bytes: &[u8]| {
        let at = offset;
        data.push_str(&format!(
            "(data ({address}.const {at}) \"{}\")\n",
            escaped(bytes)
        ));
        offset += bytes.len().next_multiple_of(8);
        at
    };
    let pair = |at: usize, len: usize| format!("({p}.const {at}) ({p}.const {len})");
    let mut text = |s: &str| pair(place(s.as_bytes()), s.len());
    let prune_neuron = text(&answers.prune_neuron);
    let prune_synapse = text(&answers.prune_synapse);
    let compact = text(&answers.compact);
    let score = text(&answers.score);
    let creature = r#"{"synapses":[]}"#;
    let creature = text(creature);
    let mut floats = |values: &[f32]| {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        pair(place(&bytes), values.len())
    };
    let activate = floats(&answers.activate);
    let activate_view = floats(&answers.activate_view);
    let trace = floats(&answers.trace);

    let score_call = format!(
        "(call $string_get ({p}.const 1024) \
           (call $call (local.get 2) (ref.null extern) {creature}))"
    )
    .repeat(answers.scorer_calls);
    let text_fn = |name: &str, answer: &str| {
        format!("(func (export \"{name}\") (param {p} {p}) (result {p} {p}) {answer})\n")
    };
    let array_fn = |name: &str, answer: &str| {
        format!("(func (export \"{name}\") (param {p} {p} {p} {p}) (result {p} {p}) {answer})\n")
    };
    let count_fn = |name: &str, n: u32| {
        format!("(func (export \"{name}\") (param {p}) (result {p}) ({p}.const {n}))\n")
    };

    let mut funcs = String::new();
    funcs.push_str(&text_fn("prune_neuron", &prune_neuron));
    funcs.push_str(&text_fn("prune_synapse", &prune_synapse));
    funcs.push_str(&text_fn("compact_creature", &compact));
    funcs.push_str(&format!(
        "(func (export \"score_verified_prune\") (param {p} {p} externref externref) \
         (result {p} {p}) {score_call} {score})\n"
    ));
    funcs.push_str(&format!(
        "(func (export \"compilednetwork_new\") (param {p} {p}) (result {p} i32 i32) \
         ({p}.const 7) (i32.const 0) (i32.const 0))\n"
    ));
    funcs.push_str(&count_fn(
        "compilednetwork_num_neurons",
        answers.num_neurons,
    ));
    funcs.push_str(&count_fn("compilednetwork_num_inputs", 2));
    funcs.push_str(&count_fn("compilednetwork_num_synapses", 1));
    funcs.push_str(&array_fn("compilednetwork_activate", &activate));
    funcs.push_str(&array_fn("compilednetwork_activate_view", &activate_view));
    funcs.push_str(&array_fn("compilednetwork_activate_and_trace", &trace));
    funcs.push_str(&format!(
        "(func (export \"mse_sum_batch_packed\") (param {p} {p} {p} {p} {p} i32) (result f64) \
         (f64.const {}))\n",
        answers.loss
    ));
    for (name, value) in [
        ("squash", answers.squash),
        ("derivative", answers.derivative),
    ] {
        funcs.push_str(&format!(
            "(func (export \"{name}\") (param i32 f32) (result f32) (f32.const {value}))\n"
        ));
    }

    let size = from_p("(local.get 0)");
    let answer = to_p("(global.get $heap)");
    funcs.push_str(&format!(
        "(func (export \"__wbindgen_malloc\") (param {p} {p}) (result {p}) \
           {answer} \
           (global.set $heap (i32.add (global.get $heap) \
             (i32.and (i32.add {size} (i32.const 15)) (i32.const -16)))))\n\
         (func (export \"__wbindgen_free\") (param {p} {p} {p}))\n\
         (func (export \"__wbindgen_start\") (call $init))\n"
    ));

    for name in names(&exports_list()["wasm"]) {
        if name != "memory" && !funcs.contains(&format!("(export \"{name}\")")) {
            funcs.push_str(&format!("(func (export \"{name}\"))\n"));
        }
    }

    format!(
        "(module\n\
         (import \"{GLUE_MODULE}\" \"__wbindgen_init_externref_table\" (func $init))\n\
         (import \"{GLUE_MODULE}\" \"__wbg_call_e35ef524529c760f\" \
           (func $call (param externref externref {p} {p}) (result externref)))\n\
         (import \"{GLUE_MODULE}\" \"__wbg___wbindgen_string_get_7ce8eee7fd327545\" \
           (func $string_get (param {p} externref)))\n\
         (memory (export \"memory\") {memory64} 4)\n\
         (table (export \"__wbindgen_externrefs\") 1100 externref)\n\
         (global $heap (mut i32) (i32.const 65536))\n\
         {data}{funcs})"
    )
}

/// The glue text for a bundle of this arch.
fn glue(arch: Arch) -> String {
    let mut out = String::from("/* export function commented_out() { wasm.nothing(); } */\n");
    for name in names(&exports_list()["glue"]) {
        if name.starts_with(char::is_uppercase) {
            out.push_str(&format!("export class {name} {{}}\n"));
        } else {
            out.push_str(&format!("export function {name}() {{}}\n"));
        }
    }
    let cut = match arch {
        Arch::Wasm32 => " >>> 0",
        Arch::Wasm64 => "",
    };
    out.push_str(&format!(
        "function passString(arg, malloc) {{\n    const ptr = malloc(arg.length, 1){cut};\n    \
         wasm.__wbindgen_free(ptr, arg.length, 1);\n    return ptr;\n}}\n\
         function __wbg_get_imports() {{\n    const import0 = {{\n        __proto__: null,\n        \
         __wbg___wbindgen_string_get_7ce8eee7fd327545: function(arg0, arg1) {{\n            \
         const s = \"a, b) wasm.not_code(\";\n        }},\n        \
         __wbg_call_e35ef524529c760f: function() {{ return handleError(function (arg0, arg1, arg2, arg3) {{\n            \
         return arg0.call(arg1, getStringFromWasm0(arg2, arg3));\n        }}, arguments); }},\n        \
         __wbindgen_init_externref_table: function() {{\n            \
         const table = wasm.__wbindgen_externrefs;\n        }},\n    }};\n    \
         return {{\n        __proto__: null,\n        \"{GLUE_MODULE}\": import0,\n    }};\n}}\n"
    ));
    out
}

pub fn package(arch: Arch, answers: &Answers) -> Package {
    Package {
        wat: module(arch, answers),
        glue: glue(arch),
    }
}

pub fn write(package: &Package) -> TempDir {
    let dir = TempDir::new().expect("a temp dir");
    let bytes = wat::parse_str(&package.wat).expect("valid WAT");
    std::fs::write(dir.path().join("wasm_activation_bg.wasm"), bytes).expect("write wasm");
    std::fs::write(dir.path().join("wasm_activation.js"), &package.glue).expect("write glue");
    dir
}

/// A repository holding small fixtures that the default answers satisfy.
pub fn fixtures() -> Fixtures {
    let root = TempDir::new().expect("a temp dir");
    let put = |path: &str, value: Value| {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("mkdir");
        std::fs::write(path, value.to_string()).expect("write fixture");
    };
    put("scripts/wasm_bundle_exports.json", exports_list());
    let golden = "neat-core/tests/golden";
    put(
        &format!("{golden}/prune_wasm_parity.json"),
        json!([
            {"name": "p1", "op": "neuron", "request": {"a": 1},
             "response": {"ok": true, "bias": 0.5}},
            {"name": "p2", "op": "synapse", "request": {"a": 2},
             "response": {"ok": true, "weight": 0.25}},
        ]),
    );
    for (file, name) in [
        ("compact_wasm_parity", "c1"),
        ("compact_unused_wasm_parity", "u1"),
    ] {
        put(
            &format!("{golden}/{file}.json"),
            json!([{"name": name, "request": {"x": 1}, "requestText": "{\"x\":1}",
                    "response": {"ok": true, "n": 3, "provenance": {"mode": "safe"}}}]),
        );
    }
    put(
        &format!("{golden}/score_verified_wasm_parity.json"),
        json!([{"name": "s1", "request": {"x": 1}, "requestText": "{\"x\":1}",
                "scorer": {"answer": "score", "deadline": "poll", "protect": [],
                           "expireAfterScores": null},
                "scorerCalls": 1, "response": {"ok": true, "score": -1.5}}]),
    );
    put(
        "tests/wasm_arch_parity_fixture.json",
        json!({
            "numInputs": 2, "numOutputs": 2,
            "neurons": [{"bias": 0.5, "squash": 0, "synapses": [{"from": 0, "weight": 1.5}]}],
            "records": [{"input": [1.0, 2.0], "targets": [0.0, 1.0]}],
            "lossEntryPoints": ["mse_sum_batch_packed"],
            "squashSweep": {"squashTypes": [0], "values": [1.0]},
        }),
    );
    Fixtures::load(root.path()).expect("the synthetic fixtures load")
}
