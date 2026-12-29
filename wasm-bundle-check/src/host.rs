//! Loads a built bundle into wasmtime and stands in for its wasm-bindgen glue.
//!
//! wasm64 passes pointers and `usize` across the boundary as `f64`, wasm32 as
//! `i32`, so every scalar is coerced to the type the module itself declares.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use wasmtime::error::Context as _;
use wasmtime::{
    AsContextMut, Caller, Config, Engine, Extern, ExternRef, ExternType, Func, FuncType, Instance,
    Module, Ref, Result, RootScope, Store, Val, ValType, bail, format_err,
};

/// The module name wasm-bindgen's `--target web` glue imports under.
pub const GLUE_MODULE: &str = "./wasm_activation_bg.js";

/// A callback handed to the bundle: `Err` is a thrown value.
pub type Callback =
    Arc<dyn Fn(Option<&str>) -> std::result::Result<JsValue, JsValue> + Send + Sync>;

/// The JavaScript values the bundle can see.
#[derive(Clone)]
pub enum JsValue {
    /// `undefined`.
    Undefined,
    /// `null`.
    Null,
    /// A boolean.
    Bool(bool),
    /// A number.
    Number(f64),
    /// A string.
    Str(String),
    /// An `Error` with its message.
    Error(String),
    /// A plain object with no `message`.
    Object,
    /// An object whose `message` accessor itself throws.
    ObjectWithThrowingMessage,
    /// A function.
    Function(Callback),
}

impl fmt::Debug for JsValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsValue::Undefined => f.write_str("undefined"),
            JsValue::Null => f.write_str("null"),
            JsValue::Bool(b) => write!(f, "{b}"),
            JsValue::Number(n) => write!(f, "{n}"),
            JsValue::Str(s) => write!(f, "{s:?}"),
            JsValue::Error(m) => write!(f, "Error({m:?})"),
            JsValue::Object | JsValue::ObjectWithThrowingMessage => f.write_str("object"),
            JsValue::Function(_) => f.write_str("function"),
        }
    }
}

/// An argument to an export.
#[derive(Debug, Clone)]
pub enum Arg {
    /// A scalar, coerced to the parameter's declared type.
    Num(f64),
    /// An `externref`.
    Js(JsValue),
}

/// The engine every bundle is compiled with.
static ENGINE: LazyLock<std::result::Result<Engine, String>> = LazyLock::new(|| {
    let mut config = Config::new();
    config
        .wasm_memory64(true)
        .wasm_simd(true)
        .wasm_relaxed_simd(true)
        .wasm_reference_types(true)
        .wasm_multi_value(true);
    Engine::new(&config).map_err(|e| format!("{e:#}"))
});

/// Coerce a scalar to the declared type, refusing a value that does not fit.
pub fn coerce(value: f64, ty: &ValType) -> Result<Val> {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    let whole = value.fract() == 0.0;
    match ty {
        ValType::I32 if whole && value >= f64::from(i32::MIN) && value <= f64::from(u32::MAX) => {
            Ok(Val::I32(value as i64 as u32 as i32))
        }
        ValType::I64 if whole && value.abs() <= EXACT => Ok(Val::I64(value as i64)),
        ValType::F32 if !value.is_finite() || (value as f32).is_finite() => {
            Ok(Val::F32((value as f32).to_bits()))
        }
        ValType::F64 => Ok(Val::F64(value.to_bits())),
        _ => bail!("the value {value} does not fit a {ty}"),
    }
}

/// Read a scalar back. An `i32` is unsigned, as the glue's `>>> 0` reads it.
pub fn scalar(value: &Val) -> Result<f64> {
    Ok(match value {
        Val::I32(v) => f64::from(*v as u32),
        Val::I64(v) => *v as f64,
        Val::F32(bits) => f64::from(f32::from_bits(*bits)),
        Val::F64(bits) => f64::from_bits(*bits),
        other => bail!("expected a scalar, got {other:?}"),
    })
}

/// The instance, for imports the host itself calls: `__wbindgen_start` can be a
/// re-exported import, which has no calling instance.
type State = Option<Instance>;

/// An instantiated bundle.
pub struct Bundle {
    module: Module,
    store: Store<State>,
    instance: Instance,
}

impl Bundle {
    /// Load `wasm_activation_bg.wasm` from a `pkg/` directory.
    pub fn load(pkg_dir: &Path) -> Result<Self> {
        let path = pkg_dir.join("wasm_activation_bg.wasm");
        let bytes =
            std::fs::read(&path).map_err(|e| format_err!("cannot read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Compile and instantiate a module held in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let engine = ENGINE.as_ref().map_err(|e| format_err!("{e}"))?;
        let module = Module::new(engine, bytes).context("the module does not validate")?;
        Self::instantiate(module)
    }

    /// A second instance of the same compiled module, with its own memory.
    pub fn fresh(&self) -> Result<Self> {
        Self::instantiate(self.module.clone())
    }

    fn instantiate(module: Module) -> Result<Self> {
        let mut store = Store::new(module.engine(), None);
        let mut imports = Vec::new();
        for import in module.imports() {
            let name = format!("{}.{}", import.module(), import.name());
            let ExternType::Func(ty) = import.ty() else {
                bail!("the module imports {name}, which is not a function");
            };
            imports.push(host_import(&mut store, import.name().to_owned(), ty).into());
        }
        let instance =
            Instance::new(&mut store, &module, &imports).context("instantiation failed")?;
        *store.data_mut() = Some(instance);
        let mut bundle = Self {
            module,
            store,
            instance,
        };
        bundle.call("__wbindgen_start", &[])?;
        Ok(bundle)
    }

    /// The compiled module.
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Whether the module exports a function of this name.
    pub fn has_function(&self, name: &str) -> bool {
        matches!(self.module.get_export(name), Some(ExternType::Func(_)))
    }

    /// Call an export, coercing each argument to its declared type.
    pub fn call(&mut self, name: &str, args: &[Arg]) -> Result<Vec<Val>> {
        let mut scope = RootScope::new(&mut self.store);
        call_export(&mut scope, &self.instance, name, args)
    }

    /// Call an export whose results are all scalars.
    pub fn call_numbers(&mut self, name: &str, args: &[f64]) -> Result<Vec<f64>> {
        let args: Vec<Arg> = args.iter().map(|v| Arg::Num(*v)).collect();
        self.call(name, &args)?.iter().map(scalar).collect()
    }

    /// Allocate through the module's allocator and copy `bytes` in.
    pub fn alloc(&mut self, bytes: &[u8], align: usize) -> Result<f64> {
        let out = self.call_numbers("__wbindgen_malloc", &[bytes.len() as f64, align as f64])?;
        let ptr = first(&out, "__wbindgen_malloc")?;
        let memory = self.memory()?;
        memory
            .write(&mut self.store, ptr as usize, bytes)
            .map_err(|_| format_err!("__wbindgen_malloc answered {ptr}, which is out of bounds"))?;
        Ok(ptr)
    }

    /// Copy `len` bytes out of linear memory, then free them.
    pub fn take(&mut self, ptr: f64, len: usize, align: usize) -> Result<Vec<u8>> {
        let memory = self.memory()?;
        let data = memory.data(&self.store);
        let start = ptr as usize;
        let bytes = start
            .checked_add(len)
            .and_then(|end| data.get(start..end))
            .ok_or_else(|| format_err!("a result of {len} bytes at {ptr} is out of bounds"))?
            .to_vec();
        self.call_numbers("__wbindgen_free", &[ptr, len as f64, align as f64])?;
        Ok(bytes)
    }

    /// The exported linear memory.
    pub fn memory(&mut self) -> Result<wasmtime::Memory> {
        self.instance
            .get_memory(&mut self.store, "memory")
            .ok_or_else(|| format_err!("the module exports no memory"))
    }

    /// Grow the linear memory to `pages`, returning the page count reached.
    pub fn grow_to(&mut self, pages: u64) -> Result<u64> {
        let memory = self.memory()?;
        let current = memory.size(&self.store);
        if current < pages {
            memory.grow(&mut self.store, pages - current)?;
        }
        Ok(memory.size(&self.store))
    }

    /// Write one byte at `offset` and read it back.
    pub fn round_trip_byte(&mut self, offset: u64, value: u8) -> Result<u8> {
        let memory = self.memory()?;
        let offset = usize::try_from(offset)?;
        memory.write(&mut self.store, offset, &[value])?;
        let mut back = [0u8];
        memory.read(&self.store, offset, &mut back)?;
        Ok(back[0])
    }

    /// Run `export(text, …extra) -> String`.
    pub fn call_text(&mut self, export: &str, text: &str, extra: &[JsValue]) -> Result<String> {
        let ptr = self.alloc(text.as_bytes(), 1)?;
        let mut args = vec![Arg::Num(ptr), Arg::Num(text.len() as f64)];
        args.extend(extra.iter().cloned().map(Arg::Js));
        let out = self.call(export, &args)?;
        let [ptr, len] = out.as_slice() else {
            bail!("{export} answered {} values, not a string", out.len());
        };
        let bytes = self.take(scalar(ptr)?, scalar(len)? as usize, 1)?;
        String::from_utf8(bytes).map_err(|_| format_err!("{export} answered invalid UTF-8"))
    }

    /// Take a thrown value out of the externref table.
    pub fn take_thrown(&mut self, index: f64) -> Result<JsValue> {
        let mut scope = RootScope::new(&mut self.store);
        let table = self
            .instance
            .get_table(&mut scope, "__wbindgen_externrefs")
            .ok_or_else(|| format_err!("the module exports no __wbindgen_externrefs table"))?;
        let entry = table
            .get(&mut scope, index as u64)
            .ok_or_else(|| format_err!("externref index {index} is out of the table"))?;
        let value = match entry {
            Ref::Extern(Some(r)) => js_of(&mut scope, &r)?,
            _ => JsValue::Null,
        };
        call_export(
            &mut scope,
            &self.instance,
            "__externref_table_dealloc",
            &[Arg::Num(index)],
        )?;
        Ok(value)
    }
}

/// The first result of an export.
pub(crate) fn first(values: &[f64], name: &str) -> Result<f64> {
    values
        .first()
        .copied()
        .ok_or_else(|| format_err!("{name} answered nothing"))
}

fn js_of(store: impl AsContextMut, r: &wasmtime::Rooted<ExternRef>) -> Result<JsValue> {
    let context = store.as_context();
    r.data(&context)?
        .and_then(|d| d.downcast_ref::<JsValue>())
        .cloned()
        .ok_or_else(|| format_err!("an externref holds no host value"))
}

fn new_ref(store: impl AsContextMut, value: JsValue) -> Result<Val> {
    Ok(Val::ExternRef(Some(ExternRef::new(store, value)?)))
}

fn call_export<S: AsContextMut>(
    store: &mut S,
    instance: &Instance,
    name: &str,
    args: &[Arg],
) -> Result<Vec<Val>> {
    let func = instance
        .get_func(&mut *store, name)
        .ok_or_else(|| format_err!("the bundle exports no {name}()"))?;
    invoke(store, &func, name, args)
}

fn invoke<S: AsContextMut>(
    store: &mut S,
    func: &Func,
    name: &str,
    args: &[Arg],
) -> Result<Vec<Val>> {
    let ty = func.ty(&*store);
    if ty.params().len() != args.len() {
        bail!(
            "{name} takes {} parameters, the host passes {}",
            ty.params().len(),
            args.len()
        );
    }
    let mut params = Vec::with_capacity(args.len());
    for (arg, param) in args.iter().zip(ty.params()) {
        params.push(match arg {
            Arg::Num(v) => coerce(*v, &param).with_context(|| format!("calling {name}"))?,
            Arg::Js(v) => new_ref(&mut *store, v.clone())?,
        });
    }
    let mut results = vec![Val::I32(0); ty.results().len()];
    func.call(&mut *store, &params, &mut results)
        .with_context(|| format!("{name} failed"))?;
    Ok(results)
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

/// `__wbg___wbindgen_throw_4c88…` → `__wbg___wbindgen_throw`.
fn stem(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((stem, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            stem
        }
        _ => name,
    }
}

fn host_import(store: &mut Store<State>, name: String, ty: FuncType) -> Func {
    Func::new(store, ty.clone(), move |mut caller, params, results| {
        run_import(&mut caller, &name, &ty, params, results)
    })
}

fn lookup(caller: &mut Caller<'_, State>, name: &str) -> Option<Extern> {
    match *caller.data() {
        Some(instance) => instance.get_export(caller, name),
        None => caller.get_export(name),
    }
}

fn export_of(caller: &mut Caller<'_, State>, name: &str) -> Result<Func> {
    lookup(caller, name)
        .and_then(Extern::into_func)
        .ok_or_else(|| format_err!("the bundle exports no {name}()"))
}

fn memory_of(caller: &mut Caller<'_, State>) -> Result<wasmtime::Memory> {
    lookup(caller, "memory")
        .and_then(Extern::into_memory)
        .ok_or_else(|| format_err!("the module exports no memory"))
}

fn table_of(caller: &mut Caller<'_, State>) -> Result<wasmtime::Table> {
    lookup(caller, "__wbindgen_externrefs")
        .and_then(Extern::into_table)
        .ok_or_else(|| format_err!("the module exports no __wbindgen_externrefs table"))
}

fn arg(params: &[Val], i: usize) -> Result<&Val> {
    params
        .get(i)
        .ok_or_else(|| format_err!("an import was called without parameter {i}"))
}

fn js_arg(caller: &mut Caller<'_, State>, params: &[Val], i: usize) -> Result<JsValue> {
    match arg(params, i)? {
        Val::ExternRef(Some(r)) => js_of(caller, r),
        Val::ExternRef(None) => Ok(JsValue::Null),
        other => bail!("expected an externref, got {other:?}"),
    }
}

fn text_arg(caller: &mut Caller<'_, State>, params: &[Val], i: usize) -> Result<String> {
    let ptr = scalar(arg(params, i)?)? as usize;
    let len = scalar(arg(params, i + 1)?)? as usize;
    let memory = memory_of(caller)?;
    let bytes = ptr
        .checked_add(len)
        .and_then(|end| memory.data(&*caller).get(ptr..end))
        .ok_or_else(|| format_err!("an import was handed a string out of bounds"))?;
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

fn write(caller: &mut Caller<'_, State>, offset: f64, bytes: &[u8]) -> Result<()> {
    let memory = memory_of(caller)?;
    memory
        .write(caller, offset as usize, bytes)
        .map_err(|_| format_err!("an import was asked to write out of bounds"))
}

/// Put a thrown value where the module looks for it, as `handleError` does.
fn store_thrown(caller: &mut Caller<'_, State>, thrown: JsValue) -> Result<()> {
    let alloc = export_of(caller, "__externref_table_alloc")?;
    let out = invoke(caller, &alloc, "__externref_table_alloc", &[])?;
    let index = scalar(arg(&out, 0)?)?;
    let table = table_of(caller)?;
    let value = ExternRef::new(&mut *caller, thrown)?;
    table.set(&mut *caller, index as u64, Ref::Extern(Some(value)))?;
    let exn = export_of(caller, "__wbindgen_exn_store")?;
    invoke(caller, &exn, "__wbindgen_exn_store", &[Arg::Num(index)])?;
    Ok(())
}

/// Answer a catching import: the value, or `undefined` with the throw stored.
fn answer_or_throw(
    caller: &mut Caller<'_, State>,
    results: &mut [Val],
    outcome: std::result::Result<JsValue, JsValue>,
) -> Result<()> {
    let value = match outcome {
        Ok(value) => value,
        Err(thrown) => {
            store_thrown(caller, thrown)?;
            JsValue::Undefined
        }
    };
    set(results, new_ref(caller, value)?)
}

fn set(results: &mut [Val], value: Val) -> Result<()> {
    *results
        .first_mut()
        .ok_or_else(|| format_err!("an import declares no result"))? = value;
    Ok(())
}

fn set_number(ty: &FuncType, results: &mut [Val], value: f64) -> Result<()> {
    let result = ty
        .results()
        .next()
        .ok_or_else(|| format_err!("an import declares no result"))?;
    set(results, coerce(value, &result)?)
}

fn run_import(
    caller: &mut Caller<'_, State>,
    name: &str,
    ty: &FuncType,
    params: &[Val],
    results: &mut [Val],
) -> Result<()> {
    let arity = ty.params().len();
    match stem(name) {
        "__wbg_Error" => {
            let message = text_arg(caller, params, 0)?;
            set(results, new_ref(caller, JsValue::Error(message))?)
        }
        "__wbg___wbindgen_throw" => bail!("the bundle threw: {}", text_arg(caller, params, 0)?),
        "__wbg___wbindgen_boolean_get" => {
            let answer = match js_arg(caller, params, 0)? {
                JsValue::Bool(b) => f64::from(u8::from(b)),
                _ => f64::from(0x00FF_FFFF_u32),
            };
            set_number(ty, results, answer)
        }
        "__wbg___wbindgen_is_object" => {
            let is = matches!(
                js_arg(caller, params, 0)?,
                JsValue::Error(_) | JsValue::Object | JsValue::ObjectWithThrowingMessage
            );
            set_number(ty, results, f64::from(u8::from(is)))
        }
        "__wbg___wbindgen_number_get" => {
            let out = scalar(arg(params, 0)?)?;
            let number = match js_arg(caller, params, 1)? {
                JsValue::Number(n) => Some(n),
                _ => None,
            };
            write(caller, out + 8.0, &number.unwrap_or(0.0).to_le_bytes())?;
            write(caller, out, &i32::from(number.is_some()).to_le_bytes())
        }
        "__wbg___wbindgen_string_get" => {
            let out = scalar(arg(params, 0)?)?;
            let (mut ptr, mut len) = (0.0, 0.0);
            if let JsValue::Str(text) = js_arg(caller, params, 1)? {
                let malloc = export_of(caller, "__wbindgen_malloc")?;
                let answer = invoke(
                    caller,
                    &malloc,
                    "__wbindgen_malloc",
                    &[Arg::Num(text.len() as f64), Arg::Num(1.0)],
                )?;
                ptr = scalar(arg(&answer, 0)?)?;
                len = text.len() as f64;
                write(caller, ptr, text.as_bytes())?;
            }
            // wasm64 glue writes two f64s, wasm32 glue two i32s.
            if memory_of(caller)?.ty(&*caller).is_64() {
                write(caller, out + 8.0, &len.to_le_bytes())?;
                write(caller, out, &ptr.to_le_bytes())
            } else {
                write(caller, out + 4.0, &(len as u32).to_le_bytes())?;
                write(caller, out, &(ptr as u32).to_le_bytes())
            }
        }
        "__wbg_call" if arity == 2 || arity == 4 => {
            let function = js_arg(caller, params, 0)?;
            let text = match arity {
                4 => Some(text_arg(caller, params, 2)?),
                _ => None,
            };
            let outcome = match function {
                JsValue::Function(f) => f(text.as_deref()),
                _ => Err(JsValue::Error("not a function".to_owned())),
            };
            answer_or_throw(caller, results, outcome)
        }
        "__wbg_message" => {
            let outcome = match js_arg(caller, params, 0)? {
                JsValue::Error(message) => Ok(JsValue::Str(message)),
                JsValue::ObjectWithThrowingMessage => {
                    Err(JsValue::Error("message accessor refused".to_owned()))
                }
                _ => Ok(JsValue::Undefined),
            };
            answer_or_throw(caller, results, outcome)
        }
        // The one generic cast the glue has: `Ref(String) -> Externref`.
        "__wbindgen_generic" if arity == 2 && ty.results().any(|r| r.is_externref()) => {
            let text = text_arg(caller, params, 0)?;
            set(results, new_ref(caller, JsValue::Str(text))?)
        }
        "__wbindgen_init_externref_table" => {
            let table = table_of(caller)?;
            // The exact slots the glue fills.
            for (slot, value) in [
                (0, JsValue::Undefined),
                (1024, JsValue::Undefined),
                (1025, JsValue::Null),
                (1026, JsValue::Bool(true)),
                (1027, JsValue::Bool(false)),
            ] {
                let value = ExternRef::new(&mut *caller, value)?;
                table.set(&mut *caller, slot, Ref::Extern(Some(value)))?;
            }
            Ok(())
        }
        _ => bail!("the bundle called the import {name}, which this host does not implement"),
    }
}
