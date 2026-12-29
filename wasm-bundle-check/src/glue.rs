//! The glue's own check: the JavaScript is not run, so it is read.

use std::collections::{HashMap, HashSet};

use wasmtime::{ExternType, Module};

use crate::surface::Arch;

/// The source twice, byte for byte aligned: comments blanked, and comments and
/// string contents blanked.
struct Source {
    text: Vec<u8>,
    code: Vec<u8>,
    /// For each opening bracket in `code`, the offset of its partner.
    close: HashMap<usize, usize>,
    /// Where the reader first lost its place, and why.
    lost: Option<(usize, &'static str)>,
}

fn blank(out: &mut [u8], range: std::ops::Range<usize>) {
    for b in &mut out[range] {
        if *b != b'\n' {
            *b = b' ';
        }
    }
}

impl Source {
    fn new(source: &str) -> Self {
        let bytes = source.as_bytes();
        let mut text = bytes.to_vec();
        let mut code = bytes.to_vec();
        let mut lost = None;
        let mut i = 0;
        while i < bytes.len() {
            match (bytes[i], bytes.get(i + 1)) {
                (b'/', Some(b'*')) => {
                    let Some(p) = source[i + 2..].find("*/") else {
                        lost = Some((i, "a comment is never closed"));
                        break;
                    };
                    let end = i + p + 4;
                    blank(&mut text, i..end);
                    blank(&mut code, i..end);
                    i = end;
                }
                (b'/', Some(b'/')) => {
                    let end = source[i..].find('\n').map_or(bytes.len(), |p| i + p);
                    blank(&mut text, i..end);
                    blank(&mut code, i..end);
                    i = end;
                }
                (quote @ (b'"' | b'\'' | b'`'), _) => {
                    let mut end = i + 1;
                    while end < bytes.len() && bytes[end] != quote {
                        if bytes[end] == b'\n' && quote != b'`' {
                            break;
                        }
                        end += if bytes[end] == b'\\' { 2 } else { 1 };
                    }
                    if bytes.get(end) != Some(&quote) {
                        let why = if end < bytes.len() {
                            "a string does not end on its line"
                        } else {
                            "a string is never closed"
                        };
                        lost = Some((i, why));
                        break;
                    }
                    let body = &source[i + 1..end];
                    // Blanking would hide a call from every check below. Nested
                    // templates pair wrongly here, so any mention is refused.
                    if quote == b'`' && body.contains("wasm.") {
                        lost = Some((i, "a template names the module"));
                        break;
                    }
                    blank(&mut code, i + 1..end);
                    i = end + 1;
                }
                _ => i += 1,
            }
        }
        let mut close = HashMap::new();
        let mut open = Vec::new();
        let mut stray = None;
        for (at, b) in code.iter().enumerate() {
            let partner = match b {
                b'(' | b'[' | b'{' => {
                    open.push(at);
                    continue;
                }
                b')' => b'(',
                b']' => b'[',
                b'}' => b'{',
                _ => continue,
            };
            match open.pop() {
                Some(from) if code[from] == partner => {
                    close.insert(from, at);
                }
                _ => {
                    stray = Some(at);
                    break;
                }
            }
        }
        // A string or comment that lost the reader explains any stray bracket.
        let stray = stray.or_else(|| open.first().copied());
        let lost = lost.or_else(|| stray.map(|at| (at, "a bracket has no partner")));
        Self {
            text,
            code,
            close,
            lost,
        }
    }

    /// The line, counted from 1, that offset `at` is on.
    fn line(&self, at: usize) -> usize {
        self.code[..at].iter().filter(|b| **b == b'\n').count() + 1
    }

    fn skip_space(&self, mut at: usize) -> usize {
        while self.code.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        at
    }

    fn ident(&self, at: usize) -> &str {
        let len = self.code[at.min(self.code.len())..]
            .iter()
            .take_while(|b| is_ident(**b))
            .count();
        std::str::from_utf8(&self.code[at..at + len]).unwrap_or("")
    }

    /// Offsets where `word` starts an identifier in code.
    fn words<'a>(&'a self, word: &'a str) -> impl Iterator<Item = usize> + 'a {
        let mut from = 0;
        std::iter::from_fn(move || {
            while let Some(p) = find(&self.code, word.as_bytes(), from) {
                from = p + 1;
                if p == 0 || !is_ident(self.code[p - 1]) {
                    return Some(p);
                }
            }
            None
        })
    }

    /// The top-level comma-separated parts between a bracket and its partner.
    fn parts(&self, open: usize) -> Option<Vec<std::ops::Range<usize>>> {
        let end = *self.close.get(&open)?;
        let mut parts = Vec::new();
        let mut start = open + 1;
        let mut at = open + 1;
        while at < end {
            match self.code[at] {
                b'(' | b'[' | b'{' => at = *self.close.get(&at)?,
                b',' => {
                    parts.push(start..at);
                    start = at + 1;
                }
                _ => {}
            }
            at += 1;
        }
        parts.push(start..end);
        // A trailing comma, or nothing at all, is not a part.
        parts.retain(|r| {
            self.code[r.clone()]
                .iter()
                .any(|b| !b.is_ascii_whitespace())
        });
        Some(parts)
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let first = *needle.first()?;
    let mut at = from;
    while at + needle.len() <= haystack.len() {
        at += haystack[at..].iter().position(|b| *b == first)?;
        if haystack[at..].starts_with(needle) {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// Names bound by `export function` and `export class`.
fn export_names(source: &Source) -> HashSet<String> {
    let mut names = HashSet::new();
    for at in source.words("export") {
        let mut at = source.skip_space(at + "export".len());
        if source.ident(at) == "async" {
            at = source.skip_space(at + "async".len());
        }
        let keyword = source.ident(at);
        if keyword == "function" || keyword == "class" {
            let at = source.skip_space(at + keyword.len());
            names.insert(source.ident(at).to_owned());
        }
    }
    names
}

/// The parameter count of the function an import entry defines.
fn entry_parameters(source: &Source, value: std::ops::Range<usize>) -> Option<usize> {
    let at = source.skip_space(value.start);
    if source.ident(at) != "function" {
        return None;
    }
    let open = find(&source.code[..value.end], b"(", at)?;
    let outer = source.parts(open)?.len();
    let body = find(&source.code[..value.end], b"{", *source.close.get(&open)?)?;
    let mut at = source.skip_space(body + 1);
    if source.ident(at) == "return" {
        at = source.skip_space(at + "return".len());
    }
    if source.ident(at) != "handleError" {
        return Some(outer);
    }
    let inner = find(&source.code[..value.end], b"function", at)?;
    let open = find(&source.code[..value.end], b"(", inner)?;
    Some(source.parts(open)?.len())
}

/// The entries `__wbg_get_imports` defines under `module`: name to arity.
fn import_entries(source: &Source, module: &str) -> Option<HashMap<String, Option<usize>>> {
    let start = find(&source.code, b"function __wbg_get_imports", 0)?;
    let body = find(&source.code, b"{", start)?;
    let end = *source.close.get(&body)?;
    // `"<module>": <object name>`
    let mut at = body;
    let object = loop {
        at = find(&source.text[..end], module.as_bytes(), at)?;
        let colon = source.skip_space(at + module.len() + 1);
        if source.code.get(colon) == Some(&b':') {
            break source.ident(source.skip_space(colon + 1)).to_owned();
        }
        at += 1;
    };
    let declaration = format!("const {object} =");
    let at = find(&source.code[..end], declaration.as_bytes(), body)?;
    let open = source.skip_space(at + declaration.len());
    if source.code.get(open) != Some(&b'{') {
        return None;
    }
    let mut entries = HashMap::new();
    for part in source.parts(open)? {
        let start = source.skip_space(part.start);
        let name = source.ident(start);
        let colon = source.skip_space(start + name.len());
        if name != "__proto__" && source.code.get(colon) == Some(&b':') {
            let arity = entry_parameters(source, colon + 1..part.end);
            entries.insert(name.to_owned(), arity);
        }
    }
    Some(entries)
}

/// Check the glue against the module it ships with. Every failure names a symbol.
pub fn check(glue: &str, module: &Module, arch: Arch, required: &[String]) -> Vec<String> {
    let source = Source::new(glue);
    if let Some((at, why)) = source.lost {
        // Anything read past this point could be blanked, so nothing is passed.
        return vec![format!(
            "line {}: cannot read the glue: {why}",
            source.line(at)
        )];
    }
    let mut failures = Vec::new();

    let bound = export_names(&source);
    for name in required.iter().filter(|n| !bound.contains(*n)) {
        failures.push(format!("generated glue is missing the binding {name}"));
    }

    let mut parsed: HashMap<String, Option<HashMap<String, Option<usize>>>> = HashMap::new();
    for import in module.imports() {
        let name = import.name();
        let ExternType::Func(ty) = import.ty() else {
            failures.push(format!("import {name} is not a function"));
            continue;
        };
        let entries = parsed
            .entry(import.module().to_owned())
            .or_insert_with(|| import_entries(&source, import.module()));
        match entries.as_ref().map(|e| e.get(name)) {
            None => failures.push(format!(
                "cannot read __wbg_get_imports for {}, so import {name} is unchecked",
                import.module()
            )),
            Some(None) => failures.push(format!("the glue defines no import {name}")),
            Some(Some(None)) => failures.push(format!("cannot read the definition of {name}")),
            Some(Some(Some(arity))) if *arity != ty.params().len() => failures.push(format!(
                "import {name}: the glue takes {arity} parameters, the module passes {}",
                ty.params().len()
            )),
            Some(Some(Some(_))) => {}
        }
    }

    let mut references = 0;
    for at in source.words("wasm.") {
        if at > 0 && source.code[at - 1] == b'.' {
            continue;
        }
        let name = source.ident(at + "wasm.".len());
        if name.is_empty() {
            continue;
        }
        references += 1;
        let Some(export) = module.get_export(name) else {
            failures.push(format!(
                "the glue uses wasm.{name}, which the module does not export"
            ));
            continue;
        };
        let open = source.skip_space(at + "wasm.".len() + name.len());
        if source.code.get(open) != Some(&b'(') {
            continue;
        }
        match (export, source.parts(open)) {
            (ExternType::Func(ty), Some(args)) if args.len() != ty.params().len() => {
                failures.push(format!(
                    "the glue calls wasm.{name} with {} arguments, the export takes {}",
                    args.len(),
                    ty.params().len()
                ));
            }
            (ExternType::Func(_), Some(_)) => {}
            _ => failures.push(format!("cannot check the call to wasm.{name}")),
        }
    }
    if references == 0 {
        failures.push("the glue refers to no wasm.<export> at all".to_owned());
    }

    if arch == Arch::Wasm64 {
        truncated_pointers(&source, &mut failures);
    }
    failures
}

/// A `>>> 0` on an allocation cuts a 64-bit pointer: it is the wasm32 glue.
fn truncated_pointers(source: &Source, failures: &mut Vec<String>) {
    let code = &source.code;
    let before = failures.len();
    for (&open, &close) in &source.close {
        if code[open] != b'(' {
            continue;
        }
        let start = code[..open]
            .iter()
            .rposition(|b| !is_ident(*b))
            .map_or(0, |p| p + 1);
        let name = source.ident(start);
        if !(name.ends_with("malloc") || name.ends_with("realloc")) {
            continue;
        }
        let after = source.skip_space(close + 1);
        if code[after..].starts_with(b">>> 0") {
            let line = source.line(open);
            failures.push(format!(
                "line {line}: {name}(…) >>> 0 truncates a 64-bit pointer"
            ));
        }
    }
    failures[before..].sort();
}
