//! Issues #676, #677, #720 - the unmaintained crates that `criterion` brings in
//! stay on their one dev-only path. SECURITY.md, "Orphaned transitive crates",
//! says what each is and why it can't be dropped.
//!
//! `cargo deny` refuses a second path while `deny.toml` pins the chain. These
//! tests fail when that policy goes, when `Cargo.lock` grows a new path, or when
//! criterion stops being a dev-dependency. They also fail when a crate leaves
//! the graph: delete its row here and its `deny.toml` entry then.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// Each contained crate, and the only crate that may depend on it.
const CHAIN: [(&str, &str); 4] = [
    ("winapi", "page_size"),
    ("page_size", "criterion"),
    ("tinytemplate", "criterion"),
    ("alloca", "criterion"),
];

/// The text of each double-quoted string in `text`.
fn quoted(text: &str) -> impl Iterator<Item = &str> {
    text.split('"').skip(1).step_by(2)
}

/// Names of the packages in a `Cargo.lock` that depend on `krate`.
fn dependents<'a>(lock: &'a str, krate: &str) -> BTreeSet<&'a str> {
    lock.split("[[package]]")
        .skip(1)
        .filter_map(|package| {
            let name = package.split_once("name = ").map(|(_, rest)| rest)?;
            let (_, dependencies) = package.split_once("\ndependencies = [")?;
            // An entry is "name", "name version" or "name version (source)".
            quoted(dependencies)
                .any(|entry| entry.split(' ').next() == Some(krate))
                .then(|| quoted(name).next())?
        })
        .collect()
}

/// The `wrappers` that `[bans] deny` allows for `krate`, or `None` when it is
/// not banned at all.
fn wrappers<'a>(deny: &'a str, krate: &str) -> Option<Vec<&'a str>> {
    let bans = deny.split_once("\n[bans]\n")?.1;
    let bans = bans.split("\n[").next()?;
    let entries = bans.split_once("\ndeny = [")?.1.split("\n]").next()?;
    let entry = entries
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with('{') && quoted(line).next() == Some(krate))?;
    Some(match entry.split_once("wrappers") {
        Some((_, list)) => quoted(list).collect(),
        None => Vec::new(),
    })
}

/// The manifest tables that declare `krate`, as `name = …` or `[….name]`.
fn tables_declaring<'a>(manifest: &'a str, krate: &str) -> Vec<&'a str> {
    let mut table = "";
    let mut found = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if let Some(header) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            table = header;
            if let Some((parent, name)) = header.rsplit_once('.')
                && name == krate
            {
                found.push(parent);
            }
        } else if let Some((key, _)) = line.split_once('=')
            && key.split('.').next().unwrap_or(key).trim() == krate
        {
            found.push(table);
        }
    }
    found
}

/// Everything wrong with the containment, empty when it holds.
fn problems(lock: &str, deny: &str, manifest: &str) -> Vec<String> {
    let mut problems = Vec::new();
    for (krate, wrapper) in CHAIN {
        let found = dependents(lock, krate);
        if found != BTreeSet::from([wrapper]) {
            problems.push(format!("Cargo.lock reaches {krate} through {found:?}"));
        }
        let allowed = wrappers(deny, krate);
        if allowed != Some(vec![wrapper]) {
            problems.push(format!("deny.toml bans {krate} except through {allowed:?}"));
        }
    }
    let tables = tables_declaring(manifest, "criterion");
    if tables != ["dev-dependencies"] {
        problems.push(format!("criterion is declared in {tables:?}"));
    }
    problems
}

/// The committed `Cargo.lock`, `deny.toml` and `neat-core/Cargo.toml`.
fn committed() -> [String; 3] {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    ["Cargo.lock", "deny.toml", "neat-core/Cargo.toml"].map(|name| {
        fs::read_to_string(root.join(name))
            .unwrap_or_else(|err| panic!("cannot read {name}: {err}"))
    })
}

/// `text` with `from` replaced once. Panics when `from` is not there, so a
/// fixture can't pass because it changed nothing.
fn edit(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from:?} is not in the committed file");
    text.replacen(from, to, 1)
}

#[test]
fn the_unmaintained_crates_stay_on_their_one_dev_only_path() {
    let [lock, deny, manifest] = committed();
    assert_eq!(problems(&lock, &deny, &manifest), Vec::<String>::new());
}

#[test]
fn a_second_path_into_a_contained_crate_is_reported() {
    let [lock, deny, manifest] = committed();
    for (krate, wrapper) in CHAIN {
        for entry in [
            krate.to_owned(),
            format!("{krate} 1.0.0"),
            format!("{krate} 1.0.0 (registry+https://example.invalid)"),
        ] {
            let lock = format!(
                "{lock}\n[[package]]\nname = \"another\"\nversion = \"1.0.0\"\ndependencies = [\n \"{entry}\",\n]\n"
            );
            let found = BTreeSet::from(["another", wrapper]);
            assert_eq!(
                problems(&lock, &deny, &manifest),
                [format!("Cargo.lock reaches {krate} through {found:?}")]
            );
        }
    }
}

#[test]
fn a_contained_crate_that_left_the_graph_is_reported() {
    let [_, deny, manifest] = committed();
    assert_eq!(problems("", &deny, &manifest).len(), CHAIN.len());
}

#[test]
fn a_dropped_or_loosened_ban_is_reported() {
    let [lock, deny, manifest] = committed();
    for (krate, wrapper) in CHAIN {
        let ban = format!("{{ crate = \"{krate}\", wrappers = [\"{wrapper}\"] }},");
        for (weaker, allowed) in [
            (String::new(), "None".to_owned()),
            (format!("# {ban}"), "None".to_owned()),
            (format!("{{ crate = \"{krate}\" }},"), "Some([])".to_owned()),
            (
                format!("{{ crate = \"{krate}\", wrappers = [\"{wrapper}\", \"another\"] }},"),
                format!("Some([\"{wrapper}\", \"another\"])"),
            ),
        ] {
            assert_eq!(
                problems(&lock, &edit(&deny, &ban, &weaker), &manifest),
                [format!("deny.toml bans {krate} except through {allowed}")]
            );
        }
    }
}

#[test]
fn criterion_outside_the_dev_dependencies_is_reported() {
    let [lock, deny, manifest] = committed();
    let shipped = "[target.'cfg(not(target_family = \"wasm\"))'.dependencies]\n";
    for manifest in [
        edit(
            &manifest,
            shipped,
            &format!("{shipped}criterion = \"0.8\"\n"),
        ),
        edit(
            &manifest,
            shipped,
            &format!("{shipped}criterion.version = \"0.8\"\n"),
        ),
        format!("{manifest}\n[build-dependencies.criterion]\nversion = \"0.8\"\n"),
        edit(&manifest, "\ncriterion = ", "\n# criterion = "),
    ] {
        let found = problems(&lock, &deny, &manifest);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].starts_with("criterion is declared in "),
            "{found:?}"
        );
    }
}
