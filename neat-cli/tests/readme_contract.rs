//! Gate for the shared README-as-contract flag check (Issue #1001).

use neat_cli::readme_contract::{long_flags, section, undocumented_flags, unknown_flags};
use std::collections::BTreeSet;

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn long_flags_extracts_flags_and_ignores_prose_dashes() {
    let f = long_flags("use --seed 1 and --output-dir x -- not a—flag; `--scorer-arg=--gpu=off`");
    assert_eq!(f, set(&["--gpu", "--output-dir", "--scorer-arg", "--seed"]));
}

#[test]
fn long_flags_rejects_mid_word_and_upper_case_and_trims_trailing_dash() {
    assert_eq!(long_flags("a--b and --Upper"), set(&[]));
    assert_eq!(long_flags("see --foo- here"), set(&["--foo"]));
}

#[test]
fn section_stops_at_the_next_heading() {
    let doc = "# t\n\n## A\n\nbody a\n\n## B\n\nbody b\n";
    let a = section(doc, "## A").unwrap();
    assert!(a.contains("body a"));
    assert!(!a.contains("body b"));
}

#[test]
fn section_is_none_when_the_heading_is_absent() {
    assert_eq!(section("# t\n\n## A\n\nx\n", "## Z"), None);
}

#[test]
fn last_section_runs_to_the_end_of_the_document() {
    let doc = "# t\n\n## A\n\nbody a\n\n## B\n\nbody b\n";
    assert_eq!(section(doc, "## B"), Some("## B\n\nbody b\n"));
}

#[test]
fn undocumented_flags_lists_only_missing_non_self_flags() {
    let help = "--seed --out --help --version";
    assert_eq!(undocumented_flags("only --seed here", help), vec!["--out"]);
    assert!(undocumented_flags("--seed and --out", help).is_empty());
}

#[test]
fn unknown_flags_excuses_foreign_flags_only() {
    let readme = "--seed --bogus --release";
    assert_eq!(
        unknown_flags(readme, "--seed", &["--release"]),
        vec!["--bogus"]
    );
    assert!(unknown_flags(readme, "--seed", &["--release", "--bogus"]).is_empty());
}

#[cfg(unix)]
mod help_text {
    use super::*;
    use neat_cli::readme_contract::help_text;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn concatenates_top_level_and_subcommand_help_and_fails_loud() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "neat-cli-readme-contract-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("fake");
        let script = "#!/bin/sh\n\
            case \"$*\" in\n\
              '--help') echo 'top --alpha' ;;\n\
              'sub --help') echo 'sub --beta' ;;\n\
              *) exit 3 ;;\n\
            esac\n";
        {
            let mut f = std::fs::File::create(&bin).unwrap();
            f.write_all(script.as_bytes()).unwrap();
        }
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let text = help_text(&bin, &["sub"]).unwrap();
        let top = text.find("top --alpha").expect("top-level help present");
        let sub = text.find("sub --beta").expect("subcommand help present");
        assert!(top < sub);
        assert_eq!(long_flags(&text), set(&["--alpha", "--beta"]));

        let err = help_text(&bin, &["broken"]).unwrap_err();
        assert!(err.contains("broken"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
