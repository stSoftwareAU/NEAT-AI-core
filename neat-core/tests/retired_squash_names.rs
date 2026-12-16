//! Core no longer recognises the squash names `HYPOT` and `HYPOTv2`
//! (Issue #830), nor `MEAN` (Issue #977).
//!
//! Each entry point that reads a squash name is asked about a creature naming
//! a retired squash, beside a control naming a live one, so a refusal cannot
//! come from a broken fixture. The compaction passes are graded differentially:
//! a retired name must be treated exactly like a made-up one.

#[path = "common/retired_squash.rs"]
mod retired_squash;

use neat_core::{
    CleanupError, CreatureError, CreatureExport, NeuronExport, PruneError, SquashType,
    SynapseExport, SynapseKey, SynapseType, UnitySlot, cleanup_creature, compile_creature,
    parse_squash_name, prune_neuron, prune_synapse, prune_zero_weight_synapses, remove_neuron,
    simplify_large_weights,
};
use retired_squash::{RETIRED_RECORDS, RETIRED_SQUASH_NAMES, is_retired, names_retired_squash};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const NOT_A_SQUASH: &str = "NOT_A_SQUASH";

fn neuron(kind: &str, uuid: &str, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

fn edge(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// `h-1` feeds `output-0`, whose squash is `squash`; inputs also feed the output.
fn pruneable(squash: &str) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "h-1", "IDENTITY", 0.1),
            neuron("output", "output-0", squash, 0.25),
        ],
        vec![
            edge("input-0", "h-1", 1.0),
            edge("input-0", "output-0", 0.5),
            edge("input-1", "output-0", 1.0),
            edge("h-1", "output-0", 0.2),
        ],
    )
}

/// `CreatureError` has no `PartialEq`, so the variant and its payload are
/// matched: this is `Err(UnknownSquash(name))` and nothing else.
fn is_unknown(error: &CreatureError, name: &str) -> bool {
    matches!(error, CreatureError::UnknownSquash(n) if n == name)
}

/// Does the error name the squash at the one nesting a prune reports it at,
/// `PruneError::Cleanup(CleanupError::Creature(..))`?
fn prune_error_names(error: &PruneError, name: &str) -> bool {
    matches!(
        error,
        PruneError::Cleanup(CleanupError::Creature(e)) if is_unknown(e, name)
    )
}

#[test]
fn retired_names_no_longer_parse() {
    for name in RETIRED_SQUASH_NAMES {
        let error = parse_squash_name(name)
            .err()
            .unwrap_or_else(|| panic!("{name} still parses"));
        assert!(is_unknown(&error, name), "{name}: {error}");
    }
}

#[test]
fn live_names_still_parse() {
    // Each live name maps to its own variant, not merely to some `Ok`: a
    // retirement that shifted or collapsed arms would land on the wrong one.
    for (name, expected) in [
        ("IF", SquashType::If),
        ("ABSOLUTE", SquashType::Absolute),
        ("MINIMUM", SquashType::Minimum),
        ("MAXIMUM", SquashType::Maximum),
    ] {
        match parse_squash_name(name) {
            Ok(got) => assert_eq!(got, expected, "{name}"),
            Err(e) => panic!("{name}: {e}"),
        }
    }
}

#[test]
fn compile_creature_refuses_a_retired_squash() {
    for name in RETIRED_SQUASH_NAMES {
        let error = compile_creature(&pruneable(name))
            .err()
            .unwrap_or_else(|| panic!("output {name}: compiled"));
        assert!(is_unknown(&error, name), "output {name}: {error}");
        let mut hidden = pruneable("ABSOLUTE");
        hidden.neurons[0].squash = Some(name.to_string());
        let error = compile_creature(&hidden)
            .err()
            .unwrap_or_else(|| panic!("hidden {name}: compiled"));
        assert!(is_unknown(&error, name), "hidden {name}: {error}");
    }
    assert!(compile_creature(&pruneable("ABSOLUTE")).is_ok());
}

#[test]
fn prune_neuron_refuses_a_retired_squash() {
    for name in RETIRED_SQUASH_NAMES {
        let error = prune_neuron(&pruneable(name), "h-1", None)
            .err()
            .unwrap_or_else(|| panic!("{name}: the prune was accepted"));
        assert!(prune_error_names(&error, name), "{name}: {error}");
    }
    for control in ["ABSOLUTE", "MINIMUM"] {
        assert!(
            prune_neuron(&pruneable(control), "h-1", None).is_ok(),
            "{control}"
        );
    }
}

#[test]
fn prune_synapse_refuses_a_retired_squash() {
    let key = SynapseKey {
        from_uuid: "h-1".to_string(),
        to_uuid: "output-0".to_string(),
        role: SynapseType::Standard,
    };
    for name in RETIRED_SQUASH_NAMES {
        let error = prune_synapse(&pruneable(name), &key, None)
            .err()
            .unwrap_or_else(|| panic!("{name}: the prune was accepted"));
        assert!(prune_error_names(&error, name), "{name}: {error}");
    }
    for control in ["ABSOLUTE", "MINIMUM"] {
        assert!(
            prune_synapse(&pruneable(control), &key, None).is_ok(),
            "{control}"
        );
    }
}

#[test]
fn cleanup_creature_refuses_a_retired_squash() {
    for name in RETIRED_SQUASH_NAMES {
        let error = cleanup_creature(&pruneable(name))
            .err()
            .unwrap_or_else(|| panic!("{name}: the cleanup was accepted"));
        assert!(
            matches!(&error, CleanupError::Creature(e) if is_unknown(e, name)),
            "{name}: {error}"
        );
    }
    for control in ["ABSOLUTE", "MINIMUM"] {
        assert!(cleanup_creature(&pruneable(control)).is_ok(), "{control}");
    }
}

// --- differential: a retired name is treated as an unknown one ---------------

/// `hidden-0` has a huge inbound weight and a tiny outbound one, so a squash
/// the pass trusts as scale-homogeneous gets rescaled.
fn imbalanced(squash: &str) -> CreatureExport {
    creature(
        vec![
            neuron("hidden", "hidden-0", squash, 0.0),
            neuron("output", "output-0", "IDENTITY", 0.0),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0e6),
            edge("hidden-0", "output-0", 1.0e-6),
            edge("input-1", "output-0", 1.0),
        ],
    )
}

/// The creature with the one neuron's squash set back to `NOT_A_SQUASH`.
fn renamed(mut c: CreatureExport, uuid: &str) -> CreatureExport {
    for n in &mut c.neurons {
        if n.uuid == uuid {
            n.squash = Some(NOT_A_SQUASH.to_string());
        }
    }
    c
}

#[test]
fn simplify_large_weights_treats_a_retired_squash_as_unknown() {
    let expected = simplify_large_weights(&imbalanced(NOT_A_SQUASH), None);
    let known = simplify_large_weights(&imbalanced("MINIMUM"), None);
    assert!(!expected.changed(), "an unknown squash is left alone");
    assert!(known.changed(), "control: MINIMUM is rescaled");

    for name in RETIRED_SQUASH_NAMES {
        let got = simplify_large_weights(&imbalanced(name), None);
        assert_eq!(got.changed(), expected.changed(), "{name}");
        assert_eq!(
            got.rescaled_neurons, expected.rescaled_neurons,
            "{name}: rescaled count"
        );
        assert_eq!(
            renamed(got.creature, "hidden-0"),
            expected.creature,
            "{name}: creature"
        );
    }
}

/// `output-0` is fed by an exact-zero untyped edge and by a non-zero one, so the
/// zero edge is removable unless the target's squash counts a zero term.
fn zero_fed(squash: &str) -> CreatureExport {
    creature(
        vec![neuron("output", "output-0", squash, 0.5)],
        vec![
            edge("input-0", "output-0", 0.0),
            edge("input-1", "output-0", 1.0),
        ],
    )
}

#[test]
fn prune_zero_weight_synapses_treats_a_retired_squash_as_unknown() {
    let expected = prune_zero_weight_synapses(&zero_fed(NOT_A_SQUASH));
    let known = prune_zero_weight_synapses(&zero_fed("MINIMUM"));
    assert_eq!(
        expected.removed_zero_synapses, 1,
        "an unknown squash does not count a zero term"
    );
    assert_eq!(
        known.removed_zero_synapses, 0,
        "control: MINIMUM keeps the zero edge"
    );

    for name in RETIRED_SQUASH_NAMES {
        let got = prune_zero_weight_synapses(&zero_fed(name));
        assert_eq!(
            got.removed_zero_synapses, expected.removed_zero_synapses,
            "{name}: removed count"
        );
        assert_eq!(
            renamed(got.creature, "output-0"),
            expected.creature,
            "{name}: creature"
        );
    }
}

/// `hidden-0` feeds `output-0` through a `condition` edge; the target's squash
/// decides whether the removal folds into its bias or takes the constant branch.
fn removable(squash: &str) -> CreatureExport {
    let mut c = creature(
        vec![
            neuron("hidden", "hidden-0", "IDENTITY", 0.0),
            neuron("output", "output-0", squash, 0.25),
        ],
        vec![
            edge("input-0", "hidden-0", 1.0),
            edge("input-0", "output-0", 0.5),
            edge("input-1", "output-0", 1.0),
            edge("hidden-0", "output-0", 2.0),
        ],
    );
    c.synapses[3].synapse_type = Some("condition".to_string());
    c
}

type Removal = Result<Option<(CreatureExport, Option<UnitySlot>)>, String>;

fn removal_of(c: &CreatureExport) -> Removal {
    let slots: [UnitySlot; 0] = [];
    remove_neuron(c, "hidden-0", 1.5, &slots, || {
        "unity-constant-0".to_string()
    })
    .map(|o| o.map(|r| (r.creature, r.unity_constant)))
    .map_err(|e| format!("{e:?}"))
}

#[test]
fn remove_neuron_treats_a_retired_squash_as_unknown() {
    let expected = removal_of(&removable(NOT_A_SQUASH));
    let control = removal_of(&removable("MINIMUM"));
    let unity = |r: &Removal| {
        r.as_ref()
            .ok()
            .and_then(|o| o.as_ref())
            .map(|(_, u)| u.is_some())
    };
    assert_eq!(
        unity(&expected),
        Some(false),
        "unknown name takes the bias fold"
    );
    assert_eq!(
        unity(&control),
        Some(true),
        "control: MINIMUM takes the constant branch"
    );

    for name in RETIRED_SQUASH_NAMES {
        let got = removal_of(&removable(name));
        let back = got.map(|o| o.map(|(c, u)| (renamed(c, "output-0"), u)));
        assert_eq!(back, expected, "{name}");
    }
}

// --- the frozen captures -----------------------------------------------------

fn golden_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

/// A capture's records; a capture that is one object (not a list) is one record.
fn capture(path: &std::path::Path) -> Vec<Value> {
    let value: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    match value {
        Value::Array(records) => records,
        other => vec![other],
    }
}

#[test]
fn only_the_named_capture_records_name_a_retired_squash() {
    let mut seen = 0;
    for entry in std::fs::read_dir(golden_dir()).unwrap() {
        let path = entry.unwrap().path();
        let file = path.file_name().unwrap().to_str().unwrap().to_string();
        if !(file.starts_with("compact_legacy_") && file.ends_with(".json")) {
            continue;
        }
        seen += 1;
        // Sorted lists, not sets: a new record reusing a listed name must fail.
        let mut found: Vec<String> = capture(&path)
            .iter()
            .filter(|r| names_retired_squash(r))
            .map(|r| r["name"].as_str().unwrap_or("<unnamed>").to_string())
            .collect();
        found.sort();
        let mut listed: Vec<String> = RETIRED_RECORDS
            .iter()
            .filter(|(f, _)| *f == file)
            .flat_map(|(_, names)| names.iter().map(|n| n.to_string()))
            .collect();
        listed.sort();
        assert_eq!(found, listed, "{file}");
        for name in &listed {
            assert!(is_retired(&file, name), "{file}: {name}");
        }
    }
    assert!(seen > 0, "no compact_legacy_*.json captures found");
}

#[test]
fn orphan_capture_rows_naming_a_retired_squash_are_the_only_rejected_rows() {
    let rows = capture(&golden_dir().join("orphan_activation_legacy.json"));
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        assert_eq!(
            parse_squash_name(name).is_err(),
            RETIRED_SQUASH_NAMES.contains(&name),
            "{name}"
        );
    }
    for retired in RETIRED_SQUASH_NAMES {
        assert!(
            rows.iter().any(|r| r["name"].as_str() == Some(retired)),
            "no row names {retired}"
        );
    }
}

#[test]
fn every_listed_retired_record_exists() {
    for (file, names) in RETIRED_RECORDS {
        let path = golden_dir().join(file);
        assert!(path.exists(), "{file} is missing");
        let present: BTreeSet<String> = capture(&path)
            .iter()
            .map(|r| r["name"].as_str().unwrap().to_string())
            .collect();
        for name in *names {
            assert!(present.contains(*name), "{file}: no record {name}");
        }
    }
}

#[test]
fn names_retired_squash_reads_only_squash_keys() {
    let mention_only = json!({"name": "supported_HYPOT", "note": "HYPOTv2"});
    assert!(!names_retired_squash(&mention_only));
    let nested = json!({"input": {"neurons": [{"squash": "ABSOLUTE"}, {"squash": "HYPOTv2"}]}});
    assert!(names_retired_squash(&nested));
    assert!(names_retired_squash(&json!({"squash": "HYPOT"})));
    assert!(names_retired_squash(&json!({"squash": "MEAN"})));
    assert!(!names_retired_squash(&json!({"squash": "HYPOTENUSE"})));
}
