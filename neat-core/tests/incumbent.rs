//! Incumbent loading, checksum and equivalence (Issue #999).
#![cfg(not(target_family = "wasm"))]

use neat_core::incumbent::{
    Incumbent, IncumbentError, creatures_equivalent, load_incumbent, sha256_hex, validate_creature,
};
use neat_core::{CreatureExport, creature_to_json, parse_creature_json};

fn creature_json(bias: f64, weight: f64, forward_only: bool, dup: bool) -> String {
    let extra = if dup {
        r#",{"fromUUID":"input-0","toUUID":"h1","weight":1.0}"#
    } else {
        ""
    };
    format!(
        r#"{{"input":1,"output":1,"semanticVersion":"1.0.0","forwardOnly":{forward_only},
        "neurons":[
          {{"type":"hidden","uuid":"h1","bias":{bias},"squash":"IDENTITY"}},
          {{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}}],
        "synapses":[
          {{"fromUUID":"input-0","toUUID":"h1","weight":1.0}},
          {{"fromUUID":"h1","toUUID":"output-0","weight":{weight}}}{extra}]}}"#
    )
}

fn creature(bias: f64) -> CreatureExport {
    parse_creature_json(&creature_json(bias, 2.0, true, false)).unwrap()
}

#[test]
fn sha256_matches_published_vectors() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn load_leaves_the_source_untouched_and_copy_is_byte_identical() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("creature.json");
    let text = creature_json(0.5, 2.0, true, false);
    std::fs::write(&src, &text).unwrap();
    let before = std::fs::metadata(&src).unwrap().modified().unwrap();

    let inc = load_incumbent(&src).unwrap();
    assert_eq!(inc.checksum, sha256_hex(text.as_bytes()));
    assert_eq!(inc.text, text);
    assert_eq!(inc.source_path, src);
    assert_eq!(inc.creature.input, 1);
    assert_eq!(inc.creature.neurons.len(), 2);
    assert_eq!(inc.creature.synapses.len(), 2);
    assert_eq!(inc.creature.neurons[0].bias, 0.5);

    let ws = tmp.path().join("ws");
    let copy = inc.write_copy(&ws).unwrap();
    assert_eq!(copy, ws.join("incumbent.json"));
    assert_eq!(std::fs::read(&copy).unwrap(), text.as_bytes());

    assert_eq!(std::fs::read_to_string(&src).unwrap(), text);
    assert_eq!(std::fs::metadata(&src).unwrap().modified().unwrap(), before);
}

#[test]
fn malformed_json_is_a_creature_error() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("bad.json");
    std::fs::write(&src, r#"{"input": 1}"#).unwrap();
    assert!(matches!(
        load_incumbent(&src),
        Err(IncumbentError::Creature(_))
    ));
}

#[test]
fn missing_file_is_an_io_error_naming_the_path() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("absent.json");
    let err = load_incumbent(&src).unwrap_err();
    assert!(matches!(err, IncumbentError::Io(..)));
    assert!(err.to_string().contains("absent.json"), "{err}");
}

#[test]
fn duplicate_synapses_are_refused_and_the_control_is_accepted() {
    let dup = parse_creature_json(&creature_json(0.5, 2.0, true, true)).unwrap();
    let err = validate_creature(&dup).unwrap_err().to_string();
    assert!(err.to_lowercase().contains("duplicate"), "{err}");
    validate_creature(&creature(0.5)).unwrap();
}

#[test]
fn a_bias_within_the_relative_tolerance_is_equivalent() {
    let a = creature(1.0);
    assert_eq!(creatures_equivalent(&a, &a.clone()), Ok(()));

    let mut tiny = a.clone();
    tiny.neurons[0].bias = 1.0 * (1.0 + 1e-15);
    assert_eq!(creatures_equivalent(&a, &tiny), Ok(()));

    let mut moved = a.clone();
    moved.neurons[0].bias = 1.0 + 1e-9;
    let err = creatures_equivalent(&a, &moved).unwrap_err();
    assert!(err.contains("neuron `h1` differs"), "{err}");
}

#[test]
fn equivalence_compares_frozen_marks_exactly() {
    let a = creature(1.0);
    let mut n = a.clone();
    n.neurons[0].frozen = Some(true);
    assert!(
        creatures_equivalent(&a, &n)
            .unwrap_err()
            .contains("neuron `h1` differs")
    );

    let mut s = a.clone();
    s.synapses[0].frozen = Some(true);
    let err = creatures_equivalent(&a, &s).unwrap_err();
    assert!(err.contains("synapse `input-0`→`h1` differs"), "{err}");
}

#[test]
fn equivalence_reports_weight_header_and_count_differences() {
    let a = creature(1.0);
    let mut w = a.clone();
    w.synapses[1].weight = 3.0;
    assert!(
        creatures_equivalent(&a, &w)
            .unwrap_err()
            .contains("synapse `h1`→`output-0` differs")
    );

    let mut h = a.clone();
    h.forward_only = false;
    assert_eq!(creatures_equivalent(&a, &h).unwrap_err(), "header differs");

    let mut extra = a.clone();
    extra.synapses.push(extra.synapses[0].clone());
    assert_eq!(
        creatures_equivalent(&a, &extra).unwrap_err(),
        "neuron/synapse counts differ"
    );
}

#[test]
fn from_creature_checksums_the_serialised_json() {
    let c = creature(0.5);
    let json = creature_to_json(&c).unwrap();
    let inc = Incumbent::from_creature(c, "label").unwrap();
    assert_eq!(inc.checksum, sha256_hex(json.as_bytes()));
    assert_eq!(inc.short_checksum().len(), 12);
    assert_eq!(inc.source_path.to_str(), Some("label"));
}

#[test]
fn frozen_marks_survive_loading() {
    let tmp = tempfile::tempdir().unwrap();
    let mut c = creature(0.5);
    c.neurons[0].frozen = Some(true);
    c.synapses[0].frozen = Some(false);
    let src = tmp.path().join("c.json");
    std::fs::write(&src, creature_to_json(&c).unwrap()).unwrap();
    let inc = load_incumbent(&src).unwrap();
    assert_eq!(inc.creature.neurons[0].frozen, Some(true));
    assert_eq!(inc.creature.synapses[0].frozen, Some(false));
    assert_eq!(inc.creature.synapses[1].frozen, None);
}

#[test]
fn a_loaded_incumbent_reports_the_known_sha256_of_its_text() {
    // `printf '%s' '<text>' | sha256sum` over exactly this text.
    let text = r#"{"input":1,"output":1,"semanticVersion":"1.0.0","forwardOnly":true,"neurons":[{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],"synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":2.0}]}"#;
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("fixed.json");
    std::fs::write(&src, text).unwrap();
    let inc = load_incumbent(&src).unwrap();
    assert_eq!(
        inc.checksum,
        "1f7db8ccb9c19cf3b8aba69d62abaa921ee642e30059f37b1b6cdc0be3e606ae"
    );
    assert_eq!(inc.short_checksum(), "1f7db8ccb9c1");
}

#[test]
fn now_unix_is_after_2026_and_never_goes_backwards() {
    // 2026-01-01T00:00:00Z: 56 years after 1970 with 14 leap days
    // (1972..=2024) gives (56 * 365 + 14) * 86_400 = 1_767_225_600.
    const START_OF_2026: u64 = 1_767_225_600;
    let first = neat_core::incumbent::now_unix();
    let second = neat_core::incumbent::now_unix();
    assert!(first >= START_OF_2026, "{first}");
    assert!(second >= first, "{second} < {first}");
}
