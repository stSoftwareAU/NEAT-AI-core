//! `NeuronExport::tags` round trips through creature JSON (Issue #997).

use neat_core::compact_tags::CompactTag;
use neat_core::{creature_to_json, creature_to_json_pretty, parse_creature_json};

const TAGGED: &str = r#"{"input":1,"output":1,"neurons":[{"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY","tags":[{"name":"discovered","value":"ReLU6"},{"name":"intelligentDesign","value":"SELU -> BENT"}]},{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}],"synapses":[{"fromUUID":"input-0","toUUID":"h","weight":1.0},{"fromUUID":"h","toUUID":"output-0","weight":1.0}],"forwardOnly":false}"#;

fn tag(name: &str, value: &str) -> CompactTag {
    CompactTag {
        name: name.into(),
        value: value.into(),
    }
}

/// A one-hidden-neuron creature whose hidden neuron carries `tags_json` verbatim.
fn with_tags(tags_json: &str) -> String {
    format!(
        r#"{{"input":1,"output":1,"neurons":[{{"type":"hidden","uuid":"h","bias":0.0,"squash":"IDENTITY"{tags_json}}}],"synapses":[],"forwardOnly":false}}"#
    )
}

fn hidden_tags(json: &str) -> Option<Vec<CompactTag>> {
    parse_creature_json(json).expect("creature parses").neurons[0]
        .tags
        .clone()
}

#[test]
fn tagged_neurons_round_trip_byte_for_byte() {
    let creature = parse_creature_json(TAGGED).unwrap();
    assert_eq!(
        creature.neurons[0].tags,
        Some(vec![
            tag("discovered", "ReLU6"),
            tag("intelligentDesign", "SELU -> BENT"),
        ])
    );
    assert_eq!(creature.neurons[1].tags, None);
    assert_eq!(creature_to_json(&creature).unwrap(), TAGGED);

    // Pretty output carries the same document: compare it as parsed JSON, then
    // through the typed view.
    let written = creature_to_json_pretty(&creature).unwrap();
    assert!(written.contains('\n'));
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&written).unwrap(),
        serde_json::from_str::<serde_json::Value>(TAGGED).unwrap()
    );
    assert_eq!(parse_creature_json(&written).unwrap(), creature);
}

#[test]
fn absent_tags_stay_absent_and_an_empty_list_stays_empty() {
    let absent = with_tags("");
    assert_eq!(hidden_tags(&absent), None);
    let written = creature_to_json(&parse_creature_json(&absent).unwrap()).unwrap();
    assert_eq!(written, absent);
    assert!(!written.contains("tags"));

    let empty = with_tags(r#","tags":[]"#);
    assert_eq!(hidden_tags(&empty), Some(vec![]));
    let written = creature_to_json(&parse_creature_json(&empty).unwrap()).unwrap();
    assert_eq!(written, empty);
}

#[test]
fn tag_values_are_read_as_the_family_sidecars_read_them() {
    for not_an_array in [r#","tags":null"#, r#","tags":{"a":1}"#, r#","tags":"x""#] {
        assert_eq!(
            hidden_tags(&with_tags(not_an_array)),
            None,
            "{not_an_array}"
        );
    }

    let values = with_tags(
        r#","tags":[{"name":"s","value":"text"},{"name":"n","value":3},{"name":"b","value":true},{"name":"o","value":{"a":1}},{"name":"z","value":null},{"name":"m"}]"#,
    );
    assert_eq!(
        hidden_tags(&values),
        Some(vec![
            tag("s", "text"),
            tag("n", "3"),
            tag("b", "true"),
            tag("o", r#"{"a":1}"#),
            tag("z", "null"),
            tag("m", ""),
        ])
    );

    let dropped =
        with_tags(r#","tags":[{"value":"x"},7,{"name":1,"value":"y"},{"name":"ok","value":2}]"#);
    assert_eq!(hidden_tags(&dropped), Some(vec![tag("ok", "2")]));

    let written = creature_to_json(&parse_creature_json(&dropped).unwrap()).unwrap();
    assert_eq!(written, with_tags(r#","tags":[{"name":"ok","value":"2"}]"#));
    assert!(written.contains(r#""value":"2""#));
}
