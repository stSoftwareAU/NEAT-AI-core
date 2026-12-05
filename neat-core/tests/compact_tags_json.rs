//! Tags must follow canonical rewrites through the same JSON ABI as numerical data.
use neat_core::compact_creature_json;
use serde_json::{Value, json};
fn request() -> Value {
    json!({"feedbackLoop":true,"creature":{
        "input":1,"output":1,
        "neurons":[
            {"uuid":"h","type":"hidden","bias":0.0,"squash":"COMPLEMENT"},
            {"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY",
             "tags":[{"name":"label","value":"output"}]}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"h","weight":1.0,
             "tags":[{"name":"label","value":"in"}]},
            {"fromUUID":"h","toUUID":"output-0","weight":1.0,
             "tags":[{"name":"label","value":"out"}]}]}})
}
#[test]
fn rewritten_edges_and_surviving_neurons_keep_their_tags() {
    let response: Value =
        serde_json::from_str(&compact_creature_json(&request().to_string())).unwrap();
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(
        response["creature"]["neurons"][0]["tags"],
        json!([{"name":"label","value":"output"}])
    );
    assert_eq!(
        response["creature"]["synapses"][0]["tags"],
        json!([{"name":"label","value":"in"},{"name":"label","value":"out"}])
    );
}
#[test]
fn malformed_tags_are_not_silently_discarded() {
    let mut input = request();
    input["creature"]["neurons"][0]["tags"] = json!([{"name":"label","value":5}]);
    let response: Value = serde_json::from_str(&compact_creature_json(&input.to_string())).unwrap();
    assert_eq!(response["ok"], false, "{response}");
    assert_eq!(response["failure"]["reason"], "MALFORMED_REQUEST");
}

#[test]
fn a_deadline_after_a_rewrite_does_not_commit_partial_tags() {
    use neat_core::compact_tags::parse_request_tags;
    use neat_core::{CompactOptions, compact_creature_with_tags_until};
    let request = request();
    let creature = serde_json::from_value(request["creature"].clone()).unwrap();
    let mut tags = parse_request_tags(&request.to_string()).unwrap();
    let before = tags.clone();
    let mut checkpoints = 0;
    let result = compact_creature_with_tags_until(
        &creature,
        &CompactOptions {
            feedback_loop: true,
            ..CompactOptions::default()
        },
        None,
        &mut tags,
        || {
            checkpoints += 1;
            checkpoints > 1
        },
    );
    assert!(matches!(
        result,
        Err(neat_core::CompactError::DeadlineExceeded { steps_completed: 1 })
    ));
    assert_eq!(
        tags, before,
        "the bypass ran before expiry, but its tags must not commit"
    );
}

#[test]
fn escaped_tag_keys_survive_the_transport() {
    let text = request().to_string().replace("\"tags\"", "\"ta\\u0067s\"");
    let response: Value = serde_json::from_str(&compact_creature_json(&text)).unwrap();
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(
        response["creature"]["neurons"][0]["tags"],
        json!([{"name":"label","value":"output"}])
    );
}
