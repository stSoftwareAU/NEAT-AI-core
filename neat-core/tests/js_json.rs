//! JSON as JavaScript writes it (NEAT-AI#4452). Every expected text here is
//! what `JSON.stringify(JSON.parse(input))` prints.

use neat_core::{JsonObject, JsonValue};

fn rewritten(input: &str) -> String {
    let value: JsonValue = serde_json::from_str(input).unwrap();
    value.to_string()
}

#[test]
fn numbers_are_written_as_javascript_writes_them() {
    for (input, want) in [
        ("1.0", "1"),
        ("-0.0", "0"),
        ("-1.50", "-1.5"),
        ("0.1", "0.1"),
        ("0.30000000000000004", "0.30000000000000004"),
        ("9007199254740993", "9007199254740992"),
        ("123456789012345680000", "123456789012345680000"),
        ("1e21", "1e+21"),
        ("1.5e300", "1.5e+300"),
        ("1.7976931348623157e308", "1.7976931348623157e+308"),
        ("0.000001", "0.000001"),
        ("0.0000001", "1e-7"),
        ("-1.25e-7", "-1.25e-7"),
        ("5e-324", "5e-324"),
    ] {
        assert_eq!(rewritten(input), want, "{input}");
    }
}

#[test]
fn a_tie_between_two_shortest_numbers_ends_in_an_even_digit() {
    for want in [
        "2.8208999633789062",
        "-2.8208999633789062",
        // With an exponent.
        "8.344650268554688e-7",
        "2.9802322387695312e-8",
        // The even one of the pair, 5.960464477539062e-8, is another number.
        "5.960464477539063e-8",
    ] {
        assert_eq!(rewritten(want), want);
    }
}

#[test]
fn keys_that_look_like_indices_come_first() {
    assert_eq!(
        rewritten(r#"{"b":1,"10":2,"a":3,"2":4,"01":5,"-1":6,"4294967294":7,"4294967295":8}"#),
        r#"{"2":4,"10":2,"4294967294":7,"b":1,"a":3,"01":5,"-1":6,"4294967295":8}"#
    );
}

#[test]
fn a_repeated_key_keeps_its_first_place_and_its_last_value() {
    assert_eq!(
        rewritten(r#"{"a":1,"b":2,"a":{"x":[true,null]}}"#),
        r#"{"a":{"x":[true,null]},"b":2}"#
    );
}

#[test]
fn text_is_escaped_as_javascript_escapes_it() {
    assert_eq!(
        rewritten(r#""\u0001\b\f\n\r\t\"\\\/\u007f\u2028é😀""#),
        "\"\\u0001\\b\\f\\n\\r\\t\\\"\\\\/\u{7f}\u{2028}é😀\""
    );
}

#[test]
fn an_object_built_in_code_follows_the_same_order() {
    let mut object = JsonObject::from_pairs([
        ("z".to_owned(), JsonValue::Bool(true)),
        ("3".to_owned(), JsonValue::Null),
    ]);
    object.insert("1", JsonValue::Number(0.5));
    object.insert("z", JsonValue::Number(2.0));
    assert_eq!(
        JsonValue::Object(object).to_string(),
        r#"{"1":0.5,"3":null,"z":2}"#
    );
}
