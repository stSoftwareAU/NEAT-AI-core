//! JSON as NEAT-AI's TypeScript reads and writes it (NEAT-AI#4452).
//!
//! A creature leaves the TypeScript library through `JSON.stringify`, so two
//! engines that hold the same creature write the same bytes only when they
//! agree on three things `serde_json` leaves to its caller:
//!
//! - **Numbers.** JavaScript writes `1`, not `1.0`, and `1e+21`, not `1e21`.
//!   [`write_number`] is that rule.
//! - **Key order.** A JavaScript object lists its integer-like keys first, in
//!   ascending order, then every other key in the order it was added.
//!   [`JsonObject`] holds its keys in that order.
//! - **Repeated keys.** The last value wins and keeps the first key's place.
//!
//! A creature carries data core never interprets — tags, training traces, a
//! memetic record's history. [`JsonValue`] holds it without reordering or
//! retyping it, which is what lets [`crate::creature_type::Creature`] write
//! back exactly what it read.

use std::collections::HashMap;
use std::fmt;

use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};

/// A JSON value that keeps its object keys in JavaScript's order.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// Any number. JavaScript has one number type, so this has one too.
    Number(f64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<JsonValue>),
    /// An object.
    Object(JsonObject),
}

/// A JSON object whose keys are held in the order JavaScript lists them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JsonObject {
    entries: Vec<(String, JsonValue)>,
}

/// The largest integer-like key JavaScript sorts ahead of the others.
const MAX_ARRAY_INDEX: u32 = u32::MAX - 1;

/// `key` as an array index, when JavaScript would order it as one.
fn array_index(key: &str) -> Option<u32> {
    let canonical = key == "0" || (key.starts_with(|c: char| c.is_ascii_digit() && c != '0'));
    if !canonical || !key.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    key.parse().ok().filter(|index| *index <= MAX_ARRAY_INDEX)
}

impl JsonObject {
    /// Build an object by adding `pairs` in order, as JavaScript would.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, JsonValue)>) -> Self {
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        let mut has_index = false;
        for (key, value) in pairs {
            if let Some(&place) = places.get(&key) {
                entries[place].1 = value;
                continue;
            }
            has_index = has_index || array_index(&key).is_some();
            places.insert(key.clone(), entries.len());
            entries.push((key, value));
        }
        if has_index {
            // Stable, so the keys that are not indices keep their order.
            entries.sort_by_key(|(key, _)| array_index(key).unwrap_or(u32::MAX));
        }
        Self { entries }
    }

    /// The value under `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.entries
            .iter()
            .find_map(|(name, value)| (name == key).then_some(value))
    }

    /// The value under `key`, to change in place.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        self.entries
            .iter_mut()
            .find_map(|(name, value)| (name == key).then_some(value))
    }

    /// Set `key`, in its existing place or at the end.
    pub fn insert(&mut self, key: &str, value: JsonValue) {
        if let Some(existing) = self.get_mut(key) {
            *existing = value;
            return;
        }
        let place = array_index(key).map_or(self.entries.len(), |index| {
            self.entries
                .partition_point(|(name, _)| array_index(name).is_some_and(|other| other < index))
        });
        self.entries.insert(place, (key.to_owned(), value));
    }

    /// Remove `key`, answering with the value it held.
    pub fn remove(&mut self, key: &str) -> Option<JsonValue> {
        let place = self.entries.iter().position(|(name, _)| name == key)?;
        Some(self.entries.remove(place).1)
    }

    /// Keep only the entries `keep` accepts.
    pub fn retain(&mut self, mut keep: impl FnMut(&str, &mut JsonValue) -> bool) {
        self.entries.retain_mut(|(key, value)| keep(key, value));
    }

    /// Every entry, in JavaScript's order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &JsonValue)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    /// Whether the object has no keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many keys the object has.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Append the object to `out`, as `JSON.stringify` writes it.
    pub fn write(&self, out: &mut String) {
        out.push('{');
        for (index, (key, value)) in self.entries.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            write_string(key, out);
            out.push(':');
            value.write(out);
        }
        out.push('}');
    }
}

impl JsonValue {
    /// Parse one JSON document.
    ///
    /// # Errors
    /// Text that is not JSON, or that nests deeper than `serde_json` allows.
    pub fn parse(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Append the value to `out`, as `JSON.stringify` writes it.
    pub fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Number(value) => write_number(*value, out),
            Self::String(value) => write_string(value, out),
            Self::Array(values) => write_array(values, out),
            Self::Object(object) => object.write(out),
        }
    }

    /// The object, when this is one.
    #[must_use]
    pub const fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(object) => Some(object),
            _ => None,
        }
    }

    /// The elements, when this is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    /// The text, when this is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// The number, when this is one.
    #[must_use]
    pub const fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// Whether JavaScript treats the value as true in an `if`.
    #[must_use]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Number(value) => *value != 0.0 && !value.is_nan(),
            Self::String(value) => !value.is_empty(),
            Self::Array(_) | Self::Object(_) => true,
        }
    }

    /// `String(value)`, for a message that quotes a rejected value.
    pub(crate) fn display_text(&self) -> String {
        match self {
            Self::String(value) => value.clone(),
            Self::Array(values) => values
                .iter()
                .map(|value| match value {
                    Self::Null => String::new(),
                    other => other.display_text(),
                })
                .collect::<Vec<_>>()
                .join(","),
            Self::Object(_) => "[object Object]".to_owned(),
            other => other.to_string(),
        }
    }

    /// The value as `serde_json` models it, for the typed creature shapes.
    #[must_use]
    pub fn to_serde(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(value) => (*value).into(),
            Self::Number(value) => serde_number(*value),
            Self::String(value) => value.as_str().into(),
            Self::Array(values) => values.iter().map(Self::to_serde).collect(),
            Self::Object(object) => object.to_serde().into(),
        }
    }
}

impl JsonObject {
    /// The object as `serde_json` models it. Its keys are then sorted, so this
    /// is for reading a creature's data, never for writing the creature.
    #[must_use]
    pub fn to_serde(&self) -> serde_json::Map<String, serde_json::Value> {
        self.iter()
            .map(|(key, value)| (key.to_owned(), value.to_serde()))
            .collect()
    }
}

/// An integral value stays an integer, so `generation: 3` is not `3.0`.
fn serde_number(value: f64) -> serde_json::Value {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    if value.fract() == 0.0 && value.abs() <= EXACT {
        (value as i64).into()
    } else {
        value.into()
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        self.write(&mut out);
        f.write_str(&out)
    }
}

/// Append an array to `out`, as `JSON.stringify` writes it.
pub fn write_array(values: &[JsonValue], out: &mut String) {
    out.push('[');
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        value.write(out);
    }
    out.push(']');
}

/// Append a quoted, escaped string to `out`.
pub fn write_string(text: &str, out: &mut String) {
    // JavaScript and `serde_json` escape the same characters the same way:
    // the quote, the backslash, and the controls below U+0020.
    out.push('"');
    let mut plain = 0;
    for (index, byte) in text.bytes().enumerate() {
        let escape = match byte {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x09 => "\\t",
            0x0a => "\\n",
            0x0c => "\\f",
            0x0d => "\\r",
            0x00..=0x1f => "",
            _ => continue,
        };
        out.push_str(&text[plain..index]);
        if escape.is_empty() {
            out.push_str(&format!("\\u{byte:04x}"));
        } else {
            out.push_str(escape);
        }
        plain = index + 1;
    }
    out.push_str(&text[plain..]);
    out.push('"');
}

/// `String(value)` for a number.
pub(crate) fn number_text(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let mut out = String::new();
    write_number(value, &mut out);
    out
}

/// Append a number to `out`, as `JSON.stringify` writes it.
///
/// Both languages print the shortest digits that read back as the same value.
/// They differ in the last digit of a tie (`even_last_digit`) and in layout:
/// JavaScript uses an exponent from `1e21` up and below `1e-6`, writes its
/// sign, and has no negative zero. A value JSON has no number for becomes
/// `null`.
pub fn write_number(value: f64, out: &mut String) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        out.push('0');
    } else if (1e-6..1e21).contains(&magnitude) {
        // Rust's `Display` never uses an exponent and prints no `.0`.
        out.push_str(&even_last_digit(value, value.to_string()));
    } else {
        let text = even_last_digit(value, format!("{value:e}"));
        match text.split_once('e') {
            Some((digits, exponent)) if !exponent.starts_with('-') => {
                out.push_str(digits);
                out.push_str("e+");
                out.push_str(exponent);
            }
            _ => out.push_str(&text),
        }
    }
}

/// `text`, the shortest decimal Rust finds for `value`, with JavaScript's
/// choice of last digit.
///
/// Two decimals of the same length can be equally close to a number. JavaScript
/// then takes the one that ends in an even digit, and Rust the larger one.
fn even_last_digit(value: f64, text: String) -> String {
    // Shorter decimals are too far apart for two of them to be this close.
    const SHORTEST_TIE: usize = 16;
    let mantissa = text
        .split_once('e')
        .map_or(text.as_str(), |(digits, _)| digits);
    let mantissa = mantissa.trim_end_matches('0');
    let count = mantissa
        .trim_start_matches(['-', '0', '.'])
        .bytes()
        .filter(u8::is_ascii_digit)
        .count();
    let last = mantissa.len() - 1;
    let digit = text.as_bytes()[last];
    if count < SHORTEST_TIE || digit % 2 == 0 {
        return text;
    }
    // A decimal halfway ends one place further on, and so does the number itself
    // then. That settles all but a few in no time.
    let decimals = decimals(value);
    if decimals > 0 && decimals != places(&text) + 1 {
        return text;
    }
    // Halfway between two decimals means exactly one more digit, a 5. No `f64`
    // has more than 767 digits, so the second look is exact.
    let halfway = |precision: usize| {
        let exact = format!("{:.precision$e}", value.abs());
        exact.split_once('e').is_some_and(|(digits, _)| {
            let digits = digits.trim_end_matches('0');
            digits.len() == count + 2 && digits.ends_with('5')
        })
    };
    if !(halfway(count + 8) && halfway(767)) {
        return text;
    }
    let mut even = text.clone();
    even.replace_range(last..=last, char::from(digit - 1).encode_utf8(&mut [0; 4]));
    // Below a power of two the numbers are closer together, so the lower
    // decimal can belong to the number before.
    if even.parse() == Ok(value) {
        even
    } else {
        text
    }
}

/// How many decimals `value` has when it is written out in full.
fn decimals(value: f64) -> i32 {
    const MANTISSA: u32 = f64::MANTISSA_DIGITS - 1;
    let bits = value.to_bits();
    let exponent = (bits >> MANTISSA & 0x7ff) as i32;
    let mantissa = bits & ((1 << MANTISSA) - 1);
    // A number too small for the full exponent has no leading one.
    let (mantissa, exponent) = if exponent == 0 {
        (mantissa, 1)
    } else {
        (mantissa | 1 << MANTISSA, exponent)
    };
    // It is a whole number over two to this power, and each halving takes one
    // more decimal.
    (1075 - exponent - mantissa.trailing_zeros() as i32).max(0)
}

/// How many decimals `text` has, a number with or without an exponent.
fn places(text: &str) -> i32 {
    let (digits, exponent) = text.split_once('e').unwrap_or((text, "0"));
    let exponent: i32 = exponent.parse().expect("Rust writes a whole exponent");
    let after_point = digits.split_once('.').map_or(0, |(_, after)| after.len());
    after_point as i32 - exponent
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ValueVisitor)
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = JsonValue;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<JsonValue, E> {
        Ok(JsonValue::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<JsonValue, E> {
        Ok(JsonValue::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(value as f64))
    }

    fn visit_u64<E>(self, value: u64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(value as f64))
    }

    fn visit_f64<E>(self, value: f64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(value))
    }

    fn visit_str<E>(self, value: &str) -> Result<JsonValue, E> {
        Ok(JsonValue::String(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<JsonValue, E> {
        Ok(JsonValue::String(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonValue, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element()? {
            values.push(value);
        }
        Ok(JsonValue::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonValue, A::Error> {
        let mut pairs: Vec<(String, JsonValue)> = Vec::new();
        while let Some(pair) = map.next_entry()? {
            pairs.push(pair);
        }
        if pairs.len() > u32::MAX as usize {
            return Err(A::Error::custom("an object has too many keys"));
        }
        Ok(JsonValue::Object(JsonObject::from_pairs(pairs)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(value: f64) -> String {
        let mut text = String::new();
        write_number(value, &mut text);
        text
    }

    #[test]
    fn a_tie_ends_in_an_even_digit() {
        // As `String(value)` gives them in V8.
        for (value, expected) in [
            (0.1 + 0.2, "0.30000000000000004"),
            (1.0 / 3.0, "0.3333333333333333"),
            (5e-324, "5e-324"),
            (f64::MIN_POSITIVE, "2.2250738585072014e-308"),
            (f64::MAX, "1.7976931348623157e+308"),
            // Each of these is exactly halfway between two decimals.
            (2_703_327_484_454_053.0 / 4.0, "675831871113513.2"),
            (1_260_544_083_365.0 / 128.0, "9848000651.289062"),
            (318_500_689.0 / 4096.0, "77758.95727539062"),
            (69_385.0 / 131_072.0, "0.5293655395507812"),
            (-37.0 / 4_194_304.0, "-0.000008821487426757812"),
            // So is this, but the lower decimal belongs to the number before it.
            (2_f64.powi(-24), "5.960464477539063e-8"),
        ] {
            assert_eq!(written(value), expected);
        }
    }

    /// The quick look at a number may only spare the slow one where that finds no tie.
    #[test]
    fn a_number_has_one_more_decimal_than_a_text_halfway() {
        let mut ties = 0;
        for power in 1..=80 {
            for odd in (1_u32..2000).step_by(2) {
                let value = f64::from(odd) * 2_f64.powi(-power);
                assert_eq!(decimals(value), power, "{value}");
                let text = format!("{value:e}");
                let exact = format!("{value:.766e}");
                let (digits, _) = exact.split_once('e').unwrap();
                let digits = digits.trim_end_matches('0').trim_end_matches('.').len();
                let (short, _) = text.split_once('e').unwrap();
                if digits == short.len() + 1 {
                    ties += 1;
                    assert_eq!(places(&text) + 1, power, "{value}");
                    assert_eq!(places(&value.to_string()) + 1, power, "{value}");
                }
            }
        }
        assert!(ties > 50, "{ties}");
        assert_eq!(decimals(3.0), 0);
        assert_eq!(decimals(f64::MAX), 0);
        assert_eq!(decimals(f64::from_bits(1)), 1074);
        assert_eq!(decimals(f64::from_bits(6)), 1073);
    }
}
