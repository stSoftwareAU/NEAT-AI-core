//! Borrow opaque memetic metadata at the JSON boundary; rules still see typed references.
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Deref;

use serde::de::{
    DeserializeSeed, IntoDeserializer, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer,
};
use serde::ser::SerializeMap; // codespell:ignore ser
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

use crate::compact_tags::{CompactionTags, creature_value};
use crate::creature::{CreatureExport, MemeticExport};

#[derive(Debug)]
pub(crate) struct CreatureInput<'a> {
    pub(crate) creature: CreatureExport,
    extra: BTreeMap<String, &'a RawValue>,
}
impl Deref for CreatureInput<'_> {
    type Target = CreatureExport;
    fn deref(&self) -> &Self::Target {
        &self.creature
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for CreatureInput<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InputVisitor;
        impl<'de> Visitor<'de> for InputVisitor {
            type Value = CreatureInput<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct CreatureExport")
            }
            fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
                let mut record = None;
                let mut extra = BTreeMap::new();
                let mut creature =
                    CreatureExport::deserialize(MapAccessDeserializer::new(CreatureMap {
                        access,
                        record: &mut record,
                        extra: &mut extra,
                        seen: false,
                    }))?;
                creature.memetic = record;
                Ok(CreatureInput { creature, extra })
            }
        }
        deserializer.deserialize_map(InputVisitor)
    }
}

struct CreatureMap<'a, 'de, A> {
    access: A,
    record: &'a mut Option<MemeticExport>,
    extra: &'a mut BTreeMap<String, &'de RawValue>,
    seen: bool,
}
impl<'de, A: MapAccess<'de>> MapAccess<'de> for CreatureMap<'_, 'de, A> {
    type Error = A::Error;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        while let Some(key) = self.access.next_key::<String>()? {
            if key == "memetic" {
                if self.seen {
                    return Err(serde::de::Error::duplicate_field("memetic"));
                }
                self.seen = true;
                if let Some(input) = self.access.next_value::<Option<RecordInput<'de>>>()? {
                    *self.record = Some(input.record);
                    *self.extra = input.extra;
                }
            } else {
                return seed.deserialize(key.into_deserializer()).map(Some);
            }
        }
        Ok(None)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        self.access.next_value_seed(seed)
    }
}

/// Reserve the request, creature and memetic containers from serde_json's 128.
const HISTORY_DEPTH: u8 = 125;

/// True only when `CheckedValue(limit)` is certain to accept `raw`, which serde has already
/// syntax-checked. Escapes, deep nesting and huge numbers are left to `CheckedValue`.
fn plainly_valid(raw: &str, limit: u8) -> bool {
    let bytes = raw.as_bytes();
    let mut depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                // Control characters were refused by serde; only escapes need a second look.
                match bytes[i + 1..].iter().position(|&b| b == b'"' || b == b'\\') {
                    Some(at) if bytes[i + 1 + at] == b'"' => i += at + 2,
                    _ => return false,
                }
            }
            b'[' | b'{' => {
                depth += 1;
                if depth + 1 >= usize::from(limit) {
                    return false;
                }
                i += 1;
            }
            b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let digits = |from: usize| {
                    bytes[from..]
                        .iter()
                        .take_while(|b| b.is_ascii_digit())
                        .count()
                };
                if bytes[i] == b'-' {
                    i += 1;
                }
                let whole = digits(i);
                i += whole;
                if bytes.get(i) == Some(&b'.') {
                    i += 1;
                    i += digits(i);
                }
                let mut exponent = 0usize;
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    i += 1;
                    let negative = bytes.get(i) == Some(&b'-');
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    let start = i;
                    i += digits(i);
                    if !negative {
                        for &b in &bytes[start..i] {
                            exponent = (exponent * 10 + usize::from(b - b'0')).min(100_000);
                        }
                    }
                }
                // |value| < 10^(whole + exponent); f64 overflows only above ~1.8e308.
                if whole + exponent > 300 {
                    return false;
                }
            }
            _ => i += 1,
        }
    }
    true
}

struct RecordInput<'a> {
    record: MemeticExport,
    extra: BTreeMap<String, &'a RawValue>,
}
impl<'de> Deserialize<'de> for RecordInput<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RecordVisitor;
        impl<'de> Visitor<'de> for RecordVisitor {
            type Value = RecordInput<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct MemeticExport")
            }
            fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
                let mut extra = BTreeMap::new();
                let record = MemeticExport::deserialize(MapAccessDeserializer::new(RecordMap {
                    access,
                    extra: &mut extra,
                }))?;
                Ok(RecordInput { record, extra })
            }
        }
        deserializer.deserialize_map(RecordVisitor)
    }
}
struct RecordMap<'a, 'de, A> {
    access: A,
    extra: &'a mut BTreeMap<String, &'de RawValue>,
}
impl<'de, A: MapAccess<'de>> MapAccess<'de> for RecordMap<'_, 'de, A> {
    type Error = A::Error;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        while let Some(key) = self.access.next_key::<String>()? {
            if matches!(key.as_str(), "biases" | "weights") {
                return seed.deserialize(key.into_deserializer()).map(Some);
            }
            let value: &RawValue = self.access.next_value()?;
            if !plainly_valid(value.get(), HISTORY_DEPTH) {
                CheckedValue(HISTORY_DEPTH)
                    .deserialize(&mut serde_json::Deserializer::from_str(value.get()))
                    .map_err(serde::de::Error::custom)?;
            }
            self.extra.insert(key, value);
        }
        Ok(None)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        self.access.next_value_seed(seed)
    }
}

/// Validate raw metadata through serde's number/string parser without building a tree.
#[derive(Clone, Copy)]
struct CheckedValue(u8);

impl<'de> DeserializeSeed<'de> for CheckedValue {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for CheckedValue {
    type Value = ();
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }
    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut access: A) -> Result<(), A::Error> {
        let nested = self.nested()?;
        while access.next_element_seed(nested)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<(), A::Error> {
        let nested = self.nested()?;
        while access.next_key_seed(nested)?.is_some() {
            access.next_value_seed(nested)?;
        }
        Ok(())
    }
}

impl CheckedValue {
    fn nested<E: serde::de::Error>(self) -> Result<Self, E> {
        if self.0 <= 1 {
            return Err(E::custom("recursion limit exceeded"));
        }
        Ok(Self(self.0 - 1))
    }
}

impl CreatureInput<'_> {
    /// Serialise tags and the surviving record, copying opaque JSON without a value tree.
    ///
    /// The record is lent out while the creature becomes a value, then restored; it is
    /// written from its typed fields, byte-identically to a value built from it.
    /// The output is not re-parsed: it is serde_json's own serialisation.
    pub(crate) fn response_value(
        &self,
        creature: &mut CreatureExport,
        tags: &CompactionTags,
    ) -> Result<Box<RawValue>, serde_json::Error> {
        let record = creature.memetic.take();
        let value = creature_value(creature, tags);
        creature.memetic = record;
        let value = value?;
        struct Record<'a, 'de> {
            record: &'a MemeticExport,
            extra: &'a BTreeMap<String, &'de RawValue>,
        }
        impl Serialize for Record<'_, '_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(None)?;
                if self.record.extra.is_empty() {
                    map.serialize_entry("biases", &self.record.biases)?;
                    map.serialize_entry("weights", &self.record.weights)?;
                } else {
                    // Typed extras merge with the fields by key; keep the value-tree rule.
                    let value = serde_json::to_value(self.record)
                        .map_err(<S::Error as serde::ser::Error>::custom)?;
                    for (key, value) in value
                        .as_object()
                        .expect("memetic record serialises as an object")
                    {
                        map.serialize_entry(key, value)?;
                    }
                }
                for (key, value) in self.extra {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
        struct WithHistory<'a, 'de> {
            value: &'a serde_json::Value,
            record: Option<Record<'a, 'de>>,
        }
        impl Serialize for WithHistory<'_, '_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(None)?;
                let mut pending = self.record.as_ref();
                for (key, value) in self
                    .value
                    .as_object()
                    .expect("creature serialises as an object")
                {
                    if let Some(record) = pending
                        && key.as_str() > "memetic"
                    {
                        map.serialize_entry("memetic", record)?;
                        pending = None;
                    }
                    map.serialize_entry(key, value)?;
                }
                if let Some(record) = pending {
                    map.serialize_entry("memetic", record)?;
                }
                map.end()
            }
        }
        let json = serde_json::to_string(&WithHistory {
            value: &value,
            record: creature.memetic.as_ref().map(|record| Record {
                record,
                extra: &self.extra,
            }),
        })?;
        // SAFETY: `json` is serde_json's own serialiser output for one value, so it is a
        // single well-formed JSON value with no leading or trailing whitespace.
        Ok(unsafe { RawValue::from_string_unchecked(json) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked(raw: &str) -> Result<(), serde_json::Error> {
        CheckedValue(HISTORY_DEPTH).deserialize(&mut serde_json::Deserializer::from_str(raw))
    }

    fn nested(levels: usize) -> String {
        format!("{}0{}", "[".repeat(levels), "]".repeat(levels))
    }

    #[test]
    fn a_realistic_ancestry_snapshot_is_plainly_valid() {
        let raw = r#"[{"generation":3,"weights":[
            {"fromUUID":"2f6c0a52-8d8e-4a53-a1f1-6c1f6d0b7e11","toUUID":"hidden","weight":-3.3},
            {"fromUUID":"a","toUUID":"b","weight":2.6645352591003757e-15},
            {"fromUUID":"c","toUUID":"d","weight":1e-7}],"parent":{},"kids":[]}]"#;
        assert!(plainly_valid(raw, HISTORY_DEPTH));
        checked(raw).unwrap();
    }

    #[test]
    fn doubtful_input_is_left_to_the_checker_which_keeps_its_refusals() {
        let huge = format!("1{}", "0".repeat(301));
        for (raw, refused) in [
            (r#""\u00e9""#.to_string(), false),
            (r#""\ud800""#.to_string(), true),
            ("1e400".to_string(), true),
            ("-1e400".to_string(), true),
            // In range for f64, so the checker accepts them; the scan merely declines.
            ("1e301".to_string(), false),
            (huge, false),
            (nested(124), false),
            (nested(125), true),
        ] {
            assert!(!plainly_valid(&raw, HISTORY_DEPTH), "{raw}");
            assert_eq!(checked(&raw).is_err(), refused, "{raw}");
        }
    }

    #[test]
    fn whatever_is_plainly_valid_is_accepted_by_the_checker() {
        let samples = [
            r#"[{"generation":3,"weight":-3.3,"w":2.6645352591003757e-15,"x":1e-7,"o":{}}]"#,
            "1e300",
            "123.456e298",
            "0.5e-400",
            "1e-9999",
            "[[[]]]",
            r#"{"a":[1,2,{"b":null}]}"#,
            "true",
            r#""plain""#,
            r#""a\"b""#,
            "1e400",
            "-1e400",
            "1e301",
        ];
        let mut proven = 0;
        for raw in samples {
            if plainly_valid(raw, HISTORY_DEPTH) {
                proven += 1;
                assert!(checked(raw).is_ok(), "{raw}");
            }
        }
        assert!(proven >= 7, "the scan must prove the common cases");
        for levels in [1, 50, 122, 123] {
            let raw = nested(levels);
            if plainly_valid(&raw, HISTORY_DEPTH) {
                assert!(checked(&raw).is_ok(), "{levels}");
            }
        }
    }
}
