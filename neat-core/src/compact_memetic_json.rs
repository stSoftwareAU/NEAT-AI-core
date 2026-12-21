//! Borrow opaque memetic metadata at the JSON boundary; rules still see typed references.
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Deref;

use serde::de::{
    DeserializeSeed, IntoDeserializer, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer,
};
use serde::ser::SerializeMap; // codespell:ignore ser
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::{RawValue, to_raw_value};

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
            // Reserve the request, creature and memetic containers from serde_json's 128.
            CheckedValue(125)
                .deserialize(&mut serde_json::Deserializer::from_str(value.get()))
                .map_err(serde::de::Error::custom)?;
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
    pub(crate) fn response_value(
        &self,
        creature: &CreatureExport,
        tags: &CompactionTags,
    ) -> Result<Box<RawValue>, serde_json::Error> {
        let value = creature_value(creature, tags)?;
        struct WithHistory<'a, 'de> {
            value: &'a serde_json::Value,
            extra: &'a BTreeMap<String, &'de RawValue>,
            creature: bool,
        }
        impl Serialize for WithHistory<'_, '_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(None)?;
                for (key, value) in self
                    .value
                    .as_object()
                    .expect("creature and record serialise as objects")
                {
                    if self.creature && key == "memetic" {
                        map.serialize_entry(
                            key,
                            &WithHistory {
                                value,
                                extra: self.extra,
                                creature: false,
                            },
                        )?;
                    } else {
                        map.serialize_entry(key, value)?;
                    }
                }
                if !self.creature {
                    for (key, value) in self.extra {
                        map.serialize_entry(key, value)?;
                    }
                }
                map.end()
            }
        }
        to_raw_value(&WithHistory {
            value: &value,
            extra: &self.extra,
            creature: true,
        })
    }
}
