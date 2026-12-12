//! Check original JSON bytes before trusting a cascade decision. Value alone loses repeated keys.

use basal_core::manifest::validate_unique_keys;
use serde::de::{Deserializer, Error, MapAccess, Visitor};
use serde_json::{Map, Value};

pub(crate) const DUPLICATE_KEY: &str = "duplicate object key in cascade JSON";

/// A physical model can also start with `cascade-`. The CLI must retain the result of the check
/// until discovery confirms an alias, without retaining a second copy of the input.
pub(crate) struct ParsedInput {
    pub value: Value,
    pub duplicate_keys: bool,
}

impl From<Value> for ParsedInput {
    fn from(value: Value) -> Self {
        Self { value, duplicate_keys: false }
    }
}

impl ParsedInput {
    pub fn parse(bytes: &[u8], check: bool) -> serde_json::Result<Self> {
        let duplicate_keys = check && validate_unique_keys(bytes).is_err();
        Ok(Self { value: serde_json::from_slice(bytes)?, duplicate_keys })
    }

    /// Only intercept the root object. An earlier alias must not disappear behind a later physical
    /// model. Let serde_json decode every field, including arbitrary-precision scalar option keys.
    pub fn request(bytes: &[u8], is_alias: impl Fn(&str) -> bool) -> serde_json::Result<Self> {
        struct Request<F>(F);

        impl<'de, F: Fn(&str) -> bool> Visitor<'de> for Request<F> {
            type Value = (Value, bool);

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a request object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = Map::new();
                let mut alias = false;
                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    if key == "model" {
                        if alias {
                            return Err(A::Error::duplicate_field("model"));
                        }
                        alias = value.as_str().is_some_and(&self.0);
                    }
                    fields.insert(key, value);
                }
                Ok((Value::Object(fields), alias))
            }
        }

        if !bytes.trim_ascii_start().starts_with(b"{") {
            return Self::parse(bytes, false);
        }
        let mut de = serde_json::Deserializer::from_slice(bytes);
        let (value, alias) = de.deserialize_map(Request(is_alias))?;
        de.end()?;
        // The selector can come last. Check the original bytes only for matching names.
        Ok(Self { value, duplicate_keys: alias && validate_unique_keys(bytes).is_err() })
    }
}

pub(crate) fn response(bytes: &[u8], cascade: bool) -> serde_json::Result<Value> {
    let ParsedInput { value, duplicate_keys } = ParsedInput::parse(bytes, cascade)?;
    // Include unexpected cascade metadata, even if a repeated field would hide the review policy.
    if duplicate_keys || (!cascade && value.get("cascade").is_some() && validate_unique_keys(bytes).is_err()) {
        return Err(serde_json::Error::custom(DUPLICATE_KEY));
    }
    Ok(value)
}
