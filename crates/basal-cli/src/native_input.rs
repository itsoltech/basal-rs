//! Shared JSON input for the upstream dialect. Move encoded media without copying the payload.

use basal_core::media::MAX_ITEMS;
use serde_json::{json, Value};

pub(crate) fn media(kind: &str, data: Value) -> Value {
    let mut item = json!({"type":kind});
    item["data"] = data;
    item
}

pub(crate) fn normalize_images(mut body: Value) -> Result<Value, String> {
    let object = body.as_object_mut().ok_or("request body must be a JSON object")?;
    let Some(mut images) = object.shift_remove("images").filter(|v| !v.is_null()) else {
        return Ok(body);
    };
    if object.get("media").is_some_and(|v| !v.is_null()) {
        return Err("give media or images, not both".into());
    }
    let items = images
        .as_array_mut()
        .filter(|v| !v.is_empty())
        .ok_or("images must be a non-empty list of data:image/... URLs or {content_type, base64} objects")?;
    if items.len() > MAX_ITEMS {
        return Err(format!("at most {MAX_ITEMS} media items"));
    }
    for (i, item) in items.iter_mut().enumerate() {
        let data = if item.as_str().is_some_and(|s| s.starts_with("data:image/")) {
            item.take()
        } else if item["content_type"].as_str().is_some_and(|s| s.starts_with("image/")) && item["base64"].is_string() {
            item["base64"].take()
        } else {
            return Err(format!("images[{i}]: a data:image/... URL or an object with content_type and base64"));
        };
        *item = media("image", data);
    }
    object.insert("media".into(), images);
    Ok(body)
}
