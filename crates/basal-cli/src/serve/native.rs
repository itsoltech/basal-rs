//! Upstream /v1/basal and /v1/systemone. Normalize before admission, hashing and media processing.

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use basal_core::media::{MAX_BYTES, MAX_ITEMS};
use basal_core::request::Dialect;
use base64::Engine;
use serde_json::{json, Value};

use super::{decode_body, error_response, LargeBodyPermit};

pub(super) fn is_multipart(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| essence(s).eq_ignore_ascii_case("multipart/form-data"))
}

fn essence(s: &str) -> &str {
    s.split(';').next().unwrap_or_default().trim()
}

pub(super) async fn decode(
    body: Bytes,
    headers: HeaderMap,
    permit: Option<LargeBodyPermit>,
) -> Result<Value, Response> {
    let invalid = |message: String| error_response(StatusCode::UNPROCESSABLE_ENTITY, json!({"error":message}));
    let failed = |_| error_response(StatusCode::INTERNAL_SERVER_ERROR, json!({"error":"request decoder failed"}));
    let form = is_multipart(&headers);
    if form || body.len() > 1024 * 1024 {
        // Keep the entire scan, parse and base64 encoding on one worker, with the allocation
        // permit even if the client disconnects. The multipart extractor only reads in-memory bytes.
        return tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let value = if form {
                tokio::runtime::Handle::current().block_on(multipart(body, headers))?
            } else {
                read_json(&body)?
            };
            normalize_images(value)
        })
        .await
        .map_err(failed)?
        .map_err(invalid);
    }
    let body = decode_body(body, Dialect::Upstream, permit)
        .await
        .map_err(failed)?
        .map_err(|error| error_response(StatusCode::UNPROCESSABLE_ENTITY, error))?;
    normalize_images(body).map_err(invalid)
}

/// Upstream request.check_values: bound container-heavy JSON before allocating its tree. A media
/// payload can be large but has few structural delimiters. Ignore all punctuation inside strings.
pub(super) fn read_json(bytes: &[u8]) -> Result<Value, String> {
    let cap = (bytes.len() / 8).max(1024 * 1024);
    if bytes.len() > cap && bytes.iter().filter(|&&b| matches!(b, b',' | b'[' | b'{')).count() > cap {
        let mut quoted = false;
        let mut values = 0;
        let mut input = bytes.iter();
        while let Some(&byte) = input.next() {
            match byte {
                b'\\' if quoted => {
                    input.next();
                }
                b'"' => quoted = !quoted,
                b',' | b'[' | b'{' if !quoted => {
                    values += 1;
                    if values > cap {
                        return Err(format!("too many JSON values for a body of this size (limit {cap})"));
                    }
                }
                _ => {}
            }
        }
    }
    serde_json::from_slice(bytes).map_err(|e| format!("the request body is not valid JSON: {e}"))
}

fn media(kind: &str, data: Value) -> Value {
    let mut item = json!({"type":kind});
    item["data"] = data;
    item
}

fn normalize_images(mut body: Value) -> Result<Value, String> {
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

/// A field usually arrives in one slice of the buffered request. Only join chunks if split.
async fn part_bytes(mut field: axum::extract::multipart::Field<'_>) -> Result<Bytes, &'static str> {
    let bad = |_| "malformed multipart field";
    let Some(first) = field.chunk().await.map_err(bad)? else { return Ok(Bytes::new()) };
    let Some(second) = field.chunk().await.map_err(bad)? else { return Ok(first) };
    let mut bytes = Vec::with_capacity(first.len() + second.len());
    bytes.extend_from_slice(&first);
    bytes.extend_from_slice(&second);
    while let Some(chunk) = field.chunk().await.map_err(bad)? {
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes.into())
}

async fn multipart(bytes: Bytes, headers: HeaderMap) -> Result<Value, String> {
    // Reuse the transport's already bounded body without the extractor's separate 2 MiB default.
    let limit = bytes.len();
    let mut request = Request::new(Body::from(bytes));
    *request.headers_mut() = headers;
    DefaultBodyLimit::max(limit).apply(&mut request);
    let mut parts = Multipart::from_request(request, &())
        .await
        .map_err(|_| "a multipart/form-data request needs a boundary in its Content-Type")?;
    let mut body = None;
    let mut files = Vec::new();
    while let Some(field) = parts.next_field().await.map_err(|_| "malformed multipart body")? {
        let headers = field.headers();
        // The filename may be non-ASCII and does not determine the part's role.
        let disposition = headers
            .get(header::CONTENT_DISPOSITION)
            .and_then(|h| h.as_bytes().split(|&b| b == b';').next())
            .unwrap_or_default();
        if !disposition.trim_ascii().eq_ignore_ascii_case(b"form-data") {
            return Err("a multipart part needs Content-Disposition: form-data with a name".into());
        }
        let mime = headers
            .get(header::CONTENT_TYPE)
            .map(|v| v.to_str())
            .transpose()
            .map_err(|_| "invalid multipart Content-Type")?
            .map(essence)
            .unwrap_or_default();
        match field.name() {
            Some("request") => {
                if body.is_some() {
                    return Err(r#"a multipart request has one part named "request""#.into());
                }
                if !mime.is_empty()
                    && !mime.eq_ignore_ascii_case("application/json")
                    && !mime.eq_ignore_ascii_case("text/plain")
                {
                    return Err(r#"the "request" part is the request as JSON (Content-Type application/json)"#.into());
                }
                let value = read_json(&part_bytes(field).await?)?;
                if !value.is_object() {
                    return Err(r#"the "request" part must be a JSON object"#.into());
                }
                body = Some(value);
            }
            Some("media") => {
                if files.len() == MAX_ITEMS {
                    return Err(format!("at most {MAX_ITEMS} media items"));
                }
                let kind = match mime.split_once('/') {
                    Some((s, _)) if s.eq_ignore_ascii_case("image") => "image",
                    Some((s, _)) if s.eq_ignore_ascii_case("audio") => "audio",
                    _ => {
                        return Err(format!(
                            "media part {}: its Content-Type must be image/... or audio/...",
                            files.len()
                        ))
                    }
                };
                let bytes = part_bytes(field).await?;
                if bytes.len() > MAX_BYTES {
                    return Err(format!("media part {}: more than 20 MiB", files.len()));
                }
                files.push(media(kind, base64::engine::general_purpose::STANDARD.encode(bytes).into()));
            }
            name => {
                return Err(format!(
                    r#"a multipart part is named "request" or "media", not '{}'"#,
                    name.unwrap_or_default()
                ))
            }
        }
    }
    let mut body = body.ok_or(r#"a multipart request needs a part named "request" (the request as JSON)"#)?;
    if files.is_empty() {
        return Ok(body);
    }
    if !body["images"].is_null() {
        return Err(r#"give media or images, not both (the media parts are "media")"#.into());
    }
    match &mut body["media"] {
        slot @ Value::Null => *slot = Value::Array(files),
        Value::Array(items) if items.len() + files.len() <= MAX_ITEMS => items.extend(files),
        Value::Array(_) => return Err(format!("at most {MAX_ITEMS} media items")),
        _ => return Err(r#""media" must be a list"#.into()),
    }
    Ok(body)
}
