//! Upstream /v1/basal and /v1/systemone. Normalize before admission, hashing and media processing.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::Response;
use basal_core::media::{MAX_BYTES, MAX_ITEMS};
use basal_core::request::{api_usage_error, DecideError, Dialect};
use base64::Engine;
use serde_json::Value;

use crate::cascade_json;
use crate::native_input::{media, normalize_images};

use super::{cascade::Registry, error_body, App, LargeBodyPermit};

pub(super) fn is_multipart(headers: &HeaderMap) -> bool {
    headers.get(header::CONTENT_TYPE).is_some_and(is_multipart_type)
}

pub(super) fn is_multipart_type(value: &HeaderValue) -> bool {
    value.to_str().is_ok_and(|s| essence(s).eq_ignore_ascii_case("multipart/form-data"))
}

fn essence(s: &str) -> &str {
    s.split(';').next().unwrap_or_default().trim()
}

pub(super) async fn decode(
    app: &Arc<App>,
    body: Bytes,
    headers: HeaderMap,
    form: bool,
    large: Option<LargeBodyPermit>,
) -> Result<Value, Response> {
    let invalid = |message: String| error_body(Dialect::Upstream, api_usage_error(message));
    if form || body.len() > 1024 * 1024 {
        // Even a small multipart request can reach the blocking pool before job admission.
        // The worker retains both permits through parsing and base64 encoding on disconnect.
        let decoding = app.reserve_decoder().map_err(|error| error.response(Dialect::Upstream))?;
        let app = Arc::clone(app);
        return tokio::task::spawn_blocking(move || {
            let _permits = (decoding, large);
            let value = if form {
                tokio::runtime::Handle::current().block_on(multipart(body, headers, app.routing.as_ref()))?
            } else {
                decode_json(&body, app.routing.as_ref())?
            };
            normalize_images(value)
        })
        .await
        .map_err(|e| error_body(Dialect::Upstream, DecideError::Internal(e.into())))?
        .map_err(invalid);
    }
    decode_json(&body, app.routing.as_ref()).and_then(normalize_images).map_err(invalid)
}

pub(super) fn read_json(bytes: &[u8]) -> Result<Value, String> {
    decode_json(bytes, None)
}

/// Upstream request.check_values: bound container-heavy JSON before allocating its tree. A media
/// payload can be large but has few structural delimiters. Ignore all punctuation inside strings.
fn decode_json(bytes: &[u8], routing: Option<&Registry>) -> Result<Value, String> {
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
    let invalid = |e| format!("the request body is not valid JSON: {e}");
    let Some(routing) = routing else { return serde_json::from_slice(bytes).map_err(invalid) };
    let input = cascade_json::ParsedInput::request(bytes, |name| routing.get(name).is_some()).map_err(invalid)?;
    if input.duplicate_keys {
        return Err(cascade_json::DUPLICATE_KEY.into());
    }
    Ok(input.value)
}

/// A field usually arrives in one slice of the buffered request. Only join chunks if split.
pub(super) async fn part_bytes(mut field: axum::extract::multipart::Field<'_>) -> Result<Bytes, &'static str> {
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

async fn multipart(bytes: Bytes, headers: HeaderMap, routing: Option<&Registry>) -> Result<Value, String> {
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
                let value = decode_json(&part_bytes(field).await?, routing)?;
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
