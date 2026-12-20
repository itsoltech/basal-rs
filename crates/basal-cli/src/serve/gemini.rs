//! Gemini Decisions v1beta over the native Basal decision path. See docs/GEMINI_DECISIONS.md.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{rejection::BytesRejection, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use basal_core::request::{Dialect, MAX_CHOICE_OPTIONS};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::{
    dispatch, stats, timing_headers, App, DispatchError, LargeBodyPermit, RequestModel, SystemOneDecodePermit,
};

pub(super) const PATH: &str = "/v1beta/decisions";
pub(super) const MAX_QUESTIONS: usize = 1000;

pub(super) fn error(status: StatusCode, message: &str) -> Response {
    let code = match status {
        StatusCode::NOT_FOUND => "model_not_found",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::SERVICE_UNAVAILABLE => "unavailable",
        StatusCode::INTERNAL_SERVER_ERROR => "internal_error",
        _ => "invalid_argument",
    };
    let mut response = (status, Json(json!({"error":{"code":code,"message":message}}))).into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        response.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    response
}

pub(super) fn failure(err: DispatchError) -> Response {
    match err {
        DispatchError::Api(err) => {
            // Use the native sanitizer for internal errors, including recoverable GPU failures.
            let (status, body) = super::error_parts(Dialect::Upstream, err);
            let status = if status == StatusCode::UNPROCESSABLE_ENTITY { StatusCode::BAD_REQUEST } else { status };
            error(status, body["error"].as_str().unwrap_or("Decision failed."))
        }
        DispatchError::Overloaded { upstream, .. } => error(StatusCode::SERVICE_UNAVAILABLE, upstream),
        DispatchError::Stopped => error(StatusCode::INTERNAL_SERVER_ERROR, "Engine stopped."),
    }
}

pub(super) async fn create(
    State(app): State<Arc<App>>,
    label: Option<Extension<RequestModel>>,
    large: Option<Extension<LargeBodyPermit>>,
    Extension(SystemOneDecodePermit(decoding)): Extension<SystemOneDecodePermit>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let arrived = Instant::now();
    let body = match body {
        Ok(body) => body,
        Err(e) => return error(e.status(), &e.body_text()),
    };
    let large = large.map(|Extension(permit)| permit);
    let permits = (large.clone(), decoding);
    // Use the same threshold as cache hashing for large arrays of text blocks and questions.
    let blocking = body.len() > super::LARGE_INPUT_BYTES;
    let decode = move || {
        // A cancelled handler must not release admission while the blocking decoder still owns the body.
        let _permits = permits;
        translate(&body)
    };
    let translated = if blocking {
        match tokio::task::spawn_blocking(decode).await {
            Ok(result) => result,
            Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "JSON decoder failed."),
        }
    } else {
        decode()
    };
    let body = match translated {
        Ok(body) => body,
        Err(message) => return error(StatusCode::BAD_REQUEST, &message),
    };
    if !body["model"].as_str().is_some_and(|model| app.routes.contains_key(model)) {
        return error(StatusCode::NOT_FOUND, "Unknown model. Use a served model from GET /v1/models.");
    }
    match dispatch(app, body, Dialect::Upstream, arrived, label.map(|Extension(l)| l), large).await {
        Ok((value, timing)) => (timing_headers(timing), stats::counted_json(decision(value))).into_response(),
        Err(err) => failure(err),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    input: Value,
    questions: Map<String, Value>,
}

fn translate(bytes: &[u8]) -> Result<Value, String> {
    // Serde also accepts positional arrays for structs, but the SDK contract requires an object.
    if !bytes.trim_ascii_start().starts_with(b"{") {
        return Err("The request must be a JSON object.".into());
    }
    let Request { model, input, mut questions } =
        serde_json::from_slice(bytes).map_err(|e| format!("Invalid request: {e}"))?;
    if model.trim().is_empty() {
        return Err("model must be a non-empty string.".into());
    }
    if !(1..=MAX_QUESTIONS).contains(&questions.len()) {
        return Err(format!("questions must contain 1 to {MAX_QUESTIONS} questions."));
    }
    for (name, value) in &mut questions {
        if !(1..=64).contains(&name.len())
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err("Question keys must match [A-Za-z0-9_-]{1,64}.".into());
        }
        question(value).map_err(|e| format!("questions.{name}: {e}"))?;
    }
    let mut request = json!({});
    request["model"] = model.into();
    request["questions"] = questions.into();
    let input = content(input, true)?;
    request["state"] = input.text.into();
    if !input.media.is_empty() {
        request["media"] = input.media.into();
        if input.high_detail == Some(true) {
            request["detail"] = "high".into();
        }
    }
    Ok(request)
}

/// Only the three Google fields can reach the planner. Native controls such as ask_if would break independence.
fn question(value: &mut Value) -> Result<(), String> {
    let q = value.as_object_mut().ok_or("Expected a question object.")?;
    if q.keys().any(|key| !matches!(key.as_str(), "type" | "instructions" | "criteria")) {
        return Err("Only type, instructions and criteria are supported.".into());
    }
    let instructions = q.get_mut("instructions").ok_or("Missing instructions.")?;
    *instructions = content(instructions.take(), false)?.text.into();
    match q.get("type").and_then(Value::as_str) {
        Some("noul") => {
            if let Some(criteria) = q.get_mut("criteria") {
                let descriptions = criteria.as_object_mut().ok_or("noul criteria must be an object.")?;
                if descriptions.iter().any(|(key, value)| {
                    !matches!(key.as_str(), "true_description" | "false_description") || !value.is_string()
                }) {
                    return Err("noul criteria accept only true_description and false_description strings.".into());
                }
                for side in ["true", "false"] {
                    if let Some(value) = descriptions.remove(&format!("{side}_description")) {
                        descriptions.insert(side.into(), value);
                    }
                }
            }
        }
        Some("choice") => {
            let choices = q
                .get_mut("criteria")
                .and_then(Value::as_object_mut)
                .filter(|m| (2..=MAX_CHOICE_OPTIONS).contains(&m.len()))
                .ok_or_else(|| {
                    format!("choice criteria must map 2 to {MAX_CHOICE_OPTIONS} option keys to descriptions.")
                })?;
            for (key, description) in choices.iter_mut() {
                if !(1..=128).contains(&key.chars().count())
                    || key.starts_with(' ')
                    || key.ends_with(' ')
                    || key.chars().any(|c| c.is_control() || (c != ' ' && c.is_whitespace()))
                {
                    return Err("Option keys must have 1 to 128 characters, with only internal ASCII spaces and no control characters.".into());
                }
                if !description.is_string() {
                    return Err("choice descriptions must be strings.".into());
                }
                if description == "" {
                    *description = Value::Null; // Basal shows just the option key.
                }
            }
            // Gemini orders options by UTF-8 bytes. Basal keeps insertion order and breaks ties by first position.
            choices.sort_keys();
        }
        Some("score") => {
            if !q.get("criteria").and_then(Value::as_array).is_some_and(|levels| {
                (2..=MAX_CHOICE_OPTIONS).contains(&levels.len())
                    && levels.iter().all(|level| level.as_str().is_some_and(|s| !s.trim().is_empty()))
            }) {
                return Err(format!(
                    "score criteria must be an array of 2 to {MAX_CHOICE_OPTIONS} non-empty level descriptions."
                ));
            }
        }
        _ => return Err("type must be noul, choice or score.".into()),
    }
    Ok(())
}

#[derive(Default)]
struct Content {
    text: String,
    media: Vec<Value>,
    high_detail: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Block {
    Text { text: String },
    Image { data: String, mime_type: String, resolution: Option<String> },
    Audio { data: String, mime_type: String },
}

fn content(value: Value, input: bool) -> Result<Content, String> {
    let field = if input { "input" } else { "instructions" };
    let mut out = Content::default();
    let blocks = match value {
        Value::String(s) => {
            out.text = s;
            vec![]
        }
        Value::Array(blocks) => blocks,
        block => vec![block],
    };
    for (i, block) in blocks.into_iter().enumerate() {
        if block.get("uri").is_some() {
            return Err(format!("{field}[{i}]: URIs are not fetched. Send inline data."));
        }
        let block = serde_json::from_value(block).map_err(|e| format!("{field}[{i}]: {e}"))?;
        match block {
            Block::Text { text } => out.text.push_str(&text),
            _ if !input => return Err("instructions accept only text.".into()),
            Block::Image { data, mime_type, resolution } => {
                if !matches!(
                    mime_type.as_str(),
                    "image/png" | "image/jpeg" | "image/webp" | "image/gif" | "image/bmp" | "image/tiff"
                ) {
                    return Err(format!("input[{i}]: unsupported image mime_type."));
                }
                let high = match resolution.as_deref() {
                    None | Some("low" | "medium") => false,
                    Some("high" | "ultra_high") => true,
                    _ => return Err(format!("input[{i}]: invalid image resolution.")),
                };
                if out.high_detail.replace(high).is_some_and(|previous| previous != high) {
                    return Err("All images must use the same Basal detail level.".into());
                }
                out.push_media("image", data)?;
            }
            Block::Audio { data, mime_type } => {
                if !matches!(mime_type.as_str(), "audio/wav" | "audio/flac" | "audio/ogg" | "audio/mp3" | "audio/mpeg")
                {
                    return Err(format!("input[{i}]: unsupported audio mime_type."));
                }
                out.push_media("audio", data)?;
            }
        }
    }
    if out.text.is_empty() && out.media.is_empty() {
        return Err(format!("{field} cannot be empty."));
    }
    Ok(out)
}

impl Content {
    fn push_media(&mut self, kind: &str, data: String) -> Result<(), String> {
        if !self.text.is_empty() {
            return Err("Place all inline media before the text in input. Basal uses a media prefix.".into());
        }
        if self.media.len() >= basal_core::media::MAX_ITEMS {
            return Err(format!("input supports up to {} media blocks.", basal_core::media::MAX_ITEMS));
        }
        if data.is_empty() || data.starts_with("data:") {
            return Err("Media data must be non-empty base64.".into());
        }
        let mut media = json!({"type":kind});
        media["data"] = data.into();
        self.media.push(media);
        Ok(())
    }
}

/// Native answers already use the confidence definition of Gemini Decision 1. Keep only the SDK fields.
fn decision(mut response: Value) -> Value {
    let mut answers = response["answers"].take();
    if let Some(answers) = answers.as_object_mut() {
        for answer in answers.values_mut().filter_map(Value::as_object_mut) {
            let noul = answer.get("type").is_some_and(|t| t == "noul");
            answer.retain(|key, _| {
                matches!(key.as_str(), "type" | "noul" | "confidence" | "choice" | "score" | "legend")
                    || (!noul && key == "probabilities")
            });
        }
    }
    let usage = &response["usage"];
    let input = usage["input_tokens"].as_u64().unwrap_or_default();
    let thoughts = usage["output_tokens"].as_u64().unwrap_or_default();
    let mut result =
        json!({"usage":{"total_input_tokens":input, "total_output_tokens":0, "total_tokens":input + thoughts}});
    result["answers"] = answers;
    if thoughts > 0 {
        result["usage"]["total_thought_tokens"] = thoughts.into();
    }
    // The engine reports a single soft-token count. Do not invent a split for mixed audio and images.
    let media = &usage["media"];
    let images = media["images"].as_u64().unwrap_or_default() > 0;
    let audio = media["audio"].as_u64().unwrap_or_default() > 0;
    if !(images && audio) {
        let tokens = media["media_tokens"].as_u64().unwrap_or_default();
        let mut counts = vec![json!({"modality":"text","tokens":input.saturating_sub(tokens)})];
        if images || audio {
            counts.push(json!({"modality":if images {"image"} else {"audio"}, "tokens":tokens}));
        }
        result["usage"]["input_tokens_by_modality"] = counts.into();
    }
    result
}
