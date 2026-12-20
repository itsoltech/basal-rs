//! Online decision log and request-level audit sample (basal 3.0.5). The join key preserves question order,
//! while the draw uses the older sorted hash. Hashing and log I/O never run on the model workers.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, ensure, Context, Result};
use axum::body::Bytes;
use axum::extract::Request;
use axum::http::HeaderValue;
use axum::middleware::Next;
use axum::response::Response;
use basal_core::pyjson;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, oneshot};

use super::{api::RequestLog, batches::config::hex, response_cache, JobPermits, LargeBodyPermit};

const ANSWER_FIELDS: &[&str] =
    &["type", "choice", "action", "selected", "tool", "tools", "probabilities", "confidence", "error", "code"];
const CASCADE_ANSWER_FIELDS: &[&str] = &["model", "level", "answered_by", "abstain", "automated", "routing_reason"];
const QUEUE_RECORDS: usize = 32;

tokio::task_local! {
    static REQUEST: RequestContext;
}

struct RequestContext {
    id: String,
    eligible: bool,
}

fn new_id() -> String {
    format!("req_{}", uuid::Uuid::new_v4().simple())
}

pub(super) fn current_id() -> String {
    REQUEST.try_with(|r| r.id.clone()).unwrap_or_else(|_| new_id())
}

/// Scope the ID to this HTTP future, including cache hits. In-process callers get a fresh ID in current_id.
pub(super) async fn request_id(request: Request, next: Next) -> Response {
    let id = request
        .headers()
        .get("x-request-id")
        .and_then(|h| h.to_str().ok())
        .filter(|s| {
            (1..=128).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._:-".contains(&c))
        })
        .map_or_else(new_id, str::to_owned);
    let header = HeaderValue::from_str(&id).expect("validated ASCII request id");
    let eligible = request.uri().path() == "/v1/basal" && !request.headers().contains_key("x-basal-replay");
    let mut response = REQUEST.scope(RequestContext { id, eligible }, next.run(request)).await;
    response.headers_mut().insert("x-request-id", header);
    response
}

struct Sample {
    rate: f64,
    inner: Sha256,
    outer: Sha256,
}

impl Sample {
    fn new(rate: f64, path: Option<&Path>) -> Result<Self> {
        ensure!(rate > 0.0 && rate <= 1.0, "--review-sample must be in (0, 1]");
        let bytes;
        let mut random = [0; 32];
        let key = if let Some(path) = path {
            bytes = std::fs::read(path).context("reading --review-secret")?;
            let key = bytes.trim_ascii();
            ensure!(key.len() >= 16, "--review-secret must contain at least 16 bytes");
            key
        } else {
            getrandom::fill(&mut random).map_err(|e| anyhow!("generating review secret: {e}"))?;
            &random
        };
        // RFC 2104 HMAC-SHA256. Keep just the two prehashed 64-byte pads for the lifetime of this server.
        let mut block = [0; 64];
        if key.len() > block.len() {
            block[..32].copy_from_slice(&Sha256::digest(key));
        } else {
            block[..key.len()].copy_from_slice(key);
        }
        Ok(Self {
            rate,
            inner: Sha256::new_with_prefix(block.map(|x| x ^ 0x36)),
            outer: Sha256::new_with_prefix(block.map(|x| x ^ 0x5c)),
        })
    }

    fn drawn(&self, id: &str, content: &str) -> bool {
        let inner = self.inner.clone().chain_update(id).chain_update([0]).chain_update(content).finalize();
        let digest = self.outer.clone().chain_update(inner).finalize();
        let prefix = u64::from_be_bytes(digest[..8].try_into().expect("SHA256 has 32 bytes"));
        prefix as f64 / ((1_u128 << 64) as f64) < self.rate
    }
}

fn body_id(v: &Value) -> &Value {
    match v {
        Value::String(_) => v,
        Value::Number(n) if !n.as_str().contains(['.', 'e', 'E']) => v,
        _ => &Value::Null,
    }
}

fn sha256(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

fn content_hash(body: &Value) -> String {
    let mut hash = Sha256::new_with_prefix(b"[");
    hash.update(pyjson::dumps_sorted(&body["state"]));
    hash.update(b", ");
    hash.update(pyjson::dumps_sorted(&body["questions"]));
    let images = body["media"].is_null();
    let items = if images { &body["images"] } else { &body["media"] };
    let items = items.as_array().map(Vec::as_slice).unwrap_or_default();
    if !items.is_empty() || body["lang"].as_str().is_some_and(|s| !s.is_empty()) {
        hash.update(b", [");
        for (i, m) in items.iter().enumerate() {
            if i != 0 {
                hash.update(b", ");
            }
            let data = if m.is_object() { &m[if images { "base64" } else { "data" }] } else { m };
            hash.update(b"\"");
            hash.update(sha256(data.as_str().unwrap_or_default().as_bytes()));
            hash.update(b"\"");
        }
        hash.update(b"], ");
        hash.update(pyjson::dumps_sorted(&body["lang"]));
    }
    hash.update(b"]");
    hex(&hash.finalize())
}

/// Python's compact separators, preserving insertion order and Python's float spelling. Write strings directly
/// into the digest so even a large state needs no second copy for the join key.
fn compact(hash: &mut Sha256, value: &Value) -> Result<()> {
    match value {
        Value::Object(map) => {
            hash.update(b"{");
            for (i, (key, v)) in map.iter().enumerate() {
                if i != 0 {
                    hash.update(b",");
                }
                serde_json::to_writer(&mut *hash, key)?;
                hash.update(b":");
                compact(hash, v)?;
            }
            hash.update(b"}");
        }
        Value::Array(values) => {
            hash.update(b"[");
            for (i, v) in values.iter().enumerate() {
                if i != 0 {
                    hash.update(b",");
                }
                compact(hash, v)?;
            }
            hash.update(b"]");
        }
        Value::Number(_) => hash.update(pyjson::dumps(value)),
        _ => serde_json::to_writer(hash, value)?,
    }
    Ok(())
}

fn signature_sha256(signature: &Value) -> Result<String> {
    let mut sorted = signature.clone();
    sorted.sort_all_objects();
    let mut hash = Sha256::new();
    compact(&mut hash, &sorted)?;
    Ok(hex(&hash.finalize()))
}

/// Hash the full policy once, before attaching the digest shared by discovery, responses and the log.
pub(super) fn cascade_signature(mut signature: Value) -> Result<Value> {
    ensure!(signature["mode"] == "cascade" && signature["version"] == 1, "invalid cascade signature");
    ensure!(signature.get("signature_sha256").is_none(), "cascade signature already has a digest");
    signature["signature_sha256"] = signature_sha256(&signature)?.into();
    Ok(signature)
}

fn serving(model: &str, signature: &Value) -> Result<Value> {
    if signature["mode"] == "cascade" {
        ensure!(signature["model"] == model, "cascade signature does not match alias {model}");
        let digest = signature["signature_sha256"].as_str().context("missing cascade signature digest")?;
        return Ok(json!({"v": 2, "model": model, "mode": "cascade", "signature_sha256": digest}));
    }
    let mut out = json!({"v": 2, "model": model, "signature_sha256": signature_sha256(signature)?});
    for field in ["revision", "model_content", "adapter", "mode", "layout", "orders", "calibration_sha256"] {
        out[field] = signature[field].clone();
    }
    if !signature["dual_reading"].is_null() {
        out["dual_reading"] = signature["dual_reading"].clone();
        out["prefix_calibration_sha256"] = signature["prefix_calibration_sha256"].clone();
    }
    Ok(out)
}

fn media_digest(text: &str) -> (String, u64) {
    let payload = if text.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("data:")) {
        text.split_once(',').map_or(text, |(_, payload)| payload)
    } else {
        text
    };
    let normalized;
    let payload = if payload.contains(['-', '_']) || payload.contains(char::is_whitespace) {
        normalized = payload
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| match c {
                '-' => '+',
                '_' => '/',
                c => c,
            })
            .collect::<String>();
        normalized.as_str()
    } else {
        payload
    };
    let engine = if payload.len().is_multiple_of(4) { &STANDARD } else { &STANDARD_NO_PAD };
    let mut decoded = base64::read::DecoderReader::new(payload.as_bytes(), engine);
    let mut hash = Sha256::new();
    match std::io::copy(&mut decoded, &mut hash) {
        Ok(n) if n <= basal_core::media::MAX_BYTES as u64 => (hex(&hash.finalize()), n),
        _ => (sha256(text.as_bytes()), text.len() as u64),
    }
}

fn stored_item(item: &Value, data_field: &str) -> Value {
    let mut out = Map::new();
    if data_field != "base64" {
        if let Some(fields) = item.as_object() {
            out.extend(
                fields
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "data" | "base64" | "data_base64"))
                    .map(|(k, v)| (k.clone(), v.clone())),
            );
        }
    }
    let data = if item.is_object() { &item[data_field] } else { item };
    let (digest, bytes) = media_digest(data.as_str().unwrap_or_default());
    out.insert("type".into(), if data_field == "data" { item["type"].clone() } else { "image".into() });
    out.insert("sha256".into(), digest.into());
    out.insert("bytes".into(), bytes.into());
    Value::Object(out)
}

/// Strip both native media and the TypeSafe asset transport before preparing either the join key or the log.
fn stored_field<'a>(name: &str, field: &'a Value) -> Cow<'a, Value> {
    match name {
        "media" | "images" => {
            let Some(items) = field.as_array() else { return Cow::Owned(Value::Null) };
            let data_field = if name == "images" { "base64" } else { "data" };
            Cow::Owned(Value::Array(items.iter().map(|item| stored_item(item, data_field)).collect()))
        }
        "assets" => {
            let Some(assets) = field.as_object() else { return Cow::Owned(Value::Null) };
            let out = assets.iter().map(|(k, v)| (k.clone(), stored_item(v, "data_base64"))).collect();
            Cow::Owned(Value::Object(out))
        }
        _ => Cow::Borrowed(field),
    }
}

fn request_fields(body: &Value, keep: bool) -> Result<(Value, Option<Value>)> {
    let Some(fields) = body.as_object() else { return Ok((Value::Null, None)) };
    let mut hash = Sha256::new_with_prefix(b"{");
    let mut first = true;
    let mut stored = keep.then(Map::new);
    for (name, field) in fields {
        let value = stored_field(name, field);
        if !matches!(name.as_str(), "id" | "group") {
            if !first {
                hash.update(b",");
            }
            first = false;
            serde_json::to_writer(&mut hash, name)?;
            hash.update(b":");
            compact(&mut hash, &value)?;
        }
        if let Some(stored) = &mut stored {
            stored.insert(name.clone(), value.into_owned());
        }
    }
    hash.update(b"}");
    Ok((format!("v2:{}", hex(&hash.finalize())).into(), stored.map(Value::Object)))
}

fn defer_actions(body: &Value) -> HashMap<String, String> {
    body["questions"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(name, q)| {
            if q["type"] != "act" {
                return None;
            }
            let action = q["defer_action"]
                .as_str()
                .filter(|s| !s.is_empty())
                .or_else(|| ["defer", "human"].into_iter().find(|&action| q["costs"].get(action).is_some()))?;
            Some((name.clone(), action.to_owned()))
        })
        .collect()
}

fn deferred(answer: &Value, action: Option<&String>) -> bool {
    if answer["abstain"] == true
        || answer["deferred"] == true
        || (answer["type"] == "act" && action.is_some_and(|s| answer["action"] == s.as_str()))
    {
        return true;
    }
    match &answer["automated"] {
        Value::Bool(v) => !v,
        Value::Object(flags) => flags.values().any(|v| *v == false) && !flags.values().any(|v| *v == true),
        _ => false,
    }
}

pub(super) struct Review {
    id: String,
    drawn: bool,
    actions: HashMap<String, String>,
    fields: Value,
    replayable_since: Option<Instant>,
    // Limit stored plaintext awaiting its write, even if the request has already left the model queue.
    large: Option<LargeBodyPermit>,
}

impl Review {
    /// A rank subrequest keeps its own request hashes and questions, but shares the client's audit draw and IDs.
    pub(super) fn inherit(&mut self, parent: &Self, part: Option<Value>) {
        self.id.clone_from(&parent.id);
        self.drawn = parent.drawn;
        if self.fields.is_object() {
            for name in ["id", "group", "review_sample"] {
                if let Some(v) = parent.fields.get(name) {
                    self.fields[name] = v.clone();
                }
            }
            if let Some(part) = part {
                self.fields["rank"] = part;
            }
        }
    }

    pub(super) fn mark(&self, response: &mut Value) {
        if !self.drawn {
            return;
        }
        let cascade = response["cascade"].is_object();
        if let Some(answers) = response.get_mut("answers").and_then(Value::as_object_mut) {
            for (name, answer) in answers {
                if (cascade && answer.get("error").is_some()) || deferred(answer, self.actions.get(name)) {
                    continue;
                }
                if let Some(fields) = answer.as_object_mut() {
                    let decision = fields.shift_remove("decision");
                    fields.insert("review".into(), true.into());
                    if let Some(d) = decision {
                        fields.insert("decision".into(), d);
                    }
                }
            }
        }
    }

    fn line(mut self, response: &Value, signatures: &HashMap<String, Value>) -> Result<Bytes> {
        let sampled = self.replayable_since.is_some();
        if let Some(started) = self.replayable_since {
            self.fields["migration_sample"] = true.into();
            self.fields["usage"] = json!({"latency_ms": started.elapsed().as_secs_f64() * 1000.0});
        }
        let model = response["model"].as_str().context("missing model in decision response")?;
        let serving = signatures.get(model).context("missing serving signature")?;
        self.fields["model"] = model.into();
        self.fields["serving"] = serving.clone();
        let cascade = serving["mode"] == "cascade";
        if cascade {
            let summary = &response["cascade"];
            ensure!(summary["signature_sha256"] == serving["signature_sha256"], "cascade signature mismatch");
            for field in ["version", "policy", "signature_sha256", "below", "review_below", "escalated", "human"] {
                self.fields["cascade"][field] = summary[field].clone();
            }
        }
        let rate = self.fields["review_sample"]["p"].as_f64().unwrap_or(0.0);
        let answers = response["answers"].as_object().context("decision response has no answers object")?;
        let mut logged = Map::new();
        for (name, answer) in answers {
            let Some(answer_fields) = answer.as_object() else {
                logged.insert(name.clone(), Value::Null);
                continue;
            };
            let cascade_error = cascade && answer_fields.contains_key("error");
            let mut fields: Map<_, _> = answer_fields
                .iter()
                .filter(|(k, _)| {
                    ANSWER_FIELDS.contains(&k.as_str())
                        || (sampled
                            && matches!(
                                k.as_str(),
                                "abstain" | "automated" | "deferred" | "decision" | "set_confidence" | "refused"
                            ))
                        || (cascade && !cascade_error && CASCADE_ANSWER_FIELDS.contains(&k.as_str()))
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            // The TypeSafe dialect serves only P(true). Preserve the implied binary propensity in the log.
            if !fields.contains_key("probabilities") && answer["type"] == "noul" {
                if let Some(p) = answer["noul"].as_f64() {
                    fields.insert("probabilities".into(), json!({"true": p, "false": 1.0 - p}));
                    fields.insert("confidence".into(), json!(p.max(1.0 - p)));
                }
            }
            if !cascade_error {
                let p = if deferred(answer, self.actions.get(name)) { 1.0 } else { rate };
                fields.insert("review_p".into(), p.into());
            }
            logged.insert(name.clone(), fields.into());
        }
        self.fields["answers"] = logged.into();
        Ok(Bytes::from(serde_json::to_vec(&self.fields)?.into_boxed_slice()))
    }
}

#[derive(Clone)]
pub(super) struct DecisionLog {
    tx: Option<mpsc::Sender<Record>>,
    sample: Option<Arc<Sample>>,
    log_requests: bool,
    migration: Option<Arc<Sample>>,
}

impl DecisionLog {
    /// Move the incoming body and its permits through the blocking pool. Cancellation does not release the
    /// permits until hashing finishes. With sampling alone skip the stored request and the ordered join key.
    pub(super) async fn hash_request(
        &self,
        body: Value,
        permits: JobPermits,
        arrived: Option<Instant>,
    ) -> Result<(Value, JobPermits, Review)> {
        let id = current_id();
        let sample = self.sample.clone();
        let logging = self.tx.is_some();
        let keep_all = self.log_requests;
        let migration = self.migration.clone();
        let since = arrived.filter(|_| REQUEST.try_with(|r| r.eligible).unwrap_or(false));
        tokio::task::spawn_blocking(move || {
            let content = content_hash(&body);
            let replayable_since = since
                .filter(|_| migration.is_some_and(|s| s.drawn(&id, &content)) && crate::migration::replayable(&body));
            let keep = keep_all || replayable_since.is_some();
            let own = body_id(&body["id"]);
            let drawn = sample.as_ref().is_some_and(|s| {
                let ident = match own {
                    Value::String(v) => v.as_str(),
                    Value::Number(n) if n.as_str() == "-0" => "0",
                    Value::Number(n) => n.as_str(),
                    _ => &id,
                };
                s.drawn(ident, &content)
            });
            let mut fields = Value::Null;
            if logging {
                let (key, request) = request_fields(&body, keep)?;
                fields = json!({"request_sha256":content,"request_key":key,"id":own,"group":body_id(&body["group"]),
                    "reviewed":null});
                if let Some(request) = request {
                    // Only direct, non-replay HTTP requests can be sent to a migration candidate.
                    // Other handlers also log transformed bodies that look like /v1/basal.
                    if since.is_some() {
                        fields["url"] = "/v1/basal".into();
                    }
                    fields["request"] = request;
                }
                if let Some(s) = &sample {
                    fields["review_sample"] = json!({"p":s.rate,"in":drawn});
                }
            }
            let hash = Review {
                id,
                drawn,
                actions: defer_actions(&body),
                fields,
                replayable_since,
                large: if keep { permits.large.clone() } else { None },
            };
            Ok((body, permits, hash))
        })
        .await
        .context("decision log request hashing worker stopped")?
    }

    pub(super) async fn record(&self, review: Review, mut response: Value) -> Result<Value> {
        review.mark(&mut response);
        if self.tx.is_none() {
            return Ok(response);
        }
        let (response, line) = self.submit(Event::Decision(Box::new(review), response)).await?;
        response_cache::remember(line);
        Ok(response)
    }

    /// Mark a possible late write only once capacity is reserved and immediately before sending.
    pub(super) async fn record_cascade(
        &self,
        review: Review,
        mut response: Value,
        on_send: impl FnOnce() -> Result<(), super::cascade::Failure>,
    ) -> Result<Value, super::cascade::Failure> {
        review.mark(&mut response);
        let Some(tx) = &self.tx else { return Ok(response) };
        let permit = tx.reserve().await.context("decision log writer stopped")?;
        let (reply, ack) = oneshot::channel();
        on_send()?;
        permit.send(Record { event: Event::Decision(Box::new(review), response), reply });
        let (response, _) = ack.await.context("decision log writer stopped before acknowledging the line")??;
        Ok(response)
    }

    pub(super) async fn replay(&self, line: Bytes) -> Result<()> {
        self.submit(Event::Replay(current_id(), line)).await?;
        Ok(())
    }

    async fn submit(&self, event: Event) -> Result<(Value, Bytes)> {
        let (reply, ack) = oneshot::channel();
        self.tx
            .as_ref()
            .context("decision log not enabled")?
            .send(Record { event, reply })
            .await
            .map_err(|_| anyhow!("decision log writer stopped"))?;
        ack.await.context("decision log writer stopped before acknowledging the line")?
    }
}

enum Event {
    Decision(Box<Review>, Value),
    Replay(String, Bytes),
}

struct Record {
    event: Event,
    reply: oneshot::Sender<Result<(Value, Bytes)>>,
}

/// Share a terminal writer failure across acknowledgements without flattening its source chain into text.
#[derive(Debug, Clone)]
struct WriterFailure(Arc<anyhow::Error>);

impl std::fmt::Display for WriterFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "decision log writer failed: {}", self.0)
    }
}

impl std::error::Error for WriterFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref().as_ref())
    }
}

pub(super) struct DecisionWriter {
    log: DecisionLog,
    thread: Option<JoinHandle<Result<()>>>,
}

impl DecisionWriter {
    pub(super) fn open(
        path: Option<&Path>,
        log_requests: RequestLog,
        review_sample: Option<f64>,
        review_secret: Option<&Path>,
        signatures: &HashMap<String, Value>,
    ) -> Result<Option<Self>> {
        ensure!(review_secret.is_none() || review_sample.is_some(), "--review-secret needs --review-sample");
        let sample = review_sample.map(|p| Sample::new(p, review_secret).map(Arc::new)).transpose()?;
        let migration = match log_requests {
            RequestLog::Migration(p) => Some(Arc::new(Sample::new(p, None)?)),
            _ => None,
        };
        let mut log =
            DecisionLog { tx: None, sample, log_requests: matches!(log_requests, RequestLog::All), migration };
        let Some(path) = path else {
            return Ok(review_sample.map(|_| Self { log, thread: None }));
        };
        let signatures = signatures.iter().map(|(k, v)| Ok((k.clone(), serving(k, v)?))).collect::<Result<_>>()?;
        let file = open_log(path).context("opening decision log")?;
        let (tx, mut rx) = mpsc::channel::<Record>(QUEUE_RECORDS);
        log.tx = Some(tx);
        let thread = std::thread::Builder::new()
            .name("decision-log".into())
            .spawn(move || {
                let mut writer = BufWriter::new(file);
                while let Some(record) = rx.blocking_recv() {
                    match write_record(&mut writer, record.event, &signatures).context("writing decision log") {
                        Ok(result) => {
                            let _ = record.reply.send(Ok(result));
                        }
                        Err(error) => {
                            let error = WriterFailure(Arc::new(error));
                            let _ = record.reply.send(Err(error.clone().into()));
                            while let Some(record) = rx.blocking_recv() {
                                let _ = record.reply.send(Err(error.clone().into()));
                            }
                            return Err(error.into());
                        }
                    }
                }
                writer.flush().context("flushing decision log at shutdown")
            })
            .context("starting decision log writer")?;
        Ok(Some(Self { log, thread: Some(thread) }))
    }

    pub(super) fn log(&self) -> DecisionLog {
        self.log.clone()
    }

    pub(super) fn finish(self) -> Result<()> {
        drop(self.log);
        if let Some(thread) = self.thread {
            thread.join().map_err(|_| anyhow!("decision log writer panicked"))??;
        }
        Ok(())
    }
}

fn open_log(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::other("expected a regular decision log file"));
        }
        if metadata.permissions().mode() & 0o077 != 0 {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
    }
    Ok(file)
}

/// Keep exactly the serialized invariant fields for cache replay. The per-call prefix always comes from a
/// validated request ID and the current clock. No second parse or duplication of large log lines on a hit.
fn write_record(writer: &mut impl Write, event: Event, signatures: &HashMap<String, Value>) -> Result<(Value, Bytes)> {
    let (id, response, line, hit, _large) = match event {
        Event::Decision(mut review, response) => {
            let id = std::mem::take(&mut review.id);
            // A cascade can time out while the writer still owns the request. Hold its permit through flush.
            let large = if response["cascade"].is_object() { review.large.take() } else { None };
            let line = review.line(&response, signatures)?;
            (id, response, line, false, large)
        }
        Event::Replay(id, line) => (id, Value::Null, line, true, None),
    };
    let fields = line.strip_prefix(b"{").context("decision record must be an object")?;
    let time = SystemTime::now().duration_since(UNIX_EPOCH).context("system clock is before Unix epoch")?;
    write!(writer, "{{\"ts\":{},\"request_id\":", time.as_secs_f64())?;
    serde_json::to_writer(&mut *writer, &id)?;
    if hit {
        writer.write_all(b",\"cache\":\"hit\"")?;
    }
    writer.write_all(b",")?;
    writer.write_all(fields)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok((response, line))
}
