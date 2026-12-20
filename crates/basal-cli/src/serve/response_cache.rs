//! HTTP response bytes for a single immutable set of served models. Mount inside authentication and request
//! admission, outside the decision handlers. A cache never outlives (or belongs to) another App.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{ensure, Result};
use axum::body::{to_bytes, Body, Bytes, HttpBody};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::{header, request::Parts, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::RequestExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    auth, batches::store::OwnerId, gemini, native, openai, ui::api::UiSession, App, BodyLimits, Dialect, DispatchError,
    Inflight, LargeBodyPermit, RequestModel, SystemOneDecodePermit, SystemOneDialect,
};

type Key = [u8; 32];

// As in basal.response_cache, allow for the digest, indices and entry metadata in addition to the payloads.
// This is an accounting budget, not an allocator's RSS. Body and line buffers have no spare Vec capacity.
const ENTRY_BYTES: usize = 256;

tokio::task_local! {
    static PENDING: RefCell<Option<Pending>>;
}

struct Pending {
    admission: Option<(Inflight, OwnedSemaphorePermit)>,
    limits: Option<BodyLimits>,
    remaining: usize,
    lines: Vec<Bytes>,
    skip: bool,
    misses: Option<Arc<AtomicU64>>,
}

impl Pending {
    // Lookup precedes model resolution. Count a physical miss once, even if ranking updates the limits.
    fn count_miss(&mut self) {
        if self.skip {
            return;
        }
        if let Some(misses) = self.misses.take() {
            misses.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // A request can fail validation or be cancelled before it sets body limits.
        self.count_miss();
    }
}

/// On a miss the handler takes over the same slot and job that covered the body read and cache lookup.
pub(super) fn take_admission() -> Option<(Inflight, OwnedSemaphorePermit)> {
    PENDING.try_with(|pending| pending.borrow_mut().as_mut()?.admission.take()).ok().flatten()
}

/// Called after taking admission. An explicit alias in the immutable routing table can never have a cached hit.
pub(super) fn bypass() {
    let _ = PENDING.try_with(|pending| {
        if let Some(p) = pending.borrow_mut().as_mut() {
            p.skip = true;
        }
    });
}

pub(super) fn remember_limits(limits: BodyLimits) {
    let _ = PENDING.try_with(|pending| {
        if let Some(p) = pending.borrow_mut().as_mut() {
            p.count_miss();
            p.limits = Some(limits);
        }
    });
}

/// The writer has already flushed the line. Save its invariant fields only for a cacheable HTTP miss.
pub(super) fn remember(line: Bytes) {
    let _ = PENDING.try_with(|pending| {
        let mut pending = pending.borrow_mut();
        if let Some(p) = pending.as_mut().filter(|p| !p.skip) {
            // Ranking can generate many subrequests. Discard all retained lines as soon as replay won't fit.
            if let Some(remaining) = p.remaining.checked_sub(line.len() + size_of::<Bytes>()) {
                p.remaining = remaining;
                p.lines.push(line);
            } else {
                *pending = None;
            }
        }
    });
}

#[derive(Clone)]
struct Cached {
    body: Bytes,
    lines: Arc<[Bytes]>,
    model: Option<Arc<str>>,
    decisions: Option<super::stats::DecisionCount>,
    limits: BodyLimits,
}

struct Entry {
    response: Cached,
    inserted: Instant,
    last_used: u64,
    size: usize,
}

#[derive(Default)]
struct StateData {
    entries: BTreeMap<Key, Entry>,
    // Exactly one index record per live key, including after any number of hits.
    lru: BTreeMap<u64, Key>,
    sequence: u64,
    bytes: usize,
    hits: u64,
    size_evictions: u64,
    ttl_evictions: u64,
}

impl StateData {
    fn remove(&mut self, key: &Key) {
        if let Some(old) = self.entries.remove(key) {
            self.bytes -= old.size;
            self.lru.remove(&old.last_used);
        }
    }
}

pub(super) struct ResponseCache {
    max_bytes: usize,
    ttl_s: f64,
    data: Mutex<StateData>,
    misses: Arc<AtomicU64>,
}

impl ResponseCache {
    pub(super) fn new(mb: Option<f64>, ttl: Option<f64>) -> Result<Option<Self>> {
        let Some(mb) = mb else {
            ensure!(ttl.is_none(), "--response-cache-ttl needs --response-cache-mb");
            return Ok(None);
        };
        let bytes = mb * 1048576.0;
        ensure!(bytes >= 1.0 && bytes < usize::MAX as f64, "--response-cache-mb must specify a positive byte budget");
        let ttl_s = ttl.unwrap_or(600.0);
        ensure!(ttl_s > 0.0 && ttl_s.is_finite(), "--response-cache-ttl must be positive and finite");
        Ok(Some(Self { max_bytes: bytes as usize, ttl_s, data: Mutex::default(), misses: Arc::default() }))
    }

    pub(super) fn metadata(&self) -> Value {
        json!({"max_bytes":self.max_bytes,"ttl_s":self.ttl_s})
    }

    fn get(&self, key: Key) -> Option<Cached> {
        let mut data = self.data.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let StateData { entries, lru, sequence, hits, .. } = &mut *data;
        if let Some(entry) = entries.get_mut(&key) {
            if entry.inserted.elapsed().as_secs_f64() < self.ttl_s {
                lru.remove(&entry.last_used);
                *sequence += 1;
                lru.insert(*sequence, key);
                entry.last_used = *sequence;
                *hits += 1;
                return Some(entry.response.clone());
            }
            data.remove(&key);
            data.ttl_evictions += 1;
        }
        None
    }

    async fn put(
        &self,
        key: Key,
        body: Bytes,
        mut pending: Pending,
        model: Option<Arc<str>>,
        decisions: Option<super::stats::DecisionCount>,
    ) {
        let Some(limits) = pending.limits else { return };
        let payload = body.len() + model.as_deref().map_or(0, str::len);
        if payload > pending.remaining {
            return;
        }
        let size = self.max_bytes - pending.remaining + payload;
        let response = Cached { body, lines: std::mem::take(&mut pending.lines).into(), model, limits, decisions };
        // A single large response may displace many small entries. Yield between short critical sections.
        loop {
            {
                let mut data = self.data.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                data.remove(&key);
                for _ in 0..64 {
                    if data.bytes <= self.max_bytes - size {
                        data.sequence += 1;
                        let last_used = data.sequence;
                        data.lru.insert(last_used, key);
                        data.entries.insert(key, Entry { response, size, last_used, inserted: Instant::now() });
                        data.bytes += size;
                        return;
                    }
                    let (_, &oldest) = data.lru.first_key_value().expect("nonzero bytes imply an entry");
                    data.remove(&oldest);
                    data.size_evictions += 1;
                }
            }
            tokio::task::yield_now().await;
        }
    }

    pub(super) fn append_metrics(&self, out: &mut String) {
        let data = self.data.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let misses = self.misses.load(Ordering::Relaxed);
        let (hits, count, bytes, size, ttl) =
            (data.hits, data.entries.len(), data.bytes, data.size_evictions, data.ttl_evictions);
        drop(data);
        out.push_str(&format!(
            "# TYPE basal_response_cache_hits_total counter\nbasal_response_cache_hits_total {hits}\n\
             # TYPE basal_response_cache_misses_total counter\nbasal_response_cache_misses_total {misses}\n\
             # TYPE basal_response_cache_entries gauge\nbasal_response_cache_entries {count}\n\
             # TYPE basal_response_cache_bytes gauge\nbasal_response_cache_bytes {bytes}\n\
             # TYPE basal_response_cache_evictions_total counter\n\
             basal_response_cache_evictions_total{{reason=\"size\"}} {size}\n\
             basal_response_cache_evictions_total{{reason=\"ttl\"}} {ttl}\n"
        ));
    }
}

/// Authentication runs first. OwnerId is shared across keys, so it only tells us whether authentication ran.
/// Do not store or forward a bearer value. A UI session has its own server-verified digest.
fn prefix(parts: &Parts) -> Option<Sha256> {
    let mut hash = Sha256::new();
    if let Some(session) = parts.extensions.get::<UiSession>() {
        hash.update(b"session");
        hash.update(session.id.0);
    } else if parts.extensions.get::<OwnerId>().is_some() {
        let token = auth::token(parts.uri.path(), &parts.headers)?;
        hash.update(b"key");
        hash.update(Sha256::digest(token.as_bytes()));
    } else {
        hash.update(b"shared");
    }
    hash.update(b"\0");
    hash.update(parts.uri.path());
    hash.update(b"\0");
    // A cached decision log also carries replay eligibility. Never share that
    // record between an original native call and a replay of the same body.
    if parts.uri.path() == "/v1/basal" {
        hash.update([u8::from(parts.headers.contains_key("x-basal-replay"))]);
    }
    // These headers can change validation or interpretation of identical body bytes on TypeSafe routes.
    for name in ["content-encoding", "typesafe-danger-zone-images"] {
        let values = parts.headers.get_all(name);
        hash.update(values.iter().count().to_le_bytes());
        for value in values {
            hash.update(value.len().to_le_bytes());
            hash.update(value.as_bytes());
        }
    }
    Some(hash)
}

async fn body_key(mut hash: Sha256, raw: Bytes, multipart: Option<HeaderValue>) -> Option<Key> {
    if let Some(content_type) = multipart {
        let mut request = Request::new(Body::from(raw));
        request.headers_mut().insert(header::CONTENT_TYPE, content_type);
        // The original Bytes extractor has already enforced this route's body limit.
        DefaultBodyLimit::disable().apply(&mut request);
        let mut form = Multipart::from_request(request, &()).await.ok()?;
        hash.update(b"\0multipart/form-data\0");
        while let Some(field) = form.next_field().await.ok()? {
            // A malformed part must go through the handler even if the remaining fields match.
            let headers = field.headers();
            let disposition =
                headers.get(header::CONTENT_DISPOSITION)?.as_bytes().split(|&b| b == b';').next()?.trim_ascii();
            if !disposition.eq_ignore_ascii_case(b"form-data")
                || (headers.contains_key(header::CONTENT_TYPE) && field.content_type().is_none())
            {
                return None;
            }
            for field in [field.name().unwrap_or_default(), field.content_type().unwrap_or_default()] {
                hash.update(field.len().to_le_bytes());
                hash.update(field);
            }
            let bytes = native::part_bytes(field).await.ok()?;
            hash.update(bytes.len().to_le_bytes());
            hash.update(bytes);
        }
    } else {
        hash.update(b"json\0");
        hash.update(raw);
    }
    Some(hash.finalize().into())
}

async fn key(
    parts: &Parts,
    raw: &Bytes,
    job: OwnedSemaphorePermit,
) -> Result<(Option<Key>, OwnedSemaphorePermit), tokio::task::JoinError> {
    let Some(mut hash) = prefix(parts) else { return Ok((None, job)) };
    let multipart = match parts.headers.get(header::CONTENT_TYPE) {
        Some(value) if native::is_multipart_type(value) => Some(value.clone()),
        Some(value) => {
            hash.update(value.len().to_le_bytes());
            hash.update(value);
            None
        }
        None => None,
    };
    if raw.len() <= 128 * 1024 {
        return Ok((body_key(hash, raw.clone(), multipart).await, job));
    }
    // Cancelled HTTP futures must not leave unbounded hashing jobs holding large buffers.
    let large = parts.extensions.get::<LargeBodyPermit>().cloned();
    let decoding = parts.extensions.get::<SystemOneDecodePermit>().cloned();
    let raw = raw.clone();
    tokio::task::spawn_blocking(move || {
        let _permits = (large, decoding);
        (tokio::runtime::Handle::current().block_on(body_key(hash, raw, multipart)), job)
    })
    .await
}

pub(super) async fn serve(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let Some(cache) = &app.response_cache else { return next.run(request).await };
    // Apply this handler's original limit before taking the body. Keep extensions, including admission permits,
    // on the request we pass to the handler without cloning authentication state.
    let (parts, body) = request.with_limited_body().into_parts();
    let openai = parts.uri.path() == "/v1/decisions";
    let gemini = parts.uri.path() == gemini::PATH;
    let typesafe = parts.uri.path() == "/v1/systemone" && matches!(app.systemone_dialect, SystemOneDialect::TypeSafe);
    let failure = |error: DispatchError| {
        if gemini {
            gemini::failure(error)
        } else if openai {
            error.openai_response()
        } else {
            error.response(if typesafe { Dialect::TypeSafe } else { Dialect::Upstream })
        }
    };
    let (slot, job) = match Inflight::admit(&app) {
        Ok(admission) => admission,
        Err(error) => return failure(error),
    };
    let internal = || {
        if gemini {
            gemini::error(StatusCode::INTERNAL_SERVER_ERROR, "Response cache error.")
        } else if openai {
            openai::Error::internal("response cache error").into_response()
        } else {
            super::error_body(
                if typesafe { Dialect::TypeSafe } else { Dialect::Upstream },
                basal_core::DecideError::Internal(anyhow::anyhow!("response cache error")),
            )
        }
    };
    let mut input = Request::new(body);
    DefaultBodyLimit::disable().apply(&mut input);
    let raw = match Bytes::from_request(input, &()).await {
        Ok(bytes) => bytes,
        Err(e) if gemini => return gemini::error(e.status(), &e.body_text()),
        Err(e) if openai => return openai::Error::body(e.status(), e.body_text()).into_response(),
        Err(e) => return e.into_response(),
    };
    let Ok((key, job)) = key(&parts, &raw, job).await else { return internal() };
    let label = parts.extensions.get::<RequestModel>().cloned();
    if let Some(hit) = key.and_then(|key| cache.get(key)) {
        drop(raw);
        if let (Some(label), Some(model)) = (label, hit.model) {
            let _ = label.0.set(model.to_string());
        }
        let _permits = match hit.limits.reserve(&app, job, parts.extensions.get::<LargeBodyPermit>().cloned()) {
            Ok(permits) => permits,
            Err(error) => return failure(error),
        };
        if let Some(log) = &app.decisions {
            for line in hit.lines.iter() {
                if log.replay(line.clone()).await.is_err() {
                    return internal();
                }
            }
        }
        let mut response =
            ([(header::CONTENT_TYPE.as_str(), "application/json"), ("x-basal-cache", "hit")], hit.body).into_response();
        if let Some(count) = hit.decisions {
            response.extensions_mut().insert(count);
        }
        return response;
    }
    let request = Request::from_parts(parts, raw.into());
    let pending = Pending {
        admission: Some((slot, job)),
        limits: None,
        remaining: cache.max_bytes.saturating_sub(ENTRY_BYTES),
        lines: Vec::new(),
        skip: false,
        misses: key.map(|_| Arc::clone(&cache.misses)),
    };
    let (mut response, pending) = PENDING
        .scope(RefCell::new(Some(pending)), async {
            let response = next.run(request).await;
            (response, PENDING.with(RefCell::take))
        })
        .await;
    let Some(key) = key else { return response };
    if response.status() != StatusCode::OK || pending.as_ref().is_some_and(|p| p.skip) {
        return response;
    }
    response.headers_mut().insert("x-basal-cache", HeaderValue::from_static("miss"));
    let Some(pending) = pending else { return response };
    if response.body().size_hint().lower() > pending.remaining as u64 {
        return response;
    }
    // Only buffered JSON handlers use this middleware. Serialize once and replay those exact bytes.
    let (parts, body) = response.into_parts();
    let Ok(bytes) = to_bytes(body, usize::MAX).await else { return internal() };
    let body = Bytes::from(Vec::from(bytes).into_boxed_slice());
    let model = label.and_then(|m| m.0.get().map(|s| Arc::from(s.as_str())));
    let decisions = parts.extensions.get::<super::stats::DecisionCount>().copied();
    cache.put(key, body.clone(), pending, model, decisions).await;
    Response::from_parts(parts, body.into())
}
