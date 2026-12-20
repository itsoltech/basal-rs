//! Optional, process-local admission of background GPU work. Existing device gates still arbitrate active work.
//! Timers advance on observations and feeder checks, so recovery needs neither online traffic nor a timer task.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes, HttpBody};
use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use hyper::body::{Frame, SizeHint};
use serde::Serialize;
use serde_json::{json, Value};

pub(in crate::serve) const METRICS_PATH: &str = "/metrics/batches";
const CAPACITY: usize = 256;
const WINDOW: Duration = Duration::from_secs(5);
const COOLDOWN: Duration = Duration::from_secs(2);

pub(in crate::serve) struct Controller {
    measurements: Mutex<Measurements>,
    protect_metrics: bool,
}

#[derive(Default)]
struct Measurements {
    target: Duration,
    resume: Duration,
    /// Ordered by completion under the mutex, bounded by both age and count.
    samples: VecDeque<(Instant, Duration)>,
    above_target: usize,
    above_resume: usize,
    pause: Option<Pause>,
    totals: Totals,
}

#[derive(Clone, Copy)]
struct Pause {
    reason: &'static str,
    until: Instant,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Totals {
    successes: u64,
    over_target: u64,
    overloads: u64,
    server_errors: u64,
    client_errors: u64,
    cancelled: u64,
    cache_hits: u64,
    pauses: u64,
    resumes: u64,
    background_outputs: u64,
}

impl Measurements {
    fn remove_oldest(&mut self) {
        if let Some((_, latency)) = self.samples.pop_front() {
            self.above_target -= usize::from(latency > self.target);
            self.above_resume -= usize::from(latency > self.resume);
        }
    }

    fn refresh(&mut self, now: Instant, success: Option<Duration>) {
        while self.samples.front().is_some_and(|(at, _)| now.duration_since(*at) >= WINDOW) {
            self.remove_oldest();
        }
        // After an idle interval the first sample in the hysteresis band must not keep an old pause alive.
        let was_empty = self.samples.is_empty();
        let slow = success.is_some_and(|latency| latency > self.target);
        if let Some(latency) = success {
            if self.samples.len() == CAPACITY {
                self.remove_oldest();
            }
            self.samples.push_back((now, latency));
            self.above_target += usize::from(slow);
            self.above_resume += usize::from(latency > self.resume);
            self.totals.over_target += u64::from(slow);
        }
        // Nearest-rank p99 <= T iff at most floor(n/100) samples exceed T. Expiry alone can change this
        // threshold. Rechecking an old outlier must not restart the cooldown.
        let allowance = self.samples.len() / 100;
        if self.above_target > allowance && (self.pause.is_none() || slow) {
            self.pause_for(now, "p99");
        } else if self.pause.is_some_and(|p| now >= p.until) && (was_empty || self.above_resume <= allowance) {
            self.pause = None;
            self.totals.resumes += 1;
        }
    }

    fn pause_for(&mut self, now: Instant, reason: &'static str) {
        if self.pause.is_none() {
            self.totals.pauses += 1;
        }
        self.pause = Some(Pause { reason, until: now + COOLDOWN });
    }

    fn record(&mut self, outcome: Outcome, latency: Duration) {
        let now = Instant::now();
        self.refresh(now, matches!(outcome, Outcome::Success).then_some(latency));
        match outcome {
            Outcome::Success => self.totals.successes += 1,
            Outcome::Overload => {
                self.totals.overloads += 1;
                self.pause_for(now, "overload");
            }
            Outcome::ServerError => {
                self.totals.server_errors += 1;
                self.pause_for(now, "server_error");
            }
            Outcome::ClientError => self.totals.client_errors += 1,
            Outcome::Cancelled => self.totals.cancelled += 1,
            Outcome::CacheHit => self.totals.cache_hits += 1,
        }
    }
}

impl Controller {
    pub(in crate::serve) fn new(target_ms: u64, protect_metrics: bool) -> Arc<Self> {
        let target = Duration::from_millis(target_ms);
        let measurements = Measurements {
            target,
            resume: target * 9 / 10,
            samples: VecDeque::with_capacity(CAPACITY),
            ..Measurements::default()
        };
        Arc::new(Self { measurements: Mutex::new(measurements), protect_metrics })
    }

    fn lock(&self) -> MutexGuard<'_, Measurements> {
        self.measurements.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(in crate::serve) fn observe(&self) -> Observation<'_> {
        Observation { controller: self, started: Instant::now(), outcome: Outcome::Cancelled }
    }

    pub(super) fn paused(&self) -> bool {
        let mut state = self.lock();
        state.refresh(Instant::now(), None);
        state.pause.is_some()
    }

    pub(super) fn count_outputs(&self, outputs: usize) {
        self.lock().totals.background_outputs += outputs as u64;
    }

    pub(super) fn health(&self) -> Value {
        if self.protect_metrics {
            return json!({"state": state_name(self.paused())});
        }
        self.details()
    }

    fn details(&self) -> Value {
        let mut latencies = Vec::with_capacity(CAPACITY);
        let mut state = self.lock();
        let now = Instant::now();
        state.refresh(now, None);
        latencies.extend(state.samples.iter().map(|&(_, latency)| latency));
        let (target, resume, pause, totals) = (state.target, state.resume, state.pause, state.totals);
        drop(state);
        // Only a metrics read needs the actual percentile. Select on a bounded copy outside the critical section.
        let n = latencies.len();
        let p99 = (n > 0).then(|| latencies.select_nth_unstable(n - 1 - n / 100).1.as_secs_f64() * 1e3);
        let remaining = pause.map_or(Duration::ZERO, |p| p.until.saturating_duration_since(now));
        json!({
            "state": state_name(pause.is_some()),
            "reason": pause.map(|p| p.reason),
            "online_p99_ms": target.as_millis(),
            "resume_p99_ms": resume.as_secs_f64() * 1e3,
            "window_ms": WINDOW.as_millis(),
            "capacity": CAPACITY,
            "samples": n,
            "p99_ms": p99,
            "cooldown_ms": COOLDOWN.as_millis(),
            "cooldown_remaining_ms": remaining.as_nanos().div_ceil(1_000_000),
            "totals": totals,
        })
    }
}

fn state_name(paused: bool) -> &'static str {
    if paused {
        "paused"
    } else {
        "open"
    }
}

/// Installed only with protected metrics, under the same authorization scope as Prometheus.
pub(in crate::serve) async fn metrics(State(controller): State<Arc<Controller>>) -> impl IntoResponse {
    ([(header::CACHE_CONTROL, "no-store")], axum::Json(controller.details()))
}

#[derive(Clone, Copy)]
pub(in crate::serve) enum Outcome {
    Success,
    Overload,
    ServerError,
    ClientError,
    Cancelled,
    CacheHit,
}

/// One online request, including the case where the future is dropped before a response.
pub(in crate::serve) struct Observation<'a> {
    controller: &'a Controller,
    started: Instant,
    outcome: Outcome,
}

impl Observation<'_> {
    pub(in crate::serve) fn finish(mut self, outcome: Outcome) {
        self.outcome = outcome;
    }
}

impl Drop for Observation<'_> {
    fn drop(&mut self) {
        let latency = self.started.elapsed();
        self.controller.lock().record(self.outcome, latency);
    }
}

/// The UI, the cache or the handler can be the first to collect the request. Timestamp the end of that
/// original stream without reading ahead, copying bytes or interfering with the route's body limit.
struct TimedBody {
    inner: Body,
    received: Arc<OnceLock<Instant>>,
}

impl HttpBody for TimedBody {
    type Data = Bytes;
    type Error = axum::BoxError;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let frame = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(frame, Poll::Ready(None)) || self.inner.is_end_stream() {
            self.received.get_or_init(Instant::now);
        }
        // Body::new wraps the error back in axum::Error.
        frame.map_err(axum::Error::into_inner)
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

/// Only local inference routes, after authentication and before admission, cache lookup or decoding.
pub(in crate::serve) async fn observe_http(
    State((controller, local_chat)): State<(Arc<Controller>, bool)>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() != Method::POST || (!local_chat && request.uri().path() == "/v1/chat/completions") {
        return next.run(request).await;
    }
    let mut observation = controller.observe();
    let received = Arc::new(OnceLock::new());
    let request = request.map(|inner| Body::new(TimedBody { inner, received: Arc::clone(&received) }));
    let response = next.run(request).await;
    // Admission may refuse a request before reading the body. Its status still counts.
    if let Some(&started) = received.get() {
        observation.started = started;
    }
    let status = response.status();
    let outcome = if matches!(status.as_u16(), 429 | 529)
        || (status == StatusCode::SERVICE_UNAVAILABLE && response.headers().contains_key(header::RETRY_AFTER))
    {
        Outcome::Overload
    } else if status.is_server_error() {
        Outcome::ServerError
    } else if !status.is_success() {
        Outcome::ClientError
    } else if response.headers().get("x-basal-cache").is_some_and(|v| v == "hit") {
        Outcome::CacheHit
    } else {
        Outcome::Success
    };
    observation.finish(outcome);
    response
}
