//! `basal serve`: HTTP server: POST /v1/systemone (TypeSafe System One), POST /v1/basal (upstream basal conventions),
//! POST /v1/decisions (OpenAI), POST /v1beta/decisions (Gemini), GET /v1/models, GET /health, opt-in GET /metrics
//! (Prometheus).
//!
//! One thread owns the GPU engine; HTTP handlers (tokio) send jobs to it over a channel. The scheduler plans arriving
//! requests (validation errors are answered at once), orders the waiting ones (`--schedule`: highest response ratio
//! next by default, or arrival order) and admits the first one and every other waiting request that fits
//! `max_batch_tokens` packed tokens. Idle requests start immediately. Selected Omni profiles briefly collect
//! returning clients after concurrent batches. Verified Nano Q8 CUDA can also limit short batches to a native tile.
//! `Engine::run_plans` executes the admitted requests together in each round. The budget counts shared prefixes
//! once on causal models and full prompt lengths on two-way models.
//! A request larger than the budget runs alone. Requests
//! whose client disconnected while waiting are dropped. More than `max_inflight` waiting or running requests are
//! refused with 529 (TypeSafe) or 503 (upstream) and `Retry-After: 1`.
//!
//! Long requests (`--long-tokens`, default 4096 packed tokens) go to a second lane: a second engine on the same GPU
//! sharing the weights, admitted the same way. The two lanes take turns on the GPU (`basal_core::gate`): when the
//! main lane has a batch, the long lane pauses after its current layer (once it has worked `--long-slice-ms`), the
//! main batch runs, and the long forward continues. Results do not depend on the lane or the pauses.
//!
//! Several models (`basal serve --config FILE`, [`crate::config`]) run in one process: each has its own engine,
//! queue and long lane, requests go to the model named in their `model` field (/v1/basal: the default model when the
//! field is missing). The engines of the models on one GPU (`device`) take turns on it through one gate, so short
//! batches of any of them go before long requests; models on different GPUs have separate gates and run at the same
//! time.
//!
//! A model may have replicas (`replica_devices`, CUDA): independent engines on distinct GPUs of one type under the one
//! model name, each with its own queue, scheduler, caches and long lane. A request goes to the available replica with
//! the fewest reserved (queued, planned, waiting or running) requests, ties in rotating order; the reservation lives in
//! the job until it is answered or dropped. The model-level metrics aggregate the replicas, the `basal_replica_*`
//! series split them.
//!
//! A model may instead be split by layers over several GPUs (`layer_split`, CUDA): one instance whose stages run one
//! after another, each on its GPU. It takes the gate of every GPU it uses, at most one at a time, so engines of other
//! models on one of those GPUs take turns with the stage there, and its long lane yields on every GPU.
//!
//! Timing headers (not part of the System One body): `x-basal-queue-ms` (arrival to the start of its batch),
//! `x-basal-compute-ms` (planning + forwards of its batch and its own optional isolated recheck),
//! `x-basal-batch-requests` (original batch size).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use basal_core::engine::{plan_response, RequestPlan};
use basal_core::gate::Gate;
use basal_core::pack::TrieSize;
use basal_core::request::Dialect;
use basal_core::{Backend, DecideError, DeviceHealth, Engine};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

pub(crate) mod api;
pub(crate) mod auth;
pub(crate) mod batches;
mod cascade;
mod chat;
mod decisions;
mod gemini;
mod http;
mod metrics;
mod native;
mod openai;
mod ranking;
pub(crate) mod recheck;
mod response_cache;
mod stats;
mod systemone;
pub(crate) mod telemetry;
pub(crate) mod ui;
use metrics::{LaneMetrics, Metrics, ReplicaMetrics, RequestModel};

pub(crate) const DEFAULT_MAX_LARGE_INFLIGHT: usize = 4;

/// Explicit dialect of /v1/systemone; never inferred from a request body.
#[derive(Clone, Copy, Debug, Default, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SystemOneDialect {
    #[default]
    #[value(name = "typesafe")]
    #[serde(rename = "typesafe")]
    TypeSafe,
    Upstream,
}

pub struct ServeOptions {
    pub(crate) routing: Option<crate::config::Routing>,
    pub(crate) api: api::Features,
    pub mcp: crate::mcp::Switch,
    pub systemone_dialect: SystemOneDialect,
    pub log_decisions: Option<std::path::PathBuf>,
    pub addr: SocketAddr,
    /// `release_date` of GET /v1/models (TypeSafe ModelMetadata; upstream reports its engine release date)
    pub release_date: String,
    /// Waiting + running requests of all models.
    pub max_inflight: usize,
    /// Large bodies and requests whose expanded input exceeds 128 KiB, across all models.
    pub max_large_inflight: usize,
    /// Model of /v1/basal requests without a "model" field (default: the first model).
    pub default_model: Option<String>,
    /// Least work of a long lane between two hand-overs of the GPU.
    pub long_slice_ms: u64,
    /// One log line per HTTP request.
    pub access_log: bool,
    /// Collect and expose Prometheus metrics; disabled by default.
    pub metrics: bool,
    /// The process database (`database:` or the local server database); `None` opens no database. Set whenever
    /// `batches` or `auth` is.
    pub(crate) database: Option<std::sync::Arc<crate::database::Database>>,
    /// Checked configuration; `None` opens no batch storage and creates no background workers.
    pub(crate) batches: Option<batches::config::BatchSettings>,
    /// API keys (`auth:` enabled); `None` checks no key. Needs `database`.
    pub(crate) auth: Option<auth::AuthConfig>,
    /// Browser UI (`ui:` enabled); `None` serves no `/ui` route. Accounts need `auth`.
    pub(crate) ui: Option<ui::UiSettings>,
    /// Memory probes of the served GPUs, by device ordinal, for the UI's server view (with `ui` and `auth`).
    pub(crate) gpu_probes: Vec<(usize, basal_gpu::GpuMemoryProbe)>,
}

/// One instance of a served model.
pub struct Replica<B: Backend> {
    pub engine: Engine<B>,
    /// GPU ordinals the engine was loaded on: one, or the stages of a layer split in order. Engines using the same
    /// ordinal share its gate.
    pub devices: Vec<usize>,
    /// How the main lane collects requests: the model profile's policy with the features of the engine's plan.
    pub scheduling: crate::models::SchedulingPolicy,
}

/// One served model: its instances and admission options.
pub struct ServedModel<B: Backend> {
    /// At least one; several are replicas of one model on distinct GPUs, routed by load.
    pub replicas: Vec<Replica<B>>,
    pub max_batch_tokens: usize,
    pub schedule: Schedule,
    /// Optional isolated second pass for near-threshold choices in shared online batches.
    pub recheck: Option<recheck::Recheck>,
    /// Requests above this many packed tokens run in a second lane that yields the GPU between layers (0 = one lane).
    pub long_tokens: usize,
    /// Captured before moving the online engine; hashing and CPU planning are independent of GPU execution.
    pub(crate) batch_profile: Option<batches::ModelProfile>,
    pub(crate) batch_qualification: batches::config::BackgroundQualification,
}

struct Timing {
    queue_ms: f64,
    compute_ms: f64,
    batch: usize,
}

type LargeBodyPermit = Arc<OwnedSemaphorePermit>;

#[derive(Clone)]
struct SystemOneDecodePermit(LargeBodyPermit);

type Reply = (std::result::Result<Value, DecideError>, Option<Timing>);

/// Keep queued or running work and its allocations bounded even after a client disconnects.
struct JobPermits {
    _job: OwnedSemaphorePermit,
    cascade: Option<Box<cascade::Slot>>,
    media: Option<OwnedSemaphorePermit>,
    large: Option<LargeBodyPermit>,
}

enum Submission {
    Direct { queued: Queued, native: bool },
    Rank { small: bool },
}

enum ReplyTo {
    Direct { tx: oneshot::Sender<Reply>, native: bool },
    Level(oneshot::Sender<(Value, JobPermits, Reply)>),
}

impl ReplyTo {
    fn is_closed(&self) -> bool {
        match self {
            Self::Direct { tx, .. } => tx.is_closed(),
            Self::Level(tx) => tx.is_closed(),
        }
    }
}

struct Job {
    /// A bounded screening or choice step eligible for one more FIFO pickup.
    small_rank: bool,
    body: Value,
    dialect: Dialect,
    arrived: Instant,
    reply: ReplyTo,
    _permits: JobPermits,
    /// This job counted on its replica (none for a single instance without metrics), until answered or dropped.
    load: Option<Reservation>,
    /// Announced before queueing on the selected replica; lives through every round and the long lane.
    online_demand: Option<basal_core::gate::OnlineDemand>,
    /// Waiting for admission in either online lane; also released if the handler disconnects.
    queued: Option<Queued>,
}

impl Job {
    /// Release the reservation, then reply: a client that sends its next request as soon as it has the answer finds
    /// the replica's count already lowered. The reply is lost when the client is gone.
    fn answer(self, reply: Reply) {
        let Self { reply: tx, load, online_demand, queued, .. } = self;
        drop(load);
        drop(online_demand);
        drop(queued);
        match tx {
            ReplyTo::Direct { tx, .. } => {
                let _ = tx.send(reply);
            }
            ReplyTo::Level(tx) => {
                let _ = tx.send((self.body, self._permits, reply));
            }
        }
    }
}

/// Jobs reserved on one replica: queued, planned, waiting or running. A replica group routes by it; with metrics it
/// also drives the replica's inflight gauge.
struct ReplicaLoad {
    jobs: AtomicUsize,
    metrics: Option<ReplicaMetrics>,
}

/// One job counted in its replica's [`ReplicaLoad`]. Owned by the job, so the count drops wherever the job ends:
/// answered (after its batch even when the client is gone, or on a planning error), skipped in admission because its
/// client is gone, refused by a stopped worker, or dropped with a worker's queue (end, shutdown, panic).
struct Reservation(Arc<ReplicaLoad>);

impl Reservation {
    fn new(load: &Arc<ReplicaLoad>) -> Self {
        load.jobs.fetch_add(1, Ordering::Relaxed);
        if let Some(m) = &load.metrics {
            m.reserve();
        }
        Self(load.clone())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.0.jobs.fetch_sub(1, Ordering::Relaxed);
        if let Some(m) = &self.0.metrics {
            m.release();
        }
    }
}

/// Queue of one instance of a model.
struct ReplicaRoute {
    tx: mpsc::UnboundedSender<Job>,
    /// GPU ordinals of the instance (one, or the stages of a layer split).
    devices: Vec<usize>,
    /// Device readiness reported by its engines (none when its backend does not report it).
    health: Vec<DeviceHealth>,
    /// Always set in a replica group; for a single instance only with metrics.
    load: Option<Arc<ReplicaLoad>>,
    /// Every gate of the instance, including all devices of a split.
    gates: Vec<Arc<Gate>>,
}

impl ReplicaRoute {
    /// Queue a job; a stopped worker hands it back untouched.
    fn submit(&self, mut job: Job) -> std::result::Result<(), Box<Job>> {
        job.online_demand = Some(basal_core::gate::OnlineDemand::register(self.gates.iter().cloned()));
        self.tx.send(job).map_err(|e| Box::new(e.0))?;
        if let Some(m) = self.load.as_ref().and_then(|l| l.metrics.as_ref()) {
            m.routed();
        }
        Ok(())
    }

    fn jobs(&self) -> usize {
        self.load.as_ref().map_or(0, |l| l.jobs.load(Ordering::Relaxed))
    }

    /// Why the instance takes no requests: its backend reported the device lost, or its main worker stopped (a stopped
    /// long lane is not counted: the main lane runs its requests). Not a check of the hardware: a CUDA backend reports
    /// `device_lost` only when the end of its own GPU work could not be confirmed (two failed synchronisations or
    /// context binds of that instance); a fatal CUDA error may leave the other GPUs of the process unusable too.
    fn unavailable(&self) -> Option<&'static str> {
        if self.health.iter().any(DeviceHealth::is_lost) {
            Some("device_lost")
        } else if self.tx.is_closed() {
            Some("worker_closed")
        } else {
            None
        }
    }

    fn available(&self) -> bool {
        self.unavailable().is_none()
    }
}

/// Queues of a served model.
enum Route {
    /// A single instance, used as without replicas: no availability check, no reservation unless metrics are on.
    One(ReplicaRoute),
    Group {
        replicas: Box<[ReplicaRoute]>,
        /// Start of the next least-loaded scan, advanced per request so ties rotate between replicas.
        next: AtomicUsize,
    },
}

impl Route {
    fn replicas(&self) -> &[ReplicaRoute] {
        match self {
            Self::One(r) => std::slice::from_ref(r),
            Self::Group { replicas, .. } => replicas,
        }
    }

    /// The job owns all permits once submitted, including for the ordinary questions in a rank request.
    async fn request(
        &self,
        body: Value,
        dialect: Dialect,
        arrived: Instant,
        permits: JobPermits,
        source: Submission,
    ) -> Result<Reply, DispatchError> {
        let (queued, small_rank, native) = match source {
            Submission::Direct { queued, native } => (Some(queued), false, native),
            Submission::Rank { small } => (None, small, false),
        };
        let (reply, rx) = oneshot::channel();
        let job = Job {
            small_rank,
            body,
            dialect,
            arrived,
            reply: ReplyTo::Direct { tx: reply, native },
            load: None,
            online_demand: None,
            queued,
            _permits: permits,
        };
        if !self.send(job) {
            return Err(DispatchError::Stopped);
        }
        rx.await.map_err(|_| DispatchError::Stopped)
    }

    /// Queue a job on an instance; false when none took it (the job and its reservation are then dropped). A group
    /// picks the available replica with the fewest reserved jobs; the pick and the reservation are separate steps, so
    /// concurrent requests may pick the same replica (the balance is approximate, the counts exact). A worker that
    /// stopped hands the job back before any work on it, which then goes to another replica, at most one try per
    /// replica. A job is never retried after it was queued.
    fn send(&self, mut job: Job) -> bool {
        match self {
            Self::One(r) => {
                job.load = r.load.as_ref().map(Reservation::new);
                r.submit(job).is_ok()
            }
            Self::Group { replicas, next } => {
                let start = next.fetch_add(1, Ordering::Relaxed);
                for _ in 0..replicas.len() {
                    let Some(r) = least_loaded(replicas, start) else { break };
                    job.load = r.load.as_ref().map(Reservation::new);
                    match r.submit(job) {
                        Ok(()) => return true,
                        Err(back) => {
                            job = *back;
                            job.load = None;
                        }
                    }
                }
                false
            }
        }
    }
}

/// The available replica with the fewest reserved jobs, scanning from `start` (the first of equal ones wins).
fn least_loaded(replicas: &[ReplicaRoute], start: usize) -> Option<&ReplicaRoute> {
    let n = replicas.len();
    let mut best: Option<(&ReplicaRoute, usize)> = None;
    for i in 0..n {
        let r = &replicas[start.wrapping_add(i) % n];
        if !r.available() {
            continue;
        }
        let jobs = r.jobs();
        if best.is_none_or(|(_, least)| jobs < least) {
            best = Some((r, jobs));
        }
    }
    best.map(|(r, _)| r)
}

struct App {
    routing: Option<cascade::Registry>,
    chat: Option<chat::Chat>,
    response_cache: Option<response_cache::ResponseCache>,
    capabilities: HashMap<String, Value>,
    rank_models: HashMap<String, basal_core::ranking::Settings>,
    rank_permits: Arc<Semaphore>,
    rank_max_candidates: usize,
    systemone_dialect: SystemOneDialect,
    decisions: Option<decisions::DecisionLog>,
    metrics: Option<Metrics>,
    /// Queues of every served model, by name.
    routes: HashMap<String, Route>,
    names: Vec<String>,
    model_metadata: Vec<Value>,
    large_bodies: Arc<Semaphore>,
    jobs: Arc<Semaphore>,
    media_requests: Arc<Semaphore>,
    decoders: Arc<Semaphore>,
    default_model: String,
    load: Arc<Mutex<LoadCounts>>,
    max_inflight: usize,
    release_date: String,
}

impl App {
    fn reserve_decoder(&self) -> Result<OwnedSemaphorePermit, DispatchError> {
        self.decoders.clone().try_acquire_owned().map_err(|_| {
            DispatchError::overloaded(
                "Too many System One requests decoding. Retry after a short delay.",
                "overloaded: too many requests decoding",
            )
        })
    }
}

/// Concrete MCP access to the same online dispatcher as the HTTP adapters.
#[derive(Clone)]
pub(crate) struct McpDispatch {
    app: Arc<App>,
    stop: tokio_util::sync::CancellationToken,
    adaptive: Option<Arc<batches::adaptive::Controller>>,
}

impl McpDispatch {
    pub(crate) fn model_names(&self) -> Vec<String> {
        let mut names = self.app.names.clone();
        names.sort();
        names
    }
    pub(crate) async fn decide(
        &self,
        body: Value,
        context: &rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<Value> {
        let parts =
            context.extensions.get::<axum::http::request::Parts>().context("MCP HTTP request context missing")?;
        let large = parts.extensions.get::<LargeBodyPermit>().cloned();
        let label = parts.extensions.get::<RequestModel>().cloned();
        // MCP metadata calls do not use the GPU. Observe each actual decision, including errors inside HTTP 200.
        let observation = self.adaptive.as_ref().map(|controller| controller.observe());
        tokio::select! {
            result = dispatch(self.app.clone(), body, Dialect::Upstream, Instant::now(), label, large) => {
                if let Some(observation) = observation {
                    use batches::adaptive::Outcome;
                    observation.finish(match &result {
                        Ok(_) => Outcome::Success,
                        Err(DispatchError::Overloaded { .. }) => Outcome::Overload,
                        Err(DispatchError::Stopped | DispatchError::Api(DecideError::Internal(_))) => Outcome::ServerError,
                        Err(DispatchError::Api(_)) => Outcome::ClientError,
                    });
                }
                result.map(|(value, _)| value).map_err(|error| anyhow::anyhow!(error.tool_message()))
            }
            _ = self.stop.cancelled() => anyhow::bail!("basal server shutting down"),
        }
    }
}

/// Order in which waiting requests are admitted to a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Schedule {
    /// Arrival order.
    Fifo,
    /// Highest response ratio next: (wait + estimated compute) / estimated compute, so short requests pass long
    /// ones and a long request moves up as it waits (no starvation).
    Hrrn,
}

/// A planned request awaiting batch admission.
struct Waiting {
    job: Job,
    plan: RequestPlan,
    /// Standalone packed tokens, unused (zero) for FIFO without a long lane.
    tokens: usize,
}

/// Admission of one lane: order of the waiting requests, budget, packed tokens per second of its recent batches
/// (exponential average, converts tokens to seconds for HRRN).
struct Lane {
    /// Actual execution lane, reported only when this replica has an active long lane.
    usage_lane: Option<&'static str>,
    recheck: Option<recheck::Recheck>,
    metrics: Option<LaneMetrics>,
    /// The UI's server view (with `ui` and `auth`).
    stats: Option<Arc<stats::LaneStats>>,
    schedule: Schedule,
    max_batch_tokens: usize,
    rate: f64,
    waiting: Vec<Waiting>,
}

// ABI 1 packs up to 256 CUDA columns. Changing the row count rebuilds its graph.
// Use stable pairs for short prompts, or a full group when each row fits in 64
// columns. Inspect every candidate, without changing HRRN or FIFO order.
fn edge_group(waiting: &[Waiting], rows: usize) -> usize {
    let mut count = 0;
    let mut width = 0;
    for request in waiting.iter().take(rows) {
        let [item] = request.plan.prepared.as_slice() else { break };
        let [order] = item.orders.as_slice() else { break };
        let len = order.input_ids.len();
        if len > 128 {
            break;
        }
        width = width.max(len);
        count += 1;
    }
    if count < 2 {
        usize::MAX
    } else if count == rows && width <= 64 {
        rows
    } else {
        2
    }
}

impl Lane {
    fn new(
        schedule: Schedule,
        max_batch_tokens: usize,
        recheck: Option<recheck::Recheck>,
        metrics: Option<LaneMetrics>,
        stats: Option<Arc<stats::LaneStats>>,
    ) -> Self {
        Self {
            usage_lane: None,
            recheck,
            metrics,
            stats,
            schedule,
            max_batch_tokens,
            rate: 3000.0,
            waiting: Vec::new(),
        }
    }

    /// Take the next batch: the first waiting request in schedule order always, then every other one that still fits
    /// the budget (packed tokens of the batch, a state shared by several requests counted once).
    fn admit(&mut self, start: Instant, edge_rows: Option<usize>) -> (Vec<(Job, RequestPlan)>, usize) {
        self.waiting.retain(|w| !w.job.reply.is_closed()); // clients gone (their handlers were dropped)
        let (batch, tokens) = self.take(start, edge_rows);
        if let Some(metrics) = &self.metrics {
            metrics.waiting(self.waiting.len());
        }
        if let Some(stats) = &self.stats {
            stats.waiting(self.waiting.len());
        }
        (batch, tokens)
    }

    fn take(&mut self, start: Instant, edge_rows: Option<usize>) -> (Vec<(Job, RequestPlan)>, usize) {
        if self.schedule == Schedule::Hrrn {
            let rate = self.rate;
            let ratio = |w: &Waiting| (start - w.job.arrived).as_secs_f64() * rate / w.tokens as f64;
            self.waiting.sort_by(|a, b| ratio(b).total_cmp(&ratio(a)));
        }
        let limit = edge_rows.map_or(usize::MAX, |rows| edge_group(&self.waiting, rows));
        let mut batch = Vec::new();
        let mut size = TrieSize::default();
        let mut rest = Vec::with_capacity(self.waiting.len());
        for mut w in self.waiting.drain(..) {
            if batch.is_empty()
                || (batch.len() < limit && size.tokens + size.plan_growth(&w.plan) <= self.max_batch_tokens)
            {
                size.insert_plan(&w.plan);
                // Both lanes leave queued only on admission, after planning and any long-lane handoff.
                drop(w.job.queued.take());
                batch.push((w.job, w.plan));
            } else {
                rest.push(w);
            }
        }
        self.waiting = rest;
        (batch, size.tokens)
    }

    /// Run a batch and answer its requests.
    fn run<B: Backend>(
        &mut self,
        engine: &mut Engine<B>,
        batch: Vec<(Job, RequestPlan)>,
        tokens: usize,
        start: Instant,
    ) {
        let plans: Vec<&RequestPlan> = batch.iter().map(|(_, p)| p).collect();
        let result = engine.run_plans(&plans);
        let compute_ms = start.elapsed().as_secs_f64() * 1e3;
        let n = batch.len();
        let ok = result.is_ok();
        let recheck = self.recheck.filter(|_| ok && n > 1 && recheck::shared(&plans));
        // Keep queue times only when the final batch duration may include additional forwards.
        let deferred_metrics = self.metrics.as_ref().and_then(|metrics| {
            let times = batch.iter().map(|(job, _)| start - job.arrived);
            if recheck.is_some() {
                Some((metrics, times.collect::<Vec<_>>()))
            } else {
                metrics.batch(compute_ms / 1e3, ok, times);
                None
            }
        });
        let queued: std::time::Duration = if self.stats.is_some() {
            batch.iter().map(|(job, _)| start - job.arrived).sum()
        } else {
            Default::default()
        };
        let mut batch_ms = compute_ms;
        let mut usage = (0, 0);
        match result {
            Ok(outs) => {
                let mut answer = |job: Job, mut resp: Result<Value, DecideError>, compute_ms| {
                    // Input validation is already complete for native review questions.
                    if matches!(job.reply, ReplyTo::Level(_)) && matches!(resp, Err(DecideError::Validation(_))) {
                        resp = resp.map_err(|e| {
                            DecideError::Internal(anyhow::Error::new(e).context("invalid cascade readout"))
                        });
                    }
                    if let (Some(lane), Ok(response)) = (self.usage_lane, &mut resp) {
                        response["usage"]["lane"] = lane.into();
                    }
                    if let (Some(metrics), Ok(v)) = (&self.metrics, &resp) {
                        metrics.usage(v);
                    }
                    if let (Some(_), Ok(v)) = (&self.stats, &resp) {
                        usage.0 += v["usage"]["input_tokens"].as_u64().unwrap_or(0);
                        usage.1 += v["usage"]["questions"].as_u64().unwrap_or(0);
                    }
                    let queue_ms = (start - job.arrived).as_secs_f64() * 1e3;
                    job.answer((resp, Some(Timing { queue_ms, compute_ms, batch: n })));
                };
                // Return unaffected replies before starting any isolated work. Keep the original
                // permits and reservation with each pending plan, discarding its first readout.
                let mut pending = Vec::new();
                for ((job, plan), out) in batch.into_iter().zip(outs) {
                    let resp = plan_response(&engine.manifest.name, &plan, &out);
                    drop(out);
                    if recheck.is_some_and(|check| check.needed(&job.reply, &plan, &resp)) {
                        pending.push((job, plan));
                        continue;
                    }
                    drop(plan);
                    answer(job, resp, compute_ms);
                }
                for (job, plan) in pending {
                    if job.reply.is_closed() {
                        continue;
                    }
                    let (resp, ms) = recheck::run(engine, &plan);
                    batch_ms += ms;
                    drop(plan);
                    answer(job, resp, compute_ms + ms);
                }
            }
            Err(e) => {
                crate::warn!("batch of {n} failed: {e:#}");
                let error: Arc<dyn std::error::Error + Send + Sync> = e.into_boxed_dyn_error().into();
                for (job, plan) in batch {
                    drop(plan);
                    job.answer((Err(DecideError::Internal(anyhow::Error::new(error.clone()))), None));
                }
            }
        }
        if let Some((metrics, times)) = deferred_metrics {
            metrics.batch(batch_ms / 1e3, ok, times.into_iter());
        }
        if batch_ms > 1.0 {
            self.rate = 0.8 * self.rate + 0.2 * (tokens as f64 / (batch_ms / 1e3));
        }
        if let Some(stats) = &self.stats {
            stats.batch(batch_ms / 1e3, ok, n, queued, usage, engine.backend.cache_stats());
        }
    }
}

/// GPU thread of the main lane: plan arriving requests (validation errors are answered at once), pass requests above
/// `long_tokens` packed tokens to the long lane (when there is one), admit, run, answer.
fn scheduler<B: Backend>(
    mut engine: Engine<B>,
    mut rx: mpsc::UnboundedReceiver<Job>,
    mut lane: Lane,
    long: Option<(std::sync::mpsc::Sender<Waiting>, usize)>,
    scheduling: crate::models::SchedulingPolicy,
) {
    // `CoalesceReturning` (a profile policy, resolved with the engine's plan): a model idle for at least `idle` still
    // starts immediately; after a concurrent batch, collect its returning clients for at most `window`, avoiding
    // repeated 1+(N-1) forwards. This runs on the dedicated GPU thread, never on a Tokio executor worker.
    use crate::models::{PlanFeature, SchedulingPolicy};
    let (coalesce, edge_rows) = match scheduling {
        SchedulingPolicy::CoalesceReturning { window, idle, requires } => {
            let rows = match requires {
                // chunks_with_budget rounds 3–4 short rows up to 4 × 128.
                PlanFeature::EdgeCuda { rows } if lane.max_batch_tokens >= 512 => Some(rows),
                PlanFeature::EdgeCuda { .. } if lane.max_batch_tokens >= 256 => Some(2),
                _ => None,
            };
            (Some((window, idle)), rows)
        }
        SchedulingPolicy::Immediate => (None, None),
    };
    let mut concurrent = false;
    let mut deferred = None;
    loop {
        let mut arrived: Vec<Job> = Vec::new();
        let wait_start = Instant::now();
        let had_backlog = !lane.waiting.is_empty();
        if let Some(job) = deferred.take() {
            arrived.push(job);
        } else if lane.waiting.is_empty() {
            match rx.blocking_recv() {
                Some(j) => arrived.push(j),
                None => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            arrived.push(j);
        }
        if let Some((window, _)) =
            coalesce.filter(|&(_, idle)| !had_backlog && concurrent && wait_start.elapsed() < idle)
        {
            let until = Instant::now() + window;
            // For a verified Edge pack, release the pair as soon as both clients arrive.
            while (edge_rows.is_none() || arrived.len() < 2) && Instant::now() < until {
                match rx.try_recv() {
                    Ok(job) => arrived.push(job),
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        std::thread::sleep(
                            until.saturating_duration_since(Instant::now()).min(std::time::Duration::from_micros(100)),
                        );
                    }
                }
            }
        }
        // Poll lazily after planning the initial jobs. More small rank steps may now be
        // ready, even from other sessions. Never wait or pass an unrelated FIFO request.
        const RANK_EXTRA_JOBS: usize = 8;
        let extend_rank = !had_backlog
            && lane.schedule == Schedule::Fifo
            && coalesce.is_none()
            && arrived.iter().all(|job| job.small_rank);
        let limit = if extend_rank { RANK_EXTRA_JOBS } else { 0 };
        let extra = (0..limit).map_while(|_| {
            let job = rx.try_recv().ok()?;
            if job.small_rank {
                Some(job)
            } else {
                deferred = Some(job);
                None
            }
        });
        for job in arrived.into_iter().chain(extra) {
            if job.reply.is_closed() {
                continue;
            }
            let phase_start = basal_gpu::DiagnosticOverrides::process().phase_timing().then(Instant::now);
            let planned = match &job._permits.cascade {
                Some(slot) => engine.plan_upstream_with_limit(&job.body, slot.max_options),
                None => engine.plan_request_as(&job.body, job.dialect),
            };
            if let Some(start) = phase_start {
                eprintln!(
                    "{}",
                    json!({"cpu_planning":true,"elapsed_ms":start.elapsed().as_secs_f64()*1000.0,
                    "ok":planned.is_ok()})
                );
            }
            match planned {
                Ok(plan) => {
                    // FIFO admission counts shared tokens in Lane::take. Only HRRN and
                    // the long-lane cutoff need a standalone size for this request.
                    let tokens = if lane.schedule == Schedule::Hrrn || long.is_some() {
                        TrieSize::default().plan_growth(&plan).max(1)
                    } else {
                        0
                    };
                    let w = Waiting { job, plan, tokens };
                    match &long {
                        Some((tx, limit)) if w.tokens > *limit => {
                            if let Err(e) = tx.send(w) {
                                lane.waiting.push(e.0); // the long lane stopped: run it here
                            }
                        }
                        _ => lane.waiting.push(w),
                    }
                }
                Err(e) => job.answer((Err(e), None)),
            }
        }
        let start = Instant::now();
        let (batch, tokens) = lane.admit(start, edge_rows);
        let n = batch.len();
        if n > 0 {
            lane.run(&mut engine, batch, tokens, start);
        }
        // Two clients can otherwise alternate singletons indefinitely. Pending work
        // after a forward is evidence of concurrency even for a batch of one.
        concurrent = n > 1 || (edge_rows.is_some() && n == 1 && !rx.is_empty());
    }
}

/// GPU thread of the long lane: planned requests from the main lane, run between layers of which the main lane may
/// take the GPU (`Gate`).
fn long_lane<B: Backend>(mut engine: Engine<B>, rx: std::sync::mpsc::Receiver<Waiting>, mut lane: Lane) {
    loop {
        if lane.waiting.is_empty() {
            match rx.recv() {
                Ok(w) => lane.waiting.push(w),
                Err(_) => return,
            }
        }
        while let Ok(w) = rx.try_recv() {
            lane.waiting.push(w);
        }
        let start = Instant::now();
        let (batch, tokens) = lane.admit(start, None);
        if !batch.is_empty() {
            lane.run(&mut engine, batch, tokens, start);
        }
    }
}

fn error_response(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

/// TypeSafe System One endpoint. A body that is not JSON is a 422 `json_invalid` error, as in the TypeSafe API
/// (with any content type).
async fn systemone(
    State(app): State<Arc<App>>,
    label: Option<Extension<RequestModel>>,
    large: Option<Extension<LargeBodyPermit>>,
    Extension(SystemOneDecodePermit(decoding)): Extension<SystemOneDecodePermit>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let arrived = Instant::now();
    let large = large.map(|Extension(permit)| permit);
    match systemone::decode(body, headers, systemone::Permits::new(large.clone(), decoding)).await {
        Ok(v) => decide(app, v, Dialect::TypeSafe, arrived, label.map(|Extension(l)| l), large).await,
        Err(error) => error.response(),
    }
}

/// TypeSafe `json_invalid` error: location `["body", character offset]`, the decoder message in `ctx.error`.
fn json_invalid(body: &[u8], e: &serde_json::Error) -> Value {
    let text = String::from_utf8_lossy(body);
    // serde_json counts lines from 1 and columns (bytes) from 1; line 0 is an error before any input
    let pos = if e.line() == 0 {
        0
    } else {
        let line_start: usize = text.split_inclusive('\n').take(e.line() - 1).map(str::len).sum();
        let byte = (line_start + e.column().saturating_sub(1)).min(text.len());
        text.char_indices().take_while(|(i, _)| *i < byte).count()
    };
    let msg = e.to_string();
    let msg = msg.split(" at line ").next().unwrap_or(&msg);
    let mut chars = msg.chars();
    let msg = chars.next().map(|c| c.to_uppercase().chain(chars).collect::<String>()).unwrap_or_default();
    json!({"detail": [{"type": "json_invalid", "loc": ["body", pos], "msg": "JSON decode error", "input": {},
                       "ctx": {"error": msg}}]})
}

/// Upstream-compatible endpoint (`Server.decide` conventions): 422 for invalid requests, 503 for recognized OOM,
/// 503 for overload and 500 for other engine failures.
async fn basal(
    State(app): State<Arc<App>>,
    label: Option<Extension<RequestModel>>,
    large: Option<Extension<LargeBodyPermit>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let arrived = Instant::now();
    let large = large.map(|Extension(permit)| permit);
    let input = cascade::Input { arrived, bytes: body.len(), multipart: native::is_multipart(&headers) };
    let label = label.map(|Extension(l)| l);
    match native::decode(&app, body, headers, input.multipart, large.clone()).await {
        Ok(v) => {
            if let Some(routing) = &app.routing {
                if let Some(policy) = v["model"].as_str().and_then(|name| routing.get(name)) {
                    return routing.handle(&app, policy, v, input, label, large).await;
                }
            }
            decide(app, v, Dialect::Upstream, arrived, label, large).await
        }
        Err(response) => response,
    }
}

/// A coherent health snapshot across all online models and lanes. Durable background batches do not enter here.
#[derive(Default)]
struct LoadCounts {
    inflight: usize,
    queued: usize,
}

/// The handler and job share a waiting flag. All accesses to it are under `counts`, so admission, worker drops and
/// handler cancellation can release the same queued count exactly once. No lock spans planning, GPU work or await.
struct RequestLoad {
    counts: Arc<Mutex<LoadCounts>>,
    queued: AtomicBool,
}

impl RequestLoad {
    fn clear_queue(&self, counts: &mut LoadCounts) {
        if self.queued.swap(false, Ordering::Relaxed) {
            counts.queued -= 1;
        }
    }
}

/// One slot of `App::load`, released when the engine's reply arrives, on an early answer, or when the handler is
/// dropped (client disconnect).
struct Inflight(Arc<RequestLoad>);

impl Inflight {
    /// Reserve a client slot and a job together. A worker can still own the latter after a disconnect.
    fn admit(app: &App) -> Result<(Self, OwnedSemaphorePermit), DispatchError> {
        let mut total = app.load.lock().unwrap_or_else(|e| e.into_inner());
        if total.inflight >= app.max_inflight {
            return Err(DispatchError::overloaded(
                "Too many requests in flight. Retry after a short delay.",
                "overloaded: too many requests in flight",
            ));
        }
        let job = app.jobs.clone().try_acquire_owned().map_err(|_| {
            DispatchError::overloaded(
                "Too many queued or running requests. Retry after a short delay.",
                "overloaded: too many queued or running requests",
            )
        })?;
        total.inflight += 1;
        drop(total);
        Ok((Self(Arc::new(RequestLoad { counts: app.load.clone(), queued: AtomicBool::new(false) })), job))
    }

    fn queue(&self) -> Queued {
        let mut counts = self.0.counts.lock().unwrap_or_else(|e| e.into_inner());
        self.0.queued.store(true, Ordering::Relaxed);
        counts.queued += 1;
        Queued(self.0.clone())
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        let mut counts = self.0.counts.lock().unwrap_or_else(|e| e.into_inner());
        self.0.clear_queue(&mut counts);
        counts.inflight -= 1;
    }
}

/// Lives with a waiting job, including planning, the long-lane channel, and stopped/panicked workers' queues.
struct Queued(Arc<RequestLoad>);

impl Drop for Queued {
    fn drop(&mut self) {
        let mut counts = self.0.counts.lock().unwrap_or_else(|e| e.into_inner());
        self.0.clear_queue(&mut counts);
    }
}

async fn decide(
    app: Arc<App>,
    body: Value,
    dialect: Dialect,
    arrived: Instant,
    label: Option<RequestModel>,
    large: Option<LargeBodyPermit>,
) -> Response {
    match dispatch_inner(app, body, dialect, arrived, label, large, true).await {
        Ok((value, timing)) => (StatusCode::OK, timing_headers(timing), stats::counted_json(value)).into_response(),
        Err(error) => error.response(dialect),
    }
}

fn timing_headers(timing: Option<Timing>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Some(t) = timing {
        for (k, v) in [
            ("x-basal-queue-ms", format!("{:.3}", t.queue_ms)),
            ("x-basal-compute-ms", format!("{:.3}", t.compute_ms)),
            ("x-basal-batch-requests", t.batch.to_string()),
        ] {
            headers.insert(k, HeaderValue::from_str(&v).expect("numeric timing header"));
        }
    }
    headers
}

/// OpenAI Decisions API endpoint: the request is translated to a TypeSafe System One body and answered by the same
/// dispatch; errors use the OpenAI envelope. Bodies over 2 MiB are parsed and translated on the blocking pool.
async fn openai_decisions(
    State(app): State<Arc<App>>,
    label: Option<Extension<RequestModel>>,
    large: Option<Extension<LargeBodyPermit>>,
    Extension(SystemOneDecodePermit(decoding)): Extension<SystemOneDecodePermit>,
    body: std::result::Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let arrived = Instant::now();
    let large = large.map(|Extension(permit)| permit);
    let body = match body {
        Ok(body) => body,
        Err(e) => return openai::Error::body(e.status(), e.body_text()).into_response(),
    };
    let permits = (large.clone(), decoding);
    let blocking = body.len() > 2 * 1024 * 1024;
    let translate = move || {
        // A blocking decoder continues after handler cancellation; retain its allocation permits until it exits.
        let _permits = permits;
        let body = serde_json::from_slice(&body).map_err(|e| openai::Error::json(&e))?;
        openai::translate(body)
    };
    let translated = if blocking {
        tokio::task::spawn_blocking(translate)
            .await
            .unwrap_or_else(|e| Err(openai::Error::internal(format!("JSON decode worker failed: {e}"))))
    } else {
        translate()
    };
    let openai::Translated { body, model, answers } = match translated {
        Ok(t) => t,
        Err(error) => return error.into_response(),
    };
    if !app.routes.contains_key(&model) {
        return openai::Error::unknown_model(&model).into_response();
    }
    match dispatch(app, body, Dialect::TypeSafe, arrived, label.map(|Extension(l)| l), large).await {
        Ok((value, timing)) => match answers.decision(&value, model) {
            Ok(decision) => (StatusCode::OK, timing_headers(timing), stats::counted_json(decision)).into_response(),
            Err(error) => error.into_response(),
        },
        Err(error) => error.openai_response(),
    }
}

/// Shared online result retains API causes until the transport maps them.
enum DispatchError {
    Api(DecideError),
    Overloaded { typesafe: &'static str, upstream: &'static str },
    Stopped,
}

impl DispatchError {
    fn overloaded(typesafe: &'static str, upstream: &'static str) -> Self {
        Self::Overloaded { typesafe, upstream }
    }

    fn openai_response(self) -> Response {
        match self {
            Self::Api(e) => openai::Error::decide(e),
            Self::Overloaded { typesafe, .. } => openai::Error::overloaded(typesafe),
            Self::Stopped => openai::Error::internal("engine stopped"),
        }
        .into_response()
    }

    fn response(self, dialect: Dialect) -> Response {
        match self {
            Self::Api(error) => error_body(dialect, error),
            Self::Overloaded { typesafe, upstream } => overloaded(dialect, typesafe, upstream),
            Self::Stopped => error_body(dialect, DecideError::Internal(anyhow::anyhow!("engine stopped"))),
        }
    }

    fn tool_message(self) -> String {
        match self {
            Self::Api(error) => {
                let (status, body) = error_parts(Dialect::Upstream, error);
                format!("basal server {}: {}", status.as_u16(), body["error"].as_str().unwrap_or("decision failed"))
            }
            Self::Overloaded { upstream, .. } => format!("basal server 503: {upstream}; Retry-After: 1"),
            Self::Stopped => "basal server 500: engine stopped".into(),
        }
    }
}

const LARGE_INPUT_BYTES: usize = 128 * 1024;

/// Cached alongside a response so hits obey the same limits without parsing or expanding the request again.
#[derive(Clone, Copy)]
struct BodyLimits {
    expanded: bool,
    media: bool,
}

impl BodyLimits {
    fn reserve_large(app: &App, large: &mut Option<LargeBodyPermit>) -> Result<(), DispatchError> {
        if large.is_none() {
            let permit = app.large_bodies.clone().try_acquire_owned().map_err(|_| {
                DispatchError::overloaded(
                    "Too many expanded requests in flight. Retry after a short delay.",
                    "overloaded: too many expanded requests in flight",
                )
            })?;
            *large = Some(Arc::new(permit));
        }
        Ok(())
    }

    fn reserve(
        self,
        app: &App,
        job: OwnedSemaphorePermit,
        mut large: Option<LargeBodyPermit>,
    ) -> Result<JobPermits, DispatchError> {
        if self.expanded {
            Self::reserve_large(app, &mut large)?;
        }
        let media = if self.media {
            Some(app.media_requests.clone().try_acquire_owned().map_err(|_| {
                DispatchError::overloaded(
                    "Too many media requests in flight. Retry after a short delay.",
                    "overloaded: too many media requests in flight",
                )
            })?)
        } else {
            None
        };
        Ok(JobPermits { _job: job, media, large, cascade: None })
    }
}

impl JobPermits {
    /// Keep all job permits with the hashing worker even if the client disconnects.
    async fn hash(
        self,
        log: &decisions::DecisionLog,
        body: Value,
        arrived: Option<Instant>,
    ) -> Result<(Value, Self, decisions::Review), DispatchError> {
        log.hash_request(body, self, arrived).await.map_err(|error| DispatchError::Api(DecideError::Internal(error)))
    }
}

/// OpenAI and MCP adapters can drop the native usage object. Only direct HTTP
/// decisions opt into the model's recheck policy.
async fn dispatch(
    app: Arc<App>,
    body: Value,
    dialect: Dialect,
    arrived: Instant,
    label: Option<RequestModel>,
    large: Option<LargeBodyPermit>,
) -> std::result::Result<(Value, Option<Timing>), DispatchError> {
    dispatch_inner(app, body, dialect, arrived, label, large, false).await
}

async fn dispatch_inner(
    app: Arc<App>,
    body: Value,
    dialect: Dialect,
    arrived: Instant,
    label: Option<RequestModel>,
    large: Option<LargeBodyPermit>,
    native: bool,
) -> std::result::Result<(Value, Option<Timing>), DispatchError> {
    // The request's model, or the default one when the field is missing or not a string (/v1/systemone then
    // answers the schema error of the field). Once decoded, an overload also carries the model label;
    // unknown client-provided names keep the empty label.
    let model = resolve_model(&body, &app.default_model, |name| app.routes.contains_key(name));
    if let (Some(label), Ok(m)) = (label, model) {
        label.set(m);
    }
    let (slot, job) = match app.response_cache.as_ref().and_then(|_| response_cache::take_admission()) {
        Some(admission) => admission,
        None => Inflight::admit(&app)?,
    };
    let model = match model {
        Ok(m) => m,
        Err(m) => return Err(DispatchError::Api(basal_core::request::api_usage_error(format!("Unknown model: {m}")))),
    };
    let limits = BodyLimits {
        expanded: basal_core::request::prepared_input_bytes(&body).map_err(DispatchError::Api)? > LARGE_INPUT_BYTES,
        media: body.get("media").is_some_and(|v| !v.is_null())
            || (dialect == Dialect::TypeSafe && body.get("assets").is_some()),
    };
    let permits = limits.reserve(&app, job, large)?;
    if app.response_cache.is_some() {
        response_cache::remember_limits(limits);
    }
    let admitted = app.metrics.as_ref().map(|metrics| metrics.admitted(model));
    // Look the route up while `model` still borrows the body, which request hashing may take below.
    let route = &app.routes[model];
    let ranked = if dialect == Dialect::Upstream && basal_core::ranking::needs_session(&body) {
        Some(app.rank_models[model].clone())
    } else {
        None
    };
    let queued = slot.queue();
    let (body, permits, request_sha256) = if let Some(log) = &app.decisions {
        let (body, permits, hash) = permits.hash(log, body, Some(arrived)).await?;
        (body, permits, Some(hash))
    } else {
        (body, permits, None)
    };
    let is_rank = ranked.is_some();
    let (result, timing) = if let Some(settings) = ranked {
        drop(queued);
        (ranking::execute(&app, route, body, settings, permits, request_sha256.as_ref()).await?, None)
    } else {
        route.request(body, dialect, arrived, permits, Submission::Direct { queued, native }).await?
    };
    // Rank records its individual readings under the original sampling decision.
    let result = match (result, &app.decisions, request_sha256) {
        (Ok(mut response), _, Some(review)) if is_rank => {
            review.mark(&mut response);
            Ok(response)
        }
        (Ok(response), Some(log), Some(hash)) => log.record(hash, response).await.map_err(DecideError::Internal),
        (result, _, _) => result,
    };
    drop(slot);
    drop(admitted);
    match result {
        Ok(mut v) => {
            // upstream basal-1.5 usage field: wall time of the request in the server
            if let Some(u) = v.get_mut("usage").and_then(Value::as_object_mut) {
                let ms = (arrived.elapsed().as_secs_f64() * 1e5).round() / 100.0;
                u.insert("latency_ms".into(), json!(ms));
            }
            Ok((v, timing))
        }
        Err(e) => Err(DispatchError::Api(e)),
    }
}

/// Error answer of an endpoint: upstream: 422 for request errors, 503 for recognized OOM, 500 otherwise, `{"error"}`;
/// TypeSafe: 422 for schema errors and
/// requests this runtime does not answer, 400 for the errors the TypeSafe API answers with 400, 500 otherwise.
fn error_body(dialect: Dialect, e: DecideError) -> Response {
    let (status, body) = error_parts(dialect, e);
    error_response(status, body)
}

/// Select the effective model against the caller's model registry. Batch workers
/// use the pinned deployment catalog; online uses the locally served routes.
fn resolve_model<'a>(
    body: &'a Value,
    default: &'a str,
    known: impl FnOnce(&str) -> bool,
) -> std::result::Result<&'a str, &'a str> {
    let model = body.get("model").and_then(Value::as_str).unwrap_or(default);
    if known(model) {
        Ok(model)
    } else {
        Err(model)
    }
}

/// Keep driver messages and local paths in the server log.
fn engine_failure(error: &anyhow::Error) -> (StatusCode, Value) {
    let oom = error.chain().any(|cause| {
        let message = cause.to_string();
        message.to_ascii_lowercase().contains("out of memory")
            || message.contains("OutOfMemory")
            || message.contains("CUDA_ERROR_OUT_OF_MEMORY")
    });
    let id = decisions::current_id();
    crate::warn!("request {id}: {error:#}");
    if oom {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"code":"OUT_OF_MEMORY",
            "error":format!("out of GPU memory (request id {id}): retry later, or send a shorter request or fewer questions; the server's log has the details")}),
        )
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"code":"INTERNAL_ERROR",
            "error":format!("internal server error (request id {id}): the server's log has its cause")}),
        )
    }
}

/// Native error mapping shared by HTTP and durable batch results.
fn error_parts(dialect: Dialect, e: DecideError) -> (StatusCode, Value) {
    if dialect == Dialect::Upstream {
        return match e {
            DecideError::Internal(error) => engine_failure(&error),
            _ => (StatusCode::UNPROCESSABLE_ENTITY, e.to_upstream_json()),
        };
    }
    match e {
        e @ DecideError::Usage(_) => (StatusCode::BAD_REQUEST, e.to_json()),
        e @ (DecideError::Validation(_) | DecideError::Unsupported(_)) => {
            (StatusCode::UNPROCESSABLE_ENTITY, e.to_json())
        }
        e => (StatusCode::INTERNAL_SERVER_ERROR, e.to_json()),
    }
}

/// TypeSafe `ModelMetadataList` (name, description, release_date) plus the upstream fields `mode` and `early_exit`
/// (no early-exit policies in this runtime).
async fn models_list(State(app): State<Arc<App>>) -> Json<Value> {
    let mut models = app.model_metadata.clone();
    for model in &mut models {
        model["release_date"] = app.release_date.clone().into();
    }
    let mut out = json!({});
    out["models"] = Value::Array(models);
    if let Some(chat) = app.chat.as_ref().and_then(chat::Chat::status) {
        out["chat"] = chat;
    }
    if let Some(cache) = &app.response_cache {
        out["response_cache"] = cache.metadata();
    }
    if let Some(routing) = &app.routing {
        out["cascades"] = routing.list(&app);
    }
    Json(out)
}

/// Admit large or chunked inference bodies before reading/allocating them.
async fn large_body_admission(State(app): State<Arc<App>>, mut request: Request, next: Next) -> Response {
    let mcp = request.uri().path() == "/mcp";
    let gemini = request.uri().path() == gemini::PATH;
    let openai = matches!(request.uri().path(), "/v1/decisions" | "/v1/chat/completions");
    let typesafe =
        request.uri().path() == "/v1/systemone" && matches!(app.systemone_dialect, SystemOneDialect::TypeSafe);
    if typesafe || mcp || openai || gemini {
        let permit = match app.reserve_decoder() {
            Ok(permit) => permit,
            Err(error) if gemini => return gemini::failure(error),
            Err(_) if openai => {
                return openai::Error::overloaded("Too many requests decoding. Retry after a short delay.")
                    .into_response()
            }
            Err(error) => return error.response(if typesafe { Dialect::TypeSafe } else { Dialect::Upstream }),
        };
        request.extensions_mut().insert(SystemOneDecodePermit(Arc::new(permit)));
    }
    let large = request
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .is_none_or(|n| n > if mcp { LARGE_INPUT_BYTES as u64 } else { 2 * 1024 * 1024 })
        || (typesafe && request.headers().get(axum::http::header::CONTENT_ENCODING).is_some_and(|v| v != "identity"));
    let _permit = if large {
        match app.large_bodies.clone().try_acquire_owned() {
            Ok(permit) => Some(Arc::new(permit)),
            Err(_) if gemini => {
                return gemini::error(StatusCode::SERVICE_UNAVAILABLE, "Too many large requests in flight.")
            }
            Err(_) if openai => {
                return openai::Error::overloaded("Too many large requests in flight. Retry after a short delay.")
                    .into_response()
            }
            Err(_) => {
                let dialect = if typesafe { Dialect::TypeSafe } else { Dialect::Upstream };
                return overloaded(
                    dialect,
                    "Too many large requests in flight. Retry after a short delay.",
                    "overloaded: too many large requests in flight",
                );
            }
        }
    } else {
        None
    };
    if let Some(permit) = &_permit {
        request.extensions_mut().insert(permit.clone());
    }
    next.run(request).await
}

/// Ctrl-C, or SIGTERM (`docker stop`) on Unix.
pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
    crate::note!("shutting down");
}

/// Readiness. 200, or 503 once the backend of a single-instance model reports its device permanently lost (its
/// requests fail until a restart): `device_lost` with `lost_models`. A replica group is ready while one replica takes
/// requests; a group with unavailable replicas is listed in `degraded_models` (200, status still `ok`), one without
/// any in `unavailable_models` (503, `engine_stopped` unless a device is lost), each as `{model, replicas, available,
/// unavailable: [{replica, device, reason: worker_closed | device_lost}]}`. Neither checks the GPU hardware.
async fn health(State(app): State<Arc<App>>) -> Response {
    let lost: Vec<&str> = app
        .names
        .iter()
        .filter(
            |name| matches!(&app.routes[name.as_str()], Route::One(r) if r.health.iter().any(DeviceHealth::is_lost)),
        )
        .map(String::as_str)
        .collect();
    let (mut degraded, mut unavailable) = (Vec::new(), Vec::new());
    for name in &app.names {
        let Route::Group { replicas, .. } = &app.routes[name.as_str()] else { continue };
        let down: Vec<Value> = replicas
            .iter()
            .enumerate()
            // replicas run on one GPU each (a layer-split model has no replicas)
            .filter_map(|(i, r)| {
                r.unavailable().map(|why| json!({"replica": i, "device": r.devices[0], "reason": why}))
            })
            .collect();
        if down.is_empty() {
            continue;
        }
        let none_left = down.len() == replicas.len();
        let entry = json!({"model": name, "replicas": replicas.len(), "available": replicas.len() - down.len(),
                           "unavailable": down});
        if none_left {
            unavailable.push(entry)
        } else {
            degraded.push(entry)
        }
    }
    let (running, queued) = {
        let counts = app.load.lock().unwrap_or_else(|e| e.into_inner());
        (counts.inflight - counts.queued, counts.queued)
    };
    let mut body = json!({"status": "ok", "models": app.names, "default_model": app.default_model,
                          "running": running, "queued": queued});
    if let Some(chat) = app.chat.as_ref().and_then(chat::Chat::status) {
        body["chat"] = chat;
    }
    let route_down = app.routing.as_ref().is_some_and(|routing| {
        let list = routing.list(&app);
        let down = list.as_array().is_some_and(|routes| routes.iter().any(|r| r["available"] == false));
        body["cascades"] = list;
        down
    });
    let status = if !lost.is_empty() {
        body["status"] = json!("device_lost");
        body["lost_models"] = json!(lost);
        StatusCode::SERVICE_UNAVAILABLE
    } else if route_down || !unavailable.is_empty() {
        body["status"] = json!("engine_stopped");
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    if !degraded.is_empty() {
        body["degraded_models"] = Value::Array(degraded);
    }
    if !unavailable.is_empty() {
        body["unavailable_models"] = Value::Array(unavailable);
    }
    error_response(status, body)
}

pub fn serve<B: Backend + Send + 'static>(models: Vec<ServedModel<B>>, opts: ServeOptions) -> Result<()> {
    serve_inner(models, opts, None)
}

/// Run the same HTTP router and GPU scheduler on an owned listener, stopped by its benchmark owner.
pub(crate) fn serve_benchmark<B: Backend + Send + 'static>(
    models: Vec<ServedModel<B>>,
    opts: ServeOptions,
    listener: std::net::TcpListener,
    stop: oneshot::Receiver<()>,
) -> Result<()> {
    listener.set_nonblocking(true).context("benchmark listener")?;
    serve_inner(models, opts, Some((listener, stop)))
}

/// Preserve the dialect's overload body and the retry contract at every admission boundary.
fn overloaded(dialect: Dialect, typesafe: &str, upstream: &str) -> Response {
    let (status, body) = match dialect {
        Dialect::TypeSafe => (
            StatusCode::from_u16(529).expect("529 is a valid HTTP status"),
            json!({"detail": {"error_type": "overloaded_error", "message": typesafe}}),
        ),
        Dialect::Upstream => (StatusCode::SERVICE_UNAVAILABLE, json!({"error":upstream,"code":"OVERLOADED"})),
    };
    let mut response = error_response(status, body);
    response.headers_mut().insert(axum::http::header::RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn metadata_for_model<B: Backend>(engine: &Engine<B>) -> Value {
    let manifest = &engine.manifest;
    let temperatures: serde_json::Map<String, Value> =
        manifest.temperatures.iter().map(|(k, v)| (k.as_str().into(), json!(v))).collect();
    let mut metadata = json!({
        "name": manifest.name,
        "description": "basal typed-decision model (choice / noul / score / act / multi / tool / rank), Polish and English",
        "mode": "basal-rs",
        "early_exit": [],
        "prompt_format": manifest.prompt_format,
        "orders": manifest.orders.metadata(),
        "temperature_per_prim": temperatures
    });
    if manifest.layout != basal_core::prompt::PromptLayout::Canonical {
        metadata["layout"] = manifest.layout.as_str().into();
    }
    if let Some(limits) = manifest.two_way {
        metadata["two_way"] = json!({"max_prompt": limits.max_prompt, "max_record": limits.max_record});
    }
    let thinking = engine.thinking_profile();
    if let Some(caps) = engine.backend.early_exit_caps() {
        metadata["early_exit"] = json!(caps.available());
        metadata["early_exit_default"] = caps.default_policy().into();
    }
    if thinking["mode"] == "auto" {
        metadata["think"] = json!({"default":"auto","available":["off","auto","force"],
            "limits":thinking["limits"], "calibration":thinking["calibration"]});
    }
    if let Some(warning) = crate::model_options::calibration_warning(manifest) {
        metadata["calibration_warning"] = warning.into();
    }
    let media = engine.backend.media_kinds();
    if !media.is_empty() {
        metadata["media"] = json!(media.iter().map(|kind| kind.as_str()).collect::<Vec<_>>());
    }
    metadata
}

pub(crate) fn check_admission_limits(max_inflight: usize, max_large_inflight: usize) -> Result<()> {
    anyhow::ensure!(
        max_inflight > 0 && max_inflight <= Semaphore::MAX_PERMITS,
        "max_inflight must be positive and within the semaphore limit"
    );
    anyhow::ensure!(
        max_large_inflight > 0 && max_large_inflight <= Semaphore::MAX_PERMITS,
        "max_large_inflight must be positive and within the semaphore limit"
    );
    Ok(())
}

/// Qualified allowances are configuration, never inferred from free memory. The snapshot only refuses an
/// allowance when the already-loaded models leave insufficient room for it and the qualified online reserve.
fn background_limits<B: Backend>(
    models: &[ServedModel<B>],
    enabled: bool,
) -> Result<(batches::device_budget::DeviceBudget, Vec<batches::executor::OnlineReserve>)> {
    use batches::config::BackgroundQualification;
    use batches::device_budget::{DeviceBudget, DeviceLimit};
    let mut policies = std::collections::BTreeMap::<usize, (u64, u64, u64)>::new();
    if enabled {
        for model in models {
            let BackgroundQualification::Qualified {
                device_bytes,
                online_reserve_bytes,
                allocation_granularity_bytes,
                ..
            } = model.batch_qualification
            else {
                continue;
            };
            for device in model.replicas.iter().flat_map(|replica| replica.devices.iter().copied()) {
                policies
                    .entry(device)
                    .and_modify(|policy| {
                        policy.0 = policy.0.min(device_bytes);
                        policy.1 = policy.1.max(online_reserve_bytes);
                        policy.2 = policy.2.max(allocation_granularity_bytes);
                    })
                    .or_insert((device_bytes, online_reserve_bytes, allocation_granularity_bytes));
            }
        }
    }
    let mut limits = Vec::new();
    let mut reserves = Vec::new();
    for (device, (background, online, granularity)) in policies {
        let snapshot = basal_gpu::gpu_memory(device).context("reading qualified batch device capacity")?;
        let needed = background.checked_add(online).context("qualified device limits overflow")?;
        anyhow::ensure!(needed <= snapshot.available_bytes,
            "GPU {device}: qualified background allowance and online reserve exceed available memory after loading models");
        anyhow::ensure!(granularity <= background, "GPU {device}: incompatible shared background allocation limits");
        limits.push(DeviceLimit {
            device,
            background_bytes: background,
            allocation_granularity: granularity,
            online_reserve_bytes: online,
        });
        reserves.push(batches::executor::OnlineReserve { device, bytes: online });
    }
    Ok((DeviceBudget::new(&limits)?, reserves))
}

fn serve_inner<B: Backend + Send + 'static>(
    models: Vec<ServedModel<B>>,
    mut opts: ServeOptions,
    owned: Option<(std::net::TcpListener, oneshot::Receiver<()>)>,
) -> Result<()> {
    anyhow::ensure!(!models.is_empty(), "no models to serve");
    check_admission_limits(opts.max_inflight, opts.max_large_inflight)?;
    let mut layout: Vec<(String, Vec<Vec<usize>>)> = Vec::with_capacity(models.len());
    for m in &models {
        let first = m.replicas.first().context("a served model needs at least one engine")?;
        let name = &first.engine.manifest.name;
        let mut devices: Vec<Vec<usize>> = Vec::with_capacity(m.replicas.len());
        for r in &m.replicas {
            anyhow::ensure!(r.engine.manifest.name == *name, "replicas of {name} load different models");
            anyhow::ensure!(!r.devices.is_empty(), "{name}: an instance without a GPU");
            for d in &r.devices {
                anyhow::ensure!(!devices.iter().flatten().any(|o| o == d), "{name}: two replicas on GPU {d}");
            }
            devices.push(r.devices.clone());
        }
        layout.push((name.clone(), devices));
    }
    let names: Vec<String> = layout.iter().map(|(n, _)| n.clone()).collect();
    let supports_media = models.iter().any(|m| m.replicas.iter().any(|r| !r.engine.backend.media_kinds().is_empty()));
    // replicas load the same model with the same options: the first one describes it
    let rank_models = models
        .iter()
        .map(|m| {
            let e = &m.replicas[0].engine;
            (e.manifest.name.clone(), e.rank_settings())
        })
        .collect();
    let model_metadata = models
        .iter()
        .map(|m| {
            let mut entry = api::entry(&m.replicas[0].engine, m.long_tokens)?;
            if let Some(band) = m.recheck {
                entry["attn"]["recheck"] = json!({"threshold":band.threshold,"margin":band.margin});
            }
            Ok(entry)
        })
        .collect::<Result<Vec<_>>>()?;
    let capabilities = models
        .iter()
        .zip(&model_metadata)
        .map(|(model, entry)| {
            let engine = &model.replicas[0].engine;
            (engine.manifest.name.clone(), api::capabilities_for(engine, entry, &opts, supports_media))
        })
        .collect();
    let mut signatures: HashMap<_, _> =
        names.iter().cloned().zip(model_metadata.iter().map(basal_core::rules::inference_signature)).collect();
    for (i, n) in names.iter().enumerate() {
        anyhow::ensure!(!names[..i].contains(n), "model {n} configured twice");
    }
    let default_model = opts.default_model.clone().unwrap_or_else(|| names[0].clone());
    anyhow::ensure!(names.contains(&default_model), "default model {default_model} is not served ({names:?})");
    let routing = opts
        .routing
        .as_ref()
        .map(|config| cascade::Registry::new(config, &models, &opts, &capabilities, &mut signatures))
        .transpose()?;
    let metrics = opts
        .metrics
        .then(|| Metrics::new(&layout, opts.max_inflight, routing.is_some()))
        .transpose()
        .context("initializing Prometheus metrics")?;
    // The UI's server view: an admin page, so only with accounts.
    let stats = match (&opts.ui, &opts.auth) {
        (Some(ui), Some(_)) => Some(Arc::new(stats::Stats::new(ui.capture_requests, stats_config(&models, &opts)))),
        _ => None,
    };
    // Per GPU: with several engines (models or replicas of different models, a layer-split instance counting on each
    // of its GPUs) or a long lane on it, every engine on that GPU takes turns through its gate (short batches of any of
    // them before long requests, which yield between layers). GPUs do not wait for each other; a layer-split instance
    // holds one of its gates at a time.
    let instances: Vec<(&[usize], usize)> =
        models.iter().flat_map(|m| m.replicas.iter().map(move |r| (r.devices.as_slice(), m.long_tokens))).collect();
    let background_devices: std::collections::BTreeSet<usize> = models
        .iter()
        .filter(|model| {
            opts.batches.is_some()
                && matches!(model.batch_qualification, batches::config::BackgroundQualification::Qualified { .. })
        })
        .flat_map(|model| model.replicas.iter().flat_map(|replica| replica.devices.iter().copied()))
        .collect();
    let mut gates: HashMap<usize, Arc<Gate>> = HashMap::new();
    for &(devices, long_tokens) in &instances {
        for &device in devices {
            let on_device = instances.iter().filter(|(ds, _)| ds.contains(&device)).count();
            if on_device > 1 || long_tokens > 0 || background_devices.contains(&device) {
                gates
                    .entry(device)
                    .or_insert_with(|| Arc::new(Gate::new(std::time::Duration::from_millis(opts.long_slice_ms))));
            }
        }
    }
    let mut threads = Vec::new();
    let mut sampler = None;
    let batches_enabled = opts.batches.is_some();
    let (device_budget, online_reserves) = background_limits(&models, batches_enabled)?;
    // Synchronous startup, before any readiness message or HTTP runtime. Every subsequent exit joins it below.
    let decisions = decisions::DecisionWriter::open(
        opts.log_decisions.as_deref(),
        opts.api.log_requests,
        opts.api.review_sample,
        opts.api.review_secret.as_deref(),
        &signatures,
    )?;
    let result = (|| -> Result<()> {
        let mut routes = HashMap::new();
        let mut batch_profiles = Vec::new();
        let mut background_lanes = Vec::new();
        for m in models {
            let ServedModel {
                replicas,
                max_batch_tokens,
                schedule,
                recheck,
                long_tokens,
                batch_profile,
                batch_qualification,
            } = m;
            if let Some(profile) = batch_profile {
                batch_profiles.push(profile);
            }
            let name = replicas[0].engine.manifest.name.clone();
            let group = replicas.len() > 1;
            let mut queues = Vec::with_capacity(replicas.len());
            for (index, Replica { mut engine, devices, scheduling }) in replicas.into_iter().enumerate() {
                // Keep the forward budget aligned with admission, including the forked long lane.
                // Otherwise a larger server batch is silently split at the engine's default 8192.
                engine.forward_max_tokens = max_batch_tokens;
                // threads and messages: the model's name, with the replica index in a group
                let label = if group { format!("{name}-r{index}") } else { name.clone() };
                let device_gates: Vec<(usize, &Arc<Gate>)> =
                    devices.iter().filter_map(|&d| gates.get(&d).map(|g| (d, g))).collect();
                let mut health: Vec<DeviceHealth> = engine.work_health();
                let (tx, rx) = mpsc::unbounded_channel();
                let lane = |kind| {
                    Lane::new(
                        schedule,
                        max_batch_tokens,
                        recheck,
                        metrics.as_ref().map(|m| m.lane(&name, kind, index)),
                        stats.as_ref().map(|s| s.lane(&name, index, kind, &devices)),
                    )
                };
                if batches_enabled {
                    if let batches::config::BackgroundQualification::Qualified { composition, max_requests, .. } =
                        &batch_qualification
                    {
                        let mut background = engine.fork().with_context(|| format!("{label}: background engine"))?;
                        background
                            .configure_background()
                            .with_context(|| format!("{label}: background configuration"))?;
                        anyhow::ensure!(device_gates.len() == devices.len(), "background needs every device gate");
                        for &(device, gate) in &device_gates {
                            background.set_device_work_class(
                                device,
                                gate.clone(),
                                basal_core::WorkClass::Background,
                            )?;
                        }
                        if let basal_core::BackgroundSupport::Unsupported(reason) = background.background_support() {
                            anyhow::bail!("{label}: background is unsupported: {reason}");
                        }
                        background_lanes.push(batches::executor::ExecutionLane {
                            model: name.clone(),
                            worker: batches::bg_lane::BgLane::start(&label, background)?,
                            composition_qualified: *composition == batches::config::Composition::Group,
                            max_requests: *max_requests as usize,
                            devices: devices.clone(),
                        });
                    }
                }
                let long = if long_tokens > 0 {
                    let mut le = engine.fork().with_context(|| format!("{label}: second engine for the long lane"))?;
                    anyhow::ensure!(
                        device_gates.len() == devices.len(),
                        "{label}: the long lane needs the gate of every GPU it uses"
                    );
                    for &(d, gate) in &device_gates {
                        le.set_device_gate(d, gate.clone(), false).with_context(|| format!("{label}: long lane"))?;
                    }
                    health.extend(le.work_health());
                    let (ltx, lrx) = std::sync::mpsc::channel();
                    let mut l = lane("long");
                    l.usage_lane = Some("long");
                    if let Some(stats) = &l.stats {
                        stats.set_cache(le.backend.cache_stats());
                    }
                    threads.push(
                        std::thread::Builder::new()
                            .name(format!("{label}-long"))
                            .spawn(move || long_lane(le, lrx, l))
                            .context("starting a long-lane thread")?,
                    );
                    Some((ltx, long_tokens))
                } else {
                    None
                };
                for &(d, gate) in &device_gates {
                    engine.set_device_gate(d, gate.clone(), true).with_context(|| label.clone())?;
                }
                let mut main_lane = lane("main");
                main_lane.usage_lane = long.as_ref().map(|_| "main");
                if let Some(stats) = &main_lane.stats {
                    stats.set_cache(engine.backend.cache_stats());
                }
                let on = match devices.as_slice() {
                    _ if engine.manifest.is_edge() => {
                        format!("Edge {}", engine.backend.describe()["device"].as_str().unwrap_or("unknown"))
                    }
                    [device] => format!("GPU {device}"),
                    stages => format!(
                        "GPUs {} (layer split)",
                        stages.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
                    ),
                };
                threads.push(
                    std::thread::Builder::new()
                        .name(label)
                        .spawn(move || scheduler(engine, rx, main_lane, long, scheduling))
                        .context("starting a GPU thread")?,
                );
                crate::note!(
                    "serving {name}{} on {on} (batch {max_batch_tokens} tokens, {schedule:?}{})",
                    if group { format!(" replica {index}") } else { String::new() },
                    if long_tokens > 0 { format!(", long lane above {long_tokens} tokens") } else { String::new() }
                );
                // a group routes by its reservations; a single instance counts them only for its metrics
                let load = (group || metrics.is_some()).then(|| {
                    Arc::new(ReplicaLoad {
                        jobs: AtomicUsize::new(0),
                        metrics: metrics.as_ref().map(|m| m.replica(&name, index)),
                    })
                });
                let instance_gates = device_gates.iter().map(|(_, gate)| Arc::clone(gate)).collect();
                queues.push(ReplicaRoute { tx, devices, health, load, gates: instance_gates });
            }
            let route = if group {
                Route::Group { replicas: queues.into_boxed_slice(), next: AtomicUsize::new(0) }
            } else {
                Route::One(queues.pop().context("a served model needs at least one engine")?)
            };
            routes.insert(name, route);
        }
        let batch_default_model = default_model.clone();
        let stop_routing = routing.as_ref().map(cascade::Registry::shutdown);
        let app = Arc::new(App {
            routing,
            systemone_dialect: opts.systemone_dialect,
            decisions: decisions.as_ref().map(decisions::DecisionWriter::log),
            metrics,
            routes,
            names,
            model_metadata,
            rank_models,
            rank_max_candidates: opts.api.rank_max_candidates,
            capabilities,
            chat: opts.api.chat.take(),
            response_cache: opts.api.cache.take(),
            rank_permits: Arc::new(Semaphore::new((opts.max_inflight / 2).clamp(1, 256))),
            large_bodies: Arc::new(Semaphore::new(opts.max_large_inflight)),
            jobs: Arc::new(Semaphore::new(opts.max_inflight)),
            media_requests: Arc::new(Semaphore::new(4)),
            decoders: Arc::new(Semaphore::new(opts.max_inflight)),
            default_model,
            load: Arc::new(Mutex::new(LoadCounts::default())),
            max_inflight: opts.max_inflight,
            release_date: opts.release_date.clone(),
        });
        // Dropped with this closure, which stops the sampler.
        let (_stop_sampler, stop) = std::sync::mpsc::channel();
        if let Some(stats) = &stats {
            let probes = std::mem::take(&mut opts.gpu_probes);
            sampler = Some(
                telemetry::start(stats.clone(), app.load.clone(), probes, stop)
                    .context("starting the UI stats thread")?,
            );
        }
        let cached = |route: axum::routing::MethodRouter<Arc<App>>| -> axum::routing::MethodRouter<Arc<App>> {
            if app.response_cache.is_some() {
                route.layer(axum::middleware::from_fn_with_state(app.clone(), response_cache::serve))
            } else {
                route
            }
        };
        let decision_route = |route| {
            cached(route)
                .layer(axum::extract::DefaultBodyLimit::max(basal_core::systemone::MAX_BODY_BYTES))
                .layer(axum::middleware::from_fn_with_state(app.clone(), large_body_admission))
        };
        let typesafe = decision_route(post(systemone));
        let basal = if supports_media {
            cached(post(basal))
                .layer(axum::extract::DefaultBodyLimit::max(256 * 1024 * 1024))
                .layer(axum::middleware::from_fn_with_state(app.clone(), large_body_admission))
        } else {
            cached(post(basal))
        };
        let systemone = match opts.systemone_dialect {
            SystemOneDialect::TypeSafe => typesafe,
            SystemOneDialect::Upstream => basal.clone(),
        };
        let router = Router::new()
            .route("/v1/systemone", systemone)
            .route("/v1/basal", basal)
            .route("/v1/decisions", decision_route(post(openai_decisions)))
            .route(gemini::PATH, decision_route(post(gemini::create)));
        let router = if app.chat.is_some() {
            router.route(
                "/v1/chat/completions",
                post(chat::completions)
                    .layer(axum::extract::DefaultBodyLimit::max(basal_core::systemone::MAX_BODY_BYTES))
                    .layer(axum::middleware::from_fn_with_state(app.clone(), large_body_admission)),
            )
        } else {
            router
        };
        let local_chat = app.chat.as_ref().is_some_and(chat::Chat::uses_local_model);
        // inside the Prometheus middleware (added below), so both see the same model label
        let router = match &stats {
            Some(stats) => {
                router.route_layer(axum::middleware::from_fn_with_state((stats.clone(), local_chat), stats::observe))
            }
            None => router,
        };
        // Observe the original body even if the UI captures it before admission.
        let protect_metrics = opts.auth.as_ref().is_some_and(|auth| auth.protect_metrics);
        let adaptive = opts
            .batches
            .as_ref()
            .and_then(|b| b.online_p99_ms)
            .map(|ms| batches::adaptive::Controller::new(ms, protect_metrics));
        let router = if let Some(controller) = &adaptive {
            router.route_layer(axum::middleware::from_fn_with_state(
                (Arc::clone(controller), local_chat),
                batches::adaptive::observe_http,
            ))
        } else {
            router
        };
        let router = if opts.metrics {
            router
                .route_layer(axum::middleware::from_fn_with_state(app.clone(), metrics::observe))
                .route("/metrics", get(metrics::export))
        } else {
            router
        };
        let router = router
            .route("/v1/capabilities", get(api::capabilities))
            .route("/v1/models", get(models_list))
            .route("/health", get(health))
            .with_state(app.clone());
        let router = if let Some(controller) = adaptive.as_ref().filter(|_| protect_metrics) {
            router.route(
                batches::adaptive::METRICS_PATH,
                get(batches::adaptive::metrics).with_state(Arc::clone(controller)),
            )
        } else {
            router
        };
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        rt.block_on(async move {
            let (listener, stop) = match owned {
                Some((listener, stop)) => (tokio::net::TcpListener::from_std(listener)?, Some(stop)),
                None => (
                    tokio::net::TcpListener::bind(opts.addr).await.with_context(|| format!("binding {}", opts.addr))?,
                    None,
                ),
            };
            let bound_addr = listener.local_addr()?;
            // Off creates no transport, cancellation token or session manager. Stateless SDK mode never starts
            // session workers or stores sessions. The token's guard also cancels on setup / server errors.
            let mcp_stop = matches!(opts.mcp, crate::mcp::Switch::On).then(tokio_util::sync::CancellationToken::new);
            let _mcp_guard = mcp_stop.clone().map(tokio_util::sync::CancellationToken::drop_guard);
            let router = if let Some(stop) = &mcp_stop {
                let service = crate::mcp::http_service(
                    McpDispatch { app: app.clone(), stop: stop.clone(), adaptive: adaptive.clone() },
                    bound_addr,
                    app.default_model.clone(),
                    stop.clone(),
                    opts.api.navigation.take(),
                );
                router.merge(
                    Router::new()
                        .route_service("/mcp", service)
                        .layer(axum::middleware::from_fn_with_state(app.clone(), large_body_admission)),
                )
            } else {
                router
            };
            // No queue sender survives the router/transport. In particular do not keep App while joining workers.
            drop(app);
            // The key store connects before any batch component starts, so a refusal leaves nothing to stop.
            let auth_store = match (&opts.auth, &opts.database) {
                (Some(_), Some(database)) => Some(auth::connect(database).await?),
                (Some(_), None) => anyhow::bail!("API keys (auth.enabled) need a database"),
                (None, _) => None,
            };
            let batch_service = match opts.batches {
                Some(settings) => {
                    let database = opts.database.clone().context("the Batch API has no database")?;
                    Some(
                        batches::BatchService::start(settings, database, batch_profiles, batch_default_model, adaptive)
                            .await?,
                    )
                }
                None => None,
            };
            // Without an enabled consumer, `auto_migrate` still migrates the configured database once at start
            // (in the background: serving does not wait for it, and shutdown stops it).
            let database_init = match (&batch_service, &opts.auth, opts.database.clone()) {
                (None, None, Some(database)) if database.settings().auto_migrate => Some(tokio::spawn(async move {
                    if let Err(e) = database.prepare().await {
                        crate::warn!("database: {:#}", anyhow::Error::new(e));
                    }
                })),
                _ => None,
            };
            let router = match &batch_service {
                Some(service) => router.merge(service.router(opts.auth.is_some())),
                None => router,
            };
            let router = match opts.ui {
                Some(settings) => {
                    let info =
                        ui::UiInfo { batches: batch_service.is_some(), metrics: opts.metrics, mcp: mcp_stop.is_some() };
                    router.merge(ui::router(settings, &info, auth_store.clone(), stats))
                }
                None => router,
            };
            // API keys wrap every route, the Batch routes included; the access log also records their refusals.
            let router = match (&opts.auth, &auth_store) {
                (Some(config), Some(store)) => router.layer(axum::middleware::from_fn_with_state(
                    auth::Authenticator::start(store.clone(), config, opts.ui.is_some()),
                    auth::require_key,
                )),
                _ => router,
            };
            let router = router.layer(axum::middleware::from_fn(decisions::request_id));
            let router = if opts.access_log { router.layer(axum::middleware::from_fn(access_log)) } else { router };
            let executor = batch_service.as_ref().map(|service| {
                batches::executor::Executor::start(service.clone(), background_lanes, device_budget, online_reserves)
            });
            crate::done!(
                "serving on http://{} (ready {:.1} s after the start{})",
                bound_addr,
                crate::started().elapsed().as_secs_f64(),
                if opts.access_log { "; access log on" } else { "" }
            );
            if opts.auth.is_some() {
                crate::note!("API keys required (auth.enabled); manage them with `basal keys`");
            }
            match (&opts.ui, &opts.auth) {
                (Some(_), Some(_)) => crate::note!("browser UI on http://{bound_addr}/ui/ (log in with `basal users`)"),
                (Some(_), None) => crate::note!(
                    "browser UI on http://{bound_addr}/ui/ without accounts (auth is off: anyone who reaches the \
                     server can use it)"
                ),
                (None, _) => {}
            }
            let http_grace = batch_service
                .as_ref()
                .map(|service| std::time::Duration::from_millis(service.settings().leases.shutdown_grace_ms))
                .into_iter()
                .chain(stop_routing.as_ref().map(|s| s.grace))
                .min();
            if let Some(grace) = http_grace.filter(|_| stop_routing.is_some()) {
                crate::note!("routing enabled, HTTP shutdown grace {} ms", grace.as_millis());
            }
            let stop_batches = batch_service.as_ref().map(|service| service.stopping());
            let shutdown = async move {
                match stop {
                    Some(stop) => {
                        let _ = stop.await;
                    }
                    None => shutdown_signal().await,
                }
                if let Some(shutdown) = stop_routing {
                    shutdown.begin(http_grace);
                }
                if let Some(stopping) = stop_batches {
                    stopping.cancel();
                }
                if let Some(stopping) = mcp_stop {
                    stopping.cancel();
                }
            };
            let result = match http_grace {
                Some(grace) => http::serve(listener, router, shutdown, grace).await,
                None => axum::serve(listener, router).with_graceful_shutdown(shutdown).await,
            }
            .context("HTTP server");
            let execution_result = match executor {
                Some(executor) => executor.shutdown().await,
                None => Ok(()),
            };
            if let Some(service) = batch_service {
                service.shutdown().await;
            }
            if let Some(store) = auth_store {
                store.close().await;
            }
            if let Some(init) = database_init {
                init.abort();
                let _ = init.await;
            }
            result.and(execution_result)
        })?;
        // The router and with it every job queue are gone: the GPU threads finish their batch, return and drop their
        // engines (CUDA resources) before the process exits.
        drop(rt);
        Ok(())
    })();
    // On setup / HTTP errors the closure also drops all queue senders before any worker is joined.
    let mut panicked = false;
    for thread in threads {
        panicked |= thread.join().is_err();
    }
    if sampler.is_some_and(|s: std::thread::JoinHandle<()>| s.join().is_err()) {
        crate::warn!("the UI stats thread panicked");
    }
    let decisions_result = decisions.map(decisions::DecisionWriter::finish).transpose();
    result?;
    decisions_result?;
    anyhow::ensure!(!panicked, "GPU worker panicked");
    Ok(())
}

/// Static description of the server for the UI's server view: its limits and features, and per model its instances,
/// admission settings and the engine's own description (`Backend::describe`, as in reports).
fn stats_config<B: Backend>(models: &[ServedModel<B>], opts: &ServeOptions) -> Value {
    let models: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "name": m.replicas[0].engine.manifest.name,
                "instances": m.replicas.iter().map(|r| &r.devices).collect::<Vec<_>>(),
                "max_batch_tokens": m.max_batch_tokens,
                "batch_window_ms": m.replicas.iter().map(|r| match r.scheduling {
                    crate::models::SchedulingPolicy::Immediate => 0,
                    crate::models::SchedulingPolicy::CoalesceReturning { window, .. } => window.as_millis(),
                }).collect::<Vec<_>>(),
                "schedule": format!("{:?}", m.schedule).to_lowercase(),
                "long_tokens": m.long_tokens,
                "engine": m.replicas[0].engine.backend.describe(),
            })
        })
        .collect();
    json!({
        "version": crate::version(),
        "max_inflight": opts.max_inflight,
        "max_large_inflight": opts.max_large_inflight,
        "long_slice_ms": opts.long_slice_ms,
        "systemone_dialect": format!("{:?}", opts.systemone_dialect).to_lowercase(),
        "metrics": opts.metrics,
        "batches": opts.batches.is_some(),
        "mcp": matches!(opts.mcp, crate::mcp::Switch::On),
        "access_log": opts.access_log,
        "log_decisions": opts.log_decisions.is_some(),
        "capture_requests": opts.ui.is_some_and(|ui| ui.capture_requests),
        "models": models,
    })
}

/// `[POST] 200 /v1/systemone 31 ms (queue 2 ms, compute 28 ms, batch 3)` per request (`--access-log`).
async fn access_log(req: Request, next: Next) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let t = Instant::now();
    let resp = next.run(req).await;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let h = |k: &str| resp.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
    let detail: Vec<String> = [
        ("queue", "x-basal-queue-ms", " ms"),
        ("compute", "x-basal-compute-ms", " ms"),
        ("batch", "x-basal-batch-requests", ""),
    ]
    .iter()
    .filter_map(|(name, key, unit)| {
        h(key).map(|v| match v.parse::<f64>() {
            Ok(x) if !unit.is_empty() => format!("{name} {}{unit}", crate::term::ms(x)),
            _ => format!("{name} {v}{unit}"),
        })
    })
    .collect();
    crate::term::access(method.as_str(), resp.status().as_u16(), &path, ms, &detail.join(", "));
    resp
}
