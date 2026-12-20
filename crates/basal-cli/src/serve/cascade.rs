//! A cascade is an explicit native HTTP target. Every level goes back through the
//! physical scheduler with the same admission permits and a fresh queue timestamp.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use basal_core::request::{api_usage_error, prepared_input_bytes, Dialect};
use basal_core::{Backend, DecideError};
use serde_json::{json, Value};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::time::timeout_at;

use super::{
    api, decisions, metrics, response_cache, App, BodyLimits, DispatchError, Inflight, Job, JobPermits,
    LargeBodyPermit, ReplyTo, RequestModel, ServeOptions, ServedModel, SystemOneDialect, LARGE_INPUT_BYTES,
};
use session::Session;

mod session;

const MAX_BODY: usize = 2 << 20;
const MAX_RESPONSE: usize = 8 << 20;

pub(super) struct Input {
    pub arrived: Instant,
    pub bytes: usize,
    pub multipart: bool,
}

pub(super) struct Registry {
    policies: BTreeMap<String, Policy>,
    slots: Arc<Semaphore>,
    shutdown: Shutdown,
}

#[derive(Clone)]
pub(super) struct Shutdown {
    pub grace: Duration,
    until: Arc<OnceLock<Instant>>,
}

impl Shutdown {
    pub fn begin(self, grace: Option<Duration>) {
        let _ = self.until.set(Instant::now() + grace.unwrap_or(self.grace));
    }
}

pub(super) struct Slot {
    _permit: OwnedSemaphorePermit,
    _metric: Option<metrics::GaugeGuard>,
    pub max_options: usize,
}

struct Level {
    model: String,
    timeout: Duration,
    threshold: f64,
}

pub(super) struct Policy {
    name: String,
    digest: String,
    deadline: Duration,
    levels: Vec<Level>,
    max_options: usize,
    capabilities: Value,
}

impl Registry {
    pub fn new<B: Backend>(
        config: &crate::config::Routing,
        models: &[ServedModel<B>],
        opts: &ServeOptions,
        capabilities: &HashMap<String, Value>,
        signatures: &mut HashMap<String, Value>,
    ) -> Result<Self> {
        let mut endpoints = vec!["/v1/basal"];
        if matches!(opts.systemone_dialect, SystemOneDialect::Upstream) {
            endpoints.push("/v1/systemone");
        }
        // Validate each participating replica once, even when several aliases share the model.
        let mut physical = HashMap::new();
        for model in models {
            let first = &model.replicas[0].engine;
            let name = &first.manifest.name;
            if !config.cascades.values().any(|c| c.levels.iter().any(|l| l.model == *name)) {
                continue;
            }
            let identity = |engine: &basal_core::Engine<B>, mut value: Value| {
                crate::model_options::record_effective_settings(
                    &mut value,
                    &engine.manifest,
                    engine.auto_orders(),
                    engine.context_overflow(),
                );
                value
            };
            let signature = signatures.get(name).context("missing physical model signature")?;
            ensure!(signature["model_content"].is_string(), "{name}: routing requires verifiable model content");
            let signature = identity(first, signature.clone());
            for r in model.replicas.iter().skip(1) {
                let entry = api::entry(&r.engine, model.long_tokens)?;
                ensure!(
                    identity(&r.engine, basal_core::rules::inference_signature(&entry)) == signature,
                    "{name} has inconsistent replica signatures"
                );
            }
            physical.insert(name, signature);
        }
        let mut policies = BTreeMap::new();
        for (alias, spec) in &config.cascades {
            let mut max_options = u64::MAX;
            let mut context = u64::MAX;
            let mut levels = Vec::new();
            let mut identities = Vec::new();
            for level in &spec.levels {
                let name = &level.model;
                let signature = physical.get(name).context("missing cascade model")?;
                let caps = capabilities.get(name).context("missing model capabilities")?;
                max_options = max_options.min(caps["options"]["max"].as_u64().context("missing option limit")?);
                context = context.min(caps["limits"]["context_tokens"].as_u64().context("missing context limit")?);
                identities.push(json!({"level":level, "inference":signature}));
                levels.push(Level {
                    model: name.clone(),
                    timeout: Duration::from_millis(level.timeout_ms),
                    threshold: level.escalate_below.or(level.review_below).context("missing routing threshold")?,
                });
            }
            let signature = decisions::cascade_signature(json!({
                "model":alias,"mode":"cascade","version":1,"policy":spec.policy,"levels":identities,
                "deadline_ms":spec.deadline_ms,"max_inflight":config.max_inflight,"on_failure":"error",
                "max_questions":64,"max_body_bytes":MAX_BODY,"max_response_bytes":MAX_RESPONSE
            }))?;
            let digest = signature["signature_sha256"].as_str().context("missing routing signature")?.to_owned();
            signatures.insert(alias.clone(), signature);
            let capabilities = json!({
                "version":crate::upstream::VERSION,"engine_version":concat!("basal-rs/",env!("CARGO_PKG_VERSION")),
                "model":alias,"mode":"cascade","endpoints":endpoints,
                "question_types":["choice","noul","score"],"decisions_question_types":[],
                "options":{"min":2,"max":max_options},
                "request":{"lang":["pl","en"],"media":[],"detail":[],"early_exit":[],"think":[],
                    "evidence":false,"coverage":[],"max_error":[],"trace":[false,true],
                    "errors":["request","per_question"],"media_upload":[]},
                "limits":{"max_branches":4096,"max_body_bytes":MAX_BODY,"max_response_bytes":MAX_RESPONSE,
                    "max_prompt_bytes":32<<20,"max_requests":config.max_inflight,"request_timeout_s":null,
                    "rank_max_candidates":0,"context_tokens":context,"max_depth":127,"decisions_max_questions":0,
                    "response_cache":null},
                "state_cache":null,"router":{"version":1,"policy":spec.policy,"levels":levels.len(),
                    "signature_sha256":digest,"deadline_ms":spec.deadline_ms,"max_questions":64}
            });
            policies.insert(
                alias.clone(),
                Policy {
                    name: alias.clone(),
                    digest,
                    levels,
                    max_options: usize::try_from(max_options)?,
                    capabilities,
                    deadline: Duration::from_millis(spec.deadline_ms),
                },
            );
        }
        Ok(Self {
            policies,
            slots: Arc::new(Semaphore::new(config.max_inflight)),
            shutdown: Shutdown { grace: Duration::from_millis(config.shutdown_grace_ms), until: Arc::default() },
        })
    }

    pub fn shutdown(&self) -> Shutdown {
        self.shutdown.clone()
    }

    pub fn get(&self, alias: &str) -> Option<&Policy> {
        self.policies.get(alias)
    }

    pub fn list(&self, app: &App) -> Value {
        Value::Array(self.policies.values().map(|p|json!({
            "name":p.name,"routes":p.capabilities["endpoints"],"available":p.available(app),"signature_sha256":p.digest
        })).collect())
    }
}

impl Policy {
    fn available(&self, app: &App) -> bool {
        self.levels.iter().all(|l| app.routes.get(&l.model).is_some_and(|r| r.replicas().iter().any(|r| r.available())))
    }

    pub fn capabilities(&self, app: &App) -> Value {
        let mut value = self.capabilities.clone();
        value["router"]["available"] = self.available(app).into();
        value
    }
}

pub(super) enum Failure {
    Dispatch(DispatchError),
    Overload(&'static str, DispatchError),
    Timeout,
    Unavailable,
}

impl From<DecideError> for Failure {
    fn from(e: DecideError) -> Self {
        Self::Dispatch(DispatchError::Api(e))
    }
}

impl From<anyhow::Error> for Failure {
    fn from(e: anyhow::Error) -> Self {
        DecideError::Internal(e).into()
    }
}

impl Failure {
    fn event(&self) -> &'static str {
        match self {
            Self::Dispatch(_) => "error",
            Self::Overload(limit, _) => limit,
            Self::Timeout => "timeout",
            Self::Unavailable => "unavailable",
        }
    }

    fn response(self) -> Response {
        let (status, code, message) = match self {
            Self::Dispatch(e) | Self::Overload(_, e) => return e.response(Dialect::Upstream),
            Self::Timeout => (StatusCode::GATEWAY_TIMEOUT, "ROUTE_TIMEOUT", "cascade deadline exceeded"),
            Self::Unavailable => (StatusCode::SERVICE_UNAVAILABLE, "ROUTE_UNAVAILABLE", "cascade unavailable"),
        };
        let id = decisions::current_id();
        super::error_response(status, json!({"code":code,"error":format!("{message} (request id {id})")}))
    }
}

/// A dropped HTTP future still accounts for the interrupted request and its current level.
struct Observation<'a> {
    metrics: Option<&'a metrics::Metrics>,
    alias: &'a str,
    call: Option<(usize, Instant)>,
    received: Option<Duration>,
    event: &'static str,
}

impl Drop for Observation<'_> {
    fn drop(&mut self) {
        if let Some(metrics) = self.metrics {
            if let Some((level, start)) = self.call {
                metrics.cascade_call(
                    self.alias,
                    level,
                    self.event,
                    self.received.unwrap_or_else(|| start.elapsed()).as_secs_f64(),
                );
            } else {
                metrics.cascade_event(self.alias, self.event);
            }
        }
    }
}

impl Registry {
    fn check(&self, deadline: Instant) -> Result<(), Failure> {
        let now = Instant::now();
        if now >= deadline || self.shutdown.until.get().is_some_and(|&end| now >= end) {
            return Err(Failure::Timeout);
        }
        Ok(())
    }

    // Tokio polls the inner future first. A late error must not mask an expired deadline.
    async fn bounded<T>(
        &self,
        deadline: Instant,
        run: impl std::future::Future<Output = Result<T, Failure>>,
    ) -> Result<T, Failure> {
        let result = timeout_at(deadline.into(), run).await.map_err(|_| Failure::Timeout)?;
        self.check(deadline)?;
        result
    }

    pub async fn handle(
        &self,
        app: &App,
        policy: &Policy,
        body: Value,
        input: Input,
        label: Option<RequestModel>,
        large: Option<LargeBodyPermit>,
    ) -> Response {
        if let Some(label) = label {
            label.set(&policy.name);
        }
        let mut obs = Observation {
            metrics: app.metrics.as_ref(),
            alias: &policy.name,
            call: None,
            received: None,
            event: "cancelled",
        };
        let deadline = input.arrived + policy.deadline;
        let mut logging = false;
        let run = async {
            let cached = app.response_cache.as_ref().and_then(|_| response_cache::take_admission());
            response_cache::bypass();
            if self.shutdown.until.get().is_some() {
                return Err(Failure::Unavailable);
            }
            self.check(deadline)?;
            let (slot, job) = match cached {
                Some(admission) => admission,
                None => Inflight::admit(app).map_err(|e| Failure::Overload("overloaded_inflight", e))?,
            };
            let permit = self.slots.clone().try_acquire_owned().map_err(|_| {
                Failure::Overload(
                    "overloaded_routing",
                    DispatchError::overloaded("Too many cascades", "overloaded: too many cascades in flight"),
                )
            })?;
            if input.multipart || input.bytes > MAX_BODY {
                return Err(api_usage_error("a cascade requires a JSON body up to 2 MiB").into());
            }
            let mut permits = BodyLimits { expanded: input.bytes > LARGE_INPUT_BYTES, media: false }
                .reserve(app, job, large)
                .map_err(|e| Failure::Overload("overloaded_large", e))?;
            permits.cascade = Some(Box::new(Slot {
                _permit: permit,
                _metric: app.metrics.as_ref().and_then(metrics::Metrics::cascade_slot),
                max_options: policy.max_options,
            }));
            let (body, mut permits, session, expanded) = tokio::task::spawn_blocking(move || {
                let session = Session::new(&body)?;
                let expanded = prepared_input_bytes(&body)?;
                Ok::<_, DecideError>((body, permits, session, expanded))
            })
            .await
            .context("cascade input worker")??;
            self.check(deadline)?;
            if expanded > LARGE_INPUT_BYTES {
                BodyLimits::reserve_large(app, &mut permits.large)
                    .map_err(|e| Failure::Overload("overloaded_large", e))?;
            }
            let (body, permits, review) = match &app.decisions {
                Some(log) => {
                    let (body, permits, hash) =
                        permits.hash(log, body, Some(input.arrived)).await.map_err(Failure::Dispatch)?;
                    (body, permits, Some(hash))
                }
                None => (body, permits, None),
            };
            self.check(deadline)?;
            let work = Work { body, permits, session };
            let (mut value, permits) = self.execute(app, policy, &slot, work, deadline).await?;
            self.check(deadline)?;
            if let (Some(log), Some(review)) = (&app.decisions, review) {
                let result = log
                    .record_cascade(review, value, || {
                        self.check(deadline)?;
                        logging = true;
                        Ok(())
                    })
                    .await;
                self.check(deadline)?;
                logging = false;
                value = result?;
            }
            let elapsed = (input.arrived.elapsed().as_secs_f64() * 1e5).round() / 100.0;
            value["usage"]["latency_ms"] = elapsed.into();
            let (value, bytes, _permits) = tokio::task::spawn_blocking(move || {
                let bytes = serde_json::to_vec(&value)?;
                ensure!(bytes.len() <= MAX_RESPONSE, "cascade response exceeded reserved size");
                Ok::<_, anyhow::Error>((value, bytes, permits))
            })
            .await
            .context("cascade output worker")??;
            Ok((value, bytes, _permits))
        };
        match self.bounded(deadline, run).await {
            Ok((value, bytes, _permits)) => {
                obs.event = "ok";
                if let Some(metrics) = &app.metrics {
                    metrics.cascade_answers(&policy.name, &value);
                }
                let response = ([(header::CONTENT_TYPE, "application/json")], bytes).into_response();
                super::stats::counted_response(&value, response)
            }
            Err(error) => {
                obs.event = error.event();
                if logging && matches!(error, Failure::Timeout) {
                    if let Some(metrics) = &app.metrics {
                        metrics.cascade_event(&policy.name, "log_timeout");
                    }
                    crate::warn!("request {} timed out awaiting decision log acknowledgement", decisions::current_id());
                }
                error.response()
            }
        }
    }

    async fn execute(
        &self,
        app: &App,
        policy: &Policy,
        slot: &Inflight,
        mut work: Work,
        deadline: Instant,
    ) -> Result<(Value, JobPermits), Failure> {
        let trace = work.body["trace"] == true;
        let mut steps = Vec::new();
        for (i, level) in policy.levels.iter().enumerate() {
            let number = i + 1;
            let count = work.body["questions"].as_object().context("missing cascade questions")?.len();
            work.body["model"] = level.model.clone().into();
            let start = Instant::now();
            let until = deadline.min(start + level.timeout);
            let mut obs = Observation {
                metrics: app.metrics.as_ref(),
                alias: &policy.name,
                call: Some((number, start)),
                received: None,
                event: "cancelled",
            };
            let request = async {
                let route = app.routes.get(&level.model).context("missing route for cascade")?;
                if !route.replicas().iter().any(|r| r.available()) {
                    return Err(Failure::Unavailable);
                }
                let _admitted = app.metrics.as_ref().map(|m| m.admitted(&level.model));
                let (tx, rx) = oneshot::channel();
                let job = Job {
                    small_rank: false,
                    body: work.body,
                    dialect: Dialect::Upstream,
                    arrived: start,
                    reply: ReplyTo::Level(tx),
                    _permits: work.permits,
                    load: None,
                    online_demand: None,
                    queued: Some(slot.queue()),
                };
                self.check(until)?;
                if !route.send(job) {
                    return Err(Failure::Unavailable);
                }
                let (body, permits, (reply, timing)) = rx.await.context("cascade worker stopped")?;
                Ok((body, permits, reply?, timing))
            };
            let result = self.bounded(until, request).await;
            obs.received = Some(start.elapsed());
            if let Err(e) = &result {
                obs.event = e.event();
            }
            let (mut body, permits, response, timing) = result?;
            if trace {
                steps.push(json!({"level":number,"model":level.model,"questions":count,
                    "lane":response["usage"]["lane"].as_str().unwrap_or("main"),
                    "queue_ms":timing.as_ref().map(|t|t.queue_ms),
                    "compute_ms":timing.map(|t|t.compute_ms)}));
            }
            let mut session = work.session;
            let last = number == policy.levels.len();
            let model = level.model.clone();
            let threshold = level.threshold;
            let validated = tokio::task::spawn_blocking(move || {
                let again = session.accept(&mut body, response, &model, number, threshold, last)?;
                Ok::<_, anyhow::Error>((Work { body, permits, session }, again))
            })
            .await
            .context("cascade decision worker");
            self.check(deadline)?;
            obs.event = "error";
            let (next, again) = validated??;
            obs.event = "ok";
            work = next;
            if !again {
                break;
            }
        }
        let (last, earlier) = policy.levels.split_last().context("missing cascade levels")?;
        let below: Vec<_> = earlier.iter().map(|l| l.threshold).collect();
        let threshold = last.threshold;
        let alias = policy.name.clone();
        let digest = policy.digest.clone();
        self.check(deadline)?;
        tokio::task::spawn_blocking(move || {
            let mut value = work.session.finish(&alias, &below, threshold, &digest)?;
            if trace {
                value["cascade"]["steps"] = Value::Array(steps);
            }
            // Reserve enough for a review marker per answer and the final wall time.
            let mut budget = Budget(MAX_RESPONSE - 64 - 16 * 64);
            if serde_json::to_writer(&mut budget, &value).is_err() {
                return Err(
                    api_usage_error("cascade output too large; request fewer questions or disable trace").into()
                );
            }
            Ok((value, work.permits))
        })
        .await
        .context("cascade response size worker")?
    }
}

struct Work {
    body: Value,
    permits: JobPermits,
    session: Session,
}

struct Budget(usize);

impl std::io::Write for Budget {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.checked_sub(data.len()).ok_or(std::io::ErrorKind::FileTooLarge)?;
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
