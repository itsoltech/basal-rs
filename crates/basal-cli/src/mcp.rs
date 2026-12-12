//! Official MCP SDK tools, optional embedded HTTP transport and remote stdio bridge.

mod navigation;

pub(crate) use navigation::{Navigation, NavigationArgs};

use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{ready, Poll};
use std::time::Duration;

use anyhow::{Context, Result};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ClientNotification, ClientRequest, ContentBlock,
    GetExtensions, Implementation, JsonRpcMessage, ListToolsResult, PaginatedRequestParams, RequestId,
    ServerCapabilities, ServerConfig, ServerResult, Tool, ToolAnnotations,
};
use rmcp::service::{NotificationContext, RequestContext, RxJsonRpcMessage, TxJsonRpcMessage};
use rmcp::transport::async_rw::AsyncRwTransport;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::{StdioReader, StreamableHttpServerConfig, StreamableHttpService, Transport};
use rmcp::{ErrorData, RoleServer, ServerHandler, Service, ServiceExt};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufRead, AsyncRead, BufReader, ReadBuf};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;

use crate::cascade_json;
use crate::client::cascade::{Catalog, Policy};

/// Matches the ordinary native HTTP body limit. Checked by the SDK before JSON parsing.
const MAX_BODY: usize = 2 * 1024 * 1024;
const STDIO_INFLIGHT: usize = 4;

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Switch {
    On,
    #[default]
    Off,
}

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Running basal server; API endpoints are appended to its path. No query or fragment
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    url: String,
    /// Finite positive seconds per HTTP decision request
    #[arg(long, default_value = "60", value_parser = positive_timeout)]
    timeout: Duration,
    /// Environment variable with the API key (`basal keys`, scope inference); unset or empty sends no key
    #[arg(long, default_value = "BASAL_API_KEY")]
    key_env: String,
    /// Explicit API key (prefer the environment to keep it out of process arguments)
    #[arg(long)]
    api_key: Option<String>,
    /// Model id or review cascade alias (cascades cannot be used with --tree)
    #[arg(long)]
    model: Option<String>,
    /// Expose navigate and read_page over this local basal navigate tree
    #[arg(long, value_name = "TREE.jsonl")]
    tree: Option<std::path::PathBuf>,
    /// Navigator settings as a JSON object
    #[arg(long, value_name = "JSON", requires = "tree")]
    navigate: Option<String>,
}

fn positive_timeout(value: &str) -> std::result::Result<Duration, String> {
    let seconds = value.parse::<f64>().map_err(|e| e.to_string())?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err("timeout must be finite and positive".into());
    }
    let duration = Duration::try_from_secs_f64(seconds).map_err(|e| e.to_string())?;
    if duration.is_zero() {
        return Err("timeout must be at least one nanosecond".into());
    }
    Ok(duration)
}

#[derive(Clone)]
enum Backend {
    Embedded(crate::serve::McpDispatch),
    Remote { client: reqwest::Client, url: reqwest::Url, policy: Option<Policy> },
}

#[derive(Clone)]
pub(crate) struct Tools {
    backend: Backend,
    model_name: String,
    models: Arc<[String]>,
    fixed_model: Option<String>,
    navigation: Option<Navigation>,
}

/// One MCP call keeps the same model and HTTP context across all ranking stages.
struct Decision<'a> {
    backend: &'a Backend,
    context: &'a RequestContext<RoleServer>,
    model: Option<&'a str>,
}

impl Decision<'_> {
    async fn ask(&self, mut body: Value) -> Result<Value> {
        anyhow::ensure!(!self.context.ct.is_cancelled(), "MCP request cancelled");
        if let Some(model) = self.model {
            body["model"] = model.into();
        }
        match self.backend {
            Backend::Embedded(dispatch) => dispatch.decide(body, self.context).await,
            Backend::Remote { client, url, policy } => remote_decide(client, url, body, policy.as_ref()).await,
        }
    }
}

impl Tools {
    fn is_cascade(&self) -> bool {
        matches!(&self.backend, Backend::Remote { policy: Some(_), .. })
    }

    fn names(&self) -> impl Iterator<Item = &'static str> {
        ["decide", "decide_many"]
            .into_iter()
            .chain((self.models.len() > 1).then_some("list_models"))
            .chain(self.navigation.is_some().then_some(["navigate", "read_page"]).into_iter().flatten())
    }
}

impl ServerHandler for Tools {
    fn get_info(&self) -> ServerConfig {
        let config = ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("basal", env!("CARGO_PKG_VERSION")));
        if self.is_cascade() {
            return config.with_instructions(format!(
                "basal ({}) is a review cascade for independent choice, noul and score questions. \
                 Act only on successful answers with automated=true and abstain=false. \
                 An abstention is a proposal for a human reviewer. No review task has been created.",
                self.model_name
            ));
        }
        config.with_instructions(format!(
                "basal ({}) answers typed questions about a state, returning calibrated \
                 probabilities. With native thinking enabled it may generate bounded reasoning before a second \
                 decision readout; thinking is off by default. Use it for routing, yes/no checks, scores and label sets. \
                 Put every fact and rule \
                 needed in state: the model decides only from what it reads. Ask one condition per yes/no question; \
                 use multi for several labels. Describe what each option means; offer a cannot-be-determined \
                 option when information may be missing. Ask in the state's language (Polish or English). Compute \
                 numbers and dates yourself, then ask a decision about them. Use decide_many for questions over \
                 the same state. Confidence is the calibrated probability of the returned answer; below your \
                 task's required confidence, check the case or ask the user. 2–255 options per question (basal-1.x: \
                 2–10).{}{}",
                self.model_name,
                if self.models.len() > 1 { " Use list_models and pass a loaded model id as model." } else { "" },
                if self.navigation.is_some() {
                    " Use navigate with the user's question or conversation to find passages, then read_page with a page or node id."
                } else { "" }
            ))
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> std::result::Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult {
            tools: self.names().filter_map(|name| self.get_tool(name)).collect(),
            ..Default::default()
        })
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        let name = self.names().find(|&n| n == name)?;
        let multi = self.models.len() > 1;
        Some(match name {
            "list_models" => tool(name, "List the loaded model ids.", json!({}), &[], false),
            "read_page" => tool(
                name,
                "Read a node, its first 100 children and passages in reading order. Its own text and passages \
                 each have a separate max_chars budget.",
                json!({
                    "id": {"type":"string", "description":"A page id from navigate or any node id in this collection."},
                    "max_chars": {"type":"integer", "minimum":100, "maximum":1000000, "default":20000}
                }),
                &["id"],
                false,
            ),
            "navigate" => tool(
                name,
                "Find passages that answer a query or the latest conversation turns. Returns passages best first, \
                 rank request count and latency_ms.",
                json!({
                    "query": {"type":["string","null"], "description":"The user's question. Give either query or turns."},
                    "turns": {
                        "type":["array","null"], "description":"Conversation, oldest first.",
                        "items":{"anyOf":[
                            {"type":"string"},
                            {"type":"object","required":["text"],"properties":{
                                "text":{"type":"string"}, "role":{"type":"string","description":"user or agent"}
                            }}
                        ]}
                    },
                    "k": {"type":"integer","minimum":1,"maximum":100,"default":10},
                    "pin": {"type":["array","null"],"items":{"type":"string"},
                            "description":"Node ids kept at their level."},
                    "extra": {"type":["array","null"],"items":{"type":"string"},
                              "description":"Passage ids added before final ranking."}
                }),
                &[],
                multi,
            ),
            _ => decision_tool(name == "decide_many", multi, self.is_cascade()),
        })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> std::result::Result<CallToolResponse, ErrorData> {
        let Some(name) = self.names().find(|&name| name == request.name) else {
            return Err(ErrorData::invalid_params(format!("unknown tool: {}", request.name), None));
        };
        let result = async {
            anyhow::ensure!(context.extensions.get::<DuplicateKeys>().is_none(), cascade_json::DUPLICATE_KEY);
            let mut args = request.arguments.unwrap_or_default();
            if name == "list_models" {
                anyhow::ensure!(args.is_empty(), "list_models takes no arguments");
                return Ok(json!({"models": self.models.as_ref()}));
            }
            let selected = if self.models.len() > 1 && name != "read_page" {
                args.remove("model").filter(|v| !v.is_null())
            } else {
                None
            };
            let model = match &selected {
                Some(v) => Some(v.as_str().context("model must be a string")?),
                None => self.fixed_model.as_deref(),
            };
            let decision = Decision { backend: &self.backend, context: &context, model };
            if matches!(name, "navigate" | "read_page") {
                let navigation = self.navigation.as_ref().context("navigation is disabled")?;
                return navigation.call(name, Value::Object(args), &decision).await;
            }
            let response = decision.ask(native_body(name, args)?).await?;
            let mut response = match response {
                Value::Object(response) => response,
                _ => anyhow::bail!("basal response is not an object"),
            };
            if name == "decide_many" {
                return Ok(Value::Object(response));
            }
            let model = response.remove("model").context("basal response has no model")?;
            let mut answers = response.remove("answers").context("basal response has no answers")?;
            let answer = answers.get_mut("answer").context("basal response has no answer")?.take();
            let mut answer = match answer {
                Value::Object(answer) => answer,
                _ => anyhow::bail!("basal answer is not an object"),
            };
            let mut result = Map::new();
            result.insert("model".into(), model);
            if self.is_cascade() {
                let physical = answer.remove("model").context("missing cascade answer model")?;
                answer.insert("answered_model".into(), physical);
                answer.insert("cascade".into(), response.remove("cascade").context("missing cascade summary")?);
            }
            result.append(&mut answer);
            Ok::<_, anyhow::Error>(Value::Object(result))
        };
        // SDK cancellation drops the native receiver / reqwest future and all attached permits.
        let result = tokio::select! {
            biased;
            _ = context.ct.cancelled() => Err(anyhow::anyhow!("MCP request cancelled")),
            result = result => result,
        };
        Ok(match result {
            Ok(value) => CallToolResult::structured(value),
            Err(error) => CallToolResult::error(vec![ContentBlock::text(format!("{error:#}"))]),
        }
        .into())
    }
}

fn decision_tool(many: bool, multi: bool, cascade: bool) -> Tool {
    let mut properties = Map::new();
    properties.insert(
        "state".into(),
        json!({
            "type": ["string", "object"],
            "description": "The text or JSON object the decision is based on, with every fact and rule it needs."
        }),
    );
    let (name, description, required) = if many {
        properties.insert("questions".into(), json!({
            "type": "object", "additionalProperties": {"type":"object"},
            "description": "Named HTTP questions: choice, noul, score, multi, act, tool or rank. Use instructions and criteria. \
                Choice/noul/score accept coverage and max_error; noul/score also decision_rule. Multi accepts threshold, \
                min, max, objective, exclusive, fallback and fallback_threshold. Act takes costs. Tool takes tools, extra, \
                rank or multi. Rank requires candidates and instructions containing {candidate}, with optional chunk, top, \
                limit, label, list_title, prior, order, choice_context and choice_instructions. Pass ask_if, depends_on, \
                option_keys and evidence where supported."
        }));
        properties.insert("trace".into(), json!({"type":"boolean","description":"Include a trace for each question."}));
        properties.insert(
            "media".into(),
            json!({"type":"array","items":{"type":"object","required":["type","data"],
            "properties":{"type":{"enum":["image","audio"]},"data":{"type":"string","description":"Base64 data"}}}}),
        );
        properties.insert("detail".into(), json!({"enum":["default","high"]}));
        properties.insert("errors".into(), json!({"enum":["request","per_question"]}));
        (
            "decide_many",
            "Answer several typed questions about one state, all native HTTP question types, \
         including cost-aware actions with deferral, and next-tool selection. Returns the full native response: \
         answers, model, usage and optional trace.",
            vec!["state", "questions"],
        )
    } else {
        properties.insert(
            "question".into(),
            json!({
                "type": "string", "description": "The question: one condition, phrased for the state."
            }),
        );
        properties.insert("type".into(), json!({
            "enum": ["choice", "noul", "score", "multi"], "default": "choice",
            "description": "choice: one option; noul: probability of yes; score: ordered level; multi: every applicable option."
        }));
        properties.insert(
            "options".into(),
            json!({
                "anyOf": [
                    {"type": "object", "additionalProperties": {"type": ["string", "null"]}},
                    {"type": "array", "items": {"type": "string"}}, {"type": "null"}
                ], "default": null,
                "description": "choice/multi: key -> meaning, or list of keys; score: levels, lowest first; \
                 noul: optional {true: meaning, false: meaning}. Option insertion order is preserved."
            }),
        );
        (
            "decide",
            "Answer one typed question about a state with calibrated probabilities. Returns choice, noul, \
         score or selected, probabilities and confidence, plus the actual model name.",
            vec!["state", "question"],
        )
    };
    properties.insert(
        "lang".into(),
        json!({
            "enum": ["pl", "en", null], "default": null,
            "description": "Prompt language; default Polish if state/question has Polish diacritics, otherwise English."
        }),
    );
    if cascade {
        let description = if many {
            properties.remove("media");
            properties.remove("detail");
            properties["questions"]["description"] =
                "Independent choice, noul or score questions. No gates, evidence, decision rules or risk limits."
                    .into();
            properties["questions"]["maxProperties"] = 64.into();
            "Return the full review cascade response. Check each answer's automated and abstain flags."
        } else {
            properties["type"]["enum"] = json!(["choice", "noul", "score"]);
            properties["type"]["description"] = "One option, probability of yes, or ordered level.".into();
            properties["options"]["description"] =
                "Choice keys or descriptions, score levels in order, or optional true and false meanings for noul."
                    .into();
            "Return a decision with model (alias), answered_model, cascade, automated and abstain."
        };
        return tool(name, description, Value::Object(properties), &required, multi);
    }
    properties.insert(
        "think".into(),
        json!({"enum":["off","auto","force"],
        "description":"Optional native thinking override; requires an enabled supported server."}),
    );
    properties.insert(
        "think_text".into(),
        json!({"type":"boolean",
        "description":"Include generated reasoning text when a thought succeeds (default false)."}),
    );
    properties.insert("early_exit".into(), json!({"type":["string","null"],
        "description":"Trained exit policy from model metadata, or null for its default. Requires an enabled trained-head backend, even for explicit off."}));
    tool(name, description, Value::Object(properties), &required, multi)
}

fn tool(name: &'static str, description: &'static str, mut properties: Value, required: &[&str], multi: bool) -> Tool {
    if multi {
        properties["model"] = json!({"type":["string","null"],"description":"A loaded model id from list_models."});
    }
    let mut schema = Map::new();
    schema.insert("type".into(), "object".into());
    schema.insert("properties".into(), properties);
    schema.insert("additionalProperties".into(), false.into());
    if !required.is_empty() {
        schema.insert("required".into(), json!(required));
    }
    Tool::new(name, description, schema)
        .with_annotations(ToolAnnotations::new().read_only(true).destructive(false).idempotent(true).open_world(false))
}

/// Only native fields cross the inference boundary; JSON-RPC metadata and tool arguments never become API fields.
/// Values/Map retain options, question and criteria order through both transports.
fn native_body(name: &str, mut args: Map<String, Value>) -> Result<Value> {
    let state = args.remove("state").context("state is required")?;
    anyhow::ensure!(state.is_string() || state.is_object(), "state must be a string or object");
    let mut body = Map::new();
    body.insert("state".into(), state);
    for field in ["think", "think_text", "early_exit"] {
        if let Some(value) = args.remove(field) {
            body.insert(field.into(), value);
        }
    }
    if let Some(lang) = args.remove("lang").filter(|v| !v.is_null()) {
        anyhow::ensure!(matches!(lang.as_str(), Some("pl" | "en")), "lang must be pl, en or null");
        body.insert("lang".into(), lang);
    }
    if name == "decide_many" {
        let questions = args.remove("questions").context("questions is required")?;
        anyhow::ensure!(
            questions.as_object().is_some_and(|q| q.values().all(Value::is_object)),
            "questions must map names to native question objects"
        );
        body.insert("questions".into(), questions);
        for field in ["trace", "errors", "media", "detail"] {
            if let Some(value) = args.remove(field) {
                body.insert(field.into(), value);
            }
        }
    } else {
        let question = args.remove("question").context("question is required")?;
        anyhow::ensure!(question.is_string(), "question must be a string");
        let kind = args.remove("type").unwrap_or_else(|| json!("choice"));
        anyhow::ensure!(
            matches!(kind.as_str(), Some("choice" | "noul" | "score" | "multi")),
            "type must be choice, noul, score or multi"
        );
        let mut answer = Map::new();
        answer.insert("type".into(), kind);
        answer.insert("instructions".into(), question);
        if let Some(options) = args.remove("options").filter(|v| !v.is_null()) {
            anyhow::ensure!(
                match &options {
                    Value::Object(map) => map.values().all(|v| v.is_string() || v.is_null()),
                    Value::Array(list) => list.iter().all(Value::is_string),
                    _ => false,
                },
                "options must be a string-to-string/null object, a string list or null"
            );
            answer.insert("criteria".into(), options);
        }
        let mut questions = Map::new();
        questions.insert("answer".into(), Value::Object(answer));
        body.insert("questions".into(), Value::Object(questions));
    }
    if let Some(field) = args.keys().next() {
        anyhow::bail!("unknown {name} argument: {field}");
    }
    Ok(Value::Object(body))
}

pub(crate) fn http_service(
    dispatch: crate::serve::McpDispatch,
    addr: SocketAddr,
    model_name: String,
    stop: CancellationToken,
    navigation: Option<Navigation>,
) -> StreamableHttpService<Tools, LocalSessionManager> {
    // Explicit allowlists keep Origin validation enabled and include the actual listening port, IPv6 brackets,
    // and a concrete non-loopback bind. Wildcard binds do not turn DNS rebinding protection off.
    let mut hosts = vec![
        format!("localhost:{}", addr.port()),
        format!("127.0.0.1:{}", addr.port()),
        format!("[::1]:{}", addr.port()),
    ];
    if !addr.ip().is_unspecified() {
        hosts.push(addr.to_string());
    }
    let origins: Vec<_> = hosts.iter().map(|host| format!("http://{host}")).collect();
    let config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_stateless_protocol_metadata_required(false)
        .with_max_request_body_bytes(MAX_BODY)
        .with_cancellation_token(stop)
        .with_allowed_hosts(hosts)
        .with_allowed_origins(origins)
        .enforce_origin_validation();
    let models = dispatch.model_names().into();
    let tools = Tools { backend: Backend::Embedded(dispatch), model_name, models, fixed_model: None, navigation };
    StreamableHttpService::new(move || Ok(tools.clone()), Arc::new(LocalSessionManager::default()), config)
}

async fn response_bytes(mut response: reqwest::Response, limit: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(
        response.content_length().is_none_or(|n| n <= limit as u64),
        "basal response exceeds {limit} bytes"
    );
    let mut bytes = Vec::new();
    while let Some(chunk) =
        response.chunk().await.map_err(reqwest::Error::without_url).context("reading basal response")?
    {
        anyhow::ensure!(chunk.len() <= limit.saturating_sub(bytes.len()), "basal response exceeds {limit} bytes");
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Appends API segments to the base path (`http://proxy/basal/` -> `http://proxy/basal/v1/basal`), keeping existing
/// percent-encoded segments. `Url::join` with an absolute path would drop the base path.
fn endpoint(base: &reqwest::Url, path: [&str; 2]) -> Result<reqwest::Url> {
    let mut url = base.clone();
    url.path_segments_mut().map_err(|()| anyhow::anyhow!("--url cannot be a base URL"))?.pop_if_empty().extend(path);
    Ok(url)
}

async fn remote_decide(
    client: &reqwest::Client,
    url: &reqwest::Url,
    body: Value,
    policy: Option<&Policy>,
) -> Result<Value> {
    let bytes = serde_json::to_vec(&body)?;
    let expected = policy.map(|p| p.expect_response(body));
    let response = client
        .post(url.clone())
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(bytes)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .context("POST /v1/basal")?;
    let status = response.status();
    let retry = response.headers().get(reqwest::header::RETRY_AFTER).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let bytes = response_bytes(response, MAX_BODY).await?;
    if status != reqwest::StatusCode::OK {
        let message = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| {
                let error = v.get("error")?;
                error.as_str().or_else(|| error.get("message")?.as_str()).map(str::to_owned)
            })
            .unwrap_or_else(|| status.canonical_reason().unwrap_or("decision failed").into());
        anyhow::bail!(
            "basal server {}: {message}{}",
            status.as_u16(),
            retry.map(|v| format!("; Retry-After: {v}")).unwrap_or_default()
        );
    }
    let response = cascade_json::response(&bytes, policy.is_some()).context("decoding basal response")?;
    crate::client::cascade::verify_response(expected, &response)?;
    Ok(response)
}

async fn discovery(client: &reqwest::Client, url: reqwest::Url, cascade: bool) -> Result<Value> {
    let response = client
        .get(url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .context("basal model discovery")?;
    anyhow::ensure!(response.status().is_success(), "basal model discovery returned {}", response.status());
    let bytes = response_bytes(response, 64 * 1024).await?;
    cascade_json::response(&bytes, cascade).context("decoding basal model discovery")
}

async fn remote_target(
    client: &reqwest::Client,
    base: &reqwest::Url,
    model: Option<&str>,
) -> Result<(String, Option<Policy>)> {
    let Some(name) = model else {
        // The name is only a hint for MCP instructions. The server still selects its default.
        let name = discovery(client, endpoint(base, ["v1", "models"])?, false)
            .await
            .ok()
            .and_then(|v| v["models"][0]["name"].as_str().map(str::to_owned));
        return Ok((name.unwrap_or_else(|| "basal".into()), None));
    };
    if !name.starts_with("cascade-") {
        return Ok((name.to_owned(), None));
    }
    let models = discovery(client, endpoint(base, ["v1", "models"])?, true).await?;
    let catalog: Catalog = serde_json::from_value(models).context("invalid /v1/models response")?;
    let Some(declaration) = catalog.lookup(name)? else {
        return Ok((name.to_owned(), None));
    };
    let mut url = endpoint(base, ["v1", "capabilities"])?;
    url.query_pairs_mut().append_pair("model", name);
    let policy = declaration.verify(&discovery(client, url, true).await?, "/v1/basal")?;
    Ok((name.to_owned(), Some(policy)))
}

#[derive(Clone)]
struct DuplicateKeys;

/// rmcp hands us already decoded maps, including decide_many.questions and decide.options.
/// Pass through at most one line per read. AsyncRwTransport consumes it before reading another,
/// so even skipped messages and cancelled reads leave the flag paired with the right call.
/// Returning an I/O error here would close the entire session.
enum StdioInput {
    Plain(StdioReader),
    Cascade { reader: BufReader<StdioReader>, line: Vec<u8>, duplicate: Arc<AtomicBool> },
}

impl AsyncRead for StdioInput {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        let (reader, line, duplicate) = match self.get_mut() {
            Self::Plain(reader) => return Pin::new(reader).poll_read(cx, buf),
            Self::Cascade { reader, line, duplicate } => (reader, line, duplicate),
        };
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        let available = ready!(Pin::new(&mut *reader).poll_fill_buf(cx))?;
        let chunk = &available[..available.len().min(buf.remaining())];
        let newline = chunk.iter().position(|&b| b == b'\n');
        let payload = newline.unwrap_or(chunk.len());
        // Keep only payload bytes. The SDK handles oversized lines and owns the final EOF decision.
        line.extend_from_slice(&chunk[..payload.min(MAX_BODY - line.len())]);
        if newline.is_some() || chunk.is_empty() {
            let json = line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line);
            duplicate.store(basal_core::manifest::validate_unique_keys(json).is_err(), Ordering::Relaxed);
            line.clear();
        }
        let n = payload + usize::from(newline.is_some());
        buf.put_slice(&chunk[..n]);
        Pin::new(reader).consume(n);
        Poll::Ready(Ok(()))
    }
}

/// Bound SDK stdio parsing and outstanding requests, including responses blocked on stdout. This adapter uses
/// SDK messages/codecs unchanged; the small ID map transfers admission permits to terminal write futures.
struct BoundedStdio {
    inner: AsyncRwTransport<RoleServer, StdioInput, rmcp::transport::StdioWriter>,
    duplicate: Arc<AtomicBool>,
    slots: Arc<Semaphore>,
    pending: PendingStdio,
    decoding: Arc<Semaphore>,
    /// receive() is polled inside the SDK select loop. Keep a partially written rejection across dropped polls.
    rejection: Option<StdioRejection>,
    stop: CancellationToken,
}

struct StdioRejection {
    write: Pin<Box<dyn Future<Output = std::io::Result<()>> + Send>>,
    _decoding: Arc<OwnedSemaphorePermit>,
}

struct PendingRequest {
    _permit: Arc<OwnedSemaphorePermit>,
    cancellation: Option<CancellationToken>,
}

type PendingStdio = Arc<Mutex<HashMap<RequestId, PendingRequest>>>;

/// SDK service cancellation intentionally suppresses a response. Release its pending output permit there too,
/// rather than waiting for a send that will never happen. Handler extensions retain their allocation permit.
struct StdioTools {
    tools: Tools,
    pending: PendingStdio,
}

impl Service<RoleServer> for StdioTools {
    async fn handle_request(
        &self,
        request: ClientRequest,
        context: RequestContext<RoleServer>,
    ) -> std::result::Result<ServerResult, ErrorData> {
        let ct = context.ct.clone();
        let id = context.id.clone();
        if let Some(pending) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&id) {
            pending.cancellation = Some(ct.clone());
        }
        let result = self.tools.handle_request(request, context).await;
        if ct.is_cancelled() {
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        }
        result
    }

    async fn handle_notification(
        &self,
        notification: ClientNotification,
        context: NotificationContext<RoleServer>,
    ) -> std::result::Result<(), ErrorData> {
        let cancelled = match &notification {
            ClientNotification::CancelledNotification(notification) => notification.params.request_id.clone(),
            _ => None,
        };
        let result = self.tools.handle_notification(notification, context).await;
        // Cancellation can arrive after the request handler returned but before the SDK picked its response.
        // The SDK then suppresses that response. Its notification path cancels the context before calling us.
        if let Some(id) = cancelled {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if pending
                .get(&id)
                .is_some_and(|request| request.cancellation.as_ref().is_some_and(CancellationToken::is_cancelled))
            {
                pending.remove(&id);
            }
        }
        result
    }

    fn get_info(&self) -> ServerConfig {
        ServerHandler::get_info(&self.tools)
    }
}

impl Transport<RoleServer> for BoundedStdio {
    type Error = std::io::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleServer>,
    ) -> impl Future<Output = std::io::Result<()>> + Send + 'static {
        let id = match &item {
            JsonRpcMessage::Response(response) => Some(response.id.clone()),
            JsonRpcMessage::Error(error) => error.id.clone(),
            _ => None,
        };
        // Transfer the output permit into the write future before spawning it. Cancellation notifications can
        // release a handler awaiting SDK dispatch, but cannot release a response already blocked on stdout.
        let permit = id.as_ref().and_then(|id| self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(id));
        let suppressed = id.is_some() && permit.is_none();
        let stop = self.stop.clone();
        let send = (!suppressed).then(|| self.inner.send(item));
        async move {
            let result = match send {
                Some(send) => tokio::select! {
                    result = send => result,
                    _ = stop.cancelled() => Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted, "MCP stdio shutting down",
                    )),
                },
                None => Ok(()), // a cancelled request whose response the SDK had already picked up
            };
            drop(permit);
            if result.is_err() {
                stop.cancel();
            }
            result
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleServer>> {
        loop {
            if let Some(rejection) = &mut self.rejection {
                let result = rejection.write.as_mut().await;
                self.rejection = None;
                if result.is_err() {
                    self.stop.cancel();
                    return None;
                }
            }
            // Exactly one bounded SDK parser, plus at most four outstanding request/response allocations.
            // Notification handlers retain this decode slot, so they cannot accumulate detached tasks either.
            let decoding = Arc::new(self.decoding.clone().acquire_owned().await.ok()?);
            // EOF or a read error ends input only. Keeping `stop` uncancelled lets the SDK's bounded (5 s) drain
            // still write replies of running calls; its close() then cancels the rest and any blocked write.
            let mut message = self.inner.receive().await?;
            match &mut message {
                JsonRpcMessage::Request(request) => {
                    let slot = match self.slots.clone().try_acquire_owned() {
                        Ok(slot) => Arc::new(slot),
                        Err(_) => {
                            // Retain exactly one rejection across SDK select cancellations; do not spawn a queue.
                            let reply = if matches!(request.request, ClientRequest::CallToolRequest(_)) {
                                let mut result = CallToolResult::error(vec![ContentBlock::text(
                                    "MCP stdio bridge overloaded: at most four outstanding requests; retry after a short delay",
                                )]);
                                // This reply bypasses the SDK's legacy-peer cleanup. Absent resultType means
                                // "complete" in every protocol version.
                                result.result_type = None;
                                JsonRpcMessage::response(ServerResult::CallToolResult(result), request.id.clone())
                            } else {
                                JsonRpcMessage::error(
                                    ErrorData::internal_error("MCP stdio bridge overloaded", None),
                                    Some(request.id.clone()),
                                )
                            };
                            self.rejection =
                                Some(StdioRejection { write: Box::pin(self.inner.send(reply)), _decoding: decoding });
                            continue;
                        }
                    };
                    let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                    if pending.contains_key(&request.id) {
                        crate::warn!("MCP stdio: duplicate in-flight request ID; closing transport");
                        self.stop.cancel();
                        return None;
                    }
                    request.request.extensions_mut().insert(slot.clone());
                    if self.duplicate.load(Ordering::Relaxed) {
                        request.request.extensions_mut().insert(DuplicateKeys);
                    }
                    pending.insert(request.id.clone(), PendingRequest { _permit: slot, cancellation: None });
                }
                JsonRpcMessage::Notification(notification) => {
                    notification.notification.extensions_mut().insert(decoding);
                }
                _ => {}
            }
            return Some(message);
        }
    }

    async fn close(&mut self) -> std::io::Result<()> {
        self.stop.cancel();
        // Drop a paused rejection write before SDK close tries to take the writer mutex.
        self.rejection = None;
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.inner.close().await
    }
}

pub(crate) fn run(args: Args) -> Result<()> {
    let mut url = reqwest::Url::parse(&args.url).context("--url")?;
    anyhow::ensure!(
        matches!(url.scheme(), "http" | "https") && url.host_str().is_some(),
        "--url requires an HTTP(S) host"
    );
    anyhow::ensure!(url.query().is_none() && url.fragment().is_none(), "--url must not contain a query or fragment");
    anyhow::ensure!(url.username().is_empty() && url.password().is_none(), "--url cannot include credentials");
    let path = url.path().trim_end_matches('/');
    if let Some(base) = path.strip_suffix("/v1/basal").or_else(|| path.strip_suffix("/v1/systemone")) {
        let base = base.to_owned();
        url.set_path(&base);
    }
    let navigation = NavigationArgs { mcp_tree: args.tree, mcp_navigate: args.navigate }.load()?;
    let decide = endpoint(&url, ["v1", "basal"])?;
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async move {
        let stop = CancellationToken::new();
        let _stop = stop.clone().drop_guard();
        let mut headers = reqwest::header::HeaderMap::new();
        match args.api_key.map(Ok).unwrap_or_else(|| std::env::var(&args.key_env)) {
            Ok(key) if !key.is_empty() => {
                let mut authorization = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
                    .map_err(|_| anyhow::anyhow!("invalid API key"))?;
                authorization.set_sensitive(true);
                headers.insert(reqwest::header::AUTHORIZATION, authorization);
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => {}
            Err(std::env::VarError::NotUnicode(_)) => anyhow::bail!("{} must contain UTF-8 text", args.key_env),
        }
        let client = reqwest::Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(args.timeout)
            .build()
            .context("basal HTTP client")?;
        let (name, policy) = tokio::select! {
            result = remote_target(&client, &url, args.model.as_deref()) => result?,
            _ = crate::serve::shutdown_signal() => return Ok(()),
        };
        anyhow::ensure!(policy.is_none() || navigation.is_none(), "a review cascade cannot be used with --tree");
        let pending = Arc::new(Mutex::new(HashMap::new()));
        let tools = StdioTools {
            tools: Tools {
                backend: Backend::Remote { client, url: decide, policy },
                model_name: name,
                models: Arc::from([]),
                fixed_model: args.model,
                navigation,
            },
            pending: pending.clone(),
        };
        let (read, write) = rmcp::transport::stdio_pipes();
        let duplicate = Arc::new(AtomicBool::new(false));
        let read = if tools.tools.is_cascade() {
            StdioInput::Cascade { reader: BufReader::new(read), line: Vec::new(), duplicate: duplicate.clone() }
        } else {
            StdioInput::Plain(read)
        };
        let transport = BoundedStdio {
            inner: AsyncRwTransport::new(read, write).with_max_line_length(MAX_BODY),
            duplicate,
            slots: Arc::new(Semaphore::new(STDIO_INFLIGHT)),
            pending,
            decoding: Arc::new(Semaphore::new(1)),
            rejection: None,
            stop: stop.clone(),
        };
        let service = tokio::select! {
            service = tools.serve_with_ct(transport, stop.clone()) => service.context("MCP stdio initialization")?,
            _ = crate::serve::shutdown_signal() => return Ok(()),
        };
        let waiting = service.waiting();
        tokio::pin!(waiting);
        tokio::select! {
            result = &mut waiting => { result.context("MCP stdio transport")?; }
            _ = crate::serve::shutdown_signal() => {
                stop.cancel();
                waiting.await.context("MCP stdio shutdown")?;
            }
        }
        Ok(())
    });
    // Tokio's fallback stdio reader may block on a terminal. MCP hosts use pipes; do not wait for a terminal read
    // after a signal. Transport/reqwest tasks are cancelled before the runtime is released.
    runtime.shutdown_timeout(Duration::from_secs(2));
    result
}
