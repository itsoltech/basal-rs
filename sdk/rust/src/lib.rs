//! Async HTTP client for the native Basal endpoint (`POST /v1/basal`).
//!
//! Reuse a [`Client`] to share its connection pool. The server validates requests and computes decisions;
//! this crate preserves native probabilities and confidence. No GPU runtime or automatic retries are needed.
//! See `examples/decide.rs` for usage. Dropping an in-flight future cancels the client-side request.

mod media;
pub use media::*;
mod batches;
pub use batches::*;
mod batch_resources;
pub use batch_resources::*;
mod rank;
pub use rank::*;
mod capabilities;
pub use capabilities::*;
mod outcomes;
pub use outcomes::*;
mod questions;
pub use questions::*;
mod routing;

use std::{fmt, net::IpAddr, time::Duration};

use bytes::Bytes;
use http::{Method, Request, Uri};
use http_body_util::{BodyExt, Full};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::{
    client::legacy::connect::HttpConnector,
    rt::{TokioExecutor, TokioTimer},
};

use http::header::{HeaderMap, HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER, USER_AGENT};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{Map, Value};

/// A native question type.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    /// Choose one of 2–255 options.
    Choice,
    /// Probability of "yes".
    Noul,
    /// Weighted mean of 2–255 ordered levels, indexed from zero.
    Score,
    /// Select labels independently (basal-1.5).
    Multi,
    /// Select the action with minimum expected cost (basal-1.5).
    Act,
    /// Select a tool or a set of tools without executing them.
    Tool,
    /// Experimental candidate ranking with optional final choice.
    Rank,
}

/// Native question. Criteria and cost matrices are JSON objects or arrays; preserve their order.
/// Additional native fields (including future extensions) go in `extra`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Question {
    /// Question type, serialized as `type`.
    #[serde(rename = "type")]
    pub kind: QuestionType,
    /// Instruction text, or another JSON value accepted by the native API.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    /// Native criteria object or ordered list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub criteria: Option<Value>,
    /// Ordered rank candidate map or list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidates: Option<Value>,
    /// Conditions keyed by earlier answers, evaluated by the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ask_if: Option<indexmap::IndexMap<String, Vec<Value>>>,
    /// Question dependencies validated by the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depends_on: Option<Vec<String>>,
    /// Target coverage for a choice, noul or score answer set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f64>,
    /// Certified error target for abstention or deferral.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_error: Option<f64>,
    /// Optional rule ID for noul or score.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_rule: Option<String>,
    /// Additional question fields, such as `costs`, `threshold`, `evidence`, or `option_keys`.
    /// Do not repeat fields defined above.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Question {
    /// Start a question with instruction text; add criteria and extension fields as needed.
    pub fn new(kind: QuestionType, instructions: impl Into<String>) -> Self {
        Self {
            kind,
            instructions: Some(Value::String(instructions.into())),
            criteria: None,
            candidates: None,
            ask_if: None,
            depends_on: None,
            coverage: None,
            max_error: None,
            decision_rule: None,
            extra: Map::new(),
        }
    }
}

/// Native inference request. A missing model uses the server's default; basal-rs accepts a model name.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionRequest {
    /// Any non-null JSON state; its rendering belongs to the server.
    pub state: Value,
    /// Question IDs mapped to native questions, in insertion order.
    pub questions: Map<String, Value>,
    /// Exact physical model name or cascade alias from `/v1/models`. Omit for the physical default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Explicit prompt language.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<Language>,
    /// Inline media in processing order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media: Option<Vec<MediaInput>>,
    /// Image detail budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<MediaDetail>,
    /// Handling of invalid questions. Omit for request-level validation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub errors: Option<ErrorMode>,
    /// Ask the server for a trace for each question.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<bool>,
    /// Optional native fields such as `think`, `think_text` and `early_exit`.
    /// Explicit `early_exit: null` is supported here. Do not repeat the fields above.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl DecisionRequest {
    /// Create a request for the server's default model. Insert questions with [`Self::insert_question`].
    pub fn new(state: impl Into<Value>) -> Self {
        Self {
            state: state.into(),
            questions: Map::new(),
            model: None,
            lang: None,
            media: None,
            detail: None,
            errors: None,
            trace: None,
            extra: Map::new(),
        }
    }

    /// Insert a typed question, preserving insertion order. Replaces an existing question of the same ID.
    pub fn insert_question(&mut self, id: impl Into<String>, question: &Question) -> Result<(), Error> {
        self.questions.insert(id.into(), serde_json::to_value(question).map_err(Error::Encode)?);
        Ok(())
    }
}

// A list criterion can itself be null. Only an absent field should produce None.
fn deserialize_key<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    let key = Value::deserialize(deserializer)?;
    if key.is_array() || key.is_object() {
        return Err(serde::de::Error::custom("expected a scalar option key"));
    }
    Ok(Some(key))
}

/// Native answer. Fields used by other question types are absent. Unknown fields are retained in `extra`.
/// Scalar keys retain their JSON type, including `Some(Value::Null)` for a selected null key.
/// Object keys in `probabilities` and `expected_costs` are always strings.
#[derive(Clone, Debug, Deserialize)]
pub struct Answer {
    /// Question type.
    #[serde(rename = "type")]
    pub kind: QuestionType,
    /// Native probabilities (for multi: independent P(yes) values).
    #[serde(default)]
    pub probabilities: indexmap::IndexMap<String, f64>,
    /// Native max probability for choice, noul, score and act. Multi uses `set_confidence`.
    pub confidence: Option<f64>,
    /// Chosen key for choice.
    #[serde(default, deserialize_with = "deserialize_key")]
    pub choice: Option<Value>,
    /// P(yes) for noul.
    pub noul: Option<f64>,
    /// Weighted zero-based score.
    pub score: Option<f64>,
    /// Displayed option texts for score, indexed by key.
    pub legend: Option<indexmap::IndexMap<String, String>>,
    /// Selected keys for multi.
    pub selected: Option<AnswerKeys>,
    /// Multi selection threshold.
    pub threshold: Option<f64>,
    /// Probability of precisely the selected set for multi.
    pub set_confidence: Option<f64>,
    /// Chosen action for act. Shorthand costs can use the outcome key as the action.
    #[serde(default, deserialize_with = "deserialize_key")]
    pub action: Option<Value>,
    /// Most probable outcome for act.
    #[serde(default, deserialize_with = "deserialize_key")]
    pub answer: Option<Value>,
    /// Expected costs by action for act.
    pub expected_costs: Option<indexmap::IndexMap<String, f64>>,
    /// Calibration status for act.
    pub calibration: Option<String>,
    /// Refused automatic action for act.
    #[serde(default, deserialize_with = "deserialize_key")]
    pub refused: Option<Value>,
    /// Message when the requested certified threshold is unavailable.
    pub max_error: Option<String>,
    /// Evidence offsets count Unicode characters, not bytes or UTF-16 code units.
    pub evidence: Option<Vec<EvidenceSpan>>,
    /// Multi selection objective; absent for legacy threshold responses.
    pub objective: Option<MultiObjective>,
    /// Expected score of the selected set.
    pub expected_score: Option<f64>,
    /// Constraint diagnostics preserved from the server.
    pub constraints_applied: Option<Value>,
    /// Selected single tool, null on certified deferral.
    pub tool: Option<String>,
    /// Selected tools in multi mode.
    pub tools: Option<Vec<String>>,
    /// Whether the result selects an actual tool.
    pub call: Option<bool>,
    /// Whether this is a multi-tool result.
    pub multi: Option<bool>,
    /// Ranked tool or rank candidates, depending on the question.
    pub ranking: Option<Ranking>,
    /// Whether the automatic decision was deferred.
    pub deferred: Option<bool>,
    /// Experimental rank marker.
    pub experimental: Option<bool>,
    /// Best candidate key for rank.
    pub top: Option<String>,
    /// Total rank candidate count before limiting the returned list.
    pub candidates: Option<usize>,
    /// Number of requests used by rank.
    pub requests: Option<usize>,
    /// Requested coverage for choice, noul or score.
    pub coverage: Option<f64>,
    /// Most probable key first, with all keys when coverage was unavailable.
    pub answer_set: Option<AnswerKeys>,
    /// Why the server returned all options.
    pub coverage_note: Option<String>,
    /// Whether a choice, noul or score answer should be withheld from automation.
    pub abstain: Option<bool>,
    /// Experimental decision rule output for noul or score.
    pub decision: Option<DecisionInfo>,
    /// Sampled for human review by the server.
    pub review: Option<bool>,
    /// Future native fields, including raw `think` and `meta` objects and all their nested keys.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A ranked tool candidate.
#[derive(Debug, Clone, Deserialize)]
pub struct ToolRanking {
    /// Candidate key.
    pub tool: String,
    /// Calibrated probability.
    pub probability: f64,
}

/// Supporting span in the original state.
#[derive(Clone, Debug, Deserialize)]
pub struct EvidenceSpan {
    /// Verbatim span text.
    pub text: String,
    /// Inclusive start in Unicode characters.
    pub start: usize,
    /// Exclusive end in Unicode characters.
    pub end: usize,
    /// Span probability.
    pub probability: f64,
}

/// Server-reported usage, with native extension fields retained.
#[derive(Clone, Debug, Deserialize)]
pub struct Usage {
    /// Tokens in the option-order prompts.
    pub input_tokens: u64,
    /// Generated notes/stop/EOS tokens may contribute, including a skipped second prompt.
    pub output_tokens: u64,
    /// Optional question count.
    pub questions: Option<u64>,
    /// Optional branch count; not multiplied by option orders.
    pub branches: Option<u64>,
    /// Server-side latency, in milliseconds.
    pub latency_ms: Option<f64>,
    /// Longest executed full prompt.
    pub longest_prompt_tokens: Option<u64>,
    /// Number of branches executed in the second order.
    pub second_order_branches: Option<u64>,
    /// Inline media accounting, when present.
    pub media: Option<MediaUsage>,
    /// Server scheduling lane, when reported.
    pub lane: Option<String>,
    /// Raw truncation accounting: state/head/tail/dropped tokens and head_share, retaining nested keys.
    pub truncated: Option<Value>,
    /// Thinking question count, absent when the server does not report thinking.
    pub think_questions: Option<u64>,
    /// IDs answered with individual errors, in request order.
    pub errors: Option<Vec<String>>,
    /// IDs skipped because of their conditions.
    pub skipped: Option<Vec<String>>,
    /// Internal requests used for ranking and other questions.
    pub requests: Option<u64>,
    /// Future usage fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Native inference result keyed by question ID.
#[derive(Clone, Debug, Deserialize)]
pub struct DecisionResponse {
    /// Physical model name or the selected cascade alias.
    pub model: String,
    /// Answers in server order.
    pub answers: indexmap::IndexMap<String, AnswerOutcome>,
    /// Optional trace for each question, including skipped and failed ones.
    pub trace: Option<indexmap::IndexMap<String, QuestionTrace>>,
    /// Server-reported usage.
    pub usage: Usage,
    /// Future envelope fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Model metadata. The exact `name` is accepted by basal-rs as a request's model.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelMetadata {
    /// Model name.
    pub name: String,
    /// Prompt protocol version.
    pub prompt_format: Option<u8>,
    /// Fixed numeric or adaptive string order policy.
    pub orders: Option<Value>,
    /// Supported media kinds when enabled.
    pub media: Option<Vec<MediaKind>>,
    /// Calibration temperature by primitive.
    pub temperature_per_prim: Option<indexmap::IndexMap<String, f64>>,
    /// Effective prompt layout, when reported.
    pub layout: Option<String>,
    /// Calibration warning, when reported.
    pub calibration_warning: Option<String>,
    /// Raw thinking default, available modes, limits and independent calibration identifier.
    pub think: Option<Value>,
    /// Available policy strings; an empty inventory is meaningful.
    pub early_exit: Option<Vec<String>>,
    /// Backend default policy, when heads are enabled.
    pub early_exit_default: Option<String>,
    /// Native metadata fields, retained without interpretation.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Model discovery result.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelsResponse {
    /// Models served by this process.
    pub models: Vec<ModelMetadata>,
    /// Future discovery fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Typed SDK failures. Display and Debug omit response bodies and transport details.
#[non_exhaustive]
pub enum Error {
    /// Invalid URL, timeout, response limit or API key.
    InvalidConfig(&'static str),
    /// Invalid typed question or ergonomic request.
    InvalidRequest(&'static str),
    /// A typed response is missing required fields or contradicts its question schema.
    InvalidResponse(&'static str),
    /// A required view was requested for an answer skipped by `ask_if`.
    Skipped,
    /// A required view was requested for a question that failed in per-question mode.
    Question(Box<QuestionError>),
    /// Connection or response-body failure. Original details are available explicitly through Error::source.
    Transport(Box<dyn std::error::Error + Send + Sync>),
    /// Request JSON serialization failure.
    Encode(serde_json::Error),
    /// Successful response did not match the native JSON contract.
    Protocol(serde_json::Error),
    /// Entire request (including body read) exceeded its deadline.
    Timeout,
    /// Actual streamed response exceeds the configured limit.
    ResponseTooLarge,
    /// Non-success response, including native validation 422 and overload 503 (`OVERLOADED`).
    Http {
        /// HTTP status code.
        status: u16,
        /// JSON error body, or a JSON string holding a non-JSON response. Explicit access only.
        body: Value,
        /// Unmodified Retry-After; no automatic retry.
        retry_after: Option<String>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid Basal client configuration: {message}"),
            Self::InvalidRequest(message) => write!(f, "invalid Basal request: {message}"),
            Self::InvalidResponse(message) => write!(f, "invalid Basal answer: {message}"),
            Self::Skipped => f.write_str("Basal question was skipped"),
            Self::Question(_) => f.write_str("Basal question failed"),
            Self::Transport(_) => f.write_str("Basal HTTP transport failed"),
            Self::Encode(_) => f.write_str("could not encode Basal request"),
            Self::Protocol(_) => f.write_str("invalid Basal JSON response"),
            Self::Timeout => f.write_str("Basal HTTP request timed out"),
            Self::ResponseTooLarge => f.write_str("Basal response exceeded the configured byte limit"),
            Self::Http { status: 401, .. } => {
                f.write_str("Basal HTTP 401: missing or invalid API key; set api_key when the server has auth.enabled")
            }
            Self::Http { status: 403, .. } => f.write_str("Basal HTTP 403: the API key has no scope for this route"),
            Self::Http { status, .. } => write!(f, "Basal HTTP {status}"),
        }
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Error bodies and nested transport diagnostics can contain reflected documents or credentials.
        fmt::Display::fmt(self, f)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport(source) => Some(source.as_ref()),
            Self::Encode(source) | Self::Protocol(source) => Some(source),
            _ => None,
        }
    }
}

/// Connection configuration. The API key is intentionally not printable through `Debug`.
pub struct ClientOptions<'a> {
    /// Server root, optionally with a proxy prefix, without `/v1`.
    pub base_url: &'a str,
    /// Optional API key from `basal keys create`, sent as `Authorization: Bearer <key>` on every request.
    /// Required only when the server has `auth.enabled`. Opaque; never read from the environment.
    pub api_key: Option<&'a str>,
    /// Whole HTTP request timeout, including response-body reading.
    pub timeout: Duration,
    /// Maximum response bytes (default 8 MiB), including error bodies.
    pub max_response_bytes: usize,
}

impl Default for ClientOptions<'_> {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8000",
            api_key: None,
            timeout: Duration::from_secs(120),
            max_response_bytes: 8 * 1024 * 1024,
        }
    }
}

/// Cloneable, pooled HTTP/1 client with verified TLS. No redirects, automatic retries or environment proxies.
/// DNS hostnames must be ASCII (use punycode for IDN). A Tokio runtime is required for requests.
#[derive(Clone)]
pub struct Client {
    http: hyper_util::client::legacy::Client<HttpsConnector<HttpConnector>, Full<Bytes>>,
    base_url: String,
    headers: HeaderMap,
    timeout: Duration,
    max_response_bytes: usize,
}

impl Client {
    /// Connect to a server root with the default timeout and no authentication.
    pub fn new(base_url: &str) -> Result<Self, Error> {
        Self::with_options(ClientOptions { base_url, ..ClientOptions::default() })
    }

    /// Validate configuration and build a connection pool. TLS uses an explicit per-client ring provider
    /// and the platform's certificate verifier; no process-global crypto provider is installed.
    pub fn with_options(options: ClientOptions<'_>) -> Result<Self, Error> {
        let url: Uri = options.base_url.parse().map_err(|_| Error::InvalidConfig("invalid URL"))?;
        let scheme = url.scheme_str().unwrap_or_default();
        let host = url.host().unwrap_or_default();
        if !matches!(scheme, "http" | "https")
            || host.is_empty()
            || options.base_url.contains(['?', '#'])
            || url.authority().is_some_and(|a| a.as_str().contains('@'))
        {
            return Err(Error::InvalidConfig("expected an HTTP(S) URL without credentials, query or fragment"));
        }
        let loopback = host.eq_ignore_ascii_case("localhost")
            || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        if scheme != "https" && !loopback {
            return Err(Error::InvalidConfig("base_url requires HTTPS or loopback HTTP"));
        }
        if options.timeout.is_zero() || options.max_response_bytes == 0 {
            return Err(Error::InvalidConfig("timeout and max_response_bytes must be positive"));
        }
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(USER_AGENT, HeaderValue::from_static(concat!("basal-client-rust/", env!("CARGO_PKG_VERSION"))));
        if let Some(key) = options.api_key {
            if key.is_empty() || key.contains(['\r', '\n']) {
                return Err(Error::InvalidConfig("api_key must be a nonempty, single-line token"));
            }
            let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| Error::InvalidConfig("api_key contains characters invalid in an HTTP header"))?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        let connector = HttpsConnectorBuilder::new()
            .with_provider_and_platform_verifier(rustls::crypto::ring::default_provider())
            .map_err(|source| Error::Transport(Box::new(source)))?
            .https_or_http()
            .enable_http1()
            .build();
        let http = hyper_util::client::legacy::Client::builder(TokioExecutor::new())
            .retry_canceled_requests(false)
            .pool_max_idle_per_host(8)
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(Duration::from_secs(90))
            .build(connector);
        Ok(Self {
            http,
            base_url: format!("{}/", options.base_url.trim_end_matches('/')),
            headers,
            timeout: options.timeout,
            max_response_bytes: options.max_response_bytes,
        })
    }

    async fn send<T: DeserializeOwned>(&self, method: Method, path: &str, body: Option<Vec<u8>>) -> Result<T, Error> {
        let content_type = body.as_ref().map(|_| "application/json");
        let bytes = self.request_bytes(method, path, body, content_type, HeaderMap::new()).await?;
        serde_json::from_slice(&bytes).map_err(Error::Protocol)
    }

    async fn request_bytes(
        &self,
        method: Method,
        path: &str,
        body: Option<Vec<u8>>,
        content_type: Option<&str>,
        extra_headers: HeaderMap,
    ) -> Result<Vec<u8>, Error> {
        self.request_bytes_bounded(method, path, (body, content_type), extra_headers, self.max_response_bytes).await
    }

    async fn request_bytes_bounded(
        &self,
        method: Method,
        path: &str,
        payload: (Option<Vec<u8>>, Option<&str>),
        extra_headers: HeaderMap,
        success_limit: usize,
    ) -> Result<Vec<u8>, Error> {
        let (body, content_type) = payload;
        let work = async {
            // SDK paths are relative constants with validated resource ids and encoded query values.
            // They cannot select another origin or remove a configured proxy prefix.
            let mut request = Request::builder().method(method).uri(format!("{}{path}", self.base_url));
            if let Some(headers) = request.headers_mut() {
                *headers = self.headers.clone();
                headers.extend(extra_headers);
            }
            request = request.header(http::header::ACCEPT_ENCODING, "identity");
            if let Some(content_type) = content_type {
                request = request.header(CONTENT_TYPE, content_type);
            }
            let request = request
                .body(Full::new(Bytes::from(body.unwrap_or_default())))
                .map_err(|source| Error::Transport(Box::new(source)))?;
            let response = self.http.request(request).await.map_err(|source| Error::Transport(Box::new(source)))?;
            let status = response.status();
            // A larger artifact allowance never enlarges the bound on an HTTP error body.
            let limit = if status.is_success() { success_limit } else { self.max_response_bytes };
            let retry_after = response.headers().get(RETRY_AFTER).and_then(|v| v.to_str().ok()).map(String::from);
            if response
                .headers()
                .get(http::header::CONTENT_ENCODING)
                .is_some_and(|v| !v.as_bytes().is_empty() && !v.as_bytes().eq_ignore_ascii_case(b"identity"))
            {
                return Err(Error::InvalidResponse("unsupported response content encoding"));
            }
            let mut body = response.into_body();
            let mut bytes = Vec::new();
            while let Some(frame) = body.frame().await {
                let frame = frame.map_err(|source| Error::Transport(Box::new(source)))?;
                if let Ok(data) = frame.into_data() {
                    if data.len() > limit.saturating_sub(bytes.len()) {
                        return Err(Error::ResponseTooLarge);
                    }
                    bytes.extend_from_slice(&data);
                }
            }
            if !status.is_success() {
                let body = serde_json::from_slice(&bytes)
                    .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
                return Err(Error::Http { status: status.as_u16(), body, retry_after });
            }
            Ok(bytes)
        };
        tokio::time::timeout(self.timeout, work).await.map_err(|_| Error::Timeout)?
    }

    /// Decide from a JSON state and typed question builder.
    pub async fn decide<Q: QuestionSet>(
        &self,
        state: impl Into<Value>,
        questions: &Q,
    ) -> Result<TypedDecisionResponse<Q::Schema>, Error> {
        self.decide_with_options(state, questions, DecisionOptions::default()).await
    }

    /// Typed decision with explicit model and request options. Use [`Self::decide_request`] for cascades.
    pub async fn decide_with_options<Q: QuestionSet>(
        &self,
        state: impl Into<Value>,
        questions: &Q,
        options: DecisionOptions<'_>,
    ) -> Result<TypedDecisionResponse<Q::Schema>, Error> {
        let request = questions.as_questions().request(state.into(), options)?;
        // Older servers can ignore the model. A physical model can also share the alias prefix.
        let possible_alias = options.model.filter(|name| name.starts_with("cascade-"));
        if let Some(name) = possible_alias {
            if !self.models().await?.is_physical(name) {
                return Err(Error::InvalidRequest(
                    "typed calls require a physical model, use decide_request for cascades",
                ));
            }
        }
        let response = self.decide_request_with_files(&request, options.files.unwrap_or_default()).await?;
        if possible_alias.is_some_and(|name| name != response.model) {
            return Err(Error::InvalidResponse("unexpected physical model"));
        }
        questions.as_questions().clone().parse(response, questions.schema(), request.errors)
    }

    /// POST `/v1/basal`. Request fields and capability limits are validated by the server.
    /// For an alias, verify the cascade identity and automation flags before using any value.
    pub async fn decide_request(&self, request: &DecisionRequest) -> Result<DecisionResponse, Error> {
        self.send(Method::POST, "v1/basal", Some(serde_json::to_vec(request).map_err(Error::Encode)?)).await
    }

    /// GET `/v1/models`.
    pub async fn models(&self) -> Result<ModelsResponse, Error> {
        self.send(Method::GET, "v1/models", None).await
    }
}
