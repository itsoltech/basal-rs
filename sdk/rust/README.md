# basal-client (Rust)

Async Rust SDK for the native Basal API (`POST /v1/basal`), using Hyper HTTP/1 with Rustls and the platform certificate verifier.
No dependency on the inference engine or GPU libraries. Rust 1.95+; a Tokio runtime is required.

This package is versioned independently with release tags like `sdk-rust-vX.Y.Z`.

Version 0.9.0 targets the Basal 3.0.5 native API. Use `choice`, `noul`, `score`,
`multi`, `act`, `tool` and experimental `rank`. The previous experimental task
factories and the preprocessing option have been removed. See the
[changelog](https://github.com/itsoltech/basal-rs/blob/main/sdk/rust/CHANGELOG.md)
for migration details. Use `..Default::default()` for options and the
`Question::new` and `DecisionRequest::new` constructors for low-level requests.

## Basal 3.0.5

### Capabilities and ranking

`client.capabilities(None).await?` reads `GET /v1/capabilities` for the default
model. On a multi-model server use `client.capabilities(Some(name)).await?`.
Use `question_types`, `options`, `request` and `limits` to check availability
and constraints before submitting a request. The SDK makes this call only when
asked. `client.models()` still lists the models.

`rank` and `rank_with_options` accept a list of texts, an array of
`RankCandidate { key, text, group }`, or an ordered JSON object or array.
A list item without a key uses its zero-based index as a string. Instructions
must contain the literal `{candidate}`. The server screens candidates and can
run a final choice over a shortlist. A prior weight multiplies the screening
probability, so a score can exceed one. The final choice can change the order.

```rust,no_run
use basal_client::{rank_with_options, Client, Questions, RankOptions};
# async fn example(client: &Client) -> Result<(), basal_client::Error> {
let passages = rank_with_options(
    "Does {candidate} answer the question?",
    ["Refunds take five business days.", "Delivery takes two days."],
    RankOptions { top: Some(2), limit: Some(1), ..Default::default() },
)?;
let questions = Questions::new().with("passages", &passages)?;
let response = client.decide("When will I get my refund?", &questions).await?;
let result = response.rank("passages")?;
println!("Top key {} of {} candidates", result.top, result.candidates);
# Ok(()) }
```

`RankOptions` supports `label`, `list_title`, `chunk` (0–1000), `top` (0 disables
the final choice, otherwise at least 2), `choice_instructions`, `choice_context`,
`order`, `prior` and `limit`. The server determines the maximum candidate count
across the request, normally 10,000. `ranking` holds entries with `key`, `score`,
optional `choice` for shortlisted candidates and optional `yes` for the unweighted
probability. `requests` counts the internal calls. Rank questions cannot carry
conditions, coverage, error targets or evidence. Use text-only requests for rank.

### Conditional questions and partial answers

```rust,no_run
use basal_client::{choice, noul_with_options, questions, AnswerResult, Client,
    DecisionOptions, ErrorMode, EvidenceOptions};
# async fn example(client: &Client) -> Result<(), basal_client::Error> {
let topic = choice("What is the topic?", &[("order", "Order"), ("other", "Other")])?;
let refund = noul_with_options("Is the customer requesting a refund?", EvidenceOptions {
    coverage: Some(0.9), max_error: Some(0.05),
    decision_rule: Some("builtin:argmax-v1"), ..Default::default()
})?.with_criteria(&[("true", "Asks for money back"), ("false", "Other request")])?
   .ask_if("topic", &["order"])?;
let questions = questions! { topic: &topic, refund: &refund }?;
let response = client.decide_with_options("Please refund order 4471.", &questions,
    DecisionOptions { errors: Some(ErrorMode::PerQuestion), trace: Some(true), ..Default::default() }
).await?;
match response.answer("refund")? {
    AnswerResult::Noul(a) => println!("P(yes) {}, abstain {:?}, set {:?}", a.noul, a.abstain, a.answer_set),
    AnswerResult::Skipped => println!("Condition unmet"),
    AnswerResult::Error(e) => println!("Question failed with {}", e.code),
    _ => return Err(basal_client::Error::InvalidResponse("expected noul")),
}
if let Some(trace) = response.trace("refund") {
    println!("Action {}", trace.action);
}
# Ok(()) }
```

Use `with_criteria` on `noul` or `noul_with_options` to describe either or both sides.
The server supplies the default wording for each omitted side.

Chain `ask_if` calls for different IDs to require all conditions. Match choice keys,
noul answers (`yes`/`no` or `true`/`false`) or score levels by key or text.
`.depends_on(&["topic"])?` declares dependencies without adding previous answers to
the prompt. The server validates references and cycles. Low-level `Question::ask_if`
accepts JSON values, including boolean or numeric answers.

`ErrorMode::Request` is the server default. `PerQuestion` allows individual
validation failures alongside successful answers. Request-level errors still
produce `Error::Http`. An individual error has `error`, `code` and optionally
`decision_rules_code`. Inspect `response.usage().errors` and `.skipped` for the
corresponding question IDs when reported. A missing answer key is a protocol
violation in a typed response.

Use `response.answer(id)?` with either builder, or the dynamic `Questions` map's
`response.answers()?`, to handle mixed results. The named `questions!` view
requires every field to be present and successful. Its `response.answers()?`
and individual accessors such as `response.noul(id)?` return `Error::Skipped`
or `Error::Question` for an unavailable required answer. Successful siblings
remain accessible by key. See [examples/rank.rs](examples/rank.rs).

### Answer sets, abstention and decisions

Set `coverage` and `max_error` in `ChoiceOptions` or in `EvidenceOptions` for noul
and score. Both values must be strictly between zero and one. The optional
`answer_set` lists keys in probability order. When a coverage threshold is
unavailable, the server includes every key and a `coverage_note`. With
`max_error`, check `abstain` before automating a decision. A missing certificate
can cause every answer to abstain, with the reason in the answer's `max_error`.
Omitted fields remain `None`.

For noul and score, `decision_rule` selects a fitted rule or `builtin:argmax-v1`.
The optional `decision` gives its key, index, probability, method, rule and
certification alongside the original result. Both rank and decision rules are
experimental. The server determines availability for the selected model and mode.

`trace: Some(true)` requests a `QuestionTrace` per key, including skips and
failures. `action` and `reason` explain the decision. The other fields can be
absent or null. For `chosen`, an explicit null (including a skip) is `Some(Value::Null)`
and an omitted field is `None`. A sampled answer may also have `answer.raw.review == Some(true)`.
Use `response.review(id)` for the same marker by key. The native response exposes
`trace` separately from `answers`.

### Native review cascades (v1)

Use `client.decide_request` for a cascade alias. `client.models().await?.cascades()`
lists aliases separately from physical models. Typed calls check `/v1/models` for an
explicit `cascade-` name and allow it only if it identifies a physical model.
Typed views reject native review results, including incomplete policies with
native markers. `AnswerOutcome::required` can only check the answer's own
markers. Match `AnswerOutcome::Answered` to inspect the raw candidate and
verify the full response. The routing fields remain in the DTOs' `extra` maps.

The Python 3.0.5 router remains compatible with typed reads when the answer
satisfies the usual field checks. Its `cascade` contains just `below` (a
number or an array) and `escalated`. It can also set `answered_by`, `level`
and `model`. An LLM fallback with `answered_by: "fallback"` and null
probabilities cannot be decoded into an `Answer`.

An older server can ignore `model`. Check capabilities before sending the state,
then verify every response against the policy SHA-256 pinned in your deployment.
This example expects one independent question and an illustrative Mini → Max
policy with thresholds 0.92 and 0.90. It returns a probability only for an
automatic decision. On `Ok(None)` the application must arrange human review.

```rust,no_run
use basal_client::{AnswerOutcome, Client, DecisionRequest, Error, Question, QuestionType};
use serde_json::json;

async fn refund_probability(client: &Client, state: &str, pinned: &str) -> Result<Option<f64>, Error> {
    let alias = "cascade-refunds-v1";
    let invalid = || Error::InvalidResponse("unexpected cascade policy or result");
    let caps = client.capabilities(Some(alias)).await?;
    let router = caps.router.as_ref().ok_or_else(invalid)?;
    if pinned.len() != 64 || !pinned.bytes().all(|b| b.is_ascii_hexdigit())
        || caps.model != alias || caps.mode.as_deref() != Some("cascade")
        || router["version"] != 1 || router["policy"] != "review" || router["levels"] != 2
        || router["available"] != true || router["signature_sha256"] != pinned
    {
        return Err(invalid());
    }

    let mut request = DecisionRequest::new(state);
    request.model = Some(alias.into());
    request.insert_question("refund", &Question::new(QuestionType::Noul, "Is a refund requested?"))?;
    let result = client.decide_request(&request).await?;
    let c = result.cascade().ok_or_else(invalid)?;
    if result.model != alias || c["version"] != 1 || c["policy"] != "review"
        || c["signature_sha256"] != pinned || c["below"] != json!([0.92]) || c["review_below"] != 0.90
        || result.answers.len() != 1
        || result.usage.errors.as_ref().is_some_and(|ids| !ids.is_empty())
        || result.usage.skipped.as_ref().is_some_and(|ids| !ids.is_empty())
    {
        return Err(invalid());
    }
    let Some(AnswerOutcome::Answered(a)) = result.answers.get("refund") else {
        return Err(invalid()); // Missing, skipped or failed.
    };
    let (model, origin, escalated) = match a.level() {
        Some(1) => ("basal-3.0-mini", "first", json!([])),
        Some(2) => ("basal-cortex-1.0-max", "escalated", json!(["refund"])),
        _ => return Err(invalid()),
    };
    if !matches!(a.kind, QuestionType::Noul) || a.extra.contains_key("error")
        || a.model() != Some(model) || a.answered_by() != Some(origin)
        || result.usage.cascade_calls() != a.level() || c["escalated"] != escalated
    {
        return Err(invalid());
    }
    let value = a.noul.filter(|p| (0.0..=1.0).contains(p)).ok_or_else(invalid)?;
    match (a.automated(), a.abstain) {
        (Some(true), Some(false))
            if c["human"] == json!([]) && !a.extra.contains_key("routing_reason") => Ok(Some(value)),
        (Some(false), Some(true)) if a.level() == Some(2) && c["human"] == json!(["refund"]) => Ok(None),
        _ => Err(invalid()),
    }
}
```

For several questions, check every requested ID and its membership in `human`
and `escalated`. `usage.cascade_calls` counts levels for the whole request.
With tracing enabled, each successful question's `QuestionTrace.extra` includes
`routing_threshold` for the answering level. The optional `routing_reason()`
explains abstention. `review: true` marks a sampled automatic answer.
A proposal with `abstain: true` is for the reviewer only.
HTTP 503 `ROUTE_UNAVAILABLE` and 504 `ROUTE_TIMEOUT` return `Error::Http`.

### Multipart media

```rust,no_run
use basal_client::{noul, questions, Client, DecisionOptions, MediaFile};
# async fn example(client: &Client, jpeg: Vec<u8>) -> Result<(), basal_client::Error> {
let files = [MediaFile::new("image/jpeg", jpeg)?];
let questions = questions! { receipt: noul("Is this a receipt?")? }?;
let response = client.decide_with_options("", &questions,
    DecisionOptions { files: Some(&files), ..Default::default() }
).await?;
println!("P(receipt) {}", response.answers()?.receipt.noul);
# Ok(()) }
```

The client sends a JSON `request` part and one `media` part per file to
`POST /v1/basal`. Each file needs an `image/...` or `audio/...` MIME type without
parameters and at most 20 MiB of caller-provided bytes. Files follow inline media
in order, up to eight items combined. The client buffers a multipart copy.
`decide_request_with_files(&request, &files)` accepts low-level requests.
Without files the body stays JSON. Batch input remains JSONL.

### Raw responses and thinking

In 0.9, each `DecisionResponse.answers` value is an `AnswerOutcome`. Match
`Answered`, `Skipped` (wire null) or `Error`. For a required successful answer,
call `.required()?` on the entry returned by `response.raw().answers.get(id)` when present. Low-level
`Answer.ranking` now distinguishes `Ranking::Tools` and `Ranking::Candidates`.

`DecisionOptions` supports `think` (`ThinkMode::Off`, `Auto`, `Force`), `think_text`
and `early_exit`. Omitted options stay absent. Use `DecisionRequest.extra`
for explicit `early_exit: null`. A wire null for `think` or `think_text` is
invalid. A missing or null early-exit policy inherits the server default.
Explicit `off` also requires heads.

Usage includes optional `lane`, raw `truncated` and `think_questions`.
`output_tokens` may include generated notes and stop tokens. Model discovery
retains optional `layout`, `calibration_warning`, raw `think`, `early_exit` and
`early_exit_default`. Read `think` and `meta` through each checked answer's
`raw.extra`. Nested extension fields and thinking calibration identifiers are retained.

## API keys

Optional, SDK 0.8.0+. A server started with `auth.enabled: true` requires a key on every route
except `/health` and `/health/batches` (and `/metrics` by default). Create the key with
`basal keys create` and set `ClientOptions::api_key`; the client then sends
`Authorization: Bearer <key>` (marked as a sensitive header value) on every inference and
Batch/Files request. The key is an opaque string: the SDK only rejects an empty or multi-line
value or bytes invalid in an HTTP header. The SDK does not read environment variables; the example
below reads `BASAL_API_KEY` explicitly. Without `api_key` no header is sent, as before. A server
without `auth.enabled` ignores the header.

```rust,no_run
use basal_client::{Client, ClientOptions};
# fn example() -> Result<(), basal_client::Error> {
let api_key = std::env::var("BASAL_API_KEY").ok();
let client = Client::with_options(ClientOptions {
    base_url: "https://basal.example.com", api_key: api_key.as_deref(), ..Default::default()
})?;
# Ok(()) }
```

A missing, unknown, revoked or expired key returns `Error::Http { status: 401, .. }`
(`body["error"]["code"] == "invalid_api_key"`); a key without the route's scope gives 403
(`"insufficient_scope"`). An unreachable key database gives 503. `ClientOptions` and `Client`
do not implement `Debug`, and `Error` Display/Debug never include the key.

## Batch and Files API (0.5+)

### Resource helpers (0.6+)

The resource facades add the OpenAI-shaped workflow and a simplified create path. This is resource/
workflow compatibility: records are native `/v1/basal` payloads. Existing flat methods below remain available.

```rust,no_run
use basal_client::{BatchInputLine, BatchWaitOptions, Client, CreateBatchFromRequests,
    CreateBatchRequest, FileUploadOptions};
# async fn example(client: &Client, input: &[u8], requests: &[BatchInputLine]) -> Result<(), Box<dyn std::error::Error>> {
// Path A: explicitly upload, then create using the uploaded file id.
let file = client.files().create("input.jsonl", input, FileUploadOptions::default()).await?;
let batch = client.batches().create(&CreateBatchRequest::new(file.id), None).await?;
let current = client.batches().retrieve(&batch.id).await?;
if let Some(output) = &current.output_file_id {
    let bytes = client.files().content(output).await?;
}

// Path B: submit normal native requests wrapped with custom_id; upload is automatic.
let batch = client.batches().create(&CreateBatchFromRequests::new(requests), None).await?;
let done = client.batches().wait(&batch.id, BatchWaitOptions::default()).await?;
let mut results = client.batches().results(&done.id).await?;
while let Some(record) = results.next().await? {
    println!("{}", record.custom_id);
}
# Ok(()) }
```

The complete, compile-checked example is [`examples/batches.rs`](examples/batches.rs).
Optionally configure `BASAL_BASE_URL` and `BASAL_API_KEY`, then run
`cargo run --example batches -p basal-client` (simplified path), or append `-- input.jsonl` for path A.
It requires an enabled server and an explicit background execution profile for the selected model.

`wait` defaults to a 600-second whole-operation timeout and a 5-second polling interval. It returns
any terminal state (`completed`, `failed`, `expired`, `cancelled`); inspect `errors` and counters.
HTTP failures propagate without retry. `BatchOperationError::WaitTimeout` retains the id and last
observed batch. Timeout or dropping the future stops local I/O/polling; server work continues.

`results` requires a terminal state, otherwise `BatchOperationError::NotReady` carries the current
batch. Its async `next()` cursor reads output then error files, including partial expired/cancelled
results, retaining native bodies and caller ids. Use `cursor.batch()` for batch validation errors.
Rows are not input ordered. Each file is buffered within the client's byte cap (default 8 MiB),
then parsed one line at a time; this is not an unbounded file stream. Use `results_with_options`
and `BatchResultsOptions { max_bytes: Some(...) }` to explicitly change the per-file cap. Malformed
UTF-8/JSON/result envelopes stop iteration with a contextual `ResultLine` error. No file means an
empty cursor, including failed validation batches whose errors are on the batch itself.

The requests path buffers JSONL (up to 50,000 records/200 MB), plus a multipart copy during upload.
The server can impose stricter limits. It rejects empty lists, duplicate/invalid ids and unsupported
record envelopes before upload. The SDK generates an idempotency key when none was supplied.
If creation fails after upload, `BatchOperationError::Submission` provides `input_file_id`,
`idempotency_key` and the original error. Resume using `CreateBatchRequest::new(input_file_id)` with
the same metadata, retention and key; do not resubmit the requests path, which uploads a different file.
It never retries or deletes a possibly referenced file. Dropping the entire create future cannot
return recovery context; use the explicit Files path when the application must persist each stage.

`files().content_with_limit(id, bytes)` overrides only successful download bounds; HTTP errors
keep the ordinary client-wide byte cap. Resource `list`, `retrieve`, `delete` and `cancel` delegate
to their flat equivalents and share the same API key, prefix, TLS and timeout policy.

### Existing flat methods

Use a server with batches enabled (basal-rs 0.1.13+). If it has `auth.enabled`, also set
`ClientOptions::api_key` ([API keys](#api-keys)):

```rust,no_run
use basal_client::{Client, CreateBatchRequest, FileUploadOptions};
# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = Client::new("http://127.0.0.1:8000")?;
let input = std::fs::read("input.jsonl")?;
let file = client.upload_file("input.jsonl", &input, FileUploadOptions::default()).await?;
let batch = client.create_batch(&CreateBatchRequest::new(file.id), Some("import-1")).await?;
let state = client.get_batch(&batch.id).await?;
// Call get_batch later at your chosen interval; the SDK does not poll or retry automatically.
if let Some(output_id) = state.output_file_id {
    std::fs::write("results.jsonl", client.download_file(&output_id).await?)?;
}
# Ok(()) }
```

`list_files`, `get_file`, `delete_file`, `list_batches`, `get_batch`, `cancel_batch`
and `batch_health` cover the remaining routes. `BatchListOptions` exposes cursor/limit;
`FileUploadOptions` and `BatchExpiresAfter` expose retention. `BatchInputLine` wraps
a native `DecisionRequest` for one JSONL line, and `BatchResultLine` decodes a result.
Only `/v1/basal` records and a `24h` completion window are supported by the current server.
Inspect output and error file ids, including after expiry or cancellation.

Uploads accept bytes owned by the caller (at most 200 MB) and allocate a multipart copy;
they do not read local files or fetch URLs. Downloads return exact bytes with the same
timeout and `max_response_bytes` bound as other requests (default 8 MiB). Increase that
explicit cap to download larger artifacts. The whole response is buffered within that cap.
No redirects or automatic retries; `Error::Http` retains status/body/Retry-After.
Batch statuses are strings and unknown response fields are retained for compatibility.
See [the server's Batch contract](../../docs/BATCHES.md) for input format
and the best-effort 24-hour window with online traffic priority.

```sh
cargo add basal-client
cargo add tokio --features macros,rt-multi-thread
```

```rust,no_run
use basal_client::{choice, noul, questions, Client};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new("http://127.0.0.1:8000")?;
    let department = choice(
        "Do którego działu skierować zgłoszenie?",
        &[("returns", "Zwroty"), ("support", "Wsparcie techniczne")],
    )?;
    let urgent = noul("Czy sprawa jest pilna?")?;
    let questions = questions! {
        department: &department,
        second_department: &department,
        urgent: &urgent,
    }?;
    let response = client.decide("Klient prosi o zwrot pieniędzy za uszkodzony telefon.", &questions).await?;
    let answers = response.answers()?;
    println!("Dział: {}, P(tak): {}", answers.department.choice, answers.urgent.noul);
    println!("Drugie pytanie: {}", answers.second_department.choice);
    Ok(())
}
```

For choice/score, set `question.criteria` to an ordered `serde_json::Value` object/array. Question and request
`extra` maps accept native extension fields such as `evidence` and `costs`. Do not duplicate explicit fields
in `extra`. JSON object order is retained through serde_json's `preserve_order` and indexmap. The `float_roundtrip`
feature preserves binary64 values when parsing wire probabilities. The SDK also enables
`arbitrary_precision` to retain numeric representations in raw JSON.
Add `serde_json` directly (`cargo add serde_json --features preserve_order`) to construct structured JSON
with its `json!` macro.

For scalar keys such as `criteria: [10, 20]`, use `client.decide_request(&request)`.
The raw `Answer` fields `choice`, `answer`, `action` and `refused` preserve strings, numbers,
booleans and null as `Option<serde_json::Value>`. A selected null is `Some(Value::Null)`.
A missing field is `None`. Match `answer_set` and `selected` on `AnswerKeys::Text` for string
lists (including empty lists) or `AnswerKeys::Scalars` for lists containing other scalars.
The keys in `probabilities` and `expected_costs` are always strings.

`models()` reads `/v1/models`. Use `Client::with_options(ClientOptions { ... })`
for an API key, a different timeout or response limit. The timeout (default 120 seconds) includes response-body reading.
Dropping the request future cancels client-side I/O. Clone/reuse the client to share its connection pool.
Use the server root (possibly with a proxy prefix), without `/v1`. HTTPS is required except for loopback
HTTP, suitable for a local server or SSH tunnel. URL credentials/query/fragment are rejected. DNS names
must be ASCII; use punycode for IDN. The client ignores environment proxies, uses a per-client ring
crypto provider, and verifies TLS with platform roots. It does not enable HTTP/2 or install a process-global
crypto provider. ring includes a native build step; this SDK does not depend on AWS-LC or CMake.
`max_response_bytes` defaults to 8 MiB and limits the actual stream, including error bodies;
oversized responses return `Error::ResponseTooLarge`, deadlines return `Error::Timeout`.

`Error::Http` provides `status`, `body` and raw `retry_after`. `Error::Transport`, `Error::Encode` and
`Error::Protocol` preserve their causes. No automatic retries or redirects. Responses deserialize into
native DTOs with extra JSON fields retained. Native overload returns HTTP 503 with
`body["code"] == "OVERLOADED"` and a `Retry-After` header. Other errors can also return 503.
`Display` and `Debug` omit HTTP bodies and nested transport details; access them explicitly when needed.

Native choice/score accepts 2–255 options for format-2 models (older model limits are checked by the server); multi uses independent probabilities and `set_confidence`.
Evidence offsets count Unicode characters, not UTF-8 bytes. The SDK does not execute selected actions.

Factories return distinct `QuestionSpec<...>` types. Default factories take only their required
arguments; `choice_with_options`, `noul_with_options`, `score_with_options`, `multi_with_options`,
`act_with_options`, `tool_with_options` and `rank_with_options` accept type-specific options.

Starting with **0.2.0**, `questions!` infers the answer kind for each named field. Field names become
request keys. A definition or its clone can appear under several keys; each field reads its own
answer. Expressions are evaluated once. `response.answers()?` returns borrowed views with required
fields, so `answers.department.choice` is `&str` and `answers.urgent.noul` is `f64`, without optional
fields or casts. The typed builders use text keys and validate the returned choice against the
requested criteria. `?` propagates a validation error.

For keys loaded dynamically, use the ordered map builder:

```rust,ignore
let questions = Questions::new()
    .with("department", &department)?
    .with("second_department", &department)?;
let response = client.decide(state, &questions).await?;
println!("{}", response.choice("department")?.choice);
println!("{}", response.choice("second_department")?.choice);
```

Import `basal_client::Questions` for this variant. `response.answer("department")?` returns the
`AnswerResult` enum; match its variants for heterogeneous dynamic keys. The `choice`, `noul`,
`score`, `multi`, `act`, `tool` and `rank` accessors return checked views by key and reject a different answer kind.
`response.answers()?` on a dynamic map returns an ordered map of these enum variants. The typed accessors
reject keys absent from the request. Duplicate request keys are rejected.

**Migrating from 0.1.0:** replace `response.answer(&question)?` with the named fields from
`questions!`, or a keyed accessor such as `response.choice("department")?`. Question object identity
no longer determines which answer is returned. This is a breaking API change; other SDK package
versions are independent.

Views borrow the response without copying probability maps. Use `decide_with_options` for
model and request options, `response.raw()` for native DTOs, and `decide_request(&request)` for the full raw request
(Rust has no method overloading).


[Full documentation and publication setup](https://github.com/itsoltech/basal-rs/blob/main/docs/SDK.md).


## Basal 2.0 and Omni

Typed choice/score and act outcomes allow 2–255 options. The server remains
responsible for limits of older models and for calibration/model capabilities.
`tool` accepts OpenAI, MCP and Anthropic definition objects, optional non-tool
choices (`answer_directly`, `ask_user`, `none`), ranking, multi selection and
certified deferral. The SDK returns the decision; it never executes tools.

Multi selection supports `threshold`, `exact`, `iou` and `f1`, count limits,
`exclusive`, `fallback` and `fallback_threshold`. The minimum counts labels
selectable together, excluding exclusive and fallback labels. Under the threshold
objective the minimum takes precedence if it exceeds the maximum.
`threshold` is optional in results because objective-based responses instead contain `objective` and
`expected_score`; constraint diagnostics remain available. Single tool selection
can be null on certified deferral, while multi mode returns a tool list.

Typed request options include `lang` (`pl`/`en`), ordered inline `media` and
`detail` (`default`/`high`). Media helpers accept encoded bytes, base64 or a data
URL; they never fetch URLs. Read files explicitly in your application. Decoding,
model support and resource limits are checked by the server. Omni requires a
CUDA server started with media enabled. `calibration: "text"` means text
calibration applied to media, not validated calibration for images/audio.

Usage exposes `longest_prompt_tokens`, `second_order_branches` and media counts,
soft tokens and detail. Discovery exposes `prompt_format`, `orders`, enabled
media and calibration temperatures. Model names remain strings: use exact names
from model discovery, not a hardcoded model enumeration. Keep old models and
raw JSON access available. The server validates each model’s capabilities.

```rust,no_run
use basal_client::{tool_with_options, ToolOptions, ToolExtra, DecisionOptions, Language, MediaInput, questions};
let definitions = [serde_json::json!({"name":"inspect","description":"Inspect material","inputSchema":{"type":"object"}})];
let routing = tool_with_options("Choose a tool.", &definitions, ToolOptions { extra: Some(&[ToolExtra::None]), rank: Some(2), description_chars: Some(120), ..Default::default() })?;
let questions = questions! { route: &routing }?;
let media = [MediaInput::image(&std::fs::read("photo.jpg")?)];
let response = client.decide_with_options("Inspect the supplied material.", &questions, DecisionOptions {
    model: Some("basal-omni-1.0-mini"), lang: Some(Language::En), media: Some(&media), ..Default::default()
}).await?;
println!("{:?}", response.answers()?.route.tool);
```

Rust 0.3 adds a `Tool` question/answer variant and fields to request options and
metadata. When constructing option structs use `..Default::default()`; multi
threshold is now `Option<f64>`. `MultiOptions` borrows constraint keys. Existing
request factories and raw response access remain available.

Tool descriptions are normalized by the server. Omit `description_chars`
(`DescriptionChars` in .NET) to keep the default cap of 300 Unicode code points;
use `0` to disable truncation. Descriptions longer than a positive cap are
shortened at a word boundary where possible, with an ellipsis appended. The SDK forwards this option
without changing the supplied tool definitions.
