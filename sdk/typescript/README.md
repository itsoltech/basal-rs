# @itsoltech/basal-client

TypeScript/JavaScript SDK for the native Basal API (`POST /v1/basal`) and the Batch API. ESM and CommonJS, with type declarations.
Node.js 22+ or modern browsers with `fetch` and `AbortController`. No runtime dependencies or GPU requirement.

This package is versioned independently. Release tag: `sdk-typescript-vX.Y.Z`.
[Changelog](https://github.com/itsoltech/basal-rs/blob/main/sdk/typescript/CHANGELOG.md).

Version 0.8.0 follows the Basal 3.0.5 question types. The experimental task helpers
from 2.1 and the automatic fact pass have been removed. Compose the supported question types
directly. If you consume raw responses, handle skipped questions and question errors before
reading the answer fields.

```sh
npm i @itsoltech/basal-client
```

```typescript
import { BasalClient, choice, noul } from "@itsoltech/basal-client";

const client = new BasalClient({ baseUrl: "http://127.0.0.1:8000" });
const response = await client.decide("Klient prosi o zwrot pieniędzy za uszkodzony telefon.", {
  department: choice("Do którego działu skierować zgłoszenie?", { returns: "Zwroty", support: "Wsparcie techniczne" }),
  urgent: noul("Czy sprawa jest pilna?", {
    criteria: { true: "Wymaga reakcji dzisiaj", false: "Może poczekać" },
  }),
});
console.log(response.answers.department.choice); // "returns" | "support"
console.log(response.answers.urgent.noul);        // number
```

CommonJS: `const { BasalClient } = require("@itsoltech/basal-client")`.

The transport uses the standard Web Fetch contract, in browsers and on the backend:

```typescript
import { BasalClient, type Fetch, type RequestInput } from "@itsoltech/basal-client";

const transport: Fetch = async (input: RequestInput, init?: RequestInit): Promise<Response> => {
  const request = new Request(input, init);
  return fetch(request);
};
const client = new BasalClient({ baseUrl: "https://basal.example.com", fetch: transport });
```

`RequestInput = string | URL | Request`. An adapter for another HTTP client must return a Web `Response`
with status, headers and a readable body, and honor cancellation, `redirect: "error"`, TLS verification,
and `credentials: "omit"`. Those requirements apply to the adapter's HTTP client too. The default is
native `fetch`; no adapter or polyfill dependency is installed by this package. A pre-aborted signal
rejects before dispatch; the SDK deadline rejects even if an adapter fails to honor cancellation,
but such an adapter may continue its own network I/O.

`models(signal?)` reads `/v1/models`. Use `capabilities(model?, signal?)` to read
`GET /v1/capabilities` for the default model or an exact model name on a multi-model server.
Check `question_types`, `options.max`, `request` and `limits` before using a model-specific feature.
`timeoutMs` includes response-body reading. The optional `apiKey` is described in [API keys](#api-keys).
Use the server root (possibly with a proxy prefix), without `/v1`. HTTPS is required except for loopback
HTTP (localhost, 127.0.0.1, ::1), suitable for a local server or SSH tunnel. URL credentials/query/fragment
are rejected. Requests omit cookies and use `cache: "no-store"`.
`maxResponseBytes` defaults to 8 MiB and limits the actual streamed body, including HTTP errors;
oversized responses raise `BasalResponseTooLargeError`.

`BasalHTTPError` provides `statusCode`, `body` and the raw `retryAfter` header. Transport failures raise
`BasalTransportError`; malformed successful JSON raises `BasalProtocolError`. Original causes are kept
in `cause`. `BasalHTTPError.body` remains directly accessible but is non-enumerable, so default Node
inspection and JSON.stringify do not log it. There are no automatic retries or redirects. Types describe the native contract; successful
responses are checked to be JSON objects without full schema validation. Unknown JSON fields are preserved.

Native decision errors include a message in `error` and a machine-readable `code`.
HTTP 422 (`INVALID_REQUEST`) includes a `detail` array. HTTP 503 can indicate
`OVERLOADED` (check `retryAfter` before retrying) or `OUT_OF_MEMORY`.
Other engine failures return HTTP 500 (`INTERNAL_ERROR`).

Supports `choice`, `noul`, `score`, `multi`, `act`, `tool` and experimental `rank`.
Evidence requires a model with an evidence head. Native choice/score accepts 2–255
options for format-2 models (older model limits are checked by the server). Criterion insertion order matters; JavaScript enumerates integer-like object keys numerically,
so use textual keys (e.g. `low`, `high`) or an ordered score array. Evidence offsets count Unicode code
points; use the returned text, or `Array.from(state).slice(start, end).join("")` for textual states.

In browsers, the server/proxy must support your origin through CORS. Basal-rs does not enable CORS by default.
Keep API keys in server-side code; do not ship them to browsers.

Factories and concrete classes cover all seven question types.
`decide(state, questions, {model, signal})` infers exact question IDs, answer types, choice keys
and selected-label keys. Keep the inferred object type instead of widening it to `QuestionSet`.
`response.answer("department")` also infers the answer from its request key. The same question
definition can be reused under different keys; each key retains its own answer. `answer()` takes
a key, not a question object (changed before the initial release). Required fields are
validated before the promise resolves. Typed evidence defaults to an empty array; `response.raw`
retains the native JSON without those defaults. The raw call `decide(request, signal?)` returns the wire response.

The typed helpers use string keys. For `noul`, either description can be omitted.
The server uses the language default for each missing side and keeps the probability
keys `"true"` and `"false"`.

## Native review cascades (v1)

Use the raw `client.decide(request)` overload for a cascade alias. `(await client.models()).cascades`
lists aliases separately from physical models. Typed calls check `/v1/models` for an
explicit `cascade-` name and allow it only if it identifies a physical model.
Typed calls and `QuestionSpec.read` reject native review results, including
incomplete policies with native markers. The Python 3.0.5 router remains
compatible with typed reads when the answer satisfies the usual field checks.
Its `cascade` contains just `below` (a number or an array) and `escalated`.
It can also set `answered_by`, `level` and `model`. An LLM fallback with
`answered_by: "fallback"` can return null probabilities and confidence.
Check those fields at runtime before using a raw fallback result.

An older server can ignore `model`. Check capabilities before sending the state,
then verify every response against the policy SHA-256 pinned in your deployment.
This example expects one independent question and an illustrative Mini → Max
policy with thresholds 0.92 and 0.90. It returns a probability only for an
automatic decision. On `null` the application must arrange human review.

```typescript
import { BasalClient, BasalProtocolError, isCascadeRouter } from "@itsoltech/basal-client";

async function refundProbability(client: BasalClient, state: string, pinned: string): Promise<number | null> {
  const alias = "cascade-refunds-v1";
  const invalid = () => new BasalProtocolError("Unexpected cascade policy or result");
  const caps = await client.capabilities(alias);
  const router = caps.router;
  // isCascadeRouter verifies version 1, the review policy and the format of the digest.
  if (caps.model !== alias || caps.mode !== "cascade" || !isCascadeRouter(router) || router.levels !== 2
      || router.available !== true || router.signature_sha256 !== pinned) {
    throw invalid();
  }

  const result = await client.decide({
    model: alias, state,
    questions: { refund: { type: "noul", instructions: "Is a refund requested?" } },
  });
  const c = result.cascade;
  if (result.model !== alias || c?.version !== 1
      || c.policy !== "review" || c.signature_sha256 !== pinned
      || !Array.isArray(c.below) || c.below.length !== 1 || c.below[0] !== 0.92 || c.review_below !== 0.90
      || !Array.isArray(c.escalated) || !Array.isArray(c.human)
      || !result.answers || Object.keys(result.answers).length !== 1
      || !result.usage || result.usage.errors?.length || result.usage.skipped?.length) {
    throw invalid();
  }
  const a = result.answers.refund;
  if (a?.type !== "noul" || "error" in a || !Number.isFinite(a.noul) || a.noul < 0 || a.noul > 1
      || (a.level !== 1 && a.level !== 2) || result.usage.cascade_calls !== a.level) {
    throw invalid(); // Missing, skipped, failed or malformed.
  }
  const first = a.level === 1;
  if (a.model !== (first ? "basal-3.0-mini" : "basal-cortex-1.0-max")
      || a.answered_by !== (first ? "first" : "escalated")
      || (first ? c.escalated.length !== 0 : c.escalated.length !== 1 || c.escalated[0] !== "refund")) {
    throw invalid();
  }
  if (a.automated === true && a.abstain === false && c.human.length === 0
      && !("routing_reason" in a)) return a.noul;
  if (a.automated === false && a.abstain === true && a.level === 2
      && c.human.length === 1 && c.human[0] === "refund") return null;
  throw invalid();
}
```

For several questions, check every requested ID and its membership in `human`
and `escalated`. `usage.cascade_calls` counts levels for the whole request.
With tracing enabled, `result.trace?.refund?.routing_threshold` gives the
threshold used at the answering level. The optional `routing_reason` explains
abstention. `review: true` marks a sampled automatic answer. A proposal with
`abstain: true` is for the reviewer only.
HTTP 503 `ROUTE_UNAVAILABLE` and 504 `ROUTE_TIMEOUT` raise `BasalHTTPError`.

## Scalar keys in raw requests

In list criteria for `choice`, `multi` and choice-based `act`, a `JsonScalar` key can be
a string, finite number, boolean or null. Use distinct keys. Both `[1, "1"]` and
`[1, true]` collide. Use strings for integer identifiers beyond JavaScript’s safe range.

```typescript
import { BasalClient } from "@itsoltech/basal-client";

const client = new BasalClient();
const response = await client.decide({
  state: "Two tickets, please.",
  lang: "en",
  questions: {
    count: { type: "choice", instructions: "How many tickets?", criteria: [1, 2, null], coverage: 0.9 },
  },
});
const count = response.answers.count;
if (count?.type === "choice") {
  console.log(count.choice, count.answer_set); // Keys keep their original JSON types.
  console.log(count.probabilities["2"]);       // Object keys are strings.
}
```

A skipped question is `null`. A selected null key is an answer object with `choice: null`.
`multi.selected` and `act.answer` also preserve key types. Short-form costs can produce
scalar `action` and `refused` values. Full cost matrices use string action names.
The `expected_costs` map always has string keys. Score lists contain descriptions with
string indices, so `score` and `noul` answer sets always contain strings.

## Conditional questions and decisions

```typescript
import { BasalClient, choice, isQuestionError, score } from "@itsoltech/basal-client";

const client = new BasalClient();
const result = await client.decide("I received a cracked phone and need a refund today.", {
  intent: choice("What does the customer want?", { refund: "Money back", repair: "Repair" },
    { coverage: 0.9, max_error: 0.05 }),
  urgency: score("How urgent is the refund?", ["low", "medium", "high"], {
    ask_if: { intent: ["refund"] }, decision_rule: "builtin:argmax-v1",
  }),
}, { errors: "per_question", trace: true });

const urgency = result.answer("urgency");
if (urgency === null) console.log("Skipped", result.trace?.urgency?.reason);
else if (isQuestionError(urgency)) console.log(urgency.code, urgency.error, urgency.decision_rules_code);
else console.log(urgency.score, urgency.decision?.key, urgency.trace?.action, urgency.review);
```

- `ask_if` requires each named answer to match a listed value. Use choice keys, yes/no or
  true/false for noul, and level keys or unambiguous level text for score. A skipped question
  returns `null` and appears in `usage.skipped`. `depends_on: ["intent"]` declares a dependency.
  The server checks names and cycles and keeps each prompt independent of earlier answers.
- `errors: "request"` is the default. With `"per_question"`, a rejected question can return
  `{error, code, decision_rules_code?}` alongside valid answers. `usage.errors` lists the affected
  names. Local argument errors and request-wide failures still reject the call.
- `trace: true` requests a reason and action for each question in `result.trace`. The typed client
  also copies each available trace onto non-null results, including errors. A server may mark
  sampled answers with `review: true`. The raw response keeps the original fields.
- On `choice`, `noul` and `score`, `coverage` requests a ranked `answer_set`. Without a fitted threshold,
  the server returns every key and a `coverage_note`. `max_error` requests the `abstain` flag.
  Check it before acting. A string `max_error` in the response explains missing certification.
- On `noul` and `score`, `decision_rule` selects an experimental rule by ID. The optional `decision`
  gives the chosen key, method, probability, certification and rule metadata. The built-in
  `builtin:argmax-v1` selects the most probable key. Rules require text-only requests.

## Ranking candidates

```typescript
import { BasalClient, rank } from "@itsoltech/basal-client";

const client = new BasalClient();
const caps = await client.capabilities();
if (caps.question_types.includes("rank")) {
  const result = await client.decide("How long do I have to return an order?", {
    passages: rank("Does {candidate} answer the question?", [
      { key: "returns", text: "Returns are accepted for 30 days.", group: "Orders" },
      { key: "shipping", text: "Standard shipping takes a week.", group: "Orders" },
    ], { label: "Passage", top: 2, limit: 1 }),
  });
  console.log(result.answers.passages.top, result.answers.passages.ranking);
}
```

`rank` and `new RankQuestion` accept a key-to-text map, a list of texts or entries with
`text`, optional `key` and optional `group`. Missing keys use the index as a string.
Include the literal `{candidate}` in the instructions. The server screens candidates in groups of
`chunk` and reorders the best `top` with a final choice. Use `top: 0` to skip this step.
`limit` trims the returned ranking. Each entry has a `key` and a `score`, plus `choice` for
shortlisted candidates and `yes` for the original probability when using `prior` weights.
A weighted score can exceed one. The remaining options are `list_title`, `choice_instructions`,
`choice_context` and `order`. The server sets `limits.rank_max_candidates` for the entire request.
Rank is experimental and does not accept `ask_if`, `depends_on`, evidence, coverage or an error target. Keep media in a separate request.

## Thinking and model options

`DecisionRequest`, `DecisionOptions` and `buildRequest` support `think: "off" | "auto" | "force"`,
`think_text: boolean` and `early_exit: string | null`. Unset values stay absent. Typed calls omit
a null early-exit value and raw calls send it. Model discovery reports available settings.
Usage may include `lane`, `truncated`, `think_questions`, `reasoning_tokens` and `requests`.
Answers retain optional raw `think` and `meta` objects. The note's calibration identifier is
independent of the answer's calibration.

## API keys

Optional, SDK 0.7.0+. A server started with `auth.enabled: true` requires a key on every route
except `/health` and `/health/batches` (and `/metrics` by default). Create the key with
`basal keys create` and pass it as `apiKey`; the client then sends `Authorization: Bearer <key>`
on every inference and Batch/Files request. The key is an opaque string: the SDK only rejects an
empty or multi-line value. The SDK does not read environment variables; the Node.js example below reads
`BASAL_API_KEY` explicitly. Without `apiKey` no header is sent, as before. A server without
`auth.enabled` ignores the header.

```typescript
import { BasalClient } from "@itsoltech/basal-client";

const apiKey = process.env.BASAL_API_KEY;
const client = new BasalClient({ baseUrl: "https://basal.example.com", ...(apiKey ? { apiKey } : {}) });
```

A missing, unknown, revoked or expired key rejects with `BasalHTTPError` and `statusCode === 401`
(`body.error.code === "invalid_api_key"`); a key without the route's scope gives 403
(`"insufficient_scope"`). An unreachable key database gives 503. The key is not part of error
messages, and the client's header map is non-enumerable, so default Node inspection does not print it.

## Batch API

Resource helpers (`create`, `wait`, `results`) require SDK 0.5.0+.

Requires a Basal server with the Batch API enabled ([docs/BATCHES.md](https://github.com/itsoltech/basal-rs/blob/main/docs/BATCHES.md)).
Requires server 0.1.13+; every caller shares its configured Batch/Files storage namespace. If the server has
`auth.enabled`, set `apiKey` ([API keys](#api-keys)). Records are native `/v1/basal` requests; the SDK only transfers files and controls batches.
`client.files` and `client.batches` follow the OpenAI resource names and workflow (upload, create, retrieve, download).
That compatibility is in naming and workflow only: records are native Basal requests, not OpenAI chat payloads.

For images and audio, use inline `body.media`. Both `batchInput` and `batches.create({requests})` reject
`body.files` before serialization. Multipart uploads are available through `client.decide`.

```typescript
import { BasalBatchSubmissionError, BasalClient, batchInput, buildRequest, choice, parseBatchResults } from "@itsoltech/basal-client";

const client = new BasalClient({ baseUrl: "https://basal.example.com" });
const body = buildRequest("Klient prosi o zwrot.", { department: choice("Dział?", { returns: "Zwroty", support: "Wsparcie" }) }, {});

// Simplified: records in, terminal batch and records out.
const batch = await client.batches.create({ requests: [{ custom_id: "ticket-1", body }], metadata: { source: "tickets" } });
const done = await client.batches.wait(batch.id);           // completed, failed, expired or cancelled
for await (const line of client.batches.results(done.id)) { // output file, then error file
  console.log(line.custom_id, line.response?.status_code ?? line.error?.code);
}
```

```typescript
// Same steps as separate calls: upload, create, retrieve, download.
const file = await client.files.create({ file: batchInput([{ custom_id: "ticket-1", body }]), filename: "tickets.jsonl" });
const created = await client.batches.create({ input_file_id: file.id }, { idempotencyKey: "tickets-2026-10-20" });
const current = await client.batches.retrieve(created.id);
const lines = current.output_file_id ? parseBatchResults(await client.files.content(current.output_file_id)) : [];
```

| Resource method | Same as |
|---|---|
| `files.create`, `files.retrieve`, `files.list`, `files.delete`, `files.content` | `uploadFile`, `getFile`, `listFiles`, `deleteFile`, `downloadFile` |
| `batches.create({input_file_id, ...})`, `batches.retrieve`, `batches.list`, `batches.cancel` | `createBatch`, `getBatch`, `listBatches`, `cancelBatch` |
| `batches.create({requests, ...}, {idempotencyKey?, uploadTimeoutMs?, signal?})` | validate, `uploadFile`, `createBatch` |
| `batches.wait(id, {timeoutMs?, pollIntervalMs?, signal?})` | `getBatch` until a terminal status |
| `batches.results(id, {maxBytes?, timeoutMs?, signal?})` → async iterator | `getBatch`, `downloadFile`, line parsing |

`batches.create` takes exactly one of `input_file_id` and `requests` (a type error otherwise, and a `TypeError` at runtime).
`requests` is an iterable of `{custom_id, body, method?, url?}`; the SDK checks it before uploading anything: at least one
record, no other fields, unique `custom_id` of 1–256 UTF-8 bytes, `method` POST, `url` /v1/basal, an object `body`, at most
`MAX_BATCH_REQUESTS` (50 000) records and `MAX_BATCH_INPUT_BYTES` (200 000 000) bytes of JSONL. These are the server
defaults; a server configured lower refuses the upload or fails the batch. The JSONL is built in memory, so for a short
time memory holds up to about twice its size; `body` contents are checked by the server. Unknown top-level parameters
are refused locally in this form. The upload uses the client `timeoutMs` unless `uploadTimeoutMs` is set.
Without `idempotencyKey` the SDK generates one for the call. If the upload succeeds and creating the batch then fails
(HTTP, transport or abort), `BasalBatchSubmissionError` gives `fileId`, `idempotencyKey` and the original error in
`cause`. The file is not deleted and nothing is retried. The create may have succeeded on the server, so resume
with the file instead of uploading again:

```typescript
try { await client.batches.create({ requests, metadata }); }
catch (error) {
  if (!(error instanceof BasalBatchSubmissionError)) throw error;
  await client.batches.create({ input_file_id: error.fileId, metadata }, { idempotencyKey: error.idempotencyKey });
}
```

`batches.wait` retrieves immediately, then every `pollIntervalMs` (default 5000) until `completed`, `failed`, `expired`
or `cancelled`, and returns that batch. Check `status`, `errors` (validation errors of a `failed` batch) and
`request_counts`. Other and unknown statuses keep it waiting. `timeoutMs` (default 600 000) bounds the whole wait, including an
in-flight retrieve, which is aborted. It then raises `BasalBatchTimeoutError` with `batchId` and `lastBatch` (null if no
retrieve finished). The batch is not cancelled. HTTP and transport errors propagate without retries. Aborting
`signal` rejects with `BasalTransportError` (the reason in `cause`). Timers and listeners are removed when the wait ends;
nothing keeps running in the background.

`batches.results` does not wait: a batch that is not terminal raises `BasalBatchNotReadyError` (`batchId`, `status`).
It yields the records of `output_file_id`, then `error_file_id` (once if they are equal). Match records by `custom_id`, not by order. An
expired or cancelled batch yields its partial results; a completed batch can yield failed records (`response.status_code`
other than 200, or `error`). A batch without result files yields nothing. Each file is downloaded whole into memory,
bounded by `maxBytes` (default `maxResponseBytes`, 8 MiB); raise it for large results. `timeoutMs` is the deadline of each
download. The downloaded bytes are then decoded and checked one line at a time. A line that is not UTF-8 (including a BOM), not JSON, or not a
result envelope (`id`, `custom_id`, `response` or `error`) raises `BasalBatchResultError` (`fileId`, 1-based `line`, a
`BasalProtocolError`) after the earlier records were yielded; no record is skipped. Invalid arguments throw when
`results` is called; nothing is sent until iteration starts.

The flat methods below remain available with unchanged behavior. They never poll.

```typescript
import { BasalClient, batchInput, buildRequest, choice, parseBatchResults } from "@itsoltech/basal-client";

const client = new BasalClient({ baseUrl: "https://basal.example.com" });
const body = buildRequest("Klient prosi o zwrot.", { department: choice("Dział?", { returns: "Zwroty", support: "Wsparcie" }) }, {});
const file = await client.uploadFile({ file: batchInput([{ custom_id: "ticket-1", body }]), filename: "tickets.jsonl" });
const batch = await client.createBatch({ input_file_id: file.id, metadata: { source: "tickets" } }, { idempotencyKey: "tickets-2026-10-20" });
// Later:
const current = await client.getBatch(batch.id);
if (current.status === "completed" && current.output_file_id) {
  const lines = parseBatchResults(await client.downloadFile(current.output_file_id, { maxBytes: 256 * 1024 * 1024 }));
}
```

| Method | Route |
|---|---|
| `uploadFile({file, filename, expires_after?}, {signal?, timeoutMs?})` | `POST /v1/files` |
| `listFiles({after?, limit?, purpose?, signal?})`, `getFile(id)`, `deleteFile(id)` | `/v1/files[/{id}]` |
| `downloadFile(id, {signal?, timeoutMs?, maxBytes?})` → `Uint8Array` | `GET /v1/files/{id}/content` |
| `createBatch({input_file_id, metadata?, output_expires_after?}, {idempotencyKey?, signal?})` | `POST /v1/batches` |
| `listBatches({after?, limit?, signal?})`, `getBatch(id)`, `cancelBatch(id)` | `/v1/batches[/{id}[/cancel]]` |

Uploads accept `Uint8Array`, `ArrayBuffer`, `Blob` (a browser `File`, or Node's `fs.openAsBlob`) or a
`ReadableStream<Uint8Array>`. They never fetch URLs or read paths. The form sends `expires_after[...]`
and `purpose=batch` before the file part, as the server requires. Bytes and Blobs are sent with a
Content-Length; a stream is sent chunked and needs streaming request bodies (`duplex: "half"`): Node.js,
or Chromium over HTTP/2. Otherwise pass a Blob. The SDK takes ownership of a stream: it is
consumed and cancelled on abort, timeout or an early server answer (e.g. 413). The filename (1–255 UTF-8 bytes)
must not contain control characters or backslashes; it is stored by the server as given.

`downloadFile` returns the raw bytes and never parses JSON. It buffers the body in memory and is bounded by
`maxResponseBytes` (8 MiB by default). For larger result files, raise `maxBytes` for that call, and
`timeoutMs` if needed, instead of raising the client-wide limit. `parseBatchResults` turns the bytes into result lines; their
`response.body` is the native answer (`DecisionResponse` for status 200, the native error body otherwise).

`createBatch` fills `endpoint: "/v1/basal"` and `completion_window: "24h"` (the only accepted values).
`metadata` keeps insertion order, except integer-like keys, which JavaScript enumerates first.
`idempotencyKey` (1–128 visible ASCII characters) makes a retried create return the same batch while its
metadata is retained. The SDK does not retry on its own. Resource ids and cursors are URL-encoded;
the server answers malformed ids like missing resources (404). `cancelBatch` returns the batch in
`cancelling`; cancellation ends asynchronously.

`BasalBatchTimeoutError.lastBatch` and `BasalBatchNotReadyError.batch` are non-enumerable, like `BasalHTTPError.body`,
so default inspection does not log batch metadata. Errors use the same classes as the online API: `BasalHTTPError` with the
`{"error": {message, type, param, code}}` body and `retryAfter` (429/503), and
`BasalResponseTooLargeError` above the byte cap. Resource types preserve unknown fields at runtime, and
status/code enumerations accept future string values.

[Full documentation and publication setup](https://github.com/itsoltech/basal-rs/blob/main/docs/SDK.md).


## Basal 2.0 and Omni

Typed choice/score and act outcomes allow 2–255 options. The server remains
responsible for limits of older models and for calibration/model capabilities.
`tool` accepts OpenAI, MCP and Anthropic definition objects, optional non-tool
choices (`answer_directly`, `ask_user`, `none`), ranking, multi selection and
certified deferral. The SDK returns the decision and never executes tools.

Multi selection supports `threshold`, `exact`, `iou` and `f1`, count limits,
`exclusive`, `fallback` and `fallback_threshold`. `threshold` is optional in
results because objective-based responses instead contain `objective` and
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

```typescript
import { BasalClient, image, tool, multi } from "@itsoltech/basal-client";
async function inspect(file: File) {
  const response = await new BasalClient().decide("Inspect the supplied material.", {
    route: tool("Choose a tool.", [{name:"inspect", description:"Inspect material", inputSchema:{type:"object"}}], {extra:["none"], rank:2, description_chars:120}),
    labels: multi("Select visible objects.", {animal:"An animal", vehicle:"A vehicle"}, {objective:"f1"}),
  }, {model:"basal-omni-1.0-mini", lang:"en", media:[image(new Uint8Array(await file.arrayBuffer()))]});
  console.log(response.answers.route, response.answers.labels.expected_score);
}
```

Tool descriptions are normalized by the server. Omit `description_chars`
to keep the default cap of 300 Unicode code points;
use `0` to disable truncation. Descriptions longer than a positive cap are
shortened at a word boundary where possible, with an ellipsis appended. The SDK forwards this option
without changing the supplied tool definitions.

## Media uploads

Pass ordered `files` to an online call using `Blob` or `File` with an explicit `image/...` or
`audio/...` MIME type. The SDK sends a JSON `request` part and one `media` part per file.
Fetch supplies the multipart boundary. Inline `media` items come first and the combined limit
is eight. Omit `files` or pass an empty list to use JSON. For `buildRequest` and Batch JSONL,
use inline `media` only.

```typescript
import { BasalClient, noul } from "@itsoltech/basal-client";

async function inspectReceipt(client: BasalClient, photo: File) {
  const result = await client.decide("", { receipt: noul("Is this a receipt?") }, { files: [photo] });
  return result.answers.receipt.noul;
}
```

The raw online call accepts the same files on `OnlineDecisionRequest`, for example
`client.decide({ state: "", questions: { receipt: { type: "noul", instructions: "Is this a receipt?" } }, files: [photo] })`.
