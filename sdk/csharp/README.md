# ITSOL.Basal.Client

The asynchronous C# SDK for `POST /v1/basal` and the Batch/Files API runs on
.NET 8+ without a GPU or external runtime dependencies. The package uses its own
version and release tag `sdk-csharp-vX.Y.Z`.

Version 0.8.0 targets the Basal 3.0.5 request and response format. It removes the
retired task helpers and preprocessing option. Rebuild consumers and use named
`DecisionOptions` arguments. The raw `Question.MaxError` property now takes a single
`double?`. Conditional questions can return null, and an individual question error
can appear alongside successful answers. See [conditional questions](#conditional-questions-and-errors)
and the [changelog](https://github.com/itsoltech/basal-rs/blob/main/sdk/csharp/CHANGELOG.md)
for migration details.

For a published release use `dotnet add package ITSOL.Basal.Client`. To build
0.8.0 from this checkout, run these commands from `sdk/csharp` and use `dist` as
a local NuGet source.

```sh
dotnet restore examples/Decide/Decide.csproj --locked-mode --configfile nuget.config
dotnet pack ITSOL.Basal.Client/ITSOL.Basal.Client.csproj --no-restore -c Release -o dist
```

```csharp
using ITSOL.Basal;

using var client = new BasalClient();
// These criteria may be loaded asynchronously from a database before preparation.
var criteria = new Dictionary<string, string> { ["returns"] = "Zwroty", ["support"] = "Wsparcie techniczne" };
var questions = QuestionBuilder.Prepare(q => new
{
    Department = q.Choice("Do którego działu skierować zgłoszenie?", criteria),
    Urgent = q.Noul("Czy sprawa jest pilna?"),
});
var response = await client.DecideAsync("Klient prosi o zwrot pieniędzy za uszkodzony telefon.",
    new { questions.Department, questions.Urgent });
Console.WriteLine($"Dział: {response.Answers.Department.Choice}, P(tak): {response.Answers.Urgent.Noul}");
```

Load database/enum values first, then call `QuestionBuilder.Prepare` once. Its factory is
synchronous and snapshots each built-in question's configuration. The prepared fields can be
cached and reused; they never receive answers. Each decision creates a fresh answer shape.
An asynchronous `Prepare` lambda is rejected at compile time and may report ambiguous overloads;
load its inputs before calling `Prepare`.

You can pass the whole anonymous prepared object, select a subset, rename a field, or reuse
one definition under several names:

```csharp
var one = await client.DecideAsync(state, new { Department = questions.Department });
var repeated = await client.DecideAsync(state, new
{
    FirstDepartment = questions.Department,
    SecondDepartment = questions.Department,
});
var whole = await client.DecideAsync(state, questions);
```

The two repeated members receive independent results. `response.Answers` has the same inferred
field types as the selected object, without casts or null suppression. Concurrent decisions
can share the prepared object. Reading a prepared field's result itself throws; read the
returned response instead. Fields from a previous response cannot be used as prepared definitions.

The direct-object `DecideAsync` is an extension in `ITSOL.Basal`; keep `using ITSOL.Basal` in scope.
It supports anonymous objects and named shapes with one public constructor whose parameter
names/types match all public answer members. Positional records are a convenient named form:

```csharp
public sealed record TicketQuestions(ChoiceField Department, NoulField Urgent);

// Inside the calling method:
// var prepared = QuestionBuilder.Prepare(q => new TicketQuestions(
//     q.Choice("Which department?", criteria), q.Noul("Is this urgent?")));
// var response = await client.DecideAsync(state, prepared);
// string choice = response.Answers.Department.Choice;
```

A named prepared class built with a builder-dependent constructor can select its members into
`new { questions.Department, questions.Urgent }` instead of being passed whole. Reconstruction
calls the matching public constructor before HTTP; it must preserve the supplied answer fields.
The SDK rejects constructors that swap or replace answer fields. Pass a concrete shape type;
a base/interface-typed variable is rejected instead of dropping derived questions.
Constructor metadata is shallow-copied and passed through the constructor again, so use direct
assignments rather than transformations. Members outside the constructor are not copied.
Answer getters must return stable fields. No private fields or readonly backing fields are modified.
The request order follows the selected shape's constructor parameters. Explicit wire IDs from
`q.Add` remain explicit; inferred IDs come from the selected member names. An explicit ID cannot
be repeated under multiple names. To cancel, use the named argument `cancellationToken: token`.

For questions prepared inline, the existing synchronous factory is also available:

```csharp
var response = await client.DecideAsync(state, q => new
{
    Department = q.Choice("Which department?", criteria),
    Urgent = q.Noul("Is this urgent?"),
});
```

The returned member name is the exact request ID: `Department` and `Urgent` above.
There is no separate key string. The anonymous object preserves each answer field's type.
Factories cover `Choice`, `Noul`, `Score`, `Multi`, `Act`, `Tool` and `Rank` with the same typed options as
`Questions` factories. Read fields after awaiting
`DecideAsync`. The factory runs once, before HTTP, and the builder closes when it returns.
The factory must be synchronous: finish any asynchronous preparation before calling `DecideAsync`.
Factories returning `Task` or `ValueTask` are rejected at compile time.
An untyped `async` lambda can report ambiguous overloads; use a synchronous factory instead.
All results are validated before any field becomes readable. Failed or cancelled requests
leave captured fields unreadable; early reads throw `InvalidOperationException`.

Reuse a definition by creating one field for each member:

```csharp
var routing = Questions.Choice("Which department?", ("returns", "Returns"), ("support", "Support"));
var response = await client.DecideAsync(state, q => new
{
    Department = q.Choice(routing),
    SecondDepartment = q.Choice(routing),
});
// The two IDs have independent answers, even though the definition is shared.
```

A named class can express the same shape:

```csharp
sealed class TicketQuestions(QuestionBuilder q, ChoiceQuestion routing)
{
    public ChoiceField Department { get; } = q.Choice(routing);
    public ChoiceField SecondDepartment { get; } = q.Choice(routing);
    public NoulField Urgent { get; } = q.Noul("Is this urgent?");
}

// Inside the calling method:
// var response = await client.DecideAsync(state, q => new TicketQuestions(q, routing));
// string selected = response.Answers.Department.Choice;
```

Return inferred fields as initialized, readable public properties or public fields on the
factory's object; inference uses the compile-time returned type and examines only its top-level
answer members. Nested or `object`-typed members do not provide inferred IDs. Question order
follows field creation in the factory, independently of member-discovery order. Names preserve case.
Use an anonymous object, record, class or struct for inferred names; tuples with inferred fields
are rejected because tuple aliases are not available at runtime. Inherited base-class members
are included. Inherited interface members and hidden duplicate fields are not supported;
return a concrete shape with unambiguous members.
Answer property getters are read once before HTTP; do not construct fields inside a getter.

For inline DecideAsync factories, create a fresh object and its fields in each invocation. The SDK rejects fields from
another builder and rejects using one inferred field under two different member names before HTTP.
Reuse definitions through `q.Choice(routing)` etc. instead of caching inline-factory fields in `static` or with `??=`.
Fields created by `QuestionBuilder.Prepare` may be cached and shared as described above.
Do not use builders concurrently or add questions after the factory returns.
Fields are read-only views of checked result records; `.Result` exposes the record itself.
Member names are discovered with built-in .NET reflection; no source generator, dynamic compilation
or external dependency is added. To set a wire ID explicitly, `q.Add("custom_id", definition)` remains
available and overrides the member name; tuples using only explicit IDs also remain available.
Generic custom definitions can use `q.From(definition)` and the field's `.Result`.

For dynamic question sets, a dictionary remains available:

```csharp
var response = await client.DecideAsync("A damaged phone.",
    Questions.Create(("department", routing), ("second_department", routing)));
if (response.Answer("department") is ChoiceResult answer)
    Console.WriteLine(answer.Choice);
// response.Answers["second_department"] is also available.
```

Dictionary values have the common `AnswerResult?` type. Pattern matching distinguishes
successful results, `QuestionError` and a skipped question (`null`). An unknown ID throws
`KeyNotFoundException`.
Use the object factory for exact named field types without pattern matching or null suppression.

For structured states, criteria and cost matrices use `System.Text.Json.Nodes.JsonObject`/`JsonArray`.
The server determines which models support evidence spans. Extra native fields are retained
with `JsonExtensionData`; do not duplicate explicit property names in `Extra`.
For a completely native request, use the `DecideAsync(JsonObject)` overload. It preserves explicit
JSON null fields, including `instructions: null`; null DTO properties are omitted.

When a list of criteria contains numbers, booleans or JSON null, use the native
`Answer` properties to read the original key types. This example imports
`System.Text.Json.Nodes` for `JsonArray`.

```csharp
var result = await client.DecideAsync(new DecisionRequest
{
    State = "The parcel weighs 20 kg.",
    Questions = new()
    {
        ["weight"] = new Question
        {
            Type = "choice", Instructions = "What is the weight in kg?",
            Criteria = new JsonArray(10, 20)
        }
    }
});
int weight = result.Answers["weight"]!.RawChoice.GetInt32();
```

`RawChoice`, `RawAnswerSet`, `RawSelected`, `RawAction`, `RawOutcome` (wire field
`answer`) and `RawRefused` are `JsonElement` values. Check `ValueKind` to distinguish
an absent field (`Undefined`) from a JSON null key (`Null`). Iterate the two array
fields with `EnumerateArray()`. The corresponding text properties return null for
non-text keys or arrays containing any non-text key. `Selected` and `AnswerSet` give
detached copies. The typed question helpers still use string keys. JSON object
members in `Probabilities` and `ExpectedCosts` always have string names.

`ModelsAsync()` reads `/v1/models`. Use `await client.CapabilitiesAsync()` to discover
the default model's question types and limits or `await client.CapabilitiesAsync(model)`
for an exact model name on a multi-model server. The latter sends a percent-encoded
`model` query parameter to `GET /v1/capabilities`. Check `QuestionTypes`, `Options`,
`Request?.MediaUpload` or `Request?.Coverage` before using optional features. `Limits`
keeps the native JSON, including `rank_max_candidates` when available.
All methods accept a `CancellationToken`.
The configurable timeout (default 120 seconds) includes response-body reading. The optional `apiKey` is described in [API keys](#api-keys). Use the server root (possibly with a proxy prefix), without `/v1`.

The default constructor owns its HTTP connection pool; dispose the SDK client when finished. The constructor
accepting an existing `HttpClient` leaves ownership to its caller and supports `IHttpClientFactory`. Configure
that client's handler with `AllowAutoRedirect=false`; its own timeout also applies. The owned handler
also sets `UseProxy=false`. An injected client controls its own proxy and TLS settings; keep certificate
verification enabled and configure the client's behavior before sending requests.

HTTPS is required except for loopback HTTP, suitable for a local server or SSH tunnel. URL credentials,
query and fragment are rejected. `maxResponseBytes` defaults to 8 MiB and limits the actual stream,
including HTTP errors. An oversized response raises `BasalException`.

`BasalHttpException` provides `StatusCode`, `Body` and raw `RetryAfter`. When overloaded,
the native endpoint returns HTTP 503 with code `OVERLOADED` and a `Retry-After` header.
Other SDK failures raise `BasalException` with the original cause in `InnerException`.
Caller cancellation remains an
`OperationCanceledException`. No automatic retries. Responses deserialize into typed native DTOs.

Native choice/score accepts 2–255 options for format-2 models (older model limits are checked by the server). Preserve criterion insertion order. Multi probabilities are
independent, with `SetConfidence`. Evidence offsets count Unicode characters, not UTF-16 units; prefer
`EvidenceSpan.Text` when displaying a quote. The SDK does not execute selected actions.

Namespace: `ITSOL.Basal`. Factories in `Questions` and concrete `ChoiceQuestion`, `NoulQuestion`,
`ScoreQuestion`, `MultiQuestion`, `ActQuestion`, `ToolQuestion` and `RankQuestion` classes
have typed options. `Create` builds the question map without generic annotations. The object factory retains exact field types in
`response.Answers`; the dictionary overload returns checked records keyed by request ID.
`response.Raw` retains native DTOs/extensions. Add `new DecisionOptions(Model: model)`
and a cancellation token to either the dictionary or object-factory overload; the raw DTO/JsonObject overloads remain.

## Routing v1 and human review

`(await client.ModelsAsync()).Cascades` lists aliases separately from physical models.
Each entry includes `Name`, `Routes`, `Available` and `SignatureSha256`. For an alias, use
the raw `DecideAsync(DecisionRequest)` or `DecideAsync(JsonObject)` overload. Typed
questions check names starting with `cascade-` against the physical model list and
reject aliases. The typed `Read` and `Parse` helpers throw `BasalException` for native review
results, including incomplete policy metadata. With older SDKs inspect the full JSON
before enabling aliases.

The Python 3.0.5 router returns only `Below` and `Escalated` in `Cascade`. A single
threshold is a number and multiple thresholds form an array. Typed questions still accept
these responses and `AnsweredBy == "fallback"` when the answer passes the usual checks.
Use the raw response for fallback answers with null probabilities or confidence.

This example uses one text question with two string keys. Supply the SHA-256 digest
from the approved deployment configuration. Check discovery before sending the state
and check every response, even on HTTP 200. Older servers can ignore `model`.

```csharp
using ITSOL.Basal;
using System.Text.Json;
using System.Text.Json.Nodes;

static async Task<string?> IntentAsync(BasalClient client, string text, string expectedHash)
{
    const string alias = "cascade-zgloszenia-v1";
    var caps = await client.CapabilitiesAsync(alias);
    if (caps.Model != alias || caps.Mode != "cascade" || expectedHash is not { Length: 64 } ||
        caps.Endpoints?.Contains("/v1/basal") != true || caps.QuestionTypes?.Contains("choice") != true ||
        caps.Router is not { Version: 1, Policy: "review", Available: true, Levels: >= 2 and <= 4 } router ||
        router.SignatureSha256 != expectedHash)
        throw new BasalException("Expected cascade unavailable");

    var result = await client.DecideAsync(new DecisionRequest
    {
        Model = alias, State = text,
        Questions = new()
        {
            ["intent"] = new Question
            {
                Type = "choice", Instructions = "What is requested?",
                Criteria = new JsonObject { ["return"] = "A return", ["other"] = "Other" }
            }
        }
    });
    if (result.Model != alias || result.Cascade is not { Version: 1, Policy: "review" } run ||
        run.SignatureSha256 != expectedHash || run.Below.ValueKind != JsonValueKind.Array ||
        run.Below.GetArrayLength() != router.Levels - 1 || run.ReviewBelow is not (> 0 and <= 1) ||
        run.Below.EnumerateArray().Any(n => n.ValueKind != JsonValueKind.Number ||
            !n.TryGetDouble(out var threshold) || threshold is not (> 0 and <= 1)) ||
        result.Answers is not { Count: 1 } || !result.Answers.TryGetValue("intent", out var answer) ||
        answer is not { Type: "choice", Error: null, Model: { Length: > 0 }, Level: >= 1 } ||
        result.Usage is not { InputTokens: >= 0, OutputTokens: >= 0 } ||
        result.Usage.Errors is { Count: > 0 } || result.Usage.Skipped is { Count: > 0 })
        throw new BasalException("Unexpected cascade response");
    bool first = answer.Level == 1;
    if (answer.Model == alias || answer.Level > router.Levels || result.Usage.CascadeCalls != answer.Level ||
        answer.AnsweredBy != (first ? "first" : "escalated") ||
        !(first ? run.Escalated is [] : run.Escalated is ["intent"]))
        throw new BasalException("Inconsistent answer origin");
    if (answer is { Automated: false, Abstain: true } && run.Human is ["intent"] && answer.Level == router.Levels)
        return null;  // The application must arrange human review.
    if (answer is not { Automated: true, Abstain: false, Choice: "return" or "other" } ||
        run.Human is not [] || answer.RoutingReason is not null || answer.Deferred == true)
        throw new BasalException("Unsafe cascade answer");
    return answer.Choice;
}
```

Stop automation on any exception or missing field. For multiple questions, check
the full set of IDs and each answer's flags against `Cascade.Human` before acting.
An answer with `Review == true` was sampled for audit independently of abstention.
The server does not enqueue a human review. For a nullable choice key, distinguish
`RawChoice.ValueKind == JsonValueKind.Null` from a skipped answer.

## API keys

Optional, SDK 0.7.0+. A server started with `auth.enabled: true` requires a key on every route
except `/health` and `/health/batches` (and `/metrics` by default). Create the key with
`basal keys create` and pass it by name as `apiKey` (the last optional parameter of both
constructors); the client then sends `Authorization: Bearer <key>` on every inference and
Batch/Files request. With an injected `HttpClient` the header is set per request, not in its
`DefaultRequestHeaders`. The key is an opaque string: the SDK only rejects an empty or multi-line
value. The SDK does not read environment variables; the example below reads `BASAL_API_KEY`
explicitly. Without `apiKey` no header is sent, as before. A server without `auth.enabled`
ignores the header.

```csharp
using var client = new BasalClient("https://basal.example.com",
    apiKey: Environment.GetEnvironmentVariable("BASAL_API_KEY"));
```

A missing, unknown, revoked or expired key raises `BasalHttpException` with `StatusCode == 401`
(`Body["error"]["code"]` is `invalid_api_key`); a key without the route's scope gives 403
(`insufficient_scope`). An unreachable key database gives 503. The key is not part of exception
messages or `ToString()`.

## Batch API

Resource helpers (`create`, `wait`, `results`) require SDK 0.5.0+.

Requires server 0.1.13+ with the Batch API enabled ([docs/BATCHES.md](https://github.com/itsoltech/basal-rs/blob/main/docs/BATCHES.md)). The same client,
optional API key, proxy prefix, HTTPS rule, redirect refusal, timeout, cancellation and error types apply.
Batches run native `/v1/basal` records only. Each JSONL line is one `BatchInputLine`.
Use `Body = decisionRequest.ToJson()` to serialize a raw `DecisionRequest` without
sending unset options as explicit nulls.

```csharp
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using ITSOL.Basal;

using var client = new BasalClient("http://127.0.0.1:8000");
var lines = new[]
{
    new BatchInputLine { CustomId = "ticket-1", Body = JsonNode.Parse("""{"state":"A damaged phone.","questions":{"urgent":{"type":"noul","instructions":"Is it urgent?"}}}""")! },
};
var jsonl = string.Join("\n", lines.Select(line => JsonSerializer.Serialize(line))) + "\n";
var input = await client.UploadFileAsync(Encoding.UTF8.GetBytes(jsonl), "tickets.jsonl",
    new ExpiresAfter { Seconds = 7 * 24 * 3600 });
var batch = await client.CreateBatchAsync(new CreateBatchRequest
{
    InputFileId = input.Id,
    Metadata = new Dictionary<string, string> { ["job"] = "tickets" },
    OutputExpiresAfter = new ExpiresAfter { Seconds = 7 * 24 * 3600 },
}, idempotencyKey: "tickets-2026-10-20");

using var deadline = new CancellationTokenSource(TimeSpan.FromHours(25));
while (!BatchStatus.IsTerminal(batch.Status))
{
    await Task.Delay(TimeSpan.FromSeconds(30), deadline.Token);
    batch = await client.GetBatchAsync(batch.Id, deadline.Token);
}
if (batch.OutputFileId is string outputId)
{
    var bytes = await client.DownloadFileContentAsync(outputId, maxBytes: 64 * 1024 * 1024);
    foreach (var line in Encoding.UTF8.GetString(bytes).Split('\n', StringSplitOptions.RemoveEmptyEntries))
    {
        var result = JsonSerializer.Deserialize<BatchResultLine>(line)!;
        Console.WriteLine($"{result.CustomId}: {result.Response?.StatusCode}");
    }
}
```

- `UploadFileAsync` accepts caller-owned bytes (`ReadOnlyMemory<byte>`/`byte[]`) or a readable `Stream`; it never
  fetches URLs. A stream is read once from its current position and is not disposed or rewound, so the upload is
  never retried. The form sends `expires_after[...]` before the file part and `purpose=batch`. File names need
  1–255 UTF-8 bytes without control characters, `"` or `\`. The client timeout covers the whole upload; use a
  client with a longer timeout for large files.
- `CreateBatchAsync` sends `endpoint=/v1/basal` and `completion_window=24h` by default. Without an
  `idempotencyKey` (1–128 visible ASCII characters) each call creates a new batch; with one, repeating the same
  request after a lost answer returns the existing batch and different data gives HTTP 409.
- `ListFilesAsync(after, limit, purpose)` and `ListBatchesAsync(after, limit)` return one `ListPage<T>`; continue
  with `after: page.LastId` while `page.HasMore`. The SDK does not page or poll on its own: `GetBatchAsync` is one
  request, so use your own interval and deadline. `CancelBatchAsync` requests cancellation and returns the batch.
- `DownloadFileContentAsync(fileId)` returns raw bytes without JSON parsing, limited by `maxResponseBytes`. Raise
  the limit for one call with `maxBytes`, or stream into a caller-owned file with
  `DownloadFileContentAsync(fileId, destination, maxBytes)`; the destination is not disposed and may hold a partial
  copy after a failure. The client timeout also covers reading the whole body. Result lines can be parsed with `BatchResultLine`; a status-200 `Response.Body` deserializes
  as `DecisionResponse`.
- `Batch.Status` is a string (see `BatchStatus`); DTOs keep unknown fields in `Extra`. IDs and query values are
  percent-escaped. Errors are `BasalHttpException` with the `{"error": {...}}` body and raw `Retry-After` (429/503).

### Resources: `client.Files` and `client.Batches`

The same operations are also available under OpenAI-style resource names. The flat methods above remain with
unchanged signatures and behavior. "OpenAI-style" refers only to resource names and the
upload → create → retrieve → content workflow: records are still native `/v1/basal` requests, not chat payloads.

| Resource method | Flat method |
|---|---|
| `Files.CreateAsync(bytes or stream, filename, expiresAfter)` | `UploadFileAsync` |
| `Files.RetrieveAsync`, `ListAsync`, `DeleteAsync` | `GetFileAsync`, `ListFilesAsync`, `DeleteFileAsync` |
| `Files.ContentAsync(fileId, maxBytes)` / `(fileId, destination, maxBytes)` | `DownloadFileContentAsync` |
| `Batches.CreateAsync(CreateBatchRequest, idempotencyKey)` | `CreateBatchAsync` |
| `Batches.RetrieveAsync`, `ListAsync`, `CancelAsync` | `GetBatchAsync`, `ListBatchesAsync`, `CancelBatchAsync` |

```csharp
// 1. Existing input file: files.create -> batches.create -> retrieve -> files.content.
var file = await client.Files.CreateAsync(Encoding.UTF8.GetBytes(jsonl), "tickets.jsonl");
var created = await client.Batches.CreateAsync(new CreateBatchRequest { InputFileId = file.Id }, idempotencyKey: "tickets-1");
var current = await client.Batches.RetrieveAsync(created.Id);
if (current.OutputFileId is string id) { byte[] raw = await client.Files.ContentAsync(id); }

// 2. Records: validate, upload and create in one call; then wait and read the results.
Batch batch;
try
{
    batch = await client.Batches.CreateAsync(
        [new BatchInputLine { CustomId = "ticket-1", Body = JsonNode.Parse("""{"state":"A damaged phone.","questions":{"urgent":{"type":"noul","instructions":"Is it urgent?"}}}""")! }],
        new CreateBatchOptions { Metadata = new Dictionary<string, string> { ["job"] = "tickets" } });
}
catch (Exception error) when (error is IBatchSubmissionFailure failure)
{
    // The input file was uploaded but creation was not confirmed: resume with the same file and key.
    batch = await client.Batches.CreateAsync(failure.Request, failure.IdempotencyKey);
}
batch = await client.Batches.WaitAsync(batch.Id, timeout: TimeSpan.FromMinutes(30));
await foreach (var line in client.Batches.ResultsAsync(batch.Id))
    Console.WriteLine($"{line.CustomId}: {line.Response?.StatusCode.ToString() ?? line.Error?.Code}");
```

- `Batches.CreateAsync(IEnumerable<BatchInputLine>, CreateBatchOptions?)` checks every record before any HTTP:
  at least one and at most 50,000 (`BasalBatches.MaxRequests`), no null record, `custom_id` of 1–256 UTF-8 bytes
  and unique byte for byte, `method` `POST`, `url` `/v1/basal`, a `JsonObject` body and no `Extra` fields; the
  generated JSONL may not exceed 200,000,000 bytes (`MaxInputBytes`). The server may be configured lower. The file
  name, idempotency key and options are also checked first. Invalid input raises `ArgumentException`.
- That JSONL is built **in memory** in one growing buffer (while it grows, transiently up to about three times the
  JSONL size, plus one serialized record) and uploaded as one file
  (`purpose=batch`, `CreateBatchOptions.Filename`/`InputExpiresAfter`). The client timeout covers the whole upload.
  For larger or streamed inputs, upload a file yourself and use the input-file overload.
- `CreateBatchOptions` holds `Endpoint` (`/v1/basal`), `CompletionWindow` (`24h`), `Metadata`,
  `OutputExpiresAfter` and `IdempotencyKey`. Without a key, a fresh `basal-sdk-…` key is generated for the call.
  The key protects only the create request, not the upload.
- An upload failure propagates unchanged. If creation then fails, `BatchSubmissionException` (with the HTTP,
  transport or response error in `InnerException`) is raised; caller cancellation raises
  `BatchSubmissionCanceledException`, which is still an `OperationCanceledException` for your token. Both implement
  `IBatchSubmissionFailure` with `InputFile`, `FileId`, `IdempotencyKey` and the `Request` to resend. The SDK never
  retries, deletes the uploaded file or cancels a batch.
- `Batches.WaitAsync(batchId, timeout, pollInterval)` retrieves immediately, then every `pollInterval` (default
  5 s) until `completed`, `failed`, `expired` or `cancelled`, and returns that `Batch` (a `failed` batch carries its
  `Errors`). One monotonic deadline (default 600 s; positive values up to 4294967294 ms) covers the whole wait,
  including in-flight HTTP requests, through a linked `CancellationToken`. Unknown statuses keep polling until it.
  On timeout `BatchWaitTimeoutException` has `BatchId` and `LastBatch` (null if no retrieval finished); the server
  batch keeps running. Your `cancellationToken` raises `OperationCanceledException`. HTTP errors propagate, no retry.
- `Batches.ResultsAsync(batchId, maxBytesPerFile)` is an `IAsyncEnumerable<BatchResultLine>`. Enumeration first
  retrieves the batch; a non-terminal batch raises `BatchNotReadyException` (`Batch`) without waiting. It then reads
  `OutputFileId` and `ErrorFileId` (once if equal). Each file is **downloaded whole into memory** within
  `maxBytesPerFile` (default `maxResponseBytes`, 8 MiB) and parsed one line at a time; this is not unbounded
  streaming, so raise the cap for large result files or use `Files.ContentAsync` with a destination stream. Lines
  keep `custom_id`, the native `Response` and the record `Error`: completed batches can contain failed records,
  expired or cancelled batches partial results. A batch without result files yields nothing; batch-level validation
  errors are in `Batch.Errors`. Invalid UTF-8, JSON or envelopes raise `BatchResultFormatException` with `FileId` and
  1-based `Line`, never the line content. Each enumeration repeats the requests.

[Full documentation and publication setup](https://github.com/itsoltech/basal-rs/blob/main/docs/SDK.md).


## Basal 2.0 and Omni

Typed choice/score and act outcomes allow 2–255 options. The server remains
responsible for limits of older models and for calibration/model capabilities.
`tool` accepts OpenAI, MCP and Anthropic definition objects, optional non-tool
choices (`answer_directly`, `ask_user`, `none`), ranking, multi selection and
certified deferral. The SDK returns the decision; it never executes tools.

Multi selection supports `threshold`, `exact`, `iou` and `f1`, count limits,
`exclusive`, `fallback` and `fallback_threshold`. `threshold` is optional in
results because objective-based responses instead contain `objective` and
`expected_score`; constraint diagnostics remain available. Single tool selection
can be null on certified deferral, while multi mode returns a tool list. Under the
threshold objective, `Min` takes precedence when it exceeds `Max`. The server
checks how many labels can be selected together given exclusivity and fallback rules.

Typed request options include `lang` (`pl`/`en`), ordered inline `media` and
`detail` (`default`/`high`). Media helpers accept encoded bytes, base64 or a data
URL; they never fetch URLs. Read files explicitly in your application. Decoding,
model support and resource limits are checked by the server. Omni requires a
CUDA server started with media enabled. `calibration: "text"` means text
calibration applied to media, not validated calibration for images/audio.

Usage exposes `longest_prompt_tokens`, `second_order_branches` and media counts,
soft tokens and detail. Discovery exposes `prompt_format`, `orders`, enabled
media and calibration temperatures. Use the exact model names returned
by `ModelsAsync()`. The server validates each model’s capabilities.

```csharp
var response = await client.DecideAsync("Inspect the supplied material.", q => new {
    Route = q.Tool("Choose a tool.", new[] { JsonNode.Parse("""{"name":"inspect","description":"Inspect material","inputSchema":{"type":"object"}}""")!.AsObject() }, new ToolOptions(Extra: ["none"], Rank: 2, DescriptionChars: 120)),
    Labels = q.Multi("Select visible objects.", new Dictionary<string,string> { ["animal"]="An animal", ["vehicle"]="A vehicle" }, new MultiOptions(Objective:"f1")),
}, new DecisionOptions(Model:"basal-omni-1.0-mini", Lang:"en", Media:[Media.Image(File.ReadAllBytes("photo.jpg"))]));
Console.WriteLine(response.Answers.Route.Tool);
```

Tool descriptions are normalized by the server. Omit `description_chars`
(`DescriptionChars` in .NET) to keep the default cap of 300 Unicode code points;
use `0` to disable truncation. Descriptions longer than a positive cap are
shortened at a word boundary where possible, with an ellipsis appended. The SDK forwards this option
without changing the supplied tool definitions.

## Conditional questions and errors

Use the exact request IDs in `AskIf` and `DependsOn`, including case. When selecting
a subset of prepared fields, keep the referenced IDs in the request. Renaming a
member leaves its dependencies as originally written.

```csharp
var response = await client.DecideAsync("I want to return my phone.", q => new
{
    Returns = q.Noul("Is this about a return?", new EvidenceOptions(
        Coverage: 0.9, MaxError: 0.05, DecisionRule: "builtin:argmax-v1")
    {
        NoulCriteria = new(True: "A product return", False: "Another topic")
    }),
    Urgency = q.Score("How urgent is the request?", ["low", "medium", "high"],
        new EvidenceOptions { AskIf = new Dictionary<string, string[]> { ["Returns"] = ["true"] } }),
    FollowUp = q.Noul("Does this need a reply?", new EvidenceOptions { DependsOn = ["Returns"] })
}, new DecisionOptions(Errors: "per_question", Trace: true) { Think = "off" });

var urgency = response.Answers.Urgency;
if (urgency.Error is { } failure)
    Console.Error.WriteLine($"{failure.Code} {failure.Error}");
else if (urgency.Skipped)
    Console.WriteLine(urgency.Trace?.Reason);
else
    Console.WriteLine(urgency.Score);

if (response.Answers.Returns.ResultOrNull is { } answer)
{
    Console.WriteLine(answer.Decision?.Key);
    if (answer.Abstain == true || answer.Review == true) Console.WriteLine("Send for review");
}
```

- `NoulCriteria` sets the descriptions in `criteria.true` and `criteria.false`.
  You can omit either side to keep the default wording for the prompt language.
  The keys remain `"true"` and `"false"`.
- `AskIf` requires each named answer to match a listed choice key, noul side
  (`yes`/`no` or `true`/`false`) or score key/text. The server checks references and
  cycles. `DependsOn` declares dependencies without putting earlier answers into
  later prompts. Both are available on every typed question except rank.
- By default (`Errors: "request"`) one invalid question fails the request.
  `"per_question"` lets the server return individual errors with a message, code
  and optional `DecisionRulesCode`. Request-wide errors still raise
  `BasalHttpException`. The typed constructors keep their local validation.
  To send an arbitrary question to the server use a native `JsonObject`.
- After `await`, check `Skipped`, `Error` or `ResultOrNull` on named fields.
  Reading `Result` or a result-specific property like `Score` on a skipped or
  failed field throws `InvalidOperationException`. Successful siblings remain
  available. `Usage.Skipped` and `Usage.Errors` list IDs when reported.
- On a native `DecisionResponse`, `Answers[id]` is null for a skipped question.
  An error has `Error`, `Code` and possibly `DecisionRulesCode`, with no `Type`.
  The typed dictionary maps the same IDs to null, `QuestionError` or a result record.
  To parse one native result with a question definition, use `definition.Parse(response, id)`.
  Use `definition.Read(response, id)` only when a successful answer is required.
- `Trace: true` requests a map at `response.Trace` for all IDs. Named fields and
  typed result records also expose `Trace`. Use the map or the named field for
  the `Action` and `Reason` of a skipped question.
  When the server samples an automated answer for human review, `Review` is true.

## Answer sets and decision rules

For choice use `new ChoiceOptions(Coverage: 0.9, MaxError: 0.05)`. For noul or score
use `EvidenceOptions` as shown above. Both numbers must be strictly between 0 and 1.
`Coverage` requests an `AnswerSet` of keys in descending probability order. When
the server lacks a threshold for that coverage it can return every key with a
`CoverageNote`. `MaxError` requests an `Abstain` flag. The result's `MaxError` is an
optional warning string when a certificate is unavailable. The original prediction
and probabilities remain accessible.

The experimental `DecisionRule` on noul and score accepts a fitted rule ID or
`builtin:argmax-v1`. Its `Decision` gives the selected key, index, probability,
method, rule provenance and certification. A rule can choose a different answer
from the most probable one. Check `Abstain` before using it automatically.
A server with automatic thinking requires `Think = "off"` for the built-in rule.
Decision rules do not accept media.

## Rank candidates

```csharp
var result = await client.DecideAsync("How long do I have to return a phone?", q => new
{
    Passages = q.Rank("Does {candidate} answer the question?", new[]
    {
        new RankCandidate("Returns within 14 days.", Key: "returns", Group: "Terms"),
        new RankCandidate("Delivery takes two days.", Key: "delivery", Group: "Terms")
    }, new RankOptions(Label: "Passage", Top: 2, Limit: 1))
});
Console.WriteLine(result.Answers.Passages.Top);
foreach (var entry in result.Answers.Passages.Ranking)
    Console.WriteLine($"{entry.Key} {entry.Score} {entry.Choice}");
```

Experimental `Rank` accepts a dictionary of keyed texts, a list of strings or
`RankCandidate` objects. Omitted keys default to zero-based indices as strings.
Instructions must include the literal `{candidate}`. The server screens candidates
in groups, then optionally makes a final choice. It sets the total candidate limit
across rank questions in a request. Large rankings may need a longer client timeout.

- `Label` and `ListTitle` name the candidates and their list. `Chunk` sets the
  screening group size (0 for automatic grouping, maximum 1000).
- `Top` is the shortlist size (0 disables choice, otherwise at least 2 within
  model limits). `ChoiceInstructions` controls the final prompt. `ChoiceContext`
  accepts `auto`, `screen` or `shortlist`. `Order` accepts `state_first` or
  `candidates_first`.
- `Prior` maps keys to nonnegative finite weights. An entry's `Score` includes its
  weight and may exceed one. Optional `Yes` gives the original screening probability
  and `Choice` gives the final choice probability for shortlisted candidates.
- `Limit` caps returned entries. `Candidates` counts all candidates and `Requests`
  counts the screening and final choice requests. In a raw `Answer` use
  `CandidateRanking` for rank questions and `Ranking` for tool rankings.
- Rank requests cannot include media. Rank questions do not support dependencies,
  evidence, coverage or certified abstention.

The example project includes a combined request with discovery, ranking, conditions
and traces. With a compatible server running, use `dotnet run --project examples/Decide -- rank`.

## Media files

```csharp
var photo = new MediaFile(await File.ReadAllBytesAsync("receipt.jpg"), "image/jpeg", "receipt.jpg");
var receipt = await client.DecideAsync("Inspect this document.", q => new
{
    Receipt = q.Noul("Is the document a receipt?")
}, new DecisionOptions(Files: [photo]));
```

With files, the SDK sends `multipart/form-data` to `POST /v1/basal`. The JSON part is
named `request`. Each subsequent `media` part uses the supplied `image/...` or
`audio/...` content type. The server processes inline `Media` before file parts
in their original order, up to eight items total. Keep the underlying memory unchanged
until the call finishes. For a raw `DecisionRequest` or `JsonObject` pass
`files: [photo]` to `DecideAsync`. Calls without files keep their JSON transport.
Batch input remains JSONL.

## Thinking and early exit

`new DecisionOptions(Model: model) { Think = "off", ThinkText = false }` sets
optional thinking controls. `Think` accepts `off`, `auto` or `force`. `EarlyExit`
is an open policy string. `DecisionRequest` exposes the same properties. Omitted
options preserve server defaults. To send an explicit `early_exit: null` use a raw
`JsonObject`. Explicit `off` also requires early-exit heads.

Usage can report `Lane`, `Truncated` and `ThinkQuestions`. Generated notes and
stop/EOS tokens can contribute to `OutputTokens`. Read native `think` and `meta`
objects through `response.Raw.Answers[id]?.Extra`, including nested keys.
Model discovery provides optional `Layout`, `CalibrationWarning`, `Think`,
`EarlyExit` and `EarlyExitDefault`. The thinking calibration identifier is
independent of the answer's calibration status.
