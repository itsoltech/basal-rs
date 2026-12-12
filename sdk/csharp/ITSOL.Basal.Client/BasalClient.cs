using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Diagnostics.CodeAnalysis;

namespace ITSOL.Basal;

/// <summary>Base SDK exception. Original causes are retained in InnerException.</summary>
public class BasalException(string message, Exception? innerException = null) : Exception(message, innerException);

/// <summary>Non-2xx HTTP response. The body is intentionally absent from Message.</summary>
public sealed class BasalHttpException(int statusCode, JsonNode? body, string? retryAfter)
    : BasalException(statusCode switch
    {
        401 => "Basal HTTP 401: missing or invalid API key; pass apiKey when the server has auth.enabled",
        403 => "Basal HTTP 403: the API key has no scope for this route",
        _ => $"Basal HTTP {statusCode}",
    })
{
    /// <summary>HTTP status code, including native validation 422 and overload 503 (OVERLOADED).</summary>
    public int StatusCode { get; } = statusCode;
    /// <summary>JSON error body, or a JSON string holding a non-JSON response.</summary>
    public JsonNode? Body { get; } = body;
    /// <summary>Unmodified Retry-After header; no automatic retry.</summary>
    public string? RetryAfter { get; } = retryAfter;
}

/// <summary>Reusable asynchronous client for /v1/basal and the Batch/Files API. No automatic retries.</summary>
public sealed partial class BasalClient : IDisposable
{
    private const string SynchronousFactoryRequired = "The answer factory must be synchronous. Await asynchronous work before calling DecideAsync.";
    internal static readonly JsonSerializerOptions JsonOptions = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
    private readonly HttpClient http;
    private readonly bool ownsHttp;
    private readonly Uri baseUrl;
    private readonly string? apiKey;
    private readonly TimeSpan timeout;
    private readonly int maxResponseBytes;

    /// <summary>Create a pooled client. baseUrl is the server root, optionally with a proxy prefix, without /v1.
    /// apiKey, when set, is sent as <c>Authorization: Bearer</c> on every request.</summary>
    public BasalClient(string baseUrl = "http://127.0.0.1:8000", TimeSpan? timeout = null,
        int maxResponseBytes = 8 * 1024 * 1024, string? apiKey = null)
    {
        (this.baseUrl, this.apiKey, this.timeout) = Validate(baseUrl, apiKey, timeout);
        this.maxResponseBytes = ValidateLimit(maxResponseBytes);
        http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false }) { Timeout = Timeout.InfiniteTimeSpan };
        ownsHttp = true;
        (Files, Batches) = (new BasalFiles(this), new BasalBatches(this));
    }

    /// <summary>Use an externally owned HttpClient, including IHttpClientFactory clients.
    /// Configure its handler with AllowAutoRedirect=false. Its own Timeout also applies.
    /// apiKey is added to each request, not to the shared HttpClient's default headers.</summary>
    public BasalClient(HttpClient httpClient, string baseUrl, TimeSpan? timeout = null,
        int maxResponseBytes = 8 * 1024 * 1024, string? apiKey = null)
    {
        ArgumentNullException.ThrowIfNull(httpClient);
        (this.baseUrl, this.apiKey, this.timeout) = Validate(baseUrl, apiKey, timeout);
        this.maxResponseBytes = ValidateLimit(maxResponseBytes);
        http = httpClient;
        (Files, Batches) = (new BasalFiles(this), new BasalBatches(this));
    }

    private static (Uri Url, string? Key, TimeSpan Timeout) Validate(string baseUrl, string? apiKey, TimeSpan? timeout)
    {
        if (!Uri.TryCreate(baseUrl, UriKind.Absolute, out var uri) || (uri.Scheme != "http" && uri.Scheme != "https")
            || string.IsNullOrEmpty(uri.Host) || !string.IsNullOrEmpty(uri.UserInfo)
            || !string.IsNullOrEmpty(uri.Query) || !string.IsNullOrEmpty(uri.Fragment))
            throw new ArgumentException("Expected an HTTP(S) server URL without credentials, query or fragment", nameof(baseUrl));
        if (uri.Scheme != "https" && !uri.IsLoopback)
            throw new ArgumentException("baseUrl requires HTTPS or loopback HTTP (e.g. an SSH tunnel)", nameof(baseUrl));
        if (apiKey is not null && (apiKey.Length == 0 || apiKey.Contains('\r') || apiKey.Contains('\n')))
            throw new ArgumentException("Expected a nonempty, single-line token", nameof(apiKey));
        var duration = timeout ?? TimeSpan.FromSeconds(120);
        if (duration <= TimeSpan.Zero || duration.TotalMilliseconds > uint.MaxValue - 1)
            throw new ArgumentOutOfRangeException(nameof(timeout), "Timeout must be positive and at most 4294967294 ms");
        return (new Uri(uri.AbsoluteUri.TrimEnd('/') + "/"), apiKey, duration);
    }

    private static int ValidateLimit(int limit)
        => limit > 0 ? limit : throw new ArgumentOutOfRangeException(nameof(limit), "Response byte limit must be positive");

    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, CancellationToken cancellationToken,
        IReadOnlyList<MediaFile>? files = null)
    {
        var request = new HttpRequestMessage(method, new Uri(baseUrl, path));
        try
        {
            var json = body is null ? null : new StringContent(JsonSerializer.Serialize(body, JsonOptions), Encoding.UTF8, "application/json");
            if (json is not null && files is { Count: > 0 })
            {
                var form = new MultipartFormDataContent();
                request.Content = form;
                form.Add(json, "request");
                foreach (var file in files) AddMediaPart(form, file);
            }
            else request.Content = json;
        }
        catch
        {
            request.Dispose();
            throw;
        }
        return await SendJsonAsync<T>(request, cancellationToken).ConfigureAwait(false);
    }

    private static void AddMediaPart(MultipartFormDataContent form, MediaFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        if (!MediaTypeHeaderValue.TryParse(file.ContentType, out var type) || type.MediaType is not string mime ||
            !(mime.StartsWith("image/", StringComparison.OrdinalIgnoreCase) || mime.StartsWith("audio/", StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Expected image/... or audio/... for each media part", nameof(file));
        var name = Filename(file.Filename);
        var part = new ReadOnlyMemoryContent(file.Content);
        part.Headers.ContentType = type;
        form.Add(part, "media", name);
    }

    /// <summary>Send a request (disposing it) and deserialize its JSON answer, read within maxResponseBytes.</summary>
    private async Task<T> SendJsonAsync<T>(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        string raw;
        using (request)
        using (var buffer = new MemoryStream())
        {
            await ExchangeAsync(request, buffer, maxResponseBytes, cancellationToken, "application/json").ConfigureAwait(false);
            raw = Decode(buffer);
        }
        try { return JsonSerializer.Deserialize<T>(raw, JsonOptions) ?? throw new BasalException("Basal returned null JSON"); }
        catch (JsonException error) { throw new BasalException("Invalid Basal JSON response", error); }
    }

    /// <summary>Send a request and copy a 2xx body into sink, at most successLimit bytes. Non-2xx bodies are
    /// read within maxResponseBytes and raised as BasalHttpException. Returns the number of bytes copied.</summary>
    private async Task<long> ExchangeAsync(HttpRequestMessage request, Stream sink, long successLimit,
        CancellationToken cancellationToken, params string[] accept)
    {
        foreach (var type in accept) request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue(type));
        request.Headers.AcceptEncoding.Clear();
        request.Headers.AcceptEncoding.Add(new StringWithQualityHeaderValue("identity"));
        if (apiKey is not null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(timeout);
        HttpResponseMessage response;
        try
        {
            response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, deadline.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { throw; }
        catch (OperationCanceledException error) { throw new BasalException("Basal HTTP request timed out", error); }
        catch (HttpRequestException error) { throw new BasalException("Basal HTTP transport failed", error); }
        catch (IOException error) { throw new BasalException("Basal HTTP transport failed", error); }
        using (response)
        {
            var success = response.IsSuccessStatusCode;
            using var errorBuffer = success ? null : new MemoryStream();
            long copied;
            try
            {
                if (response.Content.Headers.ContentEncoding.Any(value =>
                    !string.Equals(value, "identity", StringComparison.OrdinalIgnoreCase)))
                    throw new BasalException("Basal requires an uncompressed response");
                if (response.RequestMessage?.RequestUri is Uri effectiveUri && effectiveUri != request.RequestUri)
                    throw new BasalException("Basal HTTP transport followed a redirect");
                if (success && response.Content.Headers.ContentLength > successLimit)
                    throw new BasalException("Basal response exceeded the configured byte limit");
                using var stream = await response.Content.ReadAsStreamAsync(deadline.Token).ConfigureAwait(false);
                copied = await CopyBoundedAsync(stream, errorBuffer ?? sink, success ? successLimit : maxResponseBytes,
                    deadline.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { throw; }
            catch (OperationCanceledException error) { throw new BasalException("Basal HTTP request timed out", error); }
            catch (HttpRequestException error) { throw new BasalException("Basal HTTP transport failed", error); }
            catch (IOException error) { throw new BasalException("Basal HTTP response read failed", error); }
            if (errorBuffer is not null)
            {
                var raw = Decode(errorBuffer);
                JsonNode? errorBody;
                try { errorBody = JsonNode.Parse(raw); }
                catch (JsonException) { errorBody = JsonValue.Create(raw); }
                var retryAfter = response.Headers.TryGetValues("Retry-After", out var values) ? string.Join(", ", values) : null;
                throw new BasalHttpException((int)response.StatusCode, errorBody, retryAfter);
            }
            return copied;
        }
    }

    private static async Task<long> CopyBoundedAsync(Stream source, Stream sink, long limit, CancellationToken cancellationToken)
    {
        var chunk = new byte[8192];
        long total = 0;
        for (; ; )
        {
            var count = await source.ReadAsync(chunk, cancellationToken).ConfigureAwait(false);
            if (count == 0) return total;
            if (count > limit - total)
                throw new BasalException("Basal response exceeded the configured byte limit");
            try { await sink.WriteAsync(chunk.AsMemory(0, count), cancellationToken).ConfigureAwait(false); }
            catch (IOException error) { throw new BasalException("Writing the response body failed", error); }
            total += count;
        }
    }

    private static string Decode(MemoryStream buffer)
    {
        try { return new UTF8Encoding(false, true).GetString(buffer.GetBuffer(), 0, checked((int)buffer.Length)); }
        catch (DecoderFallbackException error) { throw new BasalException("Invalid Basal response encoding", error); }
    }

    /// <summary>Decide from a non-null JSON state and typed question map.</summary>
    public async Task<TypedDecisionResponse> DecideAsync(JsonNode state, IReadOnlyDictionary<string, QuestionSpec> questions,
        DecisionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(state); ArgumentNullException.ThrowIfNull(questions);
        if (questions.Count == 0) throw new ArgumentException("Questions must not be empty", nameof(questions));
        if (options?.Model is string model) Questions.Text(model, "model");
        var snapshot = questions.ToArray();
        var wireQuestions = new JsonObject();
        foreach (var (id, question) in snapshot) { Questions.Text(id, "question ID"); ArgumentNullException.ThrowIfNull(question); wireQuestions[id] = question.ToJson(); }
        var request = new JsonObject { ["state"] = state.DeepClone(), ["questions"] = wireQuestions };
        if (options?.Model is string name) request["model"] = name;
        if (options?.Errors is string errors)
        {
            if (errors is not ("request" or "per_question")) throw new ArgumentException("Invalid errors policy");
            request["errors"] = errors;
        }
        if (options?.Trace is bool trace) request["trace"] = trace;
        if (options?.Think is string think)
        {
            if (think is not ("off" or "auto" or "force")) throw new ArgumentException("Invalid think");
            request["think"] = think;
        }
        if (options?.ThinkText is bool thinkText) request["think_text"] = thinkText;
        if (options?.EarlyExit is string earlyExit) request["early_exit"] = earlyExit;
        if (options?.Lang is string lang) { if (lang is not ("pl" or "en")) throw new ArgumentException("Invalid lang"); request["lang"] = lang; }
        if (options?.Detail is string detail) { if (detail is not ("default" or "high")) throw new ArgumentException("Invalid detail"); request["detail"] = detail; }
        if ((options?.Files?.Count ?? 0) > 8 - (options?.Media?.Count ?? 0))
            throw new ArgumentException("Media and Files support at most 8 inputs in total");
        if (options?.Media is { } media)
        {
            if (media.Count == 0) throw new ArgumentException("Media requires 1 to 8 inputs");
            foreach (var item in media)
            {
                ArgumentNullException.ThrowIfNull(item);
                if (item.Type is not ("image" or "audio")) throw new ArgumentException("Invalid media type");
                Questions.Text(item.Data, "media data");
            }
            request["media"] = JsonSerializer.SerializeToNode(media);
        }
        // An older server may ignore the requested alias. Preserve physical
        // models with the same prefix only when explicitly listed as such.
        var target = options?.Model;
        var checkTarget = target?.StartsWith("cascade-", StringComparison.Ordinal) == true;
        if (checkTarget)
        {
            var inventory = await ModelsAsync(cancellationToken).ConfigureAwait(false);
            if (inventory.Models?.Any(entry => entry?.Name == target) != true ||
                inventory.Cascades?.Any(entry => entry?.Name == target) == true)
                throw new BasalException("Typed questions require a physical model. Use DecideAsync(DecisionRequest) for cascades");
        }
        var response = await DecideAsync(request, cancellationToken, options?.Files).ConfigureAwait(false);
        if (checkTarget && response.Model != target)
            throw new BasalException("Basal did not return the requested physical model");
        return new TypedDecisionResponse(response, snapshot);
    }

    /// <summary>Build named answer fields using an anonymous object or a class. The factory runs once,
    /// before I/O. Read the fields after awaiting the response; they become available only after all
    /// answers pass validation. The builder is closed when the factory returns.</summary>
    public async Task<TypedDecisionResponse<TAnswers>> DecideAsync<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicFields)] TAnswers>(JsonNode state,
        Func<QuestionBuilder, TAnswers> createAnswers, DecisionOptions? options = null,
        CancellationToken cancellationToken = default) where TAnswers : notnull
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(createAnswers);
        var builder = new QuestionBuilder();
        TAnswers answers;
        try { answers = createAnswers(builder); }
        finally { builder.Close(); }
        if (answers is null) throw new ArgumentException("The answer factory must return an object", nameof(createAnswers));
        builder.BindShape(answers);
        if (builder.Questions.Count == 0) throw new ArgumentException("The answer factory must add at least one question", nameof(createAnswers));
        var response = await DecideAsync(state, builder.Questions, options, cancellationToken).ConfigureAwait(false);
        builder.Complete(response);
        return new TypedDecisionResponse<TAnswers>(response, answers);
    }

    /// <summary>Asynchronous answer factories are unsupported. Prepare asynchronous inputs before calling DecideAsync.</summary>
    [Obsolete(SynchronousFactoryRequired, error: true)]
    public Task<TypedDecisionResponse<TAnswers>> DecideAsync<TAnswers>(JsonNode state,
        Func<QuestionBuilder, Task<TAnswers>> createAnswers, DecisionOptions? options = null,
        CancellationToken cancellationToken = default) where TAnswers : notnull
        => throw new ArgumentException(SynchronousFactoryRequired, nameof(createAnswers));

    /// <summary>Asynchronous answer factories are unsupported. Prepare asynchronous inputs before calling DecideAsync.</summary>
    [Obsolete(SynchronousFactoryRequired, error: true)]
    public Task<TypedDecisionResponse<TAnswers>> DecideAsync<TAnswers>(JsonNode state,
        Func<QuestionBuilder, ValueTask<TAnswers>> createAnswers, DecisionOptions? options = null,
        CancellationToken cancellationToken = default) where TAnswers : notnull
        => throw new ArgumentException(SynchronousFactoryRequired, nameof(createAnswers));

    /// <summary>Asynchronous answer factories are unsupported. The factory must return its answer shape synchronously.</summary>
    [Obsolete(SynchronousFactoryRequired, error: true)]
    public Task<TypedDecisionResponse> DecideAsync(JsonNode state,
        Func<QuestionBuilder, Task> createAnswers, DecisionOptions? options = null,
        CancellationToken cancellationToken = default)
        => throw new ArgumentException(SynchronousFactoryRequired, nameof(createAnswers));

    /// <summary>Asynchronous answer factories are unsupported. The factory must return its answer shape synchronously.</summary>
    [Obsolete(SynchronousFactoryRequired, error: true)]
    public Task<TypedDecisionResponse> DecideAsync(JsonNode state,
        Func<QuestionBuilder, ValueTask> createAnswers, DecisionOptions? options = null,
        CancellationToken cancellationToken = default)
        => throw new ArgumentException(SynchronousFactoryRequired, nameof(createAnswers));

    /// <summary>POST /v1/basal. Optional multipart files follow inline media in the request.</summary>
    public Task<DecisionResponse> DecideAsync(DecisionRequest request, CancellationToken cancellationToken = default,
        IReadOnlyList<MediaFile>? files = null)
    {
        ArgumentNullException.ThrowIfNull(request);
        return SendAsync<DecisionResponse>(HttpMethod.Post, "v1/basal", request, cancellationToken, files);
    }

    /// <summary>POST a native JSON object, including explicit null instruction values and future request fields.
    /// JsonObject preserves fields exactly; validation belongs to the server.</summary>
    public Task<DecisionResponse> DecideAsync(JsonObject request, CancellationToken cancellationToken = default,
        IReadOnlyList<MediaFile>? files = null)
    {
        ArgumentNullException.ThrowIfNull(request);
        return SendAsync<DecisionResponse>(HttpMethod.Post, "v1/basal", request, cancellationToken, files);
    }

    /// <summary>GET /v1/models.</summary>
    public Task<ModelsResponse> ModelsAsync(CancellationToken cancellationToken = default)
        => SendAsync<ModelsResponse>(HttpMethod.Get, "v1/models", null, cancellationToken);

    /// <summary>GET /v1/capabilities for the default model or an exact model name.</summary>
    public Task<CapabilitiesResponse> CapabilitiesAsync(string? model = null, CancellationToken cancellationToken = default)
    {
        if (model is not null) Questions.Text(model, nameof(model));
        var path = model is null ? "v1/capabilities" : "v1/capabilities?model=" + Uri.EscapeDataString(model);
        return SendAsync<CapabilitiesResponse>(HttpMethod.Get, path, null, cancellationToken);
    }

    /// <summary>Dispose the owned HTTP client. Externally supplied clients remain open.</summary>
    public void Dispose() { if (ownsHttp) http.Dispose(); }
}
