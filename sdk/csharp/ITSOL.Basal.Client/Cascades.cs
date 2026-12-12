using System.Text.Json;
using System.Text.Json.Serialization;

namespace ITSOL.Basal;

/// <summary>One alias listed separately from physical models by GET /v1/models.</summary>
public sealed class CascadeMetadata
{
    /// <summary>Exact alias to pass as the request model.</summary>
    [JsonPropertyName("name")] public string? Name { get; init; }
    /// <summary>HTTP paths accepting this alias.</summary>
    [JsonPropertyName("routes")] public IReadOnlyList<string>? Routes { get; init; }
    /// <summary>Whether the cascade was available at discovery time.</summary>
    [JsonPropertyName("available")] public bool? Available { get; init; }
    /// <summary>Digest identifying the models and policy.</summary>
    [JsonPropertyName("signature_sha256")] public string? SignatureSha256 { get; init; }
    /// <summary>Additional discovery fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Routing contract for a model with mode "cascade".</summary>
public sealed class RouterCapabilities
{
    /// <summary>Routing contract version, independent of the server version.</summary>
    [JsonPropertyName("version")] public int? Version { get; init; }
    /// <summary>Routing policy, "review" for v1.</summary>
    [JsonPropertyName("policy")] public string? Policy { get; init; }
    /// <summary>Number of configured model levels.</summary>
    [JsonPropertyName("levels")] public int? Levels { get; init; }
    /// <summary>Whether the cascade was available at discovery time.</summary>
    [JsonPropertyName("available")] public bool? Available { get; init; }
    /// <summary>Digest identifying the models and policy.</summary>
    [JsonPropertyName("signature_sha256")] public string? SignatureSha256 { get; init; }
    /// <summary>Server processing budget in milliseconds.</summary>
    [JsonPropertyName("deadline_ms")] public int? DeadlineMs { get; init; }
    /// <summary>Maximum number of questions per request.</summary>
    [JsonPropertyName("max_questions")] public int? MaxQuestions { get; init; }
    /// <summary>Additional router fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>One model invocation in the cascade trace.</summary>
public sealed class CascadeStep
{
    /// <summary>One-based level number.</summary>
    [JsonPropertyName("level")] public int? Level { get; init; }
    /// <summary>Physical model name.</summary>
    [JsonPropertyName("model")] public string? Model { get; init; }
    /// <summary>Number of questions reaching this level.</summary>
    [JsonPropertyName("questions")] public int? Questions { get; init; }
    /// <summary>Server scheduling lane.</summary>
    [JsonPropertyName("lane")] public string? Lane { get; init; }
    /// <summary>Queue time in milliseconds, when measured.</summary>
    [JsonPropertyName("queue_ms")] public double? QueueMs { get; init; }
    /// <summary>Computation time in milliseconds, when measured.</summary>
    [JsonPropertyName("compute_ms")] public double? ComputeMs { get; init; }
    /// <summary>Additional trace fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Routing details. The Python 3.0.5 router returns only Below and Escalated.</summary>
public sealed class CascadeSummary
{
    /// <summary>Routing contract version.</summary>
    [JsonPropertyName("version"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? Version { get; init; }
    /// <summary>Routing policy, "review" for v1.</summary>
    [JsonPropertyName("policy"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Policy { get; init; }
    /// <summary>Digest to compare with discovery and the expected deployment.</summary>
    [JsonPropertyName("signature_sha256"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? SignatureSha256 { get; init; }
    /// <summary>Array of escalation thresholds in v1. Older Python routers can return a scalar.</summary>
    [JsonPropertyName("below"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement Below { get; init; }
    /// <summary>Final threshold for human review.</summary>
    [JsonPropertyName("review_below"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? ReviewBelow { get; init; }
    /// <summary>Questions answered after the first level.</summary>
    [JsonPropertyName("escalated")] public IReadOnlyList<string>? Escalated { get; init; }
    /// <summary>Questions whose answers are proposals for human review only.</summary>
    [JsonPropertyName("human"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public IReadOnlyList<string>? Human { get; init; }
    /// <summary>Per-level trace entries when requested.</summary>
    [JsonPropertyName("steps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public IReadOnlyList<CascadeStep>? Steps { get; init; }
    /// <summary>Additional routing fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }

    // The upstream router emits a scalar for a single threshold. Reject
    // incomplete native envelopes even if their version or policy is missing.
    internal bool IsUpstream =>
        Version is null && Policy is null && SignatureSha256 is null && ReviewBelow is null &&
        Human is null && Steps is null && Extra is not { Count: > 0 } &&
        Escalated is not null && Escalated.All(id => id is not null) &&
        (Below.ValueKind == JsonValueKind.Array
            ? Below.GetArrayLength() >= 2 && Below.EnumerateArray().All(IsThreshold)
            : IsThreshold(Below));

    private static bool IsThreshold(JsonElement value) =>
        value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var threshold) && threshold is > 0 and <= 1;
}
