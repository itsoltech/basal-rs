using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace ITSOL.Basal;

/// <summary>A rank candidate. An omitted key defaults to its zero-based index as a string.</summary>
public sealed record RankCandidate(
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("key"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Key = null,
    [property: JsonPropertyName("group"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Group = null);

/// <summary>Experimental rank options. Top controls the final choice, Limit bounds the returned ranking.</summary>
public sealed record RankOptions(
    [property: JsonPropertyName("label")] string? Label = null,
    [property: JsonPropertyName("list_title")] string? ListTitle = null,
    [property: JsonPropertyName("chunk")] int? Chunk = null,
    [property: JsonPropertyName("top")] int? Top = null,
    [property: JsonPropertyName("choice_instructions")] string? ChoiceInstructions = null,
    [property: JsonPropertyName("choice_context")] string? ChoiceContext = null,
    [property: JsonPropertyName("order")] string? Order = null,
    [property: JsonPropertyName("prior")] IReadOnlyDictionary<string, double>? Prior = null,
    [property: JsonPropertyName("limit")] int? Limit = null);

/// <summary>One ranked candidate. Score includes its prior weight and may exceed one.</summary>
public sealed record RankEntry(
    [property: JsonPropertyName("key"), JsonRequired] string Key,
    [property: JsonPropertyName("score"), JsonRequired] double Score,
    [property: JsonPropertyName("choice")] double? Choice = null,
    [property: JsonPropertyName("yes")] double? Yes = null);

/// <summary>Checked rank result, including the total number of candidates before the result limit.</summary>
public sealed record RankResult(IReadOnlyList<RankEntry> Ranking, string Top, int Candidates, int Requests) : AnswerResult
{
    /// <summary>Experimental marker as reported by the server.</summary>
    public bool? Experimental { get; init; }
}

/// <summary>Rank candidates by screening each one and optionally choosing among the best (experimental).</summary>
public sealed class RankQuestion : QuestionSpec<RankResult>
{
    private readonly HashSet<string> candidateKeys = new(StringComparer.Ordinal);
    private readonly int rankingSize;

    /// <summary>Rank keyed texts. Include the literal {candidate} in the screening instructions.</summary>
    public RankQuestion(string instructions, IReadOnlyDictionary<string, string> candidates, RankOptions? options = null)
        : this(instructions, JsonSerializer.SerializeToNode(candidates), options ?? new()) { }

    /// <summary>Rank texts keyed by their zero-based indices.</summary>
    public RankQuestion(string instructions, IReadOnlyList<string> candidates, RankOptions? options = null)
        : this(instructions, JsonSerializer.SerializeToNode(candidates), options ?? new()) { }

    /// <summary>Rank candidates with optional keys and groups.</summary>
    public RankQuestion(string instructions, IReadOnlyList<RankCandidate> candidates, RankOptions? options = null)
        : this(instructions, JsonSerializer.SerializeToNode(candidates), options ?? new()) { }

    private RankQuestion(string instructions, JsonNode? candidates, RankOptions options)
        : base("rank", instructions, Build(candidates, options))
    {
        if (!instructions.Contains("{candidate}", StringComparison.Ordinal))
            throw new ArgumentException("Rank instructions must include {candidate}", nameof(instructions));
        if (candidates is JsonObject map)
        {
            foreach (var (key, text) in map)
            {
                ArgumentNullException.ThrowIfNull(text);
                candidateKeys.Add(key);
            }
        }
        else if (candidates is JsonArray list)
        {
            for (var i = 0; i < list.Count; i++)
            {
                var item = list[i] ?? throw new ArgumentException("Null candidate", nameof(candidates));
                var key = i.ToString(CultureInfo.InvariantCulture);
                if (item is JsonObject entry)
                {
                    if (entry["text"] is null) throw new ArgumentException("Missing candidate text", nameof(candidates));
                    key = entry["key"]?.GetValue<string>() ?? key;
                }
                if (!candidateKeys.Add(key))
                    throw new ArgumentException("Duplicate candidate key", nameof(candidates));
            }
        }
        if (candidateKeys.Count == 0) throw new ArgumentException("Rank requires candidates", nameof(candidates));
        rankingSize = Math.Min(candidateKeys.Count, options.Limit ?? int.MaxValue);
        if (options.Prior is { } prior && prior.Keys.Any(key => !candidateKeys.Contains(key)))
            throw new ArgumentException("Unknown candidate in Prior", nameof(options));
    }

    private static JsonObject Build(JsonNode? candidates, RankOptions options)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        if (options.Chunk is < 0 or > 1000 || options.Top is < 0 or 1 or > 255 || options.Limit is < 1)
            throw new ArgumentException("Invalid rank chunk, shortlist size or limit", nameof(options));
        if (options.ChoiceContext is not (null or "auto" or "screen" or "shortlist"))
            throw new ArgumentException("Invalid rank choice context", nameof(options));
        if (options.Order is not (null or "state_first" or "candidates_first"))
            throw new ArgumentException("Invalid rank order", nameof(options));
        if (options.Label is string label) Questions.Text(label, "label");
        if (options.ListTitle is string title) Questions.Text(title, "list_title");
        if (options.ChoiceInstructions is string choice) Questions.Text(choice, "choice_instructions");
        if (options.Prior is { } prior && prior.Values.Any(weight => !double.IsFinite(weight) || weight < 0))
            throw new ArgumentException("Prior weights must be finite and nonnegative", nameof(options));
        var fields = JsonSerializer.SerializeToNode(options, BasalClient.JsonOptions)!.AsObject();
        fields["candidates"] = candidates;
        return fields;
    }

    /// <inheritdoc/>
    public override RankResult Read(DecisionResponse response, string id)
    {
        var answer = Find(response, id, "rank");
        if (answer.CandidateRanking is not { } ranking || ranking.Count != rankingSize || answer.Top is null ||
            ranking[0]?.Key != answer.Top || answer.Candidates != candidateKeys.Count || answer.Requests is not > 0)
            throw new BasalException("Invalid rank answer");
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in ranking)
        {
            if (entry is null || !candidateKeys.Contains(entry.Key) || !seen.Add(entry.Key) ||
                !double.IsFinite(entry.Score) || entry.Score < 0 ||
                entry.Choice is not (null or >= 0 and <= 1) ||
                entry.Yes is not (null or >= 0 and <= 1))
                throw new BasalException("Invalid ranking entry");
        }
        return new(ranking, answer.Top, candidateKeys.Count, answer.Requests.Value)
        { Experimental = answer.Experimental, Review = answer.Review, Extra = answer.Extra ?? [] };
    }
}

/// <summary>A named, checked candidate ranking.</summary>
public sealed class RankField : AnswerField<RankResult>
{
    internal RankField(AnswerBinding binding) : base(binding) { }
    internal override RankField Copy(AnswerBinding binding) => new(binding);
    /// <summary>Ranked candidates, best first.</summary>
    public IReadOnlyList<RankEntry> Ranking => Result.Ranking;
    /// <summary>Key of the best candidate.</summary>
    public string Top => Result.Top;
    /// <summary>Total number of candidates before the result limit.</summary>
    public int Candidates => Result.Candidates;
    /// <summary>Number of screening and choice requests.</summary>
    public int Requests => Result.Requests;
    /// <summary>Experimental feature marker.</summary>
    public bool? Experimental => Result.Experimental;
}

public static partial class Questions
{
    /// <summary>Rank keyed texts.</summary>
    public static RankQuestion Rank(string instructions, IReadOnlyDictionary<string, string> candidates, RankOptions? options = null)
        => new(instructions, candidates, options);
    /// <summary>Rank texts by index.</summary>
    public static RankQuestion Rank(string instructions, IReadOnlyList<string> candidates, RankOptions? options = null)
        => new(instructions, candidates, options);
    /// <summary>Rank candidates with optional keys and groups.</summary>
    public static RankQuestion Rank(string instructions, IReadOnlyList<RankCandidate> candidates, RankOptions? options = null)
        => new(instructions, candidates, options);
}

public sealed partial class QuestionBuilder
{
    /// <summary>Rank keyed texts.</summary>
    public RankField Rank(string instructions, IReadOnlyDictionary<string, string> candidates, RankOptions? options = null)
        => Rank(new RankQuestion(instructions, candidates, options));
    /// <summary>Rank texts by index.</summary>
    public RankField Rank(string instructions, IReadOnlyList<string> candidates, RankOptions? options = null)
        => Rank(new RankQuestion(instructions, candidates, options));
    /// <summary>Rank candidates with optional keys and groups.</summary>
    public RankField Rank(string instructions, IReadOnlyList<RankCandidate> candidates, RankOptions? options = null)
        => Rank(new RankQuestion(instructions, candidates, options));
    /// <summary>Reuse a rank definition in a named answer field.</summary>
    public RankField Rank(RankQuestion question) => new(Register(question));
    /// <summary>Bind a rank definition to an explicit ID.</summary>
    public RankField Add(string id, RankQuestion question) => new(RegisterExplicit(id, question));
}
