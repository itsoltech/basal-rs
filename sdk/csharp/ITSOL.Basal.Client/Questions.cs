using System.Text.Json.Nodes;
using System.Text.Json;

namespace ITSOL.Basal;

/// <summary>Display of named criteria keys.</summary>
public enum OptionKeys
{
    /// <summary>Include criterion names in prompts.</summary>
    Show,
    /// <summary>Hide criterion names.</summary>
    Hide
}
/// <summary>Typed decision options. Cancellation is a method argument.</summary>
public sealed record DecisionOptions(string? Model = null, string? Lang = null, IReadOnlyList<MediaInput>? Media = null,
    string? Detail = null, string? Errors = null, bool? Trace = null, IReadOnlyList<MediaFile>? Files = null)
{
    /// <summary>off, auto or force; omitted keeps the server's capability-dependent default.</summary>
    public string? Think { get; init; }
    /// <summary>Include generated notes when true; omitted keeps the server default.</summary>
    public bool? ThinkText { get; init; }
    /// <summary>Open policy string. Null inherits the backend default; explicit off requires heads.</summary>
    public string? EarlyExit { get; init; }
}

/// <summary>References to other questions by their wire IDs, checked by the server.</summary>
public abstract record QuestionOptions
{
    /// <summary>Ask only if each named question has one of the listed answer keys.</summary>
    public IReadOnlyDictionary<string, string[]>? AskIf { get; init; }
    /// <summary>Dependencies to check without inserting earlier answers into the prompt.</summary>
    public IReadOnlyList<string>? DependsOn { get; init; }
}
/// <summary>Choice display, evidence and calibration options.</summary>
public sealed record ChoiceOptions(bool Evidence = false, OptionKeys OptionKeys = OptionKeys.Show,
    double? Coverage = null, double? MaxError = null) : QuestionOptions;
/// <summary>Optional descriptions of the two noul outcomes. Omitted sides use the server's language defaults.</summary>
public sealed record NoulCriteria(string? True = null, string? False = null);
/// <summary>Evidence, calibration and decision options for noul and score.</summary>
public sealed record EvidenceOptions(bool Evidence = false, double? Coverage = null, double? MaxError = null,
    string? DecisionRule = null) : QuestionOptions
{
    /// <summary>Custom true and false descriptions for noul questions only.</summary>
    public NoulCriteria? NoulCriteria { get; init; }
}
/// <summary>Multi options deliberately do not include evidence.</summary>
public sealed record MultiOptions(double? Threshold = null, int? Min = null, int? Max = null,
    string Objective = "threshold", IReadOnlyList<string>? Exclusive = null, string? Fallback = null, double? FallbackThreshold = null) : QuestionOptions;
/// <summary>Tool routing; definitions are normalized by the server and never executed by the SDK.</summary>
public sealed record ToolOptions(IReadOnlyList<string>? Extra = null, int? Rank = null, bool Multi = false,
    double? MaxError = null, MultiOptions? Selection = null, int? DescriptionChars = null) : QuestionOptions;
/// <summary>Act options; omitted criteria use true/false outcomes.</summary>
public sealed record ActOptions(IReadOnlyDictionary<string, string>? Criteria = null, bool Evidence = false,
    string? DeferAction = null, double? MaxError = null) : QuestionOptions;

/// <summary>Common type for heterogeneous typed question maps. The wire snapshot is protected.</summary>
public abstract class QuestionSpec
{
    private readonly JsonObject wire;
    /// <summary>Snapshot a validated question.</summary>
    protected QuestionSpec(string type, string instructions, JsonObject fields, QuestionOptions? options = null)
    {
        Questions.Text(instructions, nameof(instructions));
        wire = (JsonObject)fields.DeepClone();
        wire["type"] = type;
        wire["instructions"] = instructions;
        if (options?.AskIf is { } conditions)
        {
            foreach (var (name, keys) in conditions)
            {
                Questions.Text(name, "ask_if ID");
                if (keys is not { Length: > 0 } || keys.Any(key => key is null))
                    throw new ArgumentException("AskIf requires at least one answer key per question");
            }
            wire["ask_if"] = JsonSerializer.SerializeToNode(conditions);
        }
        if (options?.DependsOn is { } dependencies)
        {
            foreach (var name in dependencies) Questions.Text(name, "depends_on ID");
            wire["depends_on"] = JsonSerializer.SerializeToNode(dependencies);
        }
    }
    private protected bool Conditional => wire.ContainsKey("ask_if");
    /// <summary>A detached native JSON copy.</summary>
    public JsonObject ToJson() => (JsonObject)wire.DeepClone();
    /// <summary>Parse a checked answer, an individual QuestionError or null for a skipped question.</summary>
    public abstract AnswerResult? Parse(DecisionResponse response, string id);
    /// <summary>Find an answer with the expected native type.</summary>
    protected Answer Find(DecisionResponse response, string id, string type)
    {
        if (response.Answers is null || !response.Answers.TryGetValue(id, out var answer) || answer is null || answer.Type != type)
            throw new BasalException("Basal returned a missing or mismatched answer");
        // Direct Read and Parse calls have no trusted alias or policy digest.
        if (response.Cascade is { IsUpstream: false } || response.Usage?.CascadeCalls is not null ||
            answer.Automated is not null || answer.RoutingReason is not null ||
            response.Trace?.GetValueOrDefault(id)?.RoutingThreshold is not null ||
            (answer.Abstain is not null && !wire.ContainsKey("max_error") &&
                response.Model?.StartsWith("cascade-", StringComparison.Ordinal) == true))
            throw new BasalException("Check the raw cascade response before using an answer");
        if (type != "rank" && (answer.Probabilities is not { Count: > 0 } ||
            answer.Probabilities.Values.Any(v => !double.IsFinite(v) || v < 0 || v > 1)))
            throw new BasalException("Basal returned invalid probabilities");
        if (type is "act" or "tool" && answer.RawRefused.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null or JsonValueKind.String))
            throw new BasalException("Expected a text key for the refused action");
        if (answer.Evidence is not null && answer.Evidence.Any(span => span is null || span.Text is null || span.Start < 0 || span.End < 0 || !double.IsFinite(span.Probability) || span.Probability < 0 || span.Probability > 1))
            throw new BasalException("Invalid evidence span");
        return answer;
    }
    /// <summary>Required finite numeric result.</summary>
    protected static double Number(double? value) => value is double number && double.IsFinite(number)
        ? number : throw new BasalException("Basal returned a missing or invalid numeric answer field");
}
/// <summary>Typed access to the result of a question.</summary>
public abstract class QuestionSpec<TAnswer> : QuestionSpec where TAnswer : AnswerResult
{
    /// <summary>Initialize a validated question.</summary>
    protected QuestionSpec(string type, string instructions, JsonObject fields, QuestionOptions? options = null)
        : base(type, instructions, fields, options) { }
    /// <summary>Read a successful result. Use Parse to also handle skipped questions and individual errors.</summary>
    public abstract TAnswer Read(DecisionResponse response, string id);
    /// <inheritdoc/>
    public sealed override AnswerResult? Parse(DecisionResponse response, string id)
    {
        if (response.Answers is null || !response.Answers.TryGetValue(id, out var answer))
            throw new BasalException("Basal returned a missing answer");
        AnswerResult? result = answer switch
        {
            null when Conditional || response.Usage?.Skipped?.Contains(id) == true => null,
            { Type: null, Error: string error, Code: string code } =>
                new QuestionError(error, code, answer.DecisionRulesCode) { Extra = answer.Extra ?? [] },
            _ => Read(response, id)
        };
        return result is not null && response.Trace?.TryGetValue(id, out var trace) == true
            ? result with { Trace = trace } : result;
    }
}
/// <summary>Typed result metadata. Missing evidence/extensions use empty collections.</summary>
public abstract record AnswerResult
{
    /// <summary>Trace attached by Parse or DecideAsync when the server provided one.</summary>
    public QuestionTrace? Trace { get; init; }
    /// <summary>Whether this answer was sampled for human review.</summary>
    public bool? Review { get; init; }
    /// <summary>Supporting spans, empty when evidence was not returned.</summary>
    public IReadOnlyList<EvidenceSpan> Evidence { get; init; } = Array.Empty<EvidenceSpan>();
    /// <summary>Additional native fields.</summary>
    public IReadOnlyDictionary<string, JsonElement> Extra { get; init; } = new Dictionary<string, JsonElement>();
}
/// <summary>One question failed under the per_question error policy.</summary>
public sealed record QuestionError(string Error, string Code, string? DecisionRulesCode = null) : AnswerResult;

/// <summary>Optional answer sets and certified abstention for choice, noul and score.</summary>
public abstract record CalibratedResult : AnswerResult
{
    /// <summary>Requested answer-set coverage.</summary>
    public double? Coverage { get; init; }
    /// <summary>Covered answer keys, most probable first.</summary>
    public IReadOnlyList<string>? AnswerSet { get; init; }
    /// <summary>Explanation of a coverage fallback.</summary>
    public string? CoverageNote { get; init; }
    /// <summary>True when the server advises abstention.</summary>
    public bool? Abstain { get; init; }
    /// <summary>Warning about an unavailable certificate.</summary>
    public string? MaxError { get; init; }
}
/// <summary>A checked choice result.</summary>
public sealed record ChoiceResult(string Choice, double Confidence, IReadOnlyDictionary<string, double> Probabilities) : CalibratedResult;
/// <summary>A checked noul result.</summary>
public sealed record NoulResult(double Noul, double Confidence, IReadOnlyDictionary<string, double> Probabilities) : CalibratedResult
{
    /// <summary>Additional rule decision, when requested.</summary>
    public RuleDecision? Decision { get; init; }
}
/// <summary>A checked score result.</summary>
public sealed record ScoreResult(double Score, double Confidence, IReadOnlyDictionary<string, string> Legend, IReadOnlyDictionary<string, double> Probabilities) : CalibratedResult
{
    /// <summary>Additional rule decision, when requested.</summary>
    public RuleDecision? Decision { get; init; }
}
/// <summary>A checked multi result.</summary>
public sealed record MultiResult(IReadOnlyList<string> Selected, double? Threshold, double SetConfidence, IReadOnlyDictionary<string, double> Probabilities) : AnswerResult
{
    /// <summary>Selection objective, threshold when omitted by older servers.</summary>
    public string Objective { get; init; } = "threshold";
    /// <summary>Expected objective score.</summary>
    public double? ExpectedScore { get; init; }
    /// <summary>Constraint diagnostics.</summary>
    public JsonElement? ConstraintsApplied { get; init; }
}
/// <summary>Checked tool routing, without executing the selected tool.</summary>
public sealed record ToolResult(bool Call, IReadOnlyDictionary<string, double> Probabilities) : AnswerResult
{
    /// <summary>Single selected tool, null for multi or deferral.</summary>
    public string? Tool { get; init; }
    /// <summary>Single-tool confidence.</summary>
    public double? Confidence { get; init; }
    /// <summary>Whether this is a multi selection.</summary>
    public bool Multi { get; init; }
    /// <summary>Selected tool keys.</summary>
    public IReadOnlyList<string> Tools { get; init; } = [];
    /// <summary>Ranked candidates.</summary>
    public IReadOnlyList<ToolRanking> Ranking { get; init; } = [];
    /// <summary>Multi-tool selection score and constraints.</summary>
    public MultiResult? Selection { get; init; }
    /// <summary>Whether the automatic decision was deferred.</summary>
    public bool? Deferred { get; init; }
    /// <summary>Refused tool.</summary>
    public string? Refused { get; init; }
    /// <summary>Certification warning.</summary>
    public string? MaxError { get; init; }
}
/// <summary>A checked act result.</summary>
public sealed record ActResult(string Action, string Outcome, double Confidence, string Calibration, IReadOnlyDictionary<string, double> ExpectedCosts, IReadOnlyDictionary<string, double> Probabilities) : AnswerResult
{
    /// <summary>Native refusal explanation, absent when none was returned.</summary>
    public string? Refused { get; init; }
    /// <summary>Native certified error target warning, absent when none was returned.</summary>
    public string? MaxError { get; init; }
    /// <summary>Whether the automatic action was deferred.</summary>
    public bool? Deferred { get; init; }
}

/// <summary>Choose one named option.</summary>
public sealed class ChoiceQuestion : QuestionSpec<ChoiceResult>
{
    /// <summary>Create a choice with 2–255 named criteria.</summary>
    public ChoiceQuestion(string instructions, IReadOnlyDictionary<string, string> criteria, ChoiceOptions? options = null)
        : base("choice", instructions, Build(criteria, options ?? new()), options) { }
    private static JsonObject Build(IReadOnlyDictionary<string, string> criteria, ChoiceOptions options)
    {
        if (!Enum.IsDefined(options.OptionKeys)) throw new ArgumentException("Invalid option keys");
        var fields = Questions.PlainOptions(options.Evidence, options.Coverage, options.MaxError);
        fields["criteria"] = Questions.Criteria(criteria, 2, 255);
        if (options.OptionKeys == OptionKeys.Hide) fields["option_keys"] = "hide";
        return fields;
    }
    /// <inheritdoc/>
    public override ChoiceResult Read(DecisionResponse response, string id)
    {
        var answer = Find(response, id, "choice");
        if (answer.Choice is not string choice || !ToJson()["criteria"]!.AsObject().ContainsKey(choice))
            throw new BasalException("Basal returned an unknown choice");
        return Questions.WithLimits(new ChoiceResult(choice, Number(answer.Confidence), answer.Probabilities), answer);
    }
}
/// <summary>Read a yes/no probability.</summary>
public sealed class NoulQuestion : QuestionSpec<NoulResult>
{
    /// <summary>Create a yes/no question.</summary>
    public NoulQuestion(string instructions, EvidenceOptions? options = null)
        : base("noul", instructions, Build(options ?? new()), options) { }
    private static JsonObject Build(EvidenceOptions options)
    {
        var fields = Questions.PlainOptions(options);
        if (options.NoulCriteria is { } descriptions)
        {
            var criteria = new JsonObject();
            if (descriptions.True is string yes) { Questions.Text(yes, "true"); criteria["true"] = yes; }
            if (descriptions.False is string no) { Questions.Text(no, "false"); criteria["false"] = no; }
            fields["criteria"] = criteria;
        }
        return fields;
    }
    /// <inheritdoc/>
    public override NoulResult Read(DecisionResponse response, string id)
    {
        var a = Find(response, id, "noul");
        return Questions.WithLimits(new NoulResult(Number(a.Noul), Number(a.Confidence), a.Probabilities)
        { Decision = a.Decision }, a);
    }
}
/// <summary>Score over ordered levels.</summary>
public sealed class ScoreQuestion : QuestionSpec<ScoreResult>
{
    /// <summary>Create a score with 2–255 ordered levels.</summary>
    public ScoreQuestion(string instructions, IReadOnlyList<string> levels, EvidenceOptions? options = null)
        : base("score", instructions, Build(levels, options ?? new()), options) { }
    private static JsonObject Build(IReadOnlyList<string> levels, EvidenceOptions options)
    {
        ArgumentNullException.ThrowIfNull(levels);
        if (options.NoulCriteria is not null) throw new ArgumentException("NoulCriteria applies only to noul questions", nameof(options));
        if (levels.Count is < 2 or > 255) throw new ArgumentException("Score requires 2–255 levels");
        var fields = Questions.PlainOptions(options);
        var array = new JsonArray();
        foreach (var level in levels) { Questions.Text(level, "level"); array.Add(level); }
        fields["criteria"] = array; return fields;
    }
    /// <inheritdoc/>
    public override ScoreResult Read(DecisionResponse response, string id)
    {
        var a = Find(response, id, "score");
        if (a.Legend is null || a.Legend.Values.Any(value => value is null)) throw new BasalException("Invalid score legend");
        return Questions.WithLimits(new ScoreResult(Number(a.Score), Number(a.Confidence), a.Legend, a.Probabilities)
        { Decision = a.Decision }, a);
    }
}
/// <summary>Select labels independently; evidence is unavailable.</summary>
public sealed class MultiQuestion : QuestionSpec<MultiResult>
{
    /// <summary>Create a multi question with one or more labels.</summary>
    public MultiQuestion(string instructions, IReadOnlyDictionary<string, string> criteria, MultiOptions? options = null)
        : base("multi", instructions, Build(criteria, options ?? new()), options) { }
    private static JsonObject Build(IReadOnlyDictionary<string, string> criteria, MultiOptions options)
    {
        var fields = new JsonObject { ["criteria"] = Questions.Criteria(criteria, 1, int.MaxValue) };
        foreach (var (key, value) in Questions.SelectionOptions(options, criteria.Keys)) fields[key] = value?.DeepClone();
        return fields;
    }
    /// <inheritdoc/>
    public override MultiResult Read(DecisionResponse response, string id)
    {
        var a = Find(response, id, "multi");
        var question = ToJson();
        var criteria = question["criteria"]!.AsObject();
        if (a.Selected is not { } selected || selected.Any(k => !criteria.ContainsKey(k))) throw new BasalException("Invalid selected labels");
        Questions.ValidateSelection(a, question["objective"]?.GetValue<string>() ?? "threshold");
        return new(selected, a.Threshold, Number(a.SetConfidence), a.Probabilities)
        { Objective = a.Objective ?? "threshold", ExpectedScore = a.ExpectedScore, ConstraintsApplied = a.ConstraintsApplied, Review = a.Review, Extra = a.Extra ?? [] };
    }
}
/// <summary>Minimum expected cost over an explicit matrix.</summary>
public sealed class ActQuestion : QuestionSpec<ActResult>
{
    /// <summary>Create act; every action must give a finite cost for every outcome.</summary>
    public ActQuestion(string instructions, IReadOnlyDictionary<string, Dictionary<string, double>> costs, ActOptions? options = null)
        : base("act", instructions, Build(costs, options ?? new()), options) { }
    private static JsonObject Build(IReadOnlyDictionary<string, Dictionary<string, double>> costs, ActOptions options)
    {
        ArgumentNullException.ThrowIfNull(costs);
        if (costs.Count == 0) throw new ArgumentException("Act requires costs");
        var criteria = options.Criteria is null ? null : Questions.Criteria(options.Criteria, 2, 255);
        var outcomes = criteria is null ? new HashSet<string> { "true", "false" } : criteria.Select(p => p.Key).ToHashSet();
        var matrix = new JsonObject();
        foreach (var (action, row) in costs)
        {
            Questions.Text(action, "action");
            if (row is null || !outcomes.SetEquals(row.Keys)) throw new ArgumentException("Cost row must cover every outcome exactly");
            var values = new JsonObject(); foreach (var (key, value) in row) { Questions.Finite(value); values[key] = value; }
            matrix[action] = values;
        }
        var fields = Questions.Display(options.Evidence); fields["costs"] = matrix;
        if (criteria is not null) fields["criteria"] = criteria;
        if (options.DeferAction is string defer) { if (!costs.ContainsKey(defer)) throw new ArgumentException("Unknown defer action"); fields["defer_action"] = defer; }
        if (options.MaxError is double error) { Questions.Finite(error, true); fields["max_error"] = error; }
        return fields;
    }
    /// <inheritdoc/>
    public override ActResult Read(DecisionResponse response, string id)
    {
        var a = Find(response, id, "act");
        if (a.Action is not string action || a.Outcome is not string outcome || a.Calibration is not ("validated" or "unvalidated" or "text") || a.ExpectedCosts is null
            || !ToJson()["costs"]!.AsObject().ContainsKey(action) || a.ExpectedCosts.Values.Any(v => !double.IsFinite(v)))
            throw new BasalException("Invalid act answer");
        return new(action, outcome, Number(a.Confidence), a.Calibration, a.ExpectedCosts, a.Probabilities)
        { Review = a.Review, Evidence = a.Evidence ?? [], Extra = a.Extra ?? [], Refused = a.Refused, MaxError = a.MaxError, Deferred = a.Deferred };
    }
}
/// <summary>Select tools from OpenAI, MCP or Anthropic definition objects.</summary>
public sealed class ToolQuestion : QuestionSpec<ToolResult>
{
    /// <summary>Create a routing question. The server validates tool definitions and model limits.</summary>
    public ToolQuestion(string instructions, IReadOnlyList<JsonObject> tools, ToolOptions? options = null)
        : base("tool", instructions, Build(tools, options ?? new()), options) { }
    private static JsonObject Build(IReadOnlyList<JsonObject> tools, ToolOptions options)
    {
        ArgumentNullException.ThrowIfNull(tools);
        var fields = new JsonObject { ["tools"] = new JsonArray(tools.Select(t => (JsonNode)(t?.DeepClone() ?? throw new ArgumentException("Null tool"))).ToArray()) };
        if (options.DescriptionChars is int cap)
        {
            if (cap < 0) throw new ArgumentException("DescriptionChars must be non-negative");
            fields["description_chars"] = cap;
        }
        if (options.Extra is not null)
        {
            if (options.Extra.Any(k => k is not ("answer_directly" or "ask_user" or "none"))) throw new ArgumentException("Invalid extra tool option");
            fields["extra"] = new JsonArray(options.Extra.Select(k => (JsonNode)JsonValue.Create(k)!).ToArray());
        }
        if (options.Rank is int rank) { if (rank < 1) throw new ArgumentException("Rank must be positive"); fields["rank"] = rank; }
        if (options.MaxError is double error) { Questions.Finite(error, true); fields["max_error"] = error; }
        if (options.Selection is { AskIf: not null } or { DependsOn: not null })
            throw new ArgumentException("Set dependencies on ToolOptions, outside Selection");
        var selection = Questions.SelectionOptions(options.Selection ?? new(), null);
        if (!options.Multi && selection.Count > 0) throw new ArgumentException("Selection rules require multi");
        if (options.Multi) { fields["multi"] = true; foreach (var (k, v) in selection) fields[k] = v?.DeepClone(); }
        return fields;
    }
    /// <inheritdoc/>
    public override ToolResult Read(DecisionResponse response, string id)
    {
        var a = Find(response, id, "tool");
        const string invalidMode = "Invalid tool mode or call flag";
        if (a.Call is not bool call) throw new BasalException(invalidMode);
        var question = ToJson();
        var multi = a.Multi ?? false;
        if (multi != (question["multi"]?.GetValue<bool>() ?? false)) throw new BasalException(invalidMode);
        MultiResult? selection = null;
        if (multi)
        {
            if (a.Tools is null || a.Tools.Any(k => k is null || !a.Probabilities.ContainsKey(k))) throw new BasalException("Invalid selected tools");
            Questions.ValidateSelection(a, question["objective"]?.GetValue<string>() ?? "threshold");
            selection = new(a.Tools, a.Threshold, Number(a.SetConfidence), a.Probabilities) { Objective = a.Objective ?? "threshold", ExpectedScore = a.ExpectedScore, ConstraintsApplied = a.ConstraintsApplied };
        }
        else
        {
            Number(a.Confidence);
            if (a.Tool is null ? a.Deferred != true : !a.Probabilities.ContainsKey(a.Tool)) throw new BasalException("Missing or unknown tool");
        }
        foreach (var r in a.Ranking ?? []) { if (r?.Tool is null || !a.Probabilities.ContainsKey(r.Tool) || !double.IsFinite(r.Probability) || r.Probability is < 0 or > 1) throw new BasalException("Invalid ranking"); }
        return new(call, a.Probabilities)
        {
            Tool = a.Tool,
            Confidence = a.Confidence,
            Multi = multi,
            Tools = a.Tools ?? [],
            Ranking = a.Ranking ?? [],
            Selection = selection,
            Deferred = a.Deferred,
            Refused = a.Refused,
            MaxError = a.MaxError,
            Review = a.Review,
            Extra = a.Extra ?? []
        };
    }
}
/// <summary>Convenient factories, also available through using static ITSOL.Basal.Questions.</summary>
public static partial class Questions
{
    /// <summary>Route to tools without executing them.</summary>
    public static ToolQuestion Tool(string instructions, IReadOnlyList<JsonObject> tools, ToolOptions? options = null) => new(instructions, tools, options);
    internal static JsonObject SelectionOptions(MultiOptions options, IEnumerable<string>? keys)
    {
        var known = keys?.ToHashSet(); var fields = new JsonObject();
        if (options.Objective is not ("threshold" or "exact" or "iou" or "f1")) throw new ArgumentException("Invalid objective");
        if (options.Objective != "threshold") fields["objective"] = options.Objective;
        if (options.Threshold is double t) { if (options.Objective != "threshold") throw new ArgumentException("Threshold applies only to threshold objective"); Finite(t, true); fields["threshold"] = t; }
        if (options.Min < 0 || options.Max < 0 || options.Min > known?.Count)
            throw new ArgumentException("Invalid selection limit");
        if (options.Objective != "threshold" && options.Min > options.Max)
            throw new ArgumentException("Min exceeds Max");
        if (options.Min is int min) fields["min"] = min;
        if (options.Max is int max) fields["max"] = max;
        void ValidKey(string key) { Text(key, "selection key"); if (known is not null && !known.Contains(key)) throw new ArgumentException("Unknown selection key"); }
        if (options.Exclusive is not null) { foreach (var k in options.Exclusive) ValidKey(k); fields["exclusive"] = new JsonArray(options.Exclusive.Select(k => (JsonNode)JsonValue.Create(k)!).ToArray()); }
        if (options.Fallback is string fallback) { ValidKey(fallback); fields["fallback"] = fallback; }
        if (options.FallbackThreshold is double ft) { if (options.Fallback is null) throw new ArgumentException("Fallback threshold requires fallback"); Finite(ft, true); fields["fallback_threshold"] = ft; }
        return fields;
    }
    internal static void ValidateSelection(Answer answer, string expected)
    {
        if (expected == "threshold") { if (answer.Threshold is not double t || !double.IsFinite(t) || t is < 0 or > 1) throw new BasalException("Invalid threshold"); }
        else if (answer.Objective != expected) throw new BasalException("Mismatched objective");
        if (answer.ExpectedScore is double score && (!double.IsFinite(score) || score is < 0 or > 1)) throw new BasalException("Invalid expected score");
    }
    /// <summary>Choose one of 2–255 named options.</summary>
    public static ChoiceQuestion Choice(string instructions, IReadOnlyDictionary<string, string> criteria, ChoiceOptions? options = null) => new(instructions, criteria, options);
    /// <summary>Yes/no probability.</summary>
    public static NoulQuestion Noul(string instructions, EvidenceOptions? options = null) => new(instructions, options);
    /// <summary>Score over 2–255 ordered levels.</summary>
    public static ScoreQuestion Score(string instructions, IReadOnlyList<string> levels, EvidenceOptions? options = null) => new(instructions, levels, options);
    /// <summary>Select labels independently.</summary>
    public static MultiQuestion Multi(string instructions, IReadOnlyDictionary<string, string> criteria, MultiOptions? options = null) => new(instructions, criteria, options);
    /// <summary>Minimum expected cost action.</summary>
    public static ActQuestion Act(string instructions, IReadOnlyDictionary<string, Dictionary<string, double>> costs, ActOptions? options = null) => new(instructions, costs, options);
    /// <summary>Build a question map without declaring dictionary/generic types. IDs must be unique.</summary>
    public static IReadOnlyDictionary<string, QuestionSpec> Create(params (string Id, QuestionSpec Question)[] questions)
    {
        ArgumentNullException.ThrowIfNull(questions);
        var result = new Dictionary<string, QuestionSpec>();
        foreach (var (id, question) in questions)
        {
            Text(id, "question ID"); ArgumentNullException.ThrowIfNull(question);
            if (!result.TryAdd(id, question)) throw new ArgumentException("Duplicate question ID");
        }
        return result;
    }
    /// <summary>Choice from named tuples, with inferred types and default options.</summary>
    public static ChoiceQuestion Choice(string instructions, params (string Key, string Description)[] criteria)
        => new(instructions, Named(criteria));
    /// <summary>Multi from named tuples with default options.</summary>
    public static MultiQuestion Multi(string instructions, params (string Key, string Description)[] criteria)
        => new(instructions, Named(criteria));
    /// <summary>Score from ordered level arguments with default options.</summary>
    public static ScoreQuestion Score(string instructions, params string[] levels) => new(instructions, levels);
    private static Dictionary<string, string> Named((string Key, string Description)[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        var result = new Dictionary<string, string>();
        foreach (var (key, value) in values) if (!result.TryAdd(key, value)) throw new ArgumentException("Duplicate criterion key");
        return result;
    }
    internal static void Text(string value, string name) { if (string.IsNullOrWhiteSpace(value)) throw new ArgumentException("Expected nonempty text", name); }
    internal static void Finite(double value, bool probability = false) { if (!double.IsFinite(value) || (probability && (value < 0 || value > 1))) throw new ArgumentException("Expected finite number in range"); }
    internal static JsonObject PlainOptions(EvidenceOptions options)
    {
        var fields = PlainOptions(options.Evidence, options.Coverage, options.MaxError);
        if (options.DecisionRule is string rule)
        {
            Text(rule, "decision_rule");
            fields["decision_rule"] = rule;
        }
        return fields;
    }

    internal static JsonObject PlainOptions(bool evidence, double? coverage, double? maxError)
    {
        var fields = Display(evidence);
        if (coverage is double level) fields["coverage"] = Rate(level, nameof(coverage));
        if (maxError is double target) fields["max_error"] = Rate(target, nameof(maxError));
        return fields;
    }

    private static double Rate(double value, string name) => value is > 0 and < 1
        ? value : throw new ArgumentOutOfRangeException(name, "Expected a number strictly between zero and one");

    internal static T WithLimits<T>(T result, Answer answer) where T : CalibratedResult
    {
        var keys = answer.AnswerSet;
        if (answer.Coverage is not (null or > 0 and < 1) ||
            answer.RawAnswerSet.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null) &&
            (keys is not { Count: > 0 } || keys.Any(k => !answer.Probabilities.ContainsKey(k))))
            throw new BasalException("Invalid answer set or coverage");
        if (answer.Decision is { } rule && (rule.Key is null || !answer.Probabilities.ContainsKey(rule.Key) ||
            rule.Probability is not (null or >= 0 and <= 1)))
            throw new BasalException("Invalid rule decision");
        return result with
        {
            Evidence = answer.Evidence ?? [],
            Extra = answer.Extra ?? [],
            Review = answer.Review,
            Coverage = answer.Coverage,
            AnswerSet = keys,
            CoverageNote = answer.CoverageNote,
            Abstain = answer.Abstain,
            MaxError = answer.MaxError
        };
    }

    internal static JsonObject Display(bool evidence) => evidence ? new JsonObject { ["evidence"] = true } : new JsonObject();
    internal static JsonObject Criteria(IReadOnlyDictionary<string, string> criteria, int min, int max)
    {
        ArgumentNullException.ThrowIfNull(criteria);
        if (criteria.Count < min || criteria.Count > max) throw new ArgumentException("Invalid number of criteria");
        var result = new JsonObject(); foreach (var (key, value) in criteria) { Text(key, "criterion key"); Text(value, "criterion description"); result[key] = value; }
        return result;
    }
}


/// <summary>Checked results keyed by their request IDs.</summary>
public sealed class TypedDecisionResponse
{
    /// <summary>Checked results, QuestionError for individual failures, and null for skipped questions.</summary>
    public IReadOnlyDictionary<string, AnswerResult?> Answers { get; }
    /// <summary>Traces including skipped questions and errors.</summary>
    public IReadOnlyDictionary<string, QuestionTrace>? Trace => Raw.Trace;
    /// <summary>Native response retained for extension fields.</summary>
    public DecisionResponse Raw { get; }
    /// <summary>Model actually used.</summary>
    public string Model => Raw.Model;
    /// <summary>Server usage.</summary>
    public Usage Usage => Raw.Usage;
    internal TypedDecisionResponse(DecisionResponse raw, KeyValuePair<string, QuestionSpec>[] questions)
    {
        if (string.IsNullOrEmpty(raw.Model) || raw.Answers is null || raw.Usage is null || raw.Usage.InputTokens < 0 || raw.Usage.OutputTokens < 0)
            throw new BasalException("Invalid decision envelope");
        Raw = raw;
        var answers = new Dictionary<string, AnswerResult?>(StringComparer.Ordinal);
        foreach (var (id, question) in questions) answers.Add(id, question.Parse(raw, id));
        Answers = new System.Collections.ObjectModel.ReadOnlyDictionary<string, AnswerResult?>(answers);
    }
    /// <summary>Get a checked result by request ID. An unknown ID throws KeyNotFoundException.</summary>
    public AnswerResult? Answer(string id) => Answers[id];
}
