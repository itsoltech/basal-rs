using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace ITSOL.Basal;

/// <summary>Native Basal question. The server validates fields and model capabilities.</summary>
public sealed class Question
{
    /// <summary>choice (default), noul, score, multi, act, tool or rank.</summary>
    [JsonPropertyName("type")] public string? Type { get; init; }
    /// <summary>Instruction text or another native JSON value.</summary>
    [JsonPropertyName("instructions")] public JsonNode? Instructions { get; init; }
    /// <summary>Ordered criterion object or array. Preserve insertion order.</summary>
    [JsonPropertyName("criteria")] public JsonNode? Criteria { get; init; }
    /// <summary>Native alias for score criteria.</summary>
    [JsonPropertyName("levels")] public JsonNode? Levels { get; init; }
    /// <summary>show or hide.</summary>
    [JsonPropertyName("option_keys")] public string? OptionKeys { get; init; }
    /// <summary>Request supporting spans (unsupported for multi).</summary>
    [JsonPropertyName("evidence")] public bool? Evidence { get; init; }
    /// <summary>Multi label selection threshold.</summary>
    [JsonPropertyName("threshold")] public double? Threshold { get; init; }
    /// <summary>Minimum selected labels.</summary>
    [JsonPropertyName("min")] public int? Min { get; init; }
    /// <summary>Maximum selected labels.</summary>
    [JsonPropertyName("max")] public int? Max { get; init; }
    /// <summary>Act base, noul or choice.</summary>
    [JsonPropertyName("base")] public string? Base { get; init; }
    /// <summary>Act cost matrix or short form with wrong/defer costs.</summary>
    [JsonPropertyName("costs")] public JsonNode? Costs { get; init; }
    /// <summary>Act defer action name.</summary>
    [JsonPropertyName("defer_action")] public string? DeferAction { get; init; }
    /// <summary>Answer keys accepted from each named question. Values can also be JSON scalars.</summary>
    [JsonPropertyName("ask_if")] public JsonObject? AskIf { get; init; }
    /// <summary>Dependencies checked by the server, without adding previous answers to the prompt.</summary>
    [JsonPropertyName("depends_on")] public IReadOnlyList<string>? DependsOn { get; init; }
    /// <summary>Requested answer-set coverage for choice, noul or score.</summary>
    [JsonPropertyName("coverage")] public double? Coverage { get; init; }
    /// <summary>Certified error target for abstention or deferral.</summary>
    [JsonPropertyName("max_error")] public double? MaxError { get; init; }
    /// <summary>Rule ID for a noul or score decision (experimental).</summary>
    [JsonPropertyName("decision_rule")] public string? DecisionRule { get; init; }
    /// <summary>threshold, exact, iou or f1.</summary>
    [JsonPropertyName("objective")] public string? Objective { get; init; }
    /// <summary>Mutually exclusive labels.</summary>
    [JsonPropertyName("exclusive")] public IReadOnlyList<string>? Exclusive { get; init; }
    /// <summary>Fallback label.</summary>
    [JsonPropertyName("fallback")] public string? Fallback { get; init; }
    /// <summary>Explicit fallback threshold.</summary>
    [JsonPropertyName("fallback_threshold")] public double? FallbackThreshold { get; init; }
    /// <summary>OpenAI, MCP or Anthropic definition objects.</summary>
    [JsonPropertyName("tools")] public IReadOnlyList<JsonObject>? Tools { get; init; }
    /// <summary>answer_directly, ask_user or none.</summary>
    [JsonPropertyName("extra")] public IReadOnlyList<string>? ExtraOptions { get; init; }
    /// <summary>Number of ranked candidates.</summary>
    [JsonPropertyName("rank")] public int? Rank { get; init; }
    /// <summary>Tool-description truncation cap; omitted keeps the server default (300), zero disables truncation.</summary>
    [JsonPropertyName("description_chars")] public int? DescriptionChars { get; init; }
    /// <summary>Select a set of tools.</summary>
    [JsonPropertyName("multi")] public bool? Multi { get; init; }
    /// <summary>Rank candidates as a key-to-text object, list of texts or list of candidate objects.</summary>
    [JsonPropertyName("candidates")] public JsonNode? Candidates { get; init; }
    /// <summary>Name used to number rank candidates.</summary>
    [JsonPropertyName("label")] public string? Label { get; init; }
    /// <summary>Heading above the candidate list.</summary>
    [JsonPropertyName("list_title")] public string? ListTitle { get; init; }
    /// <summary>Screening chunk size, or zero for automatic grouping.</summary>
    [JsonPropertyName("chunk")] public int? Chunk { get; init; }
    /// <summary>Final shortlist size, or zero to skip the final choice.</summary>
    [JsonPropertyName("top")] public int? Top { get; init; }
    /// <summary>Prompt for the final choice.</summary>
    [JsonPropertyName("choice_instructions")] public string? ChoiceInstructions { get; init; }
    /// <summary>auto, screen or shortlist.</summary>
    [JsonPropertyName("choice_context")] public string? ChoiceContext { get; init; }
    /// <summary>state_first or candidates_first.</summary>
    [JsonPropertyName("order")] public string? Order { get; init; }
    /// <summary>Nonnegative weights by candidate key.</summary>
    [JsonPropertyName("prior")] public IReadOnlyDictionary<string, double>? Prior { get; init; }
    /// <summary>Maximum number of ranking entries to return.</summary>
    [JsonPropertyName("limit")] public int? Limit { get; init; }
    /// <summary>Additional native fields. Do not repeat named fields above.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Request to POST /v1/basal.</summary>
public sealed class DecisionRequest
{
    /// <summary>Detached native request for a JSONL batch, omitting unset options just like DecideAsync.</summary>
    public JsonObject ToJson() => JsonSerializer.SerializeToNode(this, BasalClient.JsonOptions)!.AsObject();

    /// <summary>Non-null native JSON state.</summary>
    [JsonPropertyName("state")] public required JsonNode State { get; init; }
    /// <summary>Question IDs mapped to native questions.</summary>
    [JsonPropertyName("questions")] public required Dictionary<string, Question> Questions { get; init; }
    /// <summary>Exact physical model name or cascade alias. Omit to use the server default.</summary>
    [JsonPropertyName("model")] public string? Model { get; init; }
    /// <summary>Fail the request (request) or report individual question errors (per_question).</summary>
    [JsonPropertyName("errors")] public string? Errors { get; init; }
    /// <summary>Include per-question decision traces.</summary>
    [JsonPropertyName("trace")] public bool? Trace { get; init; }
    /// <summary>off, auto or force. Null is omitted; the server rejects an explicit wire null.</summary>
    [JsonPropertyName("think")] public string? Think { get; init; }
    /// <summary>Include generated notes, when explicitly requested.</summary>
    [JsonPropertyName("think_text")] public bool? ThinkText { get; init; }
    /// <summary>Open policy string; omitted/null inherits the backend default.</summary>
    [JsonPropertyName("early_exit")] public string? EarlyExit { get; init; }
    /// <summary>Explicit prompt language, pl or en.</summary>
    [JsonPropertyName("lang")] public string? Lang { get; init; }
    /// <summary>Inline media in processing order.</summary>
    [JsonPropertyName("media")] public IReadOnlyList<MediaInput>? Media { get; init; }
    /// <summary>Image detail, default or high.</summary>
    [JsonPropertyName("detail")] public string? Detail { get; init; }
    /// <summary>Additional native fields. Do not repeat named fields above.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Supporting span with offsets in Unicode characters, not UTF-16 code units.</summary>
public sealed class EvidenceSpan
{
    /// <summary>Verbatim span text.</summary>
    [JsonPropertyName("text")] public required string Text { get; init; }
    /// <summary>Inclusive start.</summary>
    [JsonPropertyName("start")] public required int Start { get; init; }
    /// <summary>Exclusive end.</summary>
    [JsonPropertyName("end")] public required int End { get; init; }
    /// <summary>Span probability.</summary>
    [JsonPropertyName("probability")] public required double Probability { get; init; }
}

/// <summary>Native answer; fields for other question types are null.</summary>
public sealed class Answer : IJsonOnDeserialized
{
    /// <summary>choice, noul, score, multi, act, tool or rank. Absent for question errors.</summary>
    [JsonPropertyName("type")] public string? Type { get; init; }
    /// <summary>Individual question error message.</summary>
    [JsonPropertyName("error")] public string? Error { get; init; }
    /// <summary>Individual question error code.</summary>
    [JsonPropertyName("code")] public string? Code { get; init; }
    /// <summary>Optional reason a decision rule was rejected.</summary>
    [JsonPropertyName("decision_rules_code")] public string? DecisionRulesCode { get; init; }
    /// <summary>Whether this answer was sampled for human review.</summary>
    [JsonPropertyName("review")] public bool? Review { get; init; }
    /// <summary>Requested coverage returned with an answer set.</summary>
    [JsonPropertyName("coverage")] public double? Coverage { get; init; }
    /// <summary>Native array of covered keys, most probable first. Undefined when absent.</summary>
    [JsonPropertyName("answer_set"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawAnswerSet { get; init; }
    /// <summary>Text keys in the answer set, or null if absent or any key is non-text.</summary>
    [JsonIgnore]
    public IReadOnlyList<string>? AnswerSet
    {
        get => TextKeys(RawAnswerSet);
        init => RawAnswerSet = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>Explanation when coverage includes every option as a fallback.</summary>
    [JsonPropertyName("coverage_note")] public string? CoverageNote { get; init; }
    /// <summary>Whether a certified answer or cascade abstained.</summary>
    [JsonPropertyName("abstain")] public bool? Abstain { get; init; }
    /// <summary>For cascades, require true and Abstain false after verifying the envelope.</summary>
    [JsonPropertyName("automated"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? Automated { get; init; }
    /// <summary>"first" or "escalated" in v1. The Python router can also return "fallback".</summary>
    [JsonPropertyName("answered_by"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? AnsweredBy { get; init; }
    /// <summary>One-based index of the answering level.</summary>
    [JsonPropertyName("level"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? Level { get; init; }
    /// <summary>Physical model that produced this answer.</summary>
    [JsonPropertyName("model"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Model { get; init; }
    /// <summary>Reason for a routing decision, when provided.</summary>
    [JsonPropertyName("routing_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? RoutingReason { get; init; }
    /// <summary>Additional decision made by a noul or score rule.</summary>
    [JsonPropertyName("decision")] public RuleDecision? Decision { get; init; }
    /// <summary>Native probabilities; independent P(yes) values for multi.</summary>
    [JsonPropertyName("probabilities")] public Dictionary<string, double> Probabilities { get; init; } = [];
    /// <summary>Max probability for choice/noul/score/act; multi uses set_confidence.</summary>
    [JsonPropertyName("confidence")] public double? Confidence { get; init; }
    /// <summary>Chosen scalar key, including JSON null. Undefined when absent.</summary>
    [JsonPropertyName("choice"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawChoice { get; init; }
    /// <summary>Chosen text key, or null for a missing or non-text key.</summary>
    [JsonIgnore]
    public string? Choice
    {
        get => TextKey(RawChoice);
        init => RawChoice = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>P(yes) for noul.</summary>
    [JsonPropertyName("noul")] public double? Noul { get; init; }
    /// <summary>Weighted zero-based score.</summary>
    [JsonPropertyName("score")] public double? Score { get; init; }
    /// <summary>Displayed level texts for score.</summary>
    [JsonPropertyName("legend")] public Dictionary<string, string>? Legend { get; init; }
    /// <summary>Native array of selected multi keys. Undefined when absent.</summary>
    [JsonPropertyName("selected"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawSelected { get; init; }
    /// <summary>Copy of selected text keys, or null if absent or any key is non-text.</summary>
    [JsonIgnore]
    public List<string>? Selected
    {
        get => TextKeys(RawSelected);
        init => RawSelected = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>Multi threshold.</summary>
    [JsonPropertyName("threshold")] public double? Threshold { get; init; }
    /// <summary>Probability of exactly the selected multi set.</summary>
    [JsonPropertyName("set_confidence")] public double? SetConfidence { get; init; }
    /// <summary>Chosen act action, possibly a scalar outcome key for short-form costs.</summary>
    [JsonPropertyName("action"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawAction { get; init; }
    /// <summary>Chosen text action, or null for a missing or non-text key.</summary>
    [JsonIgnore]
    public string? Action
    {
        get => TextKey(RawAction);
        init => RawAction = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>Most probable act outcome with its original JSON type.</summary>
    [JsonPropertyName("answer"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawOutcome { get; init; }
    /// <summary>Most probable text outcome, or null for a missing or non-text key.</summary>
    [JsonIgnore]
    public string? Outcome
    {
        get => TextKey(RawOutcome);
        init => RawOutcome = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>Expected cost by act action.</summary>
    [JsonPropertyName("expected_costs")] public Dictionary<string, double>? ExpectedCosts { get; init; }
    /// <summary>validated, unvalidated or text.</summary>
    [JsonPropertyName("calibration")] public string? Calibration { get; init; }
    /// <summary>Refused automatic action or tool with its original JSON type.</summary>
    [JsonPropertyName("refused"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public JsonElement RawRefused { get; init; }
    /// <summary>Refused text key, or null for a missing or non-text key.</summary>
    [JsonIgnore]
    public string? Refused
    {
        get => TextKey(RawRefused);
        init => RawRefused = JsonSerializer.SerializeToElement(value);
    }
    /// <summary>Message when the requested certified threshold is unavailable.</summary>
    [JsonPropertyName("max_error")] public string? MaxError { get; init; }
    /// <summary>Whether the automatic decision was deferred.</summary>
    [JsonPropertyName("deferred")] public bool? Deferred { get; init; }
    /// <summary>Selection objective.</summary>
    [JsonPropertyName("objective")] public string? Objective { get; init; }
    /// <summary>Expected selection score.</summary>
    [JsonPropertyName("expected_score")] public double? ExpectedScore { get; init; }
    /// <summary>Constraint diagnostics.</summary>
    [JsonPropertyName("constraints_applied")] public JsonElement? ConstraintsApplied { get; init; }
    /// <summary>Selected single tool, null on deferral.</summary>
    [JsonPropertyName("tool")] public string? Tool { get; init; }
    /// <summary>Selected tools in multi mode.</summary>
    [JsonPropertyName("tools")] public IReadOnlyList<string>? Tools { get; init; }
    /// <summary>Whether an actual tool was selected.</summary>
    [JsonPropertyName("call")] public bool? Call { get; init; }
    /// <summary>Whether this is a multi-tool result.</summary>
    [JsonPropertyName("multi")] public bool? Multi { get; init; }
    /// <summary>Ranked tool candidates, for a tool question with rank.</summary>
    [JsonIgnore]
    public IReadOnlyList<ToolRanking>? Ranking
    {
        get => NativeRanking as IReadOnlyList<ToolRanking>;
        init => NativeRanking = value;
    }
    /// <summary>Ordered ranking entries, for a rank question.</summary>
    [JsonIgnore]
    public IReadOnlyList<RankEntry>? CandidateRanking
    {
        get => NativeRanking as IReadOnlyList<RankEntry>;
        init => NativeRanking = value;
    }
    // Both shapes use "ranking". Wait for "type" regardless of the order of the JSON properties.
    [JsonInclude, JsonPropertyName("ranking")] internal object? NativeRanking { get; private set; }
    void IJsonOnDeserialized.OnDeserialized()
    {
        if (Type is null && (string.IsNullOrEmpty(Error) || string.IsNullOrEmpty(Code)))
            throw new JsonException("An answer needs a type or an individual question error and code");
        ValidateKey(RawChoice);
        ValidateKey(RawAction);
        ValidateKey(RawOutcome);
        ValidateKey(RawRefused);
        ValidateKeys(RawAnswerSet);
        ValidateKeys(RawSelected);
        if (NativeRanking is JsonElement entries)
            NativeRanking = Type == "rank" ? entries.Deserialize<List<RankEntry>>() : entries.Deserialize<List<ToolRanking>>();
    }

    private static void ValidateKey(JsonElement key)
    {
        if (key.ValueKind is JsonValueKind.Array or JsonValueKind.Object)
            throw new JsonException("An option key must be a JSON scalar");
    }

    private static void ValidateKeys(JsonElement keys)
    {
        if (keys.ValueKind is JsonValueKind.Undefined or JsonValueKind.Null) return;
        if (keys.ValueKind != JsonValueKind.Array) throw new JsonException("Expected an array of option keys");
        foreach (var key in keys.EnumerateArray()) ValidateKey(key);
    }

    private static string? TextKey(JsonElement key) => key.ValueKind == JsonValueKind.String ? key.GetString() : null;

    private static List<string>? TextKeys(JsonElement keys)
    {
        if (keys.ValueKind != JsonValueKind.Array) return null;
        var result = new List<string>(keys.GetArrayLength());
        foreach (var key in keys.EnumerateArray())
        {
            if (TextKey(key) is not string text) return null;
            result.Add(text);
        }
        return result;
    }

    /// <summary>Key of the highest ranked candidate.</summary>
    [JsonPropertyName("top")] public string? Top { get; init; }
    /// <summary>Number of candidates before the result limit.</summary>
    [JsonPropertyName("candidates")] public int? Candidates { get; init; }
    /// <summary>Number of screening and choice requests.</summary>
    [JsonPropertyName("requests")] public int? Requests { get; init; }
    /// <summary>Experimental feature marker.</summary>
    [JsonPropertyName("experimental")] public bool? Experimental { get; init; }
    /// <summary>Optional supporting spans.</summary>
    [JsonPropertyName("evidence")] public List<EvidenceSpan>? Evidence { get; init; }
    /// <summary>Future answer fields, including raw think and meta objects with all nested keys.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Server-reported usage.</summary>
public sealed class Usage
{
    /// <summary>Prompt tokens for option orders.</summary>
    [JsonPropertyName("input_tokens")] public required long InputTokens { get; init; }
    /// <summary>Generated notes/stop/EOS tokens may contribute, including a skipped second prompt.</summary>
    [JsonPropertyName("output_tokens")] public required long OutputTokens { get; init; }
    /// <summary>IDs of questions answered with errors, in request order.</summary>
    [JsonPropertyName("errors")] public IReadOnlyList<string>? Errors { get; init; }
    /// <summary>IDs of questions skipped by ask_if.</summary>
    [JsonPropertyName("skipped")] public IReadOnlyList<string>? Skipped { get; init; }
    /// <summary>Subrequests of a decision including rank questions.</summary>
    [JsonPropertyName("requests")] public long? Requests { get; init; }
    /// <summary>Number of model levels invoked during a cascade.</summary>
    [JsonPropertyName("cascade_calls"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? CascadeCalls { get; init; }
    /// <summary>Optional question count.</summary>
    [JsonPropertyName("questions")] public long? Questions { get; init; }
    /// <summary>Optional branch count; not multiplied by option orders.</summary>
    [JsonPropertyName("branches")] public long? Branches { get; init; }
    /// <summary>Server-side latency in milliseconds.</summary>
    [JsonPropertyName("latency_ms")] public double? LatencyMs { get; init; }
    /// <summary>Longest executed full prompt.</summary>
    [JsonPropertyName("longest_prompt_tokens")] public long? LongestPromptTokens { get; init; }
    /// <summary>Branches executed in the second option order.</summary>
    [JsonPropertyName("second_order_branches")] public long? SecondOrderBranches { get; init; }
    /// <summary>Media token accounting.</summary>
    [JsonPropertyName("media")] public MediaUsage? Media { get; init; }
    /// <summary>Server scheduling lane, when reported.</summary>
    [JsonPropertyName("lane"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Lane { get; init; }
    /// <summary>Raw truncation accounting: state/head/tail/dropped tokens and head_share; retains nested keys.</summary>
    [JsonPropertyName("truncated"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public JsonElement? Truncated { get; init; }
    /// <summary>Thinking question count; absent when the server does not report thinking.</summary>
    [JsonPropertyName("think_questions"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? ThinkQuestions { get; init; }
    /// <summary>Future usage fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Native inference result.</summary>
public sealed class DecisionResponse
{
    /// <summary>Physical model name or cascade alias.</summary>
    [JsonPropertyName("model")] public required string Model { get; init; }
    /// <summary>Routing metadata from a native cascade alias or the Python router.</summary>
    [JsonPropertyName("cascade"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public CascadeSummary? Cascade { get; init; }
    /// <summary>Answers or error objects keyed by question ID. Skipped answers are null.</summary>
    [JsonPropertyName("answers")] public required Dictionary<string, Answer?> Answers { get; init; }
    /// <summary>Traces keyed by question ID, including skipped and failed questions.</summary>
    [JsonPropertyName("trace")] public IReadOnlyDictionary<string, QuestionTrace>? Trace { get; init; }
    /// <summary>Server-reported usage.</summary>
    [JsonPropertyName("usage")] public required Usage Usage { get; init; }
    /// <summary>Future envelope fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Model discovery entry.</summary>
public sealed class ModelMetadata
{
    /// <summary>Exact model name.</summary>
    [JsonPropertyName("name")] public required string Name { get; init; }
    /// <summary>Prompt protocol version.</summary>
    [JsonPropertyName("prompt_format")] public int? PromptFormat { get; init; }
    /// <summary>Fixed numeric or adaptive string order policy.</summary>
    [JsonPropertyName("orders")] public JsonNode? Orders { get; init; }
    /// <summary>Enabled media kinds.</summary>
    [JsonPropertyName("media")] public IReadOnlyList<string>? Media { get; init; }
    /// <summary>Temperature by primitive.</summary>
    [JsonPropertyName("temperature_per_prim")] public Dictionary<string, double>? TemperaturePerPrim { get; init; }
    /// <summary>Effective prompt layout, when reported.</summary>
    [JsonPropertyName("layout"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Layout { get; init; }
    /// <summary>Calibration warning, when reported.</summary>
    [JsonPropertyName("calibration_warning"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? CalibrationWarning { get; init; }
    /// <summary>Raw thinking default, available modes, limits and independent calibration identifier.</summary>
    [JsonPropertyName("think"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public JsonElement? Think { get; init; }
    /// <summary>Available policy strings; an empty inventory is meaningful.</summary>
    [JsonPropertyName("early_exit"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public IReadOnlyList<string>? EarlyExit { get; init; }
    /// <summary>Backend default policy, when heads are enabled.</summary>
    [JsonPropertyName("early_exit_default"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? EarlyExitDefault { get; init; }
    /// <summary>Native metadata.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Model discovery result.</summary>
public sealed class ModelsResponse
{
    /// <summary>Served models.</summary>
    [JsonPropertyName("models")] public required List<ModelMetadata> Models { get; init; }
    /// <summary>Named cascades, separate from the physical model inventory.</summary>
    [JsonPropertyName("cascades"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public IReadOnlyList<CascadeMetadata>? Cascades { get; init; }
    /// <summary>Future discovery fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Experimental decision on the existing noul or score probabilities.</summary>
public sealed class RuleDecision
{
    /// <summary>Selected outcome key.</summary>
    [JsonPropertyName("key")] public string? Key { get; init; }
    /// <summary>Zero-based index in the answer space.</summary>
    [JsonPropertyName("index")] public int? Index { get; init; }
    /// <summary>Rule method, for example argmax, threshold or round.</summary>
    [JsonPropertyName("method")] public string? Method { get; init; }
    /// <summary>Selected rule identifier.</summary>
    [JsonPropertyName("rule_id")] public string? RuleId { get; init; }
    /// <summary>Rule set identifier when a file was used.</summary>
    [JsonPropertyName("rules_id")] public string? RulesId { get; init; }
    /// <summary>Digest of the rule file when present.</summary>
    [JsonPropertyName("rules_sha256")] public string? RulesSha256 { get; init; }
    /// <summary>Probability of the selected key, which can differ from confidence.</summary>
    [JsonPropertyName("probability")] public double? Probability { get; init; }
    /// <summary>Certification status, e.g. map or none.</summary>
    [JsonPropertyName("certification")] public string? Certification { get; init; }
    /// <summary>Experimental feature marker.</summary>
    [JsonPropertyName("experimental")] public bool? Experimental { get; init; }
    /// <summary>Additional native fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Why an answer was given, skipped or refused.</summary>
public sealed class QuestionTrace
{
    /// <summary>Options or actions in order.</summary>
    [JsonPropertyName("candidates")] public IReadOnlyList<string>? Candidates { get; init; }
    /// <summary>Answer probabilities, when available.</summary>
    [JsonPropertyName("probabilities")] public IReadOnlyDictionary<string, double>? Probabilities { get; init; }
    /// <summary>Chosen option, set, action or tool.</summary>
    [JsonPropertyName("chosen")] public JsonElement? Chosen { get; init; }
    /// <summary>Applied confidence or label threshold.</summary>
    [JsonPropertyName("threshold")] public double? Threshold { get; init; }
    /// <summary>Threshold used by the answering cascade level.</summary>
    [JsonPropertyName("routing_threshold"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? RoutingThreshold { get; init; }
    /// <summary>answer, abstain, defer, act, select, skip or error.</summary>
    [JsonPropertyName("action")] public string? Action { get; init; }
    /// <summary>Server explanation.</summary>
    [JsonPropertyName("reason")] public string? Reason { get; init; }
    /// <summary>Additional native fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>GET /v1/capabilities for the default or requested model.</summary>
public sealed class CapabilitiesResponse
{
    /// <summary>Server version.</summary>
    [JsonPropertyName("version")] public string? Version { get; init; }
    /// <summary>Serving engine version, also retained in Extra for existing clients.</summary>
    [JsonIgnore]
    public string? EngineVersion => Extra?.TryGetValue("engine_version", out var value) == true &&
        value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    /// <summary>Selected model.</summary>
    [JsonPropertyName("model")] public string? Model { get; init; }
    /// <summary>Serving mode.</summary>
    [JsonPropertyName("mode")] public string? Mode { get; init; }
    /// <summary>Routing policy and limits for an alias.</summary>
    [JsonPropertyName("router"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public RouterCapabilities? Router { get; init; }
    /// <summary>Exposed HTTP routes.</summary>
    [JsonPropertyName("endpoints")] public IReadOnlyList<string>? Endpoints { get; init; }
    /// <summary>Native question types.</summary>
    [JsonPropertyName("question_types")] public IReadOnlyList<string>? QuestionTypes { get; init; }
    /// <summary>Types supported by the Decisions endpoint, when present.</summary>
    [JsonPropertyName("decisions_question_types")] public IReadOnlyList<string>? DecisionsQuestionTypes { get; init; }
    /// <summary>Option count bounds.</summary>
    [JsonPropertyName("options")] public IReadOnlyDictionary<string, int>? Options { get; init; }
    /// <summary>Request options supported by the model.</summary>
    [JsonPropertyName("request")] public RequestCapabilities? Request { get; init; }
    /// <summary>Server limits, including rank_max_candidates and context_tokens.</summary>
    [JsonPropertyName("limits")] public JsonElement? Limits { get; init; }
    /// <summary>State cache configuration.</summary>
    [JsonPropertyName("state_cache")] public JsonElement? StateCache { get; init; }
    /// <summary>Additional server or router fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}

/// <summary>Supported request fields. Empty lists indicate unavailable features.</summary>
public sealed class RequestCapabilities
{
    /// <summary>Prompt languages.</summary>
    [JsonPropertyName("lang")] public IReadOnlyList<string>? Lang { get; init; }
    /// <summary>Media kinds.</summary>
    [JsonPropertyName("media")] public IReadOnlyList<string>? Media { get; init; }
    /// <summary>Media transports such as base64 and multipart.</summary>
    [JsonPropertyName("media_upload")] public IReadOnlyList<string>? MediaUpload { get; init; }
    /// <summary>Image detail levels.</summary>
    [JsonPropertyName("detail")] public IReadOnlyList<string>? Detail { get; init; }
    /// <summary>Early exit policies.</summary>
    [JsonPropertyName("early_exit")] public IReadOnlyList<string>? EarlyExit { get; init; }
    /// <summary>Thinking modes.</summary>
    [JsonPropertyName("think")] public IReadOnlyList<string>? Think { get; init; }
    /// <summary>Whether evidence spans are available.</summary>
    [JsonPropertyName("evidence")] public bool? Evidence { get; init; }
    /// <summary>Calibrated coverage levels.</summary>
    [JsonPropertyName("coverage")] public IReadOnlyList<double>? Coverage { get; init; }
    /// <summary>Certified targets.</summary>
    [JsonPropertyName("max_error")] public IReadOnlyList<double>? MaxError { get; init; }
    /// <summary>Supported trace values.</summary>
    [JsonPropertyName("trace")] public IReadOnlyList<bool>? Trace { get; init; }
    /// <summary>Supported error modes.</summary>
    [JsonPropertyName("errors")] public IReadOnlyList<string>? Errors { get; init; }
    /// <summary>Additional native fields.</summary>
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }
}
