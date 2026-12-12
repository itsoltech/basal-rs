"""Wire types for POST /v1/basal. Question and criteria order is significant."""

from typing import Literal, NotRequired, TypedDict

# Python 3.11 syntax keeps these aliases usable on the minimum supported version.
JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
Calibration = Literal["validated", "unvalidated", "text"]
MultiObjective = Literal["threshold", "exact", "iou", "f1"]
QuestionType = Literal["choice", "noul", "score", "multi", "act", "tool", "rank"]
ErrorMode = Literal["request", "per_question"]
ConditionValue = JsonScalar
ChoiceContext = Literal["auto", "screen", "shortlist"]
RankOrder = Literal["state_first", "candidates_first"]


class RankCandidate(TypedDict):
    text: JsonValue
    key: NotRequired[str | int]
    group: NotRequired[str | None]


class RankEntry(TypedDict):
    key: str
    score: float
    choice: NotRequired[float]
    yes: NotRequired[float]


class Decision(TypedDict):
    key: str
    index: int
    method: str
    rule_id: str
    probability: float
    certification: str
    rules_id: NotRequired[str | None]
    rules_sha256: NotRequired[str | None]
    experimental: NotRequired[bool]


class Trace(TypedDict):
    action: Literal["answer", "abstain", "defer", "act", "select", "skip", "error"]
    reason: str
    candidates: NotRequired[list[str] | None]
    probabilities: NotRequired[dict[str, float] | None]
    chosen: NotRequired[JsonScalar | list[JsonScalar]]
    threshold: NotRequired[float | None]
    routing_threshold: NotRequired[float]


class MediaInput(TypedDict):
    type: Literal["image", "audio"]
    data: str


class MediaUsage(TypedDict):
    images: int
    audio: int
    media_tokens: int
    detail: Literal["default", "high"]


class ToolRanking(TypedDict):
    tool: str
    probability: float


class Question(TypedDict, total=False):
    """Native question fields; validation and calibration belong to the server."""

    type: QuestionType
    instructions: JsonValue
    criteria: dict[str, JsonValue] | list[JsonValue]
    levels: dict[str, JsonValue] | list[JsonValue]
    option_keys: Literal["show", "hide"]
    evidence: bool
    threshold: float
    min: int
    max: int
    base: Literal["noul", "choice"]
    costs: dict[str, float] | dict[str, dict[str, float]]
    defer_action: str
    max_error: float
    ask_if: dict[str, list[ConditionValue]]
    depends_on: list[str]
    coverage: float
    decision_rule: str
    objective: MultiObjective
    exclusive: list[str] | list[JsonScalar]
    fallback: JsonScalar
    fallback_threshold: float
    tools: list[dict[str, JsonValue]]
    extra: list[Literal["answer_directly", "ask_user", "none"]]
    rank: int
    description_chars: int
    multi: bool
    candidates: dict[str, JsonValue] | list[str | RankCandidate] | list[JsonValue]
    label: str
    list_title: str
    chunk: int
    top: int
    choice_instructions: str
    choice_context: ChoiceContext
    order: RankOrder
    prior: dict[str, float]
    limit: int


class DecisionRequest(TypedDict):
    state: JsonValue
    questions: dict[str, Question]
    model: NotRequired[str]
    errors: NotRequired[ErrorMode]
    trace: NotRequired[bool]
    think: NotRequired[Literal["off", "auto", "force"]]
    think_text: NotRequired[bool]
    early_exit: NotRequired[str | None]
    lang: NotRequired[Literal["pl", "en"]]
    media: NotRequired[list[MediaInput]]
    detail: NotRequired[Literal["default", "high"]]


class EvidenceSpan(TypedDict):
    text: str
    start: int
    end: int
    probability: float


class Answer(TypedDict):
    """Choice, multi and act preserve scalar option keys. JSON object keys are always strings."""

    type: QuestionType
    probabilities: NotRequired[dict[str, float] | None]
    confidence: NotRequired[float | None]
    choice: NotRequired[JsonScalar]
    noul: NotRequired[float]
    score: NotRequired[float]
    legend: NotRequired[dict[str, str]]
    selected: NotRequired[list[JsonScalar]]
    threshold: NotRequired[float]
    set_confidence: NotRequired[float]
    action: NotRequired[JsonScalar]
    answer: NotRequired[JsonScalar]
    expected_costs: NotRequired[dict[str, float]]
    calibration: NotRequired[Calibration]
    refused: NotRequired[JsonScalar]
    max_error: NotRequired[str]
    evidence: NotRequired[list[EvidenceSpan]]
    objective: NotRequired[MultiObjective]
    expected_score: NotRequired[float | None]
    constraints_applied: NotRequired[JsonValue]
    tool: NotRequired[str | None]
    tools: NotRequired[list[str]]
    call: NotRequired[bool]
    multi: NotRequired[bool]
    ranking: NotRequired[list[ToolRanking] | list[RankEntry]]
    deferred: NotRequired[bool]
    experimental: NotRequired[bool]
    top: NotRequired[str]
    candidates: NotRequired[int]
    requests: NotRequired[int]
    review: NotRequired[bool]
    coverage: NotRequired[float]
    coverage_note: NotRequired[str]
    answer_set: NotRequired[list[JsonScalar]]
    abstain: NotRequired[bool]
    # A cascade may return a candidate for a human even with HTTP 200.
    automated: NotRequired[bool]
    answered_by: NotRequired[Literal["first", "escalated", "fallback"]]
    level: NotRequired[int]
    model: NotRequired[str]
    routing_reason: NotRequired[str]
    decision: NotRequired[Decision]
    # Raw objects retain unknown nested fields; think calibration is a separate identifier.
    think: NotRequired[dict[str, JsonValue]]
    meta: NotRequired[dict[str, JsonValue]]


class ErrorAnswer(TypedDict):
    error: str
    code: str
    decision_rules_code: NotRequired[str]


class Usage(TypedDict):
    input_tokens: int
    output_tokens: int
    questions: NotRequired[int]
    branches: NotRequired[int]
    latency_ms: NotRequired[float]
    longest_prompt_tokens: NotRequired[int]
    second_order_branches: NotRequired[int]
    media: NotRequired[MediaUsage]
    lane: NotRequired[str]
    truncated: NotRequired[dict[str, JsonValue]]
    think_questions: NotRequired[int]
    reasoning_tokens: NotRequired[int]
    requests: NotRequired[int]
    cascade_calls: NotRequired[int]
    errors: NotRequired[list[str]]
    skipped: NotRequired[list[str]]


class CascadeStep(TypedDict):
    level: int
    model: str
    questions: int
    lane: str
    queue_ms: float | None
    compute_ms: float | None


class CascadeSummary(TypedDict):
    """Python router 3.0.5 sends only below and escalated. Native v1 always uses a list."""

    below: float | list[float]
    escalated: list[str]
    version: NotRequired[int]
    policy: NotRequired[str]
    signature_sha256: NotRequired[str]
    review_below: NotRequired[float]
    human: NotRequired[list[str]]
    steps: NotRequired[list[CascadeStep]]


class DecisionResponse(TypedDict):
    model: str
    answers: dict[str, Answer | ErrorAnswer | None]
    trace: NotRequired[dict[str, Trace]]
    usage: Usage
    cascade: NotRequired[CascadeSummary]


class ModelMetadata(TypedDict):
    name: str
    description: NotRequired[str]
    release_date: NotRequired[str]
    mode: NotRequired[str]
    early_exit: NotRequired[list[str]]
    early_exit_default: NotRequired[str]
    layout: NotRequired[str]
    calibration_warning: NotRequired[str]
    think: NotRequired[dict[str, JsonValue]]
    prompt_format: NotRequired[int]
    orders: NotRequired[JsonValue]
    temperature_per_prim: NotRequired[dict[str, float]]
    media: NotRequired[list[Literal["image", "audio"]]]


class CascadeMetadata(TypedDict):
    name: str
    routes: list[str]
    available: bool
    signature_sha256: str


class ModelsResponse(TypedDict):
    models: list[ModelMetadata]
    cascades: NotRequired[list[CascadeMetadata]]


class RequestCapabilities(TypedDict, total=False):
    lang: list[str]
    media: list[str]
    detail: list[str]
    media_upload: list[str]
    early_exit: list[str]
    think: list[str]
    evidence: bool
    coverage: list[float]
    max_error: list[float]
    trace: list[bool]
    errors: list[ErrorMode]


class CapabilityLimits(TypedDict, total=False):
    max_branches: int
    max_body_bytes: int
    max_response_bytes: int
    max_prompt_bytes: int
    max_requests: int
    request_timeout_s: float | None
    rank_max_candidates: int
    context_tokens: int | None
    max_depth: int
    decisions_max_questions: int
    response_cache: dict[str, JsonValue] | None


class RouterCapabilities(TypedDict):
    version: int
    policy: str
    levels: int
    available: bool
    signature_sha256: str
    deadline_ms: int
    max_questions: int


class CapabilitiesResponse(TypedDict, total=False):
    version: str
    engine_version: str
    model: str
    mode: str
    router: RouterCapabilities
    endpoints: list[str]
    question_types: list[str]
    decisions_question_types: list[str]
    options: dict[str, int]
    request: RequestCapabilities
    limits: CapabilityLimits
    state_cache: dict[str, JsonValue] | None
