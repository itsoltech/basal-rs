"""Typed, validated question factories. Wire dictionaries remain available separately."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Generic, Literal, Self, TypeVar, cast, overload

from .errors import BasalProtocolError
from .types import (
    Calibration, ChoiceContext, ConditionValue, Decision, DecisionResponse, EvidenceSpan,
    JsonValue, MultiObjective, Question as WireQuestion, RankCandidate, RankEntry, RankOrder,
    ToolRanking, Trace, Usage,
)

OptionKeys = Literal["show", "hide"]
AskIf = Mapping[str, Sequence[ConditionValue]]


@dataclass(frozen=True, slots=True, kw_only=True)
class _AnswerMetadata:
    review: bool | None = None
    trace: Trace | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _PlainAnswer(_AnswerMetadata):
    coverage: float | None = None
    answer_set: tuple[str, ...] | None = None
    coverage_note: str | None = None
    abstain: bool | None = None
    max_error: str | None = None


@dataclass(frozen=True, slots=True)
class QuestionError:
    """An individual failure returned with errors="per_question"."""

    error: str
    code: str
    decision_rules_code: str | None = None
    trace: Trace | None = None


@dataclass(frozen=True, slots=True)
class RankAnswer(_AnswerMetadata):
    ranking: tuple[RankEntry, ...]
    top: str
    candidates: int
    requests: int
    experimental: bool | None = None


@dataclass(frozen=True, slots=True)
class ChoiceAnswer(_PlainAnswer):
    choice: str
    confidence: float
    probabilities: dict[str, float]
    evidence: tuple[EvidenceSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class NoulAnswer(_PlainAnswer):
    noul: float
    confidence: float
    probabilities: dict[str, float]
    evidence: tuple[EvidenceSpan, ...] = ()
    decision: Decision | None = None


@dataclass(frozen=True, slots=True)
class ScoreAnswer(_PlainAnswer):
    score: float
    confidence: float
    legend: dict[str, str]
    probabilities: dict[str, float]
    evidence: tuple[EvidenceSpan, ...] = ()
    decision: Decision | None = None


@dataclass(frozen=True, slots=True)
class MultiAnswer(_AnswerMetadata):
    selected: tuple[str, ...]
    threshold: float | None
    set_confidence: float
    probabilities: dict[str, float]
    objective: MultiObjective | None = None
    expected_score: float | None = None
    constraints_applied: JsonValue = None


@dataclass(frozen=True, slots=True)
class ToolAnswer(_AnswerMetadata):
    call: bool
    probabilities: dict[str, float]
    tool: str | None = None
    confidence: float | None = None
    multi: bool = False
    tools: tuple[str, ...] = ()
    ranking: tuple[ToolRanking, ...] = ()
    selection: MultiAnswer | None = None
    deferred: bool | None = None
    refused: str | None = None
    max_error: str | None = None


@dataclass(frozen=True, slots=True)
class ActAnswer(_AnswerMetadata):
    action: str
    answer: str
    expected_costs: dict[str, float]
    confidence: float
    calibration: Calibration
    probabilities: dict[str, float]
    evidence: tuple[EvidenceSpan, ...] = ()
    refused: str | None = None
    max_error: str | None = None
    deferred: bool | None = None


TAnswer = TypeVar("TAnswer")
AnswerResult = ChoiceAnswer | NoulAnswer | ScoreAnswer | MultiAnswer | ActAnswer | ToolAnswer | RankAnswer | QuestionError | None
TSchema = TypeVar("TSchema", bound="Questions")
TSchema_co = TypeVar("TSchema_co", bound="Questions", covariant=True)


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _criteria(values: Mapping[str, str], minimum: int, maximum: int | None) -> dict[str, JsonValue]:
    if not isinstance(values, Mapping) or len(values) < minimum or (maximum is not None and len(values) > maximum):
        raise ValueError("invalid number of criteria")
    return {_text(key, "criterion key"): _text(value, "criterion description") for key, value in values.items()}


def _number(value: float, name: str, probability: bool = False) -> float:
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if probability and not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _is_upstream_cascade(summary: object) -> bool:
    # Router 3.0.5 sends exactly these fields. A single threshold is a scalar.
    if not isinstance(summary, dict) or summary.keys() != {"below", "escalated"}:
        return False
    escalated = summary["escalated"]
    if not isinstance(escalated, list) or not all(isinstance(key, str) for key in escalated):
        return False
    below = summary["below"]
    if isinstance(below, list) and len(below) < 2:
        return False
    thresholds = below if isinstance(below, list) else [below]
    return all(type(value) in (int, float) and 0 < value <= 1 for value in thresholds)


class QuestionSpec(Generic[TAnswer]):
    """Typed question. to_dict() returns a copy. Native review cascades require raw access."""

    def __init__(self, kind: str, instructions: str, fields: dict[str, JsonValue]):
        self._payload: dict[str, JsonValue] = {"type": kind, "instructions": _text(instructions, "instructions"), **fields}

    def to_dict(self) -> WireQuestion:
        return cast(WireQuestion, deepcopy(self._payload))

    @overload
    def __get__(self, instance: None, owner: type[Any] | None = None) -> Self: ...

    @overload
    def __get__(self, instance: Questions, owner: type[Any] | None = None) -> TAnswer | QuestionError | None: ...

    @overload
    def __get__(self, instance: object, owner: type[Any] | None = None) -> Self: ...

    def __get__(self, instance: object, owner: type[Any] | None = None) -> Self | TAnswer | QuestionError | None:
        # Non-data descriptor: validated answers stored under individual instance
        # keys shadow the definition. Reusing one definition never merges keys.
        # Outside a Questions schema, definitions remain ordinary values, also
        # when stored in namespace classes, instance fields or dataclasses.
        if not isinstance(instance, Questions):
            return self
        raise AttributeError("Question answers are populated by client.decide")

    def read(self, response: DecisionResponse, question_id: str) -> TAnswer | QuestionError | None:
        answers = response.get("answers", {})
        if question_id not in answers:
            raise BasalProtocolError("Basal returned a missing answer")
        answer = answers[question_id]
        if answer is None and (self._payload.get("ask_if") or question_id in response.get("usage", {}).get("skipped", [])):
            return None
        if not isinstance(answer, dict):
            raise BasalProtocolError("Basal returned an invalid answer")
        data = cast(dict[str, Any], answer)
        try:
            traces = response.get("trace")
            trace = traces.get(question_id) if isinstance(traces, dict) else None
            if "error" in data and "type" not in data:
                return QuestionError(_text(data["error"], "error"), _text(data["code"], "code"),
                                     _optional_text(data, "decision_rules_code"), trace)
            # read() also accepts an externally supplied response. It has no
            # trusted alias or policy digest against which to check a candidate.
            if (
                ("cascade" in response and not _is_upstream_cascade(response["cascade"]))
                or "cascade_calls" in response.get("usage", {})
                or "automated" in data
                or "routing_reason" in data
                or (isinstance(trace, dict) and "routing_threshold" in trace)
                or (
                    "abstain" in data
                    and "max_error" not in self._payload
                    and isinstance(response.get("model"), str)
                    and response["model"].startswith("cascade-")
                )
            ):
                raise BasalProtocolError("Check the raw cascade response before using an answer")
            kind = data["type"]
            if kind != self._payload["type"]:
                raise BasalProtocolError("Basal returned a mismatched answer")
            metadata: dict[str, Any] = {"trace": trace, "review": _optional_bool(data, "review")}
            if kind == "rank":
                return cast(TAnswer, _rank_answer(data, self._payload["candidates"], metadata))
            probabilities = data["probabilities"]
            if not isinstance(probabilities, dict) or not probabilities or any(not isinstance(k, str) for k in probabilities):
                raise ValueError("invalid probabilities")
            for value in probabilities.values():
                _number(value, "probability", True)
            spans = data.get("evidence", [])
            if not isinstance(spans, list):
                raise ValueError("invalid evidence")
            for span in spans:
                if not isinstance(span, dict) or not isinstance(span.get("text"), str):
                    raise ValueError("invalid span")
                for field in ("start", "end"):
                    if isinstance(span.get(field), bool) or not isinstance(span.get(field), int) or span[field] < 0:
                        raise ValueError("invalid offset")
                _number(span["probability"], "span probability", True)
            evidence = tuple(cast(list[EvidenceSpan], spans))
            if kind in ("choice", "noul", "score"):
                metadata.update(_plain_metadata(data))
            result: AnswerResult
            if kind == "choice":
                selected = _text(data["choice"], "choice")
                if selected not in cast(dict[str, JsonValue], self._payload["criteria"]):
                    raise ValueError("unknown choice")
                result = ChoiceAnswer(selected, _number(data["confidence"], "confidence", True), probabilities, evidence, **metadata)
            elif kind == "noul":
                result = NoulAnswer(_number(data["noul"], "noul", True), _number(data["confidence"], "confidence", True),
                                    probabilities, evidence, _decision(data), **metadata)
            elif kind == "score":
                legend = data["legend"]
                if not isinstance(legend, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in legend.items()):
                    raise ValueError("invalid legend")
                result = ScoreAnswer(_number(data["score"], "score"), _number(data["confidence"], "confidence", True),
                                     legend, probabilities, evidence, _decision(data), **metadata)
            elif kind == "multi":
                result = _selection(data, "selected", set(cast(dict[str, JsonValue], self._payload["criteria"])), self._payload.get("objective", "threshold"), **metadata)
            elif kind == "tool":
                if not isinstance(data.get("call"), bool):
                    raise ValueError("invalid tool call flag")
                is_multi = self._payload.get("multi", False)
                if not isinstance(data.get("multi", False), bool) or data.get("multi", False) != is_multi:
                    raise ValueError("mismatched tool selection mode")
                selection = _selection(data, "tools", set(probabilities), self._payload.get("objective", "threshold")) if is_multi else None
                selected_tool = data.get("tool")
                if not is_multi and (selected_tool is not None and selected_tool not in probabilities):
                    raise ValueError("unknown tool")
                if not is_multi and selected_tool is None and data.get("deferred") is not True:
                    raise ValueError("missing tool")
                ranking = data.get("ranking", [])
                if not isinstance(ranking, list):
                    raise ValueError("invalid ranking")
                for entry in ranking:
                    if not isinstance(entry, dict) or entry.get("tool") not in probabilities:
                        raise ValueError("invalid ranking entry")
                    _number(entry["probability"], "ranking probability", True)
                result = ToolAnswer(data["call"], probabilities, tool=selected_tool,
                    confidence=None if is_multi else _number(data["confidence"], "confidence", True),
                    multi=bool(is_multi), tools=selection.selected if selection else (), ranking=tuple(ranking),
                    selection=selection, deferred=_optional_bool(data, "deferred"),
                    refused=_optional_text(data, "refused"), max_error=_optional_text(data, "max_error"), **metadata)
            else:
                action = _text(data["action"], "action")
                if action not in cast(dict[str, JsonValue], self._payload["costs"]) or data["calibration"] not in ("validated", "unvalidated", "text"):
                    raise ValueError("invalid action or calibration")
                costs = data["expected_costs"]
                if not isinstance(costs, dict) or any(not isinstance(k, str) for k in costs):
                    raise ValueError("invalid expected costs")
                for value in costs.values():
                    _number(value, "expected cost")
                refused, max_error = data.get("refused"), data.get("max_error")
                if any(value is not None and not isinstance(value, str) for value in (refused, max_error)):
                    raise ValueError("invalid act metadata")
                result = ActAnswer(action, _text(data["answer"], "answer"), costs, _number(data["confidence"], "confidence", True), data["calibration"], probabilities, evidence, refused, max_error, _optional_bool(data, "deferred"), **metadata)
            return cast(TAnswer, result)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise BasalProtocolError("Basal returned an invalid typed answer") from error


def _optional_bool(data: dict[str, Any], key: str) -> bool | None:
    value = data.get(key)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"invalid {key}")
    return value


def _optional_text(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"invalid {key}")
    return value


def _plain_metadata(data: dict[str, Any]) -> dict[str, Any]:
    keys = data.get("answer_set")
    if keys is not None and (not isinstance(keys, list) or any(not isinstance(k, str) for k in keys)):
        raise ValueError("invalid answer_set")
    coverage = data.get("coverage")
    return {
        "coverage": None if coverage is None else _number(coverage, "coverage", True),
        "answer_set": None if keys is None else tuple(keys),
        "coverage_note": _optional_text(data, "coverage_note"),
        "abstain": _optional_bool(data, "abstain"),
        "max_error": _optional_text(data, "max_error"),
    }


def _decision(data: dict[str, Any]) -> Decision | None:
    decision = data.get("decision")
    if decision is None:
        return None
    if not isinstance(decision, dict) or decision.get("key") not in data["probabilities"]:
        raise ValueError("invalid decision key")
    if type(decision.get("index")) is not int or not 0 <= decision["index"] < len(data["probabilities"]):
        raise ValueError("invalid decision index")
    for key in ("method", "rule_id", "certification"):
        _text(decision[key], key)
    for key in ("rules_id", "rules_sha256"):
        _optional_text(decision, key)
    _optional_bool(decision, "experimental")
    _number(decision["probability"], "decision probability", True)
    return cast(Decision, decision)


def _rank_answer(data: dict[str, Any], candidates: JsonValue, metadata: dict[str, Any]) -> RankAnswer:
    keys = _candidate_keys(candidates)
    if type(data["candidates"]) is not int or data["candidates"] != len(keys):
        raise ValueError("invalid candidate count")
    if type(data["requests"]) is not int or data["requests"] < 1:
        raise ValueError("invalid request count")
    ranking = data["ranking"]
    if not isinstance(ranking, list) or not ranking:
        raise ValueError("invalid ranking")
    for entry in ranking:
        if not isinstance(entry, dict) or entry.get("key") not in keys:
            raise ValueError("invalid ranked candidate")
        keys.remove(entry["key"])
        if _number(entry["score"], "rank score") < 0:
            raise ValueError("negative rank score")
        for key in ("choice", "yes"):
            if key in entry:
                _number(entry[key], key, True)
    if data["top"] != ranking[0]["key"]:
        raise ValueError("top does not match the first ranked candidate")
    return RankAnswer(tuple(ranking), data["top"], data["candidates"], data["requests"],
                      _optional_bool(data, "experimental"), **metadata)


def _selection(data: dict[str, Any], field: str, keys: set[str], objective: JsonValue,
               *, trace: Trace | None = None, review: bool | None = None) -> MultiAnswer:
    labels = data[field]
    if not isinstance(labels, list) or any(not isinstance(k, str) or k not in keys for k in labels):
        raise ValueError("invalid selected labels")
    if objective == "threshold":
        threshold = _number(data["threshold"], "threshold", True)
        expected_score = None
    else:
        if objective not in ("exact", "iou", "f1") or data.get("objective") != objective:
            raise ValueError("invalid objective")
        threshold = None
        expected_score = None if data.get("expected_score") is None else _number(data["expected_score"], "expected_score", True)
    return MultiAnswer(tuple(labels), threshold, _number(data["set_confidence"], "set_confidence", True),
        data["probabilities"], cast(MultiObjective, objective), expected_score, data.get("constraints_applied"), trace=trace, review=review)


def _selection_options(keys: set[str] | None, *, objective: MultiObjective = "threshold", threshold: float | None = None,
        min: int | None = None, max: int | None = None, exclusive: Sequence[str] | None = None,
        fallback: str | None = None, fallback_threshold: float | None = None) -> dict[str, JsonValue]:
    if objective not in ("threshold", "exact", "iou", "f1"):
        raise ValueError("invalid multi objective")
    fields: dict[str, JsonValue] = {}
    if objective != "threshold":
        fields["objective"] = objective
    if threshold is not None:
        if objective != "threshold":
            raise ValueError("threshold applies only to objective threshold")
        fields["threshold"] = _number(threshold, "threshold", True)
    for name, value in (("min", min), ("max", max)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid {name}")
            fields[name] = value
    if objective != "threshold" and min is not None and max is not None and min > max:
        raise ValueError("min exceeds max")
    if exclusive is not None:
        if isinstance(exclusive, str):
            raise ValueError("exclusive must be a sequence of keys")
        fields["exclusive"] = [_text(key, "exclusive key") for key in exclusive]
        if keys is not None and any(key not in keys for key in exclusive):
            raise ValueError("unknown exclusive key")
    if fallback is not None:
        fields["fallback"] = _text(fallback, "fallback")
        if keys is not None and fallback not in keys:
            raise ValueError("unknown fallback")
    if keys is not None and min is not None:
        together = keys.difference(exclusive or ())
        if fallback is not None:
            together.discard(fallback)
        if min > len(together):
            raise ValueError("min exceeds labels selectable together")
    if fallback_threshold is not None:
        if fallback is None:
            raise ValueError("fallback_threshold requires fallback")
        fields["fallback_threshold"] = _number(fallback_threshold, "fallback_threshold", True)
    return fields


def _display(evidence: bool, option_keys: OptionKeys) -> dict[str, JsonValue]:
    if not isinstance(evidence, bool) or option_keys not in ("show", "hide"):
        raise ValueError("invalid evidence or option_keys")
    fields: dict[str, JsonValue] = {}
    if evidence:
        fields["evidence"] = True
    if option_keys != "show":
        fields["option_keys"] = option_keys
    return fields


def _conditions(ask_if: AskIf | None, depends_on: Sequence[str] | None) -> dict[str, JsonValue]:
    # The server resolves names, possible answers and cycles across the complete request.
    fields: dict[str, JsonValue] = {}
    if ask_if is not None:
        if not isinstance(ask_if, Mapping):
            raise ValueError("ask_if must map question names to answer lists")
        conditions: dict[str, JsonValue] = {}
        for name, values in ask_if.items():
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
                raise ValueError("ask_if requires nonempty answer lists")
            for value in values:
                if isinstance(value, float):
                    _number(value, "ask_if value")
                elif value is not None and not isinstance(value, (str, int)):
                    raise ValueError("ask_if values must be JSON scalars")
            conditions[_text(name, "ask_if question")] = list(values)
        fields["ask_if"] = conditions
    if depends_on is not None:
        if isinstance(depends_on, (str, bytes)) or not isinstance(depends_on, Sequence):
            raise ValueError("depends_on must be a sequence of question names")
        fields["depends_on"] = [_text(name, "depends_on question") for name in depends_on]
    return fields


def _limits(coverage: float | None, max_error: float | None, decision_rule: str | None = None) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {}
    for key, value in (("coverage", coverage), ("max_error", max_error)):
        if value is not None:
            if not 0 < _number(value, key) < 1:
                raise ValueError(f"{key} must be strictly between 0 and 1")
            fields[key] = value
    if decision_rule is not None:
        fields["decision_rule"] = _text(decision_rule, "decision_rule")
    return fields


class ChoiceQuestion(QuestionSpec[ChoiceAnswer]):
    def __init__(self, instructions: str, criteria: Mapping[str, str], *, evidence: bool = False,
                 option_keys: OptionKeys = "show", coverage: float | None = None, max_error: float | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        super().__init__("choice", instructions, {
            "criteria": _criteria(criteria, 2, 255), **_display(evidence, option_keys),
            **_limits(coverage, max_error), **_conditions(ask_if, depends_on),
        })


class NoulQuestion(QuestionSpec[NoulAnswer]):
    def __init__(self, instructions: str, *, criteria: Mapping[str, str] | None = None,
                 evidence: bool = False, coverage: float | None = None,
                 max_error: float | None = None, decision_rule: str | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        fields = {
            **_display(evidence, "show"), **_limits(coverage, max_error, decision_rule),
            **_conditions(ask_if, depends_on),
        }
        if criteria is not None:
            descriptions = _criteria(criteria, 0, 2)
            if not descriptions.keys() <= {"true", "false"}:
                raise ValueError("noul criteria may only describe 'true' and 'false'")
            fields["criteria"] = descriptions
        super().__init__("noul", instructions, fields)


class ScoreQuestion(QuestionSpec[ScoreAnswer]):
    def __init__(self, instructions: str, levels: Sequence[str], *, evidence: bool = False,
                 coverage: float | None = None, max_error: float | None = None, decision_rule: str | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        if isinstance(levels, str) or not 2 <= len(levels) <= 255:
            raise ValueError("score requires 2–255 ordered levels")
        super().__init__("score", instructions, {
            "criteria": [_text(value, "level") for value in levels], **_display(evidence, "show"),
            **_limits(coverage, max_error, decision_rule), **_conditions(ask_if, depends_on),
        })


class MultiQuestion(QuestionSpec[MultiAnswer]):
    def __init__(self, instructions: str, criteria: Mapping[str, str], *, threshold: float | None = None,
                 min: int | None = None, max: int | None = None, objective: MultiObjective = "threshold",
                 exclusive: Sequence[str] | None = None, fallback: str | None = None, fallback_threshold: float | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        fields: dict[str, JsonValue] = {"criteria": _criteria(criteria, 1, None)}
        fields.update(_selection_options(set(criteria), objective=objective, threshold=threshold, min=min, max=max,
            exclusive=exclusive, fallback=fallback, fallback_threshold=fallback_threshold))
        fields.update(_conditions(ask_if, depends_on))
        super().__init__("multi", instructions, fields)


class ToolQuestion(QuestionSpec[ToolAnswer]):
    """Select tools without executing them. description_chars=0 disables server-side description truncation."""

    def __init__(self, instructions: str, tools: Sequence[Mapping[str, JsonValue]], *,
                 extra: Sequence[Literal["answer_directly", "ask_user", "none"]] | None = None, rank: int | None = None,
                 multi: bool = False, max_error: float | None = None, objective: MultiObjective = "threshold",
                 threshold: float | None = None, min: int | None = None, max: int | None = None,
                 exclusive: Sequence[str] | None = None, fallback: str | None = None, fallback_threshold: float | None = None,
                 description_chars: int | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        if isinstance(tools, (str, bytes)) or not all(isinstance(item, Mapping) for item in tools):
            raise ValueError("tools must contain definition objects")
        if not isinstance(multi, bool):
            raise ValueError("multi must be boolean")
        if multi and max_error is not None:
            raise ValueError("max_error requires single-tool selection")
        fields: dict[str, JsonValue] = {"tools": [deepcopy(dict(item)) for item in tools]}
        if description_chars is not None:
            if isinstance(description_chars, bool) or not isinstance(description_chars, int) or description_chars < 0:
                raise ValueError("description_chars must be a non-negative integer")
            fields["description_chars"] = description_chars
        # Omitted extras keep the server default: all non-tool choices for a single tool, none for multi.
        if extra is not None:
            if isinstance(extra, str) or any(item not in ("answer_directly", "ask_user", "none") for item in extra):
                raise ValueError("invalid extra tool option")
            fields["extra"] = list(extra)
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
                raise ValueError("rank must be a positive integer")
            fields["rank"] = rank
        fields.update(_limits(None, max_error))
        selection = _selection_options(None, objective=objective, threshold=threshold, min=min, max=max,
            exclusive=exclusive, fallback=fallback, fallback_threshold=fallback_threshold)
        if selection and not multi:
            raise ValueError("selection options require multi=True")
        if multi:
            fields["multi"] = True
            fields.update(selection)
        fields.update(_conditions(ask_if, depends_on))
        super().__init__("tool", instructions, fields)


class ActQuestion(QuestionSpec[ActAnswer]):
    def __init__(self, instructions: str, costs: Mapping[str, Mapping[str, float]], *,
                 criteria: Mapping[str, str] | None = None, evidence: bool = False,
                 defer_action: str | None = None, max_error: float | None = None,
                 ask_if: AskIf | None = None, depends_on: Sequence[str] | None = None):
        outcomes = set(criteria) if criteria is not None else {"true", "false"}
        fields: dict[str, JsonValue] = _display(evidence, "show")
        if criteria is not None:
            fields["criteria"] = _criteria(criteria, 2, 255)
        if not costs:
            raise ValueError("act requires a nonempty cost matrix")
        matrix: dict[str, JsonValue] = {}
        for action, row in costs.items():
            if not isinstance(row, Mapping) or set(row) != outcomes:
                raise ValueError("each cost row must cover every outcome exactly")
            matrix[_text(action, "action")] = {key: _number(value, "cost") for key, value in row.items()}
        fields["costs"] = matrix
        if defer_action is not None:
            if defer_action not in costs:
                raise ValueError("defer_action must identify a cost row")
            fields["defer_action"] = defer_action
        fields.update(_limits(None, max_error))
        fields.update(_conditions(ask_if, depends_on))
        super().__init__("act", instructions, fields)


def _candidate_keys(candidates: JsonValue) -> set[str]:
    if isinstance(candidates, dict):
        if any(not isinstance(key, str) for key in candidates):
            raise ValueError("candidate keys must be strings")
        return set(candidates)
    if not isinstance(candidates, list):
        raise ValueError("invalid candidates")
    keys: set[str] = set()
    for i, candidate in enumerate(candidates):
        if isinstance(candidate, dict):
            if "text" not in candidate:
                raise ValueError("a candidate object requires text")
            key = str(candidate.get("key", i))
        else:
            key = str(i)
        if key in keys:
            raise ValueError("candidate keys must be unique")
        keys.add(key)
    return keys


class RankQuestion(QuestionSpec[RankAnswer]):
    """Experimental candidate ranking. The server applies its model and request limits."""

    def __init__(self, instructions: str, candidates: Mapping[str, JsonValue] | Sequence[str | RankCandidate], *,
                 label: str | None = None, list_title: str | None = None, chunk: int | None = None,
                 top: int | None = None, choice_instructions: str | None = None,
                 choice_context: ChoiceContext | None = None, order: RankOrder | None = None,
                 prior: Mapping[str, float] | None = None, limit: int | None = None):
        if "{candidate}" not in _text(instructions, "instructions"):
            raise ValueError("rank instructions must contain {candidate}")
        if not candidates or isinstance(candidates, (str, bytes)) or not isinstance(candidates, (Mapping, Sequence)):
            raise ValueError("rank requires a nonempty candidate mapping or sequence")
        items: JsonValue = deepcopy(dict(candidates)) if isinstance(candidates, Mapping) else deepcopy(
            cast(list[JsonValue], list(candidates)))
        keys = _candidate_keys(items)
        fields: dict[str, JsonValue] = {"candidates": items}
        for key, value in (("label", label), ("list_title", list_title), ("choice_instructions", choice_instructions)):
            if value is not None:
                fields[key] = _text(value, key)
        for key, count in (("chunk", chunk), ("top", top), ("limit", limit)):
            if count is not None:
                if type(count) is not int or count < 0:
                    raise ValueError(f"{key} must be a non-negative integer")
                fields[key] = count
        if chunk is not None and chunk > 1000:
            raise ValueError("chunk must be at most 1000")
        if top is not None and (top == 1 or top > 255):
            raise ValueError("top must be 0 or 2–255")
        if limit == 0:
            raise ValueError("limit must be positive")
        if choice_context is not None:
            if choice_context not in ("auto", "screen", "shortlist"):
                raise ValueError("invalid choice_context")
            fields["choice_context"] = choice_context
        if order is not None:
            if order not in ("state_first", "candidates_first"):
                raise ValueError("invalid order")
            fields["order"] = order
        if prior is not None:
            if not isinstance(prior, Mapping) or any(key not in keys for key in prior):
                raise ValueError("prior must map candidate keys to weights")
            if any(_number(value, "prior weight") < 0 for value in prior.values()):
                raise ValueError("prior weights must be non-negative")
            fields["prior"] = dict(prior)
        super().__init__("rank", instructions, fields)


# Factories and constructors share exactly the same typed signatures.
choice = ChoiceQuestion
noul = NoulQuestion
score = ScoreQuestion
multi = MultiQuestion
act = ActQuestion
tool = ToolQuestion
rank = RankQuestion
QuestionSet = Mapping[str, QuestionSpec[Any]]


class Questions:
    """Declare questions as class fields; pass the class itself to client.decide.

    The returned response.answers is an instance with inferred answer fields.
    Definitions may be reused or inherited. Constructors are not called when
    populating responses; use this class as a declarative schema.
    """

    def __new__(cls) -> Self:
        raise TypeError("Pass the Questions class to client.decide instead of constructing it")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Question answers are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Question answers are read-only")


def schema_questions(schema: type[Questions]) -> dict[str, QuestionSpec[Any]]:
    """Snapshot effective definitions in declaration order, respecting Python MRO."""
    if not issubclass(schema, Questions):
        raise TypeError("expected a Questions subclass")
    members: dict[str, Any] = {}
    for base in reversed(schema.__mro__):
        members.update(vars(base))
    fields: dict[str, QuestionSpec[Any]] = {}
    for name, value in members.items():
        if isinstance(value, QuestionSpec):
            if name.startswith("_"):
                raise ValueError("Schema question names must not start with an underscore")
            fields[name] = value
    return fields


def build_questions(questions: QuestionSet) -> dict[str, WireQuestion]:
    if not questions:
        raise ValueError("questions must not be empty")
    result: dict[str, WireQuestion] = {}
    for key, question in questions.items():
        _text(key, "question ID")
        if not isinstance(question, (ChoiceQuestion, NoulQuestion, ScoreQuestion, MultiQuestion,
                                     ActQuestion, ToolQuestion, RankQuestion)):
            raise TypeError("questions must contain typed question specs")
        result[key] = question.to_dict()
    return result


class _DecisionResponseBase:
    def __init__(self, raw: DecisionResponse):
        if not isinstance(raw.get("model"), str) or not raw.get("model") or not isinstance(raw.get("usage"), dict) or not isinstance(raw.get("answers"), dict):
            raise BasalProtocolError("Invalid decision envelope")
        for name in ("input_tokens", "output_tokens"):
            value = raw["usage"].get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise BasalProtocolError("Invalid usage field")
        for key in ("errors", "skipped"):
            names = raw["usage"].get(key, [])
            if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
                raise BasalProtocolError("Invalid usage question names")
        trace = raw.get("trace")
        if trace is not None and (not isinstance(trace, dict) or any(
            not isinstance(item, dict) or not isinstance(item.get("action"), str)
            or not isinstance(item.get("reason"), str) for item in trace.values()
        )):
            raise BasalProtocolError("Invalid trace")
        self.trace = trace
        self.model: str = raw["model"]
        self.usage: Usage = raw["usage"]
        self.raw = raw


class TypedDecisionResponse(_DecisionResponseBase):
    """Checked answers from a dictionary request, indexed by their request keys.

    A Questions class narrows the successful type for each field. Both forms
    can return None for a skipped question or QuestionError for a failure.
    """

    def __init__(self, raw: DecisionResponse, questions: QuestionSet):
        super().__init__(raw)
        self.answers: Mapping[str, AnswerResult] = MappingProxyType({
            name: question.read(raw, name) for name, question in questions.items()
        })

    def answer(self, key: str) -> AnswerResult:
        """Retrieve by request key; an unknown key raises KeyError."""
        return self.answers[key]


class SchemaDecisionResponse(_DecisionResponseBase, Generic[TSchema_co]):
    """Checked response with the named answer fields inferred from its schema."""

    def __init__(self, raw: DecisionResponse, schema: type[TSchema_co], questions: QuestionSet):
        super().__init__(raw)
        parsed = {name: question.read(raw, name) for name, question in questions.items()}
        # Populate only after all answers pass validation, bypassing user
        # constructors. Instance attributes shadow non-data question descriptors.
        self._answers = object.__new__(schema)
        vars(self._answers).update(parsed)

    @property
    def answers(self) -> TSchema_co:
        """Read-only schema instance with each field's inferred answer type."""
        return self._answers
