//! TypeSafe System One request: structural validation (independent of the backend) and conversion of questions into
//! readout items (port of upstream `server.to_items` / `named_options`, with the deviations listed in
//! docs/SYSTEM_ONE.md). Capability limits of a backend are checked separately in [`check_capability`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexSet;
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::prompt::{lang_of, Lang, PromptFormat, MAX_OPTIONS};
use crate::pyjson::{dumps, float_repr, text};
use crate::sets::Objective;
use crate::trace::{quote, repr};

pub(crate) const FACTS_REMOVED: &str = r#"the "facts" option was removed in basal 3.0.5; compute derived values in your application and include them in state"#;

/// System One documents up to 255 choice options.
pub const MAX_CHOICE_OPTIONS: usize = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QType {
    Choice,
    Noul,
    Score,
    /// basal-1.5 extension: one yes/no branch per label, the labels whose P(yes) passes a threshold.
    Multi,
    /// basal-1.5 extension: a choice or yes/no readout followed by the minimum expected cost action.
    Act,
    /// Upstream tool definitions read as a choice or a set of yes/no branches.
    Tool,
}

impl QType {
    pub fn as_str(self) -> &'static str {
        match self {
            QType::Choice => "choice",
            QType::Noul => "noul",
            QType::Score => "score",
            QType::Multi => "multi",
            QType::Act => "act",
            QType::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "choice" => Some(QType::Choice),
            "noul" => Some(QType::Noul),
            "score" => Some(QType::Score),
            "multi" => Some(QType::Multi),
            "act" => Some(QType::Act),
            "tool" => Some(QType::Tool),
            _ => None,
        }
    }
}

/// `multi`: labels (shown texts) in key order and the selection rule.
#[derive(Clone, Debug, Serialize)]
pub struct MultiSpec {
    pub labels: Vec<String>,
    pub threshold: f64,
    pub max: Option<i64>,
    pub min: Option<i64>,
    pub rules: crate::sets::Rules,
}

/// One full-form action, with (outcome index, cost) pairs in the row's original summation order.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct CostRow {
    pub action: String,
    pub costs: Vec<(usize, f64)>,
}

/// Keep the short form implicit even when a plan clones its readout item.
#[derive(Clone, Debug, Serialize)]
pub(crate) enum ActCosts {
    Short { wrong: f64, defer: Option<f64> },
    Full(Vec<CostRow>),
}

/// `act`: costs, defer action and certified error target. The planner fills `threshold` and `calibrated`
/// from the model's CALIBRATION.json. Every non-null `max_error` has a validated defer action.
#[derive(Clone, Debug, Serialize)]
pub struct ActSpec {
    pub base: QType,
    pub(crate) costs: ActCosts,
    pub defer: Option<String>,
    /// Python `str()` of the requested `max_error` (the key of CALIBRATION.json thresholds)
    pub max_error: Option<String>,
    pub hide: bool,
    pub threshold: Option<f64>,
    pub calibrated: bool,
}

/// Type-specific part of an item.
#[derive(Clone, Debug, Default, Serialize)]
pub enum Ext {
    #[default]
    None,
    Multi(MultiSpec),
    Act(ActSpec),
    Tool(crate::tools::ToolSpec),
}

/// Request and answer conventions of an endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    /// TypeSafe System One: strict schema, TypeSafe answer objects and confidence (`/v1/systemone`).
    #[default]
    TypeSafe,
    /// Upstream basal `Server.decide` (`/v1/basal`): its lenient parsing (`to_items`), answer objects
    /// (`confidence = max(p)`, noul with probabilities, score legend of shown option texts).
    Upstream,
}

/// One validation problem, in the shape of TypeSafe `ValidationError` (`type`, `loc`, `msg`, `input`, `ctx`; the
/// pydantic error of the TypeSafe API, docs/SYSTEM_ONE.md).
#[derive(Clone, Debug, Serialize)]
pub struct FieldError {
    #[serde(rename = "type")]
    pub kind: String,
    pub loc: Vec<Value>,
    pub msg: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx: Option<Value>,
}

impl FieldError {
    pub fn new(loc: Vec<Value>, msg: impl Into<String>, kind: &str) -> Self {
        FieldError { kind: kind.into(), loc, msg: msg.into(), input: None, ctx: None }
    }

    fn input(mut self, v: &Value) -> Self {
        self.input = Some(v.clone());
        self
    }

    fn ctx(mut self, v: Value) -> Self {
        self.ctx = Some(v);
        self
    }
}

#[derive(Debug)]
pub enum DecideError {
    /// The request does not satisfy the System One schema (HTTP 422).
    Validation(Vec<FieldError>),
    /// A schema-valid request the TypeSafe API refuses (HTTP 400): the value of its `detail`, a message or
    /// `{"error_type": "api_usage_error", "message": ...}`.
    Usage(Value),
    /// Valid request that this runtime/backend cannot answer yet (explicit, never a silent fallback).
    Unsupported(Vec<FieldError>),
    Internal(anyhow::Error),
}

impl std::fmt::Display for DecideError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecideError::Validation(e) => write!(f, "validation error: {}", serde_json::to_string(e).unwrap()),
            DecideError::Usage(d) => write!(f, "invalid request: {d}"),
            DecideError::Unsupported(e) => write!(f, "unsupported: {}", serde_json::to_string(e).unwrap()),
            DecideError::Internal(e) => write!(f, "internal error: {e:#}"),
        }
    }
}

/// `{"error_type": "api_usage_error", "message": ...}`, the `detail` of TypeSafe's 400 answers about the request
/// as a whole (unknown model, unknown question type).
pub fn api_usage_error(message: impl Into<String>) -> DecideError {
    DecideError::Usage(json!({"error_type": "api_usage_error", "message": message.into()}))
}

impl std::error::Error for DecideError {}

impl From<anyhow::Error> for DecideError {
    fn from(e: anyhow::Error) -> Self {
        DecideError::Internal(e)
    }
}

impl DecideError {
    /// Public Basal error. HTTP attaches a request ID for internal failures.
    pub fn to_upstream_json(&self) -> Value {
        let msg = match self {
            DecideError::Validation(fields) | DecideError::Unsupported(fields) => {
                fields.first().map_or("invalid request", |f| f.msg.as_str())
            }
            DecideError::Usage(Value::String(s)) => s,
            DecideError::Usage(d) => d.get("message").and_then(Value::as_str).unwrap_or("invalid request"),
            DecideError::Internal(_) => return json!({"error":"internal server error","code":"INTERNAL_ERROR"}),
        };
        let mut body = json!({"error":msg, "code":"INVALID_REQUEST",
            "detail":[{"loc":["body"],"msg":msg,"type":"value_error"}]});
        if let DecideError::Validation(fields) = self {
            if let Some(code) = fields.first().and_then(|f| f.ctx.as_ref()?.get("decision_rules_code")) {
                body["decision_rules_code"] = code.clone();
            }
        }
        body
    }

    pub fn to_json(&self) -> Value {
        match self {
            DecideError::Validation(d) => json!({"detail": d}),
            DecideError::Usage(d) => json!({"detail": d}),
            DecideError::Unsupported(d) => json!({"error": "unsupported", "detail": d}),
            DecideError::Internal(e) => json!({"error": "internal", "detail": format!("{e:#}")}),
        }
    }
}

/// One question prepared for the letter readout.
#[derive(Clone, Debug, Serialize)]
pub struct Item {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: QType,
    /// Canonical JSON object keys of probabilities, in option order.
    pub keys: Vec<String>,
    /// Original list keys for scalar answers, in the same order and count as keys. Absent for string-only keys.
    #[serde(skip)]
    pub scalar_keys: Option<Arc<[Value]>>,
    /// Option texts shown to the model, in canonical order.
    pub options: Vec<String>,
    /// Original JSON values of score levels (legend); empty for other types.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub legend: Vec<Value>,
    pub state: String,
    pub question: String,
    pub lang: Lang,
    #[serde(skip)]
    pub ext: Ext,
    /// `"evidence"` requested (truthy): return the supporting spans of the state.
    #[serde(skip)]
    pub evidence: bool,
    /// Upstream dialect: the question type has no calibration temperature (an unknown type read as choice).
    #[serde(skip)]
    pub uncalibrated: bool,
    #[serde(skip)]
    pub prompt_format: PromptFormat,
}

impl Item {
    pub(crate) fn answer_key(&self, index: usize) -> Value {
        self.scalar_keys.as_deref().map_or_else(|| Value::String(self.keys[index].clone()), |keys| keys[index].clone())
    }

    pub fn multi_spec(&self) -> Option<&MultiSpec> {
        match &self.ext {
            Ext::Multi(m) => Some(m),
            Ext::Tool(t) => t.multi.as_ref(),
            _ => None,
        }
    }
    pub fn multi_spec_mut(&mut self) -> Option<&mut MultiSpec> {
        match &mut self.ext {
            Ext::Multi(m) => Some(m),
            Ext::Tool(t) => t.multi.as_mut(),
            _ => None,
        }
    }
    /// Calibration key of the item's readout: `act` uses its base type, a `multi` branch is a yes/no question.
    pub fn temp_kind(&self) -> QType {
        match &self.ext {
            Ext::Act(a) => a.base,
            Ext::Multi(_) => QType::Noul,
            Ext::Tool(t) => crate::tools::calibration_kind(t),
            Ext::None => self.kind,
        }
    }
}

/// Question text of the yes/no branch of a `multi` label (upstream `MULTI_Q`).
pub fn multi_question(lang: Lang, instructions: &str, label: &str) -> String {
    match lang {
        Lang::Pl => format!("{instructions}\nCzy dotyczy: \u{201e}{label}\u{201d}?"),
        Lang::En => format!("{instructions}\nDoes this apply: \"{label}\"?"),
    }
}

impl Serialize for Lang {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

pub struct ParsedRequest {
    pub model: String,
    pub items: Vec<Item>,
}

fn loc(path: &[&str]) -> Vec<Value> {
    std::iter::once("body").chain(path.iter().copied()).map(|s| Value::String(s.to_string())).collect()
}

fn err(path: &[&str], msg: impl Into<String>, kind: &str) -> FieldError {
    FieldError::new(loc(path), msg, kind)
}

pub(crate) fn qerr(name: &str, rest: &[&str], msg: impl Into<String>, kind: &str) -> FieldError {
    let path: Vec<&str> = ["questions", name].into_iter().chain(rest.iter().copied()).collect();
    err(&path, msg, kind)
}

/// `["body", "questions", name, rest...]`; [`question`] adds the question type after the name, as the TypeSafe API
/// (a pydantic discriminated union) reports it.
fn qloc(name: &str, rest: &[Value]) -> Vec<Value> {
    ["body", "questions", name].into_iter().map(Value::from).chain(rest.iter().cloned()).collect()
}

/// `Field required` of a missing field of `parent`.
fn missing(loc: Vec<Value>, parent: &Value) -> FieldError {
    FieldError::new(loc, "Field required", "missing").input(parent)
}

/// The errors of a value that is none of string, object and array (the description type of System One: one per
/// member of the union, as pydantic reports them).
fn union_errs(loc: Vec<Value>, input: &Value) -> Vec<FieldError> {
    [
        ("str", "string_type", "Input should be a valid string"),
        ("dict[any,any]", "dict_type", "Input should be a valid dictionary"),
        ("list[any]", "list_type", "Input should be a valid list"),
    ]
    .into_iter()
    .map(|(member, kind, msg)| {
        let mut l = loc.clone();
        l.push(member.into());
        FieldError::new(l, msg, kind).input(input)
    })
    .collect()
}

/// pydantic `too_short` of an empty list or object.
fn too_short(loc: Vec<Value>, input: &Value) -> FieldError {
    let what = if input.is_array() { "List" } else { "Dictionary" };
    FieldError::new(loc, format!("{what} should have at least 1 item after validation, not 0"), "too_short")
        .input(input)
        .ctx(json!({"field_type": what, "min_length": 1, "actual_length": 0}))
}

/// Kind of an error the TypeSafe API answers with 400 instead of 422 (its `detail` is in `input`); it is reported
/// only when the request has no schema error.
const USAGE: &str = "api_usage";

/// A 400 answer of the TypeSafe API: `detail` is a message or an `api_usage_error` object.
fn usage(detail: Value) -> FieldError {
    FieldError::new(vec![], "", USAGE).input(&detail)
}

/// Python truthiness of an optional JSON value (`q.get("evidence")`).
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// String, object or array (and null when `allow_null`): the "description" type of System One.
fn is_description(v: &Value, allow_null: bool) -> bool {
    matches!(v, Value::String(_) | Value::Object(_) | Value::Array(_)) || (allow_null && v.is_null())
}

/// upstream `named_options`: option texts for `{key: description}`.
fn named_options(crit: &Map<String, Value>, hide: bool) -> (Vec<String>, Vec<String>) {
    let mut shown: Vec<_> = crit.iter().map(|(k, v)| if v.is_null() { k.clone() } else { text(v) }).collect();
    let mut include = vec![!hide; crit.len()];
    if hide {
        // A bare key can also duplicate another option's description.
        let mut seen = HashMap::with_capacity(shown.len());
        for (i, label) in shown.iter().enumerate() {
            if let Some(first) = seen.insert(label, i) {
                include[first] = true;
                include[i] = true;
            }
        }
    }
    for (((k, v), label), include) in crit.iter().zip(&mut shown).zip(include) {
        if include && !v.is_null() {
            *label = format!("{k}: {label}");
        }
    }
    (crit.keys().cloned().collect(), shown)
}

/// List keys must be distinct both in JSON objects and as Python dictionary keys. Only integral
/// floats and booleans need an extra comparison with integers. Never round a large integer to f64.
fn listed_options(name: &str, values: &[Value]) -> Built {
    let invalid = |i: usize, why: String| {
        vec![qerr(name, &["criteria", &i.to_string()], format!("question {}: {why}", quote(name)), "value_error")]
    };
    let mut keys = IndexSet::with_capacity(values.len());
    let mut integers = HashMap::new();
    let mut mixed = false;
    for (i, value) in values.iter().enumerate() {
        let integer = match value {
            Value::Array(_) | Value::Object(_) => {
                let why = "an option key in a list must be a string or a number, not an object or a list; \
                           give an option's description as criteria {key: description}";
                return Err(invalid(i, why.into()));
            }
            Value::Number(n) if n.as_str().contains(['.', 'e', 'E']) => {
                let f =
                    n.as_f64().ok_or_else(|| invalid(i, "an option key must be a string or a finite number".into()))?;
                (f.fract() == 0.0).then(|| if f == 0.0 { "0".into() } else { format!("{f:.0}") })
            }
            Value::Number(_) => Some(text(value)),
            Value::Bool(v) => Some(u8::from(*v).to_string()),
            _ => None,
        };
        let (first, unique) = keys.insert_full(text(value));
        let collision = if unique { integer.and_then(|key| integers.insert(key, i)) } else { Some(first) };
        if let Some(first) = collision {
            let why = format!(
                "the option keys {} and {} are one key of the answer; give each option its own key",
                dumps(&values[first]),
                dumps(value)
            );
            return Err(invalid(i, why));
        }
        mixed |= !value.is_string();
    }
    let keys: Vec<_> = keys.into_iter().collect();
    let scalar_keys = mixed.then(|| Arc::from(values));
    Ok((keys.clone(), keys, vec![], scalar_keys))
}

/// Estimated prompt expansion, checked before state/branch cloning. Servers can use it for admission.
pub fn prepared_input_bytes(body: &Value) -> Result<usize, DecideError> {
    crate::budget::prepared_input_bytes(body)
}

/// Validate a System One request body and build readout items. All schema errors are collected.
pub fn parse_request(body: &Value) -> Result<ParsedRequest, DecideError> {
    parse_request_as(body, Dialect::TypeSafe)
}

/// [`parse_request`] for an endpoint dialect.
pub fn parse_request_as(body: &Value, dialect: Dialect) -> Result<ParsedRequest, DecideError> {
    parse_request_for_format(body, dialect, PromptFormat::One)
}

pub fn parse_request_for_format(
    body: &Value,
    dialect: Dialect,
    fmt: PromptFormat,
) -> Result<ParsedRequest, DecideError> {
    parse_selected(body, dialect, fmt, fmt.max_options(), &mut Map::new(), false)
}

pub(crate) fn parse_selected(
    body: &Value,
    dialect: Dialect,
    fmt: PromptFormat,
    max_options: usize,
    errors: &mut Map<String, Value>,
    per_question: bool,
) -> Result<ParsedRequest, DecideError> {
    prepared_input_bytes(body)?;
    let mut errs = Vec::new();
    let Some(obj) = body.as_object() else {
        return Err(DecideError::Validation(vec![FieldError::new(
            loc(&[]),
            "Input should be a valid dictionary or object to extract fields from",
            "model_attributes_type",
        )
        .input(body)]));
    };
    let model = match obj.get("model") {
        // upstream ignores the model field
        _ if dialect == Dialect::Upstream => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => {
            errs.push(FieldError::new(loc(&["model"]), "Input should be a valid string", "string_type").input(v));
            String::new()
        }
        None => {
            errs.push(missing(loc(&["model"]), body));
            String::new()
        }
    };
    let state = match obj.get("state") {
        Some(Value::Null) if dialect == Dialect::Upstream => Some("null".into()),
        Some(v) if is_description(v, false) || (dialect == Dialect::Upstream && !v.is_null()) => Some(text(v)),
        // a null state is a missing one for the TypeSafe API
        None | Some(Value::Null) => {
            errs.push(missing(loc(&["state"]), body));
            None
        }
        Some(v) => {
            errs.append(&mut union_errs(loc(&["state"]), v));
            None
        }
    };
    let questions = match obj.get("questions") {
        Some(Value::Object(m)) if !m.is_empty() => Some(m),
        Some(v @ Value::Object(_)) => {
            errs.push(too_short(loc(&["questions"]), v));
            None
        }
        Some(v) => {
            errs.push(FieldError::new(loc(&["questions"]), "Input should be a valid dictionary", "dict_type").input(v));
            None
        }
        None => {
            errs.push(missing(loc(&["questions"]), body));
            None
        }
    };
    if let (Dialect::Upstream, Some(_), Some(questions)) = (dialect, &state, questions) {
        // Upstream checks all selectors before reading any question, including removed task types.
        for (name, q) in questions {
            if let Err(refusal) = crate::rules::check_selector(name, q) {
                if !per_question {
                    return Err(crate::options::refusal_error(name, refusal));
                }
                let mut error = crate::options::question_error(&refusal.message);
                error["decision_rules_code"] = refusal.code.into();
                errors.insert(name.clone(), error);
            }
        }
    }
    let force_lang = match obj.get("lang") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s == "pl" => Some(Lang::Pl),
        Some(Value::String(s)) if s == "en" => Some(Lang::En),
        Some(_) => {
            errs.push(err(&["lang"], "lang must be pl or en", "literal_error"));
            None
        }
    };
    if obj.contains_key("facts") {
        errs.push(err(&["facts"], FACTS_REMOVED, "value_error"));
    }
    // TypeSafe: questions are checked also without a valid state, so that all schema errors are reported together
    let mut items = Vec::new();
    let state = if dialect == Dialect::TypeSafe { Some(state.unwrap_or_default()) } else { state };
    if let (Some(state), Some(questions)) = (state, questions) {
        // Detect the state's language once for a whole list of questions.
        let force_lang =
            force_lang.or_else(|| (dialect == Dialect::Upstream && lang_of(&state) == Lang::Pl).then_some(Lang::Pl));
        for (name, q) in questions {
            if !errors.is_empty() && errors.contains_key(name) {
                continue;
            }
            let built = match q.get("type").and_then(Value::as_str) {
                Some(t @ ("classify" | "verify" | "compress" | "extract")) => {
                    let msg = format!("question '{name}': experimental task type '{t}' was removed in basal 3.0.5; use choice, noul, score, act, multi, tool, or rank directly");
                    Err(vec![qerr(name, &["type"], msg, "value_error")])
                }
                Some("multi") if truthy(q.get("evidence")) => {
                    Err(vec![qerr(name, &["evidence"], "evidence is not supported for multi", "value_error")])
                }
                _ => match dialect {
                    Dialect::TypeSafe => question(name, q, &state, fmt.max_options(), force_lang),
                    Dialect::Upstream => question_upstream(name, q, &state, max_options, force_lang),
                },
            };
            match built {
                Ok(mut it) => {
                    it.prompt_format = fmt;
                    items.push(it);
                }
                Err(e) if per_question => {
                    let message = e.first().map_or("invalid question", |field| field.msg.as_str());
                    errors.insert(name.clone(), crate::options::question_error(message));
                }
                Err(mut e) => errs.append(&mut e),
            }
        }
    }
    // schema errors first (422), then the first error the TypeSafe API answers with 400
    let (usage, errs): (Vec<FieldError>, Vec<FieldError>) = errs.into_iter().partition(|e| e.kind == USAGE);
    if !errs.is_empty() {
        Err(DecideError::Validation(errs))
    } else if let Some(u) = usage.into_iter().next() {
        Err(DecideError::Usage(u.input.unwrap_or_default()))
    } else {
        Ok(ParsedRequest { model, items })
    }
}

fn question(
    name: &str,
    qv: &Value,
    state: &str,
    max_opts: usize,
    force_lang: Option<Lang>,
) -> Result<Item, Vec<FieldError>> {
    let Some(q) = qv.as_object() else {
        return Err(vec![FieldError::new(
            qloc(name, &[]),
            "Input should be a valid dictionary or object to extract fields from",
            "model_attributes_type",
        )
        .input(qv)]);
    };
    if q.get("type").and_then(Value::as_str) == Some("tool") {
        return tool_item(name, q, state, max_opts, force_lang);
    }
    let mut errs = Vec::new();
    let kind = match q.get("type") {
        Some(Value::String(s)) => match QType::parse(s) {
            Some(t) => Some(t),
            None => {
                errs.push(usage(json!({
                    "error_type": "api_usage_error",
                    "message": format!("Invalid request. Unknown question type {s:?} (choice, noul, score): {name}"),
                })));
                None
            }
        },
        None => {
            errs.push(
                FieldError::new(
                    qloc(name, &[]),
                    "Unable to extract tag using discriminator 'type'",
                    "union_tag_not_found",
                )
                .input(qv)
                .ctx(json!({"discriminator": "'type'"})),
            );
            None
        }
        Some(t) => {
            errs.push(usage(json!({
                "error_type": "api_usage_error",
                "message": format!("Invalid request. Question type {t} is not a string: {name}"),
            })));
            None
        }
    };
    // Missing and null instructions both mean "no instructions" (empty question text). Upstream renders null as the
    // literal text "null"; see docs/SYSTEM_ONE.md.
    let instructions = match q.get("instructions") {
        None | Some(Value::Null) => String::new(),
        Some(v) if is_description(v, false) => text(v),
        Some(v) => {
            errs.append(&mut union_errs(qloc(name, &["instructions".into()]), v));
            String::new()
        }
    };
    let hide = match q.get("option_keys") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "show" => false,
        Some(Value::String(s)) if s == "hide" => true,
        Some(_) => {
            errs.push(qerr(name, &["option_keys"], "option_keys must be \"show\" or \"hide\"", "literal_error"));
            false
        }
    };
    let Some(kind) = kind else { return Err(errs) };
    // the question type after the name in the location of every error, as in the TypeSafe API
    let tag = |mut errs: Vec<FieldError>| {
        for e in &mut errs {
            if e.loc.len() > 3 && e.loc[2] == name {
                e.loc.insert(3, kind.as_str().into());
            }
        }
        errs
    };
    let errs = tag(errs);
    if kind == QType::Noul
        && q.get("instructions").is_none_or(Value::is_null)
        && q.get("criteria").is_none_or(Value::is_null)
    {
        return Err(vec![usage(format!("Noul question must have criteria or instructions: {name}").into())]);
    }
    let mut errs = errs;
    let lang = force_lang.unwrap_or_else(|| lang_of(&format!("{state}{instructions}")));
    let mut ext = Ext::None;
    let built = match kind {
        QType::Tool => return tool_item(name, q, state, max_opts, force_lang),
        QType::Noul => noul(q, lang, name),
        QType::Choice => choice(q, hide, name),
        QType::Score => score(q, hide, name, max_opts),
        QType::Multi => multi(q, lang, name).map(|(b, m)| {
            ext = Ext::Multi(m);
            b
        }),
        QType::Act => act(q, lang, hide, name, max_opts).map(|(b, a)| {
            ext = Ext::Act(a);
            b
        }),
    };
    match built {
        Ok((keys, options, legend, scalar_keys)) if errs.is_empty() => Ok(Item {
            name: name.to_string(),
            kind,
            keys,
            scalar_keys,
            options,
            legend,
            state: state.to_string(),
            question: instructions,
            lang,
            ext,
            evidence: truthy(q.get("evidence")),
            uncalibrated: false,
            prompt_format: PromptFormat::One,
        }),
        Ok(_) => Err(errs),
        Err(e) => {
            errs.append(&mut tag(e));
            Err(errs)
        }
    }
}

/// Probability keys, option texts, score legend and optional scalar list keys.
type Parts = (Vec<String>, Vec<String>, Vec<Value>, Option<Arc<[Value]>>);
type Built = Result<Parts, Vec<FieldError>>;

/// Upstream `to_items` for one question: type defaults to choice, `instructions` is any JSON (null renders as "null"), falsy noul descriptions fall back to Tak/Nie,
/// criteria values may be any JSON, a score legend holds the shown option texts, and the choice limit
/// follows the model prompt format.
fn question_upstream(
    name: &str,
    q: &Value,
    state: &str,
    max_opts: usize,
    force_lang: Option<Lang>,
) -> Result<Item, Vec<FieldError>> {
    let Some(q) = q.as_object() else {
        return Err(vec![qerr(name, &[], "question must be an object", "model_type")]);
    };
    let t = match q.get("type") {
        None => "choice",
        Some(Value::String(s)) => s,
        Some(_) => {
            return Err(vec![qerr(name, &["type"], format!("question '{name}': type must be a string"), "value_error")])
        }
    };
    let kind = QType::parse(t)
        .ok_or_else(|| vec![qerr(name, &["type"], format!("question '{name}': unknown type '{t}'"), "value_error")])?;
    let instructions = q.get("instructions").map(text).unwrap_or_default();
    let lang = force_lang.unwrap_or_else(|| lang_of(&instructions));
    let hide = match q.get("option_keys") {
        None => false,
        Some(Value::String(s)) if s == "show" => false,
        Some(Value::String(s)) if s == "hide" => true,
        Some(v) => {
            return Err(vec![qerr(
                name,
                &["option_keys"],
                format!("option_keys must be \"show\" or \"hide\", got {v}"),
                "value_error",
            )])
        }
    };
    let criteria = q.get("criteria").filter(|v| truthy(Some(v)));
    let mut ext = Ext::None;
    let (keys, options, legend, scalar_keys) = match kind {
        QType::Tool => return tool_item(name, q, state, max_opts, force_lang),
        QType::Multi => {
            let (b, m) = multi(q, lang, name)?;
            ext = Ext::Multi(m);
            b
        }
        QType::Act => {
            let (b, a) = act(q, lang, hide, name, max_opts)?;
            ext = Ext::Act(a);
            b
        }
        QType::Noul => {
            if criteria.is_some_and(|v| !v.is_object()) {
                return Err(vec![qerr(name, &["criteria"], "noul criteria must be an object", "type_error")]);
            }
            yes_no(lang, criteria.and_then(Value::as_object))
        }
        QType::Score => {
            let levels = criteria.or_else(|| q.get("levels").filter(|v| truthy(Some(v))));
            check_count(name, levels, max_opts)?;
            let (keys, options) = match levels {
                Some(Value::Object(m)) => named_options(m, hide),
                Some(Value::Array(xs)) => {
                    ((0..xs.len()).map(|i| i.to_string()).collect(), xs.iter().map(text).collect())
                }
                None => (vec![], vec![]),
                _ => {
                    let msg = format!("question {}: the levels of a score question are a list, lowest first, or an object {{key: description}}", quote(name));
                    return Err(vec![qerr(name, &["criteria"], msg, "type_error")]);
                }
            };
            let legend = options.iter().cloned().map(Value::String).collect();
            (keys, options, legend, None)
        }
        QType::Choice => {
            check_count(name, criteria, max_opts)?;
            choice_options(criteria, hide, name)?
        }
    };
    Ok(Item {
        name: name.to_string(),
        kind,
        keys,
        scalar_keys,
        options,
        legend,
        state: state.to_string(),
        question: instructions,
        lang,
        ext,
        evidence: truthy(q.get("evidence")),
        uncalibrated: false,
        prompt_format: PromptFormat::One,
    })
}

fn tool_item(
    name: &str,
    q: &Map<String, Value>,
    state: &str,
    max_opts: usize,
    force_lang: Option<Lang>,
) -> Result<Item, Vec<FieldError>> {
    let instructions = q.get("instructions").map(text).unwrap_or_default();
    let lang = force_lang.unwrap_or_else(|| lang_of(&format!("{state}{instructions}")));
    let tool = crate::tools::parse(q, lang, name)?;
    if tool.spec.multi.is_none() && !(2..=max_opts).contains(&tool.options.len()) {
        return Err(vec![qerr(
            name,
            &["tools"],
            format!("{} options (tools and extras; supported 2..{max_opts})", tool.options.len()),
            "value_error",
        )]);
    }
    Ok(Item {
        name: name.into(),
        kind: QType::Tool,
        keys: tool.keys,
        scalar_keys: None,
        options: tool.options,
        legend: vec![],
        state: state.into(),
        question: tool.question,
        lang,
        ext: Ext::Tool(tool.spec),
        evidence: truthy(q.get("evidence")),
        uncalibrated: false,
        prompt_format: PromptFormat::One,
    })
}

fn yes_no(lang: Lang, criteria: Option<&Map<String, Value>>) -> Parts {
    let side = |key: &str, default: &str| {
        criteria.and_then(|m| m.get(key)).filter(|v| truthy(Some(v))).map(text).unwrap_or_else(|| default.to_owned())
    };
    let (yes, no) = if lang == Lang::Pl { ("Tak", "Nie") } else { ("Yes", "No") };
    (vec!["true".into(), "false".into()], vec![side("true", yes), side("false", no)], vec![], None)
}

/// Bound ordinary upstream choices and levels before rendering descriptions or parsing costs.
fn check_count(name: &str, criteria: Option<&Value>, max_opts: usize) -> Result<(), Vec<FieldError>> {
    let n = match criteria {
        Some(Value::Array(xs)) => xs.len(),
        Some(Value::Object(m)) => m.len(),
        None => 0,
        _ => return Ok(()), // The type-specific reader reports the malformed criteria.
    };
    if !(2..=max_opts).contains(&n) {
        let why = format!("question {}: {n} options (supported: 2..{max_opts})", quote(name));
        return Err(vec![qerr(name, &["criteria"], why, "value_error")]);
    }
    Ok(())
}

fn choice_options(criteria: Option<&Value>, hide: bool, name: &str) -> Built {
    match criteria {
        Some(Value::Array(xs)) => listed_options(name, xs),
        Some(Value::Object(m)) => {
            let (keys, options) = named_options(m, hide);
            Ok((keys, options, vec![], None))
        }
        None => Ok((vec![], vec![], vec![], None)),
        _ => Err(vec![qerr(name, &["criteria"], "criteria must be an object or a list", "type_error")]),
    }
}

/// A few legacy fields also accept numeric strings. Each caller validates the range.
fn number_or_text(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_str().parse().ok(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Parse the integer limits, including threshold's legacy numeric text and integral floats.
fn multi_bound(q: &Map<String, Value>, name: &str, key: &str, threshold: bool) -> Result<Option<i64>, Vec<FieldError>> {
    let Some(value) = q.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let integer = match value {
        Value::String(s) if threshold => s.trim().parse().ok(),
        Value::Number(n) if threshold && n.is_f64() => n.as_f64().filter(|v| v.fract() == 0.0).map(|v| v as i64),
        _ => value.as_i64(),
    };
    let Some(integer) = integer.filter(|&n| n >= 0) else {
        let why = match value {
            Value::Bool(_) if threshold => "must be a number",
            Value::Number(_) => "must be a non-negative integer",
            _ if threshold && integer.is_none() => "must convert to an integer",
            _ => "must be a non-negative integer",
        };
        let msg = format!("question {}: {key} {why}, got {}", quote(name), repr(value));
        return Err(vec![qerr(name, &[key], msg, "value_error")]);
    };
    Ok(Some(integer))
}

/// Canonical non-string keys already distinguish integer, float, boolean and null. Python's
/// typed label identity equates both signs of floating zero, while strings are always literal.
fn label_id(key: &str, is_string: bool) -> (bool, &str) {
    (is_string, if !is_string && key == "-0.0" { "0.0" } else { key })
}

/// Resolve constraints once, retaining the number of labels that can be selected together.
fn multi_rules(
    q: &Map<String, Value>,
    name: &str,
    keys: &[String],
    scalar_keys: Option<&[Value]>,
) -> Result<(crate::sets::Rules, usize), Vec<FieldError>> {
    let objective = match q.get("objective") {
        None => Objective::Threshold,
        Some(Value::String(s)) => Objective::parse(s).ok_or_else(|| {
            vec![qerr(name, &["objective"], "objective must be threshold, exact, iou or f1", "literal_error")]
        })?,
        Some(_) => return Err(vec![qerr(name, &["objective"], "objective must be a string", "string_type")]),
    };
    if matches!(objective, Objective::Iou | Objective::F1) && keys.len() > 256 {
        return Err(vec![qerr(name, &["criteria"], "IoU/F1 supports at most 256 labels", "value_error")]);
    }
    let mut rules = crate::sets::Rules { objective, ..Default::default() };
    let exclusive = q.get("exclusive").filter(|v| !v.is_null());
    let fallback = q.get("fallback").filter(|v| !v.is_null());
    let mut excluded = HashSet::new();
    if exclusive.is_some() || fallback.is_some() {
        let by_key: HashMap<_, _> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let is_string = scalar_keys.is_none_or(|xs| xs[i].is_string());
                (label_id(k, is_string), i)
            })
            .collect();
        let index = |value: &Value, field: &str| -> Result<usize, Vec<FieldError>> {
            let key = text(value);
            by_key.get(&label_id(&key, value.is_string())).copied().ok_or_else(|| {
                vec![qerr(name, &[field], format!("unknown {field} label {}", repr(value)), "value_error")]
            })
        };
        if let Some(value) = exclusive {
            let values = value.as_array().ok_or_else(|| {
                vec![qerr(name, &["exclusive"], "exclusive must be a list of label keys", "list_type")]
            })?;
            for value in values {
                let i = index(value, "exclusive")?;
                if excluded.insert(i) {
                    rules.exclusive.push(i);
                }
            }
        }
        if let Some(value) = fallback {
            let i = index(value, "fallback")?;
            excluded.insert(i);
            rules.fallback = Some(i);
        }
    }
    if let Some(value) = q.get("fallback_threshold").filter(|v| !v.is_null()) {
        if rules.fallback.is_none() {
            return Err(vec![qerr(
                name,
                &["fallback_threshold"],
                "fallback_threshold needs a fallback label",
                "value_error",
            )]);
        }
        let threshold = value.as_f64().filter(|v| (0.0..=1.0).contains(v)).ok_or_else(|| {
            vec![qerr(name, &["fallback_threshold"], "fallback_threshold must be a number in 0..1", "value_error")]
        })?;
        rules.fallback_threshold = Some(threshold);
        rules.fallback_threshold_source = Some("request");
    }
    Ok((rules, keys.len() - excluded.len()))
}

/// One yes/no readout per label. Constraints refer to exact scalar keys, including their types.
pub(crate) fn multi(q: &Map<String, Value>, lang: Lang, name: &str) -> Result<(Parts, MultiSpec), Vec<FieldError>> {
    let (keys, labels, scalar_keys) = match q.get("criteria") {
        Some(Value::Object(m)) => {
            let labels = m.iter().map(|(k, v)| if v.is_null() { k.clone() } else { text(v) }).collect();
            (m.keys().cloned().collect(), labels, None)
        }
        Some(Value::Array(xs)) => {
            let (keys, labels, _, scalar_keys) = listed_options(name, xs)?;
            (keys, labels, scalar_keys)
        }
        None | Some(Value::Null) => (vec![], vec![], None),
        _ => return Err(vec![qerr(name, &["criteria"], "multi criteria must be an object or a list", "dict_type")]),
    };
    if keys.is_empty() {
        return Err(vec![qerr(name, &["criteria"], "multi needs criteria", "missing")]);
    }
    let (rules, together) = multi_rules(q, name, &keys, scalar_keys.as_deref())?;
    let objective = rules.objective;
    let threshold = match q.get("threshold").filter(|v| !v.is_null()) {
        None => 0.5,
        Some(_) if objective != Objective::Threshold => {
            return Err(vec![qerr(
                name,
                &["threshold"],
                "threshold applies only to objective \"threshold\"",
                "value_error",
            )])
        }
        Some(value) => {
            let parsed = number_or_text(value);
            let Some(t) = parsed.filter(|v| (0.0..=1.0).contains(v)) else {
                let why = match parsed {
                    None if value.is_boolean() => "must be a number",
                    None => "must be a number (could not convert)",
                    Some(v) if !v.is_finite() => "must be a finite number",
                    Some(_) => "must be a number from 0 to 1",
                };
                let msg = format!("question {}: threshold {why}, got {}", quote(name), repr(value));
                return Err(vec![qerr(name, &["threshold"], msg, "value_error")]);
            };
            t
        }
    };
    let min = multi_bound(q, name, "min", objective == Objective::Threshold)?;
    let max = multi_bound(q, name, "max", objective == Objective::Threshold)?;
    if let Some(n) = min.filter(|&n| n > together as i64) {
        let what = if together == keys.len() {
            format!("the {together} labels")
        } else {
            format!("the {together} labels selected together (exclusive and fallback labels are selected alone)")
        };
        let msg = format!("question {}: min {n} is more than {what}: lower min", quote(name));
        return Err(vec![qerr(name, &["min"], msg, "value_error")]);
    }
    // For threshold, min wins over max. Other objectives require a non-empty range.
    if objective != Objective::Threshold && min.zip(max).is_some_and(|(lo, hi)| lo > hi) {
        return Err(vec![qerr(name, &["min"], "min exceeds max", "value_error")]);
    }
    let (yes, no) = if lang == Lang::Pl { ("Tak", "Nie") } else { ("Yes", "No") };
    let spec = MultiSpec { labels, threshold, max, min, rules };
    Ok(((keys, vec![yes.into(), no.into()], vec![], scalar_keys), spec))
}

fn cost(name: &str, path: &[&str], value: &Value) -> Result<f64, Vec<FieldError>> {
    // Upstream float() also accepts booleans in a cost row.
    let parsed = match value {
        Value::Bool(v) => Some(f64::from(*v)),
        _ => number_or_text(value),
    };
    let why = match parsed {
        None => format!("a cost must be a number, got {}", repr(value)),
        Some(c) if !c.is_finite() => format!("a cost must be a finite number, got {}", repr(value)),
        Some(c) if c.abs() > 1e300 => format!(
            "a cost must be at most 1e+300 in size, got {}: scale the costs down (only their ratios decide the action)",
            repr(value)
        ),
        Some(c) => return Ok(c),
    };
    Err(vec![qerr(name, path, format!("question {}: {why}", quote(name)), "value_error")])
}

/// Every full row gives one cost per outcome. Resolve its indices without reordering the row.
fn cost_rows(
    name: &str,
    costs: &Map<String, Value>,
    outcomes: &[String],
    scalar_keys: Option<&[Value]>,
) -> Result<Vec<CostRow>, Vec<FieldError>> {
    let by_key: HashMap<_, _> = outcomes.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let mut rows = Vec::with_capacity(costs.len());
    for (action, row) in costs {
        let bad_row = || {
            let names = match scalar_keys {
                Some(xs) => xs.iter().map(repr).collect::<Vec<_>>(),
                None => outcomes.iter().map(|k| quote(k)).collect(),
            };
            let msg = format!(
                "question {}: costs[{}] must give a cost for every outcome [{}]",
                quote(name),
                quote(action),
                names.join(", ")
            );
            vec![qerr(name, &["costs", action], msg, "value_error")]
        };
        let row = row.as_object().filter(|r| r.len() == outcomes.len()).ok_or_else(bad_row)?;
        let mut values = Vec::with_capacity(row.len());
        for (key, value) in row {
            let i = *by_key.get(key.as_str()).ok_or_else(bad_row)?;
            values.push((i, cost(name, &["costs", action, key], value)?));
        }
        rows.push(CostRow { action: action.clone(), costs: values });
    }
    Ok(rows)
}

fn act(
    q: &Map<String, Value>,
    lang: Lang,
    hide: bool,
    name: &str,
    max_opts: usize,
) -> Result<(Parts, ActSpec), Vec<FieldError>> {
    let invalid = |field: &str, why: String| {
        vec![qerr(name, &[field], format!("question {}: {why}", quote(name)), "value_error")]
    };
    if let Some(base) = q.get("base") {
        if !matches!(base.as_str(), Some("choice" | "noul")) {
            return Err(invalid("base", format!("base must be \"choice\" or \"noul\", got {}", repr(base))));
        }
    }
    let criteria = q.get("criteria").filter(|v| truthy(Some(v)));
    let map = criteria.and_then(Value::as_object);
    let noul = criteria.is_none()
        || q.get("base").is_some_and(|v| v == "noul")
        || map.is_some_and(|m| m.keys().all(|k| matches!(k.as_str(), "true" | "false")));
    let (base, built) = if noul {
        (QType::Noul, yes_no(lang, map))
    } else {
        check_count(name, criteria, max_opts)?;
        (QType::Choice, choice_options(criteria, hide, name)?)
    };
    let (outcomes, _, _, scalar_keys) = &built;
    let max_error = match q.get("max_error").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let Some(target) = number_or_text(v).filter(|&f| f > 0.0 && f < 1.0) else {
                let mut shown = dumps(v);
                if shown.chars().count() > 80 {
                    shown = shown.chars().take(77).collect();
                    shown.push_str("...");
                }
                return Err(invalid("max_error", format!("max_error must be a number between 0 and 1, got {shown}")));
            };
            Some(float_repr(target))
        }
    };
    let costs = q
        .get("costs")
        .and_then(Value::as_object)
        .filter(|c| !c.is_empty())
        .ok_or_else(|| invalid("costs", "act needs costs".into()))?;
    let requested = q.get("defer_action").filter(|v| !v.is_null());
    let short = costs.keys().all(|k| matches!(k.as_str(), "wrong" | "defer"))
        && !costs.get("wrong").is_some_and(Value::is_object);
    let (costs, defer) = if short {
        let wrong = costs.get("wrong").ok_or_else(|| invalid("costs", "missing field 'wrong'".into()))?;
        let wrong = cost(name, &["costs", "wrong"], wrong)?;
        let defer = if let Some(value) = costs.get("defer") {
            if outcomes.iter().any(|k| k == "defer") {
                return Err(invalid("costs", "an outcome named 'defer' clashes with the defer action of costs".into()));
            }
            Some(cost(name, &["costs", "defer"], value)?)
        } else {
            None
        };
        if let Some(v) = requested.filter(|v| defer.is_none() || *v != "defer") {
            let msg = format!(
                "defer_action {} must be 'defer' and costs must give 'defer' \
                               (the short form {{\"wrong\": W, \"defer\": D}} has no other action)",
                repr(v)
            );
            return Err(invalid("defer_action", msg));
        }
        (ActCosts::Short { wrong, defer }, defer.map(|_| "defer".to_owned()))
    } else {
        let rows = cost_rows(name, costs, outcomes, scalar_keys.as_deref())?;
        let defer = if truthy(requested) {
            requested.and_then(Value::as_str).filter(|d| costs.contains_key(*d))
        } else {
            ["defer", "human"].into_iter().find(|d| costs.contains_key(*d))
        };
        if let Some(v) = requested.filter(|_| defer.is_none()) {
            let actions = costs.keys().map(|k| quote(k)).collect::<Vec<_>>().join(", ");
            return Err(invalid(
                "defer_action",
                format!("defer_action {} is not among the actions [{actions}]", repr(v)),
            ));
        }
        (ActCosts::Full(rows), defer.map(str::to_owned))
    };
    if max_error.is_some() && defer.is_none() {
        return Err(invalid(
            "max_error",
            "max_error needs a defer action (\"defer\"/\"human\" or defer_action)".into(),
        ));
    }
    let spec = ActSpec { base, costs, defer, max_error, hide, threshold: None, calibrated: false };
    Ok((built, spec))
}

fn noul(q: &Map<String, Value>, lang: Lang, name: &str) -> Built {
    let crit = match q.get("criteria") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(v) => {
            return Err(vec![FieldError::new(
                qloc(name, &["criteria".into()]),
                "Input should be a valid dictionary or instance of NoulCriteria",
                "model_type",
            )
            .input(v)])
        }
    };
    let mut errs = Vec::new();
    let mut side = |key: &str, default: &str| -> String {
        match crit.and_then(|m| m.get(key)) {
            // Only a missing or null description falls back to the default text; "" / {} / [] are kept as given
            // (upstream used truthiness, see docs/SYSTEM_ONE.md).
            None | Some(Value::Null) => default.to_string(),
            Some(v) if is_description(v, false) => text(v),
            Some(v) => {
                errs.append(&mut union_errs(qloc(name, &["criteria".into(), key.into()]), v));
                String::new()
            }
        }
    };
    let (yes, no) = if lang == Lang::Pl { ("Tak", "Nie") } else { ("Yes", "No") };
    let opts = vec![side("true", yes), side("false", no)];
    if errs.is_empty() {
        Ok((vec!["true".into(), "false".into()], opts, vec![], None))
    } else {
        Err(errs)
    }
}

fn choice(q: &Map<String, Value>, hide: bool, name: &str) -> Built {
    let criteria = q.get("criteria");
    let count = match criteria {
        Some(Value::Object(m)) => {
            let bad: Vec<_> = m
                .iter()
                .filter(|(_, v)| !is_description(v, true))
                .flat_map(|(k, v)| union_errs(qloc(name, &["criteria".into(), k.as_str().into()]), v))
                .collect();
            if !bad.is_empty() {
                return Err(bad);
            }
            m.len()
        }
        Some(Value::Array(xs)) => xs.len(),
        Some(v) => {
            return Err(vec![FieldError::new(
                qloc(name, &["criteria".into()]),
                "Input should be a valid dictionary",
                "dict_type",
            )
            .input(v)])
        }
        None => return Err(vec![missing(qloc(name, &["criteria".into()]), &Value::Object(q.clone()))]),
    };
    if count == 0 {
        return Err(vec![usage(format!("Choice question must have at least one choice: {name}").into())]);
    }
    if count > MAX_CHOICE_OPTIONS {
        return Err(vec![usage(format!("Too many choices. Must have at most {MAX_CHOICE_OPTIONS} choices.").into())]);
    }
    choice_options(criteria, hide, name)
}

fn score(q: &Map<String, Value>, hide: bool, name: &str, max_opts: usize) -> Built {
    // `levels` is accepted as an alias of `criteria` (upstream Basal extension).
    let (field, crit) = match (q.get("criteria"), q.get("levels")) {
        (Some(c), _) if !c.is_null() => ("criteria", c),
        (_, Some(l)) if !l.is_null() => ("levels", l),
        _ => return Err(vec![missing(qloc(name, &["criteria".into()]), &Value::Object(q.clone()))]),
    };
    let too_many = || usage(format!("Too many score levels. Must have at most {max_opts} levels.").into());
    match crit {
        Value::Array(xs) => {
            if xs.is_empty() {
                return Err(vec![too_short(qloc(name, &[field.into()]), crit)]);
            }
            let bad: Vec<_> = xs
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_description(v, false))
                .flat_map(|(i, v)| union_errs(qloc(name, &[field.into(), i.into()]), v))
                .collect();
            if !bad.is_empty() {
                return Err(bad);
            }
            if xs.len() > max_opts {
                return Err(vec![too_many()]);
            }
            let keys = (0..xs.len()).map(|i| i.to_string()).collect();
            Ok((keys, xs.iter().map(text).collect(), xs.clone(), None))
        }
        // Basal extension: ordered {name: description}; answers keyed by the names.
        Value::Object(m) => {
            if m.is_empty() {
                return Err(vec![too_short(qloc(name, &[field.into()]), crit)]);
            }
            if m.len() > max_opts {
                return Err(vec![too_many()]);
            }
            let (keys, opts) = named_options(m, hide);
            Ok((keys, opts, m.values().cloned().collect(), None))
        }
        _ => Err(vec![
            FieldError::new(qloc(name, &[field.into()]), "Input should be a valid list", "list_type").input(crit)
        ]),
    }
}

/// Limits of the A–J letter readout (2..=10 options). Requests outside of it that the schema allows are answered with
/// an explicit error, see docs/SYSTEM_ONE.md.
/// `large_choice`: choice questions with 11..=255 options are answered by the grouped strategy
/// (`crate::large_choice`) instead of an error.
/// `single_option`: choice and score questions with one option are answered without the model (probability 1, as the
/// TypeSafe API does); without it they are an error too.
pub fn check_capability(items: &[Item], large_choice: bool, single_option: bool) -> Result<(), DecideError> {
    check_capability_with_limit(items, MAX_OPTIONS, large_choice, single_option)
}

pub fn check_capability_with_limit(
    items: &[Item],
    max_opts: usize,
    large_choice: bool,
    single_option: bool,
) -> Result<(), DecideError> {
    let mut errs = Vec::new();
    for it in items {
        let n = it.options.len();
        let path = ["questions", it.name.as_str(), "criteria"];
        let fixed = single_option && matches!(it.kind, QType::Choice | QType::Score) && matches!(it.ext, Ext::None);
        if n == 1 && !fixed {
            errs.push(err(
                &path,
                format!(
                    "{} with a single option/level is not supported yet: its expected behaviour is unresolved",
                    it.kind.as_str()
                ),
                "unsupported_single_option",
            ));
        } else if n > max_opts && !(large_choice && it.kind == QType::Choice) {
            errs.push(err(&path, format!("{n} options: the letter readout of the model reads 2..{max_opts}; only choice questions take more (the grouped 11..255 strategy)"), "unsupported_option_count"));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(DecideError::Unsupported(errs))
    }
}
