//! Reduce a capture to decisions and measurements. No state, instructions or error text survives this step.

use std::collections::{BTreeMap, HashSet};

use basal_core::prompt::PromptFormat;
use basal_core::request::{parse_request_for_format, Dialect};
use serde::Serialize;
use serde_json::{json, Value};

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "status", content = "http_status", rename_all = "snake_case")]
pub(super) enum Issue {
    Missing,
    Skipped,
    NotReplayable,
    Timeout,
    Transport,
    Http(u16),
    InvalidResponse,
    UnexpectedModel,
    RequestError,
    QuestionError,
    InvalidAnswer,
    InvalidReadout,
    UnverifiedDecision,
    UnexpectedQuestion,
}

pub(super) type Reply = Result<Response, Issue>;

#[derive(Default)]
pub(super) struct Response {
    pub model: Option<String>,
    pub signature: Option<String>,
    pub answers: BTreeMap<String, Observation>,
    pub latency_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub rss_mb: Option<f64>,
    pub vram_mb: Option<f64>,
    pub cached: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum Observation {
    Decision(Decision),
    Issue(Issue),
}

#[derive(Serialize)]
pub(super) struct Decision {
    pub kind: String,
    pub answer: Value,
    pub confidence: Option<f64>,
    pub refused: Option<bool>,
    pub automated: Option<bool>,
    #[serde(skip)]
    pub probabilities: BTreeMap<String, f64>,
}

fn probability(value: &Value) -> Option<f64> {
    value.as_f64().filter(|p| (0.0..=1.0).contains(p))
}

fn scalar(value: &Value) -> bool {
    !value.is_array() && !value.is_object()
}

// Match the engine's typed label identity. Equivalent floats (including both signs of zero)
// denote one label. Integers, even beyond the exact range of f64, retain their own type.
fn canonical_label(value: &Value) -> Option<Value> {
    match value {
        Value::Number(n) if n.as_str().contains(['.', 'e', 'E']) => {
            let f = n.as_f64()?;
            Some(Value::from(if f == 0.0 { 0.0 } else { f }))
        }
        Value::Number(n) if n.as_str() == "-0" => Some(0.into()),
        Value::Array(_) | Value::Object(_) => None,
        _ => Some(value.clone()),
    }
}

fn selection(value: &Value) -> Option<Value> {
    let mut keys = value.as_array()?.iter().map(canonical_label).collect::<Option<Vec<_>>>()?;
    keys.sort_by_cached_key(Value::to_string);
    (!keys.windows(2).any(|w| w[0] == w[1])).then_some(Value::Array(keys))
}

fn binary(key: &Value) -> Option<bool> {
    match key.as_str() {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => key.as_bool(),
    }
}

impl Decision {
    pub fn correct(&self, gold: &Value) -> bool {
        if self.answer.is_array() {
            return selection(gold).as_ref() == Some(&self.answer);
        }
        if self.kind == "noul" {
            return binary(gold) == self.answer.as_bool();
        }
        self.answer == *gold
    }
}

/// A log made before explicit refusal flags can still identify a manual decision by its review
/// propensity, except when the audit covered every request. Being drawn for audit is never a veto.
fn refusal(question: &Value, answer: &Value, body: &Value) -> Result<Option<bool>, Issue> {
    let invalid = Issue::InvalidAnswer;
    for name in ["abstain", "deferred"] {
        if answer.get(name).is_some_and(|v| !v.is_boolean()) {
            return Err(invalid);
        }
    }
    let automated = match answer.get("automated") {
        None => None,
        Some(Value::Bool(v)) => Some(*v),
        Some(Value::Object(flags)) if !flags.is_empty() && flags.values().all(Value::is_boolean) => {
            Some(flags.values().all(|v| v == true))
        }
        _ => return Err(invalid),
    };
    if (body["cascade"].is_object() || body["serving"]["mode"] == "cascade")
        && (!answer["automated"].is_boolean()
            || answer["abstain"] == answer["automated"]
            || !answer["abstain"].is_boolean())
    {
        return Err(invalid);
    }
    let action = question["defer_action"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| ["defer", "human"].into_iter().find(|&name| question["costs"].get(name).is_some()));
    // Even "human" and "defer" can be ordinary outcomes under the short cost form.
    let deferred = answer["type"] == "act" && action.is_some_and(|name| answer["action"] == name);
    if automated == Some(false)
        || answer["abstain"] == true
        || answer["deferred"] == true
        || answer.get("refused").is_some()
        || deferred
        || answer["type"] == "tool" && answer.get("tool").is_some_and(Value::is_null)
    {
        return Ok(Some(true));
    }
    if answer.get("abstain").is_some() || automated.is_some() || answer.get("deferred").is_some() {
        return Ok(Some(false));
    }
    let missing_policy = answer["type"] == "act" && !question["costs"].is_object();
    let needs_flags = missing_policy || !question["max_error"].is_null();
    if let Some(review) = answer.get("review_p") {
        let p = probability(review).ok_or(invalid)?;
        let sample = match body.get("review_sample") {
            None => 0.0,
            Some(s) => probability(&s["p"]).ok_or(invalid)?,
        };
        if p == 1.0 && sample < 1.0 {
            return Ok(Some(true));
        }
        // A non-deferred answer must carry exactly the configured sampling probability.
        if p != sample || (sample == 1.0 && (question.is_null() || needs_flags)) {
            return Ok(None);
        }
    } else if needs_flags {
        return Ok(None);
    }
    Ok(Some(false))
}

fn decision(question: &Value, answer: &Value, body: &Value, threshold: f64) -> Result<Decision, Issue> {
    let invalid = Issue::InvalidAnswer;
    let kind = answer["type"].as_str().ok_or(invalid)?;
    if !question.is_null() && question.get("type").map_or(Some("choice"), Value::as_str) != Some(kind) {
        return Err(invalid);
    }
    let logged = body.get("request_key").is_some() && body.get("request_id").is_some();
    let strict = !logged || body["migration_sample"] == true;
    let full_plain = !logged && !question.is_null() && matches!(kind, "choice" | "noul" | "score");
    if full_plain {
        // The native raw confidence is max(p), including when a decision rule picks another key.
        crate::cascade_answer::check_answer(question, answer, None).map_err(|_| invalid)?;
    }
    let refused = refusal(question, answer, body)?;
    let multiple = kind == "multi" || (kind == "tool" && answer.get("tools").is_some());
    // Logs retain tool/tools, but omit the multi flag even for migration samples.
    if kind == "tool"
        && ((multiple && answer.get("tool").is_some())
            || answer.get("multi").is_some_and(|v| v.as_bool() != Some(multiple))
            || !question.is_null() && question.get("multi").map_or(Some(false), Value::as_bool) != Some(multiple))
    {
        return Err(invalid);
    }
    let mut probabilities = BTreeMap::new();
    let mut top = None;
    if let Some(probs) = answer.get("probabilities") {
        let mut total = 0.0;
        for (key, p) in probs.as_object().filter(|m| !m.is_empty()).ok_or(invalid)? {
            let p = probability(p).ok_or(invalid)?;
            total += p;
            // Score breaks ties in the original level order, before sorting the keys for comparison.
            if top.is_none_or(|(_, max)| p > max) {
                top = Some((key, p));
            }
            probabilities.insert(key.clone(), p);
        }
        // Multi-label answers have independent probabilities for each label.
        if !multiple && !unit_mass(total, probabilities.len()) {
            return Err(invalid);
        }
    }
    if strict && !full_plain && !multiple && kind != "rank" {
        let (_, maximum) = top.ok_or(invalid)?;
        if probability(&answer["confidence"]) != Some(maximum) {
            return Err(invalid);
        }
    }

    let rule = &answer["decision"];
    let key = rule.get("key");
    let permits_rule = matches!(kind, "score" | "noul");
    // Unsampled, older logs dropped the decision field. Without the question there is no way to
    // know whether a non-argmax rule was used. A native cascade cannot run decision rules.
    if permits_rule
        && key.is_none()
        && !body["cascade"].is_object()
        && (question.is_null() || !question["decision_rule"].is_null())
    {
        return Err(Issue::UnverifiedDecision);
    }
    if !rule.is_null() && (!permits_rule || !key.is_some_and(Value::is_string)) {
        return Err(invalid);
    }
    let chosen = match kind {
        "choice" => {
            let choice = answer.get("choice").filter(|v| scalar(v)).ok_or(invalid)?;
            if top.is_some_and(|(key, _)| key.as_str() != basal_core::pyjson::text(choice)) {
                return Err(invalid);
            }
            choice.clone()
        }
        "act" => answer.get("action").filter(|v| scalar(v)).ok_or(invalid)?.clone(),
        "multi" => selection(&answer["selected"]).ok_or(invalid)?,
        "tool" if multiple => selection(&answer["tools"]).ok_or(invalid)?,
        "tool" => {
            let tool = answer.get("tool").filter(|v| v.is_string() || v.is_null()).ok_or(invalid)?;
            if !tool.is_null() && tool.as_str() != top.map(|(key, _)| key.as_str()) {
                return Err(invalid);
            }
            tool.clone()
        }
        "rank" => answer.get("top").filter(|v| v.is_string()).ok_or(invalid)?.clone(),
        "noul" => {
            let yes = probabilities.get("true").ok_or(invalid)?;
            let no = probabilities.get("false").ok_or(invalid)?;
            if probabilities.len() != 2 {
                return Err(invalid);
            }
            let chosen = if let Some(key) = key { binary(key).ok_or(invalid)? } else { yes >= no };
            Value::Bool(chosen)
        }
        "score" => key.and_then(Value::as_str).or_else(|| top.map(|(key, _)| key.as_str())).ok_or(invalid)?.into(),
        _ => return Err(invalid),
    };
    let confidence = if let Some(keys) = chosen.as_array() {
        set_confidence(question, answer, keys, &probabilities, strict)?
    } else {
        confidence(answer, &probabilities)?
    };
    let automated = match (refused, confidence) {
        (Some(true), _) => Some(false),
        (_, Some(p)) if p < threshold => Some(false),
        (Some(false), Some(_)) => Some(true),
        _ => None,
    };
    Ok(Decision { kind: kind.into(), answer: chosen, confidence, refused, automated, probabilities })
}

/// A selected set also depends on every omitted label. Recover the exact probability keys and
/// their scalar types from the native parser, including nested function names and tool extras.
fn set_confidence(
    question: &Value,
    answer: &Value,
    keys: &[Value],
    probabilities: &BTreeMap<String, f64>,
    strict: bool,
) -> Result<Option<f64>, Issue> {
    let invalid = Issue::InvalidAnswer;
    let confidence = answer.get("set_confidence").map(|v| probability(v).ok_or(invalid)).transpose()?;
    if probabilities.is_empty() || (strict && confidence.is_none()) {
        return Err(invalid);
    }
    if question.is_null() {
        // The abbreviated log cannot prove completeness. Check the original spelling here,
        // before normalization of signed zero, but never infer a set confidence from the log.
        let tool = answer["type"] == "tool";
        let raw = answer[if tool { "tools" } else { "selected" }].as_array().ok_or(invalid)?;
        let selected: HashSet<_> = raw.iter().map(basal_core::pyjson::text).collect();
        if (tool && !raw.iter().all(Value::is_string))
            || selected.len() != raw.len()
            || !selected.iter().all(|key| probabilities.contains_key(key))
        {
            return Err(invalid);
        }
        return Ok(None);
    }

    let mut body = json!({"state": "", "questions": {"q": {}}});
    for field in ["type", "criteria", "tools", "multi", "extra"] {
        if let Some(value) = question.get(field) {
            body["questions"]["q"][field] = value.clone();
        }
    }
    let parsed = parse_request_for_format(&body, Dialect::Upstream, PromptFormat::Two).map_err(|_| invalid)?;
    let item = parsed.items.into_iter().next().ok_or(invalid)?;
    if item.multi_spec().is_none() || item.keys.len() != probabilities.len() {
        return Err(invalid);
    }
    let mut remaining: HashSet<_> = keys.iter().collect();
    let mut expected = 1.0;
    for (i, key) in item.keys.into_iter().enumerate() {
        let &p = probabilities.get(&key).ok_or(invalid)?;
        let typed = match &item.scalar_keys {
            Some(values) => values.get(i).and_then(canonical_label).ok_or(invalid)?,
            None => Value::String(key),
        };
        expected *= if remaining.remove(&typed) { p } else { 1.0 - p };
    }
    let tolerance = (probabilities.len() + 2) as f64 * f64::EPSILON;
    if !remaining.is_empty() || confidence.is_some_and(|p| (p - expected).abs() > tolerance) {
        return Err(invalid);
    }
    Ok(confidence)
}

/// Use the probability of the selected key when a decision rule overrides argmax.
fn confidence(answer: &Value, probabilities: &BTreeMap<String, f64>) -> Result<Option<f64>, Issue> {
    let invalid = Issue::InvalidAnswer;
    let rule = &answer["decision"];
    let confidence = if let Some(key) = rule.get("key") {
        let key = key.as_str().ok_or(invalid)?;
        let selected = *probabilities.get(key).ok_or(invalid)?;
        if rule.get("probability").is_some_and(|p| probability(p) != Some(selected)) {
            return Err(invalid);
        }
        if let Some(index) = rule.get("index") {
            let i = usize::try_from(index.as_u64().ok_or(invalid)?).map_err(|_| invalid)?;
            if answer["probabilities"].as_object().and_then(|m| m.keys().nth(i)).map(String::as_str) != Some(key) {
                return Err(invalid);
            }
        }
        Some(selected)
    } else if let Some(c) = answer.get("confidence") {
        if c.is_null() {
            None
        } else {
            Some(probability(c).ok_or(invalid)?)
        }
    } else {
        probabilities.values().copied().reduce(f64::max)
    };
    Ok(confidence)
}

pub(super) fn failure(row: &Value) -> Option<Issue> {
    if let Some(status) = row.get("status").or_else(|| row.get("http_status")) {
        match status.as_u64() {
            Some(200) => {}
            Some(n @ 100..=599) => return Some(Issue::Http(n as u16)),
            _ => return Some(Issue::InvalidResponse),
        }
    }
    (!row["error"].is_null() || !row["response"]["error"].is_null()).then_some(Issue::RequestError)
}

pub(super) fn response(row: &Value, request: &Value, threshold: f64) -> Reply {
    if let Some(issue) = failure(row) {
        return Err(issue);
    }
    let body = row.get("response").unwrap_or(row);
    if body.is_null() {
        return Err(Issue::Missing);
    }
    let values = body["answers"].as_object().ok_or(Issue::InvalidResponse)?;
    let questions = request["questions"].as_object();
    if values.is_empty() && questions.is_none() {
        return Err(Issue::InvalidResponse);
    }
    let mut answers = BTreeMap::new();
    for (name, value) in values {
        let question = &request["questions"][name];
        let result = if questions.is_some_and(|q| !q.contains_key(name)) {
            Err(Issue::UnexpectedQuestion)
        } else if value.is_null() {
            Err(Issue::Skipped)
        } else if value.get("error").is_some() {
            Err(Issue::QuestionError)
        } else {
            decision(question, value, body, threshold)
        };
        answers.insert(
            name.clone(),
            match result {
                Ok(answer) => Observation::Decision(answer),
                Err(issue) => Observation::Issue(issue),
            },
        );
    }
    if let Some(questions) = questions {
        for name in questions.keys() {
            answers.entry(name.clone()).or_insert(Observation::Issue(Issue::Missing));
        }
    }
    let cached = row["cache"] == "hit" || body["cache"] == "hit";
    let metric = |key: &str| {
        [&body["usage"], &row["resources"], &body["resources"], row]
            .into_iter()
            .find_map(|source| source.get(key))?
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0 && !cached)
    };
    Ok(Response {
        model: body["model"].as_str().map(str::to_owned),
        signature: body["serving"]["signature_sha256"]
            .as_str()
            .or_else(|| body["cascade"]["signature_sha256"].as_str())
            .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_owned),
        answers,
        latency_ms: metric("latency_ms"),
        gpu_ms: metric("gpu_ms"),
        rss_mb: metric("rss_mb"),
        vram_mb: metric("vram_mb"),
        cached,
    })
}

// Format 2 normalizes in FP32, as in cascade_answer::check_answer.
fn unit_mass(total: f64, n: usize) -> bool {
    (total - 1.0).abs() <= (n + 2) as f64 * f64::from(f32::EPSILON)
}

/// The archived calibration comparison holds two vectors in a single row, with no request or flags.
pub(super) fn readout(row: &Value, threshold: f64) -> Reply {
    if let Some(issue) = failure(row) {
        return Err(issue);
    }
    if row.is_null() {
        return Err(Issue::Missing);
    }
    let p = row["p_cal"]
        .as_array()
        .filter(|v| v.len() >= 2)
        .ok_or(Issue::InvalidReadout)?
        .iter()
        .map(probability)
        .collect::<Option<Vec<_>>>()
        .ok_or(Issue::InvalidReadout)?;
    if !unit_mass(p.iter().sum(), p.len()) {
        return Err(Issue::InvalidReadout);
    }
    let best = basal_core::decision::argmax(&p);
    let decision = Decision {
        kind: "argmax".into(),
        answer: best.into(),
        confidence: Some(p[best]),
        refused: None,
        automated: Some(p[best] >= threshold),
        probabilities: p.into_iter().enumerate().map(|(i, v)| (i.to_string(), v)).collect(),
    };
    Ok(Response {
        answers: BTreeMap::from([("argmax".into(), Observation::Decision(decision))]),
        ..Response::default()
    })
}
