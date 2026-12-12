//! Request-local postprocessing. Ordinary requests retain no extra question JSON.
use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::gates::{self, Gates};
use crate::request::{DecideError, FieldError, Item};
use crate::risk::Policy;
use crate::ModelManifest;

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> DecideError {
    DecideError::Validation(vec![FieldError::new(vec!["body".into(), field.into()], message, "value_error")])
}

pub(crate) fn validate(body: &Value) -> Result<bool, DecideError> {
    // Owned wire adapters normalize this alias before planning. Never silently run text-only
    // inference on a borrowed request from a library caller.
    if !body["images"].is_null() {
        return Err(invalid("images", "pass images as media entries when calling the engine directly"));
    }
    if body.get("trace").is_some_and(|v| !v.is_boolean()) {
        return Err(invalid("trace", "trace must be true or false"));
    }
    match body.get("errors") {
        None => Ok(false),
        Some(Value::String(mode)) if mode == "request" => Ok(false),
        Some(Value::String(mode)) if mode == "per_question" => Ok(true),
        _ => Err(invalid("errors", r#"errors must be "request" or "per_question""#)),
    }
}

pub(crate) fn question_error(message: impl Into<String>) -> Value {
    Value::Object(Map::from_iter([
        ("error".into(), Value::String(message.into())),
        ("code".into(), "INVALID_REQUEST".into()),
    ]))
}

pub(crate) fn refusal_error(name: &str, refusal: crate::rules::Refusal) -> DecideError {
    let mut field = crate::request::qerr(name, &["decision_rule"], refusal.message, "value_error");
    field.ctx = Some(json!({"decision_rules_code":refusal.code}));
    DecideError::Validation(vec![field])
}

/// Retry only named input errors. A malformed envelope, resource failure or backend error must fail the request.
pub(crate) fn isolate(body: &Value, err: &DecideError, errors: &mut Map<String, Value>) -> bool {
    let (DecideError::Validation(fields) | DecideError::Unsupported(fields)) = err else { return false };
    let before = errors.len();
    for field in fields {
        let Some(name) = field.loc.get(2).and_then(Value::as_str).filter(|name| {
            field.loc.get(1).is_some_and(|v| v == "questions") && body["questions"].get(*name).is_some()
        }) else {
            return false;
        };
        let entry = errors.entry(name).or_insert_with(|| question_error(&field.msg));
        if let Some(code) = field.ctx.as_ref().and_then(|v| v.get("decision_rules_code")) {
            entry["decision_rules_code"] = code.clone();
        }
    }
    errors.len() > before
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    gates: Gates,
    policies: HashMap<String, Policy>,
    trace: Option<Map<String, Value>>,
    /// Preserve the user's order, even when some questions never reached the backend.
    order: Vec<String>,
    errors: Map<String, Value>,
    pub(crate) retained: u64,
}

impl Options {
    pub(crate) fn bind(
        body: &Value,
        items: &mut Vec<Item>,
        manifest: &ModelManifest,
        thinking: bool,
        errors: &mut Map<String, Value>,
        per_question: bool,
    ) -> Result<Option<Box<Self>>, DecideError> {
        let Some(questions) = body.get("questions").and_then(Value::as_object) else { return Ok(None) };
        let trace = body["trace"] == true;
        // The ordinary planner validates the media even when every question
        // failed. Its parser cannot lower rank, so retain the precise refusal.
        if per_question && crate::ranking::has_media(body) {
            for (name, error) in errors.iter_mut() {
                if questions[name]["type"] == "rank" && error.get("decision_rules_code").is_none() {
                    *error = question_error(crate::ranking::NO_MEDIA);
                }
            }
        }
        let mut policies = HashMap::new();
        let mut gated = false;
        for item in items.iter() {
            let name = &item.name;
            let q = &questions[name];
            gated |= !q["ask_if"].is_null() || !q["depends_on"].is_null();
            if q["coverage"].is_null() && q["max_error"].is_null() && q.get("decision_rule").is_none() {
                continue;
            }
            let mut policy = match Policy::parse(q, item, manifest) {
                Ok(p) => p,
                Err(msg) if per_question => {
                    errors.insert(name.clone(), question_error(msg));
                    continue;
                }
                Err(msg) => return Err(invalid("questions", msg)),
            };
            if let Err(refusal) = policy.bind_request(body, item, manifest, thinking) {
                if per_question {
                    let mut err = question_error(refusal.message);
                    err["decision_rules_code"] = refusal.code.into();
                    errors.insert(name.clone(), err);
                    continue;
                }
                return Err(refusal_error(name, refusal));
            }
            policies.insert(name.clone(), policy);
        }
        if !gated && !trace && policies.is_empty() && errors.is_empty() {
            return Ok(None);
        }
        let gates = gates::build(questions, items, errors, per_question).map_err(|msg| invalid("questions", msg))?;
        let order = if errors.is_empty() {
            vec![]
        } else {
            items.retain(|i| !errors.contains_key(&i.name));
            questions.keys().cloned().collect()
        };
        // An error trace only reads the message. In particular, never retain a
        // rejected rank's candidate list until the media forward finishes.
        let trace = trace.then(|| items.iter().map(|i| (i.name.clone(), questions[&i.name].clone())).collect());
        Ok(Some(Box::new(Self { policies, gates, trace, order, ..Default::default() })))
    }

    pub(crate) fn finish(&mut self, errors: Map<String, Value>, retained: u64) {
        self.errors = errors;
        self.retained = retained;
    }

    pub(crate) fn policy(&self, name: &str) -> Option<&Policy> {
        self.policies.get(name)
    }

    pub(crate) fn complete(&self, response: &mut Value, out: &crate::engine::PlanOutput) {
        let Some(answers) = response.get_mut("answers").and_then(Value::as_object_mut) else { return };
        let skipped = self.gates.apply(answers);
        let mut failed = Vec::with_capacity(self.errors.len());
        if !self.errors.is_empty() {
            let mut ordered = Map::with_capacity(self.order.len());
            for name in &self.order {
                let value = if let Some(error) = self.errors.get(name) {
                    failed.push(Value::String(name.clone()));
                    error.clone()
                } else {
                    answers.remove(name).unwrap_or_default()
                };
                ordered.insert(name.clone(), value);
            }
            *answers = ordered;
        }
        if let Some(questions) = &self.trace {
            let mut trace = Map::with_capacity(questions.len());
            for (item, _) in &out.finals {
                let threshold = match &item.ext {
                    crate::request::Ext::Act(a) => a.threshold,
                    crate::request::Ext::Tool(t) => t.threshold,
                    _ => out.policy(self, &item.name).and_then(Policy::threshold),
                };
                trace.insert(
                    item.name.clone(),
                    crate::trace::one(&questions[&item.name], &answers[&item.name], threshold),
                );
            }
            for name in self.errors.keys() {
                trace.insert(name.clone(), crate::trace::one(&Value::Null, &answers[name], None));
            }
            if !self.order.is_empty() {
                trace = self.order.iter().map(|name| (name.clone(), trace.remove(name).unwrap_or_default())).collect();
            }
            response["trace"] = Value::Object(trace);
        }
        if !failed.is_empty() {
            response["usage"]["errors"] = Value::Array(failed);
        }
        if !skipped.is_empty() {
            response["usage"]["skipped"] = skipped.into();
        }
    }
}
