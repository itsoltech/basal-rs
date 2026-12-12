//! One native request, with at most one outstanding subset of independent questions.

use crate::cascade_answer::check_answer;
use anyhow::{bail, ensure, Context, Result};
use basal_core::request::{api_usage_error, truthy, DecideError, FieldError};
use serde_json::{json, Map, Value};

pub(super) struct Session {
    slots: Vec<Slot>,
    per_question: bool,
    trace: bool,
    usage: Usage,
}

/// Keep the request order. Pending slots retain only the explanation of earlier transitions.
struct Slot {
    id: String,
    answer: Option<Value>,
    trace: Option<Value>,
    transitions: String,
}

fn unsupported_rule(path: Vec<Value>) -> DecideError {
    let mut field = FieldError::new(
        path,
        "decision rules cannot be applied through a cascade that replaces answers",
        "value_error",
    );
    field.ctx = Some(json!({"decision_rules_code": "unsupported_routing"}));
    DecideError::Validation(vec![field])
}

impl Session {
    pub(super) fn new(body: &Value) -> Result<Self, DecideError> {
        let fields = body.as_object().ok_or_else(|| api_usage_error("expected a JSON object"))?;
        // Check all selectors first, including explicit nulls and questions the planner could isolate.
        if fields.contains_key("decision_rule") {
            return Err(unsupported_rule(vec!["body".into(), "decision_rule".into()]));
        }
        let questions = body["questions"].as_object().ok_or_else(|| api_usage_error("questions must be an object"))?;
        if let Some((id, _)) = questions.iter().find(|(_, q)| q.get("decision_rule").is_some()) {
            return Err(unsupported_rule(vec![
                "body".into(),
                "questions".into(),
                id.clone().into(),
                "decision_rule".into(),
            ]));
        }
        if !(1..=64).contains(&questions.len()) {
            return Err(api_usage_error("a cascade requires 1 to 64 questions"));
        }
        // New native features must be admitted explicitly. State and option contents are opaque here.
        for field in fields.keys() {
            if !matches!(field.as_str(), "model" | "state" | "questions" | "id" | "group" | "lang" | "trace" | "errors")
            {
                return Err(api_usage_error(format!("unsupported cascade request field: {field}")));
            }
        }
        if !matches!(body["state"], Value::String(_) | Value::Object(_) | Value::Array(_)) {
            return Err(api_usage_error("cascade state must be text, an object or an array"));
        }
        if !body["lang"].is_null() && !matches!(body["lang"].as_str(), Some("en" | "pl")) {
            return Err(api_usage_error("lang must be pl or en"));
        }
        if body.get("trace").is_some_and(|v| !v.is_boolean()) {
            return Err(api_usage_error("trace must be true or false"));
        }
        let per_question = match body.get("errors") {
            None => false,
            Some(mode) if mode == "request" => false,
            Some(mode) if mode == "per_question" => true,
            _ => return Err(api_usage_error("errors must be request or per_question")),
        };
        for question in questions.values() {
            // The native planner owns malformed questions, option counts and error isolation.
            let Some(q) = question.as_object() else { continue };
            if q.get("type").is_some_and(|t| !matches!(t.as_str(), Some("choice" | "noul" | "score"))) {
                return Err(api_usage_error("a cascade supports only choice, noul and score"));
            }
            if truthy(q.get("evidence")) {
                return Err(api_usage_error("a cascade cannot return evidence"));
            }
            for field in q.keys() {
                if !matches!(
                    field.as_str(),
                    "type" | "instructions" | "criteria" | "levels" | "option_keys" | "evidence"
                ) {
                    return Err(api_usage_error(format!("unsupported cascade question field: {field}")));
                }
            }
        }
        let slots = questions
            .keys()
            .map(|id| Slot { id: id.clone(), answer: None, trace: None, transitions: String::new() })
            .collect();
        Ok(Self { slots, per_question, trace: body["trace"] == true, usage: Usage::default() })
    }

    /// Consume one local plan response. Any error invalidates the entire session.
    pub(super) fn accept(
        &mut self,
        body: &mut Value,
        mut response: Value,
        model: &str,
        level: usize,
        threshold: f64,
        last: bool,
    ) -> Result<bool> {
        ensure!(level.checked_sub(1) == Some(self.usage.cascade_calls), "unexpected cascade level");
        ensure!(threshold > 0.0 && threshold <= 1.0, "invalid routing threshold");
        ensure!(response["model"] == model, "unexpected model in cascade response");
        let questions =
            body.get_mut("questions").and_then(Value::as_object_mut).context("missing cascade questions")?;
        let count = questions.len();
        let mut traces = match (self.trace, response.get_mut("trace").map(Value::take)) {
            (true, Some(Value::Object(t))) if t.len() == count => Some(t),
            (false, None) => None,
            _ => bail!("invalid cascade trace map"),
        };
        let answers = response.get_mut("answers").and_then(Value::as_object_mut).context("missing cascade answers")?;
        ensure!(count > 0 && answers.len() == count, "unexpected cascade answer count");

        let mut errors = Vec::new();
        for slot in self.slots.iter_mut().filter(|s| s.answer.is_none()) {
            let question = questions.get(&slot.id).context("missing pending question")?;
            let mut answer = answers.remove(&slot.id).context("missing cascade answer")?;
            let mut trace =
                traces.as_mut().map(|t| t.remove(&slot.id).context("missing question trace")).transpose()?;
            if answer.get("error").is_some() {
                ensure!(self.per_question, "unexpected question error");
                check_error(&answer, trace.as_ref())?;
                errors.push(slot.id.as_str());
            } else {
                let (confidence, refused) = check_answer(question, &answer, trace.as_ref())?;
                let accepted = !refused && confidence >= threshold;
                let escalate = !accepted && !last;
                if let Some(t) = &mut trace {
                    let why = if refused {
                        "refused automation".to_owned()
                    } else {
                        let relation = if accepted { "at or above" } else { "below" };
                        format!("returned confidence {confidence} {relation} routing threshold {threshold}")
                    };
                    slot.transitions.push_str(&format!(". Level {level} ({model}) {why}"));
                    if escalate {
                        slot.transitions.push_str(", escalating to the next model");
                    } else {
                        let Some(Value::String(reason)) = t.get_mut("reason") else { bail!("missing trace reason") };
                        reason.push_str(&slot.transitions);
                        if !accepted {
                            reason.push_str(", human review required");
                            t["action"] = "abstain".into();
                        }
                        t["routing_threshold"] = threshold.into();
                    }
                }
                if escalate {
                    continue;
                }
                answer["level"] = level.into();
                answer["model"] = model.into();
                answer["answered_by"] = if level == 1 { "first" } else { "escalated" }.into();
                answer["automated"] = accepted.into();
                answer["abstain"] = (!accepted).into();
                if !accepted {
                    answer["routing_reason"] =
                        if refused { "model_abstained" } else { "below_review_threshold" }.into();
                }
            }
            // Map::remove may swap the last element into the gap, changing the next plan.
            questions.shift_remove(&slot.id);
            slot.answer = Some(answer);
            slot.trace = trace;
        }
        ensure!(answers.is_empty(), "unexpected question in cascade response");
        self.usage.add(&response["usage"], count, &errors)?;
        Ok(!questions.is_empty())
    }

    pub(super) fn finish(self, alias: &str, below: &[f64], review_below: f64, signature: &str) -> Result<Value> {
        let mut answers = Map::with_capacity(self.slots.len());
        let mut traces = Map::new();
        let mut escalated = Vec::new();
        let mut human = Vec::new();
        let mut errors = Vec::new();
        for slot in self.slots {
            let answer = slot.answer.context("incomplete cascade")?;
            if answer.get("error").is_some() {
                errors.push(Value::String(slot.id.clone()));
            } else {
                if answer["answered_by"] == "escalated" {
                    escalated.push(Value::String(slot.id.clone()));
                }
                if answer["abstain"] == true {
                    human.push(Value::String(slot.id.clone()));
                }
            }
            if self.trace {
                traces.insert(slot.id.clone(), slot.trace.context("missing final question trace")?);
            }
            answers.insert(slot.id, answer);
        }
        let mut result = json!({
            "model": alias, "usage": self.usage,
            "cascade": {"version": 1, "policy": "review", "below": below, "review_below": review_below,
                        "signature_sha256": signature}
        });
        result["answers"] = Value::Object(answers);
        result["cascade"]["escalated"] = Value::Array(escalated);
        result["cascade"]["human"] = Value::Array(human);
        if !errors.is_empty() {
            result["usage"]["errors"] = Value::Array(errors);
        }
        if self.trace {
            result["trace"] = Value::Object(traces);
        }
        Ok(result)
    }
}

fn check_error(answer: &Value, trace: Option<&Value>) -> Result<()> {
    ensure!(
        answer["error"].as_str().is_some_and(|s| !s.is_empty())
            && answer["code"] == "INVALID_REQUEST"
            && answer.get("decision_rules_code").is_none_or(Value::is_string)
            && answer.as_object().is_some_and(|m| m
                .keys()
                .all(|k| matches!(k.as_str(), "error" | "code" | "decision_rules_code" | "detail"))),
        "invalid question error"
    );
    if let Some(t) = trace {
        ensure!(
            t["action"] == "error"
                && t["reason"] == answer["error"]
                && t["chosen"].is_null()
                && t["probabilities"].is_null(),
            "invalid error trace"
        );
    }
    Ok(())
}

#[derive(Default, serde::Serialize)]
struct Usage {
    cascade_calls: usize,
    input_tokens: u64,
    output_tokens: u64,
    questions: u64,
    branches: u64,
    longest_prompt_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    second_order_branches: Option<u64>,
}

impl Usage {
    fn add(&mut self, usage: &Value, count: usize, errors: &[&str]) -> Result<()> {
        let failed = match usage.get("errors") {
            None => &[][..],
            Some(Value::Array(names)) => names.as_slice(),
            _ => bail!("invalid usage.errors"),
        };
        ensure!(failed.iter().map(Value::as_str).eq(errors.iter().copied().map(Some)), "inconsistent usage.errors");
        ensure!(
            usage.get("skipped").is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)),
            "unexpected skipped question"
        );
        ensure!(usage.get("truncated").is_none(), "unexpected truncated cascade input");
        let number = |name: &str| usage[name].as_u64().with_context(|| format!("invalid usage.{name}"));
        let questions = number("questions")?;
        let branches = number("branches")?;
        // Each supported question in the physical plan has one branch. Isolated errors have none.
        let planned = count.checked_sub(errors.len()).context("too many question errors")?;
        ensure!(questions == planned as u64 && branches == questions, "invalid logical usage");
        if self.cascade_calls == 0 {
            self.questions = questions;
            self.branches = branches;
        }
        let input = number("input_tokens")?;
        let longest = number("longest_prompt_tokens")?;
        ensure!(longest <= input, "invalid longest prompt length");
        self.longest_prompt_tokens = self.longest_prompt_tokens.max(longest);
        self.input_tokens = self.input_tokens.checked_add(input).context("input token overflow")?;
        self.output_tokens =
            self.output_tokens.checked_add(number("output_tokens")?).context("output token overflow")?;
        if usage.get("second_order_branches").is_some() {
            let second = number("second_order_branches")?;
            ensure!(second <= branches, "invalid second order branch count");
            let total = self.second_order_branches.get_or_insert(0);
            *total = total.checked_add(second).context("second order branch count overflow")?;
        }
        self.cascade_calls += 1;
        Ok(())
    }
}
