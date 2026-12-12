//! Shared by the HTTP client and the stdio bridge. Pin the server's review policy for the session.

use crate::cascade_answer::check_answer;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::OnceCell;

#[derive(Deserialize)]
pub(crate) struct Catalog {
    models: Vec<Physical>,
    #[serde(default)]
    cascades: Vec<Declaration>,
}

#[derive(Deserialize)]
struct Physical {
    name: String,
}

#[derive(Deserialize)]
pub(crate) struct Declaration {
    name: String,
    routes: Vec<String>,
    signature_sha256: String,
    #[serde(rename = "available")]
    _available: bool,
    // Only server declarations get a cache entry, never arbitrary names from a JSONL stream.
    #[serde(skip)]
    pub(super) policy: OnceCell<Policy>,
}

impl Catalog {
    pub(crate) fn lookup(&self, name: &str) -> Result<Option<&Declaration>> {
        let mut matches = self.cascades.iter().filter(|c| c.name == name);
        let declaration = matches.next();
        if self.models.iter().any(|m| m.name == name) {
            ensure!(declaration.is_none(), "ambiguous physical model and cascade in /v1/models");
            return Ok(None);
        }
        let declaration = declaration.context("server does not declare the requested cascade in /v1/models")?;
        ensure!(matches.next().is_none(), "duplicate cascade in /v1/models");
        Ok(Some(declaration))
    }
}

#[derive(Clone)]
pub(crate) struct Policy {
    name: String,
    signature: String,
    levels: u64,
}

impl Declaration {
    pub(crate) fn verify(&self, capabilities: &Value, path: &str) -> Result<Policy> {
        let router = &capabilities["router"];
        ensure!(
            capabilities["model"] == self.name
                && capabilities["mode"] == "cascade"
                && router["version"] == 1
                && router["policy"] == "review",
            "server did not confirm the requested review cascade v1 in /v1/capabilities"
        );
        ensure!(
            self.routes.iter().any(|route| route == path)
                && capabilities["endpoints"].as_array().is_some_and(|routes| routes.iter().any(|route| route == path)),
            "server does not declare {path} for the cascade"
        );
        ensure!(
            self.signature_sha256.len() == 64
                && self.signature_sha256.bytes().all(|b| b.is_ascii_hexdigit())
                && router["signature_sha256"] == self.signature_sha256,
            "invalid or inconsistent cascade signature in discovery"
        );
        // Availability is a snapshot. Let the server decide admission and return its current status.
        let levels = router["levels"].as_u64().context("missing cascade level count")?;
        ensure!(
            (2..=4).contains(&levels)
                && router["available"].is_boolean()
                && matches!(router["deadline_ms"].as_u64(), Some(1..=600_000))
                && router["max_questions"] == 64,
            "invalid cascade limits or availability in /v1/capabilities"
        );
        Ok(Policy { name: self.name.clone(), signature: self.signature_sha256.clone(), levels })
    }
}

pub(crate) struct Expected<'a> {
    policy: &'a Policy,
    questions: serde_json::Map<String, Value>,
    per_question: bool,
    trace: bool,
}

impl Policy {
    /// Move the question definitions out of the request to verify option order and scalar keys on reply.
    pub(crate) fn expect_response(&self, mut body: Value) -> Expected<'_> {
        let questions = match body.get_mut("questions").map(Value::take) {
            Some(Value::Object(questions)) if questions.len() <= 64 => questions,
            _ => Default::default(),
        };
        Expected {
            policy: self,
            questions,
            per_question: body["errors"] == "per_question",
            trace: body["trace"] == true,
        }
    }
}

pub(crate) fn verify_response(expected: Option<Expected<'_>>, response: &Value) -> Result<()> {
    if let Some(expected) = expected {
        return expected.verify(response);
    }
    // A restart may turn a previously physical name into an alias. Never strip its review metadata.
    ensure!(response["cascade"]["policy"] != "review", "unexpected review cascade response for a physical model");
    Ok(())
}

impl Expected<'_> {
    fn verify(&self, response: &Value) -> Result<()> {
        let cascade = &response["cascade"];
        ensure!(
            response["model"] == self.policy.name
                && cascade["version"] == 1
                && cascade["policy"] == "review"
                && cascade["signature_sha256"] == self.policy.signature,
            "response does not match the requested review cascade v1 and signature"
        );
        let below = cascade["below"].as_array().context("missing cascade thresholds")?;
        let valid_threshold = |v: &Value| v.as_f64().is_some_and(|p| p > 0.0 && p <= 1.0);
        ensure!(
            below.len() as u64 + 1 == self.policy.levels
                && below.iter().all(valid_threshold)
                && valid_threshold(&cascade["review_below"]),
            "invalid cascade thresholds"
        );
        let mut escalated = cascade["escalated"].as_array().context("missing cascade.escalated")?.iter();
        let mut human = cascade["human"].as_array().context("missing cascade.human")?.iter();
        let usage = &response["usage"];
        let calls = usage["cascade_calls"].as_u64().context("missing usage.cascade_calls")?;
        ensure!(
            (1..=self.policy.levels).contains(&calls)
                && usage["input_tokens"].is_u64()
                && usage["output_tokens"].is_u64()
                && usage.get("skipped").is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)),
            "invalid cascade usage"
        );
        let mut errors = match usage.get("errors") {
            None => [].iter(),
            Some(ids) => ids.as_array().context("invalid usage.errors")?.iter(),
        };
        let answers = response["answers"].as_object().context("missing cascade answers")?;
        ensure!(
            !self.questions.is_empty() && answers.keys().eq(self.questions.keys()),
            "cascade answer IDs do not match the request"
        );
        if self.trace {
            ensure!(
                response["trace"].as_object().is_some_and(|t| t.len() == answers.len()),
                "invalid cascade trace map"
            );
            check_steps(&cascade["steps"], calls, &self.policy.name, answers)?;
        }
        for ((id, question), answer) in self.questions.iter().zip(answers.values()) {
            let trace = self.trace.then(|| &response["trace"][id]);
            if answer.get("error").is_some() {
                ensure!(
                    self.per_question
                        && trace.is_none_or(|t| t["action"] == "error")
                        && answer["error"].is_string()
                        && answer["code"].is_string()
                        && errors.next().and_then(Value::as_str) == Some(id.as_str())
                        && ["automated", "abstain", "level", "model", "answered_by", "type"]
                            .iter()
                            .all(|k| answer.get(*k).is_none()),
                    "invalid cascade question error"
                );
                continue;
            }
            let (confidence, _) = check_answer(question, answer, trace)?;
            let level = answer["level"].as_u64().context("missing cascade answer level")?;
            let source = if level == 1 { "first" } else { "escalated" };
            ensure!(
                (1..=calls).contains(&level)
                    && answer["model"].as_str().is_some_and(|m| !m.is_empty() && m != self.policy.name)
                    && answer["answered_by"] == source
                    && (level == 1 || escalated.next().and_then(Value::as_str) == Some(id.as_str())),
                "inconsistent cascade answer provenance"
            );
            let abstain = answer["abstain"].as_bool().context("missing cascade abstain flag")?;
            ensure!(answer["automated"].as_bool() == Some(!abstain), "inconsistent cascade automation flags");
            // Only the last configured level uses the review threshold, even if the cascade stopped early.
            let threshold = below
                .get((level - 1) as usize)
                .unwrap_or(&cascade["review_below"])
                .as_f64()
                .context("invalid cascade threshold")?;
            if let Some(trace) = trace {
                let action = if abstain { "abstain" } else { "answer" };
                ensure!(
                    trace["action"] == action
                        && trace.get("routing_threshold").is_none_or(|v| v.as_f64() == Some(threshold)),
                    "inconsistent cascade trace"
                );
            }
            if abstain {
                ensure!(
                    level == self.policy.levels
                        && human.next().and_then(Value::as_str) == Some(id.as_str())
                        && (answer["routing_reason"] == "model_abstained"
                            || (answer["routing_reason"] == "below_review_threshold" && confidence < threshold)),
                    "inconsistent cascade abstention"
                );
            } else {
                ensure!(
                    confidence >= threshold && answer.get("routing_reason").is_none(),
                    "inconsistent automated cascade answer"
                );
            }
        }
        ensure!(
            human.next().is_none() && escalated.next().is_none() && errors.next().is_none(),
            "unexpected IDs in cascade summary"
        );
        Ok(())
    }
}

fn check_steps(steps: &Value, calls: u64, alias: &str, answers: &serde_json::Map<String, Value>) -> Result<()> {
    let steps = steps.as_array().context("missing cascade steps")?;
    ensure!(steps.len() as u64 == calls, "incomplete cascade steps");
    let timing = |v: &Value| v.is_null() || v.as_f64().is_some_and(|ms| ms.is_finite() && ms >= 0.0);
    let mut remaining = answers.len() as u64;
    for (i, step) in steps.iter().enumerate() {
        let count = step["questions"].as_u64().context("missing cascade step question count")?;
        let model = step["model"].as_str().context("missing cascade step model")?;
        ensure!(
            step["level"] == i + 1
                && !model.trim().is_empty()
                && model != alias
                && !steps[..i].iter().any(|s| s["model"] == model)
                && (1..=remaining).contains(&count)
                && (i > 0 || count == remaining)
                && matches!(step["lane"].as_str(), Some("main" | "long"))
                && step.get("queue_ms").is_some_and(timing)
                && step.get("compute_ms").is_some_and(timing),
            "invalid cascade step"
        );
        // Errors have no level, so the next call may contain fewer than the remaining questions.
        remaining = count;
        for answer in answers.values().filter(|a| a["level"] == i + 1) {
            ensure!(answer["model"] == model, "cascade answer and step models disagree");
            remaining = remaining.checked_sub(1).context("too many answers for cascade step")?;
        }
    }
    Ok(())
}
