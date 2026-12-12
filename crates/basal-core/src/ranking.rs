//! Lazy rank execution shared by the synchronous engine and the online queue.
//! A session owns one copy of the input, plus the scores of completed chunks.
use serde_json::{json, Map, Value};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use crate::options::{invalid, question_error};
use crate::prompt::{lang_of, Lang};
use crate::rank::Rank;
use crate::request::{prepared_input_bytes, DecideError};
use crate::tokenize::BasalTokenizer;

pub fn contains_rank(body: &Value) -> bool {
    body.get("questions").and_then(Value::as_object).is_some_and(|qs| qs.values().any(|q| q["type"] == "rank"))
}

#[derive(Clone)]
pub struct Settings {
    pub(crate) model: String,
    pub(crate) max_options: usize,
    pub(crate) context: usize,
    pub(crate) tokenizer: Arc<BasalTokenizer>,
    pub(crate) thinking: bool,
    pub(crate) early_exit: Vec<String>,
}

impl Settings {
    fn fits(&self, whole: &Value, instructions: &str) -> bool {
        if prepared_input_bytes(whole).is_err() {
            return false;
        }
        let (Ok(state), Ok(question)) =
            (self.tokenizer.encode(whole["state"].as_str().unwrap_or_default()), self.tokenizer.encode(instructions))
        else {
            return false;
        };
        state.len() <= 16384 && state.len() + question.len() + 96 <= self.context
    }

    pub fn start(&self, mut body: Value, cap: usize) -> Result<Session, DecideError> {
        let per_question = crate::options::validate(&body)?;
        let trace = body["trace"] == true;
        if body.get("state").is_none() {
            return Err(invalid("state", "missing field 'state'"));
        }
        if body.get("facts").is_some() {
            return Err(invalid("facts", crate::request::FACTS_REMOVED));
        }
        if !body["media"].is_null() || !body["images"].is_null() || !body["assets"].is_null() {
            return Err(invalid("media", "rank questions do not take media"));
        }
        if !body["early_exit"].is_null() && !self.early_exit.iter().any(|x| body["early_exit"] == *x) {
            return Err(invalid("early_exit", "early_exit policy unavailable"));
        }
        prepared_input_bytes(&body)?;
        let state = if body["state"].is_null() { String::new() } else { crate::pyjson::text(&body["state"]) };
        let lang = match body.get("lang") {
            None | Some(Value::Null) => lang_of(&state),
            Some(Value::String(s)) if s == "pl" => Lang::Pl,
            Some(Value::String(s)) if s == "en" => Lang::En,
            _ => return Err(invalid("lang", "lang must be pl or en")),
        };
        let mut fields = Map::new();
        for key in ["lang", "model", "early_exit"] {
            if let Some(value) = body.get(key) {
                fields.insert(key.into(), value.clone());
            }
        }
        if self.thinking {
            fields.insert("think".into(), "off".into());
        }
        let fields = Value::Object(fields);
        let qs = body
            .get_mut("questions")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| invalid("questions", "questions must be an object"))?;
        let order = qs.keys().cloned().collect();
        let mut total = 0usize;
        let mut ranks = VecDeque::new();
        let mut answers = Map::new();
        let mut valid = HashSet::new();
        for (name, q) in qs.iter().filter(|(_, q)| q["type"] == "rank") {
            if let Err(refusal) = crate::rules::check_selector(name, q) {
                if !per_question {
                    return Err(crate::options::refusal_error(name, refusal));
                }
                let mut error = question_error(&refusal.message);
                error["decision_rules_code"] = refusal.code.into();
                answers.insert(name.clone(), error);
                continue;
            }
            let parsed = Rank::parse(name, q, self.max_options, lang, cap).and_then(|mut rank| {
                rank.prepare(&state, &fields, crate::budget::MAX_BRANCHES, |whole| {
                    self.fits(whole, q["instructions"].as_str().unwrap_or_default())
                })?;
                Ok(rank)
            });
            match parsed {
                Ok(rank) => {
                    total = total.saturating_add(rank.len());
                    if total > cap {
                        return Err(invalid("questions",format!("{total} rank candidates in this request, more than the {cap} this server takes per request (basal-serve --rank-max-candidates)")));
                    }
                    valid.insert(name.clone());
                    ranks.push_back((name.clone(), rank));
                }
                Err(message) if per_question => {
                    answers.insert(name.clone(), question_error(&message));
                }
                Err(message) => return Err(invalid("questions", message)),
            }
        }
        // Keep ordinary questions in one forward. Successful rank questions may be
        // dependencies but cannot provide a condition for ask_if.
        qs.retain(|name, q| {
            if q["type"] == "rank" {
                return false;
            }
            if let Some(names) = q.get_mut("depends_on").and_then(Value::as_array_mut) {
                names.retain(|n| !n.as_str().is_some_and(|n| valid.contains(n)));
            }
            !answers.contains_key(name)
        });
        let other = !qs.is_empty();
        let mut response = json!({"model":self.model,"usage":{"questions":0,"branches":0,"requests":0,"input_tokens":0,"output_tokens":0,"longest_prompt_tokens":0}});
        if self.thinking {
            response["usage"]["think_questions"] = 0.into();
        }
        Ok(Session {
            state,
            fields,
            ranks,
            order,
            answers,
            other: other.then_some(body),
            trace,
            thinking: self.thinking,
            per_question,
            response,
            traces: Map::new(),
            cursor: 0,
            pending: 0,
            failed: false,
        })
    }
}

pub struct Session {
    state: String,
    fields: Value,
    ranks: VecDeque<(String, Rank)>,
    order: Vec<String>,
    answers: Map<String, Value>,
    traces: Map<String, Value>,
    other: Option<Value>,
    response: Value,
    trace: bool,
    thinking: bool,
    per_question: bool,
    cursor: usize,
    pending: usize,
    failed: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum Part {
    Ordinary,
    Screen(usize),
    Choice,
}

impl Session {
    /// Metadata for the review log, before the next screen may advance the session.
    pub fn log_part(&self, part: Part) -> Option<Value> {
        let (name, rank) = self.ranks.front()?;
        match part {
            Part::Ordinary => None,
            Part::Screen(i) => Some(json!({"question":name,"step":"screen","chunk":i,"chunks":rank.chunks()})),
            Part::Choice => Some(json!({"question":name,"step":"choice"})),
        }
    }

    /// Returns None at a barrier (pending scores) or after the final answer.
    pub fn work(&mut self) -> Result<Option<(Part, Value)>, DecideError> {
        if let Some(other) = self.other.take() {
            self.pending = 1;
            return Ok(Some((Part::Ordinary, other)));
        }
        let Some((_, rank)) = self.ranks.front() else { return Ok(None) };
        if self.cursor == 0 && self.pending > 0 || self.failed {
            return Ok(None);
        }
        let body = if self.cursor < rank.chunks() {
            let i = self.cursor;
            self.cursor += 1;
            (Part::Screen(i), rank.screen(&self.state, &self.fields, i).map_err(|e| invalid("questions", e))?)
        } else if self.pending == 0 {
            let Some(body) = rank.choice(&self.state, &self.fields).map_err(|e| invalid("questions", e))? else {
                return Err(anyhow::anyhow!("rank choice already completed").into());
            };
            (Part::Choice, body)
        } else {
            return Ok(None);
        };
        self.pending += 1;
        Ok(Some(body))
    }

    pub fn accept(&mut self, part: Part, result: Result<Value, DecideError>) -> Result<(), DecideError> {
        self.pending = self.pending.checked_sub(1).ok_or_else(|| anyhow::anyhow!("unsolicited rank result"))?;
        let mut sub = match result {
            Ok(v) => v,
            Err(e)
                if self.per_question && !matches!(part, Part::Ordinary) && !matches!(e, DecideError::Internal(_)) =>
            {
                self.fail(e.to_upstream_json()["error"].as_str().unwrap_or("invalid rank request"))?;
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        if self.failed {
            return self.fail("rank request failed");
        }
        let usage = &mut self.response["usage"];
        for key in [
            "input_tokens",
            "output_tokens",
            "branches",
            "think_questions",
            "reasoning_tokens",
            "longest_prompt_tokens",
        ] {
            if let Some(n) = sub["usage"][key].as_u64() {
                let old = usage[key].as_u64().unwrap_or_default();
                usage[key] = if key == "longest_prompt_tokens" { n.max(old) } else { n.saturating_add(old) }.into();
            }
        }
        usage["requests"] = (usage["requests"].as_u64().unwrap_or_default() + 1).into();
        if matches!(part, Part::Ordinary) {
            if let Value::Object(m) = sub["answers"].take() {
                self.answers.extend(m);
            }
            if let Some(Value::Object(m)) = sub.get_mut("trace").map(Value::take) {
                self.traces = m;
            }
            for key in ["skipped", "truncated"] {
                if let Some(v) = sub["usage"].get_mut(key) {
                    usage[key] = v.take();
                }
            }
            return Ok(());
        }
        let (name, rank) = self.ranks.front_mut().ok_or_else(|| anyhow::anyhow!("missing rank question"))?;
        let result = match part {
            Part::Screen(i) => rank.record(i, &sub).and_then(|()| {
                if self.pending > 0 || self.cursor < rank.chunks() || rank.needs_choice() {
                    Ok(None)
                } else {
                    rank.finish(None).map(Some)
                }
            }),
            Part::Choice => rank.finish(Some(&sub)).map(Some),
            Part::Ordinary => return Err(anyhow::anyhow!("unexpected ordinary rank result").into()),
        };
        match result {
            Ok(Some(mut answer)) => {
                if self.thinking {
                    answer["meta"] = json!({"think":{"used":false,"tokens":0}});
                }
                self.answers.insert(name.clone(), answer);
                self.advance();
            }
            Ok(None) => {}
            Err(message) if self.per_question => self.fail(&message)?,
            Err(message) => return Err(invalid("questions", message)),
        }
        Ok(())
    }

    fn fail(&mut self, message: &str) -> Result<(), DecideError> {
        let (name, _) = self.ranks.front().ok_or_else(|| anyhow::anyhow!("missing failed rank question"))?;
        self.answers.entry(name.clone()).or_insert_with(|| question_error(message));
        self.failed = true;
        if self.pending == 0 {
            self.advance();
        }
        Ok(())
    }

    fn advance(&mut self) {
        self.ranks.pop_front();
        self.cursor = 0;
        self.failed = false;
    }

    pub fn finish(mut self) -> Result<Value, DecideError> {
        let mut ordered = Map::with_capacity(self.order.len());
        let mut trace = Map::new();
        let mut errors = Vec::new();
        for name in self.order {
            let a = self.answers.remove(&name).ok_or_else(|| anyhow::anyhow!("missing rank answer"))?;
            if !a["error"].is_null() {
                errors.push(Value::String(name.clone()));
            }
            if self.trace {
                let t =
                    self.traces.remove(&name).unwrap_or_else(|| crate::trace::one(&json!({"type":"rank"}), &a, None));
                trace.insert(name.clone(), t);
            }
            ordered.insert(name, a);
        }
        self.response["usage"]["questions"] = ordered.len().saturating_sub(errors.len()).into();
        if !errors.is_empty() {
            self.response["usage"]["errors"] = Value::Array(errors);
        }
        self.response["answers"] = Value::Object(ordered);
        if self.trace {
            self.response["trace"] = Value::Object(trace);
        }
        Ok(self.response)
    }
}
