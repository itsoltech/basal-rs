//! Lazy rank execution shared by the synchronous engine and the online queue.
//! A session owns one copy of the input, plus the scores of completed chunks.
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::Arc;

use crate::options::{invalid, question_error};
use crate::prompt::{lang_of, Lang, OptionOrders};
use crate::rank::Rank;
use crate::request::{prepared_input_bytes, DecideError, Dialect};
use crate::tokenize::BasalTokenizer;

pub fn contains_rank(body: &Value) -> bool {
    body.get("questions").and_then(Value::as_object).is_some_and(|qs| qs.values().any(|q| q["type"] == "rank"))
}

/// With media, per-question isolation rejects every rank before inference.
/// Keep these requests on the ordinary media queue, including its admission limits.
pub fn needs_session(body: &Value) -> bool {
    contains_rank(body) && !(body["errors"] == "per_question" && has_media(body))
}

pub(crate) const NO_MEDIA: &str = "rank questions do not take media";

pub(crate) fn has_media(body: &Value) -> bool {
    ["media", "images", "assets"].iter().any(|key| !body[*key].is_null())
}

#[derive(Clone)]
pub struct Settings {
    pub(crate) model: String,
    pub(crate) max_options: usize,
    pub(crate) context: usize,
    pub(crate) tokenizer: Arc<BasalTokenizer>,
    pub(crate) thinking: Option<crate::thinking::ThinkCaps>,
    pub(crate) early_exit: Option<crate::early_exit::ExitCaps>,
    pub(crate) orders: OptionOrders,
    pub(crate) max_prompt_bytes: usize,
}

impl Settings {
    fn fits(&self, rank: &Rank, state: &str, fields: &Value, instructions: &str, bytes: usize) -> bool {
        let state = rank.listing(state, 0..rank.len());
        // The two-order host budget includes at least one byte per character
        // and more than both noul options per question. Only a tighter prompt
        // limit needs rank.fits' separate count of Unicode characters.
        if bytes > self.max_prompt_bytes {
            let lang = match fields["lang"].as_str() {
                Some("pl") => Some(Lang::Pl),
                Some("en") => Some(Lang::En),
                _ => (lang_of(&state) == Lang::Pl).then_some(Lang::Pl),
            };
            let shared = state.chars().count();
            let text = (0..rank.len()).fold(0usize, |total, i| {
                let question = rank.screen_instruction(i);
                let options = match lang.unwrap_or_else(|| lang_of(&question)) {
                    Lang::Pl => "Tak".len() + "Nie".len(),
                    Lang::En => "Yes".len() + "No".len(),
                };
                total.saturating_add(shared + question.chars().count() + options)
            });
            if text.saturating_mul(self.orders.count(2)) > self.max_prompt_bytes {
                return false;
            }
        }
        let (Ok(state), Ok(question)) = (self.tokenizer.encode(&state), self.tokenizer.encode(instructions)) else {
            return false;
        };
        state.len() <= 16384 && state.len() + question.len() + 96 <= self.context
    }

    pub fn start(&self, body: Value, cap: usize) -> Result<Session, DecideError> {
        self.start_with_admission(body, cap, |_| Ok(()))
    }

    /// Reserve the expanded bytes of each whole-list probe before rendering it.
    /// Admission failures abort the request, even with per-question isolation.
    pub fn start_with_admission<E: From<DecideError>>(
        &self,
        mut body: Value,
        cap: usize,
        mut admit: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<Session, E> {
        let per_question = crate::options::validate(&body)?;
        let trace = body["trace"] == true;
        let thinking = crate::thinking::ThinkRequest::parse(&body, self.thinking.as_ref())?.enabled;
        crate::early_exit::request_policy(&body, self.early_exit.as_ref(), Dialect::Upstream)?;
        if body.get("state").is_none() {
            return Err(invalid("state", "missing field 'state'").into());
        }
        if body.get("facts").is_some() {
            return Err(invalid("facts", crate::request::FACTS_REMOVED).into());
        }
        let media = has_media(&body);
        if media && !per_question {
            return Err(invalid("media", NO_MEDIA).into());
        }
        prepared_input_bytes(&body)?;
        let state = if body["state"].is_null() { String::new() } else { crate::pyjson::text(&body["state"]) };
        let state_bytes = Rank::state_bytes(&state);
        let lang = match body.get("lang") {
            None | Some(Value::Null) => lang_of(&state),
            Some(Value::String(s)) if s == "pl" => Lang::Pl,
            Some(Value::String(s)) if s == "en" => Lang::En,
            _ => return Err(invalid("lang", "lang must be pl or en").into()),
        };
        let mut fields = Map::new();
        for key in ["lang", "model", "early_exit"] {
            if let Some(value) = body.get(key) {
                fields.insert(key.into(), value.clone());
            }
        }
        if thinking {
            fields.insert("think".into(), "off".into());
        }
        let fields = Value::Object(fields);
        let qs = body
            .get_mut("questions")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| invalid("questions", "questions must be an object"))?;
        crate::gates::check_limit(qs).map_err(|why| invalid("questions", why))?;
        let order = qs.keys().cloned().collect();
        let mut total = 0usize;
        let mut ranks = VecDeque::new();
        let mut errors = Map::new();
        // In per_question mode the ordinary planner owns the whole media
        // request, including validation and isolation of unsupported ranks.
        for (name, q) in qs.iter_mut().filter(|(_, q)| !media && q["type"] == "rank") {
            // Only the name and type are needed for dependency resolution.
            let q = std::mem::replace(q, json!({"type":"rank"}));
            if let Err(refusal) = crate::rules::check_selector(name, &q) {
                if !per_question {
                    return Err(crate::options::refusal_error(name, refusal).into());
                }
                let mut error = question_error(refusal.message);
                error["decision_rules_code"] = refusal.code.into();
                errors.insert(name.clone(), error);
                continue;
            }
            let parsed = Rank::parse(name, &q, self.max_options, lang, cap);
            let probe = parsed.as_ref().ok().and_then(|rank| rank.probe_bytes(state_bytes));
            let eligible = probe.filter(|&bytes| bytes <= crate::budget::MAX_TEXT_BYTES);
            if let Some(size) = eligible {
                admit(size)?;
            }
            let parsed = parsed.and_then(|mut rank| {
                // At or below the automatic chunk size either probe outcome gives one
                // identical screen. Keep the admission check and reuse its byte count.
                let whole = rank.len() > crate::rank::CHUNK
                    && eligible.is_some_and(|size| {
                        self.fits(&rank, &state, &fields, q["instructions"].as_str().unwrap_or_default(), size)
                    });
                rank.prepare_session(state_bytes, probe, whole)?;
                Ok(rank)
            });
            match parsed {
                Ok(rank) => {
                    total = total.saturating_add(rank.len());
                    if total > cap {
                        return Err(invalid("questions", format!(
                            "{total} rank candidates in this request, more than the {cap} this server takes per request \
                             (basal-serve --rank-max-candidates)"
                        )).into());
                    }
                    ranks.push_back((name.clone(), rank));
                }
                Err(message) if per_question => {
                    errors.insert(name.clone(), question_error(message));
                }
                Err(message) => return Err(invalid("questions", message).into()),
            }
        }
        let other = qs.len() > ranks.len() + errors.len();
        if other && !media {
            crate::gates::admit_ranks(qs, &mut errors, per_question).map_err(|why| invalid("questions", why))?;
        }
        let response =
            json!({"model":self.model,"usage":{"questions":0,"branches":0,"input_tokens":0,"output_tokens":0}});
        let mut session = Session {
            state,
            state_bytes,
            fields,
            ranks,
            order,
            answers: Map::new(),
            errors,
            other: other.then_some(body),
            trace,
            thinking,
            per_question,
            response,
            rank_usage: Value::Null,
            traces: Map::new(),
            cursor: 0,
            pending: 0,
            failed: false,
        };
        if !per_question || session.ranks.is_empty() {
            session.resolve_ordinary()?;
        }
        Ok(session)
    }
}

pub struct Session {
    state: String,
    state_bytes: usize,
    fields: Value,
    ranks: VecDeque<(String, Rank)>,
    order: Vec<String>,
    answers: Map<String, Value>,
    errors: Map<String, Value>,
    traces: Map<String, Value>,
    other: Option<Value>,
    response: Value,
    rank_usage: Value,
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

fn add_usage(total: &mut Value, usage: &Value) {
    for key in
        ["input_tokens", "output_tokens", "branches", "think_questions", "reasoning_tokens", "longest_prompt_tokens"]
    {
        if let Some(n) = usage[key].as_u64() {
            let old = total[key].as_u64().unwrap_or_default();
            total[key] = if key == "longest_prompt_tokens" { n.max(old) } else { n.saturating_add(old) }.into();
        }
    }
    let requests = total["requests"].as_u64().unwrap_or_default();
    total["requests"] = requests.saturating_add(usage["requests"].as_u64().unwrap_or(1)).into();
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
        self.work_with_admission(|_| Ok(())).map(|work| work.map(|(part, body, _)| (part, body)))
    }

    // Resolve as soon as the rank outcomes are known. If all ordinary questions failed,
    // the dispatcher must finish without waiting for another submission slot.
    fn resolve_ordinary(&mut self) -> Result<(), DecideError> {
        let Some(other) = self.other.as_mut() else { return Ok(()) };
        let media = has_media(other);
        let qs = other["questions"].as_object_mut().ok_or_else(|| anyhow::anyhow!("missing ordinary questions"))?;
        if !media {
            crate::gates::resolve_ranks(qs, &mut self.errors);
        }
        if qs.is_empty() {
            self.other = None;
        }
        Ok(())
    }

    /// Like [Self::work], with admission before constructing a screen or choice.
    /// The returned byte count is the amount passed to `admit`. An admission
    /// error aborts the session and must not be submitted as a question error.
    pub fn work_with_admission<E: From<DecideError>>(
        &mut self,
        admit: impl FnOnce(usize) -> Result<(), E>,
    ) -> Result<Option<(Part, Value, usize)>, E> {
        loop {
            if let Some(other) = self.other.take_if(|_| !self.per_question || self.ranks.is_empty()) {
                let bytes = prepared_input_bytes(&other)?;
                admit(bytes)?;
                self.pending = 1;
                return Ok(Some((Part::Ordinary, other, bytes)));
            }
            let Some((_, rank)) = self.ranks.front() else { return Ok(None) };
            if self.cursor == 0 && self.pending > 0 || self.failed {
                return Ok(None);
            }
            let (part, size, choice) = if self.cursor < rank.chunks() {
                (Part::Screen(self.cursor), rank.screen_bytes(self.cursor), None)
            } else if self.pending == 0 {
                let short = rank.shortlist().map_err(|e| invalid("questions", e))?;
                if short.is_empty() {
                    return Err(DecideError::Internal(anyhow::anyhow!("rank choice already completed")).into());
                }
                (Part::Choice, rank.choice_bytes(self.state_bytes, &short), Some(short))
            } else {
                return Ok(None);
            };
            let bytes = match size {
                Ok(bytes) => bytes,
                Err(error) => {
                    // Settle a rejected part just like a queued failure. Earlier
                    // screens may still be pending when a later one is rejected.
                    self.pending += 1;
                    self.accept(part, Err(error))?;
                    continue;
                }
            };
            admit(bytes)?;
            let body = if let Some(short) = choice {
                rank.choice_body(&self.state, &self.fields, short)
            } else {
                let i = self.cursor;
                self.cursor += 1;
                rank.screen(&self.state, &self.fields, i)
            }
            .map_err(|e| invalid("questions", e))?;
            self.pending += 1;
            return Ok(Some((part, body, bytes)));
        }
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
        if matches!(part, Part::Ordinary) {
            if let Value::Object(m) = sub["answers"].take() {
                self.answers.extend(m);
            }
            if let Some(Value::Object(m)) = sub.get_mut("trace").map(Value::take) {
                self.traces = m;
            }
            let usage = &mut self.response["usage"];
            if self.ranks.is_empty() && usage.get("requests").is_none() {
                // No successful ranks left. This is the ordinary request's full
                // usage, including media and adaptive order counts.
                *usage = sub["usage"].take();
            } else if sub["usage"]["questions"] != 0 {
                add_usage(usage, &sub["usage"]);
                for key in ["skipped", "truncated"] {
                    if let Some(v) = sub["usage"].get_mut(key) {
                        usage[key] = v.take();
                    }
                }
            }
            return Ok(());
        }
        // Stage counts locally until every screen and the optional choice
        // succeed. A failed rank contributes nothing, whatever finished first.
        add_usage(&mut self.rank_usage, &sub["usage"]);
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
                add_usage(&mut self.response["usage"], &self.rank_usage);
                self.advance()?;
            }
            Ok(None) => {}
            Err(message) if self.per_question => self.fail(&message)?,
            Err(message) => return Err(invalid("questions", message)),
        }
        Ok(())
    }

    fn fail(&mut self, message: &str) -> Result<(), DecideError> {
        if !self.failed {
            let (name, _) = self.ranks.front().ok_or_else(|| anyhow::anyhow!("missing failed rank question"))?;
            self.errors.insert(name.clone(), question_error(message));
            self.failed = true;
        }
        if self.pending == 0 {
            self.advance()?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<(), DecideError> {
        self.ranks.pop_front();
        self.rank_usage = Value::Null;
        self.cursor = 0;
        self.failed = false;
        if self.ranks.is_empty() {
            self.resolve_ordinary()?;
        }
        Ok(())
    }

    /// True once every subrequest has settled and no further submission is needed.
    pub fn is_finished(&self) -> bool {
        self.pending == 0 && self.ranks.is_empty() && self.other.is_none()
    }

    pub fn finish(mut self) -> Result<Value, DecideError> {
        if !self.is_finished() {
            return Err(anyhow::anyhow!("rank session is incomplete").into());
        }
        let mut ordered = Map::with_capacity(self.order.len());
        let mut trace = Map::new();
        let mut errors = Vec::new();
        for name in self.order {
            let a = self
                .answers
                .remove(&name)
                .or_else(|| self.errors.remove(&name))
                .ok_or_else(|| anyhow::anyhow!("missing rank answer"))?;
            if !a["error"].is_null() {
                errors.push(Value::String(name.clone()));
            }
            if self.trace {
                let t = self.traces.remove(&name).unwrap_or_else(|| crate::trace::one(&Value::Null, &a, None));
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
