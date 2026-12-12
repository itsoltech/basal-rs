//! Portable two-stage ranking from upstream basal/rank.py. A caller submits one screening
//! request per chunk and, when needed, one choice over the best screening scores.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Range;

use serde_json::{json, Map, Value};

use crate::trace::{quote, repr};
use crate::{budget::MAX_TEXT_BYTES, prompt::Lang, pyjson, request::truthy};

/// Default cap across all rank questions in a request.
pub const MAX_CANDIDATES: usize = 10_000;
const MAX_CHUNK: usize = 1_000;
const CHUNK: usize = 50;
const TOP: usize = 20;
const PLACEHOLDER: &str = "{candidate}";

#[derive(Clone, Debug)]
struct Candidate {
    key: String,
    text: String,
    group: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Context {
    Auto,
    Screen,
    Shortlist,
}

#[derive(Clone, Debug)]
struct Part {
    indices: Range<usize>,
    recorded: bool,
}

#[derive(Clone, Debug)]
struct Score {
    index: usize,
    yes: f64,
    score: f64,
}

/// One rank question. The caller owns the shared state and request options throughout.
/// After preparation, chunks may be submitted and recorded in any order.
#[derive(Clone, Debug)]
pub struct Rank {
    name: String,
    instructions: String,
    candidates: Vec<Candidate>,
    label: String,
    title: Option<String>,
    choice_instructions: String,
    context: Context,
    candidates_first: bool,
    prior: Option<Vec<f64>>,
    top: usize,
    limit: usize,
    chunk: Option<usize>,
    parts: Vec<Part>,
    scores: Vec<Score>,
}

impl Rank {
    /// Validate one rank question against the model's option count and the request's candidate cap.
    pub fn parse(name: &str, q: &Value, max_options: usize, lang: Lang, cap: usize) -> Result<Self, String> {
        Self::read(name, q, max_options, lang, cap).map_err(|why| format!("question {}: {why}", quote(name)))
    }

    fn read(name: &str, q: &Value, max_options: usize, lang: Lang, cap: usize) -> Result<Self, String> {
        for field in ["ask_if", "depends_on", "coverage", "max_error", "evidence"] {
            if !q[field].is_null() {
                return Err(format!("{field} is not available on a rank question"));
            }
        }
        let Some(instructions) = q["instructions"].as_str().filter(|s| s.contains(PLACEHOLDER)) else {
            return Err("a rank question needs instructions that name the candidate with {candidate}, \
                        e.g. \"Does {candidate} answer the question?\""
                .into());
        };
        let candidates = candidates(&q["candidates"], cap)?;
        let mut keys = HashMap::with_capacity(candidates.len());
        for (i, candidate) in candidates.iter().enumerate() {
            if keys.insert(candidate.key.as_str(), i).is_some() {
                return Err("candidate keys must be unique".into());
            }
        }
        let top = integer(q, "top", TOP.min(max_options), 0, max_options)?;
        if top == 1 {
            return Err(format!("top must be 0 (no choice) or 2..{max_options}"));
        }
        let context = match q.get("choice_context").map_or(Some("auto"), Value::as_str) {
            Some("auto") => Context::Auto,
            Some("screen") => Context::Screen,
            Some("shortlist") => Context::Shortlist,
            _ => return Err("choice_context must be one of auto, screen, shortlist".into()),
        };
        let candidates_first = match q.get("order").map_or(Some("state_first"), Value::as_str) {
            Some("state_first") => false,
            Some("candidates_first") => true,
            _ => return Err("order must be one of state_first, candidates_first".into()),
        };
        let prior = weights(&q["prior"], &keys)?;
        let label = nonempty(q, "label")?.unwrap_or(match lang {
            Lang::En => "Candidate",
            Lang::Pl => "Kandydat",
        });
        let title = nonempty(q, "list_title")?.map(str::to_owned);
        let choice_instructions = match nonempty(q, "choice_instructions")? {
            Some(s) => s.to_owned(),
            None if lang == Lang::Pl => "Która pozycja najlepiej pasuje?".into(),
            None => format!("Which {} is the best match?", label.to_lowercase()),
        };
        let chunk = integer(q, "chunk", CHUNK, 0, MAX_CHUNK)?;
        let top = if candidates.len() == 1 { 0 } else { top.min(candidates.len()) };
        if context == Context::Screen && top > 0 && chunk > 0 && candidates.len() > chunk {
            return Err(screen_error(pack(&candidates, chunk).len()));
        }
        let limit = integer(q, "limit", candidates.len(), 1, cap)?;
        Ok(Self {
            name: name.into(),
            instructions: instructions.into(),
            candidates,
            label: label.into(),
            title,
            choice_instructions,
            context,
            candidates_first,
            prior,
            top,
            limit,
            chunk: q.get("chunk").map(|_| chunk),
            parts: Vec::new(),
            scores: Vec::new(),
        })
    }

    /// Number of candidates before the output limit.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Empty candidate lists are rejected by [Self::parse].
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Plan ranges and reset any previously recorded answers. For explicit chunk zero,
    /// the caller checks the single screening body against model and server limits.
    pub fn prepare(
        &mut self,
        state: &str,
        fields: &Value,
        max_branches: usize,
        fits: impl FnOnce(&Value) -> bool,
    ) -> Result<(), String> {
        self.parts.clear();
        self.scores.clear();
        if !fields["media"].is_null() || !fields["images"].is_null() {
            return Err("rank questions do not take media".into());
        }
        let auto = max_branches.clamp(1, CHUNK);
        let chunk = self.chunk.unwrap_or(auto);
        let size = if chunk != 0 {
            chunk
        } else if self.len() <= max_branches
            && self.screen_text_fits(self.len())
            && fits(&self.screen_body(state, fields, 0..self.len())?)
        {
            self.len()
        } else {
            auto
        };
        let parts = pack(&self.candidates, size);
        if self.context == Context::Screen && self.top > 0 && parts.len() > 1 {
            return Err(format!("question {}: {}", quote(&self.name), screen_error(parts.len())));
        }
        let largest = parts.iter().map(|p| p.indices.len()).max().unwrap_or_default();
        if !self.screen_text_fits(largest) {
            return Err("rank screening exceeds the host prompt budget; lower chunk".into());
        }
        // A shortlist can be much larger than an individual screening chunk. Each
        // name occurs both in the list and as a choice option.
        if self.name_bytes(self.top).saturating_mul(2) > MAX_TEXT_BYTES {
            return Err("rank choice exceeds the host prompt budget; lower top".into());
        }
        self.parts = parts;
        Ok(())
    }

    fn name_bytes(&self, count: usize) -> usize {
        (1..=count).fold(0usize, |n, i| n.saturating_add(self.label.len() + 2 + i.ilog10() as usize))
    }

    // Bound the multiplicative expansion of label and instructions before allocating the body.
    // The usual prompt budget still applies to the rendered questions and their shared state.
    fn screen_text_fits(&self, count: usize) -> bool {
        let occurrences = self.instructions.matches(PLACEHOLDER).count();
        let literal = self.instructions.len() - occurrences * PLACEHOLDER.len();
        literal.saturating_mul(count).saturating_add(self.name_bytes(count).saturating_mul(occurrences + 1))
            <= MAX_TEXT_BYTES
    }

    /// Number of screening requests, excluding the optional final choice.
    pub fn chunks(&self) -> usize {
        self.parts.len()
    }

    /// Materialize just the requested zero-based chunk. Each question uses a chunk-local index.
    pub fn screen(&self, state: &str, fields: &Value, part: usize) -> Result<Value, String> {
        let part = self.parts.get(part).ok_or("invalid rank chunk")?;
        self.screen_body(state, fields, part.indices.clone())
    }

    fn screen_body(&self, state: &str, fields: &Value, indices: Range<usize>) -> Result<Value, String> {
        let mut questions = Map::with_capacity(indices.len());
        for n in 0..indices.len() {
            let mut question = json!({"type": "noul"});
            question["instructions"] = self.instructions.replace(PLACEHOLDER, &self.entry_name(n)).into();
            questions.insert(n.to_string(), question);
        }
        body(fields, self.listing(state, indices), questions)
    }

    fn entry_name(&self, n: usize) -> String {
        format!("{} {}", self.label, n + 1)
    }

    fn listing(&self, state: &str, indices: impl Iterator<Item = usize>) -> String {
        let mut out = String::new();
        if let Some(title) = &self.title {
            out.push_str(title);
            out.push_str(":\n");
        }
        let mut previous = None;
        for (n, i) in indices.enumerate() {
            if n > 0 {
                out.push('\n');
            }
            let candidate = &self.candidates[i];
            let group = candidate.group.as_ref().map(|s| {
                let mut flat = String::new();
                append_lines(&mut flat, s, " ");
                flat
            });
            if let Some(g) = group.as_ref().filter(|_| group != previous) {
                out.push('[');
                out.push_str(g);
                out.push_str("]\n");
            }
            previous = group;
            out.push_str(&self.entry_name(n));
            out.push_str(": ");
            append_lines(&mut out, &candidate.text, "\n  ");
        }
        if state.is_empty() {
            out
        } else if self.candidates_first {
            [out.as_str(), "\n\n", state].concat()
        } else {
            [state, "\n\n", &out].concat()
        }
    }

    /// Read a full screening response. Commit a chunk only after validating every probability.
    pub fn record(&mut self, part: usize, response: &Value) -> Result<(), String> {
        let part = self.parts.get_mut(part).ok_or("invalid rank chunk")?;
        if part.recorded {
            return Err("rank chunk already recorded".into());
        }
        let answers = answers(response)?;
        let mut scores = Vec::with_capacity(part.indices.len());
        for (n, index) in part.indices.clone().enumerate() {
            let yes = probability(&answers[n.to_string()]["noul"])?;
            let score = yes * self.prior.as_ref().map_or(1.0, |weights| weights[index]);
            scores.push(Score { index, yes, score });
        }
        self.scores.extend(scores);
        part.recorded = true;
        if self.scores.len() == self.len() {
            // Completion order is arbitrary. A score tie keeps the input order.
            self.scores.sort_unstable_by(|a, b| descending(a.score, b.score).then(a.index.cmp(&b.index)));
        }
        Ok(())
    }

    pub(crate) fn needs_choice(&self) -> bool {
        self.top > 0
    }

    fn split_scores(&self) -> Result<(&[Score], &[Score]), String> {
        if self.scores.len() != self.len() {
            return Err("rank screening is incomplete".into());
        }
        Ok(self.scores.split_at(self.top))
    }

    /// Return the final choice body, or None when no choice is required. Options are presented
    /// in input order and keyed by the original zero-based candidate indices.
    pub fn choice(&self, state: &str, fields: &Value) -> Result<Option<Value>, String> {
        let (head, _) = self.split_scores()?;
        if head.is_empty() {
            return Ok(None);
        }
        let mut short: Vec<_> = head.iter().map(|s| s.index).collect();
        short.sort_unstable();
        let shared = self.context != Context::Shortlist && self.chunks() == 1;
        let state =
            if shared { self.listing(state, 0..self.len()) } else { self.listing(state, short.iter().copied()) };
        let mut criteria = Map::with_capacity(short.len());
        for (n, i) in short.into_iter().enumerate() {
            criteria.insert(i.to_string(), self.entry_name(if shared { i } else { n }).into());
        }
        let mut question = json!({"type": "choice", "instructions": self.choice_instructions,
                                  "criteria": null, "option_keys": "hide"});
        question["criteria"] = Value::Object(criteria);
        let questions = Map::from_iter([("choice".into(), question)]);
        body(fields, state, questions).map(Some)
    }

    /// Combine the screening results and optional full choice response into one rank answer.
    pub fn finish(&self, choice: Option<&Value>) -> Result<Value, String> {
        let (head, tail) = self.split_scores()?;
        let mut chosen = Vec::with_capacity(head.len());
        if let Some(response) = choice {
            if head.is_empty() {
                return Err("unexpected rank choice response".into());
            }
            let probs = &answers(response)?["choice"]["probabilities"];
            for entry in head {
                chosen.push((entry, probability(&probs[entry.index.to_string()])?));
            }
            // Stable ties retain the screening order. Only the shortlist is re-ranked.
            chosen.sort_by(|a, b| descending(a.1, b.1));
        } else if !head.is_empty() {
            return Err("missing rank choice response".into());
        }
        let order = chosen.into_iter().map(|(s, p)| (s, Some(p))).chain(tail.iter().map(|s| (s, None)));
        let mut ranking = Vec::with_capacity(self.limit.min(self.len()));
        for (entry, p) in order.take(self.limit) {
            let mut item = json!({"key": self.candidates[entry.index].key, "score": entry.score});
            if let Some(p) = p {
                item["choice"] = p.into();
            }
            if self.prior.is_some() {
                item["yes"] = entry.yes.into();
            }
            ranking.push(item);
        }
        let mut answer = json!({
            "type": "rank", "ranking": null, "top": ranking[0]["key"], "candidates": self.len(),
            "requests": self.chunks() + usize::from(choice.is_some()), "experimental": true
        });
        answer["ranking"] = Value::Array(ranking);
        Ok(answer)
    }
}

fn candidates(value: &Value, cap: usize) -> Result<Vec<Candidate>, String> {
    let count = match value {
        Value::Object(m) => m.len(),
        Value::Array(a) => {
            if let Some(i) = a.iter().position(|v| v.is_object() && v.get("text").is_none()) {
                return Err(format!("candidate {i} has no text"));
            }
            a.len()
        }
        _ => return Err("candidates must be an object {key: text} or a list".into()),
    };
    if count == 0 {
        return Err("no candidates".into());
    }
    if count > cap {
        return Err(format!(
            "{count} candidates, more than the {cap} this server takes per request (basal-serve --rank-max-candidates)"
        ));
    }
    let mut out = Vec::with_capacity(count);
    if let Some(map) = value.as_object() {
        for (key, v) in map {
            out.push(Candidate { key: key.clone(), text: pyjson::text(v), group: None });
        }
    } else if let Some(list) = value.as_array() {
        for (i, v) in list.iter().enumerate() {
            if v.is_object() {
                let key = v.get("key").map_or_else(|| i.to_string(), candidate_key);
                let group = v.get("group").filter(|g| !g.is_null()).map(pyjson::text);
                out.push(Candidate { key, text: pyjson::text(&v["text"]), group });
            } else {
                out.push(Candidate { key: i.to_string(), text: pyjson::text(v), group: None });
            }
        }
    }
    Ok(out)
}

fn weights(prior: &Value, keys: &HashMap<&str, usize>) -> Result<Option<Vec<f64>>, String> {
    const INVALID: &str = "prior must be an object {key: finite weight >= 0}";
    if prior.is_null() {
        return Ok(None);
    }
    let prior = prior.as_object().ok_or(INVALID)?;
    if prior.is_empty() {
        return Ok(None);
    }
    let mut weights = vec![1.0; keys.len()];
    let mut unknown = Vec::new();
    for (key, value) in prior {
        let weight = value.as_f64().filter(|v| v.is_finite() && *v >= 0.0).ok_or(INVALID)?;
        if let Some(&i) = keys.get(key.as_str()) {
            // Python parses the JSON integer -0 as 0, but preserves the sign of -0.0.
            weights[i] = if weight == 0.0 && value.is_i64() { 0.0 } else { weight };
        } else {
            unknown.push(key);
        }
    }
    if !unknown.is_empty() {
        unknown.sort_unstable();
        let names = unknown.into_iter().take(5).map(|s| quote(s)).collect::<Vec<_>>().join(", ");
        return Err(format!("prior names unknown candidates: [{names}]"));
    }
    Ok(Some(weights))
}

fn integer(q: &Value, key: &str, default: usize, min: usize, max: usize) -> Result<usize, String> {
    let Some(value) = q.get(key) else {
        return Ok(default);
    };
    value
        .as_number()
        .and_then(|n| n.as_i128())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| format!("{key} must be an integer from {min} to {max}"))
}

fn nonempty<'a>(q: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match q.get(key) {
        None => Ok(None),
        Some(Value::Null) if key == "list_title" => Ok(None),
        Some(Value::String(s)) if s.chars().any(|c| !c.is_whitespace() && !matches!(c, '\x1c'..='\x1f')) => Ok(Some(s)),
        _ => Err(format!("{key} must be a non-empty string")),
    }
}

fn screen_error(parts: usize) -> String {
    format!(
        "choice_context screen needs every candidate in one request (they took {parts}; raise chunk or use shortlist)"
    )
}

/// Consecutive raw group names determine packing. A group that overflows the current
/// chunk starts a fresh one. Only a group larger than a full chunk can be split.
fn pack(candidates: &[Candidate], size: usize) -> Vec<Part> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    for group in candidates.chunk_by(|a, b| a.group.is_some() && a.group == b.group) {
        let end = offset + group.len();
        if start < offset && end - start > size {
            parts.push(Part { indices: start..offset, recorded: false });
            start = offset;
        }
        while end - start > size {
            parts.push(Part { indices: start..start + size, recorded: false });
            start += size;
        }
        offset = end;
    }
    parts.push(Part { indices: start..offset, recorded: false });
    parts
}

/// Python separator.join(text.splitlines()), including CRLF and no extra line after a trailing break.
fn append_lines(out: &mut String, mut text: &str, separator: &str) {
    const BREAKS: [char; 10] = ['\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}'];
    while let Some((i, line_break)) = text.match_indices(BREAKS).next() {
        out.push_str(&text[..i]);
        text = &text[i + line_break.len()..];
        if line_break == "\r" {
            text = text.strip_prefix('\n').unwrap_or(text);
        }
        if !text.is_empty() {
            out.push_str(separator);
        }
    }
    out.push_str(text);
}

fn body(fields: &Value, state: String, questions: Map<String, Value>) -> Result<Value, String> {
    let mut body = fields.as_object().ok_or("rank request fields must be an object")?.clone();
    body.insert("state".into(), state.into());
    body.insert("questions".into(), Value::Object(questions));
    Ok(Value::Object(body))
}

fn answers(response: &Value) -> Result<&Value, String> {
    if truthy(response["usage"].get("truncated")) {
        return Err("a rank request is longer than the context (--context-overflow truncate would cut its list); \
                    lower chunk"
            .into());
    }
    Ok(&response["answers"])
}

fn probability(value: &Value) -> Result<f64, String> {
    value.as_f64().filter(|p| (0.0..=1.0).contains(p)).ok_or_else(|| "invalid rank probability".into())
}

fn descending(a: f64, b: f64) -> Ordering {
    // Finite probabilities times finite non-negative weights. Signed zeros tie.
    b.partial_cmp(&a).expect("rank probabilities and scores are finite")
}

/// Upstream uses str(key), whereas text and group use json.dumps for non-strings.
fn candidate_key(key: &Value) -> String {
    key.as_str().map_or_else(|| repr(key), str::to_owned)
}
