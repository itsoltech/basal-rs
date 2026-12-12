//! Experimental screening and ranking over an ordered set of candidates.
use crate::{
    questions::{sealed, text},
    Answer, AnswerKind, Error, Question, QuestionSpec, QuestionType, Ranking,
};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{borrow::Cow, collections::HashSet};

/// A text candidate with an optional stable key and group.
#[derive(Clone, Copy, Debug)]
pub struct RankCandidate<'a> {
    /// Defaults to the zero-based list index.
    pub key: Option<&'a str>,
    /// Text to screen.
    pub text: &'a str,
    /// Group heading used for consecutive candidates.
    pub group: Option<&'a str>,
}

impl From<RankCandidate<'_>> for Value {
    fn from(candidate: RankCandidate<'_>) -> Self {
        let mut fields = serde_json::Map::new();
        if let Some(key) = candidate.key {
            fields.insert("key".into(), key.into());
        }
        fields.insert("text".into(), candidate.text.into());
        if let Some(group) = candidate.group {
            fields.insert("group".into(), group.into());
        }
        Value::Object(fields)
    }
}

/// Context used for the final choice among the strongest candidates.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RankChoiceContext {
    /// Reuse a single screening context where possible.
    Auto,
    /// Require all candidates to fit in one screening context.
    Screen,
    /// List only the shortlisted candidates.
    Shortlist,
}

/// Candidate list placement in the prompt.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RankOrder {
    /// State before the list.
    StateFirst,
    /// List before the state.
    CandidatesFirst,
}

/// Omit an option to use the server's default and model-specific limits.
#[derive(Clone, Copy, Debug, Default)]
pub struct RankOptions<'a> {
    /// Candidate label in the numbered list.
    pub label: Option<&'a str>,
    /// List heading.
    pub list_title: Option<&'a str>,
    /// Candidates per screening request (0 for automatic grouping, at most 1000).
    pub chunk: Option<usize>,
    /// Shortlist size, at least two or zero to disable the final choice.
    pub top: Option<usize>,
    /// Prompt for the final choice.
    pub choice_instructions: Option<&'a str>,
    /// Which context to use for the final choice.
    pub choice_context: Option<RankChoiceContext>,
    /// Placement of the list.
    pub order: Option<RankOrder>,
    /// Nonnegative, finite weights by candidate key. Unspecified weights are one.
    pub prior: Option<&'a IndexMap<String, f64>>,
    /// Positive maximum number of candidates to return.
    pub limit: Option<usize>,
}

/// A typed candidate ranking.
pub type RankQuestion = QuestionSpec<RankKind>;

/// Rank a list of texts, an array of [`RankCandidate`], or a JSON map or list.
pub fn rank(instructions: &str, candidates: impl Into<Value>) -> Result<RankQuestion, Error> {
    rank_with_options(instructions, candidates, RankOptions::default())
}

/// Rank candidates with explicit screening and shortlist options. Instructions must
/// name `{candidate}`. The server validates its combined candidate and context limits.
pub fn rank_with_options(
    instructions: &str,
    candidates: impl Into<Value>,
    options: RankOptions<'_>,
) -> Result<RankQuestion, Error> {
    if !instructions.contains("{candidate}") {
        return Err(Error::InvalidRequest("rank instructions must contain {candidate}"));
    }
    if options.chunk.is_some_and(|n| n > 1000)
        || options.top.is_some_and(|n| n == 1 || n > 255)
        || options.limit == Some(0)
    {
        return Err(Error::InvalidRequest("invalid rank chunk, top or limit"));
    }
    let candidates = candidates.into();
    let keys = candidate_keys(&candidates)?;
    let mut q = Question::new(QuestionType::Rank, instructions);
    if let Some(prior) = options.prior {
        if prior.iter().any(|(key, weight)| !keys.contains(key.as_str()) || !weight.is_finite() || *weight < 0.0) {
            return Err(Error::InvalidRequest("invalid rank prior key or weight"));
        }
        q.extra.insert("prior".into(), serde_json::to_value(prior).map_err(Error::Encode)?);
    }
    for (name, value) in [
        ("label", options.label),
        ("list_title", options.list_title),
        ("choice_instructions", options.choice_instructions),
    ] {
        if let Some(value) = value {
            text(value)?;
            q.extra.insert(name.into(), value.into());
        }
    }
    for (name, value) in [("chunk", options.chunk), ("top", options.top), ("limit", options.limit)] {
        if let Some(value) = value {
            q.extra.insert(name.into(), value.into());
        }
    }
    if let Some(context) = options.choice_context {
        q.extra.insert("choice_context".into(), serde_json::to_value(context).map_err(Error::Encode)?);
    }
    if let Some(order) = options.order {
        q.extra.insert("order".into(), serde_json::to_value(order).map_err(Error::Encode)?);
    }
    q.candidates = Some(candidates);
    Ok(QuestionSpec::new(q))
}

fn candidate_keys(candidates: &Value) -> Result<HashSet<Cow<'_, str>>, Error> {
    match candidates {
        Value::Object(fields) if !fields.is_empty() => Ok(fields.keys().map(|k| Cow::Borrowed(k.as_str())).collect()),
        Value::Array(items) if !items.is_empty() => {
            let mut keys = HashSet::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                if item.is_object() && item.get("text").is_none() {
                    return Err(Error::InvalidRequest("rank candidate object requires text"));
                }
                let key = match item.get("key") {
                    None => Cow::Owned(index.to_string()),
                    Some(Value::String(key)) => Cow::Borrowed(key.as_str()),
                    Some(Value::Number(key)) if key.is_i64() || key.is_u64() => Cow::Owned(key.to_string()),
                    _ => return Err(Error::InvalidRequest("rank candidate key must be a string or integer")),
                };
                if !keys.insert(key) {
                    return Err(Error::InvalidRequest("duplicate rank candidate key"));
                }
            }
            Ok(keys)
        }
        _ => Err(Error::InvalidRequest("rank requires a nonempty candidate map or list")),
    }
}

/// One ranked candidate.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RankEntry {
    /// Candidate key.
    pub key: String,
    /// Screening probability times prior weight. May exceed one.
    pub score: f64,
    /// Probability from the final choice, only for shortlisted candidates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<f64>,
    /// Original screening probability when prior weights were used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yes: Option<f64>,
}

/// Checked experimental rank result. Rank answers have no primitive probability map.
#[derive(Debug, Clone, Copy)]
pub struct RankAnswer<'a> {
    /// Best candidate first.
    pub ranking: &'a [RankEntry],
    /// Key of the first candidate.
    pub top: &'a str,
    /// Total screened, including candidates outside the returned list.
    pub candidates: usize,
    /// Internal requests consumed.
    pub requests: usize,
    /// Original answer.
    pub raw: &'a Answer,
}

/// Result marker for rank questions.
#[derive(Debug)]
pub struct RankKind;
impl sealed::Sealed for RankKind {}
impl AnswerKind for RankKind {
    type Output<'a> = RankAnswer<'a>;
    fn parse(answer: &Answer) -> Result<RankAnswer<'_>, Error> {
        answer.reject_routed()?;
        let (QuestionType::Rank, Some(Ranking::Candidates(ranking))) = (answer.kind, &answer.ranking) else {
            return Err(Error::InvalidResponse("invalid candidate ranking"));
        };
        let top = answer.top.as_deref().ok_or(Error::InvalidResponse("missing top candidate"))?;
        let candidates = answer.candidates.ok_or(Error::InvalidResponse("missing candidate count"))?;
        let requests = answer.requests.ok_or(Error::InvalidResponse("missing rank request count"))?;
        if ranking.first().is_none_or(|first| first.key != top)
            || candidates < ranking.len()
            || requests == 0
            || ranking.iter().any(|r| {
                !r.score.is_finite()
                    || r.score < 0.0
                    || [r.yes, r.choice].into_iter().flatten().any(|p| !(0.0..=1.0).contains(&p))
            })
        {
            return Err(Error::InvalidResponse("inconsistent rank result"));
        }
        Ok(RankAnswer { ranking, top, candidates, requests, raw: answer })
    }
}

/// Compare the returned keys with the original list once, before exposing any borrowed view.
pub(super) fn validate_candidates(question: &Question, answer: &Answer) -> Result<(), Error> {
    let Some(Ranking::Candidates(rows)) = &answer.ranking else {
        return Err(Error::InvalidResponse("missing rank candidates"));
    };
    let mut keys = candidate_keys(question.candidates.as_ref().ok_or(Error::InvalidRequest("missing candidates"))?)?;
    let limit = question.extra.get("limit").and_then(Value::as_u64).unwrap_or(u64::MAX);
    if answer.candidates != Some(keys.len())
        || rows.len() as u64 != limit.min(keys.len() as u64)
        || rows.iter().any(|row| !keys.remove(row.key.as_str()))
    {
        return Err(Error::InvalidResponse("unknown, duplicate or miscounted rank candidates"));
    }
    Ok(())
}
