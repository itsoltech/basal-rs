//! The native envelope distinguishes a successful decision, a skipped question and an individual error.
use crate::{Answer, Error, RankEntry, ToolRanking};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// How the server should report validation errors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorMode {
    /// Fail the request (the server default).
    #[default]
    Request,
    /// Return individual errors alongside valid answers when possible.
    PerQuestion,
}

/// An individual validation error in a successful response.
#[derive(Clone, Deserialize)]
pub struct QuestionError {
    /// The server's error message.
    pub error: String,
    /// Native validation code.
    pub code: String,
    /// Reason for a refused rule, when applicable.
    pub decision_rules_code: Option<String>,
    /// Other server fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl std::fmt::Debug for QuestionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A server's validation error may quote content from the request.
        f.debug_struct("QuestionError").finish_non_exhaustive()
    }
}

/// One entry of the native answers map. Missing keys remain distinct from JSON null.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "Value")]
pub enum AnswerOutcome {
    /// The question was answered.
    Answered(Box<Answer>),
    /// A condition was unmet (wire null).
    Skipped,
    /// The server rejected this question.
    Error(QuestionError),
}

// Dispatch on the wire shape before decoding numeric fields. An untagged enum would buffer
// fractional numbers as maps with serde_json's arbitrary_precision feature.
impl TryFrom<Value> for AnswerOutcome {
    type Error = serde_json::Error;

    fn try_from(value: Value) -> Result<Self, serde_json::Error> {
        if value.is_null() {
            Ok(Self::Skipped)
        } else if value.get("type").is_none() && value.get("error").is_some() {
            serde_json::from_value(value).map(Self::Error)
        } else {
            serde_json::from_value(value).map(Self::Answered)
        }
    }
}

impl AnswerOutcome {
    /// Borrow a successful answer, distinguishing a skipped question from a server error.
    pub fn required(&self) -> Result<&Answer, Error> {
        match self {
            Self::Answered(answer) => Ok(answer),
            Self::Skipped => Err(Error::Skipped),
            Self::Error(error) => Err(Error::Question(Box::new(error.clone()))),
        }
    }
}

/// Native `ranking` has different entries for tool and rank questions.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "Value")]
pub enum Ranking {
    /// Tool options ordered by probability.
    Tools(Vec<ToolRanking>),
    /// Screened candidates in final order.
    Candidates(Vec<RankEntry>),
}

impl TryFrom<Value> for Ranking {
    type Error = serde_json::Error;

    fn try_from(value: Value) -> Result<Self, serde_json::Error> {
        if value.get(0).is_some_and(|first| first.get("key").is_some()) {
            serde_json::from_value(value).map(Self::Candidates)
        } else {
            serde_json::from_value(value).map(Self::Tools)
        }
    }
}

/// Experimental rule output in addition to the ordinary noul or score answer.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecisionInfo {
    /// The selected answer key.
    pub key: String,
    /// Zero-based position in the question.
    pub index: usize,
    /// Rule method, for example `argmax` or `threshold`.
    pub method: String,
    /// Selected rule.
    pub rule_id: String,
    /// Fitted rule file identifier, absent for the built-in rule.
    pub rules_id: Option<String>,
    /// Digest of the fitted file, absent for the built-in rule.
    pub rules_sha256: Option<String>,
    /// Probability of the selected key.
    pub probability: f64,
    /// `map` for the certified decision method or `none`.
    pub certification: String,
    /// Experimental status when reported.
    pub experimental: Option<bool>,
    /// Other fields from the server.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Explanation returned alongside a decision when tracing is enabled.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct QuestionTrace {
    /// What the server did, including `skip` and `error`.
    pub action: String,
    /// Native explanation.
    pub reason: String,
    /// Options in order, when applicable.
    pub candidates: Option<Vec<String>>,
    /// Probabilities from the answer.
    pub probabilities: Option<IndexMap<String, f64>>,
    /// Chosen option, action, tool or list of labels.
    pub chosen: Option<Value>,
    /// Applied confidence or label threshold, when available.
    pub threshold: Option<f64>,
    /// Other fields from the server.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
