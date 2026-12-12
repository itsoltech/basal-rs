//! Cascade metadata stays in the raw DTOs' extension maps.
use crate::{Answer, AnswerOutcome, DecisionResponse, Error, ModelsResponse, Usage};
use serde_json::Value;

impl ModelsResponse {
    /// Alias descriptors with `name`, `routes`, `available` and `signature_sha256`, separate from physical models.
    pub fn cascades(&self) -> Option<&[Value]> {
        self.extra.get("cascades")?.as_array().map(Vec::as_slice)
    }

    pub(super) fn is_physical(&self, name: &str) -> bool {
        if !self.models.iter().any(|model| model.name == name) {
            return false;
        }
        match self.extra.get("cascades") {
            None => true,
            Some(Value::Array(aliases)) => {
                aliases.iter().all(|alias| alias["name"].as_str().is_some_and(|alias| alias != name))
            }
            Some(_) => false,
        }
    }
}

// The Python 3.0.5 router returns exactly these two fields. Any other shape could be
// an incomplete native review policy, even when version and policy are both missing.
fn is_upstream_cascade(value: &Value) -> bool {
    let Some(fields) = value.as_object() else { return false };
    let threshold = |v: &Value| v.as_f64().is_some_and(|p| p > 0.0 && p <= 1.0);
    fields.len() == 2
        && value["escalated"].as_array().is_some_and(|ids| ids.iter().all(Value::is_string))
        && match &value["below"] {
            Value::Array(levels) => levels.len() >= 2 && levels.iter().all(threshold),
            single => threshold(single),
        }
}

impl DecisionResponse {
    /// Raw cascade envelope. Only native review policies carry a version and signature.
    /// Verify the alias and pinned policy signature even when the server returned HTTP 200.
    pub fn cascade(&self) -> Option<&Value> {
        self.extra.get("cascade")
    }

    /// Reject native review results and unrecognized cascade envelopes before constructing typed views.
    /// The Python 3.0.5 router's `below` and `escalated` summary is supported.
    pub fn reject_cascade(&self) -> Result<(), Error> {
        if self.cascade().is_some_and(|c| !is_upstream_cascade(c))
            || self.usage.extra.contains_key("cascade_calls")
            || self
                .trace
                .as_ref()
                .is_some_and(|traces| traces.values().any(|t| t.extra.contains_key("routing_threshold")))
        {
            return Err(Error::InvalidResponse("native or unknown cascade results require raw decision access"));
        }
        for outcome in self.answers.values() {
            if let AnswerOutcome::Answered(answer) = outcome {
                answer.reject_routed()?;
            }
        }
        Ok(())
    }
}

impl Usage {
    /// Number of levels executed for the request.
    pub fn cascade_calls(&self) -> Option<u64> {
        self.extra.get("cascade_calls")?.as_u64()
    }
}

impl Answer {
    /// Physical model responsible for a routed answer.
    pub fn model(&self) -> Option<&str> {
        self.extra.get("model")?.as_str()
    }

    /// One-based level of the selected model.
    pub fn level(&self) -> Option<u64> {
        self.extra.get("level")?.as_u64()
    }

    /// Routing origin (`first` or `escalated` in v1).
    pub fn answered_by(&self) -> Option<&str> {
        self.extra.get("answered_by")?.as_str()
    }

    /// After verifying the envelope, automation requires `Some(true)` and `abstain == Some(false)`.
    pub fn automated(&self) -> Option<bool> {
        self.extra.get("automated")?.as_bool()
    }

    /// Server's reason for routing or abstaining, when reported.
    pub fn routing_reason(&self) -> Option<&str> {
        self.extra.get("routing_reason")?.as_str()
    }

    pub(super) fn reject_routed(&self) -> Result<(), Error> {
        // Check presence even for malformed flags. Python also reports answered_by, level and model.
        if self.extra.contains_key("automated") || self.extra.contains_key("routing_reason") {
            return Err(Error::InvalidResponse("native review answers require raw decision access"));
        }
        Ok(())
    }
}
