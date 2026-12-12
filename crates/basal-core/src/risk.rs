//! Answer sets, abstention and decisions for plain upstream questions.
//! Resolve request conditions before inference, then apply once to the final readout.

use std::sync::Arc;

use serde_json::Value;

use crate::manifest::ModelManifest;
use crate::pyjson::float_repr;
use crate::request::{Item, QType};
use crate::rules::{self, Refusal, Rule};

const NO_CONFORMAL: &str = "no conformal threshold for this type at this coverage: the set is every option";
pub(crate) const NO_CERTIFICATE: &str = "no certified threshold for this type at this max_error";
const NO_RULE_CERTIFICATE: &str =
    "the decision rule's answer has no certificate: the certified thresholds hold for the most probable answer only";

#[derive(Clone, Debug, Default)]
pub struct Policy {
    /// None for a readout outside the text calibration (including media).
    kind: Option<QType>,
    coverage: Option<f64>,
    scalar_keys: Option<Arc<[Value]>>,
    max_error: Option<f64>,
    p_min: Option<f64>,
    threshold: Option<f64>,
    rule: Option<Rule>,
}

impl Policy {
    /// Parse the limits of one question. Act and tool handle their own max_error.
    pub fn parse(q: &Value, item: &Item, manifest: &ModelManifest) -> Result<Self, String> {
        if !matches!(item.kind, QType::Choice | QType::Noul | QType::Score) {
            if !q["coverage"].is_null() {
                return Err(format!(
                    "question {:?}: coverage is supported on choice, noul and score questions",
                    item.name
                ));
            }
            if item.kind == QType::Multi && !q["max_error"].is_null() {
                return Err(format!(
                    "question {:?}: max_error is not supported on multi questions (the certified thresholds \
                     are for single decisions)",
                    item.name
                ));
            }
            return Ok(Self::default());
        }
        let limit = |key: &str| {
            q.get(key)
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_f64()
                        .filter(|&f| f > 0.0 && f < 1.0)
                        .ok_or_else(|| format!("question {:?}: {key} must be a number between 0 and 1", item.name))
                })
                .transpose()
        };
        let coverage = limit("coverage")?;
        let mut policy = Self {
            kind: (!item.uncalibrated).then_some(item.kind),
            coverage,
            scalar_keys: coverage.and(item.scalar_keys.as_ref()).cloned(),
            max_error: limit("max_error")?,
            ..Default::default()
        };
        policy.recalibrate(manifest);
        Ok(policy)
    }

    /// Bind the whole request after language detection. `thinking` is the effective mode, including the server default.
    pub fn bind_request(
        &mut self,
        body: &Value,
        item: &Item,
        manifest: &ModelManifest,
        thinking: bool,
    ) -> Result<(), Refusal> {
        let media = !body["media"].is_null() || !body["images"].is_null();
        self.rule = rules::resolve(body, item, manifest, media, thinking)?;
        if media {
            self.kind = None;
            self.recalibrate(manifest);
        }
        Ok(())
    }

    /// A successful thinking pass replaces both thresholds, even when its own calibration is empty.
    pub fn recalibrate(&mut self, manifest: &ModelManifest) {
        self.p_min = self.kind.zip(self.coverage).and_then(|(kind, level)| {
            manifest.conformal_levels.get(&float_repr(level))?["per_type"][kind.as_str()]["p_min"].as_f64()
        });
        self.threshold =
            self.kind.zip(self.max_error).and_then(|(kind, target)| manifest.certified(&float_repr(target), kind));
    }

    /// The MAP certificate for the trace, even when a non-MAP decision must abstain.
    pub fn threshold(&self) -> Option<f64> {
        self.threshold
    }

    /// The upstream answer carries validated probabilities in option order. Preserve this order on ties.
    pub fn apply(&self, answer: &mut Value) {
        if !answer.is_object() || (self.coverage.is_none() && self.max_error.is_none() && self.rule.is_none()) {
            return;
        }
        let decision = self.rule.as_ref().and_then(|rule| rule.apply(&answer["probabilities"]));
        if let (Some(level), Some(probs)) = (self.coverage, answer["probabilities"].as_object()) {
            let mut ranked: Vec<_> =
                probs.iter().enumerate().filter_map(|(i, (k, p))| Some((i, p.as_f64()?, k))).collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let keys = ranked
                .into_iter()
                .enumerate()
                .filter(|(i, (_, p, _))| *i == 0 || self.p_min.is_none_or(|min| *p >= min))
                .map(|(_, (i, _, k))| {
                    self.scalar_keys
                        .as_deref()
                        .and_then(|keys| keys.get(i))
                        .cloned()
                        .unwrap_or_else(|| Value::String(k.clone()))
                })
                .collect();
            answer["answer_set"] = Value::Array(keys);
            answer["coverage"] = level.into();
            if self.p_min.is_none() {
                answer["coverage_note"] = NO_CONFORMAL.into();
            }
        }
        if self.max_error.is_some() {
            let uncovered = self.rule.as_ref().is_some_and(|rule| !rule.is_map());
            if uncovered {
                answer["max_error"] = NO_RULE_CERTIFICATE.into();
            } else if self.threshold.is_none() {
                answer["max_error"] = NO_CERTIFICATE.into();
            }
            let abstain = uncovered || self.threshold.zip(answer["confidence"].as_f64()).is_none_or(|(t, p)| p < t);
            answer["abstain"] = abstain.into();
        }
        if let Some(decision) = decision {
            answer["decision"] = decision;
        }
    }
}
