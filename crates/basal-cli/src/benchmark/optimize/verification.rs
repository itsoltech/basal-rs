//! Compare every measured reply with the first baseline occurrence of the same encoded payload.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::super::workload::Workload;

pub(in crate::benchmark) struct Trial<'a> {
    pub repeats: usize,
    pub batch_window_ms: Option<u64>,
    pub devices: Vec<usize>,
    pub reference: &'a mut BTreeMap<[u8; 32], Value>,
    pub learning: bool,
    pub tolerance: f64,
}

impl Trial<'_> {
    /// Input order is independent of task completion. Neither reply bodies nor question IDs enter the report.
    pub(in crate::benchmark) fn check(&mut self, workload: &Workload, replies: Vec<Value>) -> Result<Value> {
        ensure!(workload.len() == replies.len(), "optimize: brak miejsca na wszystkie odpowiedzi");
        let mut reference_rows = 0;
        let mut compared = 0;
        let mut changed_work = 0;
        let mut changed_decisions = 0;
        let mut numbers = Numbers::default();
        for (request, mut reply) in workload.iter().zip(replies) {
            if reply.is_null() {
                // A failed HTTP request disqualifies the whole candidate, even if the remaining ones match.
                continue;
            }
            // The lane is a tuning choice. Request and thought timings vary with load.
            let usage = reply["usage"].as_object_mut().context("optimize: brak usage w odpowiedzi")?;
            usage.remove("lane");
            usage.remove("latency_ms");
            let answers = reply["answers"].as_object_mut().context("optimize: brak answers w odpowiedzi")?;
            for answer in answers.values_mut() {
                if let Some(think) = answer.get_mut("think").and_then(Value::as_object_mut) {
                    think.remove("ms");
                }
            }
            let Some(first) = self.reference.get(&request.key) else {
                ensure!(self.learning, "optimize: brak odpowiedzi referencyjnej dla żądania");
                self.reference.insert(request.key, reply);
                reference_rows += 1;
                continue;
            };
            compared += 1;
            changed_work += usize::from(first["usage"] != reply["usage"]);
            let expected = first["answers"].as_object().context("optimize: niepoprawna referencja")?;
            let actual = reply["answers"].as_object().context("optimize: niepoprawna odpowiedź")?;
            let mut same = expected.len() == actual.len();
            for (id, answer) in expected {
                same &= actual.get(id).is_some_and(|other| numbers.compare_answer(answer, other));
            }
            changed_decisions += usize::from(!same);
        }
        self.learning = false;
        let accepted = reference_rows + compared == workload.len()
            && changed_work == 0
            && changed_decisions == 0
            && numbers.max_abs_diff <= self.tolerance
            && (self.tolerance > 0.0 || numbers.changed == 0);
        Ok(json!({
            "accepted": accepted, "reference_rows": reference_rows, "compared_requests": compared,
            "changed_usage_requests": changed_work, "changed_decision_or_metadata_requests": changed_decisions,
            "changed_numbers": numbers.changed, "max_abs_diff": numbers.max_abs_diff,
        }))
    }
}

#[derive(Default)]
struct Numbers {
    changed: usize,
    max_abs_diff: f64,
}

/// TypeSafe scores expose the distribution, not a discrete label. Keep the first maximum on ties.
fn score_level(probabilities: &Value) -> Option<&str> {
    let mut best = None;
    for (level, value) in probabilities.as_object()? {
        let p = value.as_f64()?;
        if best.is_none_or(|(_, max)| p > max) {
            best = Some((level.as_str(), p));
        }
    }
    best.map(|(level, _)| level)
}

impl Numbers {
    /// Only known continuous outputs can use the tolerance. Numeric labels, evidence offsets, policy
    /// decisions, tokens and all other fields (including extra or missing keys) must match exactly.
    fn compare_answer(&mut self, a: &Value, b: &Value) -> bool {
        let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else { return false };
        let mut same = a.len() == b.len();
        for (field, left) in a {
            let Some(right) = b.get(field) else {
                same = false;
                continue;
            };
            same &= match field.as_str() {
                "probabilities" | "expected_costs" => {
                    let (Some(x), Some(y)) = (left.as_object(), right.as_object()) else { return false };
                    let mut keys_match = x.len() == y.len();
                    if field == "probabilities" && a.get("type").is_some_and(|kind| kind == "score") {
                        keys_match &= score_level(left) == score_level(right);
                    }
                    for (key, p) in x {
                        keys_match &= y.get(key).is_some_and(|q| self.numeric(p, q));
                    }
                    keys_match
                }
                "noul" => {
                    self.numeric(left, right)
                        && left.as_f64().is_some_and(|p| p >= 0.5) == right.as_f64().is_some_and(|p| p >= 0.5)
                }
                "confidence" | "set_confidence" | "score" | "expected_score" => self.numeric(left, right),
                _ => left == right,
            };
        }
        same
    }

    fn numeric(&mut self, a: &Value, b: &Value) -> bool {
        if a == b {
            return true;
        }
        let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) else { return false };
        self.changed += 1;
        self.max_abs_diff = self.max_abs_diff.max((x - y).abs());
        true
    }
}
