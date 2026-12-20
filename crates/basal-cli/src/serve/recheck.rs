//! An isolated replay of the original text plan on its online worker.

use std::time::Instant;

use anyhow::{ensure, Context, Result};
use basal_core::engine::{plan_response, QuestionPlan, RequestPlan};
use basal_core::request::{Ext, QType};
use basal_core::{Backend, DecideError, Engine};
use serde_json::Value;

use super::ReplyTo;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Recheck {
    pub threshold: f64,
    pub margin: f64,
}

/// Omni executes plans separately if media is present. Fixed answers
/// and plans with only per-question errors contribute no rows to the common forward.
pub(super) fn shared(plans: &[&RequestPlan]) -> bool {
    !plans.iter().any(|p| p.media.is_some()) && plans.iter().filter(|p| !p.prepared.is_empty()).nth(1).is_some()
}

impl Recheck {
    pub(crate) fn new(threshold: f64, margin: f64) -> Result<Self> {
        ensure!(threshold > 0.0 && threshold < 1.0, "recheck threshold must be in (0, 1)");
        ensure!(
            margin > 0.0 && threshold - margin >= 0.0 && threshold + margin <= 1.0,
            "recheck margin must be positive and keep the interval within [0, 1]"
        );
        Ok(Self { threshold, margin })
    }

    /// Only replay plans made up entirely of ordinary direct choices. Use the actual calibrated
    /// confidence of each visible answer: TypeSafe normalizes it, upstream uses max(p), and
    /// skipped questions have no confidence. Several close calls still trigger just one replay.
    pub(super) fn needed(self, reply: &ReplyTo, plan: &RequestPlan, result: &Result<Value, DecideError>) -> bool {
        let (ReplyTo::Direct { native: true, .. }, Ok(response)) = (reply, result) else { return false };
        if plan.thinking.enabled || response["usage"].get("errors").is_some() {
            return false;
        }
        let band = self.threshold - self.margin..=self.threshold + self.margin;
        let mut near = false;
        for question in &plan.questions {
            let QuestionPlan::Direct(i) = *question else { return false };
            let Some(prepared) = plan.prepared.get(i) else { return false };
            let item = &prepared.item;
            if item.kind != QType::Choice || !matches!(item.ext, Ext::None) || item.uncalibrated {
                return false;
            }
            let answer = &response["answers"][&item.name];
            near |= answer["confidence"].as_f64().is_some_and(|p| band.contains(&p));
        }
        near
    }
}

/// Run every round again, including any adaptive orders. Rebuild the entire response so traces,
/// gates and policies all reflect that same run. Return elapsed compute time even on failure.
pub(super) fn run<B: Backend>(engine: &mut Engine<B>, plan: &RequestPlan) -> (Result<Value, DecideError>, f64) {
    let start = Instant::now();
    let output = engine.run_plan(plan);
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let response = output.context("isolated choice recheck").map_err(DecideError::Internal).and_then(|out| {
        // The same input already produced a valid answer. An invalid probability vector
        // on replay is a worker failure, while a dependent prompt can still exceed context.
        let mut response = match plan_response(&engine.manifest.name, plan, &out) {
            Err(error @ DecideError::Validation(_)) => {
                return Err(DecideError::Internal(anyhow::Error::new(error).context("invalid isolated readout")));
            }
            result => result?,
        };
        response["usage"]["rechecked"] = true.into();
        response["usage"]["recheck_ms"] = ms.into();
        Ok(response)
    });
    (response, ms)
}
