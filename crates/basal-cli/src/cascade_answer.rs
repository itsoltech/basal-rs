//! Validate native model readouts both before routing and at the HTTP client boundary.

use anyhow::{bail, ensure, Context, Result};
use basal_core::pyjson::text;
use basal_core::request::{truthy, MAX_CHOICE_OPTIONS};
use serde_json::Value;

/// Validate the native readout without changing its values or translating scalar keys through f64.
pub(crate) fn check_answer(q: &Value, answer: &Value, trace: Option<&Value>) -> Result<(f64, bool)> {
    let kind = q.get("type").map_or(Some("choice"), Value::as_str).context("invalid question type")?;
    ensure!(q.is_object() && answer["type"] == kind && answer.get("code").is_none(), "unexpected cascade answer type");
    for flag in ["abstain", "automated", "deferred"] {
        ensure!(answer.get(flag).is_none_or(Value::is_boolean), "invalid automation flag");
    }
    let refused = answer["abstain"] == true || answer["deferred"] == true || answer["automated"] == false;
    let probs = answer["probabilities"].as_object().context("missing cascade probabilities")?;
    ensure!((2..=MAX_CHOICE_OPTIONS).contains(&probs.len()), "invalid option count");
    let mut total = 0.0;
    let mut confidence = 0.0;
    let mut best = None;
    let mut score = 0.0;
    for (i, (key, value)) in probs.iter().enumerate() {
        let p = value.as_f64().filter(|p| (0.0..=1.0).contains(p)).context("invalid probability")?;
        total += p;
        score += i as f64 * p;
        if p > confidence {
            best = Some((i, key));
            confidence = p;
        }
    }
    let (index, key) = best.context("empty probability distribution")?;
    // Format 2 normalizes in FP32. Allow its summation error only when checking total mass.
    let tolerance = (probs.len() + 2) as f64 * f64::from(f32::EPSILON);
    ensure!((total - 1.0).abs() <= tolerance, "invalid probability mass");
    ensure!(answer["confidence"].as_f64() == Some(confidence), "inconsistent cascade confidence");
    match kind {
        "noul" => ensure!(
            probs.keys().map(String::as_str).eq(["true", "false"]) && answer.get("noul") == probs.get("true"),
            "invalid noul distribution"
        ),
        "choice" => {
            let choice = answer.get("choice").context("missing choice")?;
            let valid = match &q["criteria"] {
                Value::Object(map) => map.keys().eq(probs.keys()) && choice == key.as_str(),
                Value::Array(list) => {
                    list.get(index) == Some(choice)
                        && list.iter().all(|v| !v.is_array() && !v.is_object())
                        && list.iter().map(text).eq(probs.keys().map(String::as_str))
                }
                _ => false,
            };
            ensure!(valid, "choice or distribution does not match the ordered options");
        }
        "score" => {
            let levels = if truthy(q.get("criteria")) { &q["criteria"] } else { &q["levels"] };
            let ordered = match levels {
                Value::Object(map) => map.keys().eq(probs.keys()),
                Value::Array(list) => (0..list.len()).map(|i| i.to_string()).eq(probs.keys().map(String::as_str)),
                _ => false,
            };
            let legend = answer["legend"].as_object().context("missing score legend")?;
            ensure!(
                ordered && legend.keys().eq(probs.keys()) && legend.values().all(Value::is_string),
                "invalid score levels"
            );
            ensure!(answer["score"].as_f64() == Some(score), "inconsistent score");
        }
        _ => bail!("unsupported cascade answer type"),
    }
    if let Some(t) = trace {
        let chosen =
            if kind == "choice" { t.get("chosen") == answer.get("choice") } else { t["chosen"] == key.as_str() };
        let candidates = t["candidates"].as_array().context("missing trace candidates")?;
        ensure!(
            (t["action"] == "answer" || (refused && t["action"] == "abstain"))
                && t["reason"].as_str().is_some_and(|s| !s.is_empty())
                && t["threshold"].is_null()
                && t["probabilities"] == answer["probabilities"]
                && candidates.iter().map(Value::as_str).eq(probs.keys().map(|k| Some(k.as_str())))
                && chosen,
            "inconsistent cascade trace"
        );
    }
    Ok((confidence, refused))
}
