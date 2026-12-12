//! Served System One results are keyed by question, independently of the raw readouts.
//! Keep categorical checks (`*_same`) separate from numeric diagnostics (`*_diff`).
use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};

/// Answer names can differ from raw item names (multi, rank). A skipped question
/// has a null answer, while an invalid question may have an error and no readout.
pub(super) fn questions<'a>(
    a: &'a Value,
    b: &'a Value,
    request_a: &Value,
    request_b: &Value,
) -> BTreeMap<&'a str, Value> {
    let mut diffs = BTreeMap::new();
    for answers in [&a["answers"], &b["answers"]] {
        for (name, _) in answers.as_object().into_iter().flatten() {
            diffs.entry(name.as_str()).or_insert_with(|| match (a["answers"].get(name), b["answers"].get(name)) {
                (Some(x), Some(y)) => answer_diff(x, y),
                (x, y) => json!({"present_same": false, "present_a": x.is_some(), "present_b": y.is_some()}),
            });
        }
    }
    for (&name, diff) in &mut diffs {
        exact(
            diff,
            &request_a["questions"][name],
            &request_b["questions"][name],
            &["ask_if", "depends_on", "decision_rule"],
        );
        // Trace reasons include rounded probabilities. Compare the decision directly.
        if a["trace"].get(name).is_some() || b["trace"].get(name).is_some() {
            for field in ["action", "chosen"] {
                diff[format!("trace_{field}_same")] =
                    (a["trace"][name].get(field) == b["trace"][name].get(field)).into();
            }
        }
    }
    diffs
}

pub(super) fn usage(case: &mut Value, a: &Value, b: &Value) {
    for field in ["skipped", "errors"] {
        let x = a["usage"].get(field);
        let y = b["usage"].get(field);
        if x.is_some() || y.is_some() {
            case[format!("usage_{field}_same")] = (x == y).into();
            case[format!("usage_{field}_a")] = json!(x);
            case[format!("usage_{field}_b")] = json!(y);
        }
    }
}

fn exact(out: &mut Value, a: &Value, b: &Value, fields: &[&str]) {
    for &field in fields {
        let (x, y) = (a.get(field), b.get(field));
        if x.is_some() || y.is_some() {
            out[format!("{field}_same")] = (x == y).into();
        }
    }
}

fn same_fields(a: &Value, b: &Value) -> bool {
    match (a.as_object(), b.as_object()) {
        (Some(x), Some(y)) => x.len() == y.len() && x.keys().all(|k| y.contains_key(k)),
        _ => a == b,
    }
}

/// A missing or malformed distribution cannot yield a zero difference. Use the
/// reference key order on both sides for the first-maximum tie break.
fn probabilities(out: &mut Value, a: &Value, b: &Value) {
    let (Some(x), Some(y)) = (a.as_object(), b.as_object()) else {
        out["probabilities_keys_same"] = false.into();
        return;
    };
    let same = same_fields(a, b);
    out["probabilities_keys_same"] = same.into();
    if !same {
        return;
    }
    out["probabilities_shape_same"] = false.into();
    if x.is_empty() {
        return;
    }
    let mut best_a = (None, f64::NEG_INFINITY);
    let mut best_b = (None, f64::NEG_INFINITY);
    let mut max = 0.0_f64;
    for (key, p) in x {
        let (Some(p), Some(q)) = (p.as_f64(), y.get(key).and_then(Value::as_f64)) else {
            return;
        };
        max = max.max((q - p).abs());
        if p > best_a.1 {
            best_a = (Some(key), p);
        }
        if q > best_b.1 {
            best_b = (Some(key), q);
        }
    }
    out["probabilities_shape_same"] = true.into();
    out["max_abs_prob_diff"] = max.into();
    out["probabilities_argmax_same"] = (best_a.0 == best_b.0).into();
    if best_a.0 != best_b.0 {
        out["probabilities_argmax_a"] = json!(best_a.0);
        out["probabilities_argmax_b"] = json!(best_b.0);
    }
}

fn decision(out: &mut Value, a: &Value, b: &Value) {
    let (Some(x), Some(y)) = (a.as_object(), b.as_object()) else {
        out["decision_same"] = (a == b).into();
        return;
    };
    // rule_id, rules_id, rules_sha256, method, certification and experimental
    // are exact metadata, even if the selected key did not change.
    out["decision_same"] =
        (same_fields(a, b) && x.iter().all(|(k, v)| k == "probability" || y.get(k) == Some(v))).into();
    out["decision_key_a"] = a["key"].clone();
    out["decision_key_b"] = b["key"].clone();
    for field in ["key", "index", "rule_id", "rules_id", "rules_sha256", "method", "certification"] {
        out[format!("decision_{field}_same")] = (x.get(field) == y.get(field)).into();
    }
    if let (Some(p), Some(q)) = (a["probability"].as_f64(), b["probability"].as_f64()) {
        out["decision_probability_diff"] = (q - p).into();
    } else {
        out["decision_probability_shape_same"] = false.into();
    }
}

/// Check the full order, including ties. Match numbers by candidate (or tool)
/// even if positions changed. A truncated list may have different members.
fn ranking(out: &mut Value, a: &Value, b: &Value, key: &str) {
    out["ranking_keys_same"] = false.into();
    let (Some(x), Some(y)) = (a.as_array(), b.as_array()) else { return };
    if x.len() != y.len() {
        return;
    }
    let mut by_key: HashMap<_, _> = y.iter().filter_map(|row| Some((row[key].as_str()?, row))).collect();
    if by_key.len() != y.len() {
        return;
    }
    let mut fields_same = true;
    let required = if key == "tool" { "probability" } else { "score" };
    let mut maxima = [("score", None, true), ("choice", None, true), ("yes", None, true), ("probability", None, true)];
    for row in x {
        let Some(other) = row[key].as_str().and_then(|k| by_key.remove(k)) else { return };
        fields_same &= same_fields(row, other);
        for (field, max, complete) in &mut maxima {
            if *field != required && row.get(*field).is_none() && other.get(*field).is_none() {
                continue;
            }
            if let (Some(p), Some(q)) = (row[*field].as_f64(), other[*field].as_f64()) {
                *max = Some(f64::max(max.unwrap_or(0.0), (q - p).abs()));
            } else {
                *complete = false;
            }
        }
    }
    out["ranking_keys_same"] = x.iter().zip(y).all(|(l, r)| l[key] == r[key]).into();
    out["ranking_fields_same"] = fields_same.into();
    for (field, max, complete) in maxima {
        if !complete {
            out[format!("ranking_{field}_shape_same")] = false.into();
        } else if let Some(max) = max {
            out[format!("ranking_max_abs_{field}_diff")] = max.into();
        }
    }
}

fn answer_diff(a: &Value, b: &Value) -> Value {
    let mut out = json!({
        "type_a": a["type"], "type_b": b["type"], "type_same": a.get("type") == b.get("type"),
        "fields_same": same_fields(a, b),
        "confidence_a": a["confidence"], "confidence_b": b["confidence"],
        "max_abs_prob_diff": null,
    });
    if a.is_null() || b.is_null() {
        out["skipped_a"] = a.is_null().into();
        out["skipped_b"] = b.is_null().into();
        out["skipped_same"] = (a.is_null() == b.is_null()).into();
    }
    exact(&mut out, a, b, &["abstain", "answer_set", "coverage", "coverage_note", "max_error", "legend"]);
    exact(
        &mut out,
        a,
        b,
        &["selected", "threshold", "objective", "action", "deferred", "refused", "answer", "calibration"],
    );
    exact(&mut out, a, b, &["top", "candidates", "requests", "experimental", "tool", "tools", "call", "multi"]);
    exact(&mut out, a, b, &["error", "code", "decision_rules_code"]);
    // Older TypeSafe exports can have a null confidence or no confidence at all.
    for field in ["noul", "score", "confidence", "set_confidence", "expected_score"] {
        if let (Some(x), Some(y)) = (a[field].as_f64(), b[field].as_f64()) {
            out[format!("{field}_diff")] = (y - x).into();
        } else if a.get(field) != b.get(field) {
            out[format!("{field}_shape_same")] = false.into();
        }
    }
    if a.get("choice").is_some() || b.get("choice").is_some() {
        out["choice_a"] = a["choice"].clone();
        out["choice_b"] = b["choice"].clone();
        out["choice_same"] = (a.get("choice") == b.get("choice")).into();
    }
    if a.get("probabilities").is_some() || b.get("probabilities").is_some() {
        probabilities(&mut out, &a["probabilities"], &b["probabilities"]);
    }
    if a.get("decision").is_some() || b.get("decision").is_some() {
        decision(&mut out, &a["decision"], &b["decision"]);
    }
    if a.get("ranking").is_some() || b.get("ranking").is_some() {
        let key = if a["type"] == "tool" { "tool" } else { "key" };
        ranking(&mut out, &a["ranking"], &b["ranking"], key);
    }
    if let (Some(ea), Some(eb)) = (a["evidence"].as_array(), b["evidence"].as_array()) {
        let span = |x: &Value| (x["start"].clone(), x["end"].clone(), x["text"].clone());
        out["evidence_spans_same"] = json!(ea.len() == eb.len() && ea.iter().zip(eb).all(|(x, y)| span(x) == span(y)));
        out["evidence_first_same"] = json!(ea.first().map(span) == eb.first().map(span));
        out["evidence_max_abs_probability_diff"] = json!(ea
            .iter()
            .zip(eb)
            .filter_map(|(x, y)| Some((x["probability"].as_f64()? - y["probability"].as_f64()?).abs()))
            .fold(0.0, f64::max));
        out["evidence_a"] = json!(ea.iter().map(span).collect::<Vec<_>>());
        out["evidence_b"] = json!(eb.iter().map(span).collect::<Vec<_>>());
    } else if !a["evidence"].is_null() || !b["evidence"].is_null() {
        out["evidence_spans_same"] = json!(false);
    }
    if let (Some(ea), Some(eb)) = (a["expected_costs"].as_object(), b["expected_costs"].as_object()) {
        out["expected_costs_keys_same"] = json!(ea.keys().eq(eb.keys()));
        out["expected_costs_max_abs_diff"] =
            json!(ea.iter().filter_map(|(k, v)| Some((v.as_f64()? - eb.get(k)?.as_f64()?).abs())).fold(0.0, f64::max));
    }
    out
}
