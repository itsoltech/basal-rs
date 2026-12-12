//! From letter logits to System One answers: per-order softmax, un-permutation, average of probabilities,
//! per-type temperature and TypeSafe confidence. All host math in f64.

use indexmap::IndexMap;
use serde_json::{Number, Value};

use crate::request::{ActCosts, ActSpec, Item, MultiSpec, QType};

/// Option orders asked for each question: original and reversed (upstream default `--orders 2`).
pub fn orders(k: usize) -> Vec<Vec<usize>> {
    vec![(0..k).collect(), (0..k).rev().collect()]
}

pub fn softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// `p[j] = mean over orders of probs_order[position of option j]`; `perm[k]` is the option shown at position `k`.
pub fn canonical_average(perms: &[Vec<usize>], probs: &[Vec<f64>]) -> Vec<f64> {
    let k = perms[0].len();
    let mut out = vec![0.0; k];
    for (perm, p) in perms.iter().zip(probs) {
        for (pos, &j) in perm.iter().enumerate() {
            out[j] += p[pos];
        }
    }
    out.iter().map(|v| v / perms.len() as f64).collect()
}

/// `softmax(log(max(p, 1e-12)) / T)`, identity for `T == 1` (upstream `Server.decide`).
pub fn calibrate(p: &[f64], t: f64) -> Vec<f64> {
    if t == 1.0 {
        return p.to_vec();
    }
    softmax(&p.iter().map(|v| v.max(1e-12).ln() / t).collect::<Vec<_>>())
}

/// Format-2 readout arithmetic follows upstream FP32; the format-1 path above retains its existing FP64 math.
pub fn softmax32(x: &[f32]) -> Vec<f64> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| f64::from(v / s)).collect()
}

pub fn canonical_average32(perms: &[Vec<usize>], probs: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0f32; perms[0].len()];
    for (perm, p) in perms.iter().zip(probs) {
        for (pos, &j) in perm.iter().enumerate() {
            out[j] += p[pos] as f32;
        }
    }
    out.into_iter().map(|v| f64::from(v / perms.len() as f32)).collect()
}

pub fn calibrate32(p: &[f64], t: f64) -> Vec<f64> {
    if t == 1.0 {
        return p.to_vec();
    }
    softmax32(&p.iter().map(|v| (*v as f32).max(1e-12).ln() / t as f32).collect::<Vec<_>>())
}

/// First index of the maximum (Python `max` keeps the first of equal values).
pub fn argmax(p: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in p.iter().enumerate() {
        if *v > p[best] {
            best = i;
        }
    }
    best
}

/// TypeSafe Choice confidence `(max(p) - 1/n) / (1 - 1/n)`; `None` for n < 2.
pub fn choice_confidence(p: &[f64]) -> Option<f64> {
    let n = p.len() as f64;
    match p.len() {
        0 => None,
        // a single option is certain (the TypeSafe API answers 1.0; the formula is 0/0)
        1 => Some(1.0),
        _ => Some((p[argmax(p)] - 1.0 / n) / (1.0 - 1.0 / n)),
    }
}

/// TypeSafe Score confidence `max(0, 1 - sum p[i]|i-m| / uniform_mad)`, m = most probable level (first on ties);
/// `None` for n < 2.
pub fn score_confidence(p: &[f64]) -> Option<f64> {
    let n = p.len();
    match n {
        0 => return None,
        // a single level is certain (the TypeSafe API answers 1.0; the uniform spread is 0)
        1 => return Some(1.0),
        _ => {}
    }
    let m = argmax(p) as f64;
    let mid = (n as f64 - 1.0) / 2.0;
    let uniform_mad = (0..n).map(|i| (i as f64 - mid).abs()).sum::<f64>() / n as f64;
    let spread: f64 = p.iter().enumerate().map(|(i, v)| v * (i as f64 - m).abs()).sum();
    Some((1.0 - spread / uniform_mad).max(0.0))
}

pub fn num(v: f64) -> Value {
    Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)
}

/// Select the requested set, retaining the original scalar types outside JSON object keys.
pub(crate) fn multi_answer(item: &Item, m: &MultiSpec, p_yes: &[f64]) -> Value {
    let selection = crate::sets::select(&item.keys, p_yes, m);
    let mut included = vec![false; p_yes.len()];
    let selected = selection
        .indices
        .iter()
        .map(|&i| {
            included[i] = true;
            item.answer_key(i)
        })
        .collect();
    let confidence: f64 = p_yes.iter().zip(included).map(|(&p, yes)| if yes { p } else { 1.0 - p }).product();
    let probs = item.keys.iter().cloned().zip(p_yes.iter().map(|&p| num(p))).collect();
    let mut a = serde_json::Map::new();
    a.insert("type".into(), "multi".into());
    a.insert("selected".into(), Value::Array(selected));
    a.insert("probabilities".into(), Value::Object(probs));
    if m.rules.objective == crate::sets::Objective::Threshold {
        a.insert("threshold".into(), num(m.threshold));
    } else {
        a.insert("objective".into(), m.rules.objective.as_str().into());
        a.insert("expected_score".into(), selection.score.map_or(Value::Null, num));
    }
    a.insert("set_confidence".into(), num(confidence));
    if let Some(mut constraints) = selection.constraints {
        if item.scalar_keys.is_some() {
            constraints["exclusive"] = Value::Array(
                m.rules
                    .exclusive
                    .iter()
                    .filter(|&&i| Some(i) != m.rules.fallback)
                    .map(|&i| item.answer_key(i))
                    .collect(),
            );
            if let Some(i) = m.rules.fallback {
                constraints["fallback"] = item.answer_key(i);
            }
        }
        a.insert("constraints_applied".into(), constraints);
    }
    Value::Object(a)
}

/// Compare unrounded expected costs in action order. Reproduce the implicit matrix term for term
/// so rounding and ties are independent of whether the caller supplied the full rows.
fn expected_costs(item: &Item, costs: &ActCosts, p: &[f64]) -> Result<(Value, Value), String> {
    let mut expected = serde_json::Map::new();
    let mut best = None;
    let mut record = |name: &str, cost: f64| {
        if best.is_none_or(|(_, value)| cost < value) {
            best = Some((expected.len(), cost));
        }
        let rounded = format!("{cost:.6}").parse().unwrap_or(cost);
        expected.insert(name.to_owned(), num(rounded));
    };
    match costs {
        ActCosts::Short { wrong, defer } => {
            for (i, outcome) in item.keys.iter().enumerate() {
                let cost = p.iter().enumerate().map(|(j, &q)| q * if i == j { 0.0 } else { *wrong }).sum();
                record(outcome, cost);
            }
            if let Some(d) = defer {
                record("defer", p.iter().map(|q| q * d).sum());
            }
        }
        ActCosts::Full(rows) => {
            for row in rows {
                // The parser resolves each row to a permutation of all outcome indices.
                if row.costs.len() != p.len() {
                    return Err("act costs do not match the readout".into());
                }
                let cost = row.costs.iter().map(|&(i, c)| p[i] * c).sum();
                record(&row.action, cost);
            }
        }
    }
    let (index, _) = best.ok_or("act needs costs")?;
    let action = match costs {
        ActCosts::Short { .. } if index == p.len() => "defer".into(),
        ActCosts::Short { .. } => item.answer_key(index),
        ActCosts::Full(rows) => Value::String(rows[index].action.clone()),
    };
    Ok((action, Value::Object(expected)))
}

/// A missing certificate always defers an automatic action, in both prompt formats.
fn act_answer(item: &Item, a: &ActSpec, p: &[f64]) -> Result<Value, String> {
    let (action, expected) = expected_costs(item, &a.costs, p)?;
    let top = argmax(p);
    let conf = p[top];
    let probs = item.keys.iter().cloned().zip(p.iter().map(|&v| num(v))).collect();
    let mut ans = serde_json::Map::new();
    ans.insert("type".into(), "act".into());
    ans.insert("action".into(), action);
    ans.insert("expected_costs".into(), expected);
    ans.insert("answer".into(), item.answer_key(top));
    ans.insert("probabilities".into(), Value::Object(probs));
    ans.insert("confidence".into(), num(conf));
    if a.max_error.is_some() {
        let defer = a.defer.as_deref().ok_or("max_error needs a defer action")?;
        if a.threshold.is_none() {
            ans.insert("max_error".into(), crate::risk::NO_CERTIFICATE.into());
        }
        if a.threshold.is_none_or(|thr| conf < thr) && ans["action"] != defer {
            let refused = std::mem::replace(&mut ans["action"], defer.into());
            ans.insert("refused".into(), refused);
        }
        ans.insert("deferred".into(), (ans["action"] == defer).into());
    }
    let validated = a.calibrated && (a.base == QType::Noul || a.hide);
    ans.insert("calibration".into(), if validated { "validated" } else { "unvalidated" }.into());
    Ok(Value::Object(ans))
}

/// Validate the final readout and assemble one answer.
pub fn answer_checked(item: &Item, p: &[f64], dialect: crate::request::Dialect) -> Result<Value, String> {
    if p.len() != item.keys.len()
        || item.scalar_keys.as_deref().is_some_and(|keys| keys.len() != p.len())
        || p.is_empty()
        || p.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
    {
        return Err("invalid readout probability vector".into());
    }
    match &item.ext {
        crate::request::Ext::Multi(m) => Ok(multi_answer(item, m, p)),
        crate::request::Ext::Act(a) => act_answer(item, a, p),
        crate::request::Ext::Tool(t) => Ok(crate::tools::answer(item, t, p)),
        crate::request::Ext::None if dialect == crate::request::Dialect::Upstream => Ok(answer_upstream(item, p)),
        crate::request::Ext::None => Ok(answer(item, p)),
    }
}

/// Upstream `Server.decide` answer objects: probabilities for every type, `confidence = max(p)`, choice = first key
/// of maximal probability, score legend = shown option texts.
pub fn answer_upstream(item: &Item, p: &[f64]) -> Value {
    let probs: serde_json::Map<String, Value> = item.keys.iter().cloned().zip(p.iter().map(|v| num(*v))).collect();
    let conf = num(p.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let mut a = serde_json::Map::new();
    match item.kind {
        QType::Noul => {
            a.insert("type".into(), "noul".into());
            a.insert("noul".into(), num(p[0]));
        }
        QType::Score => {
            a.insert("type".into(), "score".into());
            a.insert("score".into(), num(p.iter().enumerate().map(|(i, v)| i as f64 * v).sum()));
            let legend = item.keys.iter().cloned().zip(item.options.iter().cloned().map(Value::String)).collect();
            a.insert("legend".into(), Value::Object(legend));
        }
        _ => {
            a.insert("type".into(), "choice".into());
            a.insert("choice".into(), item.answer_key(argmax(p)));
        }
    }
    a.insert("probabilities".into(), Value::Object(probs));
    a.insert("confidence".into(), conf);
    Value::Object(a)
}

pub fn answer(item: &Item, p: &[f64]) -> Value {
    let probs: serde_json::Map<String, Value> = item.keys.iter().cloned().zip(p.iter().map(|v| num(*v))).collect();
    let mut a: IndexMap<&str, Value> = IndexMap::new();
    a.insert("type", Value::String(item.kind.as_str().into()));
    match item.kind {
        QType::Noul => {
            a.insert("noul", num(p[0]));
        }
        QType::Choice => {
            a.insert("choice", item.answer_key(argmax(p)));
            a.insert("probabilities", Value::Object(probs));
            a.insert("confidence", choice_confidence(p).map(num).unwrap_or(Value::Null));
        }
        QType::Multi | QType::Act | QType::Tool => unreachable!("multi and act answers come from answer_checked"),
        QType::Score => {
            a.insert("score", num(p.iter().enumerate().map(|(i, v)| i as f64 * v).sum()));
            let legend = item.keys.iter().cloned().zip(item.legend.iter().cloned()).collect();
            a.insert("legend", Value::Object(legend));
            a.insert("probabilities", Value::Object(probs));
            a.insert("confidence", score_confidence(p).map(num).unwrap_or(Value::Null));
        }
    }
    Value::Object(a.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
