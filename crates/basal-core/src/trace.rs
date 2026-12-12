//! Explain the final answer without modifying it (upstream basal/trace.py).

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Value};

use crate::pyjson::{dumps, text};
use crate::request::truthy;

/// Python string repr, shared by trace reasons and question validation messages.
pub(super) fn quote(s: &str) -> String {
    static NON_PRINTABLE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[\p{C}\p{Z}]").expect("static Unicode category pattern"));
    let delimiter = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(delimiter);
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == '\\' || c == delimiter => {
                out.push('\\');
                out.push(c);
            }
            ' '..='~' => out.push(c),
            c if NON_PRINTABLE.is_match(c.encode_utf8(&mut [0; 4])) => {
                let n = c as u32;
                if n <= 0xff {
                    out.push_str(&format!("\\x{n:02x}"));
                } else if n <= 0xffff {
                    out.push_str(&format!("\\u{n:04x}"));
                } else {
                    out.push_str(&format!("\\U{n:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(delimiter);
    out
}

pub(super) fn repr(v: &Value) -> String {
    match v {
        Value::String(s) => quote(s),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(_) => dumps(v),
        Value::Array(xs) => format!("[{}]", xs.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter().map(|(k, v)| format!("{}: {}", quote(k), repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Python's :g for thresholds, target errors and coverage (six significant digits).
fn general(x: f64) -> String {
    let sci = format!("{x:.5e}");
    let Some((mantissa, exponent)) = sci.split_once('e') else { return sci };
    let exp: i32 = exponent.parse().expect("LowerExp writes an integer exponent");
    if !(-4..6).contains(&exp) {
        return format!("{}e{exp:+03}", mantissa.trim_end_matches('0').trim_end_matches('.'));
    }
    let decimal = format!("{x:.precision$}", precision = (5 - exp) as usize);
    if decimal.contains('.') {
        return decimal.trim_end_matches('0').trim_end_matches('.').into();
    }
    decimal
}

fn fixed(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => v.as_f64().map_or_else(|| repr(v), |x| format!("{x:.4}")),
    }
}

/// Choice keys keep their scalar type. Score ties follow option order, noul ties choose true.
pub(super) fn argmax(kind: &str, a: &Value) -> Option<Value> {
    let probs = &a["probabilities"];
    match kind {
        "choice" => a.get("choice").cloned(),
        "noul" => Some(if probs["true"].as_f64()? >= probs["false"].as_f64()? { "true" } else { "false" }.into()),
        "score" => {
            let mut best = None;
            let mut highest = f64::NEG_INFINITY;
            for (key, p) in probs.as_object()? {
                let p = p.as_f64()?;
                if p > highest {
                    best = Some(key);
                    highest = p;
                }
            }
            best.cloned().map(Value::String)
        }
        _ => None,
    }
}

fn against(conf: &Value, threshold: Option<f64>, kind: &str, target: f64) -> (bool, String) {
    let target = general(target);
    let Some(thr) = threshold else {
        return (false, format!("no threshold is certified for {kind} questions at max_error {target}"));
    };
    let ok = conf.as_f64().is_some_and(|c| c >= thr);
    let relation = if ok { "reaches" } else { "is below" };
    (
        ok,
        format!(
            "confidence {} {relation} the threshold {thr:.4} certified for {kind} at max_error {target}",
            fixed(conf)
        ),
    )
}

fn entry(a: &Value, chosen: &Value, threshold: Option<f64>, action: &str, reason: String) -> Value {
    let probs = a["probabilities"].as_object();
    let options = a["expected_costs"].as_object().or_else(|| probs.filter(|p| !p.is_empty()));
    let candidates = options.map(|m| m.keys().collect::<Vec<_>>());
    json!({
        "candidates": candidates, "probabilities": probs, "chosen": chosen, "threshold": threshold,
        "action": action, "reason": reason
    })
}

fn empty(action: &str, reason: String) -> Value {
    entry(&Value::Null, &Value::Null, None, action, reason)
}

fn rule_reason(rule: &Value, chosen: &Value, probs: &Value) -> String {
    let mut by = String::from("decision rule");
    if truthy(rule.get("rule_id")) {
        by.push_str(&format!(" {}", repr(&rule["rule_id"])));
    }
    if truthy(rule.get("method")) {
        by.push_str(&format!(" ({})", text(&rule["method"])));
    }
    let prob = rule.get("probability").filter(|p| !p.is_null()).unwrap_or_else(|| &probs[text(chosen)]);
    format!("{by} selected {} at {} (no max_error)", repr(chosen), fixed(prob))
}

fn plain(kind: &str, a: &Value, target: Option<f64>, threshold: Option<f64>) -> Option<Value> {
    let top = argmax(kind, a)?;
    let rule = &a["decision"];
    let chosen = rule.get("key").unwrap_or(&top);
    let conf = &a["confidence"];
    let extra = if let Some(set) = a.get("answer_set") {
        format!("; coverage {}: the answer set {}", general(a["coverage"].as_f64()?), repr(set))
    } else {
        String::new()
    };
    let Some(target) = target else {
        let reason = if rule.get("key").is_some()
            && (chosen != &top || !matches!(rule["method"].as_str(), None | Some("argmax" | "baseline")))
        {
            rule_reason(rule, chosen, &a["probabilities"])
        } else {
            format!("the most probable option, {} at {} (no max_error)", repr(chosen), fixed(conf))
        };
        return Some(entry(a, chosen, None, "answer", reason + &extra));
    };
    let (ok, mut why) = against(conf, threshold, kind, target);
    if truthy(a.get("abstain")) {
        if ok && rule.is_object() {
            why.push_str(&format!(
                ", but the answer is decision rule {}'s ({}), whose certification is {}: the certified thresholds hold for the most probable answer only",
                repr(&rule["rule_id"]), repr(&rule["key"]), repr(&rule["certification"])
            ));
        }
        Some(entry(a, chosen, threshold, "abstain", format!("{why}: abstain{extra}")))
    } else {
        Some(entry(a, chosen, threshold, "answer", format!("{why}: {}{extra}", repr(chosen))))
    }
}

fn multi(a: &Value) -> Option<Value> {
    let selected = a.get("selected")?;
    let threshold = a["threshold"].as_f64();
    let mut how = match threshold {
        Some(t) => format!("the labels with P >= {}", general(t)),
        None => format!("the set of the highest expected {} ({})", text(&a["objective"]), fixed(&a["expected_score"])),
    };
    if truthy(a.get("constraints_applied")) {
        how.push_str(&format!("; constraints applied: {}", dumps(&a["constraints_applied"])));
    }
    Some(entry(a, selected, threshold, "select", format!("{how}: {}", repr(selected))))
}

fn deferred(q: &Value, a: &Value) -> bool {
    let defer = q["defer_action"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| ["defer", "human"].into_iter().find(|k| q["costs"].get(k).is_some()));
    a["abstain"] == true
        || a["deferred"] == true
        || defer.is_some_and(|d| a["action"] == d)
        || a["automated"] == false
        || a["automated"]
            .as_object()
            .is_some_and(|flags| flags.values().any(|v| v == false) && !flags.values().any(|v| v == true))
}

fn act(q: &Value, a: &Value, target: Option<f64>, threshold: Option<f64>) -> Option<Value> {
    let chosen = a.get("action")?;
    let cheapest = a.get("refused").unwrap_or(chosen);
    let cost = a["expected_costs"].get(text(cheapest))?;
    let why = format!("the lowest expected cost is {} ({})", repr(cheapest), fixed(cost));
    if let Some(target) = target.filter(|_| a.get("refused").is_some()) {
        let noul = q["base"] == "noul"
            || !truthy(q.get("criteria"))
            || q["criteria"].as_object().is_some_and(|c| c.keys().all(|k| matches!(k.as_str(), "true" | "false")));
        let (_, below) = against(&a["confidence"], threshold, if noul { "noul" } else { "choice" }, target);
        return Some(entry(a, chosen, threshold, "defer", format!("{why}, but {below}: deferred to {}", repr(chosen))));
    }
    if deferred(q, a) {
        Some(entry(a, chosen, threshold, "defer", format!("{why}: the defer action")))
    } else {
        Some(entry(a, chosen, threshold, "act", format!("{why}: {}", repr(chosen))))
    }
}

fn tool(a: &Value, target: Option<f64>, threshold: Option<f64>) -> Option<Value> {
    if truthy(a.get("multi")) {
        let tools = a.get("tools")?;
        return Some(entry(a, tools, None, "select", format!("the set of tools {}", repr(tools))));
    }
    let chosen = &a["tool"];
    if let Some(target) = target.filter(|_| truthy(a.get("deferred"))) {
        let (_, below) = against(&a["confidence"], threshold, "choice", target);
        let reason = format!("{below}: deferred (the model's choice was {})", repr(&a["refused"]));
        return Some(entry(a, chosen, threshold, "defer", reason));
    }
    let call = if truthy(a.get("call")) { "a tool call" } else { "no tool call" };
    Some(entry(a, chosen, threshold, "answer", format!("the most probable option, {} ({call})", repr(chosen))))
}

/// The caller resolves the certificate using the calibration of the actual readout.
pub(crate) fn one(q: &Value, a: &Value, threshold: Option<f64>) -> Value {
    if a.is_null() {
        let reason = if truthy(q.get("ask_if")) {
            format!("ask_if {} is not met by the answers it names", dumps(&q["ask_if"]))
        } else {
            "not answered".into()
        };
        return empty("skip", reason);
    }
    if let (None, Some(error)) = (a.get("type"), a.get("error")) {
        return empty("error", text(error));
    }
    let kind = a.get("type").or_else(|| q.get("type")).and_then(Value::as_str).unwrap_or("choice");
    let raw = &q["max_error"];
    let target = if kind == "act" {
        raw.as_f64().or_else(|| raw.as_str()?.trim().parse().ok()).filter(|&x| x > 0.0 && x < 1.0)
    } else {
        raw.as_f64().filter(|x| x.is_finite())
    };
    let threshold = target.and(threshold);
    match kind {
        "choice" | "noul" | "score" => plain(kind, a, target, threshold),
        "multi" => multi(a),
        "act" => act(q, a, target, threshold),
        "tool" => tool(a, target, threshold),
        _ => Some(empty("answer", format!("a {kind} answer, read from several decisions (see its fields)"))),
    }
    .unwrap_or_else(|| empty("answer", "an answer of a kind the trace does not read".into()))
}
