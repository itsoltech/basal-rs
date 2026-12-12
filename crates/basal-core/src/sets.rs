//! Port of upstream `basal/sets.py`: independent label sets and their constraints.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::request::{Item, MultiSpec};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Objective {
    #[default]
    Threshold,
    Exact,
    Iou,
    F1,
}

impl Objective {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "threshold" => Some(Self::Threshold),
            "exact" => Some(Self::Exact),
            "iou" => Some(Self::Iou),
            "f1" => Some(Self::F1),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Threshold => "threshold",
            Self::Exact => "exact",
            Self::Iou => "iou",
            Self::F1 => "f1",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Rules {
    pub objective: Objective,
    pub exclusive: Vec<usize>,
    pub fallback: Option<usize>,
    pub fallback_threshold: Option<f64>,
    pub fallback_threshold_source: Option<&'static str>,
}

impl Rules {
    pub fn extended(&self) -> bool {
        self.objective != Objective::Threshold || !self.exclusive.is_empty() || self.fallback.is_some()
    }
}

/// Stable upstream calibration key: compact UTF-8 JSON of sorted (key, label) pairs and the fallback key.
pub fn label_set_id(
    keys: &[String],
    labels: &[String],
    fallback: &(impl Serialize + ?Sized),
) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let mut pairs: Vec<_> = keys.iter().zip(labels).collect();
    pairs.sort_unstable();
    let mut hash = Sha256::new();
    hash.update(b"[");
    serde_json::to_writer(&mut hash, &pairs)?;
    hash.update(b",");
    // arbitrary_precision retains the input spelling (1.00), whereas Python hashes the parsed number (1.0).
    let fallback = serde_json::to_value(fallback)?;
    if fallback.is_number() {
        hash.update(crate::pyjson::dumps(&fallback));
    } else {
        serde_json::to_writer(&mut hash, &fallback)?;
    }
    hash.update(b"]");
    Ok(format!("{:x}", hash.finalize())[..16].to_string())
}

/// Gauss-Legendre nodes and weights on [0, 1]; enough nodes integrate the score polynomials exactly up to rounding.
fn nodes(m: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (m as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..64 {
            let (mut p0, mut p1) = (1.0, z);
            for j in 2..=m {
                let p = ((2 * j - 1) as f64 * z * p1 - (j - 1) as f64 * p0) / j as f64;
                p0 = p1;
                p1 = p;
            }
            derivative = m as f64 * (z * p1 - p0) / (z * z - 1.0);
            let next = z - p1 / derivative;
            let done = (next - z).abs() <= 4.0 * f64::EPSILON;
            z = next;
            if done {
                break;
            }
        }
        out.push(((z + 1.0) / 2.0, 1.0 / ((1.0 - z * z) * derivative * derivative)));
    }
    out
}

/// Expected score of selecting each prefix. Callers validate at most 256 labels for IoU/F1.
pub fn expected_scores(p: &[f64], objective: Objective) -> Vec<f64> {
    let n = p.len();
    let mut out = vec![0.0; n + 1];
    if objective == Objective::Exact {
        for i in 0..n {
            out[i + 1] = out[i] + p[i].clamp(0.0, 1.0).ln();
        }
        let mut suffix = 0.0;
        out[n] = out[n].exp();
        for i in (0..n).rev() {
            suffix += (-p[i].clamp(0.0, 1.0)).ln_1p();
            out[i] = (out[i] + suffix).exp();
        }
        return out;
    }
    out[0] = p.iter().map(|v| 1.0 - v).product();
    if n == 0 {
        return out;
    }
    let mut m = 8;
    let degree = if objective == Objective::Iou { n - 1 } else { 2 * n - 1 };
    while 2 * m - 1 < degree {
        m *= 2;
    }
    let sum_p: Vec<f64> = p
        .iter()
        .scan(0.0, |sum, v| {
            *sum += v;
            Some(*sum)
        })
        .collect();
    for (t, weight) in nodes(m) {
        let factors: Vec<f64> = p.iter().map(|v| 1.0 + v * (t - 1.0)).collect();
        if objective == Objective::Iou {
            let mut suffix = vec![1.0; n + 1];
            for i in (0..n).rev() {
                suffix[i] = suffix[i + 1] * factors[i];
            }
            let mut power = 1.0;
            for k in 1..=n {
                out[k] += weight * power * suffix[k] * sum_p[k - 1];
                power *= t;
            }
        } else {
            let product: f64 = factors.iter().product();
            let (mut sum, mut power) = (0.0, t);
            for k in 1..=n {
                sum += p[k - 1] / factors[k - 1] * product;
                out[k] += 2.0 * weight * power * sum;
                power *= t;
            }
        }
    }
    for v in &mut out[1..] {
        *v = v.min(1.0);
    }
    out
}

/// Like upstream math.fsum, keep non-overlapping partials so equal sets of factors tie in any order.
fn exact_log_score(labels: impl Iterator<Item = (f64, bool)>) -> f64 {
    let mut partials = Vec::<f64>::new();
    for (p, selected) in labels {
        let p = p.clamp(0.0, 1.0);
        let mut x = if selected { p.ln() } else { (-p).ln_1p() };
        if x == f64::NEG_INFINITY {
            return x;
        }
        partials.retain_mut(|partial| {
            let mut y = *partial;
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            // FastTwoSum: the rounding error of x + y becomes the new smaller partial.
            let sum = x + y;
            *partial = y - (sum - x);
            x = sum;
            *partial != 0.0
        });
        if x != 0.0 {
            partials.push(x);
        }
    }
    let mut sum = partials.pop().unwrap_or_default();
    while let Some(y) = partials.pop() {
        let next = sum + y;
        let error = y - (next - sum);
        sum = next;
        if error != 0.0 {
            // Resolve a halfway case when smaller partials carry the result across the midpoint.
            if partials.last().is_some_and(|x| x.is_sign_positive() == error.is_sign_positive()) {
                let rounded = sum + 2.0 * error;
                if rounded - sum == 2.0 * error {
                    sum = rounded;
                }
            }
            break;
        }
    }
    sum
}

pub(crate) struct Selection {
    pub indices: Vec<usize>,
    pub score: Option<f64>,
    pub constraints: Option<Value>,
}

/// Select labels under upstream objectives, keeping input order on probability ties.
pub(crate) fn select(item: &Item, p: &[f64], spec: &MultiSpec) -> Selection {
    let rules = &spec.rules;
    let mut excluded = rules.exclusive.clone();
    if let Some(i) = rules.fallback {
        if !excluded.contains(&i) {
            excluded.push(i);
        }
    }
    let mut order: Vec<usize> = (0..p.len()).filter(|i| !excluded.contains(i)).collect();
    // Signed zeros compare equal in Python. Keep their input order even when min forces a zero.
    order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or_else(|| p[b].total_cmp(&p[a])));
    let one_ok = spec.min.unwrap_or(0) <= 1 && spec.max.is_none_or(|n| n >= 1);
    let mut chosen = "labels";
    let mut forced_one = false;
    let (mut indices, mut score) = if rules.objective == Objective::Threshold {
        let mut indices: Vec<usize> = order.iter().copied().filter(|&i| p[i] >= spec.threshold).collect();
        if let Some(max) = spec.max {
            let length = if max < 0 { indices.len().saturating_sub(max.unsigned_abs() as usize) } else { max as usize };
            indices.truncate(length);
        }
        if let Some(min) = spec.min {
            if (indices.len() as i64) < min {
                forced_one = min == 1;
                indices = order.iter().copied().take(min.max(0) as usize).collect();
            }
        }
        (indices, None)
    } else {
        let lo = (spec.min.unwrap_or(0).max(0) as usize).min(order.len());
        let hi = spec.max.map_or(order.len(), |n| n.max(0) as usize).min(order.len());
        let all = order.iter().chain(&excluded).map(|&i| p[i]);
        if rules.objective == Objective::Exact {
            let best = order.partition_point(|&i| p[i] >= 0.5).clamp(lo.min(hi), hi);
            let log_score = exact_log_score(all.enumerate().map(|(rank, p)| (p, rank < best)));
            (order[..best].to_vec(), Some(log_score))
        } else {
            let probabilities: Vec<_> = all.collect();
            let scores = expected_scores(&probabilities, rules.objective);
            let mut best = lo;
            for k in lo..=hi {
                if scores[k] > scores[best] {
                    best = k;
                }
            }
            (order[..best].to_vec(), Some(scores[best]))
        }
    };
    let mut alone = excluded;
    if let Some(i) = rules.fallback {
        alone.retain(|&j| j != i);
    }
    let fallback_threshold =
        rules.fallback_threshold.or((rules.objective == Objective::Threshold).then_some(spec.threshold));
    let solo_score = |i| {
        if rules.objective == Objective::Exact {
            return exact_log_score(p.iter().enumerate().map(|(j, &p)| (p, j == i)));
        }
        let probabilities: Vec<_> =
            std::iter::once(p[i]).chain(p.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| *v)).collect();
        expected_scores(&probabilities, rules.objective)[1]
    };
    if one_ok {
        if rules.objective == Objective::Threshold {
            let mut best = None;
            for &i in &alone {
                if (forced_one || p[i] >= spec.threshold) && best.is_none_or(|j| p[i] > p[j]) {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                if indices.is_empty() || indices.iter().all(|&j| p[i] > p[j]) {
                    indices = vec![i];
                    chosen = "exclusive";
                }
            }
        } else if let Some(best) = &mut score {
            for &i in &alone {
                let s = solo_score(i);
                if s > *best {
                    indices.clear();
                    indices.push(i);
                    *best = s;
                    chosen = "exclusive";
                }
            }
        }
        // With a threshold, only the winning fallback needs a score. Otherwise it must beat the empty set.
        let fallback = rules.fallback.filter(|&i| indices.is_empty() && fallback_threshold.is_none_or(|t| p[i] >= t));
        if let Some(i) = fallback {
            let candidate = score.map(|_| solo_score(i));
            if fallback_threshold.is_some() || candidate.zip(score).is_some_and(|(s, best)| s > best) {
                indices.push(i);
                score = candidate;
                chosen = "fallback";
            }
        }
    }
    // Exponentiate only the winner. Even distinct likelihoods can both underflow to zero.
    if rules.objective == Objective::Exact {
        score = score.map(f64::exp);
    }
    let constraints = (!alone.is_empty() || rules.fallback.is_some()).then(|| {
        let mut value = Map::with_capacity(if rules.fallback.is_some() { 5 } else { 3 });
        value.insert("exclusive".into(), Value::Array(alone.into_iter().map(|i| item.answer_key(i)).collect()));
        value.insert("fallback".into(), rules.fallback.map_or(Value::Null, |i| item.answer_key(i)));
        value.insert("chosen".into(), if indices.is_empty() { "empty" } else { chosen }.into());
        if rules.fallback.is_some() {
            value.insert("fallback_threshold".into(), fallback_threshold.map_or(Value::Null, crate::decision::num));
            value.insert(
                "fallback_threshold_source".into(),
                rules.fallback_threshold_source.unwrap_or("default").into(),
            );
        }
        Value::Object(value)
    });
    Selection { indices, score, constraints }
}
