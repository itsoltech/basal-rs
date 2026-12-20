//! Aggregates use the common sample. An unmatched request or an error never counts as agreement.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use anyhow::Result;
use serde::Serialize;
use serde_json::{json, Value};

use super::record::{Decision, Issue, Observation, Reply, Response};
use super::Gold;

#[derive(Default, Serialize)]
struct Latency {
    n: usize,
    p95: Option<f64>,
    p99: Option<f64>,
    #[serde(skip)]
    samples: Vec<f64>,
}

impl Latency {
    fn finish(&mut self) {
        self.n = self.samples.len();
        if self.n != 0 {
            self.samples.sort_unstable_by(f64::total_cmp);
            self.p95 = Some(self.samples[(95 * self.n).div_ceil(100) - 1]);
            self.p99 = Some(self.samples[(99 * self.n).div_ceil(100) - 1]);
        }
    }
}

#[derive(Default, Serialize)]
struct Resources {
    gpu_ms: Option<f64>,
    rss_mb: Option<f64>,
    vram_mb: Option<f64>,
    gpu_samples: usize,
    rss_samples: usize,
    vram_samples: usize,
}

#[derive(Default, Serialize)]
struct Side {
    models: BTreeSet<String>,
    signatures: BTreeSet<String>,
    automatic: usize,
    manual: usize,
    unknown: usize,
    errors: usize,
    missing: usize,
    skipped: usize,
    labeled: usize,
    correct: usize,
    automatic_labeled: usize,
    automatic_incorrect: usize,
    cache_hits: usize,
    latency_ms: Latency,
    resources: Resources,
}

impl Side {
    fn measure(&mut self, data: &Response) {
        if let Some(model) = &data.model {
            self.models.insert(model.clone());
        }
        if let Some(signature) = &data.signature {
            self.signatures.insert(signature.clone());
        }
        self.cache_hits += usize::from(data.cached);
        if let Some(ms) = data.latency_ms {
            self.latency_ms.samples.push(ms);
        }
        let r = &mut self.resources;
        if let Some(ms) = data.gpu_ms {
            r.gpu_samples += 1;
            let mean = r.gpu_ms.get_or_insert(0.0);
            *mean += (ms - *mean) / r.gpu_samples as f64;
        }
        if let Some(mb) = data.rss_mb {
            r.rss_samples += 1;
            r.rss_mb = Some(r.rss_mb.unwrap_or_default().max(mb));
        }
        if let Some(mb) = data.vram_mb {
            r.vram_samples += 1;
            r.vram_mb = Some(r.vram_mb.unwrap_or_default().max(mb));
        }
    }

    fn issue(&mut self, issue: Issue) {
        match issue {
            Issue::Missing | Issue::UnverifiedDecision => self.missing += 1,
            Issue::Skipped => self.skipped += 1,
            _ => self.errors += 1,
        }
    }

    /// A failed reply is evidence even if the request key or the other capture is missing.
    fn unmatched(&mut self, reply: Option<&Reply>) -> Option<Issue> {
        match reply? {
            Err(issue) => {
                self.issue(*issue);
                Some(*issue)
            }
            Ok(data) => {
                for answer in data.answers.values() {
                    if let Observation::Issue(issue) = answer {
                        self.issue(*issue);
                    }
                }
                None
            }
        }
    }

    fn observe(&mut self, decision: &Decision, gold: Option<&Value>) -> Option<bool> {
        match decision.automated {
            Some(true) => self.automatic += 1,
            Some(false) => self.manual += 1,
            None => self.unknown += 1,
        }
        let correct = decision.correct(gold?);
        self.labeled += 1;
        self.correct += usize::from(correct);
        if decision.automated == Some(true) {
            self.automatic_labeled += 1;
            self.automatic_incorrect += usize::from(!correct);
        }
        Some(correct)
    }
}

#[derive(Default, Serialize)]
pub(super) struct Report {
    version: u8,
    pub threshold: f64,
    matched_requests: usize,
    readouts: usize,
    pub compared: usize,
    changed: usize,
    automation_unchanged: usize,
    manual_to_auto: usize,
    auto_to_manual: usize,
    threshold_crossings: usize,
    regressions: usize,
    improvements: usize,
    excluded: usize,
    exclusions: BTreeMap<&'static str, usize>,
    unused_labels: usize,
    probability_samples: usize,
    mean_abs_probability_delta: Option<f64>,
    baseline: Side,
    candidate: Side,
    review_count: usize,
    review: Vec<Value>,
    #[serde(skip)]
    save_details: bool,
    #[serde(skip)]
    sum_delta: f64,
}

impl Report {
    pub fn new(threshold: f64, save_details: bool) -> Self {
        Self { version: 1, threshold, save_details, ..Self::default() }
    }

    fn review(
        &mut self,
        id: &Value,
        question: Option<&str>,
        reasons: &[&str],
        baseline: impl Serialize,
        candidate: impl Serialize,
    ) {
        self.review_count += 1;
        if self.save_details {
            self.review.push(json!({
                "id": id, "question": question, "reasons": reasons,
                "baseline": baseline, "candidate": candidate
            }));
        }
    }

    pub fn exclude(&mut self, id: &Value, reason: &'static str, left: Option<&Reply>, right: Option<&Reply>) {
        self.excluded += 1;
        *self.exclusions.entry(reason).or_default() += 1;
        match reason {
            "missing_baseline" => self.baseline.missing += 1,
            "missing_candidate" => self.candidate.missing += 1,
            _ => {}
        }
        let a = self.baseline.unmatched(left);
        let b = self.candidate.unmatched(right);
        self.review(id, None, &[reason], a, b);
    }

    pub fn compare(&mut self, id: &Value, baseline: Reply, candidate: Reply, gold: &Gold) {
        self.matched_requests += 1;
        let (Ok(a), Ok(b)) = (&baseline, &candidate) else {
            let a = self.baseline.unmatched(Some(&baseline));
            let b = self.candidate.unmatched(Some(&candidate));
            self.review(id, None, &["request_issue"], a, b);
            return;
        };
        self.baseline.measure(a);
        self.candidate.measure(b);
        let names = a.answers.keys().chain(b.answers.keys()).collect::<BTreeSet<_>>();
        let missing = Observation::Issue(Issue::Missing);
        for name in names {
            let left = a.answers.get(name).unwrap_or(&missing);
            let right = b.answers.get(name).unwrap_or(&missing);
            let (Observation::Decision(before), Observation::Decision(after)) = (left, right) else {
                if let Observation::Issue(issue) = left {
                    self.baseline.issue(*issue);
                }
                if let Observation::Issue(issue) = right {
                    self.candidate.issue(*issue);
                }
                self.review(id, Some(name), &["question_issue"], left, right);
                continue;
            };
            let reasons = self.decisions(before, after, gold.get(name));
            if !reasons.is_empty() {
                self.review(id, Some(name), &reasons, left, right);
            }
        }
    }

    fn decisions(&mut self, a: &Decision, b: &Decision, gold: Option<&Value>) -> Vec<&'static str> {
        let mut reasons = Vec::new();
        self.compared += 1;
        self.readouts += usize::from(a.kind == "argmax");
        if a.kind != b.kind || a.answer != b.answer {
            self.changed += 1;
            reasons.push("answer_changed");
        }
        match (a.automated, b.automated) {
            (Some(false), Some(true)) => {
                self.manual_to_auto += 1;
                reasons.push("manual_to_auto");
            }
            (Some(true), Some(false)) => {
                self.auto_to_manual += 1;
                reasons.push("auto_to_manual");
            }
            (None, _) | (_, None) => reasons.push("unknown_automation"),
            _ => self.automation_unchanged += 1,
        }
        if a.refused != b.refused {
            reasons.push("refusal_changed");
        }
        if let (Some(left), Some(right)) = (a.confidence, b.confidence) {
            if (left >= self.threshold) != (right >= self.threshold) {
                self.threshold_crossings += 1;
                reasons.push("threshold_crossed");
            }
        }
        if a.kind == b.kind && a.probabilities.keys().eq(b.probabilities.keys()) {
            for (p, q) in a.probabilities.values().zip(b.probabilities.values()) {
                self.sum_delta += (p - q).abs();
                self.probability_samples += 1;
            }
        } else {
            reasons.push("distribution_mismatch");
        }
        let before = self.baseline.observe(a, gold);
        let after = self.candidate.observe(b, gold);
        if before == Some(false) {
            reasons.push("baseline_incorrect");
            self.improvements += usize::from(after == Some(true));
        }
        if after == Some(false) {
            reasons.push("candidate_incorrect");
            self.regressions += usize::from(before == Some(true));
        }
        reasons
    }

    pub fn finish(&mut self, unused_labels: usize) {
        self.unused_labels = unused_labels;
        if self.probability_samples > 0 {
            self.mean_abs_probability_delta = Some(self.sum_delta / self.probability_samples as f64);
        }
        self.baseline.latency_ms.finish();
        self.candidate.latency_ms.finish();
    }

    pub fn print(&self) -> Result<()> {
        let mut out = std::io::stdout().lock();
        let number = |n: Option<f64>| n.map_or_else(|| "—".into(), |x| format!("{x:.3}"));
        writeln!(
            out,
            "Pary zapisów {} (w tym odczyty p_cal {}) · wykluczone {} · próg {}",
            self.matched_requests, self.readouts, self.excluded, self.threshold
        )?;
        for (reason, count) in &self.exclusions {
            writeln!(out, "  {reason} · {count}")?;
        }
        writeln!(
            out,
            "Porównane odpowiedzi {} · zgodne odpowiedzi {} · zmienione odpowiedzi {} · do sprawdzenia {}",
            self.compared,
            self.compared - self.changed,
            self.changed,
            self.review_count
        )?;
        writeln!(
            out,
            "Bez zmiany trybu {} · ręczna → automatyczna {} · automatyczna → ręczna {} · przekroczenia progu {}",
            self.automation_unchanged, self.manual_to_auto, self.auto_to_manual, self.threshold_crossings
        )?;
        if let Some(mean) = self.mean_abs_probability_delta {
            writeln!(
                out,
                "Średnia bezwzględna różnica prawdopodobieństw {:.4} p.p. ({} opcji)",
                mean * 100.0,
                self.probability_samples
            )?;
        }
        for (name, s) in [("Baza", &self.baseline), ("Kandydat", &self.candidate)] {
            writeln!(
                out,
                "{name} · automatyczne {} · ręczne {} · nieustalone {} · błędy {} · braki {} · pominięte {}",
                s.automatic, s.manual, s.unknown, s.errors, s.missing, s.skipped
            )?;
            let t = &s.latency_ms;
            let r = &s.resources;
            writeln!(
                out,
                "  Opóźnienie [ms] p95 {} · p99 {} (n={}) · średni czas GPU [ms] {} · maks. RAM/VRAM [MB] {}/{}",
                number(t.p95),
                number(t.p99),
                t.n,
                number(r.gpu_ms),
                number(r.rss_mb),
                number(r.vram_mb)
            )?;
            if s.labeled > 0 {
                writeln!(
                    out,
                    "  Trafne {}/{} · błędne automatyczne {}/{} z etykietą",
                    s.correct, s.labeled, s.automatic_incorrect, s.automatic_labeled
                )?;
            }
        }
        if self.baseline.labeled != 0 || self.unused_labels != 0 {
            writeln!(
                out,
                "Regresje {} · poprawy {} · niewykorzystane wpisy etykiet {}",
                self.regressions, self.improvements, self.unused_labels
            )?;
        }
        Ok(())
    }
}
