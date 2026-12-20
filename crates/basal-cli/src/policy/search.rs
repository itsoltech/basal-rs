//! Grid search over fit only. A prefix table per level makes the number of row scans
//! independent of the number of combinations, including for four-model cascades.

use std::cmp::Ordering;

use anyhow::{ensure, Result};
use serde::Serialize;

use super::input::Sample;
use super::Objective;

// Match the nine order statistics of fit-cascade, plus the endpoint. At most 10^4 policies.
pub(super) fn grid(fit: &Sample, levels: usize) -> Vec<Vec<f64>> {
    (0..levels)
        .map(|index| {
            let mut values: Vec<_> = fit.rows.iter().map(|row| row.scores[index].confidence).collect();
            values.sort_unstable_by(f64::total_cmp);
            values.dedup();
            let mut thresholds: Vec<_> = (0..=8).map(|i| values[i * (values.len() - 1) / 8]).collect();
            thresholds.push(1.0);
            thresholds.dedup();
            thresholds
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct Bin {
    rows: usize,
    wrong: usize,
    ms: f64,
    cost_ms: f64,
    peak_ms: f64,
}

impl Bin {
    fn merge(&mut self, other: Self) {
        self.rows += other.rows;
        self.wrong += other.wrong;
        self.ms += other.ms;
        self.cost_ms += other.cost_ms;
        self.peak_ms = self.peak_ms.max(other.peak_ms);
    }
}

// One axis per level, with an extra bin for confidence >= the largest threshold.
// At threshold index i a row goes further iff its rank (count of thresholds <= confidence)
// is <= i. After prefix aggregation a cell counts rows forwarded by ALL these levels.
fn tables(sample: &Sample, grid: &[Vec<f64>]) -> Vec<Vec<Bin>> {
    let mut cells = 1;
    let mut tables = Vec::new();
    for axis in grid {
        cells *= axis.len() + 1;
        tables.push(vec![Bin::default(); cells]);
    }
    for row in &sample.rows {
        let mut cell = 0;
        let mut elapsed = 0.0;
        for ((table, axis), score) in tables.iter_mut().zip(grid).zip(&row.scores) {
            cell = cell * (axis.len() + 1) + axis.partition_point(|&t| t <= score.confidence);
            elapsed += score.ms;
            table[cell].merge(Bin {
                rows: 1,
                wrong: usize::from(score.wrong),
                ms: score.ms,
                cost_ms: score.cost_ms,
                peak_ms: elapsed,
            });
        }
    }
    for (level, table) in tables.iter_mut().enumerate() {
        let mut stride = 1;
        for axis in grid[..=level].iter().rev() {
            let width = stride * (axis.len() + 1);
            for block in table.chunks_exact_mut(width) {
                for i in stride..width {
                    let before = block[i - stride];
                    block[i].merge(before);
                }
            }
            stride = width;
        }
    }
    tables
}

#[derive(Serialize)]
struct Level {
    reached: usize,
    accepted: usize,
    errors: usize,
}

#[derive(Serialize)]
pub(super) struct Candidate {
    pub thresholds: Vec<f64>,
    levels: Vec<Level>,
    calls: usize,
    pub automated: usize,
    pub errors: usize,
    pub error_rate: Option<f64>,
    coverage: f64,
    human: usize,
    pub manual_reviews_daily: u64,
    model_ms: f64,
    gpu_ms: Option<f64>,
    cost_ms: f64,
    pub mean_cost_ms: f64,
    pub peak_latency_ms: f64,
    pub violations: Vec<&'static str>,
}

impl Candidate {
    pub fn by_cost(&self, other: &Self) -> Ordering {
        self.cost_ms.total_cmp(&other.cost_ms).then(self.calls.cmp(&other.calls))
    }

    pub fn groups_with_errors(&self, sample: &Sample) -> usize {
        let mut errors = vec![false; sample.groups];
        for row in &sample.rows {
            let accepted = row.scores.iter().zip(&self.thresholds).find(|&(s, t)| s.confidence >= *t);
            if accepted.is_some_and(|(score, _)| score.wrong) {
                errors[row.group] = true;
            }
        }
        errors.into_iter().filter(|&wrong| wrong).count()
    }
}

pub(super) fn evaluate(sample: &Sample, grid: &[Vec<f64>], objective: &Objective, gpu: bool) -> Result<Vec<Candidate>> {
    let n = sample.rows.len();
    let tables = tables(sample, grid);
    let count = grid.iter().map(Vec::len).product();
    let mut candidates = Vec::with_capacity(count);
    // Enumerate in lexicographic threshold order. The first minimum wins exact ties.
    for index in 0..count {
        let mut levels = Vec::with_capacity(grid.len());
        let mut thresholds = Vec::with_capacity(grid.len());
        let mut stride = count;
        let mut cell = 0;
        let mut totals = Bin::default();
        for (axis, table) in grid.iter().zip(&tables) {
            stride /= axis.len();
            let i = (index / stride) % axis.len();
            thresholds.push(axis[i]);
            cell *= axis.len() + 1;
            // Last bin on this axis includes every row that reached this model.
            let reached = table[cell + axis.len()];
            cell += i;
            let forwarded = table[cell];
            totals.merge(reached);
            levels.push(Level {
                reached: reached.rows,
                accepted: reached.rows - forwarded.rows,
                errors: reached.wrong - forwarded.wrong,
            });
        }
        let automated: usize = levels.iter().map(|l| l.accepted).sum();
        let errors: usize = levels.iter().map(|l| l.errors).sum();
        let human = n - automated;
        let manual_reviews_daily = (human as u128 * u128::from(objective.daily_volume)).div_ceil(n as u128) as u64;
        let cost_ms = totals.cost_ms + objective.review_ms * human as f64;
        ensure!(
            totals.ms.is_finite() && totals.peak_ms.is_finite() && cost_ms.is_finite(),
            "przepełnienie sumy czasów"
        );
        let error_rate = (automated > 0).then(|| errors as f64 / automated as f64);
        let mut violations = Vec::new();
        match error_rate {
            None => violations.push("no_automation"),
            Some(rate) if rate > objective.max_error => violations.push("max_error"),
            _ => {}
        }
        if manual_reviews_daily > objective.max_manual_reviews_daily {
            violations.push("max_manual_reviews_daily");
        }
        if totals.peak_ms >= objective.max_latency_ms as f64 {
            violations.push("max_latency_ms");
        }
        candidates.push(Candidate {
            thresholds,
            levels,
            calls: totals.rows,
            automated,
            errors,
            error_rate,
            coverage: automated as f64 / n as f64,
            human,
            manual_reviews_daily,
            model_ms: totals.ms,
            gpu_ms: gpu.then_some(totals.cost_ms),
            cost_ms,
            mean_cost_ms: cost_ms / n as f64,
            peak_latency_ms: totals.peak_ms,
            violations,
        });
    }
    Ok(candidates)
}

#[derive(Serialize)]
pub(super) struct Tradeoff<'a> {
    pub goal: &'static str,
    pub fit: &'a Candidate,
}

// Prefer solutions where relaxing only this limit suffices. If none exist,
// show the minimum with the fewest other broken limits. Never search holdout.
pub(super) fn tradeoffs(candidates: &[Candidate]) -> Vec<Tradeoff<'_>> {
    let mut results = Vec::new();
    for goal in ["max_error", "max_manual_reviews_daily", "max_latency_ms"] {
        let other = |c: &Candidate| c.violations.iter().filter(|&&name| name != goal).count();
        let best = candidates.iter().filter(|c| c.automated > 0).min_by(|a, b| {
            other(a)
                .cmp(&other(b))
                .then_with(|| match goal {
                    "max_error" => {
                        (a.errors as u128 * b.automated as u128).cmp(&(b.errors as u128 * a.automated as u128))
                    }
                    "max_manual_reviews_daily" => a.human.cmp(&b.human),
                    _ => a.peak_latency_ms.total_cmp(&b.peak_latency_ms),
                })
                .then_with(|| a.by_cost(b))
        });
        if let Some(fit) = best {
            results.push(Tradeoff { goal, fit });
        }
    }
    results
}
