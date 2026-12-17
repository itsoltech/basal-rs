//! Fresh, equally weighted HTTP replays in both orders. These thresholds check repeatability,
//! not statistical significance. Never extrapolate a pilot's energy to a longer run.

use serde_json::{json, Value};

use super::super::http::MAX_EXPANDED_BYTES;
use super::{Metrics, Objective};

const MIN_REQUESTS: usize = 200;
const MAX_REQUESTS: usize = 100_000;
const MIN_GAIN_PCT: f64 = 3.0;
const MAX_THROUGHPUT_LOSS_PCT: f64 = 3.0;
const MAX_HTTP_SECONDS: f64 = 600.0;

pub(super) fn min_seconds(objective: Objective) -> f64 {
    match objective {
        Objective::Energy => 10.0,
        Objective::Latency | Objective::Throughput => 5.0,
    }
}

pub(super) fn methodology(objective: Objective) -> Value {
    json!({
        "order": ["baseline", "candidate", "candidate", "baseline"],
        "min_requests_per_level": MIN_REQUESTS, "min_seconds_per_level": min_seconds(objective),
        "max_requests_per_level": MAX_REQUESTS, "max_estimated_http_seconds": MAX_HTTP_SECONDS,
        "max_expanded_response_bytes_per_level": MAX_EXPANDED_BYTES,
        "min_gain_pct_per_pair": MIN_GAIN_PCT, "max_throughput_loss_pct_per_pair": MAX_THROUGHPUT_LOSS_PCT,
    })
}

pub(super) fn inconclusive(report: &mut Value, reason: &str) {
    report["status"] = json!("inconclusive");
    report["reason"] = json!(reason);
}

/// Keep the same traffic mix at every level. Prefer 25% headroom for a faster
/// replay, but never reject a feasible measurement just to keep that margin.
pub(super) fn repetitions(
    objective: Objective,
    baseline: &Metrics,
    candidate: &Metrics,
    requests: usize,
) -> Option<usize> {
    let shortest = baseline.shortest_phase_s.min(candidate.shortest_phase_s);
    let time = min_seconds(objective) / shortest;
    let minimum = (time.ceil() as usize).max(MIN_REQUESTS.div_ceil(requests));
    let seconds = 2.0 * (baseline.wall_s + candidate.wall_s);
    // Limit automatic amplification of replies retained for comparison outside
    // the timed phase. Already supplied workloads may be run once unchanged.
    let bytes = baseline.largest_response_batch_bytes.max(candidate.largest_response_batch_bytes).max(1);
    let limit = (MAX_REQUESTS / requests)
        .min((MAX_HTTP_SECONDS / seconds) as usize)
        .min((MAX_EXPANDED_BYTES / bytes).max(1) as usize);
    (minimum <= limit).then(|| ((time * 1.25).ceil() as usize).clamp(minimum, limit))
}

fn change_pct(before: f64, after: f64) -> f64 {
    100.0 * (after - before) / before
}

pub(super) fn evaluate(
    report: &mut Value,
    objective: Objective,
    baseline_eligible: bool,
    pairs: [(&Metrics, &Metrics); 2],
) -> bool {
    let mut too_short = false;
    let mut missing_energy = false;
    let mut enough_gain = true;
    let mut throughput_ok = true;
    let comparisons = pairs.map(|(base, candidate)| {
        let throughput = change_pct(base.requests_per_second, candidate.requests_per_second);
        let latency = -change_pct(base.worst_p99_ms, candidate.worst_p99_ms);
        let energy =
            base.gpu_wh_per_1000_questions.zip(candidate.gpu_wh_per_1000_questions).map(|(a, b)| -change_pct(a, b));
        let gain = match objective {
            Objective::Energy => energy,
            Objective::Throughput => Some(throughput),
            Objective::Latency => Some(latency),
        };
        missing_energy |= matches!(objective, Objective::Energy) && energy.is_none();
        too_short |= base.shortest_phase_s.min(candidate.shortest_phase_s) < min_seconds(objective);
        enough_gain &= gain.is_some_and(|pct| pct >= MIN_GAIN_PCT);
        let per_level: Vec<_> = base.throughput_by_level.iter().zip(&candidate.throughput_by_level)
            .map(|(&a, &b)| change_pct(a, b)).collect();
        throughput_ok &= per_level.iter().all(|&gain| gain >= -MAX_THROUGHPUT_LOSS_PCT);
        json!({"throughput_gain_pct": throughput, "throughput_gain_pct_by_level": per_level, "p99_reduction_pct": latency, "energy_saving_pct": energy})
    });
    report["confirmation"]["pairs"] = json!(comparisons);
    let target_met = pairs.iter().all(|(_, b)| b.target_met);
    report["target_met"] = json!(target_met);
    if pairs.iter().any(|(a, b)| !a.verified || !b.verified) {
        report["status"] = json!("verification_failed");
    } else if missing_energy {
        report["status"] = json!("energy_unavailable");
    } else if too_short {
        inconclusive(report, "phase_too_short");
    } else if !target_met {
        report["status"] = json!("confirmation_failed");
    } else if pairs.iter().any(|(a, _)| a.target_met != baseline_eligible) {
        inconclusive(report, "baseline_target_changed");
    } else if !throughput_ok {
        inconclusive(report, "throughput_regression");
    } else if !enough_gain {
        inconclusive(report, "insufficient_gain");
    } else {
        return true;
    }
    false
}
