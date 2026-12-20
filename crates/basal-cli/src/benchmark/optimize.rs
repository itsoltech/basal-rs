//! Constrained search over serve configurations using the same HTTP scheduler and memory guards as benchmark.

mod confirmation;
mod settings;
mod verification;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, ValueEnum};
use serde::Serialize;
use serde_json::{json, Value};

use super::{resources, workload, GpuArgs, ModelArgs, Options, Scenario, Schedule};
use settings::Candidate;
pub(super) use verification::Trial;

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Objective {
    /// Minimalne najgorsze p99 ze wszystkich poziomów współbieżności.
    Latency,
    /// Maksymalna liczba żądań na sekundę przy zachowaniu limitu p99.
    Throughput,
    /// Minimalna energia GPU na 1000 pytań. Wymaga odczytu na każdej karcie.
    Energy,
}

#[derive(Args)]
pub(crate) struct OptimizeOptions {
    /// Plik JSONL z żądaniami /v1/systemone lub rekordami benchmarku z polem request.
    #[arg(long)]
    workload: PathBuf,
    /// Limit p99 HTTP w milisekundach, np. 100 lub 100ms. Obowiązuje na każdym poziomie.
    #[arg(long, value_parser = target_ms)]
    target_p99: f64,
    /// Kryterium wyboru spośród ustawień spełniających limit.
    #[arg(long, value_enum, default_value_t = Objective::Throughput)]
    objective: Objective,
    /// Rosnące poziomy współbieżności (1..256). Domyślnie 1 i 4, do liczby żądań.
    #[arg(long, value_delimiter = ',')]
    concurrency: Vec<usize>,
    /// Alternatywne okno zbierania powracających żądań (ms). 0 wyłącza oczekiwanie.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(0..=1000))]
    batch_window_ms: u64,
    /// Dopuszczalna bezwzględna różnica wyników liczbowych (0..1). Decyzje muszą być identyczne.
    #[arg(long, default_value_t = 0.0)]
    max_abs_diff: f64,
    /// Limit konfiguracji wraz z bazową, bez czterech przebiegów potwierdzających.
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u8).range(2..=12))]
    max_candidates: u8,
    /// Liczba żądań rozgrzewki na klasę przed każdym przebiegiem (0..10).
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Limit czasu pojedynczego żądania HTTP.
    #[arg(long, default_value_t = 120_000)]
    timeout_ms: u64,
    /// Minimalna rezerwa dostępnej pamięci RAM w GiB.
    #[arg(long, default_value_t = 2.0)]
    ram_reserve_gib: f64,
    /// Minimalna rezerwa dostępnej pamięci GPU w GiB.
    #[arg(long, default_value_t = 1.0)]
    gpu_reserve_gib: f64,
    /// Limit równoczesnych dużych żądań serwera.
    #[arg(long, default_value_t = crate::serve::DEFAULT_MAX_LARGE_INFLIGHT)]
    max_large_inflight: usize,
    /// Zapisz raport JSON także do nowego pliku.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Zapisz potwierdzoną konfigurację basal serve do nowego pliku YAML.
    #[arg(long)]
    config_out: Option<PathBuf>,
}

fn target_ms(text: &str) -> Result<f64, String> {
    text.strip_suffix("ms")
        .unwrap_or(text)
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| "podaj dodatni, skończony czas w ms".into())
}

pub(crate) fn optimize(model: &ModelArgs, gpu: &GpuArgs, args: &OptimizeOptions) -> Result<()> {
    ensure!(!gpu.model_options.is_edge(), "Edge uses its own native scheduler and kernels");
    ensure!((0.0..=1.0).contains(&args.max_abs_diff), "--max-abs-diff musi należeć do [0,1]");
    ensure!(args.out.is_none() || args.out != args.config_out, "--out i --config-out muszą być różnymi plikami");
    for path in args.out.iter().chain(&args.config_out) {
        match path.symlink_metadata() {
            Ok(_) => bail!("{} już istnieje, wybierz nową ścieżkę", path.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("sprawdzanie ścieżki {}", path.display())),
        }
    }
    let raw = workload::load_replay(&args.workload, true)?;
    let base = Candidate::baseline(model, gpu, args, raw.mixed.len())?;
    resources::check_open_files(*base.server.concurrency.last().context("optimize: brak współbieżności")?)?;
    let mut report = json!({
        "schema_version": 2, "runtime_version": crate::version(), "source": raw.source,
        "objective": args.objective, "target_p99_ms": args.target_p99,
        "methodology": {
            "confirmation": confirmation::methodology(args.objective),
            "traffic": "closed_loop", "transport": "loopback HTTP /v1/systemone", "order": "file",
            "concurrency": base.server.concurrency, "warmup_per_class": args.warmup, "timeout_ms": args.timeout_ms,
            "p99_method": "nearest_rank_per_level", "max_abs_diff": args.max_abs_diff,
            "reference": "first baseline reply per payload in input order at the first concurrency level",
            "energy": "whole GPU(s), measured HTTP phases only", "max_candidates": args.max_candidates,
            "ram_reserve_gib": args.ram_reserve_gib, "gpu_reserve_gib": args.gpu_reserve_gib,
        },
        "status": "aborted", "target_met": null, "recommendation": null, "config_yaml": null,
    });
    if raw.mixed.len() < 100 {
        crate::warn!("optimize: wstępny pomiar ma mniej niż 100 żądań na poziom, p99 jest maksimum próby");
    }
    let mut search = Search { model, args, raw, reference: BTreeMap::new(), runs: Vec::new() };
    let result = search.run(base, &mut report);
    if let Err(e) = &result {
        report["reason"] = json!(format!("{e:#}"));
    }
    report["candidates"] = Value::Array(search.runs);
    let encoded = serde_json::to_string_pretty(&report)? + "\n";
    if let Some(path) = &args.out {
        write_new(path, &encoded)?;
    }
    std::io::stdout().lock().write_all(encoded.as_bytes()).context("zapisywanie raportu na stdout")?;
    result?;
    let Some(yaml) = report["config_yaml"].as_str() else {
        bail!("optimize: brak potwierdzonej konfiguracji ({})", report["status"]);
    };
    if let Some(path) = &args.config_out {
        write_new(path, yaml)?;
    }
    Ok(())
}

fn write_new(path: &Path, text: &str) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).with_context(|| format!("tworzenie {}", path.display()))?;
    file.write_all(text.as_bytes()).with_context(|| format!("zapisywanie {}", path.display()))
}

struct Search<'a> {
    model: &'a ModelArgs,
    args: &'a OptimizeOptions,
    raw: workload::RawWorkload,
    reference: BTreeMap<[u8; 32], Value>,
    runs: Vec<Value>,
}

impl Search<'_> {
    fn run(&mut self, base: Candidate, report: &mut Value) -> Result<()> {
        base.gpu.check_layer_split(&self.model.model)?;
        let objective = self.args.objective;
        let mut baseline = self.measure(&base, 1, None)?;
        let mut screening_repeats = 1;
        // A working cumulative counter can stand still for a very short pilot. Repeat
        // the entire screen at the same longer length, once, only when meters started.
        if matches!(objective, Objective::Energy)
            && baseline.verified
            && baseline.meters_started
            && baseline.gpu_wh_per_1000_questions.is_none()
            && baseline.shortest_phase_s < confirmation::min_seconds(objective)
        {
            let Some(repeats) = confirmation::repetitions(objective, &baseline, &baseline, self.raw.mixed.len()) else {
                confirmation::inconclusive(report, "replay_budget_exceeded");
                return Ok(());
            };
            self.runs[0]["energy_probe"] = json!(true);
            screening_repeats = repeats;
            baseline = self.measure(&base, repeats, None)?;
        }
        // A missing control cannot establish a gain, even if an alternative meets p99.
        if !baseline.verified {
            report["status"] = json!("verification_failed");
            return Ok(());
        }
        if matches!(objective, Objective::Energy) && baseline.gpu_wh_per_1000_questions.is_none() {
            report["status"] = json!("energy_unavailable");
            report["target_met"] = json!(baseline.target_met);
            return Ok(());
        }
        let base_index = self.runs.len() - 1;
        let alternatives = base.alternatives(&self.runs[base_index], self.args.batch_window_ms);
        let mut best: Option<(f64, Candidate, usize, Metrics)> = None;
        let mut target_met = baseline.target_met;
        for candidate in alternatives.into_iter().take(usize::from(self.args.max_candidates - 1)) {
            let index = self.runs.len();
            let metrics = self.measure(&candidate, screening_repeats, None)?;
            target_met |= metrics.target_met;
            if let Some(rank) = metrics.rank(objective) {
                if best.as_ref().is_none_or(|(score, ..)| rank < *score) {
                    best = Some((rank, candidate, index, metrics));
                }
            }
        }
        report["target_met"] = json!(target_met);
        if !target_met {
            report["status"] = json!("target_unmet");
            return Ok(());
        }
        let Some((rank, candidate, index, screening)) = best else {
            if baseline.rank(objective).is_none() {
                report["status"] = json!("energy_unavailable");
            } else {
                confirmation::inconclusive(report, "no_eligible_alternative");
            }
            return Ok(());
        };
        if baseline.rank(objective).is_some_and(|control| rank >= control) {
            confirmation::inconclusive(report, "baseline_best");
            return Ok(());
        }
        let Some(factor) =
            confirmation::repetitions(objective, &baseline, &screening, self.raw.mixed.len() * screening_repeats)
        else {
            confirmation::inconclusive(report, "replay_budget_exceeded");
            return Ok(());
        };
        let repeats = factor * screening_repeats;
        report["confirmation"] = json!({
            "candidate": candidate.name, "baseline_eligible": baseline.target_met,
            "planned_repeats": repeats, "estimated_http_seconds": 2.0 * factor as f64 * (baseline.wall_s + screening.wall_s),
        });
        // Both trials in each pair start with a fresh server. Reversing the second pair
        // limits order bias. Screening runs are never reused as confirmation evidence.
        let a1 = self.measure(&base, repeats, Some(base_index))?;
        let b1 = self.measure(&candidate, repeats, Some(index))?;
        let b2 = self.measure(&candidate, repeats, Some(index))?;
        let a2 = self.measure(&base, repeats, Some(base_index))?;
        if !confirmation::evaluate(report, objective, baseline.target_met, [(&a1, &b1), (&a2, &b2)]) {
            return Ok(());
        }

        let selected = &self.runs[index];
        let name = selected["model"]["name"].as_str().context("optimize: brak nazwy modelu")?;
        let mut source = crate::config::model_ref(&self.model.model)?;
        if source.repo.is_some() {
            source.revision = selected["model"]["resolved_revision"].as_str().map(str::to_owned);
        }
        report["config_yaml"] = json!(candidate.yaml(&source, name)?);
        report["recommendation"] = json!(candidate.name);
        report["status"] = json!("confirmed");
        Ok(())
    }

    fn measure(&mut self, candidate: &Candidate, repeats: usize, control: Option<usize>) -> Result<Metrics> {
        let confirmation = control.is_some();
        let baseline = self.runs.is_empty();
        let gpu = &candidate.gpu;
        let mut trial = Trial {
            repeats,
            batch_window_ms: candidate.batch_window_ms,
            devices: gpu.devices(),
            reference: &mut self.reference,
            learning: baseline,
            tolerance: self.args.max_abs_diff,
        };
        let name = candidate.name;
        crate::progress!("optimize: {name}{}", if confirmation { " (potwierdzenie)" } else { "" });
        let mut run = json!({"name": name, "confirmation": confirmation, "workload_repeats": repeats, "model": {}, "status": "not_run",
            "p99_is_sample_maximum": self.raw.mixed.len() * repeats < 100, "batch_window_ms": candidate.batch_window_ms});
        let result = super::execute(
            self.model,
            gpu,
            gpu.quantization(&self.model.model)?,
            &candidate.server,
            self.raw.clone(),
            &mut run,
            Some(&mut trial),
        );
        // Retain a diagnostic record even on a resource guard, timeout or server failure.
        if let Err(e) = &result {
            run["reason"] = json!(format!("{e:#}"));
        }
        self.runs.push(run);
        result.with_context(|| format!("optimize: {name}"))?;

        let (measured, previous) = self.runs.split_last_mut().context("optimize: brak pomiaru")?;
        let same_calibration = if let Some(first) = previous.first() {
            ensure!(
                measured["model"]["content_sha256"] == first["model"]["content_sha256"]
                    && measured["model"]["resolved_revision"] == first["model"]["resolved_revision"]
                    && measured["workloads"]["mixed"] == first["workloads"]["mixed"],
                "optimize: zmiana modelu lub obciążenia między próbami"
            );
            measured["settings"]["calibration"] == first["settings"]["calibration"]
        } else {
            true
        };
        if let Some(index) = control {
            ensure!(
                measured["execution_plan"] == previous[index]["execution_plan"]
                    && measured["settings"] == previous[index]["settings"],
                "optimize: zmiana planu lub ustawień podczas potwierdzenia"
            );
        }
        let metrics = Metrics::read(
            measured,
            &candidate.server.concurrency,
            self.raw.mixed.len() * repeats,
            self.args.target_p99,
            same_calibration,
        )?;
        measured["summary"] = json!(metrics);
        Ok(metrics)
    }
}

#[derive(Serialize)]
struct Metrics {
    same_calibration: bool,
    verified: bool,
    target_met: bool,
    worst_p99_ms: f64,
    shortest_phase_s: f64,
    meters_started: bool,
    largest_response_batch_bytes: u64,
    throughput_by_level: Vec<f64>,
    wall_s: f64,
    requests_per_second: f64,
    questions_per_second: f64,
    gpu_wh_per_1000_questions: Option<f64>,
}

impl Metrics {
    fn read(run: &Value, levels: &[usize], requests: usize, target_ms: f64, same_calibration: bool) -> Result<Self> {
        let phases = run["phases"].as_array().context("optimize: brak pomiarów HTTP")?;
        ensure!(run["complete"] == true && phases.len() == levels.len(), "optimize: niepełny pomiar");
        let mut worst = 0.0_f64;
        let mut verified = same_calibration;
        let mut shortest = f64::INFINITY;
        let mut throughput_by_level = Vec::with_capacity(levels.len());
        let mut largest_response_batch_bytes = 0;
        let mut wall = 0.0;
        let mut questions = 0_u64;
        let mut energy = Some(0.0);
        for (phase, &clients) in phases.iter().zip(levels) {
            ensure!(
                phase["concurrency"] == clients
                    && phase["complete"] == true
                    && phase["errors"] == 0
                    && phase["completed"] == requests
                    && phase["submitted_requests"] == requests,
                "optimize: niepełne obciążenie lub błąd HTTP przy {clients} klientach"
            );
            verified &= phase["verification"]["accepted"] == true;
            worst = worst.max(phase["successful_latency_ms"]["p99"].as_f64().context("optimize: brak p99")?);
            let seconds = phase["wall_s"].as_f64().context("optimize: brak czasu")?;
            ensure!(seconds > 0.0, "optimize: zerowy czas fazy");
            throughput_by_level.push(requests as f64 / seconds);
            largest_response_batch_bytes = largest_response_batch_bytes
                .max(phase["response_bytes"].as_u64().context("optimize: brak rozmiaru odpowiedzi")?);
            shortest = shortest.min(seconds);
            wall += seconds;
            questions += phase["successful_questions"].as_u64().context("optimize: brak liczby pytań")?;
            energy = energy.zip(phase["gpu_wh"].as_f64()).map(|(a, b)| a + b);
        }
        ensure!(wall > 0.0 && questions > 0, "optimize: puste obciążenie");
        Ok(Self {
            same_calibration,
            verified,
            target_met: verified && worst <= target_ms,
            worst_p99_ms: worst,
            shortest_phase_s: shortest,
            meters_started: phases.iter().all(|p| p["meters_started"] == true),
            largest_response_batch_bytes,
            throughput_by_level,
            wall_s: wall,
            requests_per_second: (requests * levels.len()) as f64 / wall,
            questions_per_second: questions as f64 / wall,
            gpu_wh_per_1000_questions: energy.map(|wh| wh * 1000.0 / questions as f64),
        })
    }

    // Lower is better. Ties keep the earlier configuration (baseline first).
    fn rank(&self, objective: Objective) -> Option<f64> {
        if !self.target_met {
            return None;
        }
        match objective {
            Objective::Latency => Some(self.worst_p99_ms),
            Objective::Throughput => Some(-self.requests_per_second),
            Objective::Energy => self.gpu_wh_per_1000_questions,
        }
    }
}
