//! Offline threshold selection for the native review policy. Never loads or activates a server.

mod input;
mod search;

use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::Args;
use serde::Serialize;
use serde_json::json;

use search::Candidate;

const MAX_LEVELS: usize = 4;
const LIMITATIONS: &str = "Symulacja offline. Maksymalny czas obejmuje wyłącznie sumę ms wywołanych modeli. \
    Pomija kolejki, narzut serwera i czas recenzenta. Wynik nie gwarantuje jakości ani opóźnień na nowym ruchu.";

#[derive(Args)]
pub(crate) struct Options {
    /// Oznaczone pytania z podziałem fit/holdout w pliku JSONL
    #[arg(long, value_name = "FILE")]
    scores: PathBuf,
    /// Powtórz dla 2–4 poziomów w kolejności wykonania, np. mini=basal-2.0-mini
    #[arg(long = "model", required = true, value_name = "FIELD=NAME", value_parser = model)]
    models: Vec<Model>,
    #[command(flatten)]
    objective: Objective,
    /// Nazwa kaskady w proponowanej sekcji routing
    #[arg(long, default_value = "cascade-optimized")]
    alias: String,
    /// Zapisz raport JSON do nowego pliku
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Zapisz nowy fragment YAML tylko po spełnieniu limitów na fit i holdout
    #[arg(long, value_name = "FILE")]
    routing_out: Option<PathBuf>,
    /// Wypisz raport JSON zamiast podsumowania tekstowego
    #[arg(long)]
    json: bool,
}

#[derive(Args, Serialize)]
struct Objective {
    /// Maksymalny udział błędów wśród automatycznych decyzji (0–1)
    #[arg(long)]
    max_error: f64,
    /// Prognozowana dodatnia liczba pytań na dobę
    #[arg(long)]
    daily_volume: u64,
    /// Dzienny limit pytań do ręcznej oceny
    #[arg(long)]
    max_manual_reviews_daily: u64,
    /// Limit sumy czasów modeli dla każdego pytania w ms (1–600000)
    #[arg(long)]
    max_latency_ms: u64,
    /// Kara za jedną ręczną ocenę w jednostkach kosztu modeli (ms)
    #[arg(long, default_value_t = 0.0)]
    review_ms: f64,
}

#[derive(Clone, Serialize)]
struct Model {
    field: String,
    name: String,
}

fn model(value: &str) -> Result<Model, String> {
    let (field, name) = value.split_once('=').ok_or("podaj pole JSON i nazwę z basal.json jako FIELD=NAME")?;
    for part in [field, name] {
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c)) {
            return Err("pole i nazwa muszą składać się z liter ASCII, cyfr, kropek, myślników lub podkreśleń".into());
        }
    }
    if matches!(field, "id" | "group" | "split" | "gold") {
        return Err("pole zastrzeżone dla metadanych pytania".into());
    }
    if let Some(entry) = crate::models::find(name) {
        if entry.name() != name {
            return Err(format!("podaj dokładną nazwę z basal.json, np. {}", entry.name()));
        }
    }
    Ok(Model { field: field.to_owned(), name: name.to_owned() })
}

impl Options {
    fn validate(&self) -> Result<()> {
        let o = &self.objective;
        ensure!((0.0..=1.0).contains(&o.max_error), "--max-error musi być w zakresie 0–1");
        ensure!(o.daily_volume > 0, "--daily-volume musi być dodatnie");
        ensure!(o.max_manual_reviews_daily <= o.daily_volume, "--max-manual-reviews-daily przekracza --daily-volume");
        ensure!((1..=600_000).contains(&o.max_latency_ms), "--max-latency-ms musi być w zakresie 1–600000");
        ensure!(o.review_ms.is_finite() && o.review_ms >= 0.0, "--review-ms wymaga skończonej liczby nieujemnej");
        ensure!((2..=MAX_LEVELS).contains(&self.models.len()), "podaj od 2 do 4 opcji --model");
        let alias = regex::Regex::new(r"^cascade-[a-z0-9][a-z0-9_-]{0,54}$")?;
        ensure!(
            alias.is_match(&self.alias) && crate::models::find(&self.alias).is_none(),
            "nieprawidłowy lub zastrzeżony --alias, wymagany wzorzec {alias}"
        );
        for (i, model) in self.models.iter().enumerate() {
            ensure!(model.name != self.alias, "nazwa modelu jest identyczna z --alias");
            ensure!(
                !self.models[..i].iter().any(|m| m.field == model.field || m.name == model.name),
                "powtórzone pole lub nazwa modelu"
            );
        }
        ensure!(self.out.is_none() || self.out != self.routing_out, "--out i --routing-out wymagają osobnych plików");
        Ok(())
    }

    fn routing(&self, candidate: &Candidate) -> Result<String> {
        let alias = &self.alias;
        let deadline = self.objective.max_latency_ms;
        let mut yaml = format!(
            "routing:
  max_inflight: 1
  shutdown_grace_ms: 30000
  cascades:
    {alias}:
      policy: review
      deadline_ms: {deadline}
      levels:
"
        );
        for (i, (model, threshold)) in self.models.iter().zip(&candidate.thresholds).enumerate() {
            let field = if i + 1 == self.models.len() { "review_below" } else { "escalate_below" };
            yaml.push_str(&format!(
                "        - model: \"{}\"\n          timeout_ms: {deadline}\n          {field}: {threshold:?}\n",
                model.name
            ));
        }
        // Verify exact binary64 thresholds after parsing, including decisions on the boundary.
        let config: crate::config::ServeConfig = serde_saphyr::from_str(&yaml)?;
        let routing = config.routing.context("brak routing w wygenerowanym YAML")?;
        let cascade = routing.cascades.get(alias).context("brak kaskady w wygenerowanym YAML")?;
        let parsed = cascade.levels.iter().map(|l| l.escalate_below.or(l.review_below));
        ensure!(
            parsed.eq(candidate.thresholds.iter().copied().map(Some)),
            "nie udało się zachować dokładnych progów w YAML"
        );
        Ok(yaml)
    }
}

fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    File::create_new(path)
        .and_then(|mut file| file.write_all(bytes))
        .with_context(|| format!("zapis nowego pliku {}", crate::term::P(path)))
}

fn summary(out: &mut impl Write, name: &str, c: &Candidate) -> io::Result<()> {
    let errors = c.error_rate.map_or_else(
        || "brak automatyzacji".to_owned(),
        |r| format!("błędy {}/{} ({:.3}%)", c.errors, c.automated, 100.0 * r),
    );
    let status = if c.violations.is_empty() { "OK".to_owned() } else { c.violations.join(", ") };
    writeln!(
        out,
        "{name}  progi {:?}  [{status}]\n  {errors}  ręcznie/dobę {}  maks. {:.3} ms  koszt {:.3} ms/pytanie",
        c.thresholds, c.manual_reviews_daily, c.peak_latency_ms, c.mean_cost_ms
    )
}

pub(crate) fn run(options: &Options) -> Result<()> {
    options.validate()?;
    let data = input::read(options).with_context(|| format!("odczyt {}", crate::term::P(&options.scores)))?;
    let grid = search::grid(&data.fit, options.models.len());
    let candidates = search::evaluate(&data.fit, &grid, &options.objective, data.gpu)?;
    let eligible = candidates.iter().filter(|c| c.violations.is_empty());
    let fit = eligible.clone().min_by(|a, b| a.by_cost(b));
    // A single, frozen policy is evaluated on holdout. No fallback to a runner-up.
    let holdout = if let Some(winner) = fit {
        let frozen: Vec<_> = winner.thresholds.iter().map(|&t| vec![t]).collect();
        search::evaluate(&data.holdout, &frozen, &options.objective, data.gpu)?.pop()
    } else {
        None
    };
    let (status, message, yaml) = match &holdout {
        None => ("fit_infeasible", "Żadna kombinacja w siatce nie spełnia limitów na fit.", None),
        Some(c) if c.violations.is_empty() => {
            ("validated", "Limity spełnione na obu próbach.", Some(options.routing(c)?))
        }
        Some(_) => ("holdout_failed", "Wybrane progi nie spełniają limitów na holdout.", None),
    };
    let tradeoffs = if yaml.is_none() { search::tradeoffs(&candidates) } else { Vec::new() };
    let basis = if data.gpu { "gpu_ms" } else { "ms" };
    let mut bytes = Vec::new();
    if options.out.is_some() || options.json {
        let report = json!({
            "version": crate::version(), "scores_sha256": data.sha256,
            "status": status, "certified": false, "limitations": LIMITATIONS,
            "alias": options.alias, "models": options.models, "objective": options.objective,
            "cost_basis": basis, "latency": "max_sum_reached_ms",
            "search": { "grid": grid, "evaluated": candidates.len(), "eligible": eligible.count() },
            "fit": { "rows": data.fit.rows.len(), "groups": data.fit.groups, "result": fit,
                "groups_with_errors": fit.map(|c| c.groups_with_errors(&data.fit)) },
            "holdout": { "rows": data.holdout.rows.len(), "groups": data.holdout.groups, "result": holdout,
                "groups_with_errors": holdout.as_ref().map(|c| c.groups_with_errors(&data.holdout)) },
            "tradeoffs": tradeoffs, "routing_yaml": yaml,
        });
        serde_json::to_writer_pretty(&mut bytes, &report)?;
        bytes.push(b'\n');
        if let Some(path) = &options.out {
            save(path, &bytes)?;
        }
    }
    if let (Some(path), Some(yaml)) = (&options.routing_out, &yaml) {
        save(path, yaml.as_bytes())?;
    }
    let mut stdout = io::stdout().lock();
    if options.json {
        stdout.write_all(&bytes)?;
    } else {
        let o = &options.objective;
        let models = options.models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(" → ");
        writeln!(stdout, "{message} [{status}]\n{models} → człowiek")?;
        writeln!(
            stdout,
            "Limity na {} pytań/dobę  błędy do {}%  ręcznie do {}  czas poniżej {} ms",
            o.daily_volume,
            100.0 * o.max_error,
            o.max_manual_reviews_daily,
            o.max_latency_ms
        )?;
        writeln!(stdout, "Koszt według {basis} z karą {} ms za ręczną ocenę. {LIMITATIONS}", o.review_ms)?;
        if let Some(c) = fit {
            summary(&mut stdout, "fit", c)?;
        }
        if let Some(c) = &holdout {
            summary(&mut stdout, "holdout", c)?;
        }
        if let Some(yaml) = &yaml {
            writeln!(stdout, "\n{yaml}")?;
        } else {
            writeln!(stdout, "Brak propozycji YAML. Kompromisy wyłącznie na fit, bez ponownego strojenia na holdout")?;
            for alternative in tradeoffs {
                summary(&mut stdout, alternative.goal, alternative.fit)?;
            }
        }
    }
    ensure!(options.routing_out.is_none() || yaml.is_some(), "{status} — nie zapisano YAML");
    Ok(())
}
