//! Compare decision captures locally. Only an explicit candidate URL enables network access.

mod follow;
mod record;
mod replay;
mod report;

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub(crate) use follow::replayable;
use record::{Issue, Reply};
use report::Report;

const MAX_LINE: usize = 32 * 1024 * 1024;

#[derive(clap::Args)]
pub(crate) struct Options {
    /// Log decyzji lub zapisane odpowiedzi wersji bazowej (JSONL)
    #[arg(long, value_name = "FILE", required_unless_present = "pairs", conflicts_with = "pairs")]
    baseline: Option<PathBuf>,

    /// Log decyzji lub zapisane odpowiedzi kandydata (JSONL)
    #[arg(long, value_name = "FILE", required_unless_present_any = ["pairs", "candidate_url"],
        conflicts_with_all = ["pairs", "candidate_url"])]
    candidate: Option<PathBuf>,

    /// Pary odpowiedzi dla wspólnego żądania lub pary rozkładów p_cal (JSONL)
    #[arg(long, value_name = "FILE")]
    pairs: Option<PathBuf>,

    /// Wyślij zapisane żądania tekstowe do /v1/basal (HTTPS lub lokalny HTTP)
    #[arg(long, value_name = "URL", conflicts_with = "pairs")]
    candidate_url: Option<String>,

    /// Zastąp pole model w odtwarzanych żądaniach
    #[arg(long, value_name = "MODEL", requires = "candidate_url")]
    candidate_model: Option<String>,

    /// Nazwa zmiennej środowiska z kluczem API kandydata (domyślnie bez klucza)
    #[arg(long, value_name = "NAME", requires = "candidate_url")]
    key_env: Option<String>,

    /// Limit czasu jednego żądania do kandydata w sekundach
    #[arg(long, requires = "candidate_url", default_value_t = 60, value_parser = clap::value_parser!(u64).range(1..=86400))]
    timeout: u64,

    /// Odtwarzaj tylko nowe próbki z logu przez podaną liczbę sekund
    #[arg(long, requires = "candidate_url", value_parser = clap::value_parser!(u64).range(1..=86400))]
    follow_seconds: Option<u64>,

    /// Minimalna pewność automatycznej decyzji (0–1). Odmowa ma pierwszeństwo
    #[arg(long, default_value_t = 0.90)]
    threshold: f64,

    /// Etykiety JSONL z polami id i gold
    #[arg(long, value_name = "FILE")]
    labels: Option<PathBuf>,

    /// Utwórz nowy raport JSON z identyfikatorami i decyzjami do sprawdzenia
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,
}

type Gold = Map<String, Value>;
type Labels = HashMap<Value, Gold>;

fn jsonl(path: &Path, mut visit: impl FnMut(Value) -> Result<()>) -> Result<()> {
    let file = File::open(path).with_context(|| format!("Nie można otworzyć {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    for number in 1_u64.. {
        line.clear();
        let context = || format!("{} · wiersz {number}", path.display());
        let bytes = reader.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut line).with_context(context)?;
        if bytes == 0 {
            break;
        }
        ensure!(bytes <= MAX_LINE, "{} przekracza 32 MiB", context());
        if line.trim_ascii().is_empty() {
            continue;
        }
        // The validator's error may include a private field name.
        ensure!(
            basal_core::manifest::validate_unique_keys(&line).is_ok(),
            "{} zawiera błędny JSON lub duplikat pola",
            context()
        );
        let row: Value = serde_json::from_slice(&line).with_context(context)?;
        ensure!(row.is_object(), "{} wymaga obiektu JSON", context());
        visit(row).with_context(context)?;
    }
    Ok(())
}

fn id(row: &Value) -> Result<&Value> {
    let own = &row["request"]["id"];
    let key =
        [&row["id"], own, &row["request_id"]].into_iter().find(|v| !v.is_null()).context("Brak id lub request_id")?;
    ensure!(
        key.as_str().is_some_and(|s| !s.is_empty())
            || matches!(key, Value::Number(n) if !n.as_str().contains(['.', 'e', 'E'])),
        "Identyfikator musi być niepustym tekstem albo liczbą całkowitą"
    );
    ensure!(own.is_null() || own == key, "Różne id rekordu i żądania");
    Ok(key)
}

fn gold(row: &Value) -> Result<Option<&Gold>> {
    let Some(value) = row.get("gold") else { return Ok(None) };
    let labels = value.as_object().context("Pole gold musi być mapą nazw pytań na etykiety")?;
    for label in labels.values() {
        ensure!(
            !label.is_object() && label.as_array().is_none_or(|a| a.iter().all(|v| !v.is_array() && !v.is_object())),
            "Etykieta musi być kluczem odpowiedzi albo listą kluczy"
        );
    }
    Ok(Some(labels))
}

fn merge_labels(labels: &mut Gold, source: Option<&Gold>) -> Result<()> {
    if let Some(source) = source {
        for (name, value) in source {
            ensure!(labels.get(name).is_none_or(|old| old == value), "Sprzeczne etykiety tego samego pytania");
            labels.insert(name.clone(), value.clone());
        }
    }
    Ok(())
}

/// Keep only the ordered fingerprint, never the state, while waiting for the other file.
/// A logged v2 key includes model, so a change of alias requires both request bodies.
struct Capture {
    digest: Option<[u8; 32]>,
    logged_key: Option<String>,
    reply: Reply,
    gold: Gold,
}

impl Capture {
    fn parse(row: &Value, threshold: f64) -> Result<Self> {
        let request = &row["request"];
        let digest = if request.is_null() {
            None
        } else {
            let fields = request.as_object().context("Pole request musi być obiektem")?;
            ensure!(valid_request(request), "Żądanie wymaga state i niepustej mapy questions");
            let mut hash = Sha256::new();
            for (name, value) in fields {
                if !matches!(name.as_str(), "id" | "group" | "model") {
                    serde_json::to_writer(&mut hash, &(name, value))?;
                }
            }
            Some(hash.finalize().into())
        };
        let logged_key = row["request_key"]
            .as_str()
            .and_then(|s| s.strip_prefix("v2:"))
            .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_owned);
        Ok(Self {
            digest,
            logged_key,
            reply: record::response(row, request, threshold),
            gold: gold(row)?.cloned().unwrap_or_default(),
        })
    }

    fn same_request(&self, other: &Self) -> Option<bool> {
        match (self.digest, other.digest) {
            (Some(a), Some(b)) => Some(a == b),
            _ => Some(self.logged_key.as_ref()? == other.logged_key.as_ref()?),
        }
    }
}

fn valid_request(request: &Value) -> bool {
    request.get("state").is_some() && request["questions"].as_object().is_some_and(|m| !m.is_empty())
}

fn offline(a: &Path, b: &Path, report: &mut Report, labels: &mut Labels) -> Result<()> {
    let mut baseline = HashMap::new();
    jsonl(a, |row| {
        let id = id(&row)?;
        if !row["rank"].is_null() {
            report.exclude(id, "rank_subrequest", None, None);
            return Ok(());
        }
        ensure!(
            baseline.insert(id.clone(), Capture::parse(&row, report.threshold)?).is_none(),
            "Powtórzone id w bazie"
        );
        Ok(())
    })?;
    let mut seen = HashSet::new();
    jsonl(b, |row| {
        let id = id(&row)?;
        if !row["rank"].is_null() {
            report.exclude(id, "rank_subrequest", None, None);
            return Ok(());
        }
        ensure!(seen.insert(id.clone()), "Powtórzone id kandydata");
        let right = Capture::parse(&row, report.threshold)?;
        let Some(mut left) = baseline.remove(id) else {
            report.exclude(id, "missing_baseline", None, Some(&right.reply));
            return Ok(());
        };
        match left.same_request(&right) {
            Some(true) => {
                merge_labels(&mut left.gold, Some(&right.gold))?;
                merge_labels(&mut left.gold, labels.remove(id).as_ref())?;
                report.compare(id, left.reply, right.reply, &left.gold);
            }
            Some(false) => report.exclude(id, "request_mismatch", Some(&left.reply), Some(&right.reply)),
            None => report.exclude(id, "unverified_request", Some(&left.reply), Some(&right.reply)),
        }
        Ok(())
    })?;
    let mut unmatched: Vec<_> = baseline.into_iter().collect();
    unmatched.sort_by_cached_key(|(id, _)| id.to_string());
    for (id, left) in unmatched {
        report.exclude(&id, "missing_candidate", Some(&left.reply), None);
    }
    Ok(())
}

fn pairs(path: &Path, report: &mut Report, labels: &mut Labels) -> Result<()> {
    let mut seen = HashSet::new();
    jsonl(path, |row| {
        let (id, left, right) =
            if row.get("reference").is_some() || (row.get("index").is_some() && row["request"].is_null()) {
                let index = &row["index"];
                ensure!(index.is_u64(), "Odczyt p_cal wymaga nieujemnego index");
                let a = record::readout(&row["reference"], report.threshold);
                let b = record::readout(&row["candidate"], report.threshold);
                if a.is_ok() && b.is_ok() {
                    ensure!(
                        row["reference"]["p_cal"].as_array().map(Vec::len)
                            == row["candidate"]["p_cal"].as_array().map(Vec::len),
                        "Różne liczby opcji w p_cal"
                    );
                }
                (index, a, b)
            } else {
                let request = &row["request"];
                ensure!(valid_request(request), "Para wymaga wspólnego request ze state i questions");
                let id = id(&row)?;
                let side = |v: &Value| -> Result<Reply> {
                    ensure!(
                        v.get("request").is_none() && v.get("id").is_none_or(|inner| inner == id),
                        "W parze obie odpowiedzi muszą mieć wspólne request i id"
                    );
                    Ok(record::response(v, request, report.threshold))
                };
                (id, side(&row["baseline"])?, side(&row["candidate"])?)
            };
        ensure!(seen.insert(id.clone()), "Powtórzone id pary");
        if let Some(issue) = record::failure(&row) {
            report.exclude(id, "pair_error", Some(&Err(issue)), Some(&Err(issue)));
            return Ok(());
        }
        let mut known = labels.remove(id).unwrap_or_default();
        merge_labels(&mut known, gold(&row)?)?;
        report.compare(id, left, right, &known);
        Ok(())
    })
}

fn replay(options: &Options, path: &Path, url: &str, report: &mut Report, labels: &mut Labels) -> Result<()> {
    let client = replay::Candidate::new(url, options)?;
    let samples = options.follow_seconds.map(|seconds| follow::Samples::open(path, seconds)).transpose()?;
    let deadline = samples.as_ref().map(follow::Samples::deadline);
    let mut seen = HashSet::new();
    let mut visit = |mut row: Value| -> Result<()> {
        let id = id(&row)?.clone();
        if !row["rank"].is_null() {
            report.exclude(&id, "rank_subrequest", None, None);
            return Ok(());
        }
        // Live samples are complete, independent events. A client may reuse a business ID.
        if deadline.is_none() && !seen.insert(id.clone()) {
            report.exclude(&id, "duplicate_id", None, None);
            return Ok(());
        }
        let mut known = labels.remove(&id).unwrap_or_default();
        merge_labels(&mut known, gold(&row)?)?;
        let left = record::response(&row, &row["request"], report.threshold);
        let right = client.replay(&mut row, options, deadline);
        if matches!(right, Err(Issue::NotReplayable)) {
            report.exclude(&id, "not_replayable", Some(&left), None);
        } else {
            report.compare(&id, left, right, &known);
        }
        Ok(())
    };
    if let Some(samples) = samples {
        for row in samples {
            visit(row?)?;
        }
        Ok(())
    } else {
        jsonl(path, visit)
    }
}

fn save(path: &Path, report: &Report) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path).context("Nie można utworzyć nowego pliku --out")?;
    let mut out = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut out, report)?;
    writeln!(out)?;
    out.flush().context("Nie można zapisać raportu")
}

pub(crate) fn run(options: &Options) -> Result<()> {
    ensure!((0.0..=1.0).contains(&options.threshold), "--threshold wymaga liczby z zakresu 0–1");
    if let Some(path) = &options.out {
        ensure!(!path.try_exists()?, "Plik --out już istnieje. Wybierz nową nazwę");
    }
    let mut labels = Labels::new();
    if let Some(path) = &options.labels {
        jsonl(path, |row| {
            let gold = gold(&row)?.context("Brak pola gold")?;
            ensure!(labels.insert(id(&row)?.clone(), gold.clone()).is_none(), "Powtórzone id etykiet");
            Ok(())
        })?;
    }
    let mut report = Report::new(options.threshold, options.out.is_some());
    if let Some(path) = &options.pairs {
        pairs(path, &mut report, &mut labels)?;
    } else {
        let path = options.baseline.as_deref().context("Brak --baseline")?;
        if let Some(url) = &options.candidate_url {
            replay(options, path, url, &mut report, &mut labels)?;
        } else {
            offline(path, options.candidate.as_deref().context("Brak --candidate")?, &mut report, &mut labels)?;
        }
    }
    report.finish(labels.len());
    if let Some(path) = &options.out {
        save(path, &report)?;
    }
    report.print()?;
    ensure!(report.compared != 0, "Brak porównywalnych decyzji. Sprawdź id, treść żądań i dostępność odpowiedzi");
    Ok(())
}
