//! Read a single labelled JSONL stream. Retain numeric observations and group indices only.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};

use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{Model, Options, MAX_LEVELS};

#[derive(Default, Clone, Copy)]
pub(super) struct Score {
    pub confidence: f64,
    pub wrong: bool,
    pub ms: f64,
    pub cost_ms: f64,
}

pub(super) struct Row {
    pub group: usize,
    pub scores: [Score; MAX_LEVELS],
}

#[derive(Default)]
pub(super) struct Sample {
    pub groups: usize,
    pub rows: Vec<Row>,
}

pub(super) struct Data {
    pub fit: Sample,
    pub holdout: Sample,
    pub gpu: bool,
    pub sha256: String,
}

fn key<'a>(object: &'a Value, field: &str) -> Result<&'a str> {
    object[field].as_str().filter(|s| !s.trim().is_empty()).with_context(|| format!("{field} wymaga niepustego napisu"))
}

fn number(object: &Value, field: &str) -> Result<f64> {
    object[field]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0.0)
        .with_context(|| format!("{field} wymaga skończonej liczby dodatniej"))
}

fn score(value: &Value, gold: &str, gpu: &mut Option<bool>) -> Result<Score> {
    let fields = value.as_object().context("oczekiwano obiektu z odczytem modelu")?;
    let has_gpu = fields.contains_key("gpu_ms");
    ensure!(*gpu.get_or_insert(has_gpu) == has_gpu, "gpu_ms musi wystąpić we wszystkich odczytach albo w żadnym");
    ensure!(fields.len() == 3 + usize::from(has_gpu), "oczekiwano tylko choice, confidence, ms i opcjonalnie gpu_ms");
    let wrong = key(value, "choice")? != gold;
    let confidence = number(value, "confidence")?;
    ensure!(confidence <= 1.0, "confidence przekracza 1");
    let ms = number(value, "ms")?;
    let cost_ms = if has_gpu { number(value, "gpu_ms")? } else { ms };
    Ok(Score { confidence, wrong, ms, cost_ms })
}

#[derive(Default)]
struct Reader {
    fit: Sample,
    holdout: Sample,
    ids: HashSet<String>,
    groups: HashMap<String, (bool, usize)>,
    gpu: Option<bool>,
}

impl Reader {
    fn push(&mut self, line: &[u8], models: &[Model]) -> Result<()> {
        // Duplicate-key errors from the validator include the original field name.
        ensure!(basal_core::manifest::validate_unique_keys(line).is_ok(), "błędny JSON lub duplikat pola");
        let value: Value = serde_json::from_slice(line)?;
        let fields = value.as_object().context("oczekiwano obiektu JSON")?;
        ensure!(fields.len() == 4 + models.len(), "oczekiwano tylko id, group, split, gold oraz pól z --model");
        let id = key(&value, "id")?;
        ensure!(self.ids.insert(id.to_owned()), "powtórzone id");
        let group = key(&value, "group")?;
        let gold = key(&value, "gold")?;
        let (is_fit, sample) = match key(&value, "split")? {
            "fit" => (true, &mut self.fit),
            "holdout" => (false, &mut self.holdout),
            _ => anyhow::bail!("split musi być równy fit lub holdout"),
        };
        let (first_split, group) = *self.groups.entry(group.to_owned()).or_insert_with(|| {
            sample.groups += 1;
            (is_fit, sample.groups - 1)
        });
        ensure!(first_split == is_fit, "wyciek grupy między fit i holdout");
        let mut scores = [Score::default(); MAX_LEVELS];
        for (slot, model) in scores.iter_mut().zip(models) {
            *slot =
                score(&value[&model.field], gold, &mut self.gpu).with_context(|| format!("odczyt {}", model.field))?;
        }
        sample.rows.push(Row { group, scores });
        Ok(())
    }
}

pub(super) fn read(options: &Options) -> Result<Data> {
    const LINE_LIMIT: u64 = 2 * 1024 * 1024;
    let mut input = BufReader::new(File::open(&options.scores)?);
    let mut reader = Reader::default();
    let mut digest = Sha256::new();
    let mut line = Vec::new();
    for n in 1_u64.. {
        line.clear();
        let size = input.by_ref().take(LINE_LIMIT + 1).read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        ensure!(size as u64 <= LINE_LIMIT, "wiersz {n} przekracza 2 MiB");
        digest.update(&line);
        reader.push(&line, &options.models).with_context(|| format!("wiersz {n}"))?;
    }
    ensure!(!reader.fit.rows.is_empty() && !reader.holdout.rows.is_empty(), "wymagane są niepuste fit i holdout");
    Ok(Data {
        fit: reader.fit,
        holdout: reader.holdout,
        gpu: reader.gpu.context("brak odczytów modeli")?,
        sha256: format!("{:x}", digest.finalize()),
    })
}
