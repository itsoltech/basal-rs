//! Discover one dense checkpoint or the files named by a bounded Hugging Face safetensors index.
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Checkpoint files in deterministic filename order. Index entries must be plain safetensors filenames.
/// HF snapshot symlinks remain usable; an index cannot introduce a path outside the supplied directory.
pub fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(shards(dir)?.into_iter().map(|(path, _)| path).collect())
}

/// Files in the same order as [`files`], with the tensor names assigned by `weight_map`.
/// Only a standalone `model.safetensors` has an empty list of indexed names.
pub fn shards(dir: &Path) -> Result<Vec<(PathBuf, Vec<String>)>> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![(single, Vec::new())]);
    }
    let index = dir.join("model.safetensors.index.json");
    let file = std::fs::File::open(&index).with_context(|| format!("opening {}", index.display()))?;
    ensure!(file.metadata()?.len() <= 16 * 1024 * 1024, "checkpoint index exceeds 16 MiB");
    let mut value: Value = serde_json::from_reader(file).context("checkpoint index JSON")?;
    let weights = value
        .get_mut("weight_map")
        .and_then(Value::as_object_mut)
        .filter(|m| !m.is_empty())
        .context("checkpoint index needs a nonempty weight_map")?;
    let mut names = BTreeMap::<_, Vec<_>>::new();
    for (key, value) in std::mem::take(weights) {
        let Value::String(name) = value else { bail!("checkpoint shard name must be a string") };
        ensure!(
            name.ends_with(".safetensors")
                && !name.starts_with('.')
                && name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.')),
            "checkpoint shard must be a plain safetensors filename"
        );
        names.entry(name).or_default().push(key);
        ensure!(names.len() <= 64, "at most 64 checkpoint shards");
    }
    names
        .into_iter()
        .map(|(name, keys)| {
            let path = dir.join(name);
            ensure!(path.is_file(), "checkpoint shard {} missing", path.display());
            Ok((path, keys))
        })
        .collect()
}

/// Actual bytes on disk, including every shard's header; suitable for memory/download diagnostics.
pub fn bytes(dir: &Path) -> Result<u64> {
    files(dir)?
        .iter()
        .try_fold(0u64, |sum, p| sum.checked_add(p.metadata()?.len()).context("checkpoint byte count overflow"))
}
