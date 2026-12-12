//! Calibration file selection and explicit-file identity checks, independent of the serving backend.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::manifest::{read_json, ModelLoadOptions};
use crate::prompt::{OptionOrders, PromptLayout};

#[derive(Clone, Copy, Debug, Default)]
pub enum CalibrationSource<'a> {
    #[default]
    Automatic,
    File(&'a Path),
    Off,
}

/// Identity of the actual served model, supplied by the application rather than guessed from basal.json.
#[derive(Clone, Copy, Debug)]
pub struct ServedIdentity<'a> {
    pub model: &'a str,
    pub revision: Option<&'a str>,
}

#[derive(Clone, Debug)]
pub struct CalibrationProvenance {
    pub path: Option<PathBuf>,
    /// SHA-256 of the exact file bytes; absent for off or a missing automatic file.
    pub content_sha256: Option<String>,
    pub explicit: bool,
    pub off: bool,
    pub strict: bool,
    pub identity_warning: Option<String>,
    fitted_model: Option<String>,
    fitted_revision: Option<String>,
    content_verified: bool,
}

#[derive(Debug, thiserror::Error)]
#[error("explicit calibration identity mismatch: {0} (--strict-calibration)")]
pub struct CalibrationIdentityError(pub String);

impl CalibrationProvenance {
    /// Only explicit files require identity checks. A warning preserves temperatures and certificates;
    /// strict mode refuses the file. Call again with the configured identity if it was not known at load time.
    pub fn check_identity(&self, served: ServedIdentity<'_>) -> Result<Option<String>, CalibrationIdentityError> {
        // A local copy can have a different directory name. Two known HF revisions still need comparison.
        let both_revisions = self.fitted_revision.as_deref().is_some_and(|s| !s.is_empty())
            && served.revision.is_some_and(|s| !s.is_empty());
        if !self.explicit || self.off || (self.content_verified && !both_revisions) {
            return Ok(None);
        }
        let warning =
            calibration_identity_mismatch(self.fitted_model.as_deref(), self.fitted_revision.as_deref(), served);
        if self.strict {
            if let Some(why) = &warning {
                return Err(CalibrationIdentityError(why.clone()));
            }
        }
        Ok(warning)
    }
}

/// Upstream identity matching: compare the last path/repository component without case or trailing slashes;
/// compare revisions only when both are known. No filesystem or model-directory inference is performed.
pub fn calibration_identity_mismatch(
    fitted_model: Option<&str>,
    fitted_revision: Option<&str>,
    served: ServedIdentity<'_>,
) -> Option<String> {
    let fitted = fitted_model.filter(|s| !s.is_empty())?;
    let key = |s: &str| s.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_lowercase();
    if key(fitted) != key(served.model) {
        return Some(format!("it was fitted on {fitted}, the served model is {}", served.model));
    }
    if let (Some(fitted), Some(actual)) = (fitted_revision.filter(|s| !s.is_empty()), served.revision) {
        if !actual.is_empty() && fitted != actual {
            return Some(format!(
                "it was fitted on revision {} of {}, the served revision is {}",
                fitted.chars().take(12).collect::<String>(),
                served.model,
                actual.chars().take(12).collect::<String>()
            ));
        }
    }
    None
}

fn read(path: &Path) -> Result<(Value, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let data: Value = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    ensure!(data.is_object(), "{}: calibration must be an object", path.display());
    Ok((data, format!("{:x}", Sha256::digest(&bytes))))
}

fn fitted_layout(data: &Value) -> Result<&str> {
    let set = |v: &&Value| !v.is_null() && v.as_str() != Some("");
    data.pointer("/fitted_on/layout")
        .filter(set)
        .or_else(|| data.get("layout").filter(set))
        .map_or(Ok("canonical"), |v| v.as_str().context("calibration layout must be a string"))
}

/// Why `data` read from `path` does not hold for the served `layout`; `None` for an empty file or a matching layout.
fn layout_mismatch(data: &Value, path: &Path, layout: PromptLayout) -> Result<Option<String>> {
    if data.as_object().is_none_or(serde_json::Map::is_empty) {
        return Ok(None);
    }
    let fitted = fitted_layout(data)?;
    Ok((fitted != layout.as_str()).then(|| {
        // The file name only (as upstream): the message may reach API metadata, a full local path must not.
        let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
        format!("{name} was fitted on the {fitted} layout, served with --layout {layout}")
    }))
}

fn fitted_orders(data: &Value) -> Result<Option<OptionOrders>> {
    let set = |v: &&Value| !v.is_null();
    data.pointer("/fitted_on/orders")
        .filter(set)
        .or_else(|| data.get("orders").filter(set))
        .map(|v| OptionOrders::parse(&v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_string())))
        .transpose()
}

/// Prefer the requested layout, then canonical. Return whether LlamaGraph fell back to another engine.
fn automatic_file(dir: &Path, layout: PromptLayout, engine: Option<&str>) -> Result<(PathBuf, bool)> {
    let variants: &[&str] = match engine {
        Some("llamagraph") => &[".llamagraph", ""],
        Some("fp8") => &[".fp8", ""],
        _ => &[""],
    };
    let requested = (layout != PromptLayout::Canonical).then(|| format!(".{layout}"));
    for suffix in requested.as_deref().into_iter().chain([""]) {
        for (index, variant) in variants.iter().enumerate() {
            let path = dir.join(format!("CALIBRATION{variant}{suffix}.json"));
            if path.try_exists()? {
                let fallback = index != 0 && engine == Some("llamagraph");
                return Ok((path, fallback));
            }
        }
    }
    Ok((dir.join("CALIBRATION.json"), false))
}

/// Upstream 3.0.5 server.model_content_id for the flat native checkpoints.
/// Bind thresholds to the actual bytes, including tokenizer, configuration and sidecars.
/// A nested model layout is outside this contract and cannot validate a certificate.
fn model_content_id(dir: &Path) -> Result<Option<String>> {
    use std::io::Read;
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().into_string().map_err(|_| anyhow::anyhow!("non-UTF8 model filename"))?;
        if name.starts_with('.')
            || name.starts_with("SHA256SUMS")
            || name.starts_with("LICENSE")
            || (name.starts_with("CALIBRATION") && name.ends_with(".json"))
            || [".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"].iter().any(|ext| name.ends_with(ext))
            || name == "prepared"
        {
            continue;
        }
        if !entry.path().is_file() {
            return Ok(None);
        }
        files.push(name);
    }
    files.sort_unstable();
    let mut buffer = vec![0; 4 << 20];
    let mut digest = Sha256::new();
    for name in files {
        let path = dir.join(&name);
        let mut file = std::fs::File::open(&path).with_context(|| format!("opening model file {name}"))?;
        let before = file.metadata()?;
        let mut hash = Sha256::new();
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        let after = path.metadata()?;
        ensure!(
            before.len() == after.len() && before.modified()? == after.modified()?,
            "model changed while checking calibration"
        );
        digest.update(format!("{name}\t{}\t{:x}\n", before.len(), hash.finalize()));
    }
    Ok(Some(format!("{:x}", digest.finalize())[..16].to_owned()))
}

/// Published calibration defaults for two-way checkpoints. Runtime precision is selected by the backend.
pub(crate) struct TwoWayProfile<'a> {
    model: &'a str,
    engine: &'static str,
    gauge: Option<Value>,
}

impl<'a> TwoWayProfile<'a> {
    pub(crate) fn load(dir: &Path, model: &'a str, cfg: &Value) -> Result<Self> {
        // Cortex Edge and Compact both carry U1 metadata. Only Edge defaults to the FP8 file.
        let path = dir.join("u1a16_gauge_meta.json");
        let gauge = path.try_exists()?.then(|| read_json(&path)).transpose()?;
        let engine = if cfg["model_type"] == "llama" {
            "llamagraph"
        } else if gauge.as_ref().is_some_and(|g| g["physical_compact"] != true) {
            "fp8"
        } else {
            "bf16"
        };
        Ok(Self { model, engine, gauge })
    }

    /// The VarLoop options recorded by the released Edge and Compact checkpoints.
    fn varloop_options(&self) -> Value {
        let Some(gauge) = &self.gauge else {
            return Value::Null;
        };
        let workset = gauge["workset"] == true;
        let mut options = serde_json::json!({
            "workset": workset,
            "postcoda_clean_cd": gauge["postcoda_clean_cd"].as_f64().unwrap_or(0.0),
            "p1_conf_guard": gauge["p1_conf_guard"].as_f64().unwrap_or(0.0),
            "u1_a16_layers": gauge["spec"],
            "u1_a16_embed": gauge["u1_embed"] == true,
            "fp8_experts": gauge["fp8_experts"] == true,
            "fast_kernels": gauge["fast_kernels"] == true,
            "skip_pad": false,
        });
        if workset {
            options["workset_v2"] = true.into();
            options["workset_suffix"] = 192.into();
            options["workset_topk"] = 128.into();
            options["workset_coda"] = false.into();
        }
        options
    }

    /// A copied calibration can have the right file name but belong to another checkpoint or operating point.
    /// Keep warnings suitable for public metadata (no fitted paths or user-provided identifiers).
    fn mismatch(
        &self,
        data: &Value,
        dir: &Path,
        strict: bool,
        bindings: [Option<&Value>; 2],
    ) -> Result<Option<String>> {
        if data.as_object().is_none_or(serde_json::Map::is_empty) {
            return Ok(None);
        }
        let fitted = &data["fitted_on"];
        if let Some(recorded) = data.get("engine").and_then(Value::as_str) {
            let family = match recorded {
                "eager" | "fast" | "fast-nocompile" => "bf16",
                other => other,
            };
            if !matches!(family, "" | "unknown") && family != self.engine {
                return Ok(Some("calibration was fitted on another engine or precision".into()));
            }
        }
        // The released Edge temperatures are fitted on FP8 projections. Dense
        // projections and dequantized U1 weights do not reproduce its thresholds.
        if self.engine == "fp8" {
            return Ok(Some("Edge calibration assumes FP8 arithmetic".into()));
        }
        if bindings.iter().any(Option::is_some) {
            let content = model_content_id(dir)?;
            if content.is_none() || bindings.into_iter().flatten().any(|id| id.as_str() != content.as_deref()) {
                return Ok(Some("checkpoint content differs from calibration".into()));
            }
        } else {
            let checkpoint = ServedIdentity { model: self.model, revision: None };
            if calibration_identity_mismatch(fitted["model"].as_str(), None, checkpoint).is_some() {
                return Ok(Some("calibration was fitted on another model".into()));
            }
            if ["thresholds", "task_thresholds", "multi"]
                .iter()
                .any(|key| data[*key].as_object().is_some_and(|m| !m.is_empty()))
            {
                return Ok(Some("calibration has no verified checkpoint content binding".into()));
            }
        }
        let varloop = dir.join("varloop.json");
        if !varloop.try_exists()? {
            return Ok((!fitted["varloop_passes"].is_null()).then(|| "calibration requires a VarLoop model".into()));
        }
        if !["varloop_passes", "varloop_exit_tau", "varloop_contrast_omega", "varloop_options"]
            .iter()
            .any(|k| fitted.get(k).is_some())
        {
            return Ok(strict.then(|| "calibration records no VarLoop operating point".into()));
        }
        let config = read_json(&varloop)?;
        let omega = &fitted["varloop_contrast_omega"];
        let mismatch = fitted["varloop_passes"].as_u64() != config["default_passes"].as_u64()
            || fitted["varloop_exit_tau"].as_f64() != config["default_exit_tau"].as_f64()
            || !(omega.is_null() || omega.as_f64() == Some(0.0))
            || fitted.get("varloop_options").is_some_and(|opts| *opts != self.varloop_options());
        Ok(mismatch.then(|| "calibration was fitted at another VarLoop operating point".into()))
    }
}

pub(crate) fn load(
    dir: &Path,
    options: ModelLoadOptions<'_>,
    layout: PromptLayout,
    orders: OptionOrders,
    profile: Option<&TwoWayProfile<'_>>,
) -> Result<(Value, CalibrationProvenance, Option<String>)> {
    let explicit = matches!(options.calibration, CalibrationSource::File(_));
    let off = matches!(options.calibration, CalibrationSource::Off);
    let (mut path, graph_fallback) = match options.calibration {
        CalibrationSource::File(path) => (path.to_path_buf(), false),
        CalibrationSource::Automatic => automatic_file(dir, layout, profile.map(|p| p.engine))?,
        CalibrationSource::Off => (PathBuf::new(), false),
    };
    let (mut data, mut hash) = if !off && (explicit || path.try_exists()?) {
        let (data, hash) = read(&path)?;
        (data, Some(hash))
    } else {
        (serde_json::json!({}), None)
    };
    // An automatic fallback outside the LlamaGraph family only supplies temperatures, even if the file
    // predates the engine tag. An order-specific variant cannot rescue an engine or layout mismatch.
    let mut unvalidated = if graph_fallback && data.as_object().is_some_and(|obj| !obj.is_empty()) {
        Some("calibration was fitted on another engine".into())
    } else {
        layout_mismatch(&data, &path, layout)?
    };
    if unvalidated.is_none() {
        if !explicit && !off && fitted_orders(&data)?.is_some_and(|o| o != orders) {
            // Keep the selected engine and layout when looking up the order-specific file.
            let alt = path.with_extension(format!("o{orders}.json"));
            if alt.try_exists()? {
                let (value, digest) = read(&alt)?;
                // Validate the replacement too, so an incorrectly packaged orders file cannot certify another layout.
                unvalidated = layout_mismatch(&value, &alt, layout)?;
                data = value;
                hash = Some(digest);
                path = alt;
            }
        }
        if unvalidated.is_none() {
            unvalidated = fitted_orders(&data)?
                .filter(|o| *o != orders)
                .map(|fitted| format!("calibration was fitted on {fitted} option order(s), served with {orders}"));
        }
    }
    let fitted = &data["fitted_on"];
    // This runtime serves the base weights without an adapter, even when their content matches.
    let adapter = &fitted["adapter"];
    let requires_adapter = !adapter.is_null() && adapter != "";
    if requires_adapter && unvalidated.is_none() {
        unvalidated = Some("calibration was fitted with an adapter, none is active".into());
    }
    let mut content_verified = false;
    if let Some(profile) = profile.filter(|_| unvalidated.is_none()) {
        let bindings = ["model_content", "model_weights"].map(|k| fitted.get(k).filter(|v| !v.is_null()));
        unvalidated = profile.mismatch(&data, dir, options.strict_calibration, bindings)?;
        content_verified = unvalidated.is_none() && bindings.iter().any(Option::is_some);
    }
    if let Some(why) = unvalidated.as_ref().filter(|_| profile.is_some() || requires_adapter) {
        ensure!(!options.strict_calibration, "{}: {why} (--strict-calibration)", path.display());
    }
    let mut provenance = CalibrationProvenance {
        path: (!off).then_some(path),
        content_sha256: hash,
        explicit,
        off,
        strict: options.strict_calibration,
        identity_warning: None,
        fitted_model: fitted["model"].as_str().map(str::to_owned),
        fitted_revision: fitted["revision"].as_str().map(str::to_owned),
        content_verified,
    };
    if let Some(identity) = options.served_identity {
        provenance.identity_warning = provenance.check_identity(identity)?;
    }
    Ok((data, provenance, unvalidated))
}
