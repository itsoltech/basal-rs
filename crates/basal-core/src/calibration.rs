//! Calibration selection, identity checks and validation of certified thresholds and conformal levels.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{ensure, Context, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::manifest::{read_json, ModelLoadOptions, U1Gauge};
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
    /// Upstream model_files digest of a complete, linked Hub snapshot, independent of calibration.
    pub model_files: Option<String>,
    pub explicit: bool,
    pub off: bool,
    pub strict: bool,
    pub identity_warning: Option<String>,
    fitted_model: Option<String>,
    fitted_revision: Option<String>,
    equivalent_revision: Option<String>,
    pub(crate) fitted_compact: CompactArithmetic,
    content_verified: bool,
    pub(crate) edge_gguf: Option<PathBuf>,
    model_content: OnceLock<Option<String>>,
}

#[derive(Debug, thiserror::Error)]
#[error("calibration identity mismatch: {0} (--strict-calibration)")]
pub struct CalibrationIdentityError(pub String);

impl CalibrationProvenance {
    /// The immutable checkpoint behind this manifest is shared by calibration and decision rules.
    pub(crate) fn model_content_id(&self, dir: &Path) -> Result<Option<String>> {
        Ok(self.model_content_sha256(dir)?.map(|s| s[..16].to_owned()))
    }

    pub(crate) fn model_content_sha256(&self, dir: &Path) -> Result<Option<String>> {
        if let Some(content) = self.model_content.get() {
            return Ok(content.clone());
        }
        let content = match &self.edge_gguf {
            Some(gguf) => Some(gguf_content_sha256(gguf)?),
            None => model_content_sha256(dir)?,
        };
        Ok(self.model_content.get_or_init(|| content).clone())
    }

    /// Binding the Edge backend populates this cache. Planning requests must never read weight files.
    pub(crate) fn cached_gguf_sha256(&self) -> Option<String> {
        self.edge_gguf.as_ref()?;
        self.model_content.get()?.clone()
    }

    /// Check calibration against the configured identity. Strict mode refuses a mismatch.
    pub fn check_identity(&self, served: ServedIdentity<'_>) -> Result<Option<String>, CalibrationIdentityError> {
        // A local copy can have a different directory name. Two known HF revisions still need comparison.
        let both_revisions = self.fitted_revision.as_deref().is_some_and(|s| !s.is_empty())
            && served.revision.is_some_and(|s| !s.is_empty());
        if self.off || (self.content_verified && !both_revisions) {
            return Ok(None);
        }
        // A card-only change can move the revision, but never changes the repository we compare.
        let revision = if both_revisions && served.revision == self.equivalent_revision.as_deref() {
            served.revision
        } else {
            self.fitted_revision.as_deref()
        };
        let warning = calibration_identity_mismatch(self.fitted_model.as_deref(), revision, served);
        if self.strict {
            if let Some(why) = &warning {
                return Err(CalibrationIdentityError(why.clone()));
            }
        }
        Ok(warning)
    }
}

/// Compare full repository identifiers and revisions if both revisions are known. For a local copy, compare
/// only the last component, ignoring case and trailing slashes.
pub fn calibration_identity_mismatch(
    fitted_model: Option<&str>,
    fitted_revision: Option<&str>,
    served: ServedIdentity<'_>,
) -> Option<String> {
    let fitted = fitted_model.filter(|s| !s.is_empty())?;
    let key = |s: &str| s.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_lowercase();
    let full = fitted_revision.is_some_and(|s| !s.is_empty()) && served.revision.is_some_and(|s| !s.is_empty());
    let mismatch = if full {
        fitted.trim_end_matches('/').to_lowercase() != served.model.trim_end_matches('/').to_lowercase()
    } else {
        key(fitted) != key(served.model)
    };
    if mismatch {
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

/// Numeric text is valid in a calibration file. Request fields and decision-rule parameters use JSON numbers only.
pub(crate) fn number(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.trim().parse().ok())
}

type Entries = Map<String, Value>;

/// Extract all three tables together so no fitted fallback survives a discarded certificate.
#[derive(Clone, Debug, Default)]
pub(crate) struct Limits {
    pub thresholds: Entries,
    pub levels: Entries,
    pub multi: Entries,
}

impl Limits {
    pub(crate) fn take(calibration: &mut Value) -> Result<Self> {
        let thresholds = numeric_entries(&mut calibration["thresholds"], "thresholds", "confidence")?;
        let conformal = &mut calibration["conformal"];
        ensure!(conformal.is_null() || conformal.is_object(), "conformal must be an object");
        let levels = numeric_entries(&mut conformal["levels"], "conformal.levels", "p_min")?;
        let mut multi = entries(&mut calibration["multi"], "multi")?;
        for (id, value) in &mut multi {
            normalize(value, "fallback_threshold").with_context(|| format!("multi[{id:?}]"))?;
        }
        Ok(Self { thresholds, levels, multi })
    }
}

/// Null entries denote missing certificates. Keep an explicit null per_type distinct from an absent one.
fn entries(value: &mut Value, section: &str) -> Result<Entries> {
    let map = match value.take() {
        Value::Null => return Ok(Entries::new()),
        Value::Object(map) => map,
        _ => anyhow::bail!("{section} must be an object"),
    };
    for (key, entry) in &map {
        ensure!(entry.is_object() || entry.is_null(), "{section}[{key:?}] must be an object");
    }
    Ok(map)
}

fn normalize(entry: &mut Value, field: &str) -> Result<()> {
    if let Some(value) = entry.get_mut(field).filter(|v| !v.is_null()) {
        let n = number(value)
            .filter(|x| (0.0..=1.0).contains(x))
            .with_context(|| format!("{field} must be a number from 0 to 1"))?;
        *value = n.into();
    }
    Ok(())
}

fn numeric_entries(value: &mut Value, section: &str, field: &str) -> Result<Entries> {
    let mut result = Entries::new();
    for (key, mut entry) in entries(value, section)? {
        let level = key
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|x| (0.0..=1.0).contains(x))
            .with_context(|| format!("{section} key {key:?} must be a number from 0 to 1"))?;
        let canonical = crate::pyjson::float_repr(level);
        ensure!(!result.contains_key(&canonical), "{section} has duplicate numeric key {canonical}");
        if field == "confidence" {
            normalize(&mut entry, field).with_context(|| format!("{section}[{key:?}]"))?;
        }
        if let Some(types) = entry.get_mut("per_type").filter(|v| !v.is_null()) {
            let at = format!("{section}[{key:?}].per_type");
            let mut types_map = entries(types, &at)?;
            for (kind, per_type) in &mut types_map {
                normalize(per_type, field).with_context(|| format!("{at}[{kind:?}]"))?;
            }
            *types = Value::Object(types_map);
        }
        result.insert(canonical, entry);
    }
    Ok(result)
}

fn read(path: &Path) -> Result<(Value, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let data = crate::manifest::read_distinct(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    ensure!(data.is_object(), "{}: calibration must be an object", path.display());
    let fitted = &data["fitted_on"];
    // Basal 1.5 stored a prose description of the split in fitted_on.
    ensure!(fitted.is_null() || fitted.is_object() || fitted.is_string(), "{}: invalid fitted_on", path.display());
    ensure!(data["engine"].is_null() || data["engine"].is_string(), "{}: engine must be a string", path.display());
    for key in ["model", "revision", "model_files", "model_content", "model_weights"] {
        ensure!(
            fitted[key].is_null() || fitted[key].is_string(),
            "{}: fitted_on.{key} must be a string",
            path.display()
        );
    }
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
fn automatic_file(dir: &Path, layout: PromptLayout, engine: &str, gguf: Option<&Path>) -> Result<(PathBuf, bool)> {
    let variants: &[&str] = match engine {
        "llamagraph" => &[".llamagraph", ""],
        "fp8" => &[".fp8", ""],
        "edge" => &[".edge", ""],
        "int8_w8a16" => {
            // Upstream refuses to start without this file unless calibration was explicit or disabled.
            let canonical = dir.join("CALIBRATION.int8_w8a16.json");
            ensure!(
                canonical.try_exists()?,
                "--mode int8 with table offload needs CALIBRATION.int8_w8a16.json, --calibration or --no-calibration"
            );
            if layout != PromptLayout::Canonical {
                let path = dir.join(format!("CALIBRATION.int8_w8a16.{layout}.json"));
                if path.try_exists()? {
                    return Ok((path, false));
                }
            }
            return Ok((canonical, false));
        }
        _ => &[""],
    };
    let requested = (layout != PromptLayout::Canonical).then(|| format!(".{layout}"));
    for suffix in requested.as_deref().into_iter().chain([""]) {
        if let Some(gguf) = gguf {
            // Use the logical file name, even for a Hub symlink to a content-addressed blob.
            let stem = gguf.file_stem().and_then(|s| s.to_str()).context("invalid GGUF filename")?;
            let name = format!("CALIBRATION.edge.{stem}{suffix}.json");
            for base in gguf.parent().into_iter().chain([dir]) {
                let path = base.join(&name);
                if path.try_exists()? {
                    return Ok((path, false));
                }
            }
        }
        for (index, variant) in variants.iter().enumerate() {
            let path = dir.join(format!("CALIBRATION{variant}{suffix}.json"));
            if path.try_exists()? {
                let fallback = index != 0 && engine == "llamagraph";
                return Ok((path, fallback));
            }
        }
    }
    Ok((dir.join("CALIBRATION.json"), false))
}

/// Logical UTF-8 paths, including additional checkpoints such as think/. Do not descend through directory
/// links. A layout whose contents cannot be established has no usable fingerprint.
fn model_files(dir: &Path) -> Result<Option<Vec<String>>> {
    let mut files = Vec::new();
    let mut pending = vec![String::new()];
    let mut has_shard = false;
    while let Some(prefix) = pending.pop() {
        for entry in std::fs::read_dir(dir.join(&prefix))? {
            let entry = entry?;
            let base = entry.file_name().into_string().map_err(|_| anyhow::anyhow!("non-UTF8 model filename"))?;
            if base.starts_with('.') {
                continue;
            }
            let name = format!("{prefix}{base}");
            if entry.file_type()?.is_dir() {
                if name != "prepared" {
                    pending.push(format!("{name}/"));
                }
                continue;
            }
            has_shard |= prefix.is_empty() && name.ends_with(".safetensors");
            if name.starts_with("SHA256SUMS")
                || name.starts_with("LICENSE")
                || (name.starts_with("CALIBRATION") && name.ends_with(".json"))
                || [".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"].iter().any(|ext| name.ends_with(ext))
            {
                continue;
            }
            if !entry.path().is_file() {
                return Ok(None);
            }
            files.push(name);
        }
    }
    // A shard selected by the weight index always counts, even when its name matches a documentation glob.
    if has_shard && dir.join("model.safetensors.index.json").is_file() && !dir.join("model.safetensors").is_file() {
        let shards = crate::checkpoint::files(dir)?;
        for shard in shards {
            files.push(shard.file_name().and_then(|n| n.to_str()).context("invalid checkpoint shard name")?.into());
        }
    }
    files.sort_unstable();
    files.dedup();
    Ok(Some(files))
}

/// Repository and commit of a Hub snapshot. Never expose a local directory name as a revision.
pub fn snapshot_identity(dir: &Path) -> Option<(String, &str)> {
    let snapshots = dir.parent().filter(|p| p.ends_with("snapshots"))?;
    let repo = snapshots.parent()?.file_name()?.to_str()?.strip_prefix("models--")?;
    let revision = dir.file_name()?.to_str()?;
    valid_revision(revision).then(|| (repo.replace("--", "/"), revision))
}

fn valid_revision(revision: &str) -> bool {
    (40..=64).contains(&revision.len()) && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Upstream model_files_id uses sorted logical paths, file sizes and the names of the linked Hub blobs.
/// The blob itself may be a symlink. No tensor bytes are read, even for an older cached revision.
fn snapshot_files_id(dir: &Path) -> Option<String> {
    snapshot_identity(dir)?;
    let blobs = dir.parent()?.parent()?.join("blobs").canonicalize().ok()?;
    let files = model_files(dir).ok()??;
    if !has_checkpoint(&files) {
        return None;
    }
    let mut digest = Sha256::new();
    for name in files {
        let path = dir.join(&name);
        let target = path.parent()?.join(path.read_link().ok()?);
        if target.parent()?.canonicalize().ok()? != blobs {
            return None;
        }
        let blob = target.file_name()?.to_str()?;
        if name.contains(['\t', '\n']) || blob.contains(['\t', '\n']) {
            return None;
        }
        digest.update(format!("{name}\t{}\t{blob}\n", path.metadata().ok()?.len()));
    }
    Some(format!("{:x}", digest.finalize())[..16].to_owned())
}

/// A pre-2.7 calibration may lack model_files. Compare its cached snapshot only for a plain commit id.
fn equivalent_revision(dir: &Path, fitted: &Value, served_files: Option<&str>) -> Option<String> {
    let served = served_files?;
    let revision = dir.file_name()?.to_str()?;
    let old = fitted["revision"].as_str()?;
    if old == revision || !valid_revision(old) {
        return None;
    }
    let same = match fitted["model_files"].as_str().filter(|s| !s.is_empty()) {
        Some(recorded) => recorded == served,
        None => snapshot_files_id(&dir.parent()?.join(old))? == served,
    };
    same.then(|| revision.to_owned())
}

/// Without a content digest or an intact Hub snapshot only a metadata-only folder has nothing to serve.
fn unbound_weights(dir: &Path) -> Result<bool> {
    let Some(files) = model_files(dir)? else { return Ok(true) };
    Ok(files.iter().any(|name| name.ends_with(".safetensors")))
}

fn has_checkpoint(files: &[String]) -> bool {
    files.iter().any(|name| !name.contains('/') && name.ends_with(".safetensors"))
        && files.iter().any(|name| matches!(name.as_str(), "model.safetensors" | "model.safetensors.index.json"))
}

/// Upstream 3.0.5 server.model_content_id and model_weights_id for native checkpoints. Read whole files,
/// including tokenizer, configuration and sidecars. Metadata alone does not identify a model.
pub fn model_content_id(dir: &Path) -> Result<Option<String>> {
    Ok(model_content_sha256(dir)?.map(|s| s[..16].to_owned()))
}

/// Full SHA-256 behind upstream `path_digest` for one GGUF. Its logical name in the digest is empty.
/// The first 16 hex digits identify the external weights in calibration and decision signatures.
pub fn gguf_content_sha256(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    digest_file(&mut digest, "", path, &mut vec![0; 4 << 20])?;
    Ok(format!("{:x}", digest.finalize()))
}

fn model_content_sha256(dir: &Path) -> Result<Option<String>> {
    let Some(files) = model_files(dir)? else { return Ok(None) };
    if !has_checkpoint(&files) {
        return Ok(None);
    }
    let mut buffer = vec![0; 4 << 20];
    let mut digest = Sha256::new();
    for name in files {
        digest_file(&mut digest, &name, &dir.join(&name), &mut buffer)?;
    }
    Ok(Some(format!("{:x}", digest.finalize())))
}

fn digest_file(digest: &mut Sha256, name: &str, path: &Path, buffer: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).with_context(|| format!("opening model file {}", path.display()))?;
    let before = file.metadata()?;
    ensure!(before.is_file(), "expected a regular model file");
    let mut hash = Sha256::new();
    loop {
        let n = file.read(buffer)?;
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
    Ok(())
}

/// The operating point recorded in fitted_on and advertised by /v1/models, including during an uncalibrated fit.
#[derive(Clone, Debug, PartialEq)]
pub struct VarLoopPoint {
    pub passes: u64,
    pub exit_tau: f64,
    pub options: Value,
}

/// Native Expert Compact attention identity for diagnostic fits and runtime validation.
pub const EXPERT_ATTENTION_KERNEL: &str = "expert_compact_online_bf16_v1";

/// Both Compact models accumulate attention products in FP32. Expert Compact
/// also binds its BF16 operand rounding to a versioned kernel for native fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactArithmetic {
    metal: bool,
    rounded: bool,
    fused_rope: bool,
}

impl CompactArithmetic {
    pub(crate) const PUBLISHED: Self = Self { metal: false, rounded: false, fused_rope: true };

    pub(crate) fn read(fields: &Value) -> Option<Self> {
        if fields["attention_products"] != "F32" {
            return None;
        }
        let rounded = match fields.get("readout_bf16_rounded") {
            None => false, // The backend only reports an enabled override.
            Some(value) => value.as_bool()?,
        };
        let fused_rope = fields["fused_rope"].as_bool()?;
        let metal = match fields.get("backend") {
            // Fits predating Metal described CUDA arithmetic only.
            None => false,
            Some(backend) if backend == "cuda" => false,
            Some(backend)
                if backend == "metal"
                    && fields["u1_gemm"] == "dense"
                    && !fused_rope
                    && fields.get("fused_u1").is_none_or(|v| v == false)
                    && fields.get("row_fp8").is_none_or(|v| v == false) =>
            {
                true
            }
            _ => return None,
        };
        Some(Self { metal, rounded, fused_rope })
    }

    /// Build the exact signature from trusted projection settings, including any host MLP layers.
    pub(crate) fn record(self, point: &mut VarLoopPoint) -> Result<()> {
        let options = point.options.as_object_mut().context("invalid Compact VarLoop options")?;
        let host = match options.remove("basal_rs") {
            None => None,
            Some(mut mode) => {
                mode.as_object_mut().context("invalid native projection mode")?.remove("u1_host_mlp_layers")
            }
        };
        if self == Self::PUBLISHED && host.is_none() {
            return Ok(());
        }
        let mut mode = serde_json::json!({"fused_u1":!self.metal, "row_fp8":false});
        if self.metal {
            mode["backend"] = "metal".into();
            mode["u1_gemm"] = "dense".into();
        }
        if let Some(layers) = host {
            mode["u1_host_mlp_layers"] = layers;
        }
        if self != Self::PUBLISHED {
            mode["readout_bf16_rounded"] = self.rounded.into();
            mode["fused_rope"] = self.fused_rope.into();
            mode["attention_products"] = "F32".into();
            if self.fused_rope && options.contains_key("expert_format") {
                mode["attention_kernel"] = EXPERT_ATTENTION_KERNEL.into();
            }
        }
        options.insert("basal_rs".into(), mode);
        Ok(())
    }
}

impl VarLoopPoint {
    /// Older fits may omit the options. Native FP8/U1 profiles and decision rules require them separately.
    pub(crate) fn matches(&self, recorded: &Value) -> bool {
        let omega = &recorded["varloop_contrast_omega"];
        recorded["varloop_passes"].as_u64() == Some(self.passes)
            && recorded["varloop_exit_tau"].as_f64() == Some(self.exit_tau)
            && (omega.is_null() || omega.as_f64() == Some(0.0))
            && recorded.get("varloop_options").is_none_or(|opts| *opts == self.options)
    }

    fn matches_fit(&self, fitted: &Value, arithmetic: CompactArithmetic) -> Result<bool> {
        if arithmetic == CompactArithmetic::PUBLISHED {
            return Ok(self.matches(fitted));
        }
        let mut expected = self.clone();
        arithmetic.record(&mut expected)?;
        Ok(expected.matches(fitted))
    }

    /// The Gemma decoder stores the exit and confidence thresholds as f32.
    pub(crate) fn matches_compact_runtime(&self, execution: &Value) -> bool {
        let runtime = &execution["varloop"];
        let online = self.options.get("expert_format").is_some() && execution["fused_rope"] == true;
        if execution.get("attention_kernel").and_then(Value::as_str) != online.then_some(EXPERT_ATTENTION_KERNEL) {
            return false;
        }
        let threshold = |value: &Value| value.as_f64().map(|n| n as f32);
        runtime["passes"] == self.passes
            && threshold(&runtime["exit_tau"]) == Some(self.exit_tau as f32)
            && threshold(&runtime["p1_conf_guard"]) == threshold(&self.options["p1_conf_guard"])
            && runtime["workset"] == self.options["workset"]
            && runtime["postcoda_clean_cd"] == self.options["postcoda_clean_cd"]
    }
}

/// Published calibration defaults for native checkpoints. Runtime precision is selected by the backend.
pub(crate) struct Profile<'a> {
    model: &'a str,
    engine: &'static str,
    pub(crate) varloop: Option<VarLoopPoint>,
    pub(crate) fused_u1_default: bool,
}

impl<'a> Profile<'a> {
    pub(crate) fn thinking(model: &'a str) -> Self {
        Self { model, engine: "think", varloop: None, fused_u1_default: false }
    }

    pub(crate) fn new(
        dir: &Path,
        model: &'a str,
        llama_graph: bool,
        options: ModelLoadOptions<'_>,
        gauge: Option<&U1Gauge>,
        u1_host_mlp_layers: &[usize],
    ) -> Result<Self> {
        let engine = if options.edge_gguf.is_some() {
            "edge"
        } else if options.int8_w8a16 {
            "int8_w8a16"
        } else if llama_graph {
            "llamagraph"
        } else if options.row_fp8 || gauge.is_some_and(|g| !g.physical_compact()) {
            "fp8"
        } else {
            "bf16"
        };
        let fused_u1_default = gauge.is_some_and(U1Gauge::chunk_long);
        let path = dir.join("varloop.json");
        let varloop = if path.try_exists()? {
            ensure!(!matches!(engine, "edge" | "int8_w8a16"), "Gemma Edge and W8A16 do not support VarLoop");
            let config = read_json(&path)?;
            let mut varloop_options = gauge.map_or(Value::Null, U1Gauge::varloop_options);
            // Max/Expert Compact ship a fused BF16 fit. Setting the same mode explicitly changes
            // nothing. Edge, Ultra Compact with fused U1 and any host U1 MLP need a native fit.
            if engine == "fp8" || (options.fused_u1 && !fused_u1_default) || !u1_host_mlp_layers.is_empty() {
                varloop_options["basal_rs"] =
                    serde_json::json!({"row_fp8": options.row_fp8, "fused_u1": fused_u1_default || options.fused_u1});
                // Preserve existing fits and decision signatures when all U1 MLPs stay on CUDA.
                if !u1_host_mlp_layers.is_empty() {
                    varloop_options["basal_rs"]["u1_host_mlp_layers"] = serde_json::json!(u1_host_mlp_layers);
                }
            }
            Some(VarLoopPoint {
                passes: config["default_passes"].as_u64().context("varloop.json: missing default_passes")?,
                exit_tau: config["default_exit_tau"].as_f64().context("varloop.json: missing default_exit_tau")?,
                options: varloop_options,
            })
        } else {
            None
        };
        Ok(Self { model, engine, varloop, fused_u1_default })
    }

    /// A copied calibration can have the right file name but belong to another checkpoint or operating point.
    /// Keep warnings suitable for public metadata (no fitted paths or user-provided identifiers).
    fn mismatch(
        &self,
        data: &Value,
        dir: &Path,
        provenance: &CalibrationProvenance,
        bindings: [Option<&Value>; 2],
    ) -> Result<Option<String>> {
        if data.as_object().is_none_or(serde_json::Map::is_empty) {
            return Ok(None);
        }
        let fitted = &data["fitted_on"];
        // BF16 and W8A16 have identical native checkpoint digests. The engine is essential, and a
        // model directory (even a linked Hub snapshot) cannot establish the identity of an external GGUF.
        if matches!(self.engine, "edge" | "int8_w8a16") {
            if data["engine"] != self.engine {
                return Ok(Some(format!("calibration does not specify the {} engine", self.engine)));
            }
            if self.engine == "edge" && bindings[1].is_some() {
                return Ok(Some("GGUF calibration cannot bind native model_weights".into()));
            }
            if bindings.iter().all(Option::is_none) {
                return Ok(Some("calibration has no checkpoint content binding".into()));
            }
        } else if let Some(recorded) = data.get("engine").and_then(Value::as_str) {
            let family = match recorded {
                "eager" | "fast" | "fast-nocompile" => "bf16",
                other => other,
            };
            if !matches!(family, "" | "unknown") && family != self.engine {
                return Ok(Some("calibration was fitted on another engine or precision".into()));
            }
        }
        // Check the whole operating point before hashing the checkpoint. Native profiles
        // require explicit options even when an older fit could otherwise omit them.
        if let Some(point) = &self.varloop {
            if (self.fused_u1_default || point.options.get("basal_rs").is_some())
                && (fitted["model_content"].is_null() || fitted.get("varloop_options").is_none())
            {
                return Ok(Some(
                    "native FP8/U1 projections require a calibration fitted on this execution mode".into(),
                ));
            }
            if ["varloop_passes", "varloop_exit_tau", "varloop_contrast_omega", "varloop_options"]
                .iter()
                .any(|k| fitted.get(k).is_some())
            {
                if !point.matches_fit(fitted, provenance.fitted_compact)? {
                    return Ok(Some("calibration was fitted at another VarLoop operating point".into()));
                }
            } else if provenance.strict {
                return Ok(Some("calibration records no VarLoop operating point".into()));
            }
        } else if !fitted["varloop_passes"].is_null() {
            return Ok(Some("calibration requires a VarLoop model".into()));
        }
        if bindings.iter().any(Option::is_some) {
            let content = provenance.model_content_id(dir)?;
            if content.is_none() || bindings.into_iter().flatten().any(|id| id.as_str() != content.as_deref()) {
                return Ok(Some("checkpoint content differs from calibration".into()));
            }
        } else {
            let checkpoint = ServedIdentity { model: self.model, revision: None };
            if calibration_identity_mismatch(fitted["model"].as_str(), None, checkpoint).is_some() {
                return Ok(Some("calibration was fitted on another model".into()));
            }
            // The separately pinned thinking checkpoint uses a dedicated P2 file with an engine tag
            // and no model_content. Never treat its thresholds as P1 certificates or vice versa.
            let dedicated_think = self.engine == "think" && data["engine"] == "think";
            if !dedicated_think
                && provenance.model_files.is_none()
                && ["thresholds", "conformal", "multi"]
                    .iter()
                    .any(|key| data[*key].as_object().is_some_and(|m| !m.is_empty()))
                && unbound_weights(dir)?
            {
                return Ok(Some("calibration has no verified checkpoint content binding".into()));
            }
        }
        Ok(None)
    }
}

pub(crate) fn load(
    dir: &Path,
    options: ModelLoadOptions<'_>,
    layout: PromptLayout,
    orders: OptionOrders,
    profile: &Profile<'_>,
) -> Result<(Value, CalibrationProvenance, Option<String>)> {
    let explicit = matches!(options.calibration, CalibrationSource::File(_));
    let off = matches!(options.calibration, CalibrationSource::Off);
    let (mut path, graph_fallback) = match options.calibration {
        CalibrationSource::File(path) => (path.to_path_buf(), false),
        CalibrationSource::Automatic => automatic_file(dir, layout, profile.engine, options.edge_gguf)?,
        CalibrationSource::Off => (PathBuf::new(), false),
    };
    let (mut data, mut hash) = if !off && (explicit || options.int8_w8a16 || path.try_exists()?) {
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
    let model_files = if options.edge_gguf.is_some() { None } else { snapshot_files_id(dir) };
    let mut provenance = CalibrationProvenance {
        path: (!off).then_some(path),
        content_sha256: hash,
        explicit,
        off,
        strict: options.strict_calibration,
        identity_warning: None,
        fitted_model: fitted["model"].as_str().map(str::to_owned),
        fitted_revision: fitted["revision"].as_str().map(str::to_owned),
        equivalent_revision: equivalent_revision(dir, fitted, model_files.as_deref()),
        fitted_compact: if profile.fused_u1_default {
            CompactArithmetic::read(&fitted["varloop_options"]["basal_rs"]).unwrap_or(CompactArithmetic::PUBLISHED)
        } else {
            CompactArithmetic::PUBLISHED
        },
        model_files,
        content_verified: false,
        edge_gguf: options.edge_gguf.map(Path::to_path_buf),
        model_content: OnceLock::new(),
    };
    if unvalidated.is_none() {
        let bindings = ["model_content", "model_weights"].map(|k| fitted.get(k).filter(|v| !v.is_null()));
        unvalidated = profile.mismatch(&data, dir, &provenance, bindings)?;
        provenance.content_verified = unvalidated.is_none() && bindings.iter().any(Option::is_some);
    }
    if let (Some(why), Some(path)) = (&unvalidated, &provenance.path) {
        ensure!(!options.strict_calibration, "{}: {why} (--strict-calibration)", path.display());
    }
    if let Some(identity) = options.served_identity {
        if let Some(why) = provenance.check_identity(identity)? {
            unvalidated.get_or_insert_with(|| "calibration was fitted on another model or revision".into());
            if explicit {
                provenance.identity_warning = Some(why);
            }
        }
    }
    Ok((data, provenance, unvalidated))
}
