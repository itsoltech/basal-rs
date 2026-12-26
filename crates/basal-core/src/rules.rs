//! Basal 3.0.7 experimental decision rules. File rules bind to a serving signature at startup and to the
//! question schema and request conditions before inference. Only the MAP methods use a confidence certificate.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::manifest::{read_distinct, ModelManifest};
use crate::pyjson::dumps_sorted;
use crate::request::{Item, QType, MAX_CHOICE_OPTIONS};
use crate::trace::{quote, repr};

const FORMAT: &str = "basal.decision_rules/1";
const BUILTIN: &str = "builtin:argmax-v1";

/// Keep the same fields and order as basal.decision_rules.inference_signature.
pub const SIGNATURE_FIELDS: &[&str] = &[
    "engine_version",
    "model_content",
    "model_weights",
    "revision",
    "model_files",
    "adapter",
    "gguf",
    "ollama_model",
    "mode",
    "quant",
    "dtype",
    "device",
    "edge_threads",
    "vllm_preset",
    "vllm_fast_prefill",
    "eager_forward",
    "eager_attn",
    "mlx_packed",
    "mlx_forward",
    "mlx_compute",
    "attn",
    "gemma_attn",
    "global_attn",
    "merge",
    "lean",
    "llama_graph",
    "compile_scope",
    "tree",
    "batches",
    "readout_layer",
    "template_prefix",
    "prefix_cache",
    "state_cache_bits",
    "state_cache_match",
    "long_lane",
    "fp8_scaling",
    "fp8_bf16_layers",
    "fp8_accum",
    "nvfp4_amax",
    "nvfp4_scope",
    "varloop_passes",
    "varloop_exit_tau",
    "varloop_contrast_omega",
    "varloop_options",
    "prompt_format",
    "layout",
    "prefix_layout",
    "option_isolation",
    "soam",
    "dual_reading",
    "media",
    "context",
    "orders",
    "orders_auto",
    "reread",
    "early_exit",
    "early_exit_default",
    "exit_heads",
    "think",
    "temperature_per_prim",
    "temperature_per_bucket",
    "calibration_sha256",
    "prefix_calibration_sha256",
];

/// Project the server's own /v1/models entry onto the fields used by basal-fit-decisions.
pub fn inference_signature(entry: &Value) -> Value {
    Value::Object(SIGNATURE_FIELDS.iter().map(|&name| (name.to_owned(), entry[name].clone())).collect())
}

fn digest(value: &Value, min: usize) -> bool {
    value.as_str().is_some_and(|s| {
        (min..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// The caller resolves the operating point just as it does for /v1/models. Never fill gaps from the file.
fn check_backend(manifest: &ModelManifest, served: &Value) -> Result<()> {
    ensure!(
        served["engine_version"] == concat!("basal-rs/", env!("CARGO_PKG_VERSION")),
        "expected this build's basal-rs engine_version"
    );
    ensure!(
        digest(&served["model_content"], 16)
            && served["model_content"].as_str() == manifest.model_content_id()?.as_deref(),
        "decision rules need a verified model content digest"
    );
    let edge = manifest.is_edge();
    let w8a16 = manifest.is_int8_w8a16();
    if edge || w8a16 {
        let plan = &served["attn"]["execution_plan_sha256"];
        ensure!(
            digest(plan, 64) && plan.as_str() == manifest.execution_plan_sha256.as_deref(),
            "decision rules require the loaded execution plan"
        );
    }
    if edge {
        ensure!(
            served["mode"] == "edge"
                && served["gguf"] == served["model_content"]
                && served["model_weights"].is_null()
                && served["model_files"].is_null(),
            "Edge decision rules require the loaded GGUF digest"
        );
        // CPU attention splits long prompts across threads. GPU gather threads only copy rows.
        let threads = &served["edge_threads"];
        ensure!(
            match served["device"].as_str() {
                Some("cpu") => threads.as_u64().is_some_and(|n| n > 0),
                Some("cuda" | "metal" | "vulkan") => threads.is_null(),
                _ => false,
            },
            "Edge decision rules require a resolved device and CPU thread count"
        );
    } else {
        ensure!(
            served["mode"].as_str().is_some_and(|m| !matches!(m, "" | "ollama" | "llamacpp" | "gguf" | "edge"))
                && served["model_content"] == served["model_weights"]
                && served["gguf"].is_null()
                && served["edge_threads"].is_null(),
            "decision rules require a native checkpoint and engine mode"
        );
    }
    ensure!(w8a16 == (served["quant"] == "int8_w8a16"), "W8A16 quantization differs from the loaded model");
    if w8a16 {
        ensure!(
            served["mode"] == "int8" && served["attn"]["table_offload"] == true,
            "W8A16 decision rules require int8 mode with table offload"
        );
    }
    for key in ["nvfp4_amax", "exit_heads"] {
        ensure!(served[key].is_null() || digest(&served[key], 16), "{key} needs a content digest");
    }
    ensure!(served["dual_reading"].is_null(), "dual reading is not available on this runtime");
    for (field, expected) in manifest.varloop_signature() {
        ensure!(dumps_sorted(&served[field]) == dumps_sorted(&expected), "{field} differs from the loaded model");
    }
    ensure!(
        served["layout"] == manifest.layout.as_str()
            || (served["layout"].is_null() && manifest.layout == crate::prompt::PromptLayout::Canonical),
        "layout differs from the loaded model"
    );
    ensure!(
        served["early_exit_default"].is_null() || served["early_exit_default"].is_string(),
        "early_exit_default must be a policy name or null"
    );
    ensure!(
        served["calibration_sha256"] == json!(manifest.calibration_provenance.content_sha256),
        "calibration_sha256 does not match the loaded calibration"
    );
    ensure!(
        served["prompt_format"] == u8::from(manifest.prompt_format) && served["orders"] == manifest.orders.metadata(),
        "prompt_format or orders differ from the loaded model"
    );
    if manifest.fused_u1_default {
        let point = manifest.varloop().context("missing Compact VarLoop operating point")?;
        let metal = point.options["basal_rs"]["backend"] == "metal";
        let (device, gemm) = if metal { ("metal", "dense") } else { ("cuda", "fused") };
        ensure!(
            served["device"] == device
                && served["dtype"] == "Bf16"
                && served["quant"]["u1_gemm"] == gemm
                && served["quant"]["fp8"].is_null()
                && served["varloop_options"].is_object(),
            "Compact decision rules require the loaded VarLoop settings and matching BF16 projections"
        );
    }
    Ok(())
}

fn check_signature(fitted: &mut Value, served: &Value) -> Result<()> {
    let fields = fitted.as_object_mut().context("invalid_file: inference_signature must be an object")?;
    // The fitter did not record these fields before their respective 3.0.x releases.
    for field in [
        "state_cache_match",
        "varloop_passes",
        "varloop_exit_tau",
        "varloop_contrast_omega",
        "varloop_options",
        "prefix_layout",
        "edge_threads",
    ] {
        fields.entry(field).or_insert(Value::Null);
    }
    let graph = matches!(
        fields.get("mode").and_then(Value::as_str),
        Some("fast" | "fast-nocompile" | "fp8" | "fp8 (experimental)" | "nvfp4" | "int8")
    );
    fields.entry("llama_graph").or_insert_with(|| if graph { "off".into() } else { Value::Null });
    for &field in SIGNATURE_FIELDS {
        ensure!(fields.contains_key(field), "invalid_file: inference_signature lacks {field}");
    }
    let mut different: Vec<_> = fields
        .iter()
        .filter(|(k, v)| dumps_sorted(v) != dumps_sorted(&served[k.as_str()]))
        .map(|(k, _)| k.as_str())
        .collect();
    different.sort_unstable();
    ensure!(
        different.is_empty(),
        "signature_mismatch: refit on this server (different fields: {})",
        different.join(", ")
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Baseline,
    Argmax,
    Threshold(f64),
    Round,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Argmax => "argmax",
            Self::Threshold(_) => "threshold",
            Self::Round => "round",
        }
    }

    fn parse(kind: QType, method: &Value, parameters: &Value) -> Result<Self> {
        let params = parameters.as_object().context("parameters must be an object")?;
        let method = match (kind, method.as_str()) {
            (_, Some("baseline")) => Self::Baseline,
            (QType::Score, Some("argmax")) => Self::Argmax,
            (QType::Score, Some("round")) => Self::Round,
            (QType::Noul, Some("threshold")) => {
                let t = parameters["threshold"]
                    .as_f64()
                    .filter(|t| params.len() == 1 && (0.0..=1.0).contains(t))
                    .context("parameters must give only threshold, a number in [0, 1]")?;
                return Ok(Self::Threshold(t));
            }
            _ => bail!("invalid method for a {} rule", kind.as_str()),
        };
        ensure!(params.is_empty(), "parameters must be empty for {}", method.name());
        Ok(method)
    }
}

#[derive(Debug)]
struct Definition {
    kind: QType,
    method: Method,
    schema_hash: String,
    early_exit: Option<String>,
}

#[derive(Debug)]
pub(crate) struct RuleFile {
    id: String,
    pub(crate) sha256: String,
    created: String,
    basal_version: String,
    metric: String,
    early_exit_default: Option<String>,
    rules: IndexMap<String, Definition>,
}

fn fields(value: &Value, required: &[&str]) -> Result<()> {
    let object = value.as_object().context("expected an object")?;
    for &name in required {
        ensure!(object.contains_key(name), "missing {name}");
    }
    for name in object.keys() {
        ensure!(required.contains(&name.as_str()), "unknown field {name:?}");
    }
    Ok(())
}

fn finite_numbers(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(values) => values.iter().all(finite_numbers),
        Value::Object(map) => map.values().all(finite_numbers),
        _ => true,
    }
}

impl Definition {
    fn parse(id: &str, value: &mut Value) -> Result<Self> {
        fields(value, &["answer_space", "type", "schema_hash", "method", "parameters", "request", "fit"])?;
        ensure!(value["answer_space"] == id, "answer_space must equal the rule id");
        let kind = match value["type"].as_str() {
            Some("noul") => QType::Noul,
            Some("score") => QType::Score,
            _ => bail!("type must be noul or score"),
        };
        ensure!(digest(&value["schema_hash"], 64), "schema_hash must be a lowercase sha256 hex");
        let schema_hash = value["schema_hash"].as_str().context("missing schema hash")?.to_owned();
        let method = Method::parse(kind, &value["method"], &value["parameters"])?;
        ensure!(value["fit"].is_object(), "fit must be an object");
        let request = &mut value["request"];
        let obj = request.as_object_mut().context("request must be an object")?;
        if let Some(legacy) = obj.remove("facts") {
            ensure!(legacy == "off", "this rule uses facts, removed in basal 3.0.5; refit it");
            obj.entry("reading").or_insert(Value::Null);
        }
        // ModelManifest rejects dual reading, and a fitted rule is only valid on text.
        fields(request, &["early_exit", "media", "reading"]).context("invalid request conditions")?;
        ensure!(
            request["media"] == false && request["reading"].is_null(),
            "request needs media false and reading null"
        );
        let early_exit = match &request["early_exit"] {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            _ => bail!("request.early_exit must be a policy name or null"),
        };
        Ok(Self { kind, method, schema_hash, early_exit })
    }

    fn describe(&self) -> Value {
        let parameters = match self.method {
            Method::Threshold(t) => json!({"threshold":t}),
            _ => json!({}),
        };
        json!({"type":self.kind, "method":self.method.name(), "parameters":parameters,
            "request":{"early_exit":self.early_exit,"media":false,"reading":null}})
    }
}

impl RuleFile {
    fn parse(data: &mut Value, sha256: String, served: &Value) -> Result<Self> {
        fields(
            data,
            &[
                "format",
                "id",
                "experimental",
                "created",
                "basal_version",
                "inference_signature",
                "metric",
                "rules",
                "provenance",
            ],
        )?;
        ensure!(finite_numbers(data), "a number is out of floating-point range");
        ensure!(data["format"] == FORMAT, "expected format {FORMAT}");
        ensure!(data["experimental"] == true, "experimental must be true");
        ensure!(data["provenance"].is_object(), "provenance must be an object");
        let text = |name: &str| {
            data[name]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .with_context(|| format!("{name} must be a non-empty string"))
        };
        let id = text("id")?;
        let created = text("created")?;
        let basal_version = text("basal_version")?;
        let metric = text("metric")?;
        // Python isprintable() includes ASCII space but excludes controls and all other separators.
        let printable = regex::Regex::new(r"\A[\p{L}\p{M}\p{N}\p{P}\p{S} ]+\z")?;
        let valid_id = |s: &str| s.trim() == s && s.chars().count() <= 200 && printable.is_match(s);
        ensure!(valid_id(&id), "invalid decision rules id");
        let entries =
            data["rules"].as_object_mut().filter(|r| !r.is_empty()).context("rules must be a non-empty object")?;
        let mut rules = IndexMap::with_capacity(entries.len());
        for (key, value) in entries {
            ensure!(valid_id(key) && !key.starts_with("builtin:"), "invalid or reserved rule id {key:?}");
            let entry = Definition::parse(key, value).with_context(|| format!("rule {key:?}"))?;
            rules.insert(key.clone(), entry);
        }
        let early_exit_default = served["early_exit_default"].as_str().map(str::to_owned);
        Ok(Self { id, sha256, created, basal_version, metric, early_exit_default, rules })
    }

    fn describe(&self) -> Value {
        let rules: Map<_, _> = self.rules.iter().map(|(key, def)| (key.clone(), def.describe())).collect();
        json!({"id":self.id, "sha256":self.sha256, "format":FORMAT, "experimental":true, "created":self.created,
            "basal_version":self.basal_version, "metric":self.metric, "rules":rules})
    }
}

impl ModelManifest {
    /// Bind one file to the actual model entry before starting the backend. Replace the active file only on success.
    pub fn load_decision_rules(&mut self, path: &Path, signature: &Value) -> Result<()> {
        let served = inference_signature(signature);
        check_backend(self, &served).context("unsupported_backend")?;
        let bytes = std::fs::read(path).with_context(|| format!("invalid_file: reading {}", path.display()))?;
        let invalid = || format!("invalid_file: {}", path.display());
        let mut data = read_distinct(&bytes).with_context(invalid)?;
        let file =
            RuleFile::parse(&mut data, format!("{:x}", Sha256::digest(&bytes)), &served).with_context(invalid)?;
        check_signature(&mut data["inference_signature"], &served)?;
        self.rules = Some(Arc::new(file));
        Ok(())
    }

    pub fn decision_rules(&self) -> Value {
        self.rules.as_deref().map_or(Value::Null, RuleFile::describe)
    }
}

/// A selector refusal, reported as INVALID_REQUEST with the same decision_rules_code on per-question errors.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
pub struct Refusal {
    pub code: &'static str,
    pub message: String,
}

fn refuse(name: &str, code: &'static str, why: &str) -> Refusal {
    Refusal { code, message: format!("question {}: {why}", quote(name)) }
}

/// Validate the selector before lowering the question, including types without a direct readout (rank).
pub fn check_selector(name: &str, q: &Value) -> Result<(), Refusal> {
    selector(name, q).map(|_| ())
}

fn selector<'a>(name: &str, q: &'a Value) -> Result<Option<&'a str>, Refusal> {
    let Some(value) = q.get("decision_rule") else { return Ok(None) };
    let id = value.as_str().filter(|id| !id.is_empty()).ok_or_else(|| {
        refuse(
            name,
            "invalid_selector",
            &format!("decision_rule must be the id of a rule (a non-empty string), got {}", repr(value)),
        )
    })?;
    if !matches!(q["type"].as_str(), Some("noul" | "score")) {
        let kind = match q.get("type") {
            None => "choice".to_owned(),
            Some(Value::String(s)) => s.clone(),
            Some(v) => repr(v),
        };
        return Err(refuse(
            name,
            "unsupported_type",
            &format!("decision rules apply to noul and score questions, not to {kind}"),
        ));
    }
    Ok(Some(id))
}

fn schema_hash(item: &Item, q: &Value) -> String {
    // All values here are strings, string lists and the version integer. Emit fields in lexical order with
    // serde_json's compact UTF-8 encoding, matching json.dumps(..., sort_keys=True, ensure_ascii=False).
    let payload = json!({
        "instructions": item.question,
        "keys": item.keys,
        "lang": item.lang.to_string(),
        "option_keys": q["option_keys"].as_str().unwrap_or("show"),
        "options": item.options,
        "type": item.kind,
        "v": 1,
    });
    format!("{:x}", Sha256::digest(payload.to_string()))
}

#[derive(Clone, Debug)]
pub(crate) struct Rule {
    method: Method,
    rule_id: String,
    rules_id: Option<String>,
    rules_sha256: Option<String>,
}

pub(crate) fn resolve(
    body: &Value,
    item: &Item,
    manifest: &ModelManifest,
    media: bool,
    thinking: bool,
) -> Result<Option<Rule>, Refusal> {
    let name = item.name.as_str();
    let q = &body["questions"][name];
    let Some(id) = selector(name, q)? else { return Ok(None) };
    if thinking {
        return Err(refuse(
            name,
            "unsupported_think",
            "decision rules are not applied in think mode: send the request with \"think\": \"off\"",
        ));
    }
    if media {
        return Err(refuse(
            name,
            "unsupported_media",
            "decision rules are not applied to requests with media (images or audio)",
        ));
    }
    if !matches!(item.kind, QType::Noul | QType::Score) {
        return Err(refuse(name, "unsupported_type", "decision rules apply to noul and score questions only"));
    }
    if id == BUILTIN {
        return Ok(Some(Rule { method: Method::Argmax, rule_id: id.into(), rules_id: None, rules_sha256: None }));
    }
    let file = manifest.rules.as_ref().ok_or_else(|| {
        refuse(
            name,
            "no_rules",
            &format!("decision_rule {id:?}: this server has no decision rules loaded (only {BUILTIN:?} needs none)"),
        )
    })?;
    let rule = file.rules.get(id).ok_or_else(|| {
        refuse(name, "unknown_rule", &format!("decision_rule {id:?} is not in the decision rules {:?}", file.id))
    })?;
    if item.kind != rule.kind || schema_hash(item, q) != rule.schema_hash {
        return Err(refuse(
            name,
            "schema_mismatch",
            &format!(
                "decision_rule {id:?} was fitted on another question: \
            its type, language, instructions, options or option_keys differ"
            ),
        ));
    }
    let requested = body.get("early_exit").filter(|v| !v.is_null()).map(crate::pyjson::text);
    let early_exit = requested.as_deref().or(file.early_exit_default.as_deref());
    if rule.early_exit.as_deref() != early_exit {
        return Err(refuse(
            name,
            "request_mismatch",
            &format!("decision_rule {id:?} was fitted on requests with another early_exit policy"),
        ));
    }
    Ok(Some(Rule {
        method: rule.method,
        rule_id: id.into(),
        rules_id: Some(file.id.clone()),
        rules_sha256: Some(file.sha256.clone()),
    }))
}

impl Rule {
    pub(crate) fn is_map(&self) -> bool {
        matches!(self.method, Method::Baseline | Method::Argmax)
    }

    pub(crate) fn apply(&self, probabilities: &Value) -> Option<Value> {
        let map = probabilities.as_object()?;
        let p: Vec<f64> = map.values().map(Value::as_f64).collect::<Option<_>>()?;
        let index = match self.method {
            Method::Threshold(t) => usize::from(probabilities["true"].as_f64()? < t),
            Method::Round => round_level(&p)?,
            Method::Baseline | Method::Argmax => crate::decision::argmax(&p),
        };
        let (key, probability) = map.iter().nth(index)?;
        Some(json!({
            "key": key, "index": index, "method": self.method.name(), "rule_id": self.rule_id,
            "rules_id": self.rules_id, "rules_sha256": self.rules_sha256, "probability": probability,
            "certification": if self.is_map() { "map" } else { "none" }, "experimental": true
        }))
    }
}

/// Compute floor(sum(i * p_i) + 1/2) exactly. Floating-point addition can cross a half even if the final
/// addition of 1/2 is avoided. Each binary64 is an integer times 2^-1074, including subnormals.
fn round_level(p: &[f64]) -> Option<usize> {
    if p.is_empty() || p.len() > MAX_CHOICE_OPTIONS {
        return None;
    }
    // Base 2^32. With at most 255 options, each bin needs at most 53 + 8 + 31 + 8 bits before carrying.
    let mut bins = [0_u128; 34];
    for (i, &v) in p.iter().enumerate() {
        if !(0.0..=1.0).contains(&v) {
            return None;
        }
        let bits = v.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as usize;
        let significand = bits & ((1 << 52) - 1) | (u64::from(exp != 0) << 52);
        let shift = exp.saturating_sub(1);
        bins[shift / 32] += (u128::from(significand) * i as u128) << (shift % 32);
    }
    let top = bins.into_iter().fold(0_u128, |carry, bin| bin + (carry >> 32));
    // The highest bin starts at bit 1056, leaving 18 fractional bits.
    Some((((top + (1 << 17)) >> 18) as usize).min(p.len() - 1))
}
