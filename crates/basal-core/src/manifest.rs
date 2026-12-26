//! Model directory manifest: architecture checks of `config.json`, the readout protocol of `basal.json`, the chat
//! template and per-type calibration. Anything this runtime does not implement is rejected instead of ignored.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};

use crate::calibration::{
    CalibrationProvenance, CalibrationSource, CompactArithmetic, Limits, ServedIdentity, VarLoopPoint, VarLoopSettings,
};
use crate::prompt::{ChatStyle, Lang, OptionOrders, PromptFormat, PromptLayout, CHAT_TEMPLATE, LETTERS, PREFILL};
use crate::request::QType;

mod u1;
pub use crate::calibration::gguf_content_sha256;
pub use u1::U1Gauge;

#[derive(Clone, Debug)]
pub struct LlamaConfig {
    pub num_layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub max_positions: usize,
    /// Whether attention/MLP projections carry biases (mini/4.5B do; max does not).
    pub bias: bool,
}

/// Limits on bidirectional attention, in tokens. The record counts the common prefix once.
#[derive(Clone, Copy, Debug)]
pub struct TwoWay {
    pub max_prompt: usize,
    pub max_record: usize,
}

impl Default for TwoWay {
    fn default() -> Self {
        Self { max_prompt: 4096, max_record: 8192 }
    }
}

impl TwoWay {
    /// Read the attention contract for backends that load without a full model manifest.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("basal.json");
        if !path.try_exists()? {
            return Ok(None);
        }
        Self::parse(&read_json(&path)?)
    }

    fn parse(basal: &Value) -> Result<Option<Self>> {
        ensure!(basal.is_object(), "basal.json must be an object");
        for key in ["prefix_bidir", "dual", "option_isolation"] {
            ensure!(
                matches!(basal.get(key), None | Some(Value::Null | Value::Bool(false))),
                "basal.json: {key} is not supported"
            );
        }
        ensure!(basal.get("bidir_layers").is_none_or(Value::is_null), "basal.json: bidir_layers is not supported");
        let mut limits = Self::default();
        let fields = match basal.get("two_way") {
            None | Some(Value::Null | Value::Bool(false)) => return Ok(None),
            Some(Value::Bool(true)) => return Ok(Some(limits)),
            Some(Value::Object(fields)) => fields,
            _ => bail!("basal.json: two_way must be a boolean or an object"),
        };
        for (key, value) in fields {
            let limit = match key.as_str() {
                "max_prompt" => &mut limits.max_prompt,
                "max_record" => &mut limits.max_record,
                _ => bail!("basal.json: unknown two_way field {key:?}"),
            };
            *limit = value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .with_context(|| format!("basal.json: two_way.{key} must be a positive integer"))?;
        }
        Ok(Some(limits))
    }
}

/// Compact, Edge and W8A16 plans can carry thresholds and decision rules selected before execution.
/// Compare the actual files and model profile, including when calibration was disabled.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompactPlan {
    dir: PathBuf,
    name: String,
    layout: PromptLayout,
    orders: OptionOrders,
    gguf_sha256: Option<String>,
    int8_w8a16: bool,
    calibration: Option<String>,
    unvalidated: bool,
    rules: Option<String>,
    execution: Option<String>,
    varloop: Option<VarLoopPoint>,
}

#[derive(Clone, Debug)]
pub struct ModelManifest {
    pub dir: PathBuf,
    pub name: String,
    pub version: String,
    pub config: crate::architecture::Architecture,
    pub chat_style: ChatStyle,
    pub two_way: Option<TwoWay>,
    pub temperatures: HashMap<QType, f64>,
    /// CALIBRATION.json `thresholds` (certified confidence per target error, keyed by Python `str()` of the target).
    pub thresholds: Map<String, Value>,
    /// CALIBRATION.json conformal.levels, keyed like thresholds. Unvalidated calibrations supply neither.
    pub(crate) conformal_levels: Map<String, Value>,
    pub(crate) rules: Option<std::sync::Arc<crate::rules::RuleFile>>,
    pub bos_token: String,
    pub prompt_format: PromptFormat,
    pub layout: PromptLayout,
    pub calibration_provenance: CalibrationProvenance,
    varloop: Option<VarLoopPoint>,
    /// Max and Expert Compact use fused BF16 even when no override is set.
    pub(crate) fused_u1_default: bool,
    /// Identity of the resolved numerical plan, set by the application when loading a backend.
    pub execution_plan_sha256: Option<String>,
    pub orders: OptionOrders,
    pub temperature_buckets: HashMap<QType, Vec<TemperatureBucket>>,
    /// Calibration fallback rules keyed by upstream label_set_id.
    pub multi_calibration: Map<String, Value>,
    /// Why temperatures are usable but certificates and fitted fallbacks are unavailable.
    pub calibration_unvalidated: Option<String>,
    /// A diagnostic fit cannot supply any thresholds until the backend confirms its arithmetic.
    pending_compact: Option<Box<Limits>>,
    calibration_prompt: PromptFormat,
    int8_w8a16: bool,
}

#[derive(Clone, Debug)]
pub struct TemperatureBucket {
    pub lo: usize,
    pub hi: usize,
    pub temperature: f64,
}

/// Additional serving settings. Existing loaders use these defaults and honor basal.json's layout.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelLoadOptions<'a> {
    pub orders: Option<&'a str>,
    pub layout: Option<PromptLayout>,
    pub calibration: CalibrationSource<'a>,
    pub strict_calibration: bool,
    /// Select the FP8 temperature file for dense Cortex as well as Cortex Edge.
    pub row_fp8: bool,
    /// Request fused U1 on Cortex Edge and Ultra Compact. Max and Expert Compact already require it.
    pub fused_u1: bool,
    /// Number of leading Gemma layers with MLP or expert weights on the host.
    pub gemma_host_layers: usize,
    /// External weights for the two-way Gemma Edge runtime. The directory supplies metadata only.
    pub edge_gguf: Option<&'a Path>,
    /// Resolved Mini int8 mode with host table offload and BF16 activations.
    pub int8_w8a16: bool,
    /// When unavailable here, the application must call `calibration_provenance.check_identity` later.
    pub served_identity: Option<ServedIdentity<'a>>,
}

impl ModelLoadOptions<'_> {
    fn validate_gemma_mode(self, config: &crate::architecture::Architecture, two_way: Option<TwoWay>) -> Result<()> {
        if self.edge_gguf.is_none() && !self.int8_w8a16 {
            return Ok(());
        }
        ensure!(self.edge_gguf.is_none() || !self.int8_w8a16, "Gemma Edge and int8_w8a16 are mutually exclusive");
        ensure!(
            !self.row_fp8 && !self.fused_u1 && self.gemma_host_layers == 0,
            "Gemma Edge and int8_w8a16 do not support FP8, fused U1 or host layers"
        );
        ensure!(two_way.is_some(), "use the base Gemma model metadata with two_way in basal.json");
        let crate::architecture::Architecture::Gemma4(cfg) = config else {
            bail!("Edge and int8_w8a16 require Gemma 4");
        };
        let shape = (cfg.hidden, cfg.layers.len());
        ensure!(
            !cfg.unified
                && !cfg.text_only
                && cfg.moe.is_none()
                && (shape == (2560, 42) || (self.edge_gguf.is_some() && shape == (1536, 35))),
            "Gemma Edge requires Omni Nano or Mini, int8_w8a16 requires Omni Mini"
        );
        if let Some(path) = self.edge_gguf {
            ensure!(
                two_way.is_some_and(|limits| limits.max_prompt <= 4096),
                "Edge requires two_way.max_prompt <= 4096"
            );
            let metadata = path.metadata().with_context(|| format!("checking GGUF {}", path.display()))?;
            ensure!(metadata.is_file(), "--gguf requires a regular file");
        }
        Ok(())
    }
}

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&s).with_context(|| format!("parsing {}", path.display()))
}

/// VarLoop settings are shared between the execution path and calibration.
pub(crate) fn read_varloop_json(path: &Path) -> Result<Value> {
    let len = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?.len();
    ensure!(len <= 1 << 20, "{} exceeds 1 MiB", path.display());
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    read_distinct(&bytes).with_context(|| format!("parsing {}", path.display()))
}

/// serde_json::Value overwrites repeated object keys. Check them before interpreting calibration and rules
/// files, including arbitrary metadata nested in arrays. Leave decoding of arbitrary-precision numbers to Value.
pub(crate) fn read_distinct(bytes: &[u8]) -> Result<Value> {
    validate_unique_keys(bytes)?;
    Ok(serde_json::from_slice(bytes)?)
}

/// Check the original JSON for repeated object keys at any depth, without building a value tree.
/// The error includes the repeated key, which may contain private data in an external request.
pub fn validate_unique_keys(bytes: &[u8]) -> serde_json::Result<()> {
    use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};

    struct Distinct;
    impl<'de> Deserialize<'de> for Distinct {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_any(Distinct)
        }
    }

    impl<'de> Visitor<'de> for Distinct {
        type Value = Self;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("JSON with unique object keys")
        }
        fn visit_unit<E>(self) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_bool<E>(self, _: bool) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_i64<E>(self, _: i64) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_u64<E>(self, _: u64) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_f64<E>(self, _: f64) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_str<E>(self, _: &str) -> Result<Self, E> {
            Ok(self)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
            while seq.next_element::<Self>()?.is_some() {}
            Ok(self)
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
            let mut keys = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if keys.contains(&key) {
                    return Err(A::Error::custom(format!("duplicate key {key:?}")));
                }
                keys.insert(key);
                map.next_value::<Self>()?;
            }
            Ok(self)
        }
    }

    serde_json::from_slice::<Distinct>(bytes).map(|_| ())
}

fn usize_of(cfg: &Value, key: &str) -> Result<usize> {
    cfg.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("config.json: missing integer {key}"))
}

fn f64_of(v: Option<&Value>, what: &str) -> Result<f64> {
    v.and_then(|x| x.as_f64()).with_context(|| format!("missing number {what}"))
}

pub fn parse_config(cfg: &Value) -> Result<LlamaConfig> {
    let expect = |key: &str, want: Value| -> Result<()> {
        let got = cfg.get(key).cloned().unwrap_or(Value::Null);
        ensure!(got == want, "config.json: {key} = {got}, this runtime implements {want}");
        Ok(())
    };
    expect("model_type", "llama".into())?;
    expect("architectures", serde_json::json!(["LlamaForCausalLM"]))?;
    let bias = cfg.get("attention_bias").and_then(Value::as_bool).context("config.json: attention_bias")?;
    ensure!(
        cfg.get("mlp_bias").and_then(Value::as_bool) == Some(bias),
        "config.json: attention_bias and mlp_bias differ (not implemented)"
    );
    expect("hidden_act", "silu".into())?;
    expect("tie_word_embeddings", false.into())?;
    if let Some(tp) = cfg.get("pretraining_tp") {
        ensure!(tp.as_u64() == Some(1), "config.json: pretraining_tp {tp} not supported");
    }
    if cfg.get("rope_scaling").is_some_and(|v| !v.is_null()) {
        bail!("config.json: rope_scaling is not supported");
    }
    // transformers 5 keeps rope_theta inside rope_parameters; a top-level value or a default of 10000 would be wrong.
    let rope = cfg.get("rope_parameters").context("config.json: rope_parameters missing")?;
    ensure!(
        rope.get("rope_type").and_then(Value::as_str).unwrap_or("default") == "default",
        "config.json: only default RoPE is supported, got {rope}"
    );
    let rope_theta = f64_of(rope.get("rope_theta"), "rope_parameters.rope_theta")?;
    let c = LlamaConfig {
        num_layers: usize_of(cfg, "num_hidden_layers")?,
        hidden: usize_of(cfg, "hidden_size")?,
        intermediate: usize_of(cfg, "intermediate_size")?,
        heads: usize_of(cfg, "num_attention_heads")?,
        kv_heads: usize_of(cfg, "num_key_value_heads")?,
        head_dim: usize_of(cfg, "head_dim")?,
        vocab: usize_of(cfg, "vocab_size")?,
        rms_eps: f64_of(cfg.get("rms_norm_eps"), "rms_norm_eps")?,
        rope_theta,
        max_positions: usize_of(cfg, "max_position_embeddings")?,
        bias,
    };
    ensure!(
        [c.num_layers, c.hidden, c.intermediate, c.heads, c.kv_heads, c.head_dim, c.vocab, c.max_positions]
            .iter()
            .all(|n| *n > 0),
        "config.json: model dimensions must be positive"
    );
    ensure!(
        c.rms_eps.is_finite() && c.rms_eps > 0.0 && c.rope_theta.is_finite() && c.rope_theta > 0.0,
        "config.json: RMS epsilon and RoPE theta must be positive and finite"
    );
    ensure!(c.heads.checked_mul(c.head_dim) == Some(c.hidden), "heads * head_dim != hidden");
    ensure!(c.heads.is_multiple_of(c.kv_heads), "heads not divisible by kv heads");
    ensure!(c.head_dim.is_multiple_of(2), "odd head_dim");
    Ok(c)
}

const PLAIN_TYPES: [QType; 3] = [QType::Choice, QType::Noul, QType::Score];

impl ModelManifest {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_orders(dir, None)
    }

    /// Select a trained protocol and calibration matching the served option-order policy.
    pub fn load_with_orders(dir: &Path, orders: Option<&str>) -> Result<Self> {
        Self::load_with_options(dir, ModelLoadOptions { orders, ..Default::default() })
    }

    pub fn load_with_options(dir: &Path, options: ModelLoadOptions<'_>) -> Result<Self> {
        Self::load_with_varloop(dir, options, VarLoopSettings::default())
    }

    /// Resolve Cortex execution settings and calibration together. Pass the resulting
    /// [operating point](Self::varloop) to the backend loading the same checkpoint.
    pub fn load_with_varloop(dir: &Path, options: ModelLoadOptions<'_>, settings: VarLoopSettings) -> Result<Self> {
        Self::load_readout(dir, options, false, settings)
    }

    /// The separately pinned thinking checkpoint uses a dedicated calibration and canonical order-one readout.
    /// No calibration from the base model is inherited if the P2 file is missing.
    pub fn load_thinking(dir: &Path, calibration: CalibrationSource<'_>) -> Result<Self> {
        let path =
            dir.parent().context("missing base directory of thinking checkpoint")?.join("CALIBRATION.think.json");
        let calibration = match calibration {
            CalibrationSource::Automatic if path.try_exists()? => CalibrationSource::File(&path),
            CalibrationSource::Automatic => CalibrationSource::Off,
            source => source,
        };
        let options = ModelLoadOptions {
            orders: Some("1"),
            layout: Some(PromptLayout::Canonical),
            calibration,
            ..Default::default()
        };
        Self::load_readout(dir, options, true, VarLoopSettings::default())
    }

    fn load_readout(
        dir: &Path,
        options: ModelLoadOptions<'_>,
        thinking: bool,
        settings: VarLoopSettings,
    ) -> Result<Self> {
        let cfg = read_json(&dir.join("config.json"))?;
        let config = crate::architecture::Architecture::parse(&cfg)?;
        if options.edge_gguf.is_some() {
            // Edge implements the two_way prompt contract on a causal checkpoint.
            // A checkpoint with inherently non-causal text attention needs another forward.
            for section in [&cfg, &cfg["text_config"]] {
                ensure!(
                    section["is_causal"] != false
                        && section["use_bidirectional_attention"] != true
                        && section["use_bidirectional_attention"] != "all",
                    "Edge requires a causal text checkpoint"
                );
            }
        }
        let mut chat_style = match &config {
            crate::architecture::Architecture::Llama(_) => ChatStyle::Llama,
            crate::architecture::Architecture::Gemma4(_) => ChatStyle::Gemma4,
            crate::architecture::Architecture::Qwen35(_) => ChatStyle::Qwen35,
        };
        let basal = read_json(&dir.join("basal.json"))?;
        let two_way = TwoWay::parse(&basal)?;
        ensure!(two_way.is_none() || chat_style != ChatStyle::Qwen35, "Qwen3.5 does not support two-way attention");
        let prompt_format = match basal.get("prompt") {
            None => PromptFormat::One,
            Some(v) => PromptFormat::parse(v.as_u64().context("basal.json: prompt must be an integer")?)?,
        };
        let orders = options
            .orders
            .map(OptionOrders::parse)
            .transpose()?
            .unwrap_or_else(|| OptionOrders::default_for(prompt_format));
        let model_layout = basal
            .get("layout")
            .map(|v| {
                PromptLayout::parse(v.as_str().context("basal.json: layout must be a string")?)
                    .map_err(anyhow::Error::from)
            })
            .transpose()?
            .unwrap_or_default();
        let layout = options.layout.unwrap_or(model_layout);
        layout.validate(prompt_format)?;
        let ro = basal.get("readout").context("basal.json: readout missing")?;
        ensure!(ro.get("prefill").and_then(Value::as_str) == Some(PREFILL), "basal.json: prefill differs");
        match prompt_format {
            PromptFormat::One => {
                ensure!(
                    ro.get("kind").and_then(Value::as_str) == Some("letter logits"),
                    "basal.json: unsupported readout kind"
                );
                ensure!(
                    ro.get("letters").and_then(Value::as_str) == Some(LETTERS),
                    "basal.json: letters differ from {LETTERS}"
                );
                match ro.get("templates") {
                    Some(Value::String(s)) => {
                        ensure!(s == "basal-1.0 (unchanged prompt contract)", "basal.json: unsupported templates {s:?}")
                    }
                    _ => {
                        for lang in [Lang::Pl, Lang::En] {
                            let t = prompt_format.template(lang);
                            let j = ro
                                .pointer(&format!("/templates/{lang}"))
                                .with_context(|| format!("basal.json: template {lang}"))?;
                            ensure!(
                                j.get("system").and_then(Value::as_str) == Some(t.system)
                                    && j.get("user").and_then(Value::as_str) == Some(t.user),
                                "basal.json: {lang} template differs from the implemented prompt"
                            );
                        }
                    }
                }
            }
            PromptFormat::Two => {
                ensure!(
                    ro.get("kind").and_then(Value::as_str) == Some("code logits"),
                    "basal.json: format 2 requires code logits"
                );
                ensure!(
                    ro.get("codes").and_then(Value::as_u64) == Some(255),
                    "basal.json: format 2 requires 255 codes"
                );
            }
        }
        let tmpl = std::fs::read_to_string(dir.join("chat_template.jinja")).context("chat_template.jinja")?;
        match chat_style {
            ChatStyle::Qwen35 => {
                use sha2::{Digest, Sha256};
                ensure!(
                    format!("{:x}", Sha256::digest(tmpl.as_bytes()))
                        == "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
                    "unsupported Qwen3.5 chat template"
                );
                ensure!(prompt_format == PromptFormat::Two, "Qwen3.5 Basal needs prompt format 2");
            }
            ChatStyle::Llama => {
                ensure!(tmpl == CHAT_TEMPLATE, "chat_template.jinja differs from the implemented template")
            }
            ChatStyle::Gemma4 | ChatStyle::Gemma4Unified => {
                use sha2::{Digest, Sha256};
                let hash = format!("{:x}", Sha256::digest(tmpl.as_bytes()));
                ensure!(
                    matches!(
                        hash.as_str(),
                        "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5"
                            | "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
                    ),
                    "unsupported Gemma chat template"
                );
                // Renderer grammar follows the validated template, independently of the decoder architecture.
                // Ultra uses the same closed thought prefill as Unified; the older E4B template does not.
                chat_style = if hash == "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4" {
                    ChatStyle::Gemma4Unified
                } else {
                    ChatStyle::Gemma4
                };
                ensure!(prompt_format == PromptFormat::Two, "Gemma Basal needs prompt format 2");
            }
        }
        let tcfg = read_json(&dir.join("tokenizer_config.json"))?;
        let bos_token = if chat_style == ChatStyle::Qwen35 {
            ensure!(tcfg.get("bos_token").is_none_or(Value::is_null), "Qwen3.5 expects no BOS token");
            String::new()
        } else {
            tcfg.get("bos_token").and_then(Value::as_str).context("tokenizer_config.json: bos_token")?.to_string()
        };
        if two_way.is_some() {
            let (class, bos) =
                if chat_style == ChatStyle::Llama { ("LlamaTokenizer", "<s>") } else { ("GemmaTokenizer", "<bos>") };
            ensure!(
                tcfg.get("tokenizer_class").is_none_or(|value| value == class) && bos_token == bos,
                "tokenizer_config.json: expected {class} with BOS {bos}"
            );
        }
        let name = basal.get("name").and_then(Value::as_str).context("basal.json: name")?;
        options.validate_gemma_mode(&config, two_way)?;
        let cortex = name.starts_with("basal-cortex-");
        ensure!(settings == VarLoopSettings::default() || cortex, "VarLoop options require a Cortex checkpoint");
        if cortex {
            ensure!(
                two_way.is_some() && dir.join("varloop.json").is_file(),
                "Cortex requires two_way and varloop.json"
            );
        } else {
            ensure!(
                crate::calibration::VarLoopController::detect(dir)?.is_none(),
                "VarLoop controllers require a Cortex checkpoint"
            );
        }
        let required = cortex && (name.ends_with("-edge") || name.ends_with("-compact"));
        let gauge = match &config {
            crate::architecture::Architecture::Gemma4(cfg) if two_way.is_some() => U1Gauge::load(dir, cfg)?,
            _ => None,
        };
        ensure!(!required || gauge.is_some(), "Cortex Edge or Compact requires u1a16_gauge_meta.json");
        if let Some(gauge) = &gauge {
            ensure!(gauge.name() == name, "U1 metadata does not match the Cortex checkpoint");
            ensure!(options.gemma_host_layers <= config.num_layers(), "gemma_host_layers exceeds the layer count");
            ensure!(
                !gauge.packed_experts() || options.gemma_host_layers == 0,
                "Expert Compact requires all experts on CUDA, use gemma_host_layers=0"
            );
        }
        if options.row_fp8 {
            ensure!(
                cortex && gauge.as_ref().is_none_or(|v| !v.physical_compact()),
                "row FP8 requires Cortex without physical Compact"
            );
        }
        ensure!(!options.fused_u1 || (cortex && gauge.is_some()), "fused U1 requires Edge or Compact");
        let profile = if thinking {
            crate::calibration::Profile::thinking(name)
        } else {
            let model = options.served_identity.map_or(name, |identity| identity.model);
            let llama_graph = two_way.is_some() && chat_style == ChatStyle::Llama;
            let moe = matches!(&config, crate::architecture::Architecture::Gemma4(cfg) if cfg.moe.is_some());
            let u1_host_mlp_layers: &[usize] = match &gauge {
                // MoE offloads the experts only. Its shared U1 MLP stays on CUDA.
                Some(gauge) if options.gemma_host_layers > 0 && !moe => {
                    let layers = gauge.u1_layers();
                    &layers[..layers.partition_point(|&i| i < options.gemma_host_layers)]
                }
                _ => &[],
            };
            let point = if dir.join("varloop.json").try_exists()? {
                ensure!(
                    options.edge_gguf.is_none() && !options.int8_w8a16,
                    "Gemma Edge and W8A16 do not support VarLoop"
                );
                Some(settings.resolve(dir, gauge.as_ref(), moe)?)
            } else {
                None
            };
            crate::calibration::Profile::new(model, llama_graph, options, gauge.as_ref(), u1_host_mlp_layers, point)
        };
        let (mut calibration, calibration_provenance, mut calibration_unvalidated) =
            crate::calibration::load(dir, options, layout, orders, &profile)?;
        let calibration_prompt = match calibration.get("prompt") {
            None => prompt_format,
            Some(v) => PromptFormat::parse(v.as_u64().context("CALIBRATION.json: prompt must be an integer")?)?,
        };
        ensure!(calibration_prompt == prompt_format, "calibration was fitted for another prompt format");
        let mut temperatures = HashMap::new();
        let mut temperature_buckets = HashMap::new();
        let temperature = |v: &Value| -> Result<f64> {
            let t = crate::calibration::number(v).context("calibration temperature must be a number")?;
            ensure!(t.is_finite() && t > 0.0, "calibration temperature must be positive and finite");
            Ok(t)
        };
        if let Some(value) = calibration.get("temperature_per_prim").filter(|v| !v.is_null()) {
            for (k, v) in value.as_object().context("temperature_per_prim must be an object")? {
                if let Some(kind) = QType::parse(k) {
                    temperatures.insert(kind, temperature(v).with_context(|| format!("temperature_per_prim.{k}"))?);
                }
            }
        }
        if let Some(value) = calibration.get("temperature_per_bucket").filter(|v| !v.is_null()) {
            for (k, buckets) in value.as_object().context("temperature_per_bucket must be an object")? {
                let kind = QType::parse(k);
                let mut parsed = Vec::new();
                for (key, v) in buckets.as_object().context("calibration buckets must be an object")? {
                    let (lo, hi) = key.split_once('-').with_context(|| format!("bad calibration bucket {key:?}"))?;
                    ensure!(
                        !lo.is_empty() && !hi.is_empty() && lo.bytes().chain(hi.bytes()).all(|x| x.is_ascii_digit()),
                        "bad calibration bucket {key:?}"
                    );
                    let (lo, hi) = (lo.parse::<usize>()?, hi.parse::<usize>()?);
                    ensure!(lo <= hi, "bad calibration bucket {key:?}");
                    if kind.is_some() {
                        parsed.push(TemperatureBucket {
                            lo,
                            hi,
                            temperature: temperature(v).with_context(|| format!("temperature_per_bucket.{k}.{key}"))?,
                        });
                    }
                }
                if let Some(kind) = kind {
                    temperature_buckets.insert(kind, parsed);
                }
            }
        }
        let limits = Limits::take(&mut calibration).context("invalid calibration limits")?;
        let (limits, pending_compact) = if calibration_unvalidated.is_some() {
            (Limits::default(), None)
        } else if calibration_provenance.fitted_compact != CompactArithmetic::PUBLISHED {
            calibration_unvalidated = Some("Compact calibration awaits backend arithmetic verification".into());
            (Limits::default(), Some(Box::new(limits)))
        } else {
            (limits, None)
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            name: name.to_string(),
            version: basal.get("version").and_then(Value::as_str).unwrap_or("").to_string(),
            config,
            chat_style,
            two_way,
            temperatures,
            thresholds: limits.thresholds,
            conformal_levels: limits.levels,
            rules: None,
            bos_token,
            prompt_format,
            layout,
            calibration_provenance,
            varloop: profile.varloop,
            fused_u1_default: profile.fused_u1_default,
            execution_plan_sha256: None,
            orders,
            temperature_buckets,
            multi_calibration: limits.multi,
            calibration_unvalidated,
            pending_compact,
            calibration_prompt,
            int8_w8a16: options.int8_w8a16,
        })
    }

    /// The operating point used to validate calibration. Reload the manifest to change it.
    pub fn varloop(&self) -> Option<&VarLoopPoint> {
        self.varloop.as_ref()
    }

    /// The same fields bind decision rules and describe the model in `/v1/models`.
    pub fn varloop_signature(&self) -> [(&'static str, Value); 4] {
        let point = self.varloop();
        let omega = point.map(|p| p.contrast_omega).filter(|&w| w > 0.0);
        [
            ("varloop_passes", point.map(|p| p.passes).into()),
            ("varloop_exit_tau", point.and_then(|p| p.exit_tau).into()),
            ("varloop_contrast_omega", omega.into()),
            ("varloop_options", point.map(|p| p.options.clone()).unwrap_or_default()),
        ]
    }

    /// External GGUF execution, distinct from Cortex Edge with native U1 projections.
    pub fn is_edge(&self) -> bool {
        self.calibration_provenance.edge_gguf.is_some()
    }

    /// Native Mini weights quantized at load time with table offload enabled.
    pub fn is_int8_w8a16(&self) -> bool {
        self.int8_w8a16
    }

    // A different weight source or quantization invalidates the entire serving identity, even with
    // calibration disabled. Never run a native checkpoint with a GGUF manifest or vice versa.
    pub(crate) fn check_weight_mode(&self, execution: &Value) -> Result<()> {
        ensure!(self.is_edge() == (execution["backend"] == "edge"), "Edge backend and GGUF manifest must match");
        ensure!(
            self.is_int8_w8a16() == (execution["quantization"] == "int8_w8a16"),
            "int8_w8a16 backend and manifest must match"
        );
        if self.is_edge() {
            let expected = self.model_content_sha256()?.context("missing GGUF identity")?;
            ensure!(
                execution["model_content_sha256"].as_str() == Some(expected.as_str()),
                "Edge backend loaded a different GGUF"
            );
        }
        if self.is_int8_w8a16() {
            ensure!(
                execution["backend"] == "cuda"
                    && execution["table_offload"] == true
                    && execution["precision"] == "Bf16",
                "int8_w8a16 requires CUDA with table offload and BF16 activations"
            );
        }
        Ok(())
    }

    fn matches_projections(&self, execution: &Value) -> bool {
        let native = self.varloop.as_ref().map(|point| &point.options["basal_rs"]);
        if native.and_then(|mode| mode.get("u1_host_mlp_layers")) != execution.get("u1_host_mlp_layers") {
            return false;
        }
        if self.fused_u1_default {
            let projections = (execution["backend"] == "cuda" && execution["u1_gemm"] == "fused")
                || (execution["backend"] == "metal" && CompactArithmetic::read(execution).is_some());
            return projections
                && execution["precision"] == "Bf16"
                && execution["gemma_fp8"].is_null()
                && self.varloop.as_ref().is_some_and(|point| point.matches_compact_runtime(execution));
        }
        native.is_some_and(|mode| mode["row_fp8"] == true) == (execution["gemma_fp8"] == "row")
            && native.is_some_and(|mode| mode["fused_u1"] == true) == (execution["u1_gemm"] == "fused")
    }

    pub(crate) fn compact_plan(&self) -> Option<Box<CompactPlan>> {
        (self.fused_u1_default || self.is_edge() || self.is_int8_w8a16()).then(|| {
            Box::new(CompactPlan {
                dir: self.dir.clone(),
                name: self.name.clone(),
                layout: self.layout,
                orders: self.orders,
                gguf_sha256: self.calibration_provenance.cached_gguf_sha256(),
                int8_w8a16: self.int8_w8a16,
                calibration: self.calibration_provenance.content_sha256.clone(),
                unvalidated: self.calibration_unvalidated.is_some(),
                rules: self.rules.as_ref().map(|rules| rules.sha256.clone()),
                execution: self.execution_plan_sha256.clone(),
                varloop: self.varloop.clone(),
            })
        })
    }

    /// Compare the advertised operating point with the backend's effective mode.
    pub fn matches_projection_mode(&self, execution: &Value) -> bool {
        if self.check_weight_mode(execution).is_err() || !self.matches_projections(execution) {
            return false;
        }
        if !self.fused_u1_default {
            return true;
        }
        let advertised = self.varloop.as_ref().and_then(|point| CompactArithmetic::read(&point.options["basal_rs"]));
        CompactArithmetic::read(execution) == Some(advertised.unwrap_or(CompactArithmetic::PUBLISHED))
    }

    pub(crate) fn bind_projection_mode(&mut self, execution: &Value) -> Result<()> {
        self.check_weight_mode(execution)?;
        ensure!(
            !self.fused_u1_default || self.rules.is_none() || self.matches_projection_mode(execution),
            "Compact decision rules were bound to a different execution mode"
        );
        let mut compatible = self.matches_projections(execution);
        if self.fused_u1_default && compatible {
            // Advertise the actual operating point even during an uncalibrated fit or a fork.
            let actual = CompactArithmetic::read(execution);
            if let Some(actual) = actual {
                let point = self.varloop.as_mut().context("missing Compact VarLoop operating point")?;
                actual.record(point)?;
            }
            compatible = actual == Some(self.calibration_provenance.fitted_compact);
        }
        if let Some(limits) = self.pending_compact.take() {
            self.calibration_unvalidated = None;
            if compatible {
                self.thresholds = limits.thresholds;
                self.conformal_levels = limits.levels;
                self.multi_calibration = limits.multi;
            }
        }
        if !compatible && self.calibration_provenance.content_sha256.is_some() && self.calibration_unvalidated.is_none()
        {
            ensure!(
                !self.calibration_provenance.strict,
                "the supplied calibration does not certify this backend and projection mode"
            );
            self.invalidate_limits("uncertified backend or projection mode, only temperatures retained");
        }
        Ok(())
    }

    /// Read and cache the current checkpoint or GGUF identity. Call during startup, before serving requests.
    pub fn model_content_id(&self) -> Result<Option<String>> {
        self.calibration_provenance.model_content_id(&self.dir)
    }

    /// Full checkpoint identity for on-disk caches. Calibration uses the upstream 16-digit prefix.
    pub fn model_content_sha256(&self) -> Result<Option<String>> {
        self.calibration_provenance.model_content_sha256(&self.dir)
    }

    pub fn temperature(&self, t: QType) -> f64 {
        self.temperatures.get(&t).copied().unwrap_or(1.0)
    }

    pub fn temperature_for(&self, t: QType, options: usize) -> f64 {
        self.temperature_buckets
            .get(&t)
            .and_then(|xs| xs.iter().find(|b| b.lo <= options && options <= b.hi))
            .map_or_else(|| self.temperature(t), |b| b.temperature)
    }

    /// A different execution profile can retain temperatures but must not reuse fitted limits.
    pub fn invalidate_limits(&mut self, reason: &str) {
        if self.pending_compact.take().is_some() {
            self.calibration_unvalidated = None;
        }
        self.thresholds.clear();
        self.conformal_levels.clear();
        self.multi_calibration.clear();
        self.calibration_unvalidated.get_or_insert_with(|| reason.to_owned());
    }

    pub fn has_calibration(&self) -> bool {
        !self.temperatures.is_empty() || !self.temperature_buckets.is_empty()
    }

    /// Format-1 files predating per-type certificates retain their pooled certificate; format 2 never does.
    pub fn certified(&self, target: &str, kind: QType) -> Option<f64> {
        let entry = self
            .thresholds
            .get(target)
            .or_else(|| self.thresholds.get(&crate::pyjson::float_repr(target.trim().parse().ok()?)))?;
        let value = if entry.get("per_type").is_none() && self.calibration_prompt == PromptFormat::One {
            entry.get("confidence")
        } else {
            entry["per_type"][kind.as_str()].get("confidence")
        };
        value.and_then(Value::as_f64).filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
    }

    /// Certified confidence by target and primitive. Omit targets without a single certificate.
    pub fn certified_table(&self) -> Value {
        let mut table = Map::new();
        for key in self.thresholds.keys() {
            let mut row = Map::new();
            for kind in PLAIN_TYPES {
                if let Some(t) = self.certified(key, kind) {
                    row.insert(kind.as_str().into(), t.into());
                }
            }
            if !row.is_empty() {
                table.insert(key.clone(), Value::Object(row));
            }
        }
        Value::Object(table)
    }

    pub fn max_error_targets(&self) -> Vec<f64> {
        sorted_levels(
            self.thresholds
                .keys()
                .filter(|key| PLAIN_TYPES.into_iter().any(|kind| self.certified(key, kind).is_some())),
        )
    }

    pub fn coverage_levels(&self) -> Vec<f64> {
        sorted_levels(self.conformal_levels.keys())
    }
}

fn sorted_levels<'a>(keys: impl Iterator<Item = &'a String>) -> Vec<f64> {
    let mut levels: Vec<_> = keys.filter_map(|k| k.parse().ok()).collect();
    levels.sort_by(f64::total_cmp);
    levels
}
