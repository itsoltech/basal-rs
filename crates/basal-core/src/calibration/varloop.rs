//! Resolve one Cortex operating point for the backend and its calibration.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use crate::manifest::{read_json, read_varloop_json, U1Gauge};

/// Optional recurrent controller weights. Upstream selects V7 before V6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarLoopController {
    V6,
    V7,
}

impl VarLoopController {
    pub const fn file(self) -> &'static str {
        match self {
            Self::V6 => "v6_controller.safetensors",
            Self::V7 => "v7_controller.safetensors",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::V6 => "v6",
            Self::V7 => "v7",
        }
    }

    pub fn detect(dir: &Path) -> Result<Option<Self>> {
        for kind in [Self::V7, Self::V6] {
            let path = dir.join(kind.file());
            match path.symlink_metadata() {
                Ok(_) => {
                    ensure!(path.is_file(), "missing or invalid {}", kind.file());
                    return Ok(Some(kind));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e).context("checking VarLoop controller"),
            }
        }
        Ok(None)
    }
}

/// Effective graph settings for one unpadded Cortex prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VarLoopRuntime {
    pub workset: bool,
    pub workset_min_len: usize,
    pub suffix: usize,
    pub top_k: usize,
    pub p1_conf_guard: f64,
    pub postcoda_clean_cd: f64,
    pub coda_lens: bool,
    pub compact: bool,
}

impl VarLoopRuntime {
    fn resolve(gauge: Option<&U1Gauge>, controlled: bool, moe: bool, tau: Option<f64>, probe: bool) -> Self {
        let coda_lens = tau.is_some() && !probe;
        let compact = gauge.is_some_and(U1Gauge::physical_compact);
        let overrides = gauge.filter(|_| compact || !controlled).map(|g| &g.meta);
        let p1_conf_guard = overrides.and_then(|m| m.p1_conf_guard).unwrap_or(if controlled { 0.95 } else { 0.0 });
        let postcoda_clean_cd =
            overrides.and_then(|m| m.postcoda_clean_cd).unwrap_or(if controlled { 0.10 } else { 0.0 });
        let workset = overrides.and_then(|m| m.workset).unwrap_or(controlled) && !moe && !coda_lens;
        let mut workset_min_len = overrides.map_or(0, |m| m.workset_min_len);
        // The fixed-pass Compact graph bypasses the minimum when neither exit is active.
        if compact && tau.is_none() && p1_conf_guard == 0.0 {
            workset_min_len = 0;
        }
        let (suffix, top_k) = if controlled { (256, 256) } else { (192, 128) };
        Self { workset, workset_min_len, suffix, top_k, p1_conf_guard, postcoda_clean_cd, coda_lens, compact }
    }

    fn options(self, gauge: Option<&U1Gauge>, controlled: bool) -> Value {
        if gauge.is_none() && !controlled {
            return Value::Null;
        }
        let mut options = serde_json::json!({
            "workset": self.workset,
            "postcoda_clean_cd": self.postcoda_clean_cd,
            "p1_conf_guard": self.p1_conf_guard,
            "u1_a16_layers": gauge.map(U1Gauge::spec),
            "u1_a16_embed": gauge.is_some_and(U1Gauge::u1_embed),
            "fp8_experts": !controlled && gauge.is_some_and(|g| g.meta.fp8_experts),
            "fast_kernels": gauge.is_some_and(|g| g.meta.fast_kernels),
            "skip_pad": gauge.is_some_and(|g| g.meta.skip_pad),
        });
        if let Some(format) = gauge.and_then(|g| g.meta.expert_format.as_deref()) {
            options["expert_format"] = format.into();
        }
        if self.workset {
            options["workset_v2"] = true.into();
            options["workset_suffix"] = self.suffix.into();
            options["workset_topk"] = self.top_k.into();
            options["workset_coda"] = false.into();
        }
        options
    }
}

/// Explicit override of the pre-coda gate. An omitted setting inherits the checkpoint threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VarLoopExit {
    Off,
    Threshold(f64),
}

impl std::str::FromStr for VarLoopExit {
    type Err = &'static str;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("off") {
            return Ok(Self::Off);
        }
        s.parse::<f64>()
            .ok()
            .filter(|v| (0.0..=1.0).contains(v))
            .map(Self::Threshold)
            .ok_or("expected off or a finite VarLoop threshold in [0, 1]")
    }
}

/// Optional Cortex operating parameters. Resolve them before selecting calibration, even for an uncalibrated fit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VarLoopSettings {
    pub passes: Option<u64>,
    pub exit_tau: Option<VarLoopExit>,
    pub contrast_omega: Option<f64>,
}

impl VarLoopSettings {
    /// Check the requested values independently of the checkpoint.
    pub fn validate(self) -> Result<()> {
        if let Some(n) = self.passes {
            ensure!((1..=4).contains(&n), "varloop_passes must be in 1..=4");
        }
        if let Some(VarLoopExit::Threshold(tau)) = self.exit_tau {
            ensure!((0.0..=1.0).contains(&tau), "varloop_exit_tau must be in [0, 1] or off");
        }
        if let Some(omega) = self.contrast_omega {
            ensure!(omega.is_finite() && omega >= 0.0, "varloop_contrast_omega must be finite and nonnegative");
        }
        Ok(())
    }

    /// Check model limits and required sidecars without opening tensors or hashing the checkpoint.
    pub fn check_checkpoint(self, dir: &Path) -> Result<()> {
        let basal = read_json(&dir.join("basal.json"))?;
        ensure!(
            basal["name"].as_str().is_some_and(|name| name.starts_with("basal-cortex-")),
            "VarLoop options require a Cortex checkpoint"
        );
        let point = self.resolve(dir, None, false)?;
        if point.passes > 1 {
            let check = |file: &str| -> Result<()> {
                let meta = dir.join(file).metadata().with_context(|| format!("checking {file}"))?;
                ensure!(meta.is_file(), "expected a file for {file}");
                Ok(())
            };
            check("varloop_gates.safetensors")?;
            check("pass2_lora.json")?;
            check("pass2_lora.safetensors")?;
            if point.exit_tau.is_some() && !point.runtime.coda_lens {
                check("core_gate_head.json")?;
                check("core_gate_head.safetensors")?;
            }
        }
        Ok(())
    }

    pub(crate) fn resolve(self, dir: &Path, gauge: Option<&U1Gauge>, moe: bool) -> Result<VarLoopPoint> {
        self.validate()?;
        let controller = VarLoopController::detect(dir)?;
        let controlled = controller.is_some();
        let config = read_varloop_json(&dir.join("varloop.json"))?;
        let default = config["default_passes"].as_u64().context("varloop.json: missing default_passes")?;
        let max = config["max_passes"].as_u64().context("varloop.json: missing max_passes")?;
        ensure!((1..=max).contains(&default) && (controlled || default == 2), "invalid Cortex VarLoop defaults");
        let passes = self.passes.unwrap_or(default);
        ensure!(passes <= max && passes <= 4, "varloop_passes exceeds the supported limit ({})", max.min(4));
        let probe = !controlled || dir.join("core_gate_head.safetensors").try_exists()?;
        let tau = match &config["default_exit_tau"] {
            Value::Null if controlled => probe.then_some(0.88),
            Value::String(s) if controlled && s.trim().eq_ignore_ascii_case("off") => None,
            value => Some(value.as_f64().filter(|v| (0.0..=1.0).contains(v)).context("invalid default_exit_tau")?),
        };
        let exit_tau = match self.exit_tau {
            Some(VarLoopExit::Off) => None,
            Some(VarLoopExit::Threshold(t)) => Some(t),
            None if passes == 1 => None,
            None => tau,
        };
        let contrast_omega = self.contrast_omega.unwrap_or_default();
        let custom = passes != default || exit_tau != tau || contrast_omega != 0.0;
        let runtime = if passes > 1 {
            VarLoopRuntime::resolve(gauge, controlled, moe, exit_tau, probe)
        } else {
            VarLoopRuntime::default()
        };
        let options = runtime.options(gauge, controlled);
        Ok(VarLoopPoint { passes, exit_tau, contrast_omega, options, controller, runtime, custom })
    }
}

/// The operating point recorded in fitted_on and advertised by /v1/models, including during an uncalibrated fit.
#[derive(Clone, Debug, PartialEq)]
pub struct VarLoopPoint {
    pub passes: u64,
    /// None disables the probe. Compact's separate first-pass confidence guard can still apply.
    pub exit_tau: Option<f64>,
    pub contrast_omega: f64,
    pub options: Value,
    pub controller: Option<VarLoopController>,
    runtime: VarLoopRuntime,
    pub(super) custom: bool,
}

impl VarLoopPoint {
    /// Settings are derived together with the calibration signature.
    pub fn runtime(&self) -> VarLoopRuntime {
        self.runtime
    }

    /// Default point for a backend loaded without an explicit manifest.
    pub fn checkpoint(dir: &Path, moe: bool) -> Result<Self> {
        let gauge = U1Gauge::read(dir, moe)?;
        VarLoopSettings::default().resolve(dir, gauge.as_ref(), moe)
    }

    pub(super) fn matches_tau(&self, value: Option<&Value>) -> bool {
        match self.exit_tau {
            Some(tau) => value.and_then(Value::as_f64) == Some(tau),
            None => value.is_some_and(Value::is_null),
        }
    }

    /// A separately loaded backend must use the operating point advertised to clients.
    pub(crate) fn matches_execution(&self, actual: &Value) -> bool {
        let rt = self.runtime;
        let gate = match (self.passes, self.exit_tau) {
            (1, _) | (_, None) => None,
            _ if rt.coda_lens => Some("coda-lens"),
            _ => Some("pre-coda"),
        };
        actual["passes"].as_u64() == Some(self.passes)
            && actual["gate"].as_str() == gate
            && actual["workset"].as_bool() == Some(rt.workset)
            && actual["workset_min_len"].as_u64() == Some(rt.workset_min_len as u64)
            && actual["p1_conf_guard"].as_f64() == Some(rt.p1_conf_guard)
            && actual["postcoda_clean_cd"].as_f64() == Some(rt.postcoda_clean_cd)
            && (self.controller.is_none()
                || !rt.workset
                || (actual["workset_suffix"].as_u64() == Some(rt.suffix as u64)
                    && actual["workset_topk"].as_u64() == Some(rt.top_k as u64)))
            && self.matches_tau(actual.get("exit_tau"))
            && actual["controller"].as_str() == self.controller.map(VarLoopController::name)
            && actual
                .get("contrast_omega")
                .map_or(self.contrast_omega == 0.0, |v| v.as_f64() == Some(self.contrast_omega))
    }
}
