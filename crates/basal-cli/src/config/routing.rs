//! Named cascades of local physical models. The YAML checks run even for administration commands.
//! Only serving and diagnostics bind level names to the models' `basal.json` manifests.

use std::collections::{BTreeMap, HashSet};

use anyhow::{ensure, Result};
use basal_core::overflow::ContextOverflow;
use serde::{Deserialize, Deserializer, Serialize};
use tokio::sync::Semaphore;

use super::ModelConfig;
use crate::config_support::within;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Routing {
    pub(crate) max_inflight: usize,
    pub(crate) shutdown_grace_ms: u64,
    pub(crate) cascades: BTreeMap<String, Cascade>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cascade {
    pub(crate) policy: String,
    pub(crate) deadline_ms: u64,
    pub(crate) levels: Vec<Level>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Level {
    pub(crate) model: String,
    pub(crate) timeout_ms: u64,
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub(crate) escalate_below: Option<f64>,
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub(crate) review_below: Option<f64>,
}

/// Only an omitted key means `None`. An empty `routing:` or an explicit null threshold is invalid.
pub(super) fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    match Option::<T>::deserialize(d)? {
        Some(value) => Ok(Some(value)),
        None => Err(serde::de::Error::custom("routing: omit optional keys instead of setting them to null")),
    }
}

impl Routing {
    pub(super) fn validate(&self, default_model: Option<&str>, max_inflight: usize) -> Result<()> {
        self.validate_globals(default_model, max_inflight)?;
        within("routing.shutdown_grace_ms", self.shutdown_grace_ms, 1_000, 600_000)?;
        within("routing.cascades count", self.cascades.len(), 1, 32)?;
        let pattern = regex::Regex::new(r"^cascade-[a-z0-9][a-z0-9_-]{0,54}$")?;
        for (alias, cascade) in &self.cascades {
            ensure!(pattern.is_match(alias), "routing.cascades[{alias:?}]: name must match {pattern}");
            ensure!(
                crate::models::find(alias).is_none(),
                "routing.cascades.{alias}: name reserved by the model catalog"
            );
            let path = format!("routing.cascades.{alias}");
            ensure!(cascade.policy == "review", "{path}.policy must be review");
            within(&format!("{path}.deadline_ms"), cascade.deadline_ms, 1, 600_000)?;
            within(&format!("{path}.levels count"), cascade.levels.len(), 2, 4)?;
            for (i, level) in cascade.levels.iter().enumerate() {
                let path = format!("{path}.levels[{i}]");
                ensure!(!level.model.trim().is_empty(), "{path}.model must be a non-empty manifest name");
                ensure!(!self.cascades.contains_key(&level.model), "{path}.model cannot be a cascade alias");
                ensure!(
                    !cascade.levels[..i].iter().any(|previous| previous.model == level.model),
                    "{path}.model repeats a model in the same cascade"
                );
                within(&format!("{path}.timeout_ms"), level.timeout_ms, 1, 600_000)?;
                let (field, threshold, other) = if i + 1 == cascade.levels.len() {
                    ("review_below", level.review_below, level.escalate_below)
                } else {
                    ("escalate_below", level.escalate_below, level.review_below)
                };
                ensure!(other.is_none(), "{path} accepts only {field} at this position");
                ensure!(
                    threshold.is_some_and(|p| p > 0.0 && p <= 1.0),
                    "{path}.{field} is required and must be finite in (0, 1]"
                );
            }
        }
        Ok(())
    }

    fn validate_globals(&self, default_model: Option<&str>, max_inflight: usize) -> Result<()> {
        within("routing.max_inflight", self.max_inflight, 1, max_inflight.min(Semaphore::MAX_PERMITS))?;
        if let Some(name) = default_model {
            ensure!(!self.cascades.contains_key(name), "default_model cannot be a cascade alias ({name:?})");
        }
        Ok(())
    }

    /// Index exact manifest names, including the partial list available to `doctor` before downloads.
    pub(crate) fn available_models<'a>(&self, names: &'a [String]) -> Result<HashSet<&'a str>> {
        let mut seen = HashSet::with_capacity(names.len());
        for name in names {
            ensure!(!self.cascades.contains_key(name), "routing.cascades.{name} conflicts with a physical model");
            ensure!(
                seen.insert(name.as_str()),
                "models: duplicate manifest name {name:?}, use replica_devices for replicas"
            );
        }
        Ok(seen)
    }

    /// Check the effective limits and exact names after CLI overrides and manifest loading.
    pub(crate) fn validate_models(
        &self,
        names: &[String],
        default_model: Option<&str>,
        max_inflight: usize,
    ) -> Result<()> {
        self.validate_globals(default_model, max_inflight)?;
        let available = self.available_models(names)?;
        if let Some(default) = default_model {
            ensure!(available.contains(default), "default_model: unknown manifest name {default:?}");
        }
        for (alias, cascade) in &self.cascades {
            for (i, level) in cascade.levels.iter().enumerate() {
                ensure!(
                    available.contains(level.model.as_str()),
                    "routing.cascades.{alias}.levels[{i}].model: unknown manifest name {:?}",
                    level.model
                );
            }
        }
        Ok(())
    }

    /// Leave unrelated physical routes free to use their own inference options.
    pub(crate) fn validate_model_options(&self, name: &str, model: &ModelConfig) -> Result<()> {
        let Some((alias, index)) = self.cascades.iter().find_map(|(alias, cascade)| {
            cascade.levels.iter().position(|level| level.model == name).map(|i| (alias, i))
        }) else {
            return Ok(());
        };
        let path = format!("routing.cascades.{alias}.levels[{index}].model ({name:?})");
        let options = &model.model_options;
        ensure!(options.overflow()?.policy() == ContextOverflow::Refuse, "{path} requires context_overflow: refuse");
        ensure!(!options.thinking_enabled()?, "{path} requires think: off");
        ensure!(!options.exits_enabled(), "{path} does not support early_exit or exit_heads");
        ensure!(model.recheck.is_none(), "{path} does not support recheck");
        ensure!(!model.media, "{path} requires media: false");
        Ok(())
    }
}
