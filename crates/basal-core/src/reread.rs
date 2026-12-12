//! Conditional second reads of format-2 decisions. The threshold is evaluated after adaptive orders.
//! Each read contributes its uncalibrated canonical distribution to the final temperature step.

use serde::Serialize;

use crate::decision::{self, softmax32};
use crate::engine::{ItemResult, Prepared, QuestionPlan, RequestPlan};
use crate::media::{Kind, ProcessedMedia};
use crate::prompt::PromptFormat;
use crate::request::{FieldError, QType};
use crate::{Backend, Engine};

pub(crate) const UNBOUNDED: &str = "--reread has no background memory bound for second prompts and media";

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Combine {
    Mean,
    Second,
}

/// Validated server settings. An absent threshold disables the second read.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Settings {
    threshold: f64,
    combine: Combine,
    pub(crate) max_tokens: usize,
    pub(crate) image: Option<usize>,
}

#[derive(Debug, thiserror::Error)]
pub enum InvalidSettings {
    #[error("--reread takes a probability threshold in (0, 1]")]
    Threshold,
    #[error("--reread-combine must be mean or second")]
    Combine,
    #[error("--reread-max-tokens must be positive")]
    MaxTokens,
    #[error("--reread-image needs --reread <threshold>")]
    MissingThreshold,
    #[error("--reread-image takes an image token budget (70, 140, 280, 560, 1120)")]
    ImageBudget,
    #[error("--reread-image needs --media on with an image processor")]
    Media,
    #[error("--reread needs the state_twice layout of prompt format 2, this model uses prompt format 1")]
    Format,
    #[error("--reread reads the state twice, which a two-way model was not trained on")]
    TwoWay,
    #[error("{UNBOUNDED}")]
    Background,
}

impl Settings {
    /// Parse the four CLI settings, including the values of inactive options.
    pub fn new(
        threshold: Option<f64>,
        combine: &str,
        max_tokens: usize,
        image: Option<usize>,
    ) -> Result<Option<Self>, InvalidSettings> {
        let combine = match combine {
            "mean" => Combine::Mean,
            "second" => Combine::Second,
            _ => return Err(InvalidSettings::Combine),
        };
        if max_tokens == 0 {
            return Err(InvalidSettings::MaxTokens);
        }
        let Some(threshold) = threshold else {
            return if image.is_some() { Err(InvalidSettings::MissingThreshold) } else { Ok(None) };
        };
        if image.is_some_and(|n| !matches!(n, 70 | 140 | 280 | 560 | 1120)) {
            return Err(InvalidSettings::ImageBudget);
        }
        if !(threshold > 0.0 && threshold <= 1.0) {
            return Err(InvalidSettings::Threshold);
        }
        Ok(Some(Self { threshold, combine, max_tokens, image }))
    }

    pub(crate) fn validate<B: Backend>(self, engine: &Engine<B>) -> Result<(), InvalidSettings> {
        if engine.manifest.prompt_format != PromptFormat::Two {
            return Err(InvalidSettings::Format);
        }
        if engine.manifest.two_way.is_some() {
            return Err(InvalidSettings::TwoWay);
        }
        if self.image.is_some()
            && (!engine.backend.media_kinds().contains(&Kind::Image) || engine.backend.media_processor().is_none())
        {
            return Err(InvalidSettings::Media);
        }
        Ok(())
    }

    /// Only a default-detail first pass can have a smaller budget than the configured one.
    pub(crate) fn higher_image_budget(self) -> Option<usize> {
        self.image.filter(|&n| n > crate::media::DEFAULT_IMAGE_TOKENS)
    }

    /// (Question, prepared branch) in request order. Multi-label questions can also contain a single
    /// yes/no readout, so select direct questions before inspecting the type.
    pub(crate) fn candidates<'a>(
        self,
        plan: &'a RequestPlan,
        first: &'a [ItemResult],
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        plan.questions.iter().enumerate().filter_map(move |(qi, q)| {
            let QuestionPlan::Direct(i) = *q else { return None };
            let item = &plan.prepared[i].item;
            (matches!(item.kind, QType::Choice | QType::Noul)
                && !item.uncalibrated
                && first[i].p_cal.iter().all(|&p| p < self.threshold))
            .then_some((qi, i))
        })
    }

    pub(crate) fn combine(self, first: &ItemResult, second: ItemResult) -> anyhow::Result<Vec<f64>> {
        anyhow::ensure!(
            first.p_avg.len() == second.p_avg.len() && first.p_avg.iter().chain(&second.p_avg).all(|p| p.is_finite()),
            "invalid reread distribution"
        );
        if self.combine == Combine::Second {
            // Same question, option count and calibration as the first pass.
            return Ok(second.p_cal);
        }
        let log_mean: Vec<_> = first
            .p_avg
            .iter()
            .zip(second.p_avg)
            .map(|(&a, b)| ((a as f32).max(1e-12).ln() + (b as f32).max(1e-12).ln()) / 2.0)
            .collect();
        Ok(calibrate(&softmax32(&log_mean), first.temperature))
    }
}

/// Upstream temper() can receive a positive temperature too small for FP32 division. Shift the
/// log probabilities in that case, or share the mass across tied maxima if the divisor rounds to zero.
pub(crate) fn calibrate(p: &[f64], temperature: f64) -> Vec<f64> {
    if temperature == 1.0 || p.iter().any(|v| !v.is_finite()) {
        return p.to_vec();
    }
    let calibrated = decision::calibrate32(p, temperature);
    if calibrated.iter().all(|v| v.is_finite()) {
        return calibrated;
    }
    let mut logs: Vec<_> = p.iter().map(|&v| (v as f32).max(1e-12).ln()).collect();
    let top = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let t = temperature as f32;
    if t > 0.0 {
        for value in &mut logs {
            *value = (*value - top) / t;
        }
        return softmax32(&logs);
    }
    let count = logs.iter().filter(|&&v| v == top).count() as f32;
    logs.into_iter().map(|v| if v == top { f64::from(1.0 / count) } else { 0.0 }).collect()
}

/// One entry per executed branch, regardless of how many option orders it needed.
#[derive(Clone, Default)]
pub(crate) struct Usage {
    pub(crate) questions: Vec<usize>,
    pub(crate) tokens: usize,
    pub(crate) longest: usize,
    pub(crate) prompts: usize,
    pub(crate) media_tokens: usize,
}

impl Usage {
    /// Repeat the TypeSafe asset expansion guard before allocating the larger placeholders.
    /// Reversing the options only changes the order of the image occurrences.
    pub(crate) fn asset_error(&self, media: &ProcessedMedia, first: &Prepared, orders: usize) -> Option<FieldError> {
        let indices = first.orders.first()?.asset_order.as_ref()?;
        let tokens: usize = indices.iter().map(|&i| media.items[i].soft_tokens()).sum();
        let tokens = self.media_tokens.saturating_add(tokens.saturating_mul(orders));
        let bytes = media.asset_text_bytes.saturating_add(tokens.saturating_mul("<|image|>".len()));
        (bytes > crate::systemone::MAX_BODY_BYTES).then(|| {
            FieldError::new(
                vec!["body".into(), "assets".into()],
                "expanded image placeholders exceed the 32 MiB host prompt budget",
                "unsupported_feature",
            )
        })
    }

    pub(crate) fn record(&mut self, qi: usize, p: &Prepared, media: Option<&ProcessedMedia>) {
        self.questions.push(qi);
        self.prompts += p.orders.len();
        for order in &p.orders {
            self.tokens += order.input_ids.len();
            self.longest = self.longest.max(order.input_ids.len());
            if let Some(m) = media {
                self.media_tokens += match &order.asset_order {
                    Some(indices) => indices.iter().map(|&i| m.items[i].soft_tokens()).sum::<usize>(),
                    None => m.items.iter().map(crate::media::Input::soft_tokens).sum(),
                };
            }
        }
    }
}
