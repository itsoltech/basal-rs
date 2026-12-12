//! `basal export`: run this runtime on the inputs of a reference directory and write the results in the same format as
//! tools/reference/export_reference.py (bench.jsonl, systemone.jsonl, manifest.json), so any two exports can be
//! compared with `basal compare`. By default each question is a separate forward (both orders packed), as in the Python
//! export; `--batching budget|tree` runs the bench items through the batched paths instead.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use basal_core::decision::argmax;
use basal_core::engine::{ItemResult, OrderJob, Prepared};
use basal_core::{Backend, Batching, DecideError, Engine};
use serde_json::{json, Value};

use crate::reference::{bench_item, read_jsonl, str_of};

// Include the mask selected for each order. Bench items are separate requests,
// while all System One questions in a round share a single record limit.
pub(crate) fn masks(items: &[Prepared], limits: Option<basal_core::manifest::TwoWay>) -> impl Iterator<Item = bool> {
    limits
        .map(|limits| {
            let prompts: Vec<_> = items.iter().flat_map(|p| p.orders.iter().map(|o| o.input_ids.as_slice())).collect();
            basal_core::pack::two_way_rows(&prompts, &limits)
        })
        .into_iter()
        .flatten()
}

pub(crate) fn order_json(o: &OrderJob, result: Option<(&[f32], &[f64])>, two_way: Option<bool>) -> Value {
    let mut order = json!({"perm": o.perm, "prompt": o.prompt, "input_ids": o.input_ids, "letter_ids": o.letter_ids});
    if let Some((logits, probs)) = result {
        order["letter_logits"] = json!(logits);
        order["probs"] = json!(probs);
    }
    if let Some(flag) = two_way {
        order["two_way"] = json!(flag);
    }
    order
}

fn orders_json(p: &Prepared, r: &ItemResult, masks: &mut impl Iterator<Item = bool>) -> Value {
    p.orders
        .iter()
        .zip(&r.letter_logits)
        .zip(&r.probs)
        .map(|((o, lg), pr)| order_json(o, Some((lg, pr)), masks.next()))
        .collect()
}

pub(crate) fn pack_json(p: &Prepared) -> Value {
    json!({"prefix_len": p.packed.prefix_len, "packed_len": p.packed.ids.len(), "readout_cols": p.packed.last})
}

pub fn export<B: Backend>(
    engine: &mut Engine<B>,
    inputs: &Path,
    out: &Path,
    batching: Batching,
    dialect: basal_core::request::Dialect,
    extra: Value,
) -> Result<()> {
    std::fs::create_dir(out).with_context(|| format!("creating {} (must not exist)", out.display()))?;
    let t0 = Instant::now();
    let mut f = std::fs::File::create(out.join("bench.jsonl"))?;
    let recs = read_jsonl(&inputs.join("bench.jsonl"))?;
    let prepared: Vec<Prepared> = recs.iter().map(|r| engine.prepare(bench_item(r)?)).collect::<Result<_>>()?;
    // All bench items in one run call, grouped into forwards by `batching` (Single = one question per forward).
    let results = engine.run(&prepared, batching)?;
    for ((rec, p), r) in recs.iter().zip(&prepared).zip(results) {
        let line = json!({
            "index": rec["index"], "source": rec["source"], "line": rec["line"], "id": rec["id"], "type": rec["type"],
            "state": rec["state"], "question": rec["question"], "options": rec["options"], "gold": rec["gold"],
            "lang": p.item.lang.to_string(), "orders": orders_json(p, &r, &mut masks(std::slice::from_ref(p), engine.manifest.two_way)), "pack": pack_json(p),
            "p_avg": r.p_avg, "argmax_avg": argmax(&r.p_avg), "temperature": r.temperature,
            "p_cal": r.p_cal, "argmax_cal": argmax(&r.p_cal),
        });
        writeln!(f, "{line}")?;
    }
    let bench_s = t0.elapsed().as_secs_f64();
    let mut f = std::fs::File::create(out.join("systemone.jsonl"))?;
    for mut case in read_jsonl(&inputs.join("systemone.jsonl"))? {
        let mut line = json!({"id": case["id"], "source": case["source"], "request": null});
        let request = case.get_mut("request").context("systemone.jsonl record requires a request")?.take();
        export_decision(engine, dialect, &request, &mut line)?;
        line["request"] = request;
        writeln!(f, "{line}")?;
        eprintln!("systemone {}", str_of(&case, "id"));
    }
    let manifest = json!({
        "tool": "basal export", "inputs": inputs.display().to_string(),
        "model": engine.manifest.name, "model_dir": engine.manifest.dir.display().to_string(),
        "backend": engine.backend.describe(), "bench_batching": format!("{batching:?}"),
        "host_math": if engine.manifest.prompt_format == basal_core::prompt::PromptFormat::Two { "softmax, order average and calibration in f32" } else { "softmax, order average and calibration in f64" },
        "prompt_format": engine.manifest.prompt_format,
        "orders": engine.manifest.orders.to_string(),
        "calibration": {"temperatures": engine.manifest.temperatures.iter().map(|(k, v)| (k.as_str().to_string(), json!(v))).collect::<serde_json::Map<_, _>>()},
        "dialect": format!("{dialect:?}"),
        "request_batching": format!("{:?}", engine.request_batching),
        "bench_s": bench_s, "total_s": t0.elapsed().as_secs_f64(), "run": extra,
    });
    std::fs::write(out.join("manifest.json"), serde_json::to_string_pretty(&manifest)? + "\n")?;
    Ok(())
}

fn export_decision<B: Backend>(
    engine: &mut Engine<B>,
    dialect: basal_core::request::Dialect,
    original: &Value,
    line: &mut Value,
) -> Result<()> {
    // Preserve the wire request for comparison. Only the image alias needs a separate representation.
    let native = if original["images"].is_null() {
        Ok(std::borrow::Cow::Borrowed(original))
    } else {
        crate::native_input::normalize_images(original.clone())
            .map(std::borrow::Cow::Owned)
            .map_err(basal_core::request::api_usage_error)
    };
    let body = if dialect == basal_core::request::Dialect::Upstream {
        match native.as_deref() {
            Ok(body) => body,
            Err(e) => {
                line["items"] = json!([]);
                line["error"] = e.to_upstream_json();
                line["answer_upstream"] = line["error"].clone();
                return Ok(());
            }
        }
    } else {
        original
    };
    if dialect == basal_core::request::Dialect::Upstream && basal_core::ranking::needs_session(body) {
        // Ranking is an adaptive sequence of subrequests. It has no single set of raw items.
        let answer = match engine.decide_as(body, dialect) {
            Ok(a) => a,
            Err(DecideError::Internal(e)) => return Err(e),
            Err(e) => e.to_upstream_json(),
        };
        line["items"] = json!([]);
        line["answer"] = answer.clone();
        line["answer_upstream"] = answer;
        return Ok(());
    }
    let prepared = if dialect == basal_core::request::Dialect::TypeSafe
        && engine.manifest.prompt_format == basal_core::prompt::PromptFormat::One
    {
        // Retain the legacy raw-export contract, including its capability errors and unexpanded multi item.
        engine.prepare_request(body).map(|p| (p, None))
    } else {
        engine.plan_request_as(body, dialect).map(|p| (p.prepared, p.media))
    };
    match prepared {
        Ok((prep, media)) => {
            let res = engine.run_prepared(&prep, media.as_deref(), Batching::Single)?;
            let mut flags = masks(&prep, engine.manifest.two_way);
            let items: Vec<Value> = prep
                    .iter()
                    .zip(&res)
                    .map(|(p, r)| {
                        json!({"name": p.item.name, "type": p.item.kind, "keys": p.item.keys, "options": p.item.options,
                               "lang": p.item.lang.to_string(), "state_text": p.item.state,
                               "question_text": p.item.question, "orders": orders_json(p, r, &mut flags), "pack": pack_json(p),
                               "p_avg": r.p_avg, "temperature": r.temperature, "p_cal": r.p_cal})
                    })
                    .collect();
            line["items"] = Value::Array(items);
            // The served answer: questions of the request in one shared-prefix row (Engine::request_batching).
            // Its distributions are compared with the per-question forwards above.
            let answer = match engine.decide_as(body, dialect) {
                Ok(a) => a,
                Err(DecideError::Internal(e)) => return Err(e),
                Err(e) if dialect == basal_core::request::Dialect::Upstream => e.to_upstream_json(),
                Err(e) => e.to_json(),
            };
            let mut served_diff: f64 = 0.0;
            for (p, r) in prep.iter().zip(&res) {
                let a = &answer["answers"][p.item.name.as_str()];
                let served: Vec<f64> = match a["noul"].as_f64() {
                    Some(v) => vec![v, 1.0 - v],
                    None => p.item.keys.iter().map(|k| a["probabilities"][k].as_f64().unwrap_or(f64::NAN)).collect(),
                };
                for (x, y) in served.iter().zip(&r.p_cal) {
                    served_diff = served_diff.max((x - y).abs());
                }
            }
            line["answer"] = answer;
            line["answer_vs_items_max_abs_prob_diff"] = json!(served_diff);
            if dialect == basal_core::request::Dialect::Upstream {
                // Both fields describe the same served call, including with a lossy state cache.
                line["answer_upstream"] = line["answer"].clone();
                return Ok(());
            }
        }
        Err(DecideError::Internal(e)) => return Err(e),
        Err(e) => {
            line["items"] = json!([]);
            line["error"] =
                if dialect == basal_core::request::Dialect::Upstream { e.to_upstream_json() } else { e.to_json() };
        }
    }
    // The answer of the upstream-compatible endpoint (/v1/basal) for the same request.
    line["answer_upstream"] =
        match native.and_then(|request| engine.decide_as(&request, basal_core::request::Dialect::Upstream)) {
            Ok(a) => a,
            Err(DecideError::Internal(e)) => return Err(e),
            Err(e) => e.to_upstream_json(),
        };
    Ok(())
}
