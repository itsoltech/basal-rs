//! Reproducible HTTP workloads; original public questions and synthetic mixed traffic stay distinct.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use basal_core::{Backend, DecideError, Engine};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const SET_SHA256: &str = "5b701fe861d626b3983928d3e5e168e452bbf6ba4137d75c76597e71e7691291";

/// Default workloads compiled into the binary, written by `tools/decision-sets/build_benchmark.py --profile v3`.
/// The hashes repeat `tools/decision-sets/benchmark-v3.lock.json`; the files are immutable, a change is a new profile.
const PROFILE: &str = "public_900_and_synthetic_mixed_v3";
const MANIFEST: &str = include_str!("../../benchmark-data/v3/manifest.json");
const MANIFEST_SHA256: &str = "e8b813875bcd91aeaf931dbeedbd3bcc1d9d71566362230d920349ace1a88b77";
const SEQUENTIAL: &str = include_str!("../../benchmark-data/v3/sequential.jsonl");
const SEQUENTIAL_SHA256: &str = "81756119f5fe3a4e44aefa1c1cc56e5cd3153001141fb715ec502bb3ee193374";
const MIXED: &str = include_str!("../../benchmark-data/v3/mixed.jsonl");
const MIXED_SHA256: &str = "bbc5137d3a667dbd45ca7c3a63bfe98fd25e444d41e20d8fe3b1c20401ee7f37";

#[derive(Clone)]
pub(super) struct RawRequest {
    id: String,
    class: Option<String>,
    // Replay trials share the parsed input. Only the row being prepared needs a mutable model field.
    body: Arc<Value>,
}

#[derive(Clone)]
pub(super) struct RawWorkload {
    pub source: Value,
    pub sequential: Vec<RawRequest>,
    pub mixed: Vec<RawRequest>,
}

pub(super) struct Request {
    pub id: String,
    pub class: String,
    pub body: Arc<Vec<u8>>,
    pub key: [u8; 32],
    pub questions: usize,
    pub input_tokens: usize,
}

pub(super) type Workload = Vec<Arc<Request>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Sequential,
    Mixed,
    Optimize,
}

fn records(s: &str) -> Result<Vec<Value>> {
    s.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).context("request JSONL")).collect()
}

fn size_class(bytes: usize) -> &'static str {
    match bytes {
        0..=2048 => "payload-le-2KiB",
        2049..=16384 => "payload-2-to-16KiB",
        _ => "payload-gt-16KiB",
    }
}

fn replay_row(mut row: Value, index: usize, tuning: bool) -> Result<RawRequest> {
    let (body, class) = if let Some(request) = row.get_mut("request") {
        (request.take(), row["class"].as_str().map(str::to_owned))
    } else {
        ensure!(tuning, "each line needs request");
        (row.take(), None)
    };
    let id = if tuning {
        // IDs can contain customer data. All diagnostics of optimize use the physical line number instead.
        ensure!(
            body["questions"].as_object().is_some_and(|questions| !questions.is_empty()),
            "--workload: wiersz {index}, HTTP 422, wymagany niepusty obiekt questions"
        );
        ensure!(body.get("assets").is_none(), "--workload: wiersz {index}, nieobsługiwane assets");
        format!("wiersz {index}")
    } else {
        ensure!(body.is_object(), "request {index}: request must be an object");
        row["id"].as_str().map(str::to_owned).unwrap_or_else(|| format!("request-{index}"))
    };
    Ok(RawRequest { id, class, body: Arc::new(body) })
}

pub(super) fn load_replay(path: &Path, tuning: bool) -> Result<RawWorkload> {
    const MAX_BYTES: u64 = 64 << 20;
    let data = if tuning {
        // Bound the read itself, including streams and files that grow after open.
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .with_context(|| format!("otwieranie {}", path.display()))?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .context("odczyt --workload")?;
        ensure!(bytes.len() as u64 <= MAX_BYTES, "--workload: limit 64 MiB");
        bytes
    } else {
        std::fs::read(path).with_context(|| format!("reading {}", path.display()))?
    };
    let option = if tuning { "--workload" } else { "--requests" };
    let mut mixed = Vec::new();
    for (i, line) in std::str::from_utf8(&data)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let number = i + 1;
        ensure!(mixed.len() < 100_000, "{option} needs 1..100000 requests");
        let row = serde_json::from_str(line).map_err(|e| {
            if tuning {
                anyhow::anyhow!("{option}: JSONL, wiersz {number}, kolumna {}", e.column())
            } else {
                anyhow::Error::new(e).context("request JSONL")
            }
        })?;
        let index = if tuning { number } else { mixed.len() };
        mixed.push(replay_row(row, index, tuning)?);
    }
    ensure!(!mixed.is_empty(), "{option} needs 1..100000 requests");
    Ok(RawWorkload {
        source: json!({"kind": "request_replay", "sha256": format!("{:x}", Sha256::digest(&data)), "requests": mixed.len()}),
        sequential: if tuning { Vec::new() } else { mixed.clone() },
        mixed,
    })
}

pub(super) fn load(requests: Option<&Path>) -> Result<RawWorkload> {
    if let Some(path) = requests {
        return load_replay(path, false);
    }
    let hash = format!("{:x}", Sha256::digest(MANIFEST));
    ensure!(hash == MANIFEST_SHA256, "embedded benchmark manifest SHA-256 {hash}; expected {MANIFEST_SHA256}");
    let manifest: Value = serde_json::from_str(MANIFEST).context("embedded benchmark manifest")?;
    ensure!(
        manifest["schema_version"] == 3
            && manifest["profile"] == PROFILE
            && manifest["public_set_sha256"] == SET_SHA256,
        "embedded benchmark manifest does not describe {PROFILE}"
    );
    Ok(RawWorkload {
        sequential: embedded(&manifest, "sequential.jsonl", SEQUENTIAL, SEQUENTIAL_SHA256)?,
        mixed: embedded(&manifest, "mixed.jsonl", MIXED, MIXED_SHA256)?,
        source: json!({"kind": "embedded", "profile": PROFILE, "manifest_sha256": MANIFEST_SHA256,
            "public_set_sha256": SET_SHA256, "workloads": manifest["workloads"]}),
    })
}

/// An embedded workload must match its pinned hash and the manifest counts, so the profile cannot change silently.
fn embedded(manifest: &Value, name: &str, data: &str, sha256: &str) -> Result<Vec<RawRequest>> {
    let hash = format!("{:x}", Sha256::digest(data));
    let expected = &manifest["workloads"][name];
    ensure!(hash == sha256 && expected["sha256"] == sha256, "embedded {name}: SHA-256 {hash}; expected {sha256}");
    let records = records(data)?;
    let mut classes: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ids = BTreeSet::new();
    let mut questions = 0;
    for r in &records {
        *classes.entry(r["class"].as_str().unwrap_or("auto-payload-size")).or_default() += 1;
        ids.insert(r["id"].as_str().context("embedded request id")?);
        questions += r["request"]["questions"].as_object().context("embedded request questions")?.len();
    }
    ensure!(
        expected["requests"] == records.len()
            && ids.len() == records.len()
            && expected["questions"] == questions
            && expected["classes"] == json!(classes),
        "embedded {name}: requests, IDs, questions or classes differ from the manifest"
    );
    records.into_iter().enumerate().map(|(i, row)| replay_row(row, i, false)).collect()
}

pub(super) fn prepare<B: Backend>(raw: Vec<RawRequest>, engine: &Engine<B>, mode: Mode) -> Result<(Workload, Value)> {
    // Repeated synthetic requests share their encoded payload and token metadata.
    let mut pool: BTreeMap<[u8; 32], Arc<Request>> = BTreeMap::new();
    let mut out = Vec::with_capacity(raw.len());
    let mut skipped = Vec::new();
    for r in raw {
        let mut request_body = Arc::unwrap_or_clone(r.body);
        request_body["model"] = json!(engine.manifest.name);
        let body = serde_json::to_vec(&request_body)?;
        let class = r.class.unwrap_or_else(|| size_class(body.len()).to_owned());
        let key: [u8; 32] = Sha256::digest(&body).into();
        let request = if let Some(p) = pool.get(&key) {
            ensure!(p.body.as_ref() == &body, "request digest collision");
            Arc::new(Request {
                id: r.id,
                class,
                body: p.body.clone(),
                key: p.key,
                questions: p.questions,
                input_tokens: p.input_tokens,
            })
        } else {
            let plan = match engine.plan_request(&request_body) {
                Ok(plan) => plan,
                // DecideError's Display includes FieldError.input, IDs and user-supplied values.
                Err(error) if mode == Mode::Optimize => {
                    let category = match error {
                        DecideError::Validation(_) => "HTTP 422, validation",
                        DecideError::Usage(_) => "HTTP 400, usage",
                        DecideError::Unsupported(errors)
                            if errors.iter().any(|e| e.kind == "context_length_exceeded") =>
                        {
                            "HTTP 422, context_length_exceeded"
                        }
                        DecideError::Unsupported(_) => "HTTP 422, unsupported",
                        DecideError::Internal(_) => "HTTP 500, internal",
                    };
                    anyhow::bail!("optimize: {}, {category}", r.id);
                }
                Err(DecideError::Unsupported(errors))
                    if !errors.is_empty() && errors.iter().all(|e| e.kind == "context_length_exceeded") =>
                {
                    // Keep the whole request intact: removing individual questions would change the workload.
                    skipped.push(json!({"id": r.id, "class": class, "detail": errors}));
                    continue;
                }
                Err(error) => return Err(error).with_context(|| format!("planning benchmark request {}", r.id)),
            };
            let input_tokens = plan.prepared.iter().flat_map(|p| &p.orders).map(|o| o.input_ids.len()).sum();
            let questions = request_body["questions"].as_object().context("questions object")?.len();
            let p = Arc::new(Request { id: r.id, class, body: Arc::new(body), key, questions, input_tokens });
            pool.insert(key, p.clone());
            p
        };
        out.push(request);
    }
    if mode == Mode::Mixed {
        out.sort_by_cached_key(|r| Sha256::digest(format!("mixed-v1/7/{}", r.id)).to_vec());
    }
    let description = description(&out, &skipped, pool.len(), mode);
    Ok((out, description))
}

fn description(requests: &Workload, skipped: &[Value], unique: usize, mode: Mode) -> Value {
    let mut hash = Sha256::new();
    for r in requests {
        hash.update(r.key);
    }
    let mut result = json!({"source_requests": requests.len() + skipped.len(), "requests": requests.len(),
        "skipped_requests": skipped.len(), "unique_payloads": unique, "ordered_payloads_sha256": format!("{:x}", hash.finalize()),
        "payload_bytes": super::latency(&requests.iter().map(|r| r.body.len() as f64).collect::<Vec<_>>()),
        "input_tokens_both_orders": super::latency(&requests.iter().map(|r| r.input_tokens as f64).collect::<Vec<_>>())});
    if mode != Mode::Optimize {
        let mut classes: BTreeMap<&str, usize> = BTreeMap::new();
        for r in requests {
            *classes.entry(&r.class).or_default() += 1;
        }
        result["skipped"] = json!(skipped);
        result["classes"] = json!(classes);
    }
    result
}
