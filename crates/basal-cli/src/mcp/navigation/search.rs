//! Navigator.search: prune by depth, rank the surviving passages, preserve final choice order.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::prompt::{Prompt, Turn};
use super::{Decision, Tree, MAX_BODY_BYTES};

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Level {
    keep: usize,
    min_p: Option<f64>,
    sure: Option<f64>,
    chunk: Option<usize>,
}

impl Default for Level {
    fn default() -> Self {
        Self { keep: 10, min_p: None, sure: None, chunk: None }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Final {
    top: usize,
    chunk: usize,
    multiply: bool,
    choice_context: String,
    per_page: Option<Vec<[usize; 2]>>,
}

impl Default for Final {
    fn default() -> Self {
        Self { top: 20, chunk: 0, multiply: false, choice_context: "auto".into(), per_page: None }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct Settings {
    levels: Vec<Level>,
    #[serde(rename = "final")]
    last: Final,
    pub style: Option<String>,
    pub lang: Option<String>,
    pub wording: Option<HashMap<String, String>>,
    chunk: usize,
    order: String,
    pub turns: usize,
    split_at: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            levels: vec![],
            last: Final::default(),
            style: None,
            lang: None,
            wording: None,
            chunk: 50,
            order: "state_first".into(),
            turns: 6,
            split_at: 0,
        }
    }
}

impl Settings {
    pub(super) fn parse(text: &str) -> Result<Self> {
        let mut raw: Value = serde_json::from_str(text)?;
        let map = raw.as_object_mut().context("expected a JSON object")?;
        for key in ["levels", "final"] {
            if map.get(key).is_some_and(Value::is_null) {
                map.remove(key);
            }
        }
        ensure!(map.get("final").is_none_or(Value::is_object), "final must be an object");
        if let Some(levels) = map.get("levels").and_then(Value::as_array) {
            ensure!(levels.iter().all(Value::is_object), "levels must contain budget objects");
        }
        let mut s: Settings = serde_json::from_value(raw)?;
        if s.levels.is_empty() {
            s.levels.push(Level::default());
        }
        for (i, b) in s.levels.iter().enumerate() {
            ensure!(b.keep > 0, "level {i}: keep must be at least 1");
            for (name, p) in [("min_p", b.min_p), ("sure", b.sure)] {
                ensure!(p.is_none_or(|v| (0.0..=1.0).contains(&v)), "level {i}: {name} must be in [0,1]");
            }
            ensure!(b.chunk.unwrap_or(s.chunk) <= 1000, "level {i}: chunk must be at most 1000");
        }
        ensure!(s.last.chunk <= 1000, "final.chunk must be at most 1000");
        ensure!(s.last.top == 0 || (2..=255).contains(&s.last.top), "final.top must be 0 or 2..=255");
        ensure!(
            matches!(s.last.choice_context.as_str(), "auto" | "screen" | "shortlist"),
            "invalid final.choice_context"
        );
        ensure!(matches!(s.order.as_str(), "state_first" | "candidates_first"), "invalid order");
        ensure!(matches!(s.lang.as_deref(), None | Some("en" | "pl")), "invalid lang");
        ensure!(matches!(s.style.as_deref(), None | Some("question" | "dialog")), "invalid style");
        if let Some(wording) = &s.wording {
            for (kind, words) in wording {
                ensure!(!words.trim().is_empty(), "empty wording for {kind}");
                ensure!(
                    kind == "choice" || words.contains("{candidate}"),
                    "wording for {kind} must contain {{candidate}}"
                );
            }
        }
        Ok(s)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    query: Option<String>,
    turns: Option<Vec<Turn>>,
    #[serde(default = "default_k")]
    k: usize,
    pin: Option<Vec<String>>,
    extra: Option<Vec<String>>,
}

fn default_k() -> usize {
    10
}

struct Search<'a> {
    tree: &'a Tree,
    settings: &'a Settings,
    prompt: Prompt,
    decision: &'a Decision<'a>,
    // Only nodes at levels actually judged have a rank and score.
    judged: HashMap<usize, (usize, f64)>,
    requests: u64,
}

struct Hit {
    node: usize,
    score: f64,
    choice: Option<f64>,
}

impl Tree {
    pub(super) async fn search(&self, settings: &Settings, q: Query, decision: &Decision<'_>) -> Result<Value> {
        let start = Instant::now();
        ensure!((1..=100).contains(&q.k), "k must be in 1..=100");
        let prompt = Prompt::new(settings, q.query.as_deref(), q.turns.as_deref())?;
        let mut search = Search { tree: self, settings, prompt, decision, judged: HashMap::new(), requests: 0 };
        let pins: HashSet<_> = q.pin.iter().flatten().filter_map(|id| self.ids.get(id).copied()).collect();
        let mut by_depth: HashMap<usize, Vec<usize>> = HashMap::new();
        for &i in &pins {
            by_depth.entry(self.nodes[i].depth).or_default().push(i);
        }
        let mut pool = vec![];
        let mut frontier = self.roots.clone();
        let mut depth = 0;
        loop {
            tokio::task::yield_now().await;
            if let Some(add) = by_depth.remove(&depth) {
                frontier.extend(add);
                frontier.sort_unstable_by_key(|&i| self.nodes[i].pos);
                frontier.dedup();
            }
            let mut inner = Vec::new();
            for i in frontier.drain(..) {
                if self.nodes[i].children.is_empty() {
                    pool.push(i);
                } else {
                    inner.push(i);
                }
            }
            if inner.is_empty() {
                break;
            }
            let b = &settings.levels[depth.min(settings.levels.len() - 1)];
            if inner.len() > b.keep || b.min_p.is_some() || b.sure.is_some() {
                let ranked = search.rank(&inner, b.chunk.unwrap_or(settings.chunk), false).await?;
                let sure = b.sure.is_some_and(|p| ranked.first().is_some_and(|hit| hit.score >= p));
                for (rank, hit) in ranked.iter().enumerate() {
                    search.judged.insert(hit.node, (rank, hit.score));
                }
                // Filtering in place restores reading order even when the best pages are far apart.
                inner.retain(|i| {
                    let (rank, score) = search.judged[i];
                    rank == 0 || pins.contains(i) || (!sure && rank < b.keep && b.min_p.is_none_or(|p| score >= p))
                });
            }
            for i in inner {
                frontier.extend_from_slice(&self.nodes[i].children);
            }
            depth += 1;
        }
        if let Some(caps) = settings.last.per_page.as_ref().filter(|v| !v.is_empty()) {
            search.cap(&mut pool, caps, &pins);
        }
        // A pin below the last opened level contributes its entire subtree.
        // Nested pins may cover the same leaves. Traverse each range at most once.
        let mut ranges: Vec<_> = by_depth.into_values().flatten().map(|i| self.nodes[i].leaves.clone()).collect();
        ranges.sort_unstable_by_key(|r| r.start);
        let mut covered = 0;
        for range in ranges {
            if range.end > covered {
                pool.extend_from_slice(&self.leaves[range.start.max(covered)..range.end]);
                covered = range.end;
            }
        }
        pool.extend(
            q.extra
                .iter()
                .flatten()
                .filter_map(|id| self.ids.get(id))
                .copied()
                .filter(|&i| self.nodes[i].children.is_empty()),
        );
        pool.sort_unstable_by_key(|&i| self.nodes[i].pos);
        pool.dedup();

        let mut passages = vec![];
        if !pool.is_empty() {
            let hits = search.rank(&pool, settings.last.chunk, true).await?;
            for hit in hits.into_iter().take(q.k) {
                let node = &self.nodes[hit.node];
                let mut out = node.passage(&node.text);
                out["score"] = hit.score.into();
                if let Some(choice) = hit.choice {
                    out["choice"] = choice.into();
                }
                out["page"] = json!(self.page_id(node));
                out["group"] = json!(node.heading());
                passages.push(out);
            }
        }
        let ms = (start.elapsed().as_secs_f64() * 100_000.0).round_ties_even() / 100.0;
        let mut value = json!({"requests": search.requests, "latency_ms": ms});
        value["passages"] = Value::Array(passages);
        Ok(value)
    }

    fn ancestors(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.nodes[i].parent, |&j| self.nodes[j].parent)
    }
}

struct Group<'a> {
    name: String,
    kind: &'a str,
    ids: Vec<usize>,
}

impl Search<'_> {
    fn cap(&self, pool: &mut Vec<usize>, caps: &[[usize; 2]], pins: &HashSet<usize>) {
        let mut used = HashMap::new();
        pool.retain(|&i| {
            if pins.contains(&i) || (!pins.is_empty() && self.tree.ancestors(i).any(|p| pins.contains(&p))) {
                return true;
            }
            let page = self.tree.nodes[i]
                .page
                .filter(|p| self.judged.contains_key(p))
                .or_else(|| self.tree.ancestors(i).find(|p| self.judged.contains_key(p)));
            let Some(p) = page else { return true };
            let rank = self.judged[&p].0;
            let Some(&[_, limit]) = caps.iter().find(|&&[upto, _]| rank < upto) else { return false };
            let count = used.entry(p).or_insert(0);
            *count += 1;
            limit == 0 || *count <= limit
        });
    }

    async fn rank(&mut self, ids: &[usize], chunk: usize, last: bool) -> Result<Vec<Hit>> {
        let top = if last { self.settings.last.top } else { 0 };
        let split = self.settings.split_at;
        let splitting = split > 0 && ids.len() > split;
        if splitting {
            ensure!(
                chunk > 0 && top == 0,
                "the last stage has {} passages, more than split_at ({split}): lower keep or per_page, or raise split_at",
                ids.len()
            );
            ensure!(chunk <= split, "chunk ({chunk}) is more than split_at ({split})");
        }
        let groups = self.tree.groups(ids, last);
        let parts = self.tree.parts(&groups, chunk, if splitting { Some(split) } else { None });
        let mut ranking = Vec::with_capacity(ids.len());
        for part in parts {
            let mut questions = Map::new();
            let mut bytes = self.prompt.state.len();
            for (g, range) in &part {
                let group = &groups[*g];
                let q = self.question(group.kind, &group.ids[range.clone()], chunk, last, &mut bytes).await?;
                questions.insert(group.name.clone(), q);
            }
            let mut body = json!({"state": self.prompt.state, "lang": self.prompt.lang.to_string()});
            body["questions"] = Value::Object(questions);
            let out = self.decision.ask(body).await?;
            let requests = match out["usage"].get("requests") {
                Some(n) => n.as_u64().context("invalid rank request count")?,
                None => 1,
            };
            self.requests = self.requests.checked_add(requests).context("invalid rank request count")?;
            for (g, range) in part {
                let group = &groups[g];
                let answer = &out["answers"][&group.name];
                let entries = answer["ranking"].as_array().context("missing ranking in basal response")?;
                let mut expected: HashSet<_> = group.ids[range].iter().copied().collect();
                for e in entries {
                    let node = e["key"]
                        .as_str()
                        .and_then(|id| self.tree.ids.get(id))
                        .copied()
                        .filter(|i| expected.remove(i))
                        .context("unknown or duplicate candidate in basal ranking")?;
                    let score = probability(&e["score"])?;
                    let choice = e.get("choice").filter(|c| !c.is_null()).map(probability).transpose()?;
                    ranking.push(Hit { node, score, choice });
                }
                ensure!(expected.is_empty(), "incomplete basal ranking");
            }
        }
        // Only the final stage has a choice. It is always one group in one response,
        // whose order can intentionally disagree with descending screening scores.
        if splitting || groups.len() > 1 {
            ranking.sort_by(|a, b| b.score.total_cmp(&a.score));
        }
        Ok(ranking)
    }

    async fn question(&self, kind: &str, ids: &[usize], chunk: usize, last: bool, bytes: &mut usize) -> Result<Value> {
        let settings = self.settings;
        let (label, title) = self.prompt.label(kind);
        let top = if last { settings.last.top } else { 0 };
        let context = if last { settings.last.choice_context.as_str() } else { "auto" };
        let instructions = self.prompt.words(settings, kind);
        *bytes += instructions.len() + kind.len();
        ensure!(*bytes <= MAX_BODY_BYTES, "navigate rank text exceeds 32 MiB");
        let mut q = json!({
            "type": "rank", "instructions": instructions, "label": label,
            "list_title": title, "chunk": chunk, "top": top,
            "order": settings.order, "choice_context": context
        });
        if top > 0 {
            q["choice_instructions"] = self.prompt.words(settings, "choice").into();
        }
        let mut prior = Map::new();
        ensure!(ids.len() <= MAX_BODY_BYTES / 32, "too many candidates; set split_at");
        let mut candidates = Vec::with_capacity(ids.len());
        for (n, &i) in ids.iter().enumerate() {
            if n.is_multiple_of(256) {
                tokio::task::yield_now().await;
            }
            let node = &self.tree.nodes[i];
            // Account for per-entry JSON structure too, even for empty text.
            *bytes += 32
                + node.id.len()
                + node.text.len()
                + node.path.as_ref().filter(|_| last).map_or(0, String::len)
                + node.group.as_deref().map_or(0, str::len);
            ensure!(*bytes <= MAX_BODY_BYTES, "navigate rank text exceeds 32 MiB; lower keep or set split_at");
            let mut candidate = json!({"key":node.id});
            candidate["text"] = match node.path.as_ref().filter(|_| last) {
                Some(path) => format!("[{path}] {}", node.text).into(),
                None => node.text.as_str().into(),
            };
            if let Some(group) = node.heading() {
                candidate["group"] = group.into();
            }
            candidates.push(candidate);
            if last && settings.last.multiply {
                let p =
                    self.tree.ancestors(i).find_map(|p| self.judged.get(&p).map(|&(_, score)| score)).unwrap_or(1.0);
                prior.insert(node.id.clone(), p.into());
            }
        }
        q["candidates"] = Value::Array(candidates);
        if !prior.is_empty() {
            q["prior"] = Value::Object(prior);
        }
        Ok(q)
    }
}

fn probability(value: &Value) -> Result<f64> {
    value.as_f64().filter(|p| (0.0..=1.0).contains(p)).context("invalid rank probability")
}

impl Tree {
    fn groups(&self, ids: &[usize], last: bool) -> Vec<Group<'_>> {
        if last {
            return vec![Group { name: "passage".into(), kind: "passage", ids: ids.to_vec() }];
        }
        let mut indices = HashMap::new();
        let mut names = HashSet::new();
        let mut groups = vec![];
        for &i in ids {
            let kind = self.nodes[i].kind.as_deref();
            let index = *indices.entry(kind).or_insert_with(|| {
                let base = kind.filter(|s| !s.is_empty()).unwrap_or("item");
                let mut name = base.to_owned();
                let mut suffix = groups.len() + 1;
                while !names.insert(name.clone()) {
                    name = format!("{base}-{suffix}");
                    suffix += 1;
                }
                groups.push(Group { name, kind: kind.unwrap_or_default(), ids: vec![] });
                groups.len() - 1
            });
            groups[index].ids.push(i);
        }
        groups
    }

    /// Each part names one or more groups and contiguous slices of their candidates.
    fn parts(&self, groups: &[Group<'_>], chunk: usize, split: Option<usize>) -> Vec<Vec<(usize, Range<usize>)>> {
        let Some(limit) = split else {
            return vec![groups.iter().enumerate().map(|(i, g)| (i, 0..g.ids.len())).collect()];
        };
        let mut parts = vec![];
        let mut part = vec![];
        let mut size = 0;
        for (index, group) in groups.iter().enumerate() {
            let mut start = 0;
            let mut end = 0;
            for len in self.chunks(&group.ids, chunk) {
                if size + len > limit {
                    if start < end {
                        part.push((index, start..end));
                    }
                    parts.push(std::mem::take(&mut part));
                    start = end;
                    size = 0;
                }
                end += len;
                size += len;
            }
            part.push((index, start..end));
        }
        parts.push(part);
        parts
    }

    // Same packing as rank.chunks: avoid breaking a run of equal headings unless
    // the whole run exceeds a chunk. A split can only fall between these chunks.
    fn chunks(&self, ids: &[usize], chunk: usize) -> Vec<usize> {
        let mut chunks = vec![];
        let mut len = 0;
        for run in
            ids.chunk_by(|&a, &b| self.nodes[a].heading().is_some() && self.nodes[a].group == self.nodes[b].group)
        {
            if len > 0 && len + run.len() > chunk {
                chunks.push(len);
                len = 0;
            }
            len += run.len();
            while len > chunk {
                chunks.push(chunk);
                len -= chunk;
            }
        }
        chunks.push(len);
        chunks
    }
}
