//! An operator-selected, immutable basal-navigate tree. Only startup opens a file.
//! Tool input (including ids and the optional heading path) never names a file.

mod prompt;
mod search;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use basal_core::systemone::MAX_BODY_BYTES;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use super::Decision;
use search::Settings;

const READ_CHILDREN: usize = 100;

#[derive(clap::Args, Default, Clone, Debug)]
pub(crate) struct NavigationArgs {
    /// Expose navigate and read_page over this basal navigate tree (requires MCP on)
    #[arg(long, value_name = "TREE.jsonl")]
    pub(crate) mcp_tree: Option<PathBuf>,
    /// Navigator settings as a JSON object (requires --mcp-tree)
    #[arg(long, value_name = "JSON")]
    pub(crate) mcp_navigate: Option<String>,
}

impl NavigationArgs {
    pub(crate) fn load(&self) -> Result<Option<Navigation>> {
        let Some(path) = self.mcp_tree.as_deref() else {
            ensure!(self.mcp_navigate.is_none(), "navigate settings require a tree");
            return Ok(None);
        };
        let settings = Settings::parse(self.mcp_navigate.as_deref().unwrap_or("{}")).context("navigate settings")?;
        let tree = Tree::load(path).context("navigate tree")?;
        Ok(Some(Navigation { tree: Arc::new(tree), settings: Arc::new(settings), slots: Arc::new(Semaphore::new(16)) }))
    }
}

#[derive(Clone)]
pub(crate) struct Navigation {
    tree: Arc<Tree>,
    settings: Arc<Settings>,
    slots: Arc<Semaphore>,
}

impl std::fmt::Debug for Navigation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Navigation").field("nodes", &self.tree.nodes.len()).finish_non_exhaustive()
    }
}

impl Navigation {
    pub(super) async fn call(&self, name: &str, args: Value, decision: &Decision<'_>) -> Result<Value> {
        let slot = self.slots.clone().acquire_owned().await?;
        if name == "read_page" {
            let page: Page = serde_json::from_value(args)?;
            let tree = self.tree.clone();
            return tokio::task::spawn_blocking(move || {
                let _slot = slot;
                tree.read_page(page)
            })
            .await
            .context("reading navigate page")?;
        }
        let query = serde_json::from_value(args).context("navigate")?;
        self.tree.search(&self.settings, query, decision).await
    }
}

#[derive(Deserialize)]
struct Node {
    id: String,
    text: String,
    kind: Option<String>,
    title: Option<String>,
    path: Option<String>,
    #[serde(rename = "parent")]
    parent_id: Option<String>,
    #[serde(skip)]
    parent: Option<usize>,
    #[serde(skip)]
    children: Vec<usize>,
    #[serde(skip)]
    depth: usize,
    #[serde(skip)]
    pos: usize,
    #[serde(skip)]
    page: Option<usize>,
    #[serde(skip)]
    group: Option<Arc<str>>,
    #[serde(skip)]
    leaves: std::ops::Range<usize>,
}

fn prefix(text: &str, chars: usize) -> &str {
    if text.len() <= chars {
        return text;
    }
    match text.char_indices().nth(chars) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

impl Node {
    fn title(&self) -> &str {
        prefix(self.title.as_deref().filter(|s| !s.is_empty()).unwrap_or(&self.text), 200)
    }

    fn heading(&self) -> Option<&str> {
        self.group.as_deref().filter(|s| !s.is_empty())
    }

    fn passage(&self, text: &str) -> Value {
        let mut value = json!({"id":self.id, "text":text});
        if let Some(path) = &self.path {
            value["path"] = path.as_str().into();
        }
        value
    }
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
    ids: HashMap<String, usize>,
    roots: Vec<usize>,
    // Every subtree spans one slice of this array in DFS reading order.
    leaves: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    id: String,
    #[serde(default = "page_chars")]
    max_chars: usize,
}

fn page_chars() -> usize {
    20_000
}

impl Tree {
    fn load(path: &Path) -> Result<Self> {
        ensure!(path.is_file(), "expected a regular JSONL file");
        let mut reader = BufReader::new(std::fs::File::open(path)?);
        let bom = reader.fill_buf()?;
        if bom.starts_with(&[0xff, 0xfe]) || bom.starts_with(&[0xfe, 0xff]) {
            let little = bom[0] == 0xff;
            reader.consume(2);
            let mut bytes = vec![];
            reader.read_to_end(&mut bytes)?;
            ensure!(bytes.len().is_multiple_of(2), "incomplete UTF-16 code unit");
            let units = bytes.chunks_exact(2).map(|p| {
                if little {
                    u16::from_le_bytes([p[0], p[1]])
                } else {
                    u16::from_be_bytes([p[0], p[1]])
                }
            });
            let text = char::decode_utf16(units).collect::<Result<String, _>>()?;
            return Self::parse(text.as_bytes());
        }
        if bom.starts_with(&[0xef, 0xbb, 0xbf]) {
            reader.consume(3);
        }
        Self::parse(reader)
    }

    fn parse(reader: impl BufRead) -> Result<Self> {
        let mut tree = Self::default();
        for (line, text) in reader.lines().enumerate() {
            let text = text.with_context(|| format!("reading line {}", line + 1))?;
            if text.trim().is_empty() {
                continue;
            }
            ensure!(text.trim_start().starts_with('{'), "expected a node object on line {}", line + 1);
            let mut node: Node = serde_json::from_str(&text).with_context(|| format!("node on line {}", line + 1))?;
            node.path = node.path.filter(|s| !s.is_empty());
            ensure!(tree.ids.insert(node.id.clone(), tree.nodes.len()).is_none(), "duplicate id on line {}", line + 1);
            tree.nodes.push(node);
        }
        for i in 0..tree.nodes.len() {
            if let Some(id) = tree.nodes[i].parent_id.take() {
                let &p = tree.ids.get(&id).with_context(|| format!("unknown parent of node {i}"))?;
                tree.nodes[i].parent = Some(p);
                tree.nodes[p].children.push(i);
            } else {
                tree.roots.push(i);
            }
        }
        tree.index()?;
        Ok(tree)
    }

    fn index(&mut self) -> Result<()> {
        let mut stack: Vec<_> = self.roots.iter().rev().map(|&i| (i, false)).collect();
        let mut seen = 0;
        while let Some((i, done)) = stack.pop() {
            let node = &mut self.nodes[i];
            if done {
                node.leaves.end = self.leaves.len();
                continue;
            }
            node.pos = seen;
            seen += 1;
            node.leaves.start = self.leaves.len();
            let is_page = node.kind.as_deref() == Some("page");
            if is_page {
                node.page = Some(i);
            }
            if node.children.is_empty() {
                self.leaves.push(i);
                node.leaves.end = self.leaves.len();
                continue;
            }
            // The heading starts again at the nearest page. Siblings share the same allocation.
            let title = node.title();
            let heading = match node.group.as_deref() {
                Some(g) if !is_page => format!("{g} > {title}"),
                _ => title.to_owned(),
            };
            ensure!(heading.len() <= 65536, "heading chain exceeds 64 KiB");
            let group = Some(Arc::<str>::from(heading));
            let (page, depth) = (node.page, node.depth + 1);
            stack.push((i, true));
            for n in (0..node.children.len()).rev() {
                let child = self.nodes[i].children[n];
                self.nodes[child].page = page;
                self.nodes[child].depth = depth;
                self.nodes[child].group = group.clone();
                stack.push((child, false));
            }
        }
        ensure!(seen == self.nodes.len(), "the tree has a cycle");
        Ok(())
    }

    fn page_id(&self, node: &Node) -> Option<&str> {
        node.page.map(|i| self.nodes[i].id.as_str())
    }

    fn read_page(&self, Page { id, max_chars }: Page) -> Result<Value> {
        ensure!((100..=1_000_000).contains(&max_chars), "max_chars must be in 100..=1000000");
        let &i = self.ids.get(&id).with_context(|| format!("no node '{id}' in the tree"))?;
        let node = &self.nodes[i];
        let own = prefix(&node.text, max_chars);
        let parent = node.parent.map(|p| self.nodes[p].id.as_str());
        let page = self.page_id(node);
        // A character budget alone would permit arbitrarily many empty passages
        // or repeated, long metadata. Bound the text copied into the response.
        let mut bytes = id.len()
            + own.len()
            + node.kind.as_deref().map_or(0, str::len)
            + node.title.as_deref().map_or(0, str::len)
            + node.heading().map_or(0, str::len)
            + parent.map_or(0, str::len)
            + page.map_or(0, str::len);
        ensure!(bytes <= MAX_BODY_BYTES, "read_page metadata exceeds 32 MiB");
        let mut children = vec![];
        for &c in node.children.iter().take(READ_CHILDREN) {
            let child = &self.nodes[c];
            let title = child.title();
            bytes += child.id.len() + child.kind.as_deref().map_or(0, str::len) + title.len();
            ensure!(bytes <= MAX_BODY_BYTES, "read_page metadata exceeds 32 MiB");
            children.push(json!({"id":child.id, "kind":child.kind, "title":title}));
        }
        let mut out = json!({
            "id": id, "kind": node.kind, "title": node.title, "text": own,
            "group": node.heading(), "parent": parent, "page": page,
            "children_total": (node.children.len() > READ_CHILDREN).then_some(node.children.len())
        });
        if let Value::Object(fields) = &mut out {
            fields.retain(|_, v| !v.is_null());
        }
        out["children"] = Value::Array(children);
        let mut left = max_chars;
        let mut truncated = own.len() < node.text.len();
        let mut passages = vec![];
        for &leaf in &self.leaves[node.leaves.clone()] {
            let item = &self.nodes[leaf];
            let text = prefix(&item.text, left);
            let cut = text.len() < item.text.len();
            if cut {
                truncated = true;
                if !passages.is_empty() {
                    break;
                }
            }
            bytes += item.id.len() + text.len() + item.path.as_deref().map_or(0, str::len) + 32;
            ensure!(bytes <= MAX_BODY_BYTES, "read_page exceeds 32 MiB; lower max_chars or read a smaller node");
            passages.push(item.passage(text));
            if cut {
                break;
            }
            left -= text.chars().count();
        }
        out["passages"] = Value::Array(passages);
        out["truncated"] = truncated.into();
        Ok(out)
    }
}
