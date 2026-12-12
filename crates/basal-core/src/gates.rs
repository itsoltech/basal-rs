//! Validate question dependencies before inference and apply `ask_if` to the final answers.
//! `depends_on` orders questions but never changes a prompt or suppresses an answer.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexSet;
use serde_json::{Map, Value};

use crate::budget::MAX_BRANCHES;
use crate::options::question_error;
use crate::pyjson::text;
use crate::request::{Item, QType};
use crate::trace::{argmax, quote, repr};

#[derive(Clone, Debug)]
struct Condition {
    name: String,
    kind: QType,
    allowed: HashSet<Arc<str>>,
}

impl Condition {
    fn accepts(&self, answer: &Value) -> bool {
        let matches = |key: &Value| match key {
            Value::String(s) => self.allowed.contains(s.as_str()),
            other => self.allowed.contains(text(other).as_str()),
        };
        match answer["decision"].get("key") {
            Some(key) => matches(key),
            None if self.kind == QType::Choice => answer.get("choice").is_some_and(matches),
            None => argmax(self.kind.as_str(), answer).as_ref().is_some_and(matches),
        }
    }
}

/// Non-empty conditions in dependency order, preserving request order within a layer.
#[derive(Clone, Debug, Default)]
pub(crate) struct Gates(Vec<(String, Vec<Condition>)>);

impl Gates {
    pub(crate) fn apply(&self, answers: &mut Map<String, Value>) -> Vec<String> {
        let mut skipped = Vec::new();
        for (name, conditions) in &self.0 {
            if conditions.iter().any(|c| answers.get(&c.name).is_none_or(|a| !c.accepts(a))) {
                answers.insert(name.clone(), Value::Null);
                skipped.push(name.clone());
            }
        }
        skipped
    }
}

/// A short score alias may identify a very long key. Share the canonical key
/// across all conditions, and build the sorted diagnostic only on the first error.
struct Source<'a> {
    item: &'a Item,
    ids: OnceCell<BTreeMap<&'a str, Arc<str>>>,
    hint: OnceCell<String>,
}

/// The request's key is canonical. A score's displayed text is also accepted unless
/// it names two levels, including a collision with another level's key.
fn answer_ids(item: &Item) -> BTreeMap<&str, Arc<str>> {
    if item.kind == QType::Noul {
        let yes = Arc::<str>::from("true");
        let no = Arc::<str>::from("false");
        return BTreeMap::from([("yes", Arc::clone(&yes)), ("true", yes), ("no", Arc::clone(&no)), ("false", no)]);
    }
    let mut ids: BTreeMap<_, _> = item.keys.iter().map(|k| (k.as_str(), Arc::<str>::from(k.as_str()))).collect();
    if item.kind == QType::Score {
        let mut ambiguous = Vec::new();
        for (key, option) in item.keys.iter().zip(&item.options) {
            let id = Arc::clone(&ids[key.as_str()]);
            if ids.entry(option).or_insert(id).as_ref() != key {
                ambiguous.push(option);
            }
        }
        for option in ambiguous {
            ids.remove(option.as_str());
        }
    }
    ids
}

// The same answer list can occur in every per-question error and its trace.
// Bound the extra text per error before quoting a potentially large key.
fn answer_hint(ids: &BTreeMap<&str, Arc<str>>) -> String {
    const LIMIT: usize = 1024;
    let mut hint = String::new();
    for key in ids.keys() {
        if !hint.is_empty() {
            hint.push_str(", ");
        }
        let remaining = LIMIT.saturating_sub(hint.len());
        let Some(quoted) = (key.len() <= remaining).then(|| quote(key)).filter(|q| q.len() <= remaining) else {
            hint.push_str("...");
            break;
        };
        hint.push_str(&quoted);
    }
    hint
}

fn condition(name: &str, values: &Value, source: &Source<'_>) -> Result<Condition, String> {
    let ids = source.ids.get_or_init(|| answer_ids(source.item));
    let mut allowed = HashSet::new();
    let mut bad = Vec::new();
    for value in values.as_array().into_iter().flatten() {
        let key = match value {
            Value::String(s) => Cow::Borrowed(s.as_str()),
            Value::Array(_) | Value::Object(_) => {
                bad.push(repr(value));
                continue;
            }
            _ => Cow::Owned(text(value)),
        };
        if let Some(id) = ids.get(key.as_ref()) {
            allowed.insert(Arc::clone(id));
        } else {
            bad.push(quote(&key));
        }
    }
    if !bad.is_empty() {
        let options = source.hint.get_or_init(|| answer_hint(ids));
        return Err(format!("ask_if values [{}] for {} must be among [{options}]", bad.join(", "), quote(name)));
    }
    Ok(Condition { name: name.to_owned(), kind: source.item.kind, allowed })
}

fn wrong_type(name: &str) -> String {
    format!("ask_if names {}, not a choice, noul or score question", quote(name))
}

fn ask_names(q: &Value) -> impl Iterator<Item = &str> {
    q["ask_if"].as_object().into_iter().flat_map(Map::keys).map(String::as_str)
}

fn dependencies(q: &Value) -> impl Iterator<Item = &str> {
    q["depends_on"].as_array().into_iter().flatten().filter_map(Value::as_str)
}

/// Count distinct names per question (including unknown ones) before allocating
/// the graph or splitting rank requests. Repeated names consume just one edge.
pub(crate) fn check_limit(questions: &Map<String, Value>) -> Result<(), String> {
    let mut seen = HashSet::new();
    let mut remaining = MAX_BRANCHES;
    for q in questions.values() {
        seen.clear();
        for parent in ask_names(q).chain(dependencies(q)) {
            if seen.insert(parent) {
                remaining = remaining.checked_sub(1).ok_or_else(|| {
                    format!("depends_on / ask_if: more than {MAX_BRANCHES} dependencies (--max-branches)")
                })?;
            }
        }
    }
    Ok(())
}

fn check_shape(q: &Value, questions: &Map<String, Value>) -> Result<(), String> {
    let dep = q["depends_on"].as_array();
    let ask = q["ask_if"].as_object();
    if !q["depends_on"].is_null() && !dep.is_some_and(|d| d.iter().all(Value::is_string)) {
        return Err("depends_on must be a list of question names".into());
    }
    if !q["ask_if"].is_null() && !ask.is_some_and(|a| a.values().all(|v| v.as_array().is_some_and(|xs| !xs.is_empty())))
    {
        return Err("ask_if must map a question name to a non-empty list of its answers".into());
    }
    if let Some(x) = ask_names(q).find(|x| questions.get(*x).is_some_and(|q| q["type"] == "rank")) {
        return Err(wrong_type(x));
    }
    Ok(())
}

fn check_names(name: &str, q: &Value, questions: &Map<String, Value>) -> Result<(), String> {
    for x in dependencies(q).chain(ask_names(q)) {
        if x == name || !questions.contains_key(x) {
            return Err(format!("depends on unknown question {}", quote(x)));
        }
    }
    Ok(())
}

fn conditions(q: &Value, plain: &HashMap<&str, Source<'_>>) -> Result<Vec<Condition>, String> {
    q["ask_if"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(x, values)| {
            let source = plain.get(x.as_str()).ok_or_else(|| wrong_type(x))?;
            condition(x, values, source)
        })
        .collect()
}

struct Node<'a> {
    name: &'a str,
    question: &'a Value,
    parents: IndexSet<usize>,
    children: Vec<usize>,
    conditions: Vec<Condition>,
}

fn graph(questions: &Map<String, Value>) -> Vec<Node<'_>> {
    let index: HashMap<_, _> = questions.keys().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let mut nodes: Vec<_> = questions
        .iter()
        .map(|(name, question)| Node {
            name,
            question,
            parents: IndexSet::new(),
            children: Vec::new(),
            conditions: Vec::new(),
        })
        .collect();
    for (i, q) in questions.values().enumerate() {
        for parent in ask_names(q).chain(dependencies(q)) {
            if let Some(&j) = index.get(parent) {
                if nodes[i].parents.insert(j) {
                    nodes[j].children.push(i);
                }
            }
        }
    }
    nodes
}

/// Equivalent to scanning in request order until no new error appears. Each failure
/// reaches later questions in the same pass, earlier ones in the next. The first
/// failed name in ask_if then depends_on determines the message, even on a tie.
fn propagate(nodes: &[Node<'_>], errors: &mut Map<String, Value>) {
    if errors.is_empty() {
        return;
    }
    let mut queue = BTreeSet::new();
    for (i, node) in nodes.iter().enumerate() {
        if errors.contains_key(node.name) {
            queue.insert((0usize, i));
        }
    }
    while let Some((pass, i)) = queue.pop_first() {
        let node = &nodes[i];
        if pass > 0 {
            if errors.contains_key(node.name) {
                continue;
            }
            let Some(&parent) = node.parents.iter().find(|&&j| errors.contains_key(nodes[j].name)) else {
                continue;
            };
            let message = format!(
                "question {}: depends on question {}, which has an error",
                quote(node.name),
                quote(nodes[parent].name)
            );
            errors.insert(node.name.to_owned(), question_error(message));
        }
        for &j in &node.children {
            if !errors.contains_key(nodes[j].name) {
                let next_pass = if pass == 0 { 1 } else { pass + usize::from(j <= i) };
                queue.insert((next_pass, j));
            }
        }
    }
}

fn ordered(mut nodes: Vec<Node<'_>>, errors: &Map<String, Value>) -> Result<Gates, String> {
    let mut left = vec![0; nodes.len()];
    let mut ready = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        if errors.contains_key(node.name) {
            continue;
        }
        left[i] = node.parents.len();
        if left[i] == 0 {
            ready.push(i);
        }
    }
    let mut gates = Gates::default();
    let mut next = Vec::new();
    while !ready.is_empty() {
        for i in ready.drain(..) {
            let node = &mut nodes[i];
            if !node.conditions.is_empty() {
                gates.0.push((node.name.to_owned(), std::mem::take(&mut node.conditions)));
            }
            for &j in &node.children {
                if left[j] > 0 {
                    left[j] -= 1;
                    if left[j] == 0 {
                        next.push(j);
                    }
                }
            }
        }
        next.sort_unstable();
        std::mem::swap(&mut ready, &mut next);
    }
    let mut blocked: Vec<_> = nodes.iter().zip(left).filter(|(_, n)| *n > 0).map(|(node, _)| node.name).collect();
    if !blocked.is_empty() {
        blocked.sort_unstable();
        let names = blocked.into_iter().map(quote).collect::<Vec<_>>().join(", ");
        return Err(format!("depends_on / ask_if: a cycle among [{names}]"));
    }
    Ok(gates)
}

fn validate(
    nodes: &mut [Node<'_>],
    errors: &mut Map<String, Value>,
    per_question: bool,
    check: impl Fn(&mut Node<'_>) -> Result<(), String>,
) -> Result<(), String> {
    for node in nodes.iter_mut() {
        if errors.contains_key(node.name) {
            continue;
        }
        if let Err(reason) = check(node) {
            let message = format!("question {}: {reason}", quote(node.name));
            if !per_question {
                return Err(message);
            }
            errors.insert(node.name.to_owned(), question_error(message));
        }
    }
    propagate(nodes, errors);
    Ok(())
}

fn gated(questions: &Map<String, Value>) -> bool {
    questions.values().any(|q| !q["ask_if"].is_null() || !q["depends_on"].is_null())
}

/// Check independent cycles before any rank enters the inference queue. Keep
/// rank edges to propagate failures discovered later by a screen or choice.
pub(crate) fn admit_ranks(
    questions: &Map<String, Value>,
    errors: &mut Map<String, Value>,
    per_question: bool,
) -> Result<(), String> {
    if gated(questions) {
        let mut nodes = graph(questions);
        propagate(&nodes, errors);
        // Rank admission checks all gate shapes first. Reject self-references before sorting the remaining graph.
        validate(&mut nodes, errors, per_question, |n| check_shape(n.question, questions))?;
        validate(&mut nodes, errors, per_question, |n| check_names(n.name, n.question, questions))?;
        ordered(nodes, errors)?;
    }
    Ok(())
}

/// Keep every name until rank failures have propagated. A successful rank
/// satisfies depends_on, but cannot supply an answer to ask_if.
pub(crate) fn resolve_ranks(questions: &mut Map<String, Value>, errors: &mut Map<String, Value>) {
    if !gated(questions) {
        questions.retain(|_, q| q["type"] != "rank");
        return;
    }
    if !errors.is_empty() {
        propagate(&graph(questions), errors);
    }
    let mut ranks = HashSet::new();
    questions.retain(|name, q| {
        if q["type"] == "rank" {
            ranks.insert(name.clone());
            return false;
        }
        !errors.contains_key(name)
    });
    for q in questions.values_mut() {
        if let Some(names) = q.get_mut("depends_on").and_then(Value::as_array_mut) {
            names.retain(|n| !n.as_str().is_some_and(|s| ranks.contains(s)));
        }
    }
}

pub(crate) fn build(
    questions: &Map<String, Value>,
    items: &[Item],
    errors: &mut Map<String, Value>,
    per_question: bool,
) -> Result<Gates, String> {
    if !gated(questions) {
        return Ok(Gates::default());
    }
    check_limit(questions)?;
    let plain = items
        .iter()
        .filter(|i| matches!(i.kind, QType::Choice | QType::Noul | QType::Score))
        .map(|item| (item.name.as_str(), Source { item, ids: OnceCell::new(), hint: OnceCell::new() }))
        .collect();
    let mut nodes = graph(questions);
    // A reference to an invalid question fails before validating the gate itself.
    propagate(&nodes, errors);
    validate(&mut nodes, errors, per_question, |n| {
        check_shape(n.question, questions)?;
        check_names(n.name, n.question, questions)?;
        n.conditions = conditions(n.question, &plain)?;
        Ok(())
    })?;
    ordered(nodes, errors)
}
