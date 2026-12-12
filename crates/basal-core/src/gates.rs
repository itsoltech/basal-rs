//! Validate question dependencies before inference and apply `ask_if` to the final answers.
//! `depends_on` orders questions but never changes a prompt or suppresses an answer.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use indexmap::IndexSet;
use serde_json::{json, Map, Value};

use crate::pyjson::text;
use crate::request::{Item, QType};
use crate::trace::{argmax, quote, repr};

#[derive(Clone, Debug)]
struct Condition {
    name: String,
    kind: QType,
    allowed: HashSet<String>,
}

impl Condition {
    fn accepts(&self, answer: &Value) -> bool {
        let matches = |key: &Value| match key {
            Value::String(s) => self.allowed.contains(s),
            other => self.allowed.contains(&text(other)),
        };
        match answer["decision"].get("key") {
            Some(key) => matches(key),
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

/// The request's key is canonical. A score's displayed text is also accepted unless
/// it names two levels, including a collision with another level's key.
fn answer_ids(item: &Item) -> BTreeMap<&str, &str> {
    if item.kind == QType::Noul {
        return BTreeMap::from([("yes", "true"), ("true", "true"), ("no", "false"), ("false", "false")]);
    }
    let mut ids: BTreeMap<_, _> = item.keys.iter().map(|k| (k.as_str(), k.as_str())).collect();
    if item.kind == QType::Score {
        let mut ambiguous = Vec::new();
        for (key, option) in item.keys.iter().zip(&item.options) {
            if *ids.entry(option).or_insert(key) != key {
                ambiguous.push(option);
            }
        }
        for option in ambiguous {
            ids.remove(option.as_str());
        }
    }
    ids
}

fn condition(name: &str, values: &Value, item: &Item) -> Result<Condition, String> {
    let ids = answer_ids(item);
    let mut allowed = HashSet::new();
    let mut bad = Vec::new();
    for value in values.as_array().into_iter().flatten() {
        if value.is_array() || value.is_object() {
            bad.push(repr(value));
        } else {
            let key = text(value);
            if let Some(id) = ids.get(key.as_str()) {
                allowed.insert((*id).to_owned());
            } else {
                bad.push(quote(&key));
            }
        }
    }
    if !bad.is_empty() {
        let options = ids.keys().map(|k| quote(k)).collect::<Vec<_>>().join(", ");
        return Err(format!("ask_if values [{}] for {} must be among [{options}]", bad.join(", "), quote(name)));
    }
    Ok(Condition { name: name.to_owned(), kind: item.kind, allowed })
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

fn check_shape(q: &Value, questions: &Map<String, Value>) -> Result<(), String> {
    if q["type"] == "rank" {
        for field in ["ask_if", "depends_on"] {
            if !q[field].is_null() {
                return Err(format!("{field} is not available on a rank question"));
            }
        }
        return Ok(());
    }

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

fn conditions(
    name: &str,
    q: &Value,
    questions: &Map<String, Value>,
    plain: &HashMap<&str, &Item>,
) -> Result<Vec<Condition>, String> {
    for x in dependencies(q).chain(ask_names(q)) {
        if x == name || !questions.contains_key(x) {
            return Err(format!("depends on unknown question {}", quote(x)));
        }
    }
    q["ask_if"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(x, values)| {
            let item = plain.get(x.as_str()).ok_or_else(|| wrong_type(x))?;
            condition(x, values, item)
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

fn invalid(message: String) -> Value {
    json!({"error": message, "code": "INVALID_REQUEST"})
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
            errors.insert(node.name.to_owned(), invalid(message));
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
        if errors.contains_key(node.name) || node.question["type"] == "rank" {
            continue;
        }
        // Rank runs separately. Its name is legal in depends_on but adds no layer.
        left[i] = node.parents.iter().filter(|&&j| nodes[j].question["type"] != "rank").count();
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

pub(crate) fn build(
    questions: &Map<String, Value>,
    items: &[Item],
    errors: &mut Map<String, Value>,
    per_question: bool,
) -> Result<Gates, String> {
    if questions.values().all(|q| q["ask_if"].is_null() && q["depends_on"].is_null()) {
        return Ok(Gates::default());
    }
    // In a mixed request rank.admit checks rank fields, then all gate shapes,
    // before ordinary validation (which otherwise checks one question at a time).
    let mixed = !per_question && questions.values().any(|q| q["type"] == "rank");
    if mixed {
        for rank in [true, false] {
            for (name, q) in questions.iter().filter(|(_, q)| (q["type"] == "rank") == rank) {
                check_shape(q, questions).map_err(|why| format!("question {}: {why}", quote(name)))?;
            }
        }
    }
    let plain = items
        .iter()
        .filter(|i| matches!(i.kind, QType::Choice | QType::Noul | QType::Score))
        .map(|i| (i.name.as_str(), i))
        .collect();
    let mut nodes = graph(questions);
    // A reference to an invalid question fails before validating the gate itself.
    propagate(&nodes, errors);
    for node in &mut nodes {
        if errors.contains_key(node.name) {
            continue;
        }
        let shape = if mixed { Ok(()) } else { check_shape(node.question, questions) };
        match shape.and_then(|()| conditions(node.name, node.question, questions, &plain)) {
            Ok(conditions) => node.conditions = conditions,
            Err(reason) => {
                let message = format!("question {}: {reason}", quote(node.name));
                if !per_question {
                    return Err(message);
                }
                errors.insert(node.name.to_owned(), invalid(message));
            }
        }
    }
    propagate(&nodes, errors);
    ordered(nodes, errors)
}
