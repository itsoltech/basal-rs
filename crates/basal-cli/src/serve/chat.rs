//! Opt-in POST /v1/chat/completions. The classifier submits one native choice to the default
//! model. The sidecar has independent admission and only contacts an operator-configured server.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context};
use axum::body::{Body, Bytes};
use axum::extract::{rejection::BytesRejection, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Extension;
use basal_core::prompt::{lang_of, Lang, PromptFormat};
use basal_core::request::Dialect;
use futures_util::stream;
use regex::Regex;
use reqwest::{Client, Url};
use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;

use super::{
    dispatch, native, openai, systemone, App, DispatchError, LargeBodyPermit, RequestModel, SystemOneDecodePermit,
};

#[derive(clap::Args, Default, Clone, Debug)]
#[group(id = "ChatOptions")]
pub(crate) struct Options {
    /// Answer numbered classification prompts with one native choice decision.
    #[arg(long, value_enum, default_value = "off")]
    chat_classify: crate::mcp::Switch,
    /// Relay chat to a running OpenAI-compatible server (implied by --chat-url).
    #[arg(long, value_parser = ["off", "sidecar"])]
    chat: Option<String>,
    /// Base URL of the chat server, optionally ending in /v1.
    #[arg(long)]
    chat_url: Option<ChatUrl>,
    /// Model name sent to the chat server.
    #[arg(long)]
    chat_name: Option<String>,
    /// Fallback served name for --chat-url. Use serve-upstream to start local vLLM.
    #[arg(long)]
    chat_model: Option<String>,
    /// Maximum concurrent sidecar responses, including streams (default 64).
    #[arg(long)]
    chat_max_requests: Option<usize>,
}

// A deployment URL can contain private query parameters.
#[derive(Clone)]
struct ChatUrl(Url);

impl std::fmt::Debug for ChatUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<chat server>")
    }
}

impl std::str::FromStr for ChatUrl {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let url = Url::parse(s).map_err(|_| "expected a chat server URL")?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || url.port() == Some(0)
            || url.fragment().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err("give http:// or https:// and a host, without credentials or fragment");
        }
        Ok(Self(url))
    }
}

pub(crate) struct Chat(Mode);

enum Mode {
    Classify(Arc<Classifier>),
    Sidecar(Arc<Sidecar>),
}

impl Options {
    pub(crate) fn build(&self) -> anyhow::Result<Option<Chat>> {
        let classify = matches!(self.chat_classify, crate::mcp::Switch::On);
        let Some(ChatUrl(base)) = &self.chat_url else {
            ensure!(
                self.chat.as_deref() != Some("sidecar")
                    && self.chat_name.is_none()
                    && self.chat_model.is_none()
                    && self.chat_max_requests.is_none(),
                "chat sidecar needs --chat-url (use serve-upstream for local vLLM)"
            );
            if !classify {
                return Ok(None);
            }
            let classifier = Arc::new(Classifier::new()?);
            return Ok(Some(Chat(Mode::Classify(classifier))));
        };
        ensure!(self.chat.as_deref() != Some("off"), "--chat-url conflicts with --chat off");
        ensure!(!classify, "--chat sidecar and --chat-classify on both serve POST /v1/chat/completions: choose one");
        let name = self
            .chat_name
            .as_deref()
            .or_else(|| {
                let model = self.chat_model.as_deref()?;
                let path = std::path::Path::new(model);
                if path.is_dir() {
                    path.file_name()?.to_str()
                } else {
                    Some(model)
                }
            })
            .filter(|s| !s.trim().is_empty())
            .context("--chat-url needs --chat-name or --chat-model")?;
        let limit = self.chat_max_requests.unwrap_or(64);
        ensure!((1..=Semaphore::MAX_PERMITS).contains(&limit), "invalid --chat-max-requests");
        let path = base.path().trim_end_matches('/');
        let path = path.strip_suffix("/v1").unwrap_or(path);
        let endpoint = |suffix: &str| {
            let mut url = base.clone();
            url.set_path(&format!("{path}{suffix}"));
            url
        };
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .no_zstd()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(600))
            .build()
            .context("building chat client")?;
        let sidecar = Sidecar {
            client,
            name: name.to_owned(),
            limit,
            slots: Arc::new(Semaphore::new(limit)),
            url: endpoint("/v1/chat/completions"),
            health: endpoint("/health"),
            probe: Mutex::new(Probe::default()),
        };
        Ok(Some(Chat(Mode::Sidecar(Arc::new(sidecar)))))
    }
}

impl Chat {
    pub(super) fn uses_local_model(&self) -> bool {
        matches!(&self.0, Mode::Classify(_))
    }

    pub(super) fn status(&self) -> Option<Value> {
        let Mode::Sidecar(chat) = &self.0 else { return None };
        Some(json!({"model":chat.name, "ready":chat.ready(), "requests":chat.limit - chat.slots.available_permits(),
            "max_requests":chat.limit}))
    }
}

pub(super) async fn completions(
    State(app): State<Arc<App>>,
    label: Option<Extension<RequestModel>>,
    large: Option<Extension<LargeBodyPermit>>,
    Extension(SystemOneDecodePermit(decoding)): Extension<SystemOneDecodePermit>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let arrived = Instant::now();
    let Some(chat) = &app.chat else { return StatusCode::NOT_FOUND.into_response() };
    let body = match body {
        Ok(body) => body,
        Err(e) => return openai::Error::body(e.status(), e.body_text()).into_response(),
    };
    if native::is_multipart(&headers) {
        return invalid(None, "this route takes JSON; multipart/form-data is for /v1/systemone and /v1/basal");
    }
    let large = large.map(|Extension(p)| p);
    let permits = (large.clone(), decoding);
    let classifier = match &chat.0 {
        Mode::Sidecar(sidecar) => return sidecar.proxy(headers.get(header::ACCEPT).cloned(), body, permits).await,
        Mode::Classify(classifier) => classifier.clone(),
    };
    let max_options = app
        .model_metadata
        .iter()
        .find(|model| model["name"] == app.default_model)
        .and_then(|model| model["prompt_format"].as_u64())
        .and_then(|format| PromptFormat::parse(format).ok())
        .unwrap_or_default()
        .max_options();

    // List and language recognition can scan the entire prompt. Keep both permits with the CPU work.
    let translated = tokio::task::spawn_blocking(move || {
        let _permits = permits;
        classifier.translate(&body, max_options)
    })
    .await;
    let pick = match translated {
        Ok(Ok(pick)) => pick,
        Ok(Err(e)) => return invalid(e.param.as_deref(), &e.message),
        Err(_) => return openai::Error::internal("chat decoder failed").into_response(),
    };
    let model = app.default_model.clone();
    match dispatch(app, pick.request, Dialect::Upstream, arrived, label.map(|Extension(l)| l), large).await {
        Ok((result, timing)) => match completion(result, pick.options, pick.logprobs, &model) {
            Some(reply) => (super::timing_headers(timing), super::stats::counted_json(reply)).into_response(),
            None => openai::Error::internal("invalid choice answer").into_response(),
        },
        Err(DispatchError::Api(e)) => {
            let (status, error) = super::error_parts(Dialect::Upstream, e);
            match status {
                StatusCode::SERVICE_UNAVAILABLE => openai::Error::overloaded("engine unavailable").into_response(),
                status if status.is_client_error() => {
                    invalid(None, error["error"].as_str().unwrap_or("invalid request"))
                }
                _ => openai::Error::internal("engine failure").into_response(),
            }
        }
        Err(DispatchError::Overloaded { upstream, .. }) => openai::Error::overloaded(upstream).into_response(),
        Err(DispatchError::Stopped) => openai::Error::internal("engine stopped").into_response(),
    }
}

fn invalid(param: Option<&str>, message: &str) -> Response {
    super::error_response(
        StatusCode::BAD_REQUEST,
        json!({"error":{
            "type":"invalid_request_error", "message":message, "param":param, "code":null
        }}),
    )
}

struct Invalid {
    param: Option<String>,
    message: String,
}

impl Invalid {
    fn new(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self { param: Some(param.into()), message: message.into() }
    }

    fn body(message: impl Into<String>) -> Self {
        Self { param: None, message: message.into() }
    }
}

struct Pick {
    request: Value,
    options: Map<String, Value>,
    logprobs: Option<usize>,
}

fn read_object(bytes: &[u8]) -> Result<Value, Invalid> {
    let value = native::read_json(bytes).map_err(Invalid::body)?;
    if !value.is_object() {
        return Err(Invalid::body("the request body must be a JSON object"));
    }
    systemone::valid_json_value(&value, 0).map_err(Invalid::body)?;
    Ok(value)
}

fn settings(body: &Value) -> Result<Option<usize>, Invalid> {
    for (field, why) in [
        ("stream", r#"streaming is not supported: send "stream": false"#),
        ("tools", "tools are not supported"),
        ("tool_choice", "tools are not supported"),
        ("functions", "functions are not supported"),
        ("function_call", "functions are not supported"),
        ("audio", "audio output is not supported"),
        ("prediction", "predicted outputs are not supported"),
    ] {
        let v = &body[field];
        if !(v.is_null()
            || v == false
            || v.as_f64() == Some(0.0)
            || v.as_array().is_some_and(Vec::is_empty)
            || v.as_object().is_some_and(Map::is_empty))
        {
            return Err(Invalid::new(field, why));
        }
    }
    if !body["n"].is_null() && body["n"].as_u64() != Some(1) {
        return Err(Invalid::new("n", "n must be 1: the answer is the decision's argmax"));
    }
    if !body["logprobs"].is_null() && !body["logprobs"].is_boolean() {
        return Err(Invalid::new("logprobs", "logprobs must be true or false"));
    }
    let k = match &body["top_logprobs"] {
        Value::Null => 0,
        v => v
            .as_u64()
            .filter(|&n| n <= 20)
            .ok_or_else(|| Invalid::new("top_logprobs", "top_logprobs must be a whole number from 0 to 20"))?,
    };
    if !body["response_format"].is_null() && body["response_format"]["type"] != "text" {
        return Err(Invalid::new("response_format", r#"response_format must be {"type": "text"}"#));
    }
    Ok((body["logprobs"] == true).then_some(k as usize))
}

fn text(content: Value, index: usize) -> Result<String, Invalid> {
    match content {
        Value::String(s) => Ok(s),
        Value::Array(parts) => {
            let mut out = String::new();
            for (i, part) in parts.iter().enumerate() {
                let s = part["text"].as_str().filter(|_| part["type"] == "text").ok_or_else(|| {
                    Invalid::new(
                        format!("messages[{index}].content[{i}]"),
                        "only text parts are supported (no image or audio parts)",
                    )
                })?;
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(s);
            }
            Ok(out)
        }
        _ => Err(Invalid::new(
            format!("messages[{index}].content"),
            "a message's content must be a string or a list of text parts",
        )),
    }
}

fn messages(body: &mut Value) -> Result<(String, String), Invalid> {
    let messages = body["messages"]
        .as_array_mut()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| Invalid::new("messages", "missing required parameter: 'messages'"))?;
    let mut system = None::<String>;
    let mut user = None;
    for (i, msg) in messages.iter_mut().enumerate() {
        if !msg.is_object() {
            return Err(Invalid::new(format!("messages[{i}]"), "a message must be an object"));
        }
        match msg["role"].as_str() {
            Some("system" | "developer") => {
                let s = text(msg["content"].take(), i)?;
                if let Some(instr) = &mut system {
                    instr.push('\n');
                    instr.push_str(&s);
                } else {
                    system = Some(s);
                }
            }
            Some("user") => user = Some(text(msg["content"].take(), i)?),
            _ => {
                return Err(Invalid::new(
                    format!("messages[{i}].role"),
                    "one classification turn: system (or developer) and user messages only",
                ))
            }
        }
    }
    Ok((
        system.unwrap_or_default(),
        user.ok_or_else(|| Invalid::new("messages", "a user message with the text to classify is required"))?,
    ))
}

/// Numbered lists and the bounded English/Polish "0 for none" grammar of basal/chat.py.
/// Compile once when the operator opts in. A malformed built-in pattern is a startup error.
struct Classifier {
    item: Regex,
    none: Regex,
    clause: Regex,
    pre: Regex,
    forbid: Regex,
    conjunction: Regex,
    post: Regex,
}

#[derive(Default)]
struct List<'a> {
    first: usize,
    last: usize,
    items: Vec<(usize, &'a str)>,
}

impl Classifier {
    fn new() -> Result<Self, regex::Error> {
        let filler = r#"(?:\s+["'«„(\[`]*(?:(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|with|as|the|a|an|option|number|digit|value|code|label|category|choice|jako|(?:cyfr|liczb|opcj|wartoś|kod|numer)\w*))"#;
        let predicate = concat!(
            r"(?:allowed|valid|permitted|used|accepted|acceptable|returned|chosen|selected|answered|supported|available|",
            r"(?:a\s+(?:valid|permitted|allowed|legal|possible)|an\s+(?:acceptable|allowed))\s+",
            r"(?:answer|choice|reply|response|option|label|category|value)|an\s+(?:option|answer)|a\s+choice|",
            r"the\s+(?:answer|choice|reply|response|option)|for\s+none)"
        );
        Ok(Self {
            item: Regex::new(r"^\s*(?:\[([0-9]{1,3})\]|\(?([0-9]{1,3})\s*[.):–-]|([0-9]{1,3})\s*=)\s*(\S.*)$")?,
            none: Regex::new(concat!(
                r"(?i)\b(?:none|nothing|neither|others?|not\s+(?:listed|any|(?:find|see|match)\s+any)|",
                r"no\s+\w+\s+(?:fits?|applies|matches)|żaden|żadn(?:a|e|y|ej|ego|ych|ym|ą)|nic|braku?|",
                r"inn(?:a|e|y|i|ej|ego|ych|ym|ą))\b"
            ))?,
            clause: Regex::new(r"(?i)\b(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|([,.;:!?])")?,
            pre: Regex::new(&format!(
                concat!(
                    r"(?i)\b(?:(?:don['’]?t|do\s+not|mustn['’]?t|must\s+not|can['’]?t|cannot|shouldn['’]?t|",
                    r"should\s+not|won['’]?t|will\s+not|may\s+not|never|not|no\s+longer|nie(?:\s+(?:wolno|należy))?|",
                    r"nigdy(?:\s+nie)?)(?:\s+(?:ever|just|simply|directly|only|also|even|be))?\s+",
                    r"(?:(?:answer|reply|repli|respond|return|output|pick|choos|select|giv|emit|say|writ|enter|send|",
                    r"provid|produc|print|report|odpowiadaj|odpowiadani|odpowiedz|odpowiedź|zwracaj|zwróć|używaj|użyj|",
                    r"wybieraj|wybierz|podawaj|podaj|wpisuj|wpisz|pisz|wysyłaj|wyślij)\w*|use|used|using|typ(?:e|ing|ed)|",
                    r"odpowiadać|odpowiedzieć|zwracać|zwrócić|używać|użyć|wybierać|wybrać|podawać|podać|wpisywać|wpisać|",
                    r#"pisać|wysyłać){0}{{0,4}}|(?:not|nie){0}{{0,3}}|no)\s+["'«„“‘(\[`]*$"#
                ),
                filler
            ))?,
            forbid: Regex::new(concat!(
                r"(?i)\b(?:never|(?:forbid|prohibit|avoid|disallow|zabroni|unikaj)\w*|nigdy|nie\s+(?:wolno|należy))",
                r#"(?:\s+["'«„(\[`]*(?:(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|\w+(?:['’-]\w+)*)){0,4}\s+["'«„“‘(\[`]*$"#
            ))?,
            conjunction: Regex::new(
                r"(?i)\b(?:if|when|unless|and|or|but|then|so|yet|jeśli|jeżeli|gdy|gdyby|i|oraz|ale|lecz)\b",
            )?,
            post: Regex::new(&format!(
                concat!(
                    r#"(?i)^["'»”’)\]`]*\s*(?:(?:is|are|(?:should|must)\s+be)\s+"#,
                    r"(?:(?:never|no\s+longer|not)\s+{0}|(?:(?:strictly|completely|explicitly)\s+)?",
                    r"(?:forbidden|prohibited|disallowed|invalid|unacceptable))|(?:isn|aren)['’]?t\s+{0}|",
                    r"(?:(?:should|must|can|will|may)\s+(?:never|not)|(?:shouldn|mustn|can|won)['’]?t|cannot)\s+",
                    r"(?:be\s+(?:used|returned|chosen|selected|answered|accepted|allowed|valid|permitted|acceptable|",
                    r"(?:the|an?)\s+(?:(?:valid|acceptable)\s+)?(?:answer|choice|reply|response|option))|appear)|",
                    r"(?:(?:does|do|must|should)\s+not|(?:doesn|don|can|mustn|shouldn)['’]?t|cannot)\s+",
                    r"(?:mean|represent|stand\s+for|indicate|signify|denote|be\s+used)|",
                    r"jest\s+(?:zabroni|niedozwol|nieprawid|nieważn|niedopuszczaln)\w*|",
                    r"nie\s+(?:jest\s+(?:dozwol|prawid|ważn|dopuszczaln|używan|poprawn|odpowiedzi|opcj)\w*|",
                    r"oznacza\w*|wolno|(?:może|powinn\w*)\s+być))\b"
                ),
                predicate
            ))?,
        })
    }

    fn item<'a>(&self, line: &'a str) -> Option<(usize, &'a str)> {
        let c = self.item.captures(line)?;
        let number = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3))?;
        Some((number.as_str().parse().ok()?, c.get(4)?.as_str().trim_end()))
    }

    fn list<'a>(&self, text: &'a str, unique: bool) -> Result<Option<List<'a>>, Invalid> {
        let mut found = None;
        let mut count = 0;
        let mut run = List::default();
        for (i, line) in text.split('\n').chain(["<end>"]).enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let item = self.item(line);
            if let (Some((n, value)), Some(&(prev, _))) = (item, run.items.last()) {
                if (n == prev + 1 && (prev != 0 || run.items.len() == 1))
                    || (n == 0 && prev != 0 && run.items[0].0 != 0)
                {
                    run.items.push((n, value));
                    run.last = i;
                    continue;
                }
            }
            if run.items.iter().filter(|(n, _)| *n != 0).count() >= 2 {
                if !unique {
                    return Ok(Some(run));
                }
                count += 1;
                if found.is_none() {
                    found = Some(std::mem::take(&mut run));
                }
            }
            run.items.clear();
            if let Some((n @ (0 | 1), value)) = item {
                run.first = i;
                run.last = i;
                run.items.push((n, value));
            }
        }
        if count > 1 {
            return Err(Invalid::new(
                "messages",
                format!("the user message holds {count} numbered lists: put the options in a system message"),
            ));
        }
        Ok(found)
    }

    fn said_zero(&self, line: &str) -> bool {
        if !line.contains('0') {
            return false;
        }
        // Only inspect zeroes within 48 Unicode characters of a whole word on this line.
        self.none.find_iter(line).any(|word| {
            let before = line[..word.start()].char_indices().rev().take(49);
            let after = line[word.end()..].char_indices().take(49).map(|(i, c)| (word.end() + i, c));
            before.chain(after).any(|(i, c)| c == '0' && self.positive_zero(&line[..i], &line[i + 1..]))
        })
    }

    fn positive_zero(&self, before: &str, after: &str) -> bool {
        let word = |c: char| c.is_alphanumeric() || c == '_';
        if before.ends_with(['.', ','])
            || before.ends_with(word)
            || after.starts_with(word)
            || (after.starts_with(['.', ',']) && after[1..].starts_with(|c: char| c.is_numeric()))
        {
            return false;
        }
        let end = after.char_indices().nth(95).map_or(after.len(), |(i, _)| i);
        if self.post.is_match(&after[..end]) {
            return false;
        }
        let start = before.char_indices().rev().nth(95).map_or(0, |(i, _)| i);
        // Preserve the character before the search window for word boundaries (e.g. the end of "piano").
        let clause = start
            + self.clause.captures_iter(&before[start..]).filter_map(|m| m.get(1).map(|s| s.end())).last().unwrap_or(0);
        if self.pre.is_match_at(before, clause) {
            return false;
        }
        // A prohibition cannot span a conjunction ("Never guess and reply 0 if none apply").
        let prefix = &before[clause..];
        let last = self
            .conjunction
            .find_iter(prefix)
            .filter(|m| !(m.as_str().eq_ignore_ascii_case("i") && prefix[m.end()..].starts_with('.')))
            .last()
            .map_or(0, |m| m.end());
        !self.forbid.is_match_at(before, clause + last)
    }

    fn translate(&self, bytes: &[u8], max: usize) -> Result<Pick, Invalid> {
        let mut body = read_object(bytes)?;
        let logprobs = settings(&body)?;
        let (mut instr, state) = messages(&mut body)?;
        let system = self.list(&instr, false)?;
        let in_system = system.is_some();
        let list = match system {
            Some(list) => list,
            None => self.list(&state, true)?.ok_or_else(|| {
                Invalid::new(
                    "messages",
                    "no numbered list of options in the messages (one option per line, from 1 without a gap)",
                )
            })?,
        };
        let basal = &body["basal"];
        if !basal.is_null() && !basal.is_object() {
            return Err(Invalid::new("basal", r#""basal" must be an object, e.g. {"none": true}"#));
        }
        let zero = list.items.iter().find(|(n, _)| *n == 0).map(|&(_, label)| label);
        let use_zero = match basal.get("none") {
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(Invalid::new("basal.none", "basal.none must be true or false")),
            None => {
                let outside = |text: &str| {
                    text.split('\n')
                        .enumerate()
                        .any(|(i, line)| !(list.first..=list.last).contains(&i) && self.said_zero(line))
                };
                zero.is_some()
                    || if in_system {
                        outside(&instr)
                    } else {
                        instr.split('\n').any(|line| self.said_zero(line)) || outside(&state)
                    }
            }
        };
        let n = list.items.len() - usize::from(zero.is_some()) + usize::from(use_zero);
        if n > max {
            return Err(Invalid::new("messages", format!("{n} options, at most {max} for this model")));
        }
        let pl = (instr.is_empty() || (use_zero && zero.is_none()))
            && (lang_of(&state) == Lang::Pl || lang_of(&instr) == Lang::Pl);
        let mut options = Map::with_capacity(n);
        for (n, label) in list.items {
            if n != 0 {
                options.insert(n.to_string(), label.into());
            }
        }
        if use_zero {
            options.insert("0".into(), zero.unwrap_or(if pl { "Żadna z opcji" } else { "None of the options" }).into());
        }
        if instr.is_empty() {
            instr = if pl {
                "Która z ponumerowanych opcji pasuje do tekstu?"
            } else {
                "Which numbered option fits the text?"
            }
            .into();
        }
        let mut request = json!({"questions":{"pick":{"type":"choice","criteria":options}}});
        request["state"] = state.into();
        request["questions"]["pick"]["instructions"] = instr.into();
        Ok(Pick { request, options, logprobs })
    }
}

fn completion(out: Value, options: Map<String, Value>, logprobs: Option<usize>, model: &str) -> Option<Value> {
    let pick = &out["answers"]["pick"];
    let choice = pick["choice"].as_str()?;
    let probs = pick["probabilities"].as_object()?;
    if !options.contains_key(choice) || !pick["confidence"].is_number() {
        return None;
    }
    let lp = if let Some(k) = logprobs {
        let mut ranked =
            options.keys().map(|key| Some((key, probs.get(key)?.as_f64()?))).collect::<Option<Vec<_>>>()?;
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let token = |text: &str, p: f64| {
            json!({"token":text, "bytes":text.as_bytes(),
            "logprob": if p > 0.0 { p.ln() } else { -9999.0 }})
        };
        let mut best = token(choice, probs.get(choice)?.as_f64()?);
        best["top_logprobs"] = Value::Array(ranked.into_iter().take(k).map(|(key, p)| token(key, p)).collect());
        json!({"content":[best],"refusal":null})
    } else {
        Value::Null
    };
    let n = out["usage"]["input_tokens"].as_u64().unwrap_or_default();
    let mut reply = json!({
        "id":format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        "object":"chat.completion", "created":SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs(),
        "model":model, "choices":[{"index":0,"message":{"role":"assistant","content":choice},
            "finish_reason":"stop","logprobs":lp}],
        "usage":{"prompt_tokens":n,"completion_tokens":1,"total_tokens":n.saturating_add(1)},
        "basal":{"probabilities":probs,"confidence":pick["confidence"]}
    });
    reply["basal"]["options"] = Value::Object(options);
    Some(reply)
}

struct Sidecar {
    client: Client,
    name: String,
    url: Url,
    health: Url,
    slots: Arc<Semaphore>,
    limit: usize,
    probe: Mutex<Probe>,
}

#[derive(Default)]
struct Probe {
    last: Option<Instant>,
    ready: Option<bool>,
}

impl Sidecar {
    /// A status read schedules at most one probe every five seconds, without delaying engine health.
    /// The first chat request can use the configured endpoint directly while readiness is unknown.
    fn ready(self: &Arc<Self>) -> bool {
        let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if probe.last.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            let now = Instant::now();
            probe.last = Some(now);
            let chat = self.clone();
            tokio::spawn(async move {
                let ready = chat
                    .client
                    .get(chat.health.clone())
                    .timeout(Duration::from_secs(2))
                    .send()
                    .await
                    .is_ok_and(|r| r.status() == StatusCode::OK);
                let mut probe = chat.probe.lock().unwrap_or_else(|e| e.into_inner());
                if probe.last == Some(now) {
                    probe.ready = Some(ready);
                }
            });
        }
        probe.ready.unwrap_or(false)
    }

    async fn proxy(
        self: &Arc<Self>,
        accept: Option<HeaderValue>,
        body: Bytes,
        permits: (Option<LargeBodyPermit>, LargeBodyPermit),
    ) -> Response {
        let ready = self.probe.lock().unwrap_or_else(|e| e.into_inner()).ready;
        if ready == Some(false) && !self.ready() {
            return busy("the chat server is not running", "5");
        }
        let Ok(slot) = self.slots.clone().try_acquire_owned() else {
            return busy(&format!("{} chat requests in flight (--chat-max-requests): try again", self.limit), "1");
        };
        let large = body.len() > 1024 * 1024;
        let name = self.name.clone();
        let prepare = move || {
            let _permits = permits;
            let mut request = read_object(&body).map_err(|_| "the request body must be a JSON object")?;
            if has_external_media(&request) {
                return Err("external media URLs are not allowed in chat messages; send inline data: URLs instead");
            }
            request["model"] = name.into();
            let bytes = serde_json::to_vec(&request).map_err(|_| "invalid chat request")?;
            Ok((bytes, slot))
        };
        let prepared = if large {
            match tokio::task::spawn_blocking(prepare).await {
                Ok(result) => result,
                Err(_) => return openai::Error::internal("chat decoder failed").into_response(),
            }
        } else {
            prepare()
        };
        let (bytes, slot) = match prepared {
            Ok(data) => data,
            Err(e) => return proxy_error(StatusCode::BAD_REQUEST, e),
        };
        // Build new headers: never send the client's key, cookies or hop-by-hop fields.
        let mut request = self
            .client
            .post(self.url.clone())
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT_ENCODING, "identity")
            .body(bytes);
        if let Some(accept) = accept {
            request = request.header(header::ACCEPT, accept);
        }
        let upstream = match request.send().await {
            Ok(response) => {
                self.probe.lock().unwrap_or_else(|e| e.into_inner()).ready.get_or_insert(true);
                response
            }
            Err(error) => {
                if error.is_connect() {
                    let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
                    probe.ready = Some(false);
                    probe.last = Some(Instant::now());
                }
                return proxy_error(StatusCode::BAD_GATEWAY, "the chat server did not answer");
            }
        };
        let status = upstream.status();
        let mut headers = HeaderMap::new();
        for name in [header::CONTENT_TYPE, header::CACHE_CONTROL, header::CONTENT_ENCODING, header::RETRY_AFTER] {
            if let Some(value) = upstream.headers().get(&name) {
                headers.insert(name, value.clone());
            }
        }
        // No detached relay task or buffering. EOF, an error and client disconnect all drop the
        // response and its admission slot together. Stream errors never contain the sidecar URL.
        let chunks = stream::try_unfold((upstream, slot), |(mut response, slot)| async move {
            let bytes = response.chunk().await.map_err(reqwest::Error::without_url)?;
            Ok::<_, reqwest::Error>(bytes.map(|chunk| (chunk, (response, slot))))
        });
        (status, headers, Body::from_stream(chunks)).into_response()
    }
}

fn proxy_error(status: StatusCode, message: &str) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    super::error_response(
        status,
        json!({"error":{"type":kind, "message":message, "param":null, "code":status.as_u16()}}),
    )
}

fn busy(message: &str, retry: &'static str) -> Response {
    let mut response = proxy_error(StatusCode::SERVICE_UNAVAILABLE, message);
    response.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static(retry));
    response
}

fn has_external_media(body: &Value) -> bool {
    body["messages"].as_array().into_iter().flatten().any(|message| {
        message["content"].as_array().into_iter().flatten().any(|part| {
            let text = part["type"] == "text";
            part.as_object().is_some_and(|fields| {
                fields.iter().any(|(key, value)| {
                    let key = key.to_ascii_lowercase();
                    (media_key(&key)
                        || key.ends_with("_url")
                        || (!text && matches!(key.as_str(), "url" | "data" | "file_data")))
                        && external(value, &key)
                })
            })
        })
    })
}

fn media_key(key: &str) -> bool {
    matches!(
        key,
        "image" | "audio" | "video" | "source" | "input_audio" | "input_image" | "input_video" | "file" | "input_file"
    ) || key.ends_with("_embeds")
}

/// Called only after bounded JSON depth validation. URL fields need a data: URL. Raw base64
/// is also legal in data, audio and embedding fields, including payloads starting with "//".
fn external(value: &Value, parent: &str) -> bool {
    let raw = matches!(parent, "data" | "file_data");
    let embeds = parent.ends_with("_embeds");
    match value {
        Value::String(s) => {
            let s = s.trim_start();
            if s.get(..5).is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:")) {
                return false;
            }
            !(raw || embeds || parent == "input_audio") || s.contains(':')
        }
        Value::Array(values) => values.iter().any(|v| external(v, parent)),
        Value::Object(fields) => fields.iter().any(|(key, value)| {
            let key = key.to_ascii_lowercase();
            if key == "url" || key.ends_with("_url") {
                external(value, "url")
            } else if embeds {
                external(value, parent)
            } else if media_key(&key) || matches!(key.as_str(), "data" | "file_data") {
                external(value, &key)
            } else {
                raw && external(value, parent)
            }
        }),
        _ => false,
    }
}
