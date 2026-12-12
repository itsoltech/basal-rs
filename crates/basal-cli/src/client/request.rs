//! Construct requests without introducing a second question or calibration contract.

use anyhow::{bail, ensure, Context, Result};
use basal_core::request::Dialect;
use serde_json::{json, Map, Value};

use crate::cascade_json::ParsedInput;

use super::{ClientArgs, Failure};

pub(super) struct Requests {
    pub(super) dialect: Dialect,
    template: Option<ParsedInput>,
    model: Option<String>,
    state_pointer: Option<String>,
    pub(super) value: bool,
}

pub(super) fn model_name(name: &str) -> String {
    crate::models::find(name).map_or_else(|| name.to_string(), |m| m.name().to_string())
}

fn criteria(values: &[String]) -> Result<Map<String, Value>> {
    let mut map = Map::new();
    for value in values {
        let (key, description) = match value.split_once('=') {
            Some((key, description)) => (key, Value::String(description.to_string())),
            None => (value.as_str(), Value::Null),
        };
        ensure!(!key.is_empty(), "empty option key");
        ensure!(!map.contains_key(key), "duplicate option key {key:?}");
        map.insert(key.to_string(), description);
    }
    Ok(map)
}

fn request_json(bytes: &[u8], model: Option<&str>) -> serde_json::Result<ParsedInput> {
    match model {
        Some(name) => ParsedInput::parse(bytes, name.starts_with("cascade-")),
        None => ParsedInput::request(bytes, |name| name.starts_with("cascade-")),
    }
}

impl Requests {
    pub fn new(args: &ClientArgs) -> Result<Self> {
        let model = match &args.model {
            Some(model) => {
                ensure!(!model.trim().is_empty(), "--model cannot be empty");
                Some(model.clone())
            }
            None => super::environment("BASAL_MODEL")?,
        };
        let template = if let Some(path) = &args.template {
            // Templates are configuration, not streaming data; bound them before allocating their content.
            let file = std::fs::File::open(path).with_context(|| format!("opening template {}", path.display()))?;
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut std::io::Read::take(file, args.max_input_bytes as u64 + 1), &mut bytes)
                .with_context(|| format!("reading template {}", path.display()))?;
            ensure!(bytes.len() <= args.max_input_bytes, "template exceeds --max-input-bytes");
            let template =
                if args.local { ParsedInput::parse(&bytes, false) } else { request_json(&bytes, model.as_deref()) };
            Some(template.context("parsing request template")?)
        } else if let Some(ask) = &args.ask {
            ensure!(!ask.trim().is_empty(), "--ask cannot be empty");
            let question = if !args.choice.is_empty() {
                json!({"type":"choice", "instructions":ask, "criteria":criteria(&args.choice)?})
            } else if !args.level.is_empty() {
                json!({"type":"score", "instructions":ask, "criteria":args.level})
            } else if !args.label.is_empty() {
                json!({"type":"multi", "instructions":ask, "criteria":criteria(&args.label)?, "threshold":args.threshold})
            } else {
                json!({"type":"noul", "instructions":ask})
            };
            Some(json!({"questions":{"result":question}}).into())
        } else {
            None
        };
        let dialect = if args.upstream { Dialect::Upstream } else { Dialect::TypeSafe };
        let requests = Self { dialect, template, model, state_pointer: args.state_pointer.clone(), value: args.value };
        if let Some(template) = &requests.template {
            let template = &template.value;
            ensure!(template.is_object(), "template must be a request object containing questions");
            let mut probe = template.clone();
            probe["state"] = json!("");
            probe["model"] = json!("client-validation");
            requests.validate(&probe).map_err(|e| anyhow::anyhow!(e.message)).context("invalid request template")?;
            if args.value {
                ensure!(
                    probe["questions"].as_object().is_some_and(|q| q.len() == 1),
                    "--value requires exactly one question"
                );
            }
        }
        Ok(requests)
    }

    /// The request/template name is a fallback; an explicit CLI/environment override wins.
    pub fn configured_model(&self) -> Option<&str> {
        self.model.as_deref().or_else(|| self.template.as_ref()?.value.get("model")?.as_str())
    }

    pub fn decode_json(&self, bytes: &[u8]) -> serde_json::Result<ParsedInput> {
        if self.template.is_some() {
            // A JSON state can contain a field named "model" unrelated to the request target.
            ParsedInput::parse(bytes, self.configured_model().is_some_and(|name| name.starts_with("cascade-")))
        } else {
            request_json(bytes, self.model.as_deref())
        }
    }

    /// Builds the request for one input record. With `echo` the input is returned unchanged for the output envelope
    /// and the request gets a copy; without it the input is consumed and its state moves into the request.
    pub fn build(&self, mut input: ParsedInput, echo: bool) -> (Option<Value>, Result<ParsedInput, Failure>) {
        let body = self.body(&mut input.value, echo).map(|value| ParsedInput {
            value,
            duplicate_keys: input.duplicate_keys || self.template.as_ref().is_some_and(|t| t.duplicate_keys),
        });
        (echo.then_some(input.value), body)
    }

    fn body(&self, input: &mut Value, echo: bool) -> Result<Value, Failure> {
        let extract = |value: &mut Value| if echo { value.clone() } else { value.take() };
        let mut body = match &self.template {
            Some(template) => {
                let state = match &self.state_pointer {
                    Some(pointer) => input
                        .pointer_mut(pointer)
                        .ok_or_else(|| Failure::message("input", format!("missing state at {pointer:?}")))?,
                    None => input,
                };
                let mut body = template.value.clone();
                body["state"] = extract(state);
                body
            }
            None => extract(input),
        };
        let Some(object) = body.as_object_mut() else {
            return Err(Failure::message("input", "request must be a JSON object"));
        };
        if self.value && object.get("questions").and_then(Value::as_object).is_none_or(|q| q.len() != 1) {
            return Err(Failure::message("input", "--value requires exactly one question"));
        }
        if let Some(model) = &self.model {
            object.insert("model".into(), json!(model_name(model)));
        } else if let Some(model) = object.get("model").and_then(Value::as_str) {
            object.insert("model".into(), json!(model_name(model)));
        } else if self.dialect == Dialect::Upstream && object.contains_key("model") {
            return Err(Failure::message("input", "model must be a string"));
        }
        Ok(body)
    }

    pub fn validate(&self, body: &Value) -> Result<(), Failure> {
        if self.dialect == Dialect::Upstream {
            if body.get("trace").is_some_and(|v| !v.is_boolean()) {
                return Err(Failure::message("request", "trace must be true or false"));
            }
            let per_question = match body.get("errors") {
                None => false,
                Some(mode) if mode == "request" => false,
                Some(mode) if mode == "per_question" => true,
                _ => return Err(Failure::message("request", r#"errors must be "request" or "per_question""#)),
            };
            // The ordinary parser rejects rank and fails the whole request on bad questions. In these modes the
            // engine/server owns question validation, including mixed requests and error isolation.
            if per_question || basal_core::ranking::contains_rank(body) {
                if body.get("state").is_none() {
                    return Err(Failure::message("request", "missing field 'state'"));
                }
                if body["questions"].as_object().is_none_or(Map::is_empty) {
                    return Err(Failure::message("request", "questions must be a non-empty object"));
                }
                if !body["lang"].is_null() && !matches!(body["lang"].as_str(), Some("pl" | "en")) {
                    return Err(Failure::message("request", "lang must be pl or en"));
                }
                if body.get("facts").is_some() {
                    return Err(Failure::message(
                        "request",
                        "facts was removed in basal 3.0.5; include derived values in state",
                    ));
                }
                return Ok(());
            }
        }
        // Validate the current contract's superset here. The selected model/server validates its trained
        // format's limits; a client cannot infer that format from arbitrary local or remote model names.
        basal_core::request::parse_request_for_format(body, self.dialect, basal_core::prompt::PromptFormat::Two)
            .map(|_| ())
            .map_err(|e| Failure::decision(e, self.dialect))
    }

    pub fn validate_pointer(pointer: &str) -> Result<()> {
        ensure!(pointer.is_empty() || pointer.starts_with('/'), "--state-pointer must be a JSON pointer, e.g. /text");
        for segment in pointer.split('/').skip(1) {
            let mut chars = segment.chars();
            while let Some(c) = chars.next() {
                if c == '~' && !matches!(chars.next(), Some('0' | '1')) {
                    bail!("invalid escape in --state-pointer (use ~0 for ~ and ~1 for /)");
                }
            }
        }
        Ok(())
    }
}
