//! Manual live SDK/model comparison. This example is never a CI test gate.
use basal_client::*;
use serde_json::{json, Value};
use std::{env, error::Error as StdError, fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn StdError>>;

fn selection<'a>(q: &'a Value, exclusive: &'a [&'a str]) -> Result<MultiOptions<'a>> {
    Ok(MultiOptions {
        threshold: q["threshold"].as_f64(),
        min: q["min"].as_u64().map(|n| n as usize),
        max: q["max"].as_u64().map(|n| n as usize),
        objective: serde_json::from_value(q.get("objective").cloned().unwrap_or(json!("threshold")))?,
        exclusive,
        fallback: q["fallback"].as_str(),
        fallback_threshold: q["fallback_threshold"].as_f64(),
    })
}
fn tool_definition(q: &Value) -> Result<ToolQuestion> {
    let extras: Vec<_> = q["extra"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| {
            Ok(match v.as_str() {
                Some("none") => ToolExtra::None,
                Some("ask_user") => ToolExtra::AskUser,
                Some("answer_directly") => ToolExtra::AnswerDirectly,
                _ => return Err("diagnostic extra".into()),
            })
        })
        .collect::<Result<_>>()?;
    let exclusive: Vec<_> = q["exclusive"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    Ok(tool_with_options(
        q["instructions"].as_str().ok_or("missing instructions")?,
        q["tools"].as_array().ok_or("missing tools")?,
        ToolOptions {
            extra: q.get("extra").map(|_| extras.as_slice()),
            rank: q["rank"].as_u64().map(|n| n as usize),
            description_chars: q["description_chars"].as_u64().map(|n| n as usize),
            multi: q["multi"].as_bool().unwrap_or(false),
            max_error: q["max_error"].as_f64(),
            selection: selection(q, &exclusive)?,
        },
    )?)
}
fn add<A: AnswerKind>(questions: Questions, id: &str, q: &Value, mut spec: QuestionSpec<A>) -> Result<Questions> {
    for (name, values) in q["ask_if"].as_object().into_iter().flatten() {
        let answers = values
            .as_array()
            .ok_or("ask_if values")?
            .iter()
            .map(|value| value.as_str().ok_or("ask_if answer key"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        spec = spec.ask_if(name, &answers)?;
    }
    if let Some(dependencies) = q["depends_on"].as_array() {
        let ids = dependencies
            .iter()
            .map(|id| id.as_str().ok_or("depends_on id"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        spec = spec.depends_on(&ids)?;
    }
    Ok(questions.with(id, &spec)?)
}

fn definitions(case: &Value) -> Result<Questions> {
    let mut result = Questions::new();
    for (id, q) in case["questions"].as_object().ok_or("missing questions")? {
        let instructions = q["instructions"].as_str().unwrap_or("");
        let values: Vec<_> = q["criteria"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| Ok((k.as_str(), v.as_str().ok_or("criterion text")?)))
            .collect::<Result<_>>()?;
        let exclusive: Vec<_> = q["exclusive"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let options = EvidenceOptions {
            evidence: q["evidence"].as_bool().unwrap_or(false),
            coverage: q["coverage"].as_f64(),
            max_error: q["max_error"].as_f64(),
            decision_rule: q["decision_rule"].as_str(),
        };
        result = match q["type"].as_str() {
            Some("rank") => {
                let prior: Option<_> = serde_json::from_value(q["prior"].clone())?;
                let options = RankOptions {
                    label: q["label"].as_str(),
                    list_title: q["list_title"].as_str(),
                    chunk: serde_json::from_value(q["chunk"].clone())?,
                    top: serde_json::from_value(q["top"].clone())?,
                    choice_instructions: q["choice_instructions"].as_str(),
                    choice_context: serde_json::from_value(q["choice_context"].clone())?,
                    order: serde_json::from_value(q["order"].clone())?,
                    prior: prior.as_ref(),
                    limit: serde_json::from_value(q["limit"].clone())?,
                };
                add(result, id, q, rank_with_options(instructions, q["candidates"].clone(), options)?)?
            }
            Some("choice") => add(
                result,
                id,
                q,
                choice_with_options(
                    instructions,
                    &values,
                    ChoiceOptions {
                        evidence: options.evidence,
                        option_keys: if q["option_keys"] == "hide" { OptionKeys::Hide } else { OptionKeys::Show },
                        coverage: options.coverage,
                        max_error: options.max_error,
                    },
                )?,
            )?,
            Some("noul") => {
                let mut question = noul_with_options(instructions, options)?;
                if q["criteria"].is_object() {
                    question = question.with_criteria(&values)?;
                }
                add(result, id, q, question)?
            }
            Some("score") => {
                let levels: Vec<_> = q["criteria"]
                    .as_array()
                    .ok_or("missing levels")?
                    .iter()
                    .map(|v| v.as_str().ok_or("level text"))
                    .collect::<std::result::Result<_, _>>()?;
                add(result, id, q, score_with_options(instructions, &levels, options)?)?
            }
            Some("multi") => add(result, id, q, multi_with_options(instructions, &values, selection(q, &exclusive)?)?)?,
            Some("tool") => add(result, id, q, tool_definition(q)?)?,
            Some("act") => {
                let costs: CostMatrix = serde_json::from_value(q["costs"].clone())?;
                add(
                    result,
                    id,
                    q,
                    act_with_options(
                        instructions,
                        &costs,
                        ActOptions {
                            criteria: q.get("criteria").map(|_| values.as_slice()),
                            defer_action: q["defer_action"].as_str(),
                            max_error: options.max_error,
                            evidence: options.evidence,
                        },
                    )?,
                )?
            }
            _ => return Err("unsupported diagnostic question".into()),
        };
    }
    Ok(result)
}
fn selection_projection(a: MultiAnswer<'_>) -> Value {
    json!({"type":"multi","selected":a.selected,"threshold":a.threshold,"objective":a.objective,"expected_score":a.expected_score,"constraints_applied":a.constraints_applied,"set_confidence":a.set_confidence,"probabilities":a.probabilities})
}
fn project(answer: AnswerResult<'_>) -> Value {
    match answer {
        AnswerResult::Skipped => Value::Null,
        AnswerResult::Error(error) => {
            let mut out = json!({"code":error.code,"error":error.error});
            if let Some(code) = &error.decision_rules_code {
                out["decision_rules_code"] = json!(code);
            }
            out
        }
        AnswerResult::Rank(a) => {
            json!({"type":"rank","top":a.top,"ranking":a.ranking,"requests":a.requests,"candidates":a.candidates,"experimental":a.raw.experimental})
        }
        AnswerResult::Choice(a) => {
            json!({"type":"choice","choice":a.choice,"confidence":a.confidence,"probabilities":a.probabilities})
        }
        AnswerResult::Noul(a) => {
            json!({"type":"noul","noul":a.noul,"confidence":a.confidence,"probabilities":a.probabilities})
        }
        AnswerResult::Score(a) => {
            json!({"type":"score","score":a.score,"legend":a.legend,"confidence":a.confidence,"probabilities":a.probabilities})
        }
        AnswerResult::Multi(a) => selection_projection(a),
        AnswerResult::Act(a) => {
            json!({"type":"act","action":a.action,"answer":a.answer,"expected_costs":a.expected_costs,"confidence":a.confidence,"calibration":a.calibration,"deferred":a.raw.deferred,"refused":a.raw.refused,"max_error":a.raw.max_error,"probabilities":a.probabilities})
        }
        AnswerResult::Tool(a) => {
            let selection = a.selection.map(selection_projection);
            json!({"type":"tool","tool":a.tool,"call":a.call,"multi":a.multi,"tools":a.tools,"confidence":a.confidence,"ranking":a.ranking.iter().map(|r|json!({"tool":r.tool,"probability":r.probability})).collect::<Vec<_>>(),"selection":selection,"deferred":a.raw.deferred,"refused":a.raw.refused,"max_error":a.raw.max_error,"probabilities":a.probabilities})
        }
    }
}
fn raw_metadata(response: &DecisionResponse) -> Value {
    let u = &response.usage;
    let media=u.media.as_ref().map(|m|json!({"images":m.images,"audio":m.audio,"media_tokens":m.media_tokens,"detail":match m.detail {MediaDetail::Default=>"default",MediaDetail::High=>"high"}}));
    let mut usage = json!({"input_tokens":u.input_tokens,"output_tokens":u.output_tokens,"questions":u.questions,"branches":u.branches,"requests":u.requests,"longest_prompt_tokens":u.longest_prompt_tokens,"second_order_branches":u.second_order_branches,"media":media});
    if let Some(lane) = &u.lane {
        usage["lane"] = json!(lane);
    }
    if let Some(truncated) = &u.truncated {
        usage["truncated"] = truncated.clone();
    }
    if let Some(count) = u.think_questions {
        usage["think_questions"] = json!(count);
    }
    for (name, value) in [("skipped", &u.skipped), ("errors", &u.errors)] {
        if let Some(ids) = value {
            usage[name] = json!(ids);
        }
    }
    let answers: serde_json::Map<_, _> = response
        .answers
        .iter()
        .map(|(name, outcome)| {
            let AnswerOutcome::Answered(answer) = outcome else {
                return (name.clone(), Value::Null);
            };
            let mut additions: serde_json::Map<_, _> = ["think", "meta"]
                .into_iter()
                .filter_map(|key| answer.extra.get(key).map(|value| (key.to_owned(), value.clone())))
                .collect();
            for (key, value) in [
                ("coverage", json!(answer.coverage)),
                ("answer_set", json!(answer.answer_set)),
                ("coverage_note", json!(answer.coverage_note)),
                ("abstain", json!(answer.abstain)),
                ("decision", json!(answer.decision)),
                ("review", json!(answer.review)),
            ] {
                if !value.is_null() {
                    additions.insert(key.to_owned(), value);
                }
            }
            (name.clone(), Value::Object(additions))
        })
        .collect();
    let mut result = json!({"model":response.model,"usage":usage,"answers":answers});
    if let Some(trace) = &response.trace {
        result["trace"] = json!(trace);
    }
    result
}
fn model_projection(model: &ModelMetadata) -> Value {
    let mut value = json!({"name":model.name,"prompt_format":model.prompt_format,"orders":model.orders,"temperature_per_prim":model.temperature_per_prim,"media":model.media.as_ref().map(|ks|ks.iter().map(|k|match k {MediaKind::Image=>"image",MediaKind::Audio=>"audio"}).collect::<Vec<_>>())});
    for (key, field) in [
        ("layout", model.layout.as_ref().map(|v| json!(v))),
        ("calibration_warning", model.calibration_warning.as_ref().map(|v| json!(v))),
        ("think", model.think.clone()),
        ("early_exit", model.early_exit.as_ref().map(|v| json!(v))),
        ("early_exit_default", model.early_exit_default.as_ref().map(|v| json!(v))),
    ] {
        if let Some(field) = field {
            value[key] = field;
        }
    }
    value
}
#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let index = args.iter().position(|a| a == "--measurement-artifacts").ok_or("--measurement-artifacts required")?;
    let root = Path::new(args.get(index + 1).ok_or("missing artifact directory")?);
    let url = env::var("BASAL_URL").unwrap_or_else(|_| "http://127.0.0.1:19439".into());
    let client = Client::with_options(ClientOptions {
        base_url: &url,
        timeout: std::time::Duration::from_secs(300),
        ..Default::default()
    })?;
    let model = env::var("BASAL_MODEL")?;
    let discovery = client.models().await?;
    println!("{}", json!({"sdk":"rust","models":discovery.models.iter().map(model_projection).collect::<Vec<_>>()}));
    let diagnostic = Questions::new().with("n", &noul("Is this a diagnostic?")?)?;
    match client
        .decide_with_options(
            json!("diagnostic"),
            &diagnostic,
            DecisionOptions { model: Some("__sdk_unknown_model__"), ..Default::default() },
        )
        .await
    {
        Err(Error::Http { status: 422, .. }) => {
            println!("{}", json!({"sdk":"rust-map","check":"unknown-model","status":422}))
        }
        _ => return Err("unexpected unknown-model result".into()),
    }
    match client
        .decide_with_options(
            json!("diagnostic"),
            &diagnostic,
            DecisionOptions { media: Some(&[]), ..Default::default() },
        )
        .await
    {
        Err(Error::InvalidRequest(_)) => {
            println!("{}", json!({"sdk":"rust-map","check":"empty-media","status":"local-rejection"}))
        }
        _ => return Err("unexpected empty-media result".into()),
    }
    for line in fs::read_to_string(root.join("inputs/cases.jsonl"))?.lines() {
        let case: Value = serde_json::from_str(line)?;
        if case.get("media").is_some() && env::var("BASAL_MEDIA").unwrap_or_default() != "1" {
            continue;
        }
        let mut media = Vec::new();
        for item in case["media"].as_array().into_iter().flatten() {
            let bytes = fs::read(root.join(item["file"].as_str().ok_or("media file")?))?;
            let kind = match item["type"].as_str() {
                Some("image") => MediaKind::Image,
                Some("audio") => MediaKind::Audio,
                _ => return Err("media type".into()),
            };
            let encoded = match kind {
                MediaKind::Image => MediaInput::image(&bytes),
                MediaKind::Audio => MediaInput::audio(&bytes),
            };
            let input = match item["encoding"].as_str() {
                Some("bytes") => encoded,
                Some("base64") => MediaInput::from_base64(kind, encoded.data)?,
                Some("data-url") => MediaInput::from_base64(
                    kind,
                    format!("data:{};base64,{}", item["mime"].as_str().ok_or("media mime")?, encoded.data),
                )?,
                _ => return Err("media encoding".into()),
            };
            media.push(input);
        }
        let options = DecisionOptions {
            model: Some(&model),
            errors: serde_json::from_value(case["errors"].clone())?,
            trace: serde_json::from_value(case["trace"].clone())?,
            files: None,
            think: match case.get("think") {
                None => None,
                Some(Value::String(v)) if v == "off" => Some(ThinkMode::Off),
                Some(Value::String(v)) if v == "auto" => Some(ThinkMode::Auto),
                Some(Value::String(v)) if v == "force" => Some(ThinkMode::Force),
                _ => return Err("invalid diagnostic think".into()),
            },
            think_text: case
                .get("think_text")
                .map(|v| v.as_bool().ok_or("invalid diagnostic think_text"))
                .transpose()?,
            early_exit: match case.get("early_exit") {
                None | Some(Value::Null) => None,
                Some(Value::String(v)) => Some(v),
                _ => return Err("invalid diagnostic early_exit".into()),
            },
            lang: match case["lang"].as_str() {
                Some("pl") => Some(Language::Pl),
                Some("en") => Some(Language::En),
                _ => None,
            },
            detail: match case["detail"].as_str() {
                Some("high") => Some(MediaDetail::High),
                Some("default") => Some(MediaDetail::Default),
                _ => None,
            },
            media: case.get("media").map(|_| media.as_slice()),
        };
        let response = client.decide_with_options(case["state"].clone(), &definitions(&case)?, options).await?;
        let answers: serde_json::Map<_, _> =
            response.answers()?.into_iter().map(|(k, v)| (k.to_owned(), project(v))).collect();
        println!(
            "{}",
            json!({"sdk":"rust-map","case":case["id"],"answers":answers,"raw":raw_metadata(response.raw())})
        );
        if case["id"] == "named-api" {
            let q = &case["questions"]["labels"];
            let values: Vec<_> = q["criteria"]
                .as_object()
                .ok_or("labels")?
                .iter()
                .map(|(k, v)| Ok((k.as_str(), v.as_str().ok_or("diagnostic text")?)))
                .collect::<Result<_>>()?;
            let route = tool_definition(&case["questions"]["route"])?;
            let labels =
                multi_with_options(q["instructions"].as_str().ok_or("instructions")?, &values, selection(q, &[])?)?;
            let named = questions! {route:&route,labels:&labels}?;
            let result = client.decide_with_options(case["state"].clone(), &named, options).await?;
            let answers = result.answers()?;
            println!(
                "{}",
                json!({"sdk":"rust-named","case":"named-api","answers":{"route":project(AnswerResult::Tool(answers.route)),"labels":project(AnswerResult::Multi(answers.labels))},"raw":raw_metadata(result.raw())})
            );
        }
    }
    Ok(())
}
