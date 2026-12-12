//! Candidate ranking, conditional questions and per-question errors on a Basal 3.0.5 server.
use basal_client::{
    choice, noul_with_options, questions, rank_with_options, AnswerResult, Client, ClientOptions, DecisionOptions,
    ErrorMode, EvidenceOptions, RankCandidate, RankOptions,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base_url = std::env::var("BASAL_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
    let api_key = std::env::var("BASAL_API_KEY").ok();
    let model = std::env::var("BASAL_MODEL").ok();
    let client =
        Client::with_options(ClientOptions { base_url: &base_url, api_key: api_key.as_deref(), ..Default::default() })?;
    let capabilities = client.capabilities(model.as_deref()).await?;
    if !capabilities.question_types.iter().any(|kind| kind == "rank") {
        return Err("the selected model does not advertise rank".into());
    }

    let passages = rank_with_options(
        "Does {candidate} answer the customer's question?",
        [
            RankCandidate { key: Some("refund"), text: "Refunds take five business days.", group: Some("Returns") },
            RankCandidate { key: Some("delivery"), text: "Delivery takes two days.", group: Some("Orders") },
        ],
        RankOptions { label: Some("Passage"), top: Some(2), limit: Some(1), ..Default::default() },
    )?;
    let topic = choice("What is the topic?", &[("returns", "Returns and refunds"), ("other", "Other")])?;
    let timing = noul_with_options(
        "Is the customer asking when to expect a refund?",
        EvidenceOptions {
            coverage: Some(0.9),
            max_error: Some(0.05),
            decision_rule: Some("builtin:argmax-v1"),
            ..Default::default()
        },
    )?
    .ask_if("topic", &["returns"])?;
    let questions = questions! { passages: &passages, topic: &topic, timing: &timing }?;
    let response = client
        .decide_with_options(
            "When will my refund arrive?",
            &questions,
            DecisionOptions {
                model: model.as_deref(),
                errors: Some(ErrorMode::PerQuestion),
                trace: Some(true),
                ..Default::default()
            },
        )
        .await?;

    for id in ["passages", "topic", "timing"] {
        match response.answer(id)? {
            AnswerResult::Rank(answer) => println!("Top passage {}", answer.top),
            AnswerResult::Choice(answer) => println!("Topic {}", answer.choice),
            AnswerResult::Noul(answer) => {
                println!("P(yes) {}, abstain {:?}, set {:?}", answer.noul, answer.abstain, answer.answer_set);
                if let Some(decision) = answer.decision {
                    println!("Rule {} picked {}", decision.rule_id, decision.key);
                }
            }
            AnswerResult::Skipped => println!("{id} was skipped"),
            AnswerResult::Error(error) => println!("{id} failed with {}", error.code),
            _ => return Err("unexpected answer type".into()),
        }
        if let Some(trace) = response.trace(id) {
            println!("{id} action {}", trace.action);
        }
    }
    Ok(())
}
