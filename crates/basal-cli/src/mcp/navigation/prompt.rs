//! Query and rank prompt text from basal.navigate 3.0.5.

use anyhow::Result;
use basal_core::prompt::{lang_of, Lang};
use serde::Deserialize;

use super::search::Settings;

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Turn {
    Text(String),
    Message { role: Option<String>, text: String },
}

impl Turn {
    fn text(&self) -> &str {
        match self {
            Self::Text(text) | Self::Message { text, .. } => text,
        }
    }
}

pub(super) struct Prompt {
    pub state: String,
    pub lang: Lang,
    dialog: bool,
}

impl Prompt {
    pub fn new(settings: &Settings, query: Option<&str>, turns: Option<&[Turn]>) -> Result<Self> {
        let lang = match settings.lang.as_deref() {
            Some("pl") => Lang::Pl,
            Some("en") => Lang::En,
            _ => match query {
                Some(q) => lang_of(q),
                None if turns.unwrap_or_default().iter().any(|t| lang_of(t.text()) == Lang::Pl) => Lang::Pl,
                None => Lang::En,
            },
        };
        let dialog = settings.style.as_deref().map_or(query.is_none(), |s| s == "dialog");
        let state = match (query, turns) {
            (Some(q), None) if !q.trim().is_empty() => {
                let head = if lang == Lang::Pl { "Pytanie użytkownika" } else { "User's question" };
                format!("{head}: {q}")
            }
            (None, Some(turns)) if !turns.is_empty() => {
                let mut state = match lang {
                    Lang::Pl => "Rozmowa (ostatnia wypowiedź na końcu):\n".to_owned(),
                    Lang::En => "Dialogue (the latest turn last):\n".to_owned(),
                };
                for (n, t) in turns[turns.len().saturating_sub(settings.turns)..].iter().enumerate() {
                    if n > 0 {
                        state.push('\n');
                    }
                    if let Turn::Message { role: Some(role), .. } = t {
                        let role = match role.trim() {
                            "user" if lang == Lang::Pl => "Użytkownik",
                            "user" => "User",
                            "agent" | "assistant" => "Agent",
                            other => other,
                        };
                        if !role.is_empty() {
                            state.push_str(role);
                            state.push_str(": ");
                        }
                    }
                    state.push_str(t.text());
                }
                state
            }
            _ => anyhow::bail!("give a query or turns, not both"),
        };
        Ok(Self { state, lang, dialog })
    }

    pub fn label(&self, kind: &str) -> (&'static str, &'static str) {
        match (self.lang, kind) {
            (Lang::En, "topic") => ("Topic", "Topics"),
            (Lang::En, "page") => ("Page", "Pages"),
            (Lang::En, "section") => ("Section", "Sections"),
            (Lang::En, "passage") => ("Passage", "Passages"),
            (Lang::En, _) => ("Item", "Items"),
            (Lang::Pl, "topic") => ("Temat", "Tematy"),
            (Lang::Pl, "page") => ("Strona", "Strony"),
            (Lang::Pl, "section") => ("Sekcja", "Sekcje"),
            (Lang::Pl, "passage") => ("Fragment", "Fragmenty"),
            (Lang::Pl, _) => ("Pozycja", "Pozycje"),
        }
    }

    pub fn words<'a>(&self, settings: &'a Settings, kind: &str) -> &'a str {
        if let Some(words) = settings.wording.as_ref().and_then(|w| w.get(kind)) {
            return words;
        }
        match (self.lang, self.dialog, kind) {
            (Lang::En, false, "topic") => {
                "Is the page with the information needed to answer the user's question likely in {candidate}?"
            }
            (Lang::En, false, "page") => "Is the information needed to answer the user's question on {candidate}?",
            (Lang::En, false, "passage") => {
                "Does {candidate} contain information needed to answer the user's question?"
            }
            (Lang::En, false, "choice") => {
                "Which passage contains the information needed to answer the user's question?"
            }
            (Lang::En, false, _) => "Is the information needed to answer the user's question in {candidate}?",
            (Lang::En, true, "topic") => {
                "Is the page with the information the agent needs for its next reply likely in {candidate}?"
            }
            (Lang::En, true, "page") => "Is the information the agent needs for its next reply on {candidate}?",
            (Lang::En, true, "passage") => "Should the agent's next reply be based on {candidate}?",
            (Lang::En, true, "choice") => "Which passage should the agent's next reply be based on?",
            (Lang::En, true, _) => "Is the information the agent needs for its next reply in {candidate}?",
            (Lang::Pl, false, "topic") => {
                "Czy {candidate} obejmuje stronę z informacją potrzebną do odpowiedzi na pytanie użytkownika?"
            }
            (Lang::Pl, false, "choice") => {
                "Który fragment zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?"
            }
            (Lang::Pl, false, _) => {
                "Czy {candidate} zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?"
            }
            (Lang::Pl, true, "topic") => {
                "Czy {candidate} obejmuje stronę z informacją, której agent potrzebuje do następnej odpowiedzi?"
            }
            (Lang::Pl, true, "passage") => "Czy {candidate} powinien być podstawą następnej odpowiedzi agenta?",
            (Lang::Pl, true, "choice") => "Na którym fragmencie powinna się opierać następna odpowiedź agenta?",
            (Lang::Pl, true, _) => {
                "Czy {candidate} zawiera informację, której agent potrzebuje do następnej odpowiedzi?"
            }
        }
    }
}
