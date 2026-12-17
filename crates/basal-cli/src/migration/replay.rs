//! One sequential inference POST per eligible sample, never an application callback or a tool call.

use std::net::IpAddr;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use reqwest::{header, Client, Url};
use serde_json::Value;

use super::record::{self, Issue, Reply};
use super::Options;

const MAX_RESPONSE: usize = 16 * 1024 * 1024;

pub(super) struct Candidate {
    client: Client,
    endpoint: Url,
    runtime: tokio::runtime::Runtime,
}

impl Candidate {
    pub fn new(url: &str, options: &Options) -> Result<Self> {
        let mut endpoint = Url::parse(url).context("Błędny adres --candidate-url")?;
        ensure!(
            matches!(endpoint.scheme(), "http" | "https")
                && endpoint.host_str().is_some()
                && endpoint.username().is_empty()
                && endpoint.password().is_none()
                && endpoint.query().is_none()
                && endpoint.fragment().is_none()
                && matches!(endpoint.path(), "/" | "/v1/basal"),
            "Podaj adres serwera HTTP(S) lub /v1/basal bez danych logowania, parametrów i fragmentu"
        );
        let host = endpoint.host_str().unwrap_or_default();
        let loopback =
            host == "localhost" || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        ensure!(endpoint.scheme() == "https" || loopback, "Poza interfejsem lokalnym --candidate-url wymaga HTTPS");
        endpoint.set_path("/v1/basal");
        ensure!(options.candidate_model.as_ref().is_none_or(|m| !m.trim().is_empty()), "Pusta nazwa modelu");
        let mut headers = header::HeaderMap::new();
        if let Some(name) = &options.key_env {
            // VarError::NotUnicode includes the private value in its diagnostic.
            let key = std::env::var(name).ok().context("Nie można odczytać zmiennej z kluczem kandydata")?;
            ensure!(!key.trim().is_empty(), "Pusty klucz API kandydata");
            let mut auth = header::HeaderValue::from_str(&format!("Bearer {key}")).context("Niepoprawny klucz API")?;
            auth.set_sensitive(true);
            headers.insert(header::AUTHORIZATION, auth);
        }
        let client = Client::builder()
            .default_headers(headers)
            .no_proxy()
            // Keep the HTTP loopback exception independent of DNS and /etc/hosts.
            .resolve("localhost", ([127, 0, 0, 1], 0).into())
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(options.timeout.min(10)))
            .timeout(Duration::from_secs(options.timeout))
            .build()
            .context("Tworzenie klienta HTTP kandydata")?;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().context("Start Tokio")?;
        Ok(Self { client, endpoint, runtime })
    }

    pub fn replay(&self, row: &mut Value, options: &Options, deadline: Option<Instant>) -> Reply {
        let request = &row["request"];
        if !super::replayable(request) || row.get("url").is_some_and(|url| url != "/v1/basal") {
            return Err(Issue::NotReplayable);
        }
        if let Some(model) = &options.candidate_model {
            row["request"]["model"] = model.as_str().into();
        }
        let request = &row["request"];
        let bytes = serde_json::to_vec(request).map_err(|_| Issue::NotReplayable)?;
        let request_id = row["request_id"].as_str().filter(|s| {
            (1..=128).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._:-".contains(&c))
        });
        let (bytes, cached) = self.runtime.block_on(async {
            let post = self.post(bytes, request_id);
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    return Err(Issue::Timeout);
                }
                tokio::time::timeout_at(deadline.into(), post).await.map_err(|_| Issue::Timeout)?
            } else {
                post.await
            }
        })?;
        basal_core::manifest::validate_unique_keys(&bytes).map_err(|_| Issue::InvalidResponse)?;
        let mut body: Value = serde_json::from_slice(&bytes).map_err(|_| Issue::InvalidResponse)?;
        if !body["answers"].is_object() || body.get("response").is_some() || body.get("request_key").is_some() {
            return Err(Issue::InvalidResponse);
        }
        if let Some(model) = request["model"].as_str() {
            if body["model"] != model {
                return Err(Issue::UnexpectedModel);
            }
        }
        if cached {
            body["cache"] = "hit".into();
        }
        record::response(&body, request, options.threshold)
    }

    async fn post(&self, bytes: Vec<u8>, id: Option<&str>) -> Result<(Vec<u8>, bool), Issue> {
        let mut post = self
            .client
            .post(self.endpoint.clone())
            .header(header::CONTENT_TYPE, "application/json")
            .header("X-Basal-Replay", "1")
            .body(bytes);
        if let Some(id) = id {
            post = post.header("X-Request-Id", id);
        }
        let transport = |e: reqwest::Error| if e.is_timeout() { Issue::Timeout } else { Issue::Transport };
        let mut response = post.send().await.map_err(transport)?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(Issue::Http(response.status().as_u16()));
        }
        let cached = response.headers().get("x-basal-cache").is_some_and(|v| v == "hit");
        let mut data = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(transport)? {
            if chunk.len() > MAX_RESPONSE - data.len() {
                return Err(Issue::InvalidResponse);
            }
            data.extend_from_slice(&chunk);
        }
        Ok((data, cached))
    }
}
