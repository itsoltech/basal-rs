//! Keep rank subrequests on the usual replica queues, with a separate shared concurrency cap.
//! A client reserves a single ordinary slot, including while its shortlist is being assembled.
use super::{App, Dialect, DispatchError, JobPermits, Route};
use basal_core::{
    ranking::{Part, Settings},
    DecideError,
};
use futures_util::{stream::FuturesUnordered, StreamExt};
use serde_json::Value;
use std::time::Instant;
use tokio::sync::TryAcquireError;

async fn submit(
    app: &App,
    route: &Route,
    body: Value,
    part: Part,
    permits: JobPermits,
    review: Option<&super::decisions::Review>,
    info: Option<Value>,
) -> Result<(Part, Result<Value, DecideError>), DispatchError> {
    let (body, permits, log) = if let (Some(log), Some(parent)) = (&app.decisions, review) {
        let (body, permits, mut hash) = permits.hash(log, body).await?;
        hash.inherit(parent, info);
        (body, permits, Some((log, hash)))
    } else {
        (body, permits, None)
    };
    let (result, _) = route.request(body, Dialect::Upstream, Instant::now(), permits, None).await?;
    let result = match (result, log) {
        (Ok(response), Some((log, hash))) => log.record(hash, response).await.map_err(DecideError::Internal),
        (result, _) => result,
    };
    Ok((part, result))
}

pub(super) async fn execute(
    app: &App,
    route: &Route,
    body: Value,
    settings: Settings,
    permits: JobPermits,
    review: Option<&super::decisions::Review>,
) -> Result<Result<Value, DecideError>, DispatchError> {
    let cap = app.rank_max_candidates;
    // Even planning chunk=0 can build a screen to check whether the entire list fits.
    let reserve = || app.rank_permits.clone().acquire_owned();
    let first = reserve().await.map_err(|_| DispatchError::Stopped)?;
    let (result, mut permits, mut first) =
        tokio::task::spawn_blocking(move || (settings.start(body, cap), permits, Some(first)))
            .await
            .map_err(|e| DispatchError::Api(DecideError::Internal(e.into())))?;
    let mut session = result.map_err(DispatchError::Api)?;
    // Bound the *expanded* working set too. One screen can already account for 32 MiB
    // of text before tokenization and backend staging. Do not retain all 10k screens.
    let window = (app.max_inflight / 2).clamp(1, 16);
    let mut pending = FuturesUnordered::new();
    let mut bytes = 0;
    loop {
        while pending.len() < window && bytes < 4 * 1024 * 1024 {
            // work() copies the state. Reserve first, but never wait with unpolled submissions
            // holding the permits that other sessions (or this one) need to make progress.
            let job = if let Some(first) = first.take() {
                first
            } else if pending.is_empty() {
                reserve().await.map_err(|_| DispatchError::Stopped)?
            } else {
                match app.rank_permits.clone().try_acquire_owned() {
                    Ok(job) => job,
                    Err(TryAcquireError::NoPermits) => break,
                    Err(TryAcquireError::Closed) => return Err(DispatchError::Stopped),
                }
            };
            let Some((part, body)) = session.work().map_err(DispatchError::Api)? else { break };
            let size = match basal_core::request::prepared_input_bytes(&body) {
                Ok(size) => size,
                Err(error) => {
                    // A rejected screen or choice is still one of the session's outstanding parts.
                    session.accept(part, Err(error)).map_err(DispatchError::Api)?;
                    continue;
                }
            };
            bytes += size;
            // A small request may repeat the full candidate list for every prompt.
            // Admit the session's expanded window once, and retain its permit in
            // queued jobs even if the caller disconnects during a screen.
            if bytes > super::LARGE_INPUT_BYTES && permits.large.is_none() {
                super::BodyLimits::reserve_large(app, &mut permits.large)?;
                if app.response_cache.is_some() {
                    super::response_cache::remember_limits(super::BodyLimits { expanded: true, media: false });
                }
            }
            let child = JobPermits {
                job,
                large: permits.large.clone(),
                media: if matches!(part, Part::Ordinary) { permits.media.take() } else { None },
            };
            let info = review.and_then(|_| session.log_part(part));
            pending.push(async move { (submit(app, route, body, part, child, review, info).await, size) });
        }
        let Some((result, size)) = pending.next().await else { break };
        bytes -= size;
        let (part, reply) = result?;
        session.accept(part, reply).map_err(DispatchError::Api)?;
    }
    Ok(session.finish())
}
