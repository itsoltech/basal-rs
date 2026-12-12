//! Keep rank subrequests on the usual replica queues, with a separate shared concurrency cap.
//! A client reserves a single ordinary slot, including while its shortlist is being assembled.
use super::{App, Dialect, DispatchError, Job, LargeBodyPermit, Route};
use basal_core::{
    ranking::{Part, Settings},
    DecideError,
};
use futures_util::{stream::FuturesUnordered, StreamExt};
use serde_json::Value;
use std::time::Instant;
use tokio::sync::{oneshot, OwnedSemaphorePermit};

async fn submit(
    app: &App,
    route: &Route,
    body: Value,
    part: Part,
    large: Option<LargeBodyPermit>,
    review: Option<&super::decisions::Review>,
    info: Option<Value>,
) -> Result<(Part, Result<Value, DecideError>), DispatchError> {
    let permit = app.rank_permits.clone().acquire_owned().await.map_err(|_| DispatchError::Stopped)?;
    let (body, permit, large, log) = if let (Some(log), Some(parent)) = (&app.decisions, review) {
        let mut h =
            log.hash_request(body, permit, large).await.map_err(|e| DispatchError::Api(DecideError::Internal(e)))?;
        h.hash.inherit(parent, info);
        (h.body, h.job, h.large, Some((log, h.hash)))
    } else {
        (body, permit, large, None)
    };
    let (reply, rx) = oneshot::channel();
    if !route.send(Job {
        body,
        dialect: Dialect::Upstream,
        arrived: Instant::now(),
        reply,
        load: None,
        online_demand: None,
        queued: None,
        _job_permit: permit,
        _media_permit: None,
        _large_body_permit: large,
    }) {
        return Err(DispatchError::Stopped);
    }
    let (result, _) = rx.await.map_err(|_| DispatchError::Stopped)?;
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
    large: Option<LargeBodyPermit>,
    permit: OwnedSemaphorePermit,
    review: Option<&super::decisions::Review>,
) -> Result<Result<Value, DecideError>, DispatchError> {
    let cap = app.rank_max_candidates;
    let retained = large.clone();
    let (result, _permit) = tokio::task::spawn_blocking(move || {
        let _retained = retained;
        (settings.start(body, cap), permit)
    })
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
            let Some((part, body)) = session.work().map_err(DispatchError::Api)? else { break };
            let size = basal_core::request::prepared_input_bytes(&body).map_err(DispatchError::Api)?;
            bytes += size;
            let large = large.clone();
            let info = review.and_then(|_| session.log_part(part));
            pending.push(async move { (submit(app, route, body, part, large, review, info).await, size) });
        }
        let Some((result, size)) = pending.next().await else { break };
        bytes -= size;
        let (part, reply) = result?;
        session.accept(part, reply).map_err(DispatchError::Api)?;
    }
    Ok(session.finish())
}
