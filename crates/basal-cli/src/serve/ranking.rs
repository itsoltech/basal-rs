//! Keep rank subrequests on the usual replica queues, with a separate shared concurrency cap.
//! A client reserves a single ordinary slot, including while its shortlist is being assembled.
use super::{App, Dialect, DispatchError, JobPermits, Route};
use basal_core::{
    ranking::{Part, Settings},
    DecideError,
};
use futures_util::{stream::FuturesUnordered, StreamExt};
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::TryAcquireError;

impl From<DecideError> for DispatchError {
    fn from(error: DecideError) -> Self {
        Self::Api(error)
    }
}

fn admit(app: &App, permits: &mut JobPermits, expanded: &mut bool, bytes: usize) -> Result<(), DispatchError> {
    if !*expanded && bytes > super::LARGE_INPUT_BYTES {
        super::BodyLimits::reserve_large(app, &mut permits.large)?;
        *expanded = true;
    }
    Ok(())
}

async fn submit(
    app: &App,
    route: &Route,
    body: Value,
    small: bool,
    permits: JobPermits,
    review: Option<&super::decisions::Review>,
    info: Option<Value>,
) -> Result<Result<Value, DecideError>, DispatchError> {
    let (body, permits, log) = if let (Some(log), Some(parent)) = (&app.decisions, review) {
        let (body, permits, mut hash) = permits.hash(log, body, None).await?;
        hash.inherit(parent, info);
        (body, permits, Some((log, hash)))
    } else {
        (body, permits, None)
    };
    let (result, _) =
        route.request(body, Dialect::Upstream, Instant::now(), permits, super::Submission::Rank { small }).await?;
    Ok(match (result, log) {
        (Ok(response), Some((log, hash))) => log.record(hash, response).await.map_err(DecideError::Internal),
        (result, _) => result,
    })
}

pub(super) async fn execute(
    app: &Arc<App>,
    route: &Route,
    body: Value,
    settings: Settings,
    mut permits: JobPermits,
    review: Option<&super::decisions::Review>,
) -> Result<Result<Value, DecideError>, DispatchError> {
    let cap = app.rank_max_candidates;
    // Keep both permits in the blocking task even if the client disconnects
    // while chunk=0 is checking the whole list against the model context.
    let reserve = || app.rank_permits.clone().acquire_owned();
    let first = reserve().await.map_err(|_| DispatchError::Stopped)?;
    let planning = Arc::clone(app);
    let (result, mut permits, mut first, mut expanded) = tokio::task::spawn_blocking(move || {
        let mut expanded = false;
        let session =
            settings.start_with_admission(body, cap, |bytes| admit(&planning, &mut permits, &mut expanded, bytes));
        (session, permits, Some(first), expanded)
    })
    .await
    .map_err(|e| DispatchError::Api(DecideError::Internal(e.into())))?;
    let mut session = result?;
    // Bound the *expanded* working set too. One screen can already account for 32 MiB
    // of text before tokenization and backend staging. Do not retain all 10k screens.
    let window = (app.max_inflight / 2).clamp(1, 16);
    let mut pending = FuturesUnordered::new();
    let mut bytes = 0;
    // A completed session must not wait for another rank slot while retaining the large-body permit.
    while !session.is_finished() {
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
            let work = session.work_with_admission(|size| admit(app, &mut permits, &mut expanded, bytes + size))?;
            let Some((part, body, size)) = work else { break };
            bytes += size;
            let child = JobPermits {
                _job: job,
                cascade: None,
                large: permits.large.clone(),
                media: if matches!(part, Part::Ordinary) { permits.media.take() } else { None },
            };
            let info = review.and_then(|_| session.log_part(part));
            const SMALL_RANK_BYTES: usize = 16 * 1024;
            let small = !matches!(part, Part::Ordinary) && size <= SMALL_RANK_BYTES;
            pending.push(async move { (part, submit(app, route, body, small, child, review, info).await, size) });
        }
        let Some((part, result, size)) = pending.next().await else { break };
        bytes -= size;
        session.accept(part, result?)?;
    }
    // The cache is task-local. A probe can require admission even when all
    // dispatched parts fit the small window or failed in per-question mode.
    if expanded && app.response_cache.is_some() {
        super::response_cache::remember_limits(super::BodyLimits { expanded: true, media: false });
    }
    Ok(session.finish())
}
