//! Follow a trusted, local decision log for a bounded time. A slow candidate never
//! delays the writer. We stop at the deadline, even when there is still a backlog.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use super::MAX_LINE;

/// Never record or forward extra client metadata as part of a migration sample.
/// The application must still check the contents of state, questions and IDs.
pub(crate) fn replayable(request: &Value) -> bool {
    let Some(fields) = request.as_object() else { return false };
    fields.iter().all(|(name, value)| match name.as_str() {
        "id" | "group" => match value {
            Value::Null => true,
            Value::String(id) => !id.is_empty(),
            Value::Number(n) => !n.as_str().contains(['.', 'e', 'E']),
            _ => false,
        },
        "images" | "media" | "assets" => value.is_null(),
        "state" | "questions" => true,
        "model" => value.as_str().is_some_and(|s| !s.trim().is_empty()),
        "lang" => matches!(value.as_str(), Some("pl" | "en")),
        "errors" => matches!(value.as_str(), Some("request" | "per_question")),
        "detail" => matches!(value.as_str(), Some("default" | "high")),
        "think" => matches!(value.as_str(), Some("off" | "auto" | "force")),
        "think_text" | "trace" => value.is_boolean(),
        "early_exit" => value.is_null() || value.is_string() || value.as_f64().is_some_and(f64::is_finite),
        _ => false,
    }) && fields.contains_key("state")
        && request["questions"].as_object().is_some_and(|qs| !qs.is_empty())
        && !basal_core::ranking::needs_session(request)
}

pub(super) struct Samples {
    reader: BufReader<File>,
    until: Instant,
    skip_partial: bool,
}

impl Samples {
    pub(super) fn open(path: &Path, seconds: u64) -> Result<Self> {
        let mut options = File::options();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let mut file = options.open(path).context("opening migration log")?;
        let meta = file.metadata()?;
        ensure!(meta.is_file(), "--follow-seconds requires a regular log file");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            ensure!(meta.permissions().mode() & 0o077 == 0, "use a private migration log (mode 0600)");
        }
        // Never replay entries from before the operator started this session.
        let skip_partial = if meta.len() == 0 {
            false
        } else {
            file.seek(SeekFrom::Start(meta.len() - 1))?;
            let mut last = [0];
            file.read_exact(&mut last)?;
            last[0] != b'\n'
        };
        Ok(Self { reader: BufReader::new(file), until: Instant::now() + Duration::from_secs(seconds), skip_partial })
    }

    pub(super) fn deadline(&self) -> Instant {
        self.until
    }

    fn sample(&mut self) -> Result<Option<Value>> {
        let mut line = Vec::new();
        while Instant::now() < self.until {
            let remaining = MAX_LINE + 1 - line.len();
            let n = self.reader.by_ref().take(remaining as u64).read_until(b'\n', &mut line)?;
            if line.len() > MAX_LINE {
                if !self.skip_partial {
                    crate::warn!("skipping migration log entry larger than 32 MiB");
                }
                self.skip_partial = line.last() != Some(&b'\n');
                line.clear();
                continue;
            }
            if n == 0 {
                std::thread::sleep(
                    Duration::from_millis(100).min(self.until.saturating_duration_since(Instant::now())),
                );
            } else if line.last() == Some(&b'\n') {
                if !std::mem::take(&mut self.skip_partial) {
                    ensure!(basal_core::manifest::validate_unique_keys(&line).is_ok(), "invalid migration log record");
                    let v: Value = serde_json::from_slice(&line).context("invalid migration log record")?;
                    if v["migration_sample"] == true {
                        ensure!(v["request"].is_object(), "migration sample lacks a request");
                        return Ok(Some(v));
                    }
                }
                line.clear();
            }
        }
        Ok(None)
    }
}

impl Iterator for Samples {
    type Item = Result<Value>;

    fn next(&mut self) -> Option<Self::Item> {
        self.sample().transpose()
    }
}
