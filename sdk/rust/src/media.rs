//! Inline and multipart media and request language settings. No helper reads files or fetches URLs.
use crate::Error;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};

/// Supported inline input kinds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    /// Encoded image.
    Image,
    /// Encoded audio.
    Audio,
}
/// One inline media item, in request order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInput {
    /// Image or audio.
    #[serde(rename = "type")]
    pub kind: MediaKind,
    /// Base64 or a data URL. HTTP URLs are not fetched.
    pub data: String,
}
impl MediaInput {
    /// Encode image bytes. The server validates the codec and limits.
    pub fn image(data: &[u8]) -> Self {
        Self { kind: MediaKind::Image, data: STANDARD.encode(data) }
    }
    /// Encode audio bytes. The server validates the codec and limits.
    pub fn audio(data: &[u8]) -> Self {
        Self { kind: MediaKind::Audio, data: STANDARD.encode(data) }
    }
    /// Use existing base64 or a data URL, without fetching remote content.
    pub fn from_base64(kind: MediaKind, data: impl Into<String>) -> Result<Self, Error> {
        let input = Self { kind, data: data.into() };
        input.validate()?;
        Ok(input)
    }
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let lower = self.data.get(..8).unwrap_or(&self.data).to_ascii_lowercase();
        if self.data.trim().is_empty() || lower.starts_with("http://") || lower.starts_with("https://") {
            return Err(Error::InvalidRequest("media requires inline base64 or a data URL"));
        }
        Ok(())
    }
}
/// Explicit prompt language.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    /// Polish.
    Pl,
    /// English.
    En,
}
/// Image resolution budget.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaDetail {
    /// Default image budget.
    Default,
    /// High image budget.
    High,
}
/// Media accounting reported by the server.
#[derive(Debug, Clone, Deserialize)]
pub struct MediaUsage {
    /// Number of images.
    pub images: u64,
    /// Number of audio inputs.
    pub audio: u64,
    /// Total soft tokens over executed prompts.
    pub media_tokens: u64,
    /// Requested image detail.
    pub detail: MediaDetail,
}

/// An image or audio part for multipart inference. Holds caller-supplied bytes in memory.
/// No filename or local path is needed.
#[derive(Clone)]
pub struct MediaFile {
    content_type: String,
    data: bytes::Bytes,
}

impl MediaFile {
    /// Supply an image or audio MIME type (without parameters) and the original file bytes.
    /// A `Vec<u8>` is transferred into the file without a second copy.
    pub fn new(content_type: &str, data: impl Into<bytes::Bytes>) -> Result<Self, Error> {
        let Some((kind, subtype)) = content_type.split_once('/') else {
            return Err(Error::InvalidRequest("expected an image or audio MIME type"));
        };
        if !(kind.eq_ignore_ascii_case("image") || kind.eq_ignore_ascii_case("audio"))
            || subtype.is_empty()
            || subtype.len() > 127
            || !subtype.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
        {
            return Err(Error::InvalidRequest("expected an image or audio MIME type without parameters"));
        }
        let data = data.into();
        if data.is_empty() || data.len() > 20 * 1024 * 1024 {
            return Err(Error::InvalidRequest("media files must be nonempty and at most 20 MiB"));
        }
        Ok(Self { content_type: content_type.to_ascii_lowercase(), data })
    }
}

impl std::fmt::Debug for MediaFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaFile").field("content_type", &self.content_type).field("size", &self.data.len()).finish()
    }
}

/// A fresh random boundary for Files uploads and inference, checked against every payload.
pub(super) fn multipart_boundary<'a>(parts: impl Iterator<Item = &'a [u8]> + Clone) -> Result<String, Error> {
    use std::hash::BuildHasher;
    let random = std::collections::hash_map::RandomState::new();
    for counter in 0..=u64::MAX {
        let candidate = format!("basal-sdk-{:016x}-{counter:016x}", random.hash_one(counter));
        if !parts.clone().any(|data| data.windows(candidate.len()).any(|w| w == candidate.as_bytes())) {
            return Ok(candidate);
        }
    }
    Err(Error::InvalidRequest("multipart boundary unavailable"))
}

fn multipart(request: &[u8], files: &[MediaFile]) -> Result<(Vec<u8>, String), Error> {
    let boundary = multipart_boundary(std::iter::once(request).chain(files.iter().map(|f| f.data.as_ref())))?;
    let mut body = Vec::with_capacity(request.len() + files.iter().map(|file| file.data.len()).sum::<usize>() + 4096);
    let request_header = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n"
    );
    body.extend_from_slice(request_header.as_bytes());
    body.extend_from_slice(request);
    for file in files {
        let file_header = format!(
            "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"media\"; filename=\"media\"\r\nContent-Type: {}\r\n\r\n",
            file.content_type
        );
        body.extend_from_slice(file_header.as_bytes());
        body.extend_from_slice(&file.data);
    }
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Ok((body, format!("multipart/form-data; boundary={boundary}")))
}

impl crate::Client {
    /// POST `/v1/basal` with media files following any inline media. With no files, send JSON.
    /// Multipart construction buffers a copy on the blocking pool before starting HTTP I/O.
    pub async fn decide_request_with_files(
        &self,
        request: &crate::DecisionRequest,
        files: &[MediaFile],
    ) -> Result<crate::DecisionResponse, Error> {
        if files.is_empty() {
            return self.decide_request(request).await;
        }
        if request.media.as_deref().unwrap_or_default().len() + files.len() > 8 {
            return Err(Error::InvalidRequest("at most 8 inline and file media items combined"));
        }
        if request.extra.get("images").is_some_and(|images| !images.is_null()) {
            return Err(Error::InvalidRequest("images cannot be combined with media files"));
        }
        let json = serde_json::to_vec(request).map_err(Error::Encode)?;
        let files = files.to_vec();
        let (body, content_type) = tokio::task::spawn_blocking(move || multipart(&json, &files))
            .await
            .map_err(|source| Error::Transport(Box::new(source)))??;
        let bytes = self
            .request_bytes(http::Method::POST, "v1/basal", Some(body), Some(&content_type), http::HeaderMap::new())
            .await?;
        serde_json::from_slice(&bytes).map_err(Error::Protocol)
    }
}
