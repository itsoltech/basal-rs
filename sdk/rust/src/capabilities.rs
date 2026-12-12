//! Server and model capabilities. Unknown extension fields and advertised option strings are retained.
use crate::{Client, Error};
use http::Method;
use serde::Deserialize;
use serde_json::{Map, Value};

/// Capabilities of one model. Request fields and resource limits depend on server configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct Capabilities {
    /// Selected model name.
    pub model: String,
    /// Server version.
    pub version: Option<String>,
    /// Serving mode.
    pub mode: Option<String>,
    /// Available endpoint paths.
    #[serde(default)]
    pub endpoints: Vec<String>,
    /// Question types accepted by the native endpoint.
    #[serde(default)]
    pub question_types: Vec<String>,
    /// Types for the separate decisions endpoint, when offered.
    pub decisions_question_types: Option<Vec<String>>,
    /// Minimum and maximum option counts for this model.
    pub options: Option<OptionLimits>,
    /// Supported settings, calibration levels and media encodings.
    pub request: Option<RequestCapabilities>,
    /// Native resource limits, including `rank_max_candidates` and `max_body_bytes`.
    pub limits: Option<Map<String, Value>>,
    /// Cache configuration, when available.
    pub state_cache: Option<Value>,
    /// Additional router constraints, when reported.
    pub router: Option<Value>,
    /// Other discovery fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Number of options per question.
#[derive(Clone, Debug, Deserialize)]
pub struct OptionLimits {
    /// Minimum option count.
    pub min: usize,
    /// Maximum option count.
    pub max: usize,
}

/// Supported native request options. Empty lists provide no advertised values.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct RequestCapabilities {
    /// Languages.
    pub lang: Vec<String>,
    /// Media kinds.
    pub media: Vec<String>,
    /// Image detail budgets.
    pub detail: Vec<String>,
    /// Accepted media encodings such as `base64` and `multipart`.
    pub media_upload: Vec<String>,
    /// Available thinking modes.
    pub think: Vec<String>,
    /// Early-exit policies.
    pub early_exit: Vec<String>,
    /// Whether the model provides evidence.
    pub evidence: Option<bool>,
    /// Calibrated answer-set coverage levels.
    pub coverage: Vec<f64>,
    /// Certified error targets.
    pub max_error: Vec<f64>,
    /// Trace settings.
    pub trace: Vec<bool>,
    /// Error handling policies.
    pub errors: Vec<String>,
    /// Other supported settings.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Client {
    /// GET `/v1/capabilities` for the default model or a named model on a multi-model server.
    pub async fn capabilities(&self, model: Option<&str>) -> Result<Capabilities, Error> {
        let mut path = String::from("v1/capabilities");
        if let Some(model) = model {
            crate::questions::text(model)?;
            path.push_str("?model=");
            const HEX: &[u8] = b"0123456789ABCDEF";
            for byte in model.bytes() {
                if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
                    path.push(char::from(byte));
                } else {
                    path.push('%');
                    path.push(char::from(HEX[usize::from(byte >> 4)]));
                    path.push(char::from(HEX[usize::from(byte & 15)]));
                }
            }
        }
        self.send(Method::GET, &path, None).await
    }
}
