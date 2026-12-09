//! Everything nereid reads to decide what to serve and how: the server YAML
//! (`nereid.yaml`) here, and a model's tensor contract in [`contract`].
//!
//! The server/model config types are backend-agnostic (device resolution and
//! any backend-specific handling live in the `backend` modules); this module
//! enforces the basic checks (required fields, non-empty names, unique model
//! names, and positive queue capacity).

pub mod contract;
pub mod pbtxt;
pub mod repository;

use std::collections::HashSet;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(from = "RawServerConfig")]
pub struct ServerConfig {
    pub server: ServerSection,
    pub models: Vec<ModelConfig>,
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSettings {
    pub device: Option<ModelDevice>,
    pub queue_capacity: Option<usize>,
}

impl ModelSettings {
    pub fn apply(self, model: &mut ModelConfig) {
        if let Some(device) = self.device {
            model.device = device;
        }
        if let Some(capacity) = self.queue_capacity {
            model.queue_capacity = capacity;
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawServerConfig {
    server: ServerSection,
    models: Vec<RawModel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawModel {
    name: String,
    device: Option<ModelDevice>,
    queue_capacity: Option<usize>,
    backend: Option<String>,
    signature: Option<String>,
    versions: Option<Vec<u64>>,
}

impl ServerSection {
    pub fn default_model(&self, name: String) -> ModelConfig {
        ModelConfig {
            name,
            device: self.model_defaults.device.unwrap_or(ModelDevice::Cpu),
            queue_capacity: self.model_defaults.queue_capacity.unwrap_or(1),
            backend: None,
            signature: None,
            versions: None,
        }
    }
}

impl From<RawServerConfig> for ServerConfig {
    fn from(raw: RawServerConfig) -> Self {
        let models = raw
            .models
            .into_iter()
            .map(|m| {
                let mut model = raw.server.default_model(m.name);
                ModelSettings {
                    device: m.device,
                    queue_capacity: m.queue_capacity,
                }
                .apply(&mut model);
                model.backend = m.backend;
                model.signature = m.signature;
                model.versions = m.versions;
                model
            })
            .collect();
        Self {
            server: raw.server,
            models,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerSection {
    #[serde(default)]
    pub model_defaults: ModelSettings,
    pub bind_addr: String,
    pub ml_backends_path: String,
    /// The plain-HTTP address: Prometheus `GET /metrics` and the KServe v2
    /// health endpoints (`/v2/health/live`, `/v2/health/ready`,
    /// `/v2/models/{name}/ready`) for Kubernetes probes. E.g. `"[::]:8002"`,
    /// Triton's metrics port. Absent: no HTTP is served. Kept separate from
    /// `bind_addr` because that one speaks gRPC.
    #[serde(default)]
    pub http_addr: Option<String>,
    /// Triton's `--model-config-name`: a Triton-layout model that has a
    /// `configs/<name>.pbtxt` uses it instead of its `config.pbtxt`. Models
    /// without that file, and nereid-layout models, are unaffected.
    #[serde(default)]
    pub model_config_name: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub name: String,
    // Read by the device-aware backends (torch/onnx/tensorflow); a build with
    // only the Python backend never consults it.
    #[cfg_attr(
        not(any(feature = "torch", feature = "onnx", feature = "tensorflow")),
        allow(dead_code)
    )]
    pub device: ModelDevice,
    pub queue_capacity: usize,
    /// Optional explicit backend selector — the `name` a backend registers under
    /// (e.g. `"torch"`, `"onnx"`). When set, it decides the model's backend (and
    /// disambiguates a folder that contains files for more than one — e.g. a
    /// `.pt` alongside `main.py`). When absent, the backend is auto-detected from
    /// the folder contents. Validated against the backend registry at load time,
    /// so adding a backend needs no change here.
    #[serde(default)]
    pub backend: Option<String>,
    /// TensorFlow SavedModel signature key. Only meaningful for the `tensorflow`
    /// backend; defaults to `"serving_default"` when absent.
    #[serde(default)]
    #[cfg_attr(not(feature = "tensorflow"), allow(dead_code))]
    pub signature: Option<String>,
    /// The versions of the model to serve. Absent: the repository decides (the
    /// highest-numbered version, or a Triton model's `version_policy`).
    /// Present: exactly these, each of which must exist in the repository.
    #[serde(default)]
    pub versions: Option<Vec<u64>>,
}

impl ModelConfig {
    /// The TensorFlow signature to serve, defaulting to `"serving_default"`.
    #[cfg_attr(not(feature = "tensorflow"), allow(dead_code))]
    pub fn tf_signature(&self) -> &str {
        self.signature.as_deref().unwrap_or("serving_default")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelDevice {
    Cpu,
    Cuda(usize),
}

impl<'de> Deserialize<'de> for ModelDevice {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

impl std::str::FromStr for ModelDevice {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "cpu" => Ok(ModelDevice::Cpu),
            "cuda" => Ok(ModelDevice::Cuda(0)),
            other => other
                .strip_prefix("cuda:")
                .and_then(|index| index.parse::<usize>().ok())
                .map(ModelDevice::Cuda)
                .ok_or_else(|| {
                    format!(
                        "invalid device '{other}': expected \"cpu\", \"cuda\", or \"cuda:<index>\""
                    )
                }),
        }
    }
}

impl ModelDevice {
    /// The CUDA device index for GPU-capable backends, or `None` for CPU. Device
    /// resolution and any libtorch/CUDA availability checks live in each backend
    /// module (e.g. `backend::torch`), keeping this core config type
    /// backend-agnostic.
    #[cfg_attr(not(any(feature = "onnx", feature = "tensorflow")), allow(dead_code))]
    pub fn cuda_index(self) -> Option<usize> {
        match self {
            Self::Cpu => None,
            Self::Cuda(index) => Some(index),
        }
    }
}

pub fn load_server_config(path: &Path) -> Result<ServerConfig, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let config: ServerConfig = serde_yaml::from_str(&raw)?;
    validate_server_config(&config)?;
    Ok(config)
}

pub fn validate_server_config(config: &ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    if config.server.bind_addr.trim().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "server.bind_addr must be non-empty",
        )
        .into());
    }

    if config.server.ml_backends_path.trim().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "server.ml_backends_path must be non-empty",
        )
        .into());
    }

    if let Some(http_addr) = &config.server.http_addr {
        if http_addr.trim().is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "server.http_addr must be non-empty when set (omit it to serve no HTTP)",
            )
            .into());
        }
        if same_socket_addr(http_addr, &config.server.bind_addr) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "server.http_addr must differ from server.bind_addr (http_addr is plain HTTP, bind_addr is gRPC)",
            )
            .into());
        }
    }

    if let Some(name) = &config.server.model_config_name
        && (name.trim().is_empty() || name.contains(['/', '\\']) || name.starts_with('.'))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "server.model_config_name must be a plain file stem (configs/<name>.pbtxt)",
        )
        .into());
    }

    if let Some(capacity) = config.server.model_defaults.queue_capacity {
        validate_capacity(capacity)?;
    }
    if config.models.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "config must contain at least one model",
        )
        .into());
    }

    let mut seen = HashSet::with_capacity(config.models.len());
    for model in &config.models {
        if model.name.trim().is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "model name must be non-empty",
            )
            .into());
        }

        validate_capacity(model.queue_capacity)?;
        if let Some(versions) = &model.versions {
            validate_versions(versions).map_err(|msg| format!("model '{}': {msg}", model.name))?;
        }

        if !seen.insert(model.name.clone()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("duplicate model name in config: '{}'", model.name),
            )
            .into());
        }
    }

    Ok(())
}

pub fn validate_capacity(capacity: usize) -> Result<(), &'static str> {
    if capacity == 0 || capacity > tokio::sync::Semaphore::MAX_PERMITS {
        Err("queue_capacity must be > 0 and within the semaphore limit")
    } else {
        Ok(())
    }
}

/// A model's `versions` list must name at least one version, each a positive
/// integer, none of them twice.
pub fn validate_versions(versions: &[u64]) -> Result<(), String> {
    if versions.is_empty() {
        return Err("versions must list at least one version (omit it to serve the latest)".into());
    }
    let mut seen = HashSet::with_capacity(versions.len());
    for version in versions {
        if *version == 0 {
            return Err("versions must be positive integers".into());
        }
        if !seen.insert(version) {
            return Err(format!("version {version} is listed twice"));
        }
    }
    Ok(())
}

/// Whether two address strings name the same socket: compared as parsed
/// `SocketAddr`s when both parse (so `[::1]:1` == ` [::1]:1 ` and
/// `[0:0::1]:1`), else as trimmed strings.
fn same_socket_addr(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    match (a.parse::<SocketAddr>(), b.parse::<SocketAddr>()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelDevice, ServerConfig, validate_server_config};

    fn parse_config(raw: &str) -> Result<ServerConfig, serde_yaml::Error> {
        serde_yaml::from_str(raw)
    }

    #[test]
    fn partial_settings_resolve_independently() {
        let cfg = parse_config("server: {bind_addr: localhost:1, ml_backends_path: ., model_defaults: {device: 'cuda:1'}}\nmodels: [{name: a, queue_capacity: 4}]").unwrap();
        let mut model = cfg.models[0].clone();
        assert_eq!(model.device, ModelDevice::Cuda(1));
        assert_eq!(model.queue_capacity, 4);
        super::ModelSettings {
            device: Some(ModelDevice::Cpu),
            queue_capacity: None,
        }
        .apply(&mut model);
        assert_eq!(model.device, ModelDevice::Cpu);
        assert_eq!(model.queue_capacity, 4);
        assert_eq!(cfg.server.default_model("b".into()).queue_capacity, 1);
    }

    #[test]
    fn config_parses_when_valid() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#,
        )
        .expect("config should parse");

        validate_server_config(&config).expect("config should validate");
        assert!(
            config.server.http_addr.is_none(),
            "HTTP is off unless configured"
        );
    }

    #[test]
    fn model_config_name_must_be_a_file_stem() {
        let with = |name: &str| {
            parse_config(&format!(
                "server: {{bind_addr: 'localhost:1', ml_backends_path: ., model_config_name: '{name}'}}\nmodels: [{{name: a}}]"
            ))
            .expect("config should parse")
        };
        validate_server_config(&with("gpu")).expect("a plain name is accepted");
        for bad in ["", " ", "../x", "a/b", ".hidden"] {
            assert!(validate_server_config(&with(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn versions_list_is_validated() {
        let with = |versions: &str| {
            parse_config(&format!(
                "server: {{bind_addr: 'localhost:1', ml_backends_path: .}}\nmodels: [{{name: a, versions: {versions}}}]"
            ))
        };
        let config = with("[3, 1]").expect("config should parse");
        validate_server_config(&config).expect("distinct versions validate");
        assert_eq!(config.models[0].versions, Some(vec![3, 1]));

        let omitted = parse_config(
            "server: {bind_addr: 'localhost:1', ml_backends_path: .}\nmodels: [{name: a}]",
        )
        .expect("config should parse");
        assert_eq!(omitted.models[0].versions, None);

        for (bad, expected) in [
            ("[]", "at least one"),
            ("[1, 2, 1]", "twice"),
            ("[0]", "positive"),
        ] {
            let err = validate_server_config(&with(bad).expect("config should parse"))
                .expect_err(bad)
                .to_string();
            assert!(
                err.contains(expected) && err.contains("'a'"),
                "{bad}: {err}"
            );
        }
        assert!(with("[-1]").is_err(), "a negative version does not parse");
        assert!(
            with("['one']").is_err(),
            "a non-numeric version does not parse"
        );
    }

    #[test]
    fn config_parses_http_addr() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
  http_addr: "[::1]:8002"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#,
        )
        .expect("config should parse");

        validate_server_config(&config).expect("config should validate");
        assert_eq!(config.server.http_addr.as_deref(), Some("[::1]:8002"));
    }

    #[test]
    fn config_rejects_http_addr_equal_to_bind_addr() {
        // The same socket spelled three ways: verbatim, padded, and with the
        // IPv6 address in a different (but equivalent) notation.
        for spelling in ["[::1]:50051", "  [::1]:50051 ", "[0:0:0:0:0:0:0:1]:50051"] {
            let config = parse_config(&format!(
                r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
  http_addr: "{spelling}"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#
            ))
            .expect("config should parse");

            assert!(
                validate_server_config(&config).is_err(),
                "http_addr {spelling:?} names the gRPC socket"
            );
        }
    }

    #[test]
    fn config_rejects_empty_http_addr() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
  http_addr: ""
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#,
        )
        .expect("config should parse");

        assert!(validate_server_config(&config).is_err());
    }

    #[test]
    fn config_rejects_duplicate_model_names() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "same"
    device: "cpu"
    queue_capacity: 16
  - name: "same"
    device: "cuda"
    queue_capacity: 8
"#,
        )
        .expect("config should parse");

        assert!(validate_server_config(&config).is_err());
    }

    #[test]
    fn config_rejects_zero_queue_capacity() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 0
"#,
        )
        .expect("config should parse");

        assert!(validate_server_config(&config).is_err());
    }

    #[test]
    fn config_rejects_invalid_device_value() {
        let result = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "metal"
    queue_capacity: 8
"#,
        );

        assert!(result.is_err());
    }

    #[test]
    fn config_parses_cuda_with_explicit_device_index() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cuda:1"
    queue_capacity: 8
"#,
        )
        .expect("config should parse");

        assert!(matches!(config.models[0].device, ModelDevice::Cuda(1)));
    }

    #[test]
    fn config_defaults_bare_cuda_to_device_zero() {
        let config = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cuda"
    queue_capacity: 8
"#,
        )
        .expect("config should parse");

        assert!(matches!(config.models[0].device, ModelDevice::Cuda(0)));
    }

    #[test]
    fn config_rejects_non_numeric_cuda_index() {
        let result = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cuda:abc"
    queue_capacity: 8
"#,
        );

        assert!(result.is_err());
    }

    #[test]
    fn config_requires_models_field() {
        let result = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
  ml_backends_path: "ml-backends"
"#,
        );

        assert!(result.is_err());
    }

    #[test]
    fn config_requires_bind_addr() {
        let result = parse_config(
            r#"
server:
  ml_backends_path: "ml-backends"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#,
        );

        assert!(result.is_err());
    }

    #[test]
    fn config_requires_ml_backends_path() {
        let result = parse_config(
            r#"
server:
  bind_addr: "[::1]:50051"
models:
  - name: "model3"
    device: "cpu"
    queue_capacity: 16
"#,
        );

        assert!(result.is_err());
    }
}
