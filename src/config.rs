// Parses and validates the server YAML configuration.
// Defines the backend-agnostic server/model config types (device resolution and
// any backend-specific handling live in the `backend` modules) and enforces
// basic checks (required fields, non-empty names, unique model names, and
// positive queue capacity).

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
    #[serde(default)]
    pub dynamic_batching: BatchingSettings,
}

impl ModelSettings {
    pub fn apply(self, model: &mut ModelConfig) {
        if let Some(device) = self.device {
            model.device = device;
        }
        if let Some(capacity) = self.queue_capacity {
            model.queue_capacity = capacity;
        }
        self.dynamic_batching.apply(&mut model.dynamic_batching);
    }
}

/// Dynamic batching as written — under `server.model_defaults`, on a model
/// entry, or in a load request. Every field is optional and resolves on its
/// own: the more specific level wins, then the next, then the built-in
/// default (see [`BatchingConfig`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchingSettings {
    pub enabled: Option<bool>,
    pub max_queue_delay_ms: Option<u64>,
    pub max_batch_size: Option<usize>,
}

impl BatchingSettings {
    pub fn apply(self, batching: &mut BatchingConfig) {
        if let Some(enabled) = self.enabled {
            batching.enabled = enabled;
        }
        if let Some(delay) = self.max_queue_delay_ms {
            batching.max_queue_delay_ms = delay;
        }
        if let Some(size) = self.max_batch_size {
            batching.max_batch_size = size;
        }
    }

    /// The first field set here that differs from `active`, if any.
    pub fn conflict(self, active: &BatchingConfig) -> Option<&'static str> {
        if self.enabled.is_some_and(|v| v != active.enabled) {
            Some("dynamic_batching")
        } else if self
            .max_queue_delay_ms
            .is_some_and(|v| v != active.max_queue_delay_ms)
        {
            Some("max_queue_delay_ms")
        } else if self
            .max_batch_size
            .is_some_and(|v| v != active.max_batch_size)
        {
            Some("max_batch_size")
        } else {
            None
        }
    }

    pub fn validate(self) -> Result<(), &'static str> {
        match self.max_batch_size {
            Some(0) => Err("dynamic_batching.max_batch_size must be > 0"),
            _ => Ok(()),
        }
    }
}

/// A model's resolved dynamic batching settings. Off unless enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchingConfig {
    pub enabled: bool,
    /// The longest a request waits for others to be batched with it.
    pub max_queue_delay_ms: u64,
    /// The combined batch size at which a batch is dispatched without waiting
    /// any longer. A model's own `max_batch_size` (its contract) caps it.
    pub max_batch_size: usize,
}

impl Default for BatchingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_queue_delay_ms: 50,
            max_batch_size: 200,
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
    #[serde(default)]
    dynamic_batching: BatchingSettings,
    backend: Option<String>,
    signature: Option<String>,
}

impl ServerSection {
    pub fn default_model(&self, name: String) -> ModelConfig {
        let mut dynamic_batching = BatchingConfig::default();
        self.model_defaults
            .dynamic_batching
            .apply(&mut dynamic_batching);
        ModelConfig {
            name,
            device: self.model_defaults.device.unwrap_or(ModelDevice::Cpu),
            queue_capacity: self.model_defaults.queue_capacity.unwrap_or(1),
            dynamic_batching,
            backend: None,
            signature: None,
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
                    dynamic_batching: m.dynamic_batching,
                }
                .apply(&mut model);
                model.backend = m.backend;
                model.signature = m.signature;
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
    /// Dynamic batching, resolved from the model entry, then
    /// `server.model_defaults`, then the built-in defaults.
    #[serde(default)]
    pub dynamic_batching: BatchingConfig,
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

    if let Some(capacity) = config.server.model_defaults.queue_capacity {
        validate_capacity(capacity)?;
    }
    config.server.model_defaults.dynamic_batching.validate()?;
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
        // Checked on the resolved value, so a zero is caught wherever it was
        // written.
        if model.dynamic_batching.max_batch_size == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "dynamic_batching.max_batch_size must be > 0",
            )
            .into());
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
            ..Default::default()
        }
        .apply(&mut model);
        assert_eq!(model.device, ModelDevice::Cpu);
        assert_eq!(model.queue_capacity, 4);
        assert_eq!(cfg.server.default_model("b".into()).queue_capacity, 1);
    }

    #[test]
    fn dynamic_batching_is_off_with_default_limits_unless_configured() {
        let cfg = parse_config(
            "server: {bind_addr: localhost:1, ml_backends_path: .}\nmodels: [{name: a}]",
        )
        .unwrap();
        let batching = cfg.models[0].dynamic_batching;
        assert!(!batching.enabled);
        assert_eq!(batching.max_queue_delay_ms, 50);
        assert_eq!(batching.max_batch_size, 200);
    }

    /// Each field resolves on its own: model entry, then server defaults, then
    /// the built-in value.
    #[test]
    fn dynamic_batching_fields_resolve_independently() {
        let cfg = parse_config(
            r#"
server:
  bind_addr: "localhost:1"
  ml_backends_path: "."
  model_defaults:
    dynamic_batching:
      enabled: true
      max_queue_delay_ms: 5
models:
  - name: "inherits"
  - name: "overrides"
    dynamic_batching:
      max_batch_size: 32
  - name: "opts_out"
    dynamic_batching:
      enabled: false
"#,
        )
        .unwrap();
        validate_server_config(&cfg).unwrap();
        let batching = |i: usize| cfg.models[i].dynamic_batching;
        assert!(batching(0).enabled);
        assert_eq!(batching(0).max_queue_delay_ms, 5);
        assert_eq!(batching(0).max_batch_size, 200);
        assert!(batching(1).enabled);
        assert_eq!(batching(1).max_batch_size, 32);
        assert!(!batching(2).enabled);
        assert_eq!(batching(2).max_queue_delay_ms, 5);
        // A model loaded at runtime with no entry gets the server defaults.
        assert!(
            cfg.server
                .default_model("new".into())
                .dynamic_batching
                .enabled
        );
    }

    #[test]
    fn dynamic_batching_rejects_a_zero_batch_size_and_unknown_keys() {
        for yaml in [
            "server: {bind_addr: localhost:1, ml_backends_path: ., model_defaults: {dynamic_batching: {max_batch_size: 0}}}\nmodels: [{name: a}]",
            "server: {bind_addr: localhost:1, ml_backends_path: .}\nmodels: [{name: a, dynamic_batching: {max_batch_size: 0}}]",
        ] {
            let cfg = parse_config(yaml).unwrap();
            assert!(validate_server_config(&cfg).is_err(), "{yaml}");
        }
        assert!(
            parse_config(
                "server: {bind_addr: localhost:1, ml_backends_path: .}\nmodels: [{name: a, dynamic_batching: {delay: 1}}]"
            )
            .is_err()
        );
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
