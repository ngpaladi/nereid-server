//! Logging: leveled, structured events through `tracing`, written to one or
//! more outputs configured under `server.logging` in `nereid.yaml`.
//!
//! Each output is a stream (`stdout`, `stderr`) or a file, has its own format
//! (`text` for people, `json` for one object per line) and may narrow the
//! level for itself, so e.g. plain text can go to stdout while structured
//! records at a more verbose level go to a file.
//!
//! The configured level governs nereid's own events. Events from dependencies
//! (tonic, h2, hyper, …) pass at `warn` and above only, so `debug`/`trace`
//! show the server's activity rather than every HTTP/2 frame.

use std::fs::OpenOptions;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::Deserialize;
use tracing::Level;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::{Layered, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{Layer, Registry, fmt};

/// `server.logging`. Absent, it is `info` as text on stdout.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LoggingConfig {
    /// The level for every output that does not set its own.
    #[serde(default)]
    pub level: LogLevel,
    #[serde(default = "default_outputs")]
    pub outputs: Vec<LogOutput>,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: LogLevel::default(),
            outputs: default_outputs(),
        }
    }
}

fn default_outputs() -> Vec<LogOutput> {
    vec![LogOutput {
        target: LogTarget::Stdout,
        path: None,
        format: LogFormat::Text,
        level: None,
    }]
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LogOutput {
    pub target: LogTarget,
    /// The file to append to. Required for — and only valid with —
    /// `target: file`.
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub format: LogFormat,
    /// This output's own level, overriding `logging.level`.
    #[serde(default)]
    pub level: Option<LogLevel>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogTarget {
    Stdout,
    Stderr,
    File,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    /// One human-readable line per event.
    #[default]
    Text,
    /// One JSON object per line.
    Json,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Off,
    Error,
    Warn,
    #[default]
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    fn filter(self) -> LevelFilter {
        match self {
            LogLevel::Off => LevelFilter::OFF,
            LogLevel::Error => LevelFilter::ERROR,
            LogLevel::Warn => LevelFilter::WARN,
            LogLevel::Info => LevelFilter::INFO,
            LogLevel::Debug => LevelFilter::DEBUG,
            LogLevel::Trace => LevelFilter::TRACE,
        }
    }
}

impl LoggingConfig {
    /// The checks that need no I/O: a file output names a path, and only a
    /// file output does.
    pub fn validate(&self) -> Result<(), String> {
        for (index, output) in self.outputs.iter().enumerate() {
            match (output.target, &output.path) {
                (LogTarget::File, None) => {
                    return Err(format!(
                        "server.logging.outputs[{index}]: target \"file\" requires a path"
                    ));
                }
                (LogTarget::File, Some(path)) if path.as_os_str().is_empty() => {
                    return Err(format!(
                        "server.logging.outputs[{index}]: path must be non-empty"
                    ));
                }
                (LogTarget::Stdout | LogTarget::Stderr, Some(_)) => {
                    return Err(format!(
                        "server.logging.outputs[{index}]: path is only valid with target \"file\""
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync>;
type Subscriber = Layered<Vec<BoxedLayer>, Registry>;

/// Install the process-wide subscriber described by `config`. Call once, at
/// startup; events emitted before it are dropped.
pub fn init(config: &LoggingConfig) -> Result<(), Box<dyn std::error::Error>> {
    subscriber(config)?.try_init()?;
    Ok(())
}

/// Build the subscriber: one layer per configured output, each behind its own
/// level filter. Opens (creating, appending to) every file output.
fn subscriber(config: &LoggingConfig) -> Result<Subscriber, Box<dyn std::error::Error>> {
    config.validate()?;
    let mut layers = Vec::with_capacity(config.outputs.len());
    for output in &config.outputs {
        let filter = level_filter(output.level.unwrap_or(config.level));
        let layer = match (output.target, &output.path) {
            (LogTarget::Stdout, _) => layer(
                output.format,
                std::io::stdout,
                std::io::stdout().is_terminal(),
            ),
            (LogTarget::Stderr, _) => layer(
                output.format,
                std::io::stderr,
                std::io::stderr().is_terminal(),
            ),
            (LogTarget::File, path) => {
                let path = path.as_ref().expect("validated: a file output has a path");
                let file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|err| format!("cannot open log file '{}': {err}", path.display()))?;
                layer(output.format, Mutex::new(file), false)
            }
        };
        layers.push(layer.with_filter(filter).boxed());
    }
    Ok(tracing_subscriber::registry().with(layers))
}

/// `level` for nereid's own events; dependencies at `warn` and above, or less
/// if `level` itself is stricter.
fn level_filter(level: LogLevel) -> Targets {
    let own = level.filter();
    let dependencies = own.min(LevelFilter::from_level(Level::WARN));
    Targets::new()
        .with_default(dependencies)
        .with_target(env!("CARGO_CRATE_NAME"), own)
}

fn layer<W>(format: LogFormat, writer: W, ansi: bool) -> BoxedLayer
where
    W: for<'writer> fmt::MakeWriter<'writer> + Send + Sync + 'static,
{
    match format {
        // The module path adds little to a line a person reads; the JSON
        // records keep it (as `target`) for filtering.
        LogFormat::Text => fmt::layer()
            .with_writer(writer)
            .with_ansi(ansi)
            .with_target(false)
            .boxed(),
        LogFormat::Json => fmt::layer()
            .json()
            .flatten_event(true)
            .with_writer(writer)
            .boxed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(yaml: &str) -> Result<LoggingConfig, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    fn temp_file(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("nereid-log-{tag}-{nanos}.log"))
    }

    fn file_output(
        path: &std::path::Path,
        format: LogFormat,
        level: Option<LogLevel>,
    ) -> LogOutput {
        LogOutput {
            target: LogTarget::File,
            path: Some(path.to_path_buf()),
            format,
            level,
        }
    }

    #[test]
    fn defaults_to_info_text_on_stdout() {
        let config = parse("{}").expect("an empty section parses");
        assert_eq!(config, LoggingConfig::default());
        assert_eq!(config.level, LogLevel::Info);
        assert_eq!(config.outputs.len(), 1);
        assert_eq!(config.outputs[0].target, LogTarget::Stdout);
        assert_eq!(config.outputs[0].format, LogFormat::Text);
        config.validate().expect("the default is valid");
    }

    #[test]
    fn parses_levels_and_outputs() {
        let config = parse(
            r#"
level: warn
outputs:
  - target: stderr
  - target: file
    path: /var/log/nereid/server.jsonl
    format: json
    level: debug
"#,
        )
        .expect("config should parse");
        assert_eq!(config.level, LogLevel::Warn);
        assert_eq!(config.outputs[0].target, LogTarget::Stderr);
        assert_eq!(config.outputs[0].level, None);
        assert_eq!(config.outputs[1].format, LogFormat::Json);
        assert_eq!(config.outputs[1].level, Some(LogLevel::Debug));
        config.validate().expect("config should validate");
    }

    #[test]
    fn rejects_unknown_values_and_fields() {
        assert!(parse("level: loud").is_err());
        assert!(parse("outputs: [{target: syslog}]").is_err());
        assert!(parse("outputs: [{target: stdout, format: xml}]").is_err());
        assert!(parse("outputs: [{target: stdout, colour: true}]").is_err());
    }

    #[test]
    fn a_path_belongs_to_file_outputs_only() {
        let missing = parse("outputs: [{target: file}]").unwrap();
        assert!(missing.validate().unwrap_err().contains("requires a path"));
        let stray = parse("outputs: [{target: stdout, path: x.log}]").unwrap();
        assert!(stray.validate().unwrap_err().contains("only valid with"));
    }

    #[test]
    fn an_unopenable_log_file_is_an_error() {
        let config = LoggingConfig {
            level: LogLevel::Info,
            outputs: vec![file_output(
                std::path::Path::new("/nonexistent-nereid-dir/server.log"),
                LogFormat::Text,
                None,
            )],
        };
        let err = subscriber(&config)
            .err()
            .expect("the directory does not exist");
        assert!(err.to_string().contains("cannot open log file"), "{err}");
    }

    /// Two file outputs with different formats and levels: each gets the
    /// events at its own level, in its own format.
    #[test]
    fn outputs_filter_and_format_independently() {
        let text = temp_file("text");
        let json = temp_file("json");
        let config = LoggingConfig {
            level: LogLevel::Warn,
            outputs: vec![
                file_output(&text, LogFormat::Text, None),
                file_output(&json, LogFormat::Json, Some(LogLevel::Debug)),
            ],
        };
        tracing::subscriber::with_default(subscriber(&config).unwrap(), || {
            tracing::debug!(model = "model3", "job completed");
            tracing::warn!(model = "model3", error = "boom", "job failed");
            tracing::trace!("too verbose for either output");
        });

        let text_log = std::fs::read_to_string(&text).unwrap();
        assert!(text_log.contains("WARN"), "{text_log}");
        assert!(text_log.contains("job failed"), "{text_log}");
        assert!(text_log.contains("model=\"model3\""), "{text_log}");
        assert!(!text_log.contains("job completed"), "{text_log}");
        assert!(!text_log.contains('\u{1b}'), "no ANSI colour in a file");

        let records: Vec<serde_json::Value> = std::fs::read_to_string(&json)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
            .collect();
        assert_eq!(records.len(), 2, "debug and warn, not trace");
        assert_eq!(records[0]["level"], "DEBUG");
        assert_eq!(records[0]["message"], "job completed");
        assert_eq!(records[0]["model"], "model3");
        assert_eq!(records[1]["level"], "WARN");
        assert_eq!(records[1]["error"], "boom");
        assert!(records[1]["timestamp"].is_string());

        let _ = std::fs::remove_file(text);
        let _ = std::fs::remove_file(json);
    }

    /// Dependencies are held to `warn` however verbose nereid's own level is.
    #[test]
    fn dependency_events_pass_at_warn_and_above_only() {
        let path = temp_file("deps");
        let config = LoggingConfig {
            level: LogLevel::Trace,
            outputs: vec![file_output(&path, LogFormat::Text, None)],
        };
        tracing::subscriber::with_default(subscriber(&config).unwrap(), || {
            tracing::debug!(target: "h2::codec", "frame chatter");
            tracing::warn!(target: "h2::codec", "connection reset");
            tracing::trace!("nereid's own trace");
        });
        let log = std::fs::read_to_string(&path).unwrap();
        assert!(!log.contains("frame chatter"), "{log}");
        assert!(log.contains("connection reset"), "{log}");
        assert!(log.contains("nereid's own trace"), "{log}");
        let _ = std::fs::remove_file(path);
    }
}
