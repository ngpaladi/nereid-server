//! Reads a Triton `config.pbtxt` (a `ModelConfig` in protobuf text format) into
//! the parts nereid uses: the tensor [`Contract`], the platform/backend the
//! model names, and its version policy.
//!
//! The text format is parsed generically, into a tree of fields, and only the
//! fields nereid has a meaning for are then read out of it. Fields that only
//! tune Triton's own scheduler or runtime (`instance_group`, `optimization`,
//! `dynamic_batching`, `model_warmup`, `parameters`, ...) are ignored. Fields
//! that change what a request or response looks like, and that nereid cannot
//! honor, are rejected by name rather than served wrongly.

use std::path::Path;

use tonic::Status;

use crate::backend::{Contract, TensorSpec};
use crate::dtype;

/// Which of a model's version directories Triton would serve
/// (`version_policy` in `config.pbtxt`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionPolicy {
    /// The `n` highest-numbered versions. Triton's default is `Latest(1)`.
    Latest(usize),
    /// Every version present.
    All,
    /// Exactly these versions.
    Specific(Vec<u64>),
}

/// What nereid takes from a `config.pbtxt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TritonModelConfig {
    /// `name`, when the file states it. Triton requires it to match the
    /// model's directory name.
    pub name: Option<String>,
    /// `platform`, e.g. `"onnxruntime_onnx"`.
    pub platform: Option<String>,
    /// `backend`, e.g. `"onnxruntime"`.
    pub backend: Option<String>,
    /// `default_model_filename`: the artifact's name inside a version
    /// directory, when it is not the backend's default.
    pub default_model_filename: Option<String>,
    pub version_policy: VersionPolicy,
    pub contract: Contract,
}

/// Read and interpret the `config.pbtxt` at `path`.
pub fn read(path: &Path) -> Result<TritonModelConfig, Status> {
    let text = std::fs::read_to_string(path).map_err(|err| {
        Status::failed_precondition(format!("failed to read {}: {err}", path.display()))
    })?;
    parse(&text).map_err(|msg| Status::failed_precondition(format!("{msg} in {}", path.display())))
}

/// Interpret the text of a `config.pbtxt`. Errors are bare messages; [`read`]
/// adds the file they came from.
pub fn parse(text: &str) -> Result<TritonModelConfig, String> {
    let message = Parser::new(text)?.document()?;

    for (field, why) in [
        (
            "ensemble_scheduling",
            "ensemble models are not supported (nereid has no ensemble scheduler)",
        ),
        (
            "sequence_batching",
            "sequence batching (stateful models) is not supported",
        ),
    ] {
        if message.has(field) {
            return Err(format!("`{field}` is set, but {why}"));
        }
    }

    let max_batch_size =
        match message.scalar("max_batch_size")? {
            Some(raw) => raw.parse::<i64>().ok().filter(|n| *n >= 0).ok_or_else(|| {
                format!("max_batch_size must be a non-negative integer, got '{raw}'")
            })?,
            None => 0,
        };

    let inputs = tensors(&message, "input")?;
    let outputs = tensors(&message, "output")?;
    if outputs.is_empty() {
        return Err("at least one `output` must be declared".to_string());
    }

    Ok(TritonModelConfig {
        name: message.string("name")?,
        platform: message.string("platform")?,
        backend: message.string("backend")?,
        default_model_filename: message.string("default_model_filename")?,
        version_policy: version_policy(&message)?,
        contract: Contract {
            inputs,
            outputs,
            max_batch_size,
            // config.pbtxt declares every output's data_type, so it is
            // authoritative, as in the nested model_inference.textproto form.
            strict_output_dtype: true,
        },
    })
}

/// The `input` or `output` tensors of a model config, in declared order.
fn tensors(message: &Message, field: &str) -> Result<Vec<TensorSpec>, String> {
    let mut specs: Vec<TensorSpec> = Vec::new();
    for value in message.all(field) {
        let Value::Message(tensor) = value else {
            return Err(format!("`{field}` must be a message"));
        };
        let name = tensor
            .string("name")?
            .filter(|name| !name.is_empty())
            .ok_or_else(|| format!("an `{field}` is missing its name"))?;
        if specs.iter().any(|spec| spec.name == name) {
            return Err(format!("{field} '{name}' is declared twice"));
        }

        for (unsupported, why) in [
            (
                "reshape",
                "nereid passes tensors to the model in their declared shape",
            ),
            ("is_shape_tensor", "shape tensors are not supported"),
            (
                "optional",
                "every declared input is required on every request",
            ),
            (
                "is_non_linear_format_io",
                "non-linear tensor formats are not supported",
            ),
        ] {
            // A boolean spelled out as `false` changes nothing; `reshape` is a
            // message, so its presence alone is the setting.
            let set = match tensor.first(unsupported) {
                None => false,
                Some(Value::Scalar(flag)) => flag != "false",
                Some(_) => true,
            };
            if set {
                return Err(format!(
                    "{field} '{name}' sets `{unsupported}`, which is not supported: {why}"
                ));
            }
        }

        let raw_type = tensor
            .scalar("data_type")?
            .ok_or_else(|| format!("{field} '{name}' is missing data_type"))?;
        let dtype = raw_type.strip_prefix("TYPE_").unwrap_or(&raw_type);
        if dtype::kserve_fixed_width(dtype).is_none() {
            return Err(format!(
                "{field} '{name}' has data_type {raw_type}, which is not supported \
                 (nereid serves fixed-width numeric and boolean tensors only)"
            ));
        }

        let mut dims = Vec::new();
        for dim in tensor.all("dims") {
            let Value::Scalar(raw) = dim else {
                return Err(format!("{field} '{name}' has a non-numeric dims entry"));
            };
            let dim = raw
                .parse::<i64>()
                .ok()
                .filter(|dim| *dim > 0 || *dim == -1)
                .ok_or_else(|| {
                    format!("{field} '{name}' dims must be positive or -1, got '{raw}'")
                })?;
            dims.push(dim);
        }
        if dims.is_empty() {
            return Err(format!("{field} '{name}' is missing dims"));
        }

        specs.push(TensorSpec {
            name,
            dtype: dtype.to_string(),
            dims,
        });
    }
    Ok(specs)
}

fn version_policy(message: &Message) -> Result<VersionPolicy, String> {
    let Some(value) = message.first("version_policy") else {
        return Ok(VersionPolicy::Latest(1));
    };
    let Value::Message(policy) = value else {
        return Err("`version_policy` must be a message".to_string());
    };
    let choice = |name: &str| match policy.first(name) {
        Some(Value::Message(inner)) => Ok(Some(inner)),
        Some(_) => Err(format!("version_policy.{name} must be a message")),
        None => Ok(None),
    };
    if let Some(latest) = choice("latest")? {
        let count = match latest.scalar("num_versions")? {
            Some(raw) => raw
                .parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    format!(
                        "version_policy.latest.num_versions must be a positive integer, got '{raw}'"
                    )
                })?,
            None => 1,
        };
        return Ok(VersionPolicy::Latest(count));
    }
    if choice("all")?.is_some() {
        return Ok(VersionPolicy::All);
    }
    if let Some(specific) = choice("specific")? {
        let mut versions = Vec::new();
        for value in specific.all("versions") {
            let Value::Scalar(raw) = value else {
                return Err("version_policy.specific.versions must be integers".to_string());
            };
            let version = raw.parse::<u64>().ok().filter(|v| *v > 0).ok_or_else(|| {
                format!("version_policy.specific.versions must be positive integers, got '{raw}'")
            })?;
            if !versions.contains(&version) {
                versions.push(version);
            }
        }
        if versions.is_empty() {
            return Err("version_policy.specific must list at least one version".to_string());
        }
        return Ok(VersionPolicy::Specific(versions));
    }
    Err("`version_policy` must set one of latest, all or specific".to_string())
}

/// One parsed text-format value.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Value {
    /// A string, number, boolean or enum name, as written (strings unquoted).
    Scalar(String),
    Message(Message),
    List(Vec<Value>),
}

/// A text-format message: its fields in the order written. A repeated field
/// appears once per occurrence, or once with a [`Value::List`], or both.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Message(Vec<(String, Value)>);

impl Message {
    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|(field, _)| field == name)
    }

    /// Every value of a (possibly repeated) field, with lists flattened.
    fn all(&self, name: &str) -> impl Iterator<Item = &Value> + use<'_> {
        let mut values = Vec::new();
        for (field, value) in &self.0 {
            if field == name {
                match value {
                    Value::List(items) => values.extend(items),
                    other => values.push(other),
                }
            }
        }
        values.into_iter()
    }

    fn first(&self, name: &str) -> Option<&Value> {
        self.all(name).next()
    }

    /// A singular scalar field. As in protobuf, the last occurrence wins.
    fn scalar(&self, name: &str) -> Result<Option<String>, String> {
        match self.all(name).last() {
            None => Ok(None),
            Some(Value::Scalar(raw)) => Ok(Some(raw.clone())),
            Some(_) => Err(format!("`{name}` must be a single value")),
        }
    }

    /// A singular string field; an empty string counts as unset, as in proto3.
    fn string(&self, name: &str) -> Result<Option<String>, String> {
        Ok(self.scalar(name)?.filter(|value| !value.is_empty()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Token {
    /// A bare word: field name, number, boolean or enum name.
    Word(String),
    /// A quoted string, unescaped.
    Str(String),
    Punct(char),
}

struct Parser {
    tokens: Vec<(Token, usize)>,
    pos: usize,
}

impl Parser {
    fn new(text: &str) -> Result<Self, String> {
        Ok(Self {
            tokens: tokenize(text)?,
            pos: 0,
        })
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|(token, _)| token)
    }

    fn eat(&mut self, punct: char) -> bool {
        if self.peek() == Some(&Token::Punct(punct)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// "line N" for the token at the cursor (or the end of the file).
    fn here(&self) -> String {
        match self.tokens.get(self.pos).or(self.tokens.last()) {
            Some((_, line)) => format!("line {line}"),
            None => "line 1".to_string(),
        }
    }

    fn document(mut self) -> Result<Message, String> {
        let message = self.message(None)?;
        Ok(message)
    }

    /// Fields up to `close` (or the end of input when `None`).
    fn message(&mut self, close: Option<char>) -> Result<Message, String> {
        let mut fields = Vec::new();
        loop {
            match self.peek() {
                None => {
                    return match close {
                        None => Ok(Message(fields)),
                        Some(close) => Err(format!("missing '{close}' at end of file")),
                    };
                }
                Some(Token::Punct(c)) if Some(*c) == close => {
                    self.pos += 1;
                    return Ok(Message(fields));
                }
                Some(Token::Word(_)) => {}
                Some(_) => return Err(format!("expected a field name at {}", self.here())),
            }
            let Some(Token::Word(name)) = self.peek().cloned() else {
                unreachable!("checked above");
            };
            self.pos += 1;
            let colon = self.eat(':');
            let value = match self.peek() {
                Some(Token::Punct('{' | '<' | '[')) => self.value()?,
                _ if colon => self.value()?,
                _ => {
                    return Err(format!(
                        "expected ':' or '{{' after `{name}` at {}",
                        self.here()
                    ));
                }
            };
            fields.push((name, value));
            // Field separators are optional in the text format.
            let _ = self.eat(',') || self.eat(';');
        }
    }

    fn value(&mut self) -> Result<Value, String> {
        let Some(token) = self.peek().cloned() else {
            return Err("unexpected end of file, expected a value".to_string());
        };
        self.pos += 1;
        match token {
            Token::Punct('{') => Ok(Value::Message(self.message(Some('}'))?)),
            Token::Punct('<') => Ok(Value::Message(self.message(Some('>'))?)),
            Token::Punct('[') => {
                let mut items = Vec::new();
                loop {
                    if self.eat(']') {
                        return Ok(Value::List(items));
                    }
                    if !items.is_empty() && !self.eat(',') {
                        return Err(format!("expected ',' or ']' at {}", self.here()));
                    }
                    // A trailing comma is not text-format, but it is harmless.
                    if self.eat(']') {
                        return Ok(Value::List(items));
                    }
                    items.push(self.value()?);
                }
            }
            Token::Word(word) => Ok(Value::Scalar(word)),
            Token::Str(mut text) => {
                // Adjacent string literals concatenate.
                while let Some(Token::Str(more)) = self.peek() {
                    text.push_str(more);
                    self.pos += 1;
                }
                Ok(Value::Scalar(text))
            }
            Token::Punct(_) => {
                self.pos -= 1;
                Err(format!("expected a value at {}", self.here()))
            }
        }
    }
}

fn tokenize(text: &str) -> Result<Vec<(Token, usize)>, String> {
    let mut tokens = Vec::new();
    let mut line = 1usize;
    let mut chars = text.chars().peekable();
    while let Some(&c) = chars.peek() {
        match c {
            '\n' => {
                line += 1;
                chars.next();
            }
            c if c.is_whitespace() => {
                chars.next();
            }
            '#' => {
                while chars.peek().is_some_and(|c| *c != '\n') {
                    chars.next();
                }
            }
            '{' | '}' | '<' | '>' | '[' | ']' | ':' | ',' | ';' => {
                tokens.push((Token::Punct(c), line));
                chars.next();
            }
            '"' | '\'' => {
                chars.next();
                let mut value = String::new();
                loop {
                    match chars.next() {
                        None | Some('\n') => {
                            return Err(format!("unterminated string at line {line}"));
                        }
                        Some(end) if end == c => break,
                        Some('\\') => match chars.next() {
                            Some('n') => value.push('\n'),
                            Some('t') => value.push('\t'),
                            Some('r') => value.push('\r'),
                            Some(other @ ('\\' | '"' | '\'')) => value.push(other),
                            _ => {
                                return Err(format!("unsupported escape in string at line {line}"));
                            }
                        },
                        Some(other) => value.push(other),
                    }
                }
                tokens.push((Token::Str(value), line));
            }
            c if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '.') => {
                let mut word = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '.') {
                        word.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push((Token::Word(word), line));
            }
            other => return Err(format!("unexpected character '{other}' at line {line}")),
        }
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::{VersionPolicy, parse};

    /// The shape of a real Triton config: list-form tensors, enum data types,
    /// and scheduler settings nereid ignores.
    const PARTICLENET: &str = r#"
name: "particlenet"
platform: "onnxruntime_onnx"
max_batch_size: 160
dynamic_batching { preferred_batch_size: [ 80 ] }
input [
  {
    name: "pf_points"
    data_type: TYPE_FP32
    dims: [ 2, -1 ]
  },
  { name: "pf_mask" data_type: TYPE_FP32 dims: [ 1, -1 ] }
]
output [
  {
    name: "softmax"
    data_type: TYPE_FP32
    dims: [ 20 ]
    label_filename: "particlenet_labels.txt"
  }
]
instance_group [ { count: 2 kind: KIND_GPU gpus: [ 0 ] } ]
optimization { graph: { level: -1 } }
"#;

    #[test]
    fn reads_the_contract_from_a_triton_config() {
        let config = parse(PARTICLENET).expect("config parses");
        assert_eq!(config.name.as_deref(), Some("particlenet"));
        assert_eq!(config.platform.as_deref(), Some("onnxruntime_onnx"));
        assert_eq!(config.backend, None);
        assert_eq!(config.version_policy, VersionPolicy::Latest(1));

        let contract = config.contract;
        assert_eq!(contract.max_batch_size, 160);
        assert!(contract.strict_output_dtype);
        let names: Vec<&str> = contract.inputs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["pf_points", "pf_mask"]);
        assert_eq!(contract.inputs[0].dtype, "FP32");
        assert_eq!(contract.inputs[0].dims, vec![2, -1]);
        assert_eq!(contract.outputs.len(), 1);
        assert_eq!(contract.outputs[0].name, "softmax");
        assert_eq!(contract.outputs[0].dims, vec![20]);
    }

    /// Repeated fields may be written once per element instead of as a list,
    /// with or without a colon before a message.
    #[test]
    fn accepts_the_repeated_field_spelling() {
        let config = parse(
            "backend: 'pytorch'\n\
             input { name: \"x\" data_type: TYPE_INT64 dims: 3 dims: 4 }\n\
             input: { name: \"y\", data_type: TYPE_BOOL, dims: [ 1 ] }\n\
             output < name: \"z\" data_type: TYPE_FP64 dims: [ -1 ] >\n",
        )
        .expect("config parses");
        assert_eq!(config.backend.as_deref(), Some("pytorch"));
        assert_eq!(config.contract.max_batch_size, 0, "unset means no batching");
        assert_eq!(config.contract.inputs[0].dims, vec![3, 4]);
        assert_eq!(config.contract.inputs[0].dtype, "INT64");
        assert_eq!(config.contract.inputs[1].dtype, "BOOL");
        assert_eq!(config.contract.outputs[0].dtype, "FP64");
    }

    #[test]
    fn reads_every_version_policy() {
        let with = |policy: &str| {
            parse(&format!(
                "{policy}\noutput {{ name: \"y\" data_type: TYPE_FP32 dims: [1] }}"
            ))
            .map(|config| config.version_policy)
        };
        assert_eq!(
            with("version_policy: { latest { num_versions: 3 } }"),
            Ok(VersionPolicy::Latest(3))
        );
        assert_eq!(
            with("version_policy { latest { } }"),
            Ok(VersionPolicy::Latest(1))
        );
        assert_eq!(with("version_policy: { all { } }"), Ok(VersionPolicy::All));
        assert_eq!(
            with("version_policy: { specific { versions: [ 4, 2, 4 ] } }"),
            Ok(VersionPolicy::Specific(vec![4, 2]))
        );
        assert!(with("version_policy: { specific { } }").is_err());
        assert!(with("version_policy: { }").is_err());
        assert!(with("version_policy: { latest { num_versions: 0 } }").is_err());
    }

    /// Anything that would change what a request means, and that nereid cannot
    /// honor, is refused with the field's name in the message.
    #[test]
    fn rejects_what_it_cannot_serve() {
        let output = "output { name: \"y\" data_type: TYPE_FP32 dims: [1] }";
        for (config, expected) in [
            (
                format!("{output}\ninput {{ name: \"s\" data_type: TYPE_STRING dims: [1] }}"),
                "TYPE_STRING",
            ),
            (
                format!(
                    "{output}\ninput {{ name: \"x\" data_type: TYPE_FP32 dims: [1] reshape {{ shape: [] }} }}"
                ),
                "reshape",
            ),
            (
                format!(
                    "{output}\ninput {{ name: \"x\" data_type: TYPE_FP32 dims: [1] optional: true }}"
                ),
                "optional",
            ),
            (
                format!("{output}\nsequence_batching {{ }}"),
                "sequence_batching",
            ),
            (
                format!("{output}\nensemble_scheduling {{ step [ ] }}"),
                "ensemble_scheduling",
            ),
            (
                format!("{output}\ninput {{ name: \"x\" data_type: TYPE_FP32 dims: [0] }}"),
                "dims",
            ),
            (
                format!("{output}\ninput {{ name: \"x\" data_type: TYPE_FP32 }}"),
                "dims",
            ),
            (format!("{output}\n{output}"), "declared twice"),
            (format!("{output}\nmax_batch_size: -1"), "max_batch_size"),
            (
                "input { name: \"x\" data_type: TYPE_FP32 dims: [1] }".to_string(),
                "output",
            ),
        ] {
            let err = parse(&config).expect_err(&config);
            assert!(err.contains(expected), "{config:?} -> {err}");
        }

        // `optional: false` is the default spelled out, not a request for it.
        parse(&format!(
            "{output}\ninput {{ name: \"x\" data_type: TYPE_FP32 dims: [1] optional: false }}"
        ))
        .expect("optional: false is accepted");
    }

    #[test]
    fn reports_malformed_text_with_its_line() {
        for (config, expected) in [
            ("name: \"a\"\noutput {\n  name: \"y\"\n", "missing '}'"),
            ("name: \"a\"\nplatform \"x\"\n", "line 2"),
            ("name: \"unterminated\n", "unterminated string at line 1"),
            ("name: \"a\"\n\n= 3\n", "line 3"),
            ("dims: [ 1 2 ]", "expected ',' or ']'"),
        ] {
            let err = parse(config).expect_err(config);
            assert!(err.contains(expected), "{config:?} -> {err}");
        }
    }
}
