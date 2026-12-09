//! Reads a model's tensor [`Contract`] from the `model_inference.textproto` in
//! its folder: the flat single-tensor form (`input_shape` / `output_shape` /
//! `data_type` / `max_batch_size`) or the nested multi-tensor form (`input {}` /
//! `output {}` blocks). The `Contract` type itself, and all request/response
//! validation against it, live in [`crate::backend::contract`].

use std::path::Path;

use tonic::Status;

use crate::backend::{Contract, TensorSpec};
use crate::dtype;

/// Parse the `model_inference.textproto` in `model_dir`.
pub fn parse(model_dir: &Path) -> Result<Contract, Status> {
    if textproto_is_multi(model_dir) {
        parse_multi(model_dir)
    } else {
        parse_flat(model_dir)
    }
}

/// Whether a model's textproto uses the nested `input {}` / `output {}` blocks.
fn textproto_is_multi(model_dir: &Path) -> bool {
    let path = model_dir.join("model_inference.textproto");
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    contents.lines().any(|raw| {
        let line = raw.split('#').next().unwrap_or("").trim();
        line.starts_with("input {")
            || line.starts_with("input{")
            || line.starts_with("output {")
            || line.starts_with("output{")
    })
}

/// Parse the flat single-tensor form (`input_shape` / `output_shape` /
/// `data_type` / `max_batch_size`) into a one-input, one-output `Contract`.
fn parse_flat(model_dir: &Path) -> Result<Contract, Status> {
    let config_path = model_dir.join("model_inference.textproto");
    let contents = std::fs::read_to_string(&config_path).map_err(|err| {
        Status::failed_precondition(format!("failed to read {}: {err}", config_path.display()))
    })?;

    fn parse_shape_dims(
        field: &str,
        raw_value: &str,
        raw_line: &str,
        path: &Path,
    ) -> Result<Vec<i64>, Status> {
        let inner = raw_value
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| {
                Status::failed_precondition(format!(
                    "invalid {field} in {}: '{raw_line}'. expected bracketed dimensions such as `{field}: [1, 16]`",
                    path.display()
                ))
            })?
            .trim();
        let dims_str: Vec<&str> = inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if dims_str.is_empty() {
            return Err(Status::failed_precondition(format!(
                "invalid {field} in {}: '{raw_line}'. expected bracketed dimensions such as `{field}: [1, 16]`",
                path.display()
            )));
        }
        let mut dims = Vec::with_capacity(dims_str.len());
        for dim_str in dims_str {
            let dim = dim_str.parse::<i64>().map_err(|err| {
                Status::failed_precondition(format!(
                    "failed parsing {field} dimension '{dim_str}' in {}: {err}",
                    path.display()
                ))
            })?;
            if dim == 0 || dim < -1 {
                return Err(Status::failed_precondition(format!(
                    "{field} dimensions in {} must be positive or -1",
                    path.display()
                )));
            }
            dims.push(dim);
        }
        Ok(dims)
    }

    let mut input_shape = None::<Vec<i64>>;
    let mut output_shape = None::<Vec<i64>>;
    let mut data_type = None::<String>;
    let mut max_batch_size = 0i64;
    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (field, raw_value) = line.split_once(':').ok_or_else(|| {
            Status::failed_precondition(format!(
                "invalid model_inference line in {}: '{raw_line}'",
                config_path.display()
            ))
        })?;
        match field.trim() {
            "input_shape" => {
                input_shape = Some(parse_shape_dims(
                    "input_shape",
                    raw_value,
                    raw_line,
                    &config_path,
                )?)
            }
            "output_shape" => {
                output_shape = Some(parse_shape_dims(
                    "output_shape",
                    raw_value,
                    raw_line,
                    &config_path,
                )?)
            }
            "data_type" => {
                let value = raw_value.trim().trim_matches('"').to_string();
                if dtype::kserve_fixed_width(&value).is_none() {
                    return Err(Status::failed_precondition(format!(
                        "unsupported data_type '{value}' in {}",
                        config_path.display()
                    )));
                }
                data_type = Some(value);
            }
            "max_batch_size" => {
                max_batch_size = raw_value.trim().parse::<i64>().map_err(|err| {
                    Status::failed_precondition(format!(
                        "failed parsing max_batch_size in {}: {err}",
                        config_path.display()
                    ))
                })?;
                if max_batch_size < 0 {
                    return Err(Status::failed_precondition(format!(
                        "max_batch_size in {} must be >= 0",
                        config_path.display()
                    )));
                }
            }
            _ => {}
        }
    }

    if input_shape.is_none() && output_shape.is_none() {
        return Err(Status::failed_precondition(format!(
            "{} must declare input_shape and/or output_shape",
            config_path.display()
        )));
    }

    let dt = data_type.unwrap_or_else(|| "FP32".to_string());
    let inputs = input_shape
        .map(|dims| {
            vec![TensorSpec {
                name: "input".to_string(),
                dtype: dt.clone(),
                dims,
            }]
        })
        .unwrap_or_default();
    let outputs = output_shape
        .map(|dims| {
            vec![TensorSpec {
                name: "output".to_string(),
                dtype: dt.clone(),
                dims,
            }]
        })
        .unwrap_or_default();

    Ok(Contract {
        inputs,
        outputs,
        max_batch_size,
        strict_output_dtype: false,
    })
}

/// Parse the nested multi-tensor form into a `Contract` (output dtypes are
/// authoritative).
fn parse_multi(model_dir: &Path) -> Result<Contract, Status> {
    let config_path = model_dir.join("model_inference.textproto");
    let contents = std::fs::read_to_string(&config_path).map_err(|err| {
        Status::failed_precondition(format!("failed to read {}: {err}", config_path.display()))
    })?;

    let fail =
        |msg: String| Status::failed_precondition(format!("{msg} in {}", config_path.display()));

    #[derive(Default)]
    struct Pending {
        name: Option<String>,
        dtype: Option<String>,
        dims: Option<Vec<i64>>,
    }

    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut max_batch_size = 0i64;
    let mut block: Option<bool> = None; // Some(true)=input, Some(false)=output
    let mut pending = Pending::default();
    let unquote = |s: &str| s.trim().trim_matches('"').to_string();

    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("input {") || line.starts_with("input{") {
            if block.is_some() {
                return Err(fail("nested/unclosed block".to_string()));
            }
            block = Some(true);
            pending = Pending::default();
            continue;
        }
        if line.starts_with("output {") || line.starts_with("output{") {
            if block.is_some() {
                return Err(fail("nested/unclosed block".to_string()));
            }
            block = Some(false);
            pending = Pending::default();
            continue;
        }
        if line == "}" {
            let is_input = block.ok_or_else(|| fail("stray '}'".to_string()))?;
            let name = pending
                .name
                .take()
                .ok_or_else(|| fail("block missing name".to_string()))?;
            let dims = pending
                .dims
                .take()
                .ok_or_else(|| fail(format!("input/output '{name}' missing dims")))?;
            let dtype = pending.dtype.take().unwrap_or_else(|| "FP32".to_string());
            if dtype::kserve_fixed_width(&dtype).is_none() {
                return Err(fail(format!(
                    "unsupported data_type '{dtype}' for '{name}'"
                )));
            }
            let spec = TensorSpec { name, dtype, dims };
            if is_input {
                inputs.push(spec);
            } else {
                outputs.push(spec);
            }
            block = None;
            continue;
        }

        let (field, value) = line
            .split_once(':')
            .ok_or_else(|| fail(format!("invalid line '{raw_line}'")))?;
        match (block, field.trim()) {
            (None, "max_batch_size") => {
                max_batch_size = value
                    .trim()
                    .parse::<i64>()
                    .map_err(|err| fail(format!("bad max_batch_size: {err}")))?;
                if max_batch_size < 0 {
                    return Err(fail("max_batch_size must be >= 0".to_string()));
                }
            }
            (Some(_), "name") => pending.name = Some(unquote(value)),
            (Some(_), "data_type") => pending.dtype = Some(unquote(value)),
            (Some(_), "dims") => {
                let inner = value
                    .trim()
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| fail(format!("dims must be bracketed: '{raw_line}'")))?;
                let mut dims = Vec::new();
                for d in inner.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let dim = d
                        .parse::<i64>()
                        .map_err(|err| fail(format!("bad dim '{d}': {err}")))?;
                    if dim == 0 || dim < -1 {
                        return Err(fail("dims must be positive or -1".to_string()));
                    }
                    dims.push(dim);
                }
                if dims.is_empty() {
                    return Err(fail("dims must be non-empty".to_string()));
                }
                pending.dims = Some(dims);
            }
            _ => {}
        }
    }

    if block.is_some() {
        return Err(fail("unclosed block".to_string()));
    }
    if inputs.is_empty() || outputs.is_empty() {
        return Err(fail(
            "multi-tensor model needs at least one input and one output".to_string(),
        ));
    }

    Ok(Contract {
        inputs,
        outputs,
        max_batch_size,
        strict_output_dtype: true,
    })
}

#[cfg(test)]
mod tests {
    use super::{parse, textproto_is_multi};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("nereid-contract-{prefix}-{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn flat_contract_allows_variable_dims_and_max_batch_size() {
        let base = temp_dir("flat-variable");
        fs::write(
            base.join("model_inference.textproto"),
            b"input_shape: [-1, 16]\nmax_batch_size: 8\n",
        )
        .expect("write textproto");

        let contract = parse(&base).expect("parse contract");
        assert_eq!(contract.inputs.len(), 1);
        assert_eq!(contract.inputs[0].dims, vec![-1, 16]);
        assert_eq!(contract.max_batch_size, 8);
        assert!(contract.outputs.is_empty());
        assert!(!contract.strict_output_dtype);

        let spec = &contract.inputs[0];
        contract
            .validate_input_shape(spec, &[4, 10, 16], "model")
            .expect("shape should match");
        assert!(
            contract
                .validate_input_shape(spec, &[9, 10, 16], "model")
                .is_err()
        );
        assert!(
            contract
                .validate_input_shape(spec, &[4, 10, 15], "model")
                .is_err()
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn multi_contract_parses_nested_blocks() {
        let base = temp_dir("multi");
        fs::write(
            base.join("model_inference.textproto"),
            b"max_batch_size: 4\n\
              input {\n  name: \"a\"\n  data_type: \"FP32\"\n  dims: [4]\n}\n\
              input {\n  name: \"b\"\n  dims: [4]\n}\n\
              output {\n  name: \"sum\"\n  data_type: \"FP32\"\n  dims: [4]\n}\n",
        )
        .expect("write textproto");

        assert!(textproto_is_multi(&base), "nested blocks -> multi");
        let contract = parse(&base).expect("parse multi contract");
        assert_eq!(contract.max_batch_size, 4);
        assert!(contract.strict_output_dtype);
        assert_eq!(contract.inputs.len(), 2);
        assert_eq!(contract.inputs[0].name, "a");
        assert_eq!(contract.inputs[0].dtype, "FP32");
        assert_eq!(contract.inputs[0].dims, vec![4]);
        // data_type defaults to FP32 when omitted.
        assert_eq!(contract.inputs[1].name, "b");
        assert_eq!(contract.inputs[1].dtype, "FP32");
        assert_eq!(contract.outputs.len(), 1);
        assert_eq!(contract.outputs[0].name, "sum");

        // A flat single-tensor textproto is NOT detected as multi.
        let flat = temp_dir("flat");
        fs::write(
            flat.join("model_inference.textproto"),
            b"input_shape: [16]\nmax_batch_size: 8\n",
        )
        .expect("write flat");
        assert!(!textproto_is_multi(&flat), "flat form -> not multi");

        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&flat);
    }

    #[test]
    fn multi_contract_rejects_block_missing_dims() {
        let base = temp_dir("multi-bad");
        fs::write(
            base.join("model_inference.textproto"),
            b"input {\n  name: \"a\"\n}\noutput {\n  name: \"y\"\n  dims: [4]\n}\n",
        )
        .expect("write");
        assert!(parse(&base).is_err(), "input without dims must be rejected");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn invalid_output_shape_error_names_output_shape() {
        let base = temp_dir("bad-output-shape");
        // A malformed output_shape must report `output_shape`, not `input_shape`.
        fs::write(
            base.join("model_inference.textproto"),
            b"output_shape: not-a-list\n",
        )
        .expect("write textproto");
        let err = parse(&base).expect_err("should reject");
        assert!(
            err.message().contains("output_shape"),
            "error should name output_shape, got: {}",
            err.message()
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn flat_contract_parses_output_shape_when_present() {
        let base = temp_dir("output-shape");
        fs::write(
            base.join("model_inference.textproto"),
            b"input_shape: [4]\nmax_batch_size: 4\noutput_shape: [4]\n",
        )
        .expect("write textproto");

        let contract = parse(&base).expect("parse contract");
        assert_eq!(contract.outputs.len(), 1);
        assert_eq!(contract.outputs[0].dims, vec![4]);

        // A contract with no output_shape line has no declared output.
        fs::write(
            base.join("model_inference.textproto"),
            b"input_shape: [4]\nmax_batch_size: 4\n",
        )
        .expect("rewrite textproto");
        let no_output = parse(&base).expect("parse contract");
        assert!(no_output.outputs.is_empty());

        let _ = fs::remove_dir_all(&base);
    }
}
