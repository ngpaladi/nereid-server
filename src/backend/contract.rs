//! A model's declared tensor **contract** and all request/response validation.
//!
//! Parsed by [`crate::configuration::contract`] (from `model_inference.textproto`),
//! backend-agnostic, and owned by the core server — so dtype/shape/batch validation is identical for every backend.
//! A single-tensor model is represented as one input named `"input"` and one
//! output named `"output"`; an output-only model has no inputs. The nested
//! `input {}` / `output {}` form yields the multi-tensor case directly.

use tonic::Status;

/// One named tensor in a model's contract. `dims` excludes the batch dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    /// KServe datatype, e.g. `"FP32"`.
    pub dtype: String,
    pub dims: Vec<i64>,
}

/// A model's declared inputs and outputs plus its max batch size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    pub max_batch_size: i64,
    /// Whether output datatypes are authoritative and must match what the model
    /// returns. True for the nested (multi-tensor) form, where each output's
    /// `data_type` is declared; false for the flat single-tensor form, where the
    /// output dtype is whatever the model produces.
    pub strict_output_dtype: bool,
}

impl Contract {
    /// Whether the model consumes a tensor input.
    pub fn has_input(&self) -> bool {
        !self.inputs.is_empty()
    }

    /// True when a batch dimension is declared.
    pub fn has_batch_dim(&self) -> bool {
        self.max_batch_size > 0
    }

    /// Validate a request tensor's shape against `spec`, allowing an omitted
    /// batch dimension (auto-expanded later) exactly as the model declares.
    pub fn validate_input_shape(
        &self,
        spec: &TensorSpec,
        request_shape: &[i64],
        model_name: &str,
    ) -> Result<(), Status> {
        validate_tensor_shape(&spec.dims, self.max_batch_size, request_shape, model_name)
    }

    /// Return the effective shape to feed the model, inserting a leading batch
    /// dimension of 1 when the request omitted the declared batch dimension.
    /// Expects `request_shape` to have already passed [`Self::validate_input_shape`].
    pub fn normalize_request_shape(&self, spec: &TensorSpec, request_shape: Vec<i64>) -> Vec<i64> {
        if self.has_batch_dim() && request_shape.len() == spec.dims.len() {
            let mut expanded = Vec::with_capacity(request_shape.len() + 1);
            expanded.push(1);
            expanded.extend(request_shape);
            expanded
        } else {
            request_shape
        }
    }

    /// The expected request batch size (leading dim) if the request carries a
    /// batch dimension, else `None`. `normalized` must be batch-normalized.
    pub fn expected_batch(&self, normalized: &[i64]) -> Option<i64> {
        if self.has_batch_dim() {
            normalized.first().copied()
        } else {
            None
        }
    }

    /// Validate a model's output tensor shape against `spec` (dims), and — when
    /// the batch dimension is present and `expected_batch` is `Some` — that its
    /// batch size matches the request. A wrong-shaped output is a model/config
    /// bug, so this returns `Status::internal`.
    pub fn validate_output_shape(
        &self,
        spec: &TensorSpec,
        actual: &[i64],
        expected_batch: Option<i64>,
        model_name: &str,
    ) -> Result<(), Status> {
        let declared = &spec.dims;
        let offset = if self.has_batch_dim() && actual.len() == declared.len() + 1 {
            1
        } else if actual.len() == declared.len() {
            0
        } else {
            let allowed = if self.has_batch_dim() {
                format!(
                    "{} (or {} with a batch dimension)",
                    declared.len(),
                    declared.len() + 1
                )
            } else {
                declared.len().to_string()
            };
            return Err(Status::internal(format!(
                "model '{model_name}' output rank mismatch: expected {allowed}, got {}",
                actual.len()
            )));
        };

        if offset == 1
            && let Some(expected) = expected_batch
            && actual[0] != expected
        {
            return Err(Status::internal(format!(
                "model '{model_name}' output batch size {} does not match input batch size {expected}",
                actual[0]
            )));
        }

        for (index, expected_dim) in declared.iter().enumerate() {
            let actual_dim = actual[index + offset];
            if *expected_dim != -1 && *expected_dim != actual_dim {
                return Err(Status::internal(format!(
                    "model '{model_name}' output shape mismatch at dimension {}: declared {}, got {}",
                    index + offset,
                    expected_dim,
                    actual_dim
                )));
            }
        }
        Ok(())
    }

    /// The advertised metadata shape for `spec`: a leading `-1` (variable batch)
    /// when a batch dimension is declared, followed by the declared dims.
    pub fn metadata_shape(&self, spec: &TensorSpec) -> Vec<i64> {
        let mut shape = Vec::with_capacity(spec.dims.len() + 1);
        if self.has_batch_dim() {
            shape.push(-1);
        }
        shape.extend_from_slice(&spec.dims);
        shape
    }
}

fn validate_tensor_shape(
    input_shape: &[i64],
    max_batch_size: i64,
    request_shape: &[i64],
    model_name: &str,
) -> Result<(), Status> {
    if request_shape.is_empty() {
        return Err(Status::invalid_argument("tensor chunk shape is required"));
    }
    if request_shape.iter().any(|dim| *dim <= 0) {
        return Err(Status::invalid_argument(
            "tensor chunk shape dimensions must be positive",
        ));
    }

    let has_batch = max_batch_size > 0;
    let batched_rank = input_shape.len() + usize::from(has_batch);

    // A request may carry the declared batch dimension or omit it (auto-expanded
    // to size 1).
    let shape_offset = if request_shape.len() == batched_rank {
        if has_batch {
            let batch_size = request_shape[0];
            if batch_size > max_batch_size {
                return Err(Status::invalid_argument(format!(
                    "batch size {batch_size} exceeds max_batch_size {max_batch_size} for model '{model_name}'"
                )));
            }
            1
        } else {
            0
        }
    } else if has_batch && request_shape.len() == input_shape.len() {
        0
    } else {
        let allowed = if has_batch {
            format!(
                "expected {} (or {} without the batch dimension)",
                batched_rank,
                input_shape.len()
            )
        } else {
            format!("expected {batched_rank}")
        };
        return Err(Status::invalid_argument(format!(
            "input tensor rank mismatch for model '{model_name}': {allowed}, got {}",
            request_shape.len()
        )));
    };

    for (index, expected_dim) in input_shape.iter().enumerate() {
        let actual_dim = request_shape[index + shape_offset];
        if *expected_dim != -1 && *expected_dim != actual_dim {
            return Err(Status::invalid_argument(format!(
                "input tensor shape mismatch for model '{model_name}' at dimension {}: expected {}, got {}",
                index + shape_offset,
                expected_dim,
                actual_dim
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Contract, TensorSpec};

    fn spec(name: &str, dims: Vec<i64>) -> TensorSpec {
        TensorSpec {
            name: name.to_string(),
            dtype: "FP32".to_string(),
            dims,
        }
    }

    /// A single-input contract, as parsed from the flat form.
    fn input_contract(dims: Vec<i64>, max_batch_size: i64) -> Contract {
        Contract {
            inputs: vec![spec("input", dims)],
            outputs: Vec::new(),
            max_batch_size,
            strict_output_dtype: false,
        }
    }

    #[test]
    fn validate_output_shape_accepts_declared_and_rejects_mismatch() {
        let contract = Contract {
            inputs: vec![spec("input", vec![4])],
            outputs: vec![spec("output", vec![4])],
            max_batch_size: 4,
            strict_output_dtype: false,
        };
        let out = &contract.outputs[0];

        // With or without the optional batch dimension.
        contract
            .validate_output_shape(out, &[1, 4], Some(1), "m")
            .expect("batched output ok");
        contract
            .validate_output_shape(out, &[4], None, "m")
            .expect("unbatched output ok");

        // Wrong trailing dim and wrong rank are both rejected.
        assert!(
            contract
                .validate_output_shape(out, &[1, 5], Some(1), "m")
                .is_err()
        );
        assert!(
            contract
                .validate_output_shape(out, &[1, 1, 4], Some(1), "m")
                .is_err()
        );

        // Output batch that disagrees with the input batch is rejected.
        assert!(
            contract
                .validate_output_shape(out, &[3, 4], Some(2), "m")
                .is_err(),
            "output batch 3 must not pass for input batch 2"
        );
        contract
            .validate_output_shape(out, &[2, 4], Some(2), "m")
            .expect("matching batch ok");

        // A -1 declared dim matches any positive size.
        let variable = Contract {
            inputs: vec![spec("input", vec![4])],
            outputs: vec![spec("output", vec![-1])],
            max_batch_size: 0,
            strict_output_dtype: false,
        };
        variable
            .validate_output_shape(&variable.outputs[0], &[7], None, "m")
            .expect("variable output dim ok");
    }

    #[test]
    fn flat_contract_without_batch_uses_request_shape_directly() {
        let contract = input_contract(vec![-1, 16], 0);
        let spec = &contract.inputs[0];
        contract
            .validate_input_shape(spec, &[10, 16], "model")
            .expect("shape should match");
        assert!(
            contract
                .validate_input_shape(spec, &[1, 10, 16], "model")
                .is_err()
        );
    }

    #[test]
    fn flat_contract_auto_expands_missing_batch_dim() {
        let contract = input_contract(vec![16], 10);
        let spec = &contract.inputs[0];

        // Bare shape (batch omitted) and explicit batch shape both validate.
        contract
            .validate_input_shape(spec, &[16], "model")
            .expect("bare shape should be accepted");
        contract
            .validate_input_shape(spec, &[2, 16], "model")
            .expect("explicit batch shape should be accepted");

        // The bare shape is expanded to a leading batch dimension of 1, while an
        // explicit batch shape is passed through untouched.
        assert_eq!(
            contract.normalize_request_shape(spec, vec![16]),
            vec![1, 16]
        );
        assert_eq!(
            contract.normalize_request_shape(spec, vec![2, 16]),
            vec![2, 16]
        );

        // A genuinely wrong rank is still rejected.
        assert!(
            contract
                .validate_input_shape(spec, &[1, 1, 16], "model")
                .is_err()
        );
    }

    #[test]
    fn flat_contract_allows_multiple_variable_dims() {
        let contract = input_contract(vec![-1, -1, 16], 4);
        let spec = &contract.inputs[0];
        contract
            .validate_input_shape(spec, &[2, 5, 7, 16], "model")
            .expect("shape should match");
        assert!(
            contract
                .validate_input_shape(spec, &[2, 5, 7, 15], "model")
                .is_err()
        );
    }
}
