# Model repository layouts

Every model is a folder under `server.ml_backends_path`, named after the model. nereid reads that
folder in one of two layouts, decided per model, so one repository can hold both.

| | nereid layout | Triton layout |
|---|---|---|
| Contract | `model_inference.textproto` | `config.pbtxt` |
| Model files | at the folder root | inside numbered version directories |
| Backend | detected from the files, or `backend:` in `nereid.yaml` | `platform` / `backend` in `config.pbtxt` |

A folder that has a `model_inference.textproto` is always read in the nereid layout, exactly as
before; see [Model contract](model-contract.md). A folder without one, but with a `config.pbtxt`,
is read in the Triton layout described here.

Either way, `nereid.yaml` still decides *which* models are served and each one's `device` and
`queue_capacity`. Pointing `ml_backends_path` at a Triton repository does not serve every model in
it; list the ones you want under `models:` (or load them at runtime, see
[Runtime model loading](runtime-model-loading.md)).

## Triton layout

```
<ml_backends_path>/
  particlenet/
    config.pbtxt
    1/
      model.onnx
    2/
      model.onnx
    particlenet_labels.txt     # ignored
```

```yaml
server:
  bind_addr: "[::]:8001"
  ml_backends_path: "/models"      # an existing Triton model repository
models:
  - name: "particlenet"
    device: "cuda"
    queue_capacity: 16
```

### What is read from `config.pbtxt`

| Field | Use |
|---|---|
| `name` | Optional. When set it must equal the folder name, as in Triton. |
| `platform`, `backend` | Select the nereid backend (table below). |
| `max_batch_size` | The contract's `max_batch_size`; `0` or unset means no batch dimension. |
| `input`, `output` | The tensors: `name`, `data_type` (`TYPE_FP32` becomes `FP32`), `dims` (batch dimension excluded, `-1` is variable). Output datatypes are authoritative, as in the nested `model_inference.textproto` form. |
| `version_policy` | Which version directories are served (below). |
| `default_model_filename` | The SavedModel directory's name, for a TensorFlow model that does not use `model.savedmodel`. |

Both spellings of a repeated field are accepted (`input [ {...}, {...} ]` and one `input {...}` per
tensor), as are `#` comments.

| `platform` | `backend` | nereid backend | Files in the version directory |
|---|---|---|---|
| `onnxruntime_onnx` | `onnxruntime` | `onnx` | one `.onnx` file (`model.onnx`) |
| `pytorch_libtorch` | `pytorch` | `torch` | one `.pt` file (`model.pt`) |
| `tensorflow_savedmodel` | `tensorflow` | `tensorflow` | `model.savedmodel/` |

`platform` wins when both are set. When neither is set, the backend is taken from which of
`model.onnx`, `model.pt` or `model.savedmodel/` the version directory holds. A `backend:` in
`nereid.yaml` overrides all of this. The backend still has to be compiled into the server; if it is
not, loading fails with the usual "rebuild with `--features`" message.

### Versions

A version directory is a subdirectory whose name is a positive integer without a leading zero; any
other entry in the model folder is ignored. `version_policy` chooses among them as in Triton:

- unset, or `latest { num_versions: N }`: the highest-numbered versions;
- `all { }`: every version;
- `specific { versions: [ ... ] }`: exactly those, and it is an error if one has no directory.

Every version the policy selects is loaded and served under its own number; a `versions` list on
the model in `nereid.yaml` overrides the policy. All versions share the one `config.pbtxt`, so they
share a contract. See [Model versions](model-versions.md) for how a request selects one.

### Choosing between several configs

Triton's `--model-config-name` is `server.model_config_name` in `nereid.yaml`. With
`model_config_name: "gpu"`, a model that has `configs/gpu.pbtxt` uses it; a model that does not
keeps using its `config.pbtxt`.

### What is not supported

Loading fails, naming the model and the reason, rather than serving a model differently from how
Triton would:

- `tensorflow_graphdef` models (the TensorFlow backend loads SavedModels only), `ensemble` models,
  Triton Python models (`backend: "python"` with a `TritonPythonModel`), and any other platform;
- `TYPE_STRING` tensors;
- `sequence_batching`, and tensors that set `reshape`, `optional: true` or `is_shape_tensor: true`.

Fields that only tune Triton's own runtime are ignored: `instance_group`, `dynamic_batching`,
`optimization`, `model_warmup`, `parameters`, `response_cache`, `label_filename` and the like.
In particular `instance_group` does not choose the device or the concurrency; `device` and
`queue_capacity` in `nereid.yaml` do. A model with no `config.pbtxt` at all is not auto-completed
from the model file.

A `nereid.yaml` is still required. Starting the server from a bare Triton repository with default
options is not implemented.
