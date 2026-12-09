# Model versions

A model can be served in several versions at once. A request picks one with the KServe
`model_version` field, or leaves it empty to get the newest.

## Where versions live

A version is a numbered subdirectory of the model's folder. The number is a positive integer
without a leading zero (`2`, `10`; not `02`).

**nereid layout.** Each version directory is a complete model folder in its own right: the model
files and their own `model_inference.textproto`, so versions may differ in their contract. The
model at the folder root, which is how every unversioned model is laid out, is version `1`.

```
<ml_backends_path>/
  mlp/
    model_inference.textproto   # version 1 (the unversioned model)
    mlp.pt
    2/
      model_inference.textproto
      mlp.pt
    3/
      model_inference.textproto
      mlp.pt
```

A numbered directory counts as a version only if it holds a model (it matches a backend's folder
shape), so a model that happens to keep data in a directory named `2` is unaffected. A folder may
hold a model at its root or a `1/` directory, but not both: they would claim the same version, and
loading fails.

**Triton layout.** The version directories of the Triton repository layout, all sharing the
model's `config.pbtxt`. See [Model repository layouts](model-repository.md).

## Which versions are loaded

| `versions` in `nereid.yaml` | nereid layout | Triton layout |
|---|---|---|
| omitted | the highest-numbered version only | what `version_policy` selects (default: the highest only) |
| `versions: [1, 3]` | exactly versions 1 and 3 | exactly versions 1 and 3; `version_policy` is ignored |

```yaml
models:
  - name: "mlp"
    device: "cpu"
    queue_capacity: 16
    versions: [2, 3]     # omit to serve only the highest version
```

The list must name at least one version and no version twice. A listed version that is not in the
repository, or that fails to load, fails the whole model (and so startup); nereid does not come up
serving a subset. An existing model with no version directories and no `versions` key behaves
exactly as before: it is version `1`.

`queue_capacity` bounds the model, not each version. All versions draw on one pool of permits, so
a model with `queue_capacity: 16` runs at most 16 requests at a time however they are spread
across its versions. `device` and `backend` likewise apply to every version.

## Selecting a version in a request

| Request | Runs |
|---|---|
| `model_version: ""` | the highest-numbered **loaded** version |
| `model_version: "2"` | exactly version 2 |
| a version that is not loaded | nothing: `NOT_FOUND`, naming the version and listing the loaded ones |

The version is resolved before anything else, so the request is validated against that version's
contract and the response's `model_version` names the version that ran. This holds for unary
`ModelInfer` and for each request on a `ModelStreamInfer` stream (where a failure is reported in
that response's `error_message` and the stream continues).

The rest of the KServe surface follows:

- **`ModelMetadata`** describes the selected version (empty: the highest loaded) and lists every
  loaded version in `versions`. A version that is not loaded is `NOT_FOUND`.
- **`ModelReady`** and `GET /v2/models/{name}/versions/{version}/ready` answer for the named
  version; a version that is not loaded is not ready.
- **`RepositoryIndex`** has one row per loaded version.
- **Metrics** carry the version in Triton's `version` label, one set of series per loaded version.
- The native **`Checkpoint`** RPC has no version field and always uses the highest loaded version.

A selector must be the version's canonical spelling: `"02"` does not select version 2.

## Loading and unloading at runtime

[Runtime load and unload](runtime-model-loading.md) act on the model as a whole. A load reads the
model's `versions` from `nereid.yaml` and loads every selected version; an unload removes all of
them. To change which versions are served, edit `versions`, then unload and load the model.
