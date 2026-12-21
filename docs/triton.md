# KServe v2 compatibility

nereid exposes `inference.GRPCInferenceService`, the
[KServe v2 inference protocol](https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol)
over gRPC, on the same bind address as its native service. KServe v2 is an open standard rather
than any one server's protocol, so anything that speaks it can drive nereid without code changes —
a stock NVIDIA `tritonclient` among them, since Triton implements the same protocol.

## Wire parity, not authoring parity

The package, service name, RPC names, and message field numbers in `proto/grpc_service.proto` are
vendored **verbatim** from the KServe v2 spec (via
[Triton's copy](https://github.com/triton-inference-server/common/blob/main/protobuf/grpc_service.proto)
of it), so the wire format is byte-compatible. That's parity on the wire and nothing more: models
are still written against nereid's own contracts (a `.pt` file, a `main.py`, a SavedModel, …), not
against any other server's model-repository layout.

## Implemented RPCs

`ServerLive`, `ServerReady`, `ModelReady`, `ServerMetadata`, `ModelMetadata`, unary `ModelInfer`,
streaming `ModelStreamInfer`, `RepositoryIndex`, `RepositoryModelLoad`, and `RepositoryModelUnload`.
Load and unload require `server.enable_runtime_model_control: true` at startup. Discovery remains available by default.
For the HTTP and gRPC commands, parameters, and retry semantics, see [Runtime model loading](runtime-model-loading.md).

- **Datatypes** are the KServe fixed-width kinds: `FP16/32/64`, `INT8/16/32/64`, `UINT8`, `BOOL`,
  `BF16`, plus `UINT16/32/64` on the native (ONNX/TensorFlow) path.
- **Inputs** may be sent as `raw_input_contents` (raw little-endian bytes, preferred) or, for FP32,
  the typed `contents`.
- nereid serves a single implicit model version, `"1"`.
- **`RepositoryIndex`** — the model-discovery call a client makes on connect (CMSSW's SONIC
  `TritonService`, for one, uses it to learn which models a server offers). nereid answers with
  loaded models first, in load order, each at version `"1"` and state `READY`. By default,
  unloaded model directories follow in alphabetical order with only their name populated.
  The scan skips unreadable entries and broken symlinks with a warning. If the repository
  root cannot be opened, the unfiltered request returns `INTERNAL`.
  Setting `ready: true` skips the directory scan and returns only the loaded entries. nereid serves exactly one model repository,
  named after `server.ml_backends_path` as written in `nereid.yaml`; a request may leave
  `repository_name` empty or name that repository, and any other name is rejected with
  `NOT_FOUND`.

Every inference request is also accounted in Triton's Prometheus metrics — see
[Metrics](metrics.md).

## HTTP health endpoints

Kubernetes probes speak HTTP, not gRPC, so the KServe v2 health endpoints are served on
`server.http_addr` (the same address as `/metrics`; see [Metrics](metrics.md#enabling)):

| Endpoint | Answer |
|---|---|
| `GET /v2/health/live` | `200` with at least one active model, otherwise `503`. gRPC `ServerReady` reports the same condition. |
| `GET /v2/health/ready` | `200` once the server is up. nereid loads every configured model before it listens and fails startup otherwise, so a running server is a ready one — the same answer gRPC `ServerReady` gives. |
| `GET /v2/models/{name}/ready` | `200` for an active model, else `400` (Triton's code). |
| `GET /v2/models/{name}/versions/{version}/ready` | As above, for the single version `1`. |

All answer with an empty body. A probe block for a Deployment:

```yaml
livenessProbe:
  httpGet: { path: /v2/health/live, port: 8002 }
readinessProbe:
  httpGet: { path: /v2/health/ready, port: 8002 }
```

The rest of the HTTP/REST `/v2` surface — inference and metadata — is not implemented.

> **Not implemented (deferred):** Torch `UINT16/32/64` and `BYTES`; the HTTP/REST `/v2` mirror;
> and the model config and statistics RPCs.

## Verifying compatibility

It would be easy to convince ourselves of compatibility by having nereid's own client talk to
nereid's own server, but that only proves the two agree with each other. So the check uses a stock
`tritonclient`, built from Triton's proto stubs rather than our vendored copy, which makes it a
real cross-implementation test. The committed checker `scripts/triton_compat_check.py` runs it
across the example models:

```bash
pip install -r scripts/requirements.txt
# with a nereid.yaml exposing pymul, pyaddint, rustint, multi and model3, and the server running:
python scripts/triton_compat_check.py --url 127.0.0.1:50051 \
    --model pymul:mul --model pyaddint:addint --model rustint:addint64 --model model3 \
    --multi multi --stream pymul
# -> ... rustint: output == input+1 (int64) ✓ ... multi (sum, prod) == (a+b, a*b) ✓ ... TRITON_COMPAT_OK
```

## Poking it with `grpcurl`

The native `Nereid` service is easy to hit directly:

```bash
# Health check
grpcurl -plaintext -import-path ./proto -proto inference.proto -d '{}' \
    '[::1]:50051' inference.Nereid/HealthCheck

# List configured models
grpcurl -plaintext -import-path ./proto -proto inference.proto -d '{}' \
    '[::1]:50051' inference.Nereid/ViewModels
```
