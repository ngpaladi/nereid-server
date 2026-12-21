# Load and unload a model at runtime

Set `server.enable_runtime_model_control: true` in `nereid.yaml` and restart the server. The default is `false`. Startup loading, discovery and inference work with either setting. Anyone who can reach an enabled listener can load or unload models, so restrict access to trusted clients.

Stage the complete model directory under `server.ml_backends_path`. Use its directory name in requests. The Triton gRPC listener on `server.bind_addr` and the optional plain HTTP listener on `server.http_addr` both accept load and unload operations.

## Try it with pymul

From the checkout root, use a Python-enabled server with the following example `nereid.yaml`. It starts one model and leaves the bundled `ml-backends/pymul` fixture available to load.

```yaml
server:
  bind_addr: "127.0.0.1:50051"
  http_addr: "127.0.0.1:8002"
  enable_runtime_model_control: true
  ml_backends_path: "ml-backends"
models:
  - name: pyaddint
```

Start the server with `cargo run --no-default-features --features python --bin grpc-test`. In another terminal at the checkout root, load the model over HTTP. Success returns HTTP 200 and `{}`.

```sh
curl -i -X POST http://127.0.0.1:8002/v2/repository/models/pymul/load
```

Check the ready index and run inference. The index should include both models. For this input, `pymul` computes `[1, 3, 5, 7]`. grpcurl prints the four little-endian FP32 results as the base64 string `AACAPwAAQEAAAKBAAADgQA==` in `rawOutputContents`.

```sh
grpcurl -plaintext -import-path proto -proto grpc_service.proto -d '{"ready":true}' 127.0.0.1:50051 inference.GRPCInferenceService/RepositoryIndex
grpcurl -plaintext -import-path proto -proto grpc_service.proto -d '{"model_name":"pymul","inputs":[{"name":"input","datatype":"FP32","shape":[1,4],"contents":{"fp32_contents":[0,1,2,3]}}]}' 127.0.0.1:50051 inference.GRPCInferenceService/ModelInfer
```

Unload over gRPC, reload with four inference permits, then unload over HTTP.

```sh
grpcurl -plaintext -import-path proto -proto grpc_service.proto -d '{"model_name":"pymul"}' 127.0.0.1:50051 inference.GRPCInferenceService/RepositoryModelUnload
grpcurl -plaintext -import-path proto -proto grpc_service.proto -d '{"model_name":"pymul","parameters":{"queue_capacity":{"int64_param":"4"}}}' 127.0.0.1:50051 inference.GRPCInferenceService/RepositoryModelLoad
curl -i -X POST http://127.0.0.1:8002/v2/repository/models/pymul/unload
```

Repeat the ready-index call. Only `pyaddint` should remain. An unfiltered index still lists the staged `pymul` directory by name. Native `ViewModels` lists active models. Model readiness and new inference reflect the unload, while requests already admitted can finish.

## Parameters, errors and retries

HTTP load accepts an empty body, `{}`, or a body such as `{"parameters":{"device":"cpu","queue_capacity":4}}`. For gRPC, use `string_param` for device and `int64_param` for capacity. Leave `repository_name` empty or use the configured repository name. Unload accepts no overrides.

| HTTP | gRPC | Operator action |
|---|---|---|
| 200 | OK | The requested state was reached. Repeating unload or repeating load with matching or omitted settings succeeds. |
| 400 | InvalidArgument | Correct the model name, malformed body, unsupported field, or parameter type or value. |
| 403 | PermissionDenied | Runtime model control is disabled. Check the startup configuration. |
| 404 | NotFound | Check the repository selector and confirm the model directory exists under the served root. |
| 409 | FailedPrecondition | For a settings conflict, unload first and then load with the new settings. For preparation errors, fix the configuration, backend or artifacts and retry. |
| 500 | Internal | Inspect server logs and check the ready index before retrying. |

A failed preparation leaves the model inactive. If a client disconnects during preparation, the server can still finish loading it. Check readiness or repeat the operation to establish the desired state.

## Unload the last model

With no active models, HTTP `/v2/health/ready` returns 503 and gRPC `ServerReady` returns false. Liveness stays healthy and the server still accepts load requests. A successful load restores readiness. A failed load leaves the server unready. If your load balancer removes unready instances, keep a direct management route available for recovery.

## Replace or retire a model

Stage each revision in a separate directory inside the repository. Use a model-name symlink and atomically replace that link with one pointing to the new revision. Unload the active name and load it again to read the new artifacts and contract. Keep the old directory until its admitted requests finish, since backends such as Python open files during execution.

Restart eagerly loads the YAML model list with its configured settings. To retire a model across restarts, unload it and remove its YAML entry, keeping at least one startup model configured. Publish YAML changes by atomic file replacement.
