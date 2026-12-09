# Dynamic batching

With many clients or a high request rate, running each request as its own model execution leaves
throughput on the table — above all on a GPU, where copying to the device and executing the model
cost nearly the same for one row as for a hundred. **Dynamic batching** combines requests that
arrive close together into one larger batch, executes the model once, and hands each client back
its own rows.

It is **off by default** and enabled per model or for every model at once.

## Enabling

```yaml
server:
  bind_addr: "[::]:50051"
  ml_backends_path: "ml-backends"
  model_defaults:
    dynamic_batching:
      enabled: true            # batch every model that can be batched…
      max_queue_delay_ms: 20

models:
  - name: "resnet"
    queue_capacity: 256        # see "Queue capacity" below
  - name: "tagger"
    queue_capacity: 64
    dynamic_batching:
      max_batch_size: 32       # …this one in smaller batches…
  - name: "legacy"
    dynamic_batching:
      enabled: false           # …and not this one
```

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Whether the model's requests are batched. |
| `max_queue_delay_ms` | `50` | The longest a request waits for others to share a batch with. `0` batches only what is already queued. |
| `max_batch_size` | `200` | The combined batch size — the sum of the requests' batch dimensions, not the number of requests — at which a batch is dispatched without waiting any longer. Must be greater than 0. |

The settings can be written in two places, and each of the three keys resolves on its own: the
model's own `dynamic_batching` entry wins, then `server.model_defaults.dynamic_batching`, then the
default in the table. So in the example `tagger` is enabled with a 20 ms delay (both from the
server defaults) and batches of at most 32 (its own).

`max_batch_size` here is not the `max_batch_size` in the model's
[contract](model-contract.md), which is the largest batch the model accepts in one call. The
contract's value caps this one: a batch is never larger than the model declares it can take.

## Which requests are batched

- **Models with a batch dimension and an input.** Requests are combined along the batch dimension,
  so the model's contract must declare one (`max_batch_size` greater than 0) and at least one input
  tensor. Enabling batching for any other model has no effect: its requests run one by one.
- **KServe v2 `ModelInfer` and `ModelStreamInfer`.** The native `Checkpoint` RPC is not batched.
- **Requests with matching shapes.** Requests share a batch only if their tensors agree in every
  dimension but the batch dimension. That is always the case unless the contract has variable
  (`-1`) dimensions; then a request of a different shape starts a new batch.

## How a batch is formed

Each batching model has a queue. A batch starts with the request at its head and takes the ones
behind it, in order, until the first of these:

1. **The batch is full** — it has reached `max_batch_size` (or the contract's limit, if smaller).
2. **The delay has run out** — the oldest request in the batch has waited `max_queue_delay_ms`.
3. **The next request cannot join** — it would push the batch over the limit, or its shape differs.
   It becomes the head of the next batch.

Then the inputs are concatenated, the backend runs once, and the outputs are split back so that a
request that sent *n* rows gets *n* rows.

Two consequences:

- A request that is on its own already as large as the limit is dispatched immediately, alone.
- Requests are never reordered. A batch is a contiguous run of the queue, and a model's batches
  execute **one at a time**, in arrival order.

While a batch is executing, new requests accumulate behind it, and the next batch takes all of
them that fit as soon as the model is free. Under sustained load, batches therefore fill from the
backlog and nobody waits out the delay; the delay only matters when the model is idle.

## Queue capacity

`queue_capacity` still bounds a model's admitted requests — those queued for a batch plus those
executing — and a request beyond it is still rejected with `ResourceExhausted`
([backpressure](architecture.md#backpressure)). It therefore also bounds how many requests a batch
can hold. With the default `queue_capacity` of `1` nothing is ever batched; set it at least as
high as the number of requests you want to be able to combine.

## Trade-offs

- **Latency.** On an idle model a lone request waits up to `max_queue_delay_ms` before running.
  Lower the delay, or leave batching off, for models where single-request latency matters more
  than throughput.
- **Concurrency.** Without batching, up to `queue_capacity` requests of a model execute at the
  same time. With it, one batch executes at a time. That is the right shape for a GPU model; for a
  CPU model that was relying on parallel executions, measure before enabling.
- **Shared fate.** If the model fails on a batch, every request in the batch fails with that error.
- **Numerical results.** A row computed as part of a larger batch can differ from the same row
  computed alone in the last bits of a float, because the framework may vectorize the two
  differently.

## Model requirements

Every output must keep the batch dimension: for a batch of *N* inferences, its first dimension
must be *N*, row *i* belonging to inference *i*. A model whose output has no such dimension (a
scalar summary, say) cannot be batched; a batch of several requests to it fails with an `Internal`
error saying so. A request that happens to run alone is not affected.

## Changing it at runtime

Batching is fixed when a model is loaded. To change it without restarting the server, unload the
model and [load it again](runtime-model-loading.md) with the settings as load parameters:
`dynamic_batching` (boolean), `max_queue_delay_ms` and `max_batch_size` (integers).

```sh
curl -X POST http://127.0.0.1:8002/v2/repository/models/resnet/unload
curl -X POST http://127.0.0.1:8002/v2/repository/models/resnet/load \
  -d '{"parameters":{"dynamic_batching":true,"max_queue_delay_ms":10,"queue_capacity":256}}'
```

Parameters that are left out fall back to the model's entry in `nereid.yaml`, then the server
defaults. Like the other load parameters, they last until the model is unloaded.

## Metrics

A batch is one model execution: `nv_inference_exec_count` rises by one per batch while
`nv_inference_request_success` and `nv_inference_count` rise per request and per inference, so
[`count / exec_count`](metrics.md#useful-queries) is the average executed batch size and shows
directly whether batching is taking effect.

`nv_inference_queue_duration_us` includes the time a request spent waiting for its batch to form.
Each request in a batch is charged the whole batch's compute phases; concatenating the inputs
counts as `compute_input` and splitting the outputs as `compute_output`.

## Building without it

Dynamic batching is a Cargo feature, `dynamic-batching`, on by default. `./build.sh
--no-dynamic-batching` builds a server without it, for testing and profiling the unbatched path:
the `dynamic_batching` settings are still accepted, and ignored — the server says so at startup
for each model that has it enabled. See [Building](building.md#building-without-dynamic-batching).
