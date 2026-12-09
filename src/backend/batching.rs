//! Dynamic batching: requests for one model that arrive close together are
//! combined along the batch dimension, executed as a single backend call, and
//! the outputs split back into one response per request.
//!
//! Each batching model has a queue, drained by one task on the async runtime.
//! The task forms a batch from the head of the queue and dispatches it — on a
//! blocking worker, like every backend call — when the first of these happens:
//!
//! - the batch has reached the model's batch-size limit;
//! - the oldest request in it has waited the maximum queue delay;
//! - the next request in the queue cannot join it (it would overflow the
//!   limit, or its tensors have a different shape or type).
//!
//! Requests are never reordered: a batch is a contiguous run of the queue, and
//! batches execute one at a time, in order. A request already as large as the
//! limit is therefore dispatched on its own, without waiting.
//!
//! While a batch executes, later requests accumulate in the queue, so under
//! load batches fill from the backlog instead of from waiting.

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use tokio::sync::{OwnedSemaphorePermit, mpsc, oneshot};
use tonic::Status;

use super::{Backend, ComputeClock, Contract, Tensor};
use crate::config::BatchingConfig;
use crate::metrics::{ComputeTimes, PendingSlot};

/// What a request learns about the execution it was part of.
pub(super) struct Outcome {
    /// From joining the queue to its batch starting to execute.
    pub queued: Duration,
    /// The compute phases of the whole batch, including merging the requests'
    /// inputs (`input`) and splitting the outputs (`output`).
    pub compute: ComputeTimes,
    /// Whether this request is the one that counts the execution, so a batch
    /// of several requests is one model execution in the metrics.
    pub counts_execution: bool,
    pub result: Result<Vec<Tensor>, Status>,
}

/// One queued request.
struct Queued {
    inputs: Vec<Tensor>,
    /// The request's own batch size (its leading dimension).
    size: u64,
    enqueued: Instant,
    /// The request's claim on the pending gauge, released when its batch
    /// starts executing.
    pending: Option<PendingSlot>,
    /// Held until the request is answered, so `queue_capacity` bounds queued
    /// and executing requests together.
    _permit: OwnedSemaphorePermit,
    respond: oneshot::Sender<Outcome>,
}

#[derive(Clone, Copy)]
struct Limits {
    max_batch: u64,
    max_delay: Duration,
}

/// A model's batching queue. The task that drains it starts with the first
/// request and ends when the `Batcher` is dropped (the model was unloaded and
/// its last request finished), after dispatching whatever is still queued.
pub(super) struct Batcher {
    backend: Arc<dyn Backend>,
    limits: Limits,
    queue: OnceLock<mpsc::UnboundedSender<Queued>>,
}

impl Batcher {
    /// The batcher for a model, or `None` when its requests cannot or should
    /// not be batched: batching is off, or the contract declares no batch
    /// dimension (or no input) to combine requests along.
    pub(super) fn for_model(
        backend: &Arc<dyn Backend>,
        contract: &Contract,
        config: &BatchingConfig,
    ) -> Option<Self> {
        if !config.enabled || !contract.has_batch_dim() || !contract.has_input() {
            return None;
        }
        // The contract's `max_batch_size` is what the model accepts in one
        // call, so a batch may never exceed it.
        let model_limit = u64::try_from(contract.max_batch_size).unwrap_or(1);
        let configured = u64::try_from(config.max_batch_size).unwrap_or(u64::MAX);
        Some(Self {
            backend: backend.clone(),
            limits: Limits {
                max_batch: configured.min(model_limit).max(1),
                max_delay: Duration::from_millis(config.max_queue_delay_ms),
            },
            queue: OnceLock::new(),
        })
    }

    /// Queue a request; the receiver resolves when its batch has executed. A
    /// receiver that errors means the batch's worker died (the backend
    /// panicked).
    pub(super) fn submit(
        &self,
        inputs: Vec<Tensor>,
        size: u64,
        pending: Option<PendingSlot>,
        permit: OwnedSemaphorePermit,
    ) -> oneshot::Receiver<Outcome> {
        let (respond, outcome) = oneshot::channel();
        let queue = self.queue.get_or_init(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(run(rx, self.backend.clone(), self.limits));
            tx
        });
        // The task only ends once every sender is gone, so this cannot fail
        // while `self` is alive; if it somehow did, dropping `respond` reports
        // it to the caller.
        let _ = queue.send(Queued {
            inputs,
            size,
            enqueued: Instant::now(),
            pending,
            _permit: permit,
            respond,
        });
        outcome
    }
}

/// Whether two requests can share a batch: the same tensors, each with the
/// same type and the same shape apart from the batch dimension. (They differ
/// only when the contract has variable dimensions.)
fn compatible(a: &[Tensor], b: &[Tensor]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.dtype == b.dtype && a.shape.get(1..) == b.shape.get(1..))
}

/// The queue task: form batches from the head of the queue and execute them
/// one at a time.
async fn run(
    mut queue: mpsc::UnboundedReceiver<Queued>,
    backend: Arc<dyn Backend>,
    limits: Limits,
) {
    // A request that could not join the batch before it starts the next one.
    let mut held: Option<Queued> = None;
    loop {
        let first = match held.take() {
            Some(request) => request,
            None => match queue.recv().await {
                Some(request) => request,
                None => return,
            },
        };
        let deadline = tokio::time::Instant::from_std(first.enqueued + limits.max_delay);
        let mut total = first.size;
        let mut batch = vec![first];
        while total < limits.max_batch {
            // Already-queued requests are taken even past the deadline: the
            // timeout only ends the wait for requests that have not arrived.
            match tokio::time::timeout_at(deadline, queue.recv()).await {
                Ok(Some(request)) => {
                    if total + request.size <= limits.max_batch
                        && compatible(&batch[0].inputs, &request.inputs)
                    {
                        total += request.size;
                        batch.push(request);
                    } else {
                        held = Some(request);
                        break;
                    }
                }
                // The delay ran out, or the model is gone: go with what's here.
                Ok(None) | Err(_) => break,
            }
        }
        let backend = backend.clone();
        // A panicking backend drops the batch, which its requests observe as
        // closed channels; there is nothing more to do with the join error.
        let _ = tokio::task::spawn_blocking(move || execute(backend.as_ref(), batch)).await;
    }
}

/// Execute one batch on the current (blocking) thread and answer its requests.
fn execute(backend: &dyn Backend, mut batch: Vec<Queued>) {
    // A request whose caller has gone (the client disconnected) is dropped
    // here rather than computed.
    batch.retain(|request| !request.respond.is_closed());
    if batch.is_empty() {
        return;
    }
    let started = Instant::now();
    // Execution begins: none of these requests is awaiting one any more.
    for request in &mut batch {
        drop(request.pending.take());
    }
    let sizes: Vec<u64> = batch.iter().map(|request| request.size).collect();
    let queued: Vec<Duration> = batch
        .iter()
        .map(|request| started.duration_since(request.enqueued))
        .collect();
    let (inputs, respond): (Vec<Vec<Tensor>>, Vec<oneshot::Sender<Outcome>>) = batch
        .into_iter()
        .map(|request| (request.inputs, request.respond))
        .unzip();

    let merged = merge(inputs);
    let merging = started.elapsed();
    let mut clock = ComputeClock::start();
    let result = backend.infer(merged, &mut clock);
    let mut compute = clock.finish();
    compute.input += merging;

    let splitting = Instant::now();
    let results = match result {
        Ok(outputs) => match split(outputs, &sizes) {
            Ok(per_request) => per_request.into_iter().map(Ok).collect(),
            Err(status) => vec![Err(status); sizes.len()],
        },
        Err(status) => vec![Err(status); sizes.len()],
    };
    compute.output += splitting.elapsed();

    for (index, ((respond, result), queued)) in
        respond.into_iter().zip(results).zip(queued).enumerate()
    {
        let _ = respond.send(Outcome {
            queued,
            compute,
            counts_execution: index == 0,
            result,
        });
    }
}

/// Concatenate the requests' inputs along the batch dimension, tensor by
/// tensor. The requests are [`compatible`], and tensor data is row-major, so
/// this is a concatenation of the byte buffers.
fn merge(mut requests: Vec<Vec<Tensor>>) -> Vec<Tensor> {
    if requests.len() == 1 {
        return requests.pop().expect("one request");
    }
    let mut merged = requests.remove(0);
    for (index, tensor) in merged.iter_mut().enumerate() {
        let extra: usize = requests.iter().map(|r| r[index].data.len()).sum();
        tensor.data.reserve_exact(extra);
        for request in &mut requests {
            let part = &mut request[index];
            tensor.shape[0] += part.shape[0];
            tensor.data.append(&mut part.data);
        }
    }
    merged
}

/// Split a batch's outputs back into one set per request, in order: request
/// `i` gets `sizes[i]` rows of every output. An output that does not have one
/// row per batched inference cannot be attributed to requests, which fails
/// the whole batch.
fn split(outputs: Vec<Tensor>, sizes: &[u64]) -> Result<Vec<Vec<Tensor>>, Status> {
    if sizes.len() == 1 {
        return Ok(vec![outputs]);
    }
    let total: u64 = sizes.iter().sum();
    let rows = usize::try_from(total).unwrap_or(usize::MAX);
    let mut per_request: Vec<Vec<Tensor>> = sizes
        .iter()
        .map(|_| Vec::with_capacity(outputs.len()))
        .collect();
    for output in outputs {
        let leading = output.shape.first().copied();
        if leading != i64::try_from(total).ok() || output.data.len() % rows != 0 {
            return Err(Status::internal(format!(
                "output '{}' has shape {:?}, but a batch of {} requests totalling {total} \
                 inferences needs {total} as its first dimension to be split between them; \
                 the model cannot be dynamically batched",
                output.name,
                output.shape,
                sizes.len()
            )));
        }
        let row_bytes = output.data.len() / rows;
        let mut offset = 0;
        for (request, size) in per_request.iter_mut().zip(sizes) {
            let size = usize::try_from(*size).unwrap_or(usize::MAX);
            let bytes = size * row_bytes;
            let mut shape = output.shape.clone();
            shape[0] = size as i64;
            request.push(Tensor {
                name: output.name.clone(),
                shape,
                dtype: output.dtype.clone(),
                data: output.data[offset..offset + bytes].to_vec(),
            });
            offset += bytes;
        }
    }
    Ok(per_request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::TensorSpec;
    use std::sync::Mutex;
    use tokio::sync::Semaphore;

    /// Adds one to every FP32 element, row for row, and records the batch size
    /// of each call it receives.
    #[derive(Default)]
    struct AddOne {
        calls: Mutex<Vec<i64>>,
        /// How long each call takes.
        latency: Duration,
        /// Return a fixed, batch-less output instead.
        unsplittable: bool,
        fail: bool,
    }

    impl Backend for AddOne {
        fn platform(&self) -> &'static str {
            "test"
        }

        fn infer(
            &self,
            mut inputs: Vec<Tensor>,
            _clock: &mut ComputeClock,
        ) -> Result<Vec<Tensor>, Status> {
            self.calls.lock().unwrap().push(inputs[0].shape[0]);
            std::thread::sleep(self.latency);
            if self.fail {
                return Err(Status::internal("model blew up"));
            }
            let mut output = inputs.remove(0);
            output.name = "output".into();
            if self.unsplittable {
                output.shape = vec![1];
                output.data = 0f32.to_le_bytes().to_vec();
                return Ok(vec![output]);
            }
            output.data = output
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|v| (f32::from_le_bytes(*v) + 1.0).to_le_bytes())
                .collect();
            Ok(vec![output])
        }
    }

    fn contract(max_batch_size: i64, dims: Vec<i64>) -> Contract {
        let spec = |name: &str| TensorSpec {
            name: name.into(),
            dtype: "FP32".into(),
            dims: dims.clone(),
        };
        Contract {
            inputs: vec![spec("input")],
            outputs: vec![spec("output")],
            max_batch_size,
            strict_output_dtype: false,
        }
    }

    fn batcher(backend: &Arc<AddOne>, max_batch_size: usize, max_queue_delay_ms: u64) -> Batcher {
        let backend: Arc<dyn Backend> = backend.clone();
        let config = BatchingConfig {
            enabled: true,
            max_queue_delay_ms,
            max_batch_size,
        };
        Batcher::for_model(&backend, &contract(1000, vec![-1]), &config)
            .expect("an enabled, batchable model")
    }

    /// A request of `rows` rows of `width` elements, every element `value`.
    fn request(rows: i64, width: i64, value: f32) -> Vec<Tensor> {
        vec![Tensor {
            name: "input".into(),
            shape: vec![rows, width],
            dtype: "float32".into(),
            data: std::iter::repeat_n(value, (rows * width) as usize)
                .flat_map(f32::to_le_bytes)
                .collect(),
        }]
    }

    fn submit(batcher: &Batcher, inputs: Vec<Tensor>) -> oneshot::Receiver<Outcome> {
        let size = inputs[0].shape[0] as u64;
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        batcher.submit(inputs, size, None, permit)
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        tensor
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect()
    }

    #[test]
    fn only_enabled_models_with_a_batched_input_get_a_batcher() {
        let backend: Arc<dyn Backend> = Arc::new(AddOne::default());
        let on = BatchingConfig {
            enabled: true,
            ..Default::default()
        };
        let make = |contract: &Contract, config: &BatchingConfig| {
            Batcher::for_model(&backend, contract, config)
        };
        assert!(make(&contract(8, vec![4]), &BatchingConfig::default()).is_none());
        assert!(make(&contract(0, vec![4]), &on).is_none(), "no batch dim");
        let mut output_only = contract(8, vec![4]);
        output_only.inputs.clear();
        assert!(make(&output_only, &on).is_none(), "no input to batch");

        // The model's own max_batch_size caps the configured one.
        let capped = make(&contract(8, vec![4]), &on).expect("batchable");
        assert_eq!(capped.limits.max_batch, 8);
        assert_eq!(capped.limits.max_delay, Duration::from_millis(50));
    }

    /// Requests arriving within the delay run as one execution; each gets its
    /// own rows back, and only the first counts the execution.
    #[tokio::test]
    async fn queued_requests_execute_as_one_batch() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 100, 200);
        let pending = [
            submit(&batcher, request(1, 2, 10.0)),
            submit(&batcher, request(2, 2, 20.0)),
            submit(&batcher, request(1, 2, 30.0)),
        ];
        let mut outcomes = Vec::new();
        for outcome in pending {
            outcomes.push(outcome.await.expect("the batch ran"));
        }

        assert_eq!(
            *backend.calls.lock().unwrap(),
            vec![4],
            "one call of 4 rows"
        );
        let outputs: Vec<&Tensor> = outcomes
            .iter()
            .map(|outcome| &outcome.result.as_ref().expect("success")[0])
            .collect();
        assert_eq!(outputs[0].shape, vec![1, 2]);
        assert_eq!(values(outputs[0]), vec![11.0; 2]);
        assert_eq!(outputs[1].shape, vec![2, 2]);
        assert_eq!(values(outputs[1]), vec![21.0; 4]);
        assert_eq!(outputs[2].shape, vec![1, 2]);
        assert_eq!(values(outputs[2]), vec![31.0; 2]);
        let counted: Vec<bool> = outcomes.iter().map(|o| o.counts_execution).collect();
        assert_eq!(counted, vec![true, false, false]);
        assert!(
            outcomes[0].queued >= Duration::from_millis(150),
            "the batch waited out the delay for more requests: {:?}",
            outcomes[0].queued
        );
    }

    /// Reaching the batch-size limit dispatches at once, long before the delay.
    #[tokio::test]
    async fn a_full_batch_does_not_wait_for_the_delay() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 4, 60_000);
        let started = Instant::now();
        let (a, b) = (
            submit(&batcher, request(3, 1, 0.0)),
            submit(&batcher, request(1, 1, 0.0)),
        );
        a.await.unwrap().result.unwrap();
        b.await.unwrap().result.unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(*backend.calls.lock().unwrap(), vec![4]);
    }

    /// A request as large as the limit runs alone and immediately; one that
    /// would overflow the batch ahead of it starts the next batch instead.
    /// Order is preserved throughout.
    #[tokio::test]
    async fn requests_that_do_not_fit_are_not_merged_or_reordered() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 4, 100);
        let pending = [
            submit(&batcher, request(4, 1, 1.0)),
            submit(&batcher, request(3, 1, 2.0)),
            submit(&batcher, request(2, 1, 3.0)),
            submit(&batcher, request(2, 1, 4.0)),
        ];
        for (outcome, expected) in pending.into_iter().zip([2.0, 3.0, 4.0, 5.0]) {
            let outputs = outcome.await.unwrap().result.unwrap();
            assert!(values(&outputs[0]).iter().all(|v| *v == expected));
        }
        assert_eq!(*backend.calls.lock().unwrap(), vec![4, 3, 4]);
    }

    /// Requests whose non-batch dimensions differ cannot be concatenated.
    #[tokio::test]
    async fn differently_shaped_requests_are_not_merged() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 100, 50);
        let pending = [
            submit(&batcher, request(1, 2, 0.0)),
            submit(&batcher, request(1, 2, 0.0)),
            submit(&batcher, request(1, 3, 0.0)),
        ];
        let mut shapes = Vec::new();
        for outcome in pending {
            shapes.push(outcome.await.unwrap().result.unwrap()[0].shape.clone());
        }
        assert_eq!(shapes, vec![vec![1, 2], vec![1, 2], vec![1, 3]]);
        assert_eq!(*backend.calls.lock().unwrap(), vec![2, 1]);
    }

    /// While one batch executes, later requests pile up and form the next
    /// batch from the backlog — without each waiting out the delay.
    #[tokio::test]
    async fn the_backlog_behind_a_running_batch_forms_the_next_one() {
        let backend = Arc::new(AddOne {
            latency: Duration::from_millis(150),
            ..Default::default()
        });
        let batcher = batcher(&backend, 100, 20);
        let first = submit(&batcher, request(1, 1, 0.0));
        tokio::time::sleep(Duration::from_millis(60)).await;
        let rest: Vec<_> = (0..3)
            .map(|_| submit(&batcher, request(1, 1, 0.0)))
            .collect();
        first.await.unwrap().result.unwrap();
        for outcome in rest {
            outcome.await.unwrap().result.unwrap();
        }
        assert_eq!(*backend.calls.lock().unwrap(), vec![1, 3]);
    }

    #[tokio::test]
    async fn a_backend_failure_fails_every_request_in_the_batch() {
        let backend = Arc::new(AddOne {
            fail: true,
            ..Default::default()
        });
        let batcher = batcher(&backend, 100, 50);
        let pending = [
            submit(&batcher, request(1, 1, 0.0)),
            submit(&batcher, request(1, 1, 0.0)),
        ];
        for outcome in pending {
            let status = outcome.await.unwrap().result.unwrap_err();
            assert_eq!(status.message(), "model blew up");
        }
        assert_eq!(backend.calls.lock().unwrap().len(), 1);
    }

    /// An output without one row per inference cannot be split, which fails a
    /// multi-request batch — but a request that ran alone is passed through.
    #[tokio::test]
    async fn an_output_without_the_batch_dimension_fails_a_shared_batch() {
        let backend = Arc::new(AddOne {
            unsplittable: true,
            ..Default::default()
        });
        let batcher = batcher(&backend, 100, 50);
        let pending = [
            submit(&batcher, request(1, 1, 0.0)),
            submit(&batcher, request(1, 1, 0.0)),
        ];
        for outcome in pending {
            let status = outcome.await.unwrap().result.unwrap_err();
            assert_eq!(status.code(), tonic::Code::Internal);
            assert!(status.message().contains("cannot be dynamically batched"));
        }
        let alone = submit(&batcher, request(1, 1, 0.0)).await.unwrap();
        assert_eq!(alone.result.unwrap()[0].shape, vec![1]);
    }

    /// A request whose caller went away while it was queued is not computed.
    #[tokio::test]
    async fn a_cancelled_request_is_dropped_from_its_batch() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 100, 100);
        let kept = submit(&batcher, request(2, 1, 0.0));
        drop(submit(&batcher, request(5, 1, 0.0)));
        kept.await.unwrap().result.unwrap();
        assert_eq!(*backend.calls.lock().unwrap(), vec![2]);
    }

    /// Dropping the batcher (the model was unloaded) still answers what was
    /// queued, then ends the queue task.
    #[tokio::test]
    async fn queued_requests_are_answered_after_the_batcher_is_dropped() {
        let backend = Arc::new(AddOne::default());
        let batcher = batcher(&backend, 100, 60_000);
        let queued = submit(&batcher, request(1, 1, 0.0));
        drop(batcher);
        queued.await.expect("answered").result.unwrap();
    }
}
