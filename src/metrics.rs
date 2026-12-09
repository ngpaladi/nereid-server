//! Prometheus metrics for inference requests, in Triton's names.
//!
//! nereid exposes the *inference request* subset of NVIDIA Triton's metrics —
//! the `nv_inference_*` counts, cumulative latencies, and the pending-request
//! gauge — rendered in the text exposition format for the `/metrics` endpoint
//! (`crate::http`, on `server.http_addr`), so a Prometheus scrape config,
//! Grafana dashboard, or alert rule written for Triton reads nereid unchanged. Every series carries Triton's `model` and `version`
//! labels; nereid's single implicit version is `"1"`.
//!
//! Deliberately out of scope: Triton's GPU/CPU/memory utilization metrics, the
//! response-cache metrics, and the opt-in latency summaries/histograms.
//!
//! How a request is accounted:
//!
//! - A [`RequestTimer`] is opened once a request has named a configured model
//!   *and an available version* (both the KServe `ModelInfer` and native
//!   `Checkpoint` surfaces open one), and the model's pending gauge goes up.
//!   Every series here is labelled `version="1"`, so a request naming a version
//!   nereid does not serve is attributed nowhere rather than being charged to
//!   the version that never saw it.
//! - The `ModelManager` releases the pending slot
//!   ([`RequestTimer::take_pending`]) the moment the backend starts running the
//!   request, and marks the execution once it is done
//!   ([`RequestTimer::executed`]): `queue` is the wait for a blocking worker,
//!   and the three compute phases are the backend's own split of its run
//!   ([`ComputeTimes`]), plus the batch size.
//! - As in Triton, the phases are `queue → compute_input → compute_infer →
//!   compute_output` and all three compute phases lie *inside the backend*:
//!   building the framework's input tensors, running the model, and extracting
//!   the output tensors. What the frontend does around them — decoding and
//!   validating the request, validating and serializing the response — is in
//!   `request_duration` only, so the phases sum to less than it.
//! - The request ends with [`RequestTimer::succeed`] (counts and durations are
//!   committed, as in Triton, only for successful requests) or
//!   [`RequestTimer::fail`] (one failure counted under a Triton `reason`). A
//!   timer dropped before either — the handler's future was cancelled because
//!   the client went away — counts as `CANCELED`.
//!
//! Requests update atomic counters. Each loaded name retains one series across reloads.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tonic::{Code, Status};

use crate::triton::MODEL_VERSION;

/// The Prometheus text exposition format's content type, for whoever serves
/// [`InferenceMetrics::render`] over HTTP.
pub const TEXT_FORMAT: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Triton's `reason` label on `nv_inference_request_failure`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureReason {
    /// The scheduler refused the request (nereid: the model's queue was full).
    Rejected,
    /// The client cancelled / went away before the response.
    Canceled,
    /// The backend failed while executing the model.
    Backend,
    /// Anything else — chiefly request validation failures.
    Other,
}

impl FailureReason {
    const ALL: [FailureReason; 4] = [
        FailureReason::Rejected,
        FailureReason::Canceled,
        FailureReason::Backend,
        FailureReason::Other,
    ];

    fn label(self) -> &'static str {
        match self {
            FailureReason::Rejected => "REJECTED",
            FailureReason::Canceled => "CANCELED",
            FailureReason::Backend => "BACKEND",
            FailureReason::Other => "OTHER",
        }
    }

    /// Classify a failing gRPC status. Frontends use this for failures whose
    /// origin the `ModelManager` did not already pin down: a full queue is a
    /// scheduler rejection, a cancelled call is the client's doing, and
    /// `Internal`/`FailedPrecondition` are the codes nereid reserves for
    /// model/backend bugs (a wrong-shaped or wrong-typed output, a crashed
    /// worker). Everything else — `InvalidArgument` above all — is a bad
    /// request.
    fn from_status(status: &Status) -> Self {
        match status.code() {
            Code::ResourceExhausted => FailureReason::Rejected,
            Code::Cancelled => FailureReason::Canceled,
            Code::Internal | Code::FailedPrecondition => FailureReason::Backend,
            _ => FailureReason::Other,
        }
    }
}

/// One model's counters. Field names track the metric names minus the
/// `nv_inference_` prefix.
#[derive(Default)]
pub struct ModelMetrics {
    request_success: AtomicU64,
    /// Indexed by `FailureReason::ALL` position.
    request_failure: [AtomicU64; 4],
    count: AtomicU64,
    exec_count: AtomicU64,
    request_duration_us: AtomicU64,
    queue_duration_us: AtomicU64,
    compute_input_duration_us: AtomicU64,
    compute_infer_duration_us: AtomicU64,
    compute_output_duration_us: AtomicU64,
    pending_request_count: AtomicU64,
}

/// The registry: one [`ModelMetrics`] per configured model, in config order.
#[derive(Default)]
pub struct InferenceMetrics {
    models: RwLock<Vec<(String, Arc<ModelMetrics>)>>,
}

impl InferenceMetrics {
    pub fn register(&self, name: &str) -> Arc<ModelMetrics> {
        let mut models = self.models.write().unwrap();
        if let Some((_, metrics)) = models.iter().find(|(key, _)| key == name) {
            return metrics.clone();
        }
        let metrics = Arc::new(ModelMetrics::default());
        models.push((name.to_owned(), metrics.clone()));
        metrics
    }

    #[cfg(test)]
    fn new<const N: usize>(names: [&str; N]) -> Self {
        let registry = Self::default();
        for name in names {
            registry.register(name);
        }
        registry
    }

    #[cfg(test)]
    fn begin(&self, name: &str) -> Option<RequestTimer> {
        self.models
            .read()
            .unwrap()
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, metrics)| metrics.begin())
    }
}

impl ModelMetrics {
    pub fn begin(self: &Arc<Self>) -> RequestTimer {
        let model = self.clone();
        model.pending_request_count.fetch_add(1, Ordering::Relaxed);
        let slot = model.clone();
        RequestTimer {
            model,
            started: Instant::now(),
            queue_us: 0,
            input_us: 0,
            infer_us: 0,
            output_us: 0,
            executions: 0,
            inferences: 0,
            pending: Some(PendingSlot { model: slot }),
            reason: None,
            finished: false,
        }
    }
}

impl InferenceMetrics {
    /// Render every series in the Prometheus text exposition format.
    pub fn render(&self) -> String {
        let models = self.models.read().unwrap().clone();
        let mut out = String::new();
        Self::family(
            &models,
            &mut out,
            "nv_inference_request_success",
            "counter",
            "Number of successful inference requests, all batch sizes",
            |m| m.request_success.load(Ordering::Relaxed),
        );

        // The failure counter carries an extra `reason` label, so it is laid
        // out by hand: every reason for every model, zero or not.
        let _ = writeln!(
            out,
            "# HELP nv_inference_request_failure Number of failed inference requests, all batch sizes"
        );
        let _ = writeln!(out, "# TYPE nv_inference_request_failure counter");
        for (model, metrics) in &models {
            for (i, reason) in FailureReason::ALL.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "nv_inference_request_failure{{model=\"{}\",version=\"{MODEL_VERSION}\",reason=\"{}\"}} {}",
                    escape_label(model),
                    reason.label(),
                    metrics.request_failure[i].load(Ordering::Relaxed)
                );
            }
        }

        Self::family(
            &models,
            &mut out,
            "nv_inference_count",
            "counter",
            "Number of inferences performed (does not include cached requests)",
            |m| m.count.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_exec_count",
            "counter",
            "Number of model executions performed (does not include cached requests)",
            |m| m.exec_count.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_request_duration_us",
            "counter",
            "Cumulative inference request duration in microseconds (includes cached requests)",
            |m| m.request_duration_us.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_queue_duration_us",
            "counter",
            "Cumulative inference queuing duration in microseconds (includes cached requests)",
            |m| m.queue_duration_us.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_compute_input_duration_us",
            "counter",
            "Cumulative compute input duration in microseconds (does not include cached requests)",
            |m| m.compute_input_duration_us.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_compute_infer_duration_us",
            "counter",
            "Cumulative compute inference duration in microseconds (does not include cached requests)",
            |m| m.compute_infer_duration_us.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_compute_output_duration_us",
            "counter",
            "Cumulative inference compute output duration in microseconds (does not include cached requests)",
            |m| m.compute_output_duration_us.load(Ordering::Relaxed),
        );
        Self::family(
            &models,
            &mut out,
            "nv_inference_pending_request_count",
            "gauge",
            "Instantaneous number of pending requests awaiting execution per-model.",
            |m| m.pending_request_count.load(Ordering::Relaxed),
        );
        out
    }

    /// Append one metric family — HELP, TYPE, then a `{model, version}` sample
    /// per model — reading each model's value with `value`.
    fn family(
        models: &[(String, Arc<ModelMetrics>)],
        out: &mut String,
        name: &str,
        kind: &str,
        help: &str,
        value: impl Fn(&ModelMetrics) -> u64,
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {kind}");
        for (model, metrics) in models {
            let _ = writeln!(
                out,
                "{name}{{model=\"{}\",version=\"{MODEL_VERSION}\"}} {}",
                escape_label(model),
                value(metrics)
            );
        }
    }
}

/// Escape a label value per the text exposition format: backslash, double
/// quote, and newline. Model names are folder names, so this rarely fires, but
/// a name containing `"` must not corrupt the scrape.
fn escape_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// A backend's own split of one execution into Triton's three compute phases,
/// each measured inside the backend (see `crate::backend::ComputeClock`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeTimes {
    /// Turning the request's tensors into the framework's inputs.
    pub input: Duration,
    /// Executing the model.
    pub infer: Duration,
    /// Extracting the framework's outputs into response tensors.
    pub output: Duration,
}

/// The in-flight accounting for one inference request. See the module docs
/// for the phase model. Must end with [`Self::succeed`] or [`Self::fail`];
/// dropping it unfinished records a `CANCELED` failure.
pub struct RequestTimer {
    model: Arc<ModelMetrics>,
    started: Instant,
    queue_us: u64,
    input_us: u64,
    infer_us: u64,
    output_us: u64,
    executions: u64,
    inferences: u64,
    /// This request's claim on the model's pending gauge, until it is handed
    /// off to the execution (see [`Self::take_pending`]) or the request ends.
    pending: Option<PendingSlot>,
    /// A failure reason pinned by whoever observed the failure (e.g. the
    /// `ModelManager` on a backend error); overrides status-code classification.
    reason: Option<FailureReason>,
    finished: bool,
}

impl RequestTimer {
    /// The backend ran: `queue` is how long the request waited for a worker,
    /// `compute` the backend's split of its run into the three compute phases,
    /// `batch` the number of inferences in this execution (the request's batch
    /// size, or 1). The pending slot is normally already gone by now
    /// ([`Self::take_pending`]); releasing it here too only backstops a caller
    /// that never took it.
    pub fn executed(&mut self, queue: Duration, compute: ComputeTimes, batch: u64) {
        self.record_execution(queue, compute, batch, 1);
    }

    /// The backend ran this request together with others, as one dynamically
    /// formed batch. Like [`Self::executed`] — `compute` is the whole batch's,
    /// `batch` this request's own size — except that only the request for
    /// which `counts_execution` is set counts the model execution, so
    /// `nv_inference_exec_count` rises by one per batch, not per request.
    #[cfg(feature = "dynamic-batching")]
    pub fn executed_in_batch(
        &mut self,
        queue: Duration,
        compute: ComputeTimes,
        batch: u64,
        counts_execution: bool,
    ) {
        self.record_execution(queue, compute, batch, u64::from(counts_execution));
    }

    fn record_execution(
        &mut self,
        queue: Duration,
        compute: ComputeTimes,
        batch: u64,
        executions: u64,
    ) {
        self.queue_us += micros(queue);
        self.input_us += micros(compute.input);
        self.infer_us += micros(compute.infer);
        self.output_us += micros(compute.output);
        self.executions += executions;
        self.inferences += batch.max(1);
        self.clear_pending();
    }

    /// Hand off this request's claim on the pending gauge, to be dropped the
    /// moment the backend starts running it: Triton's
    /// `nv_inference_pending_request_count` counts requests *awaiting*
    /// execution, so the gauge must fall when execution begins, not when it
    /// ends. The slot is `Send`, so it can travel into the blocking worker and
    /// be released there. Returns `None` if it has already been released.
    #[must_use = "the pending gauge only falls when the slot is dropped"]
    pub fn take_pending(&mut self) -> Option<PendingSlot> {
        self.pending.take()
    }

    /// Pin the failure reason to `BACKEND`: the model itself failed, whatever
    /// status code the error carries.
    pub fn backend_failed(&mut self) {
        self.reason = Some(FailureReason::Backend);
    }

    /// The request completed. Commits the request's counts and durations.
    pub fn succeed(mut self) {
        let request_us = micros(self.started.elapsed());
        let m = &self.model;
        m.request_success.fetch_add(1, Ordering::Relaxed);
        m.count.fetch_add(self.inferences, Ordering::Relaxed);
        m.exec_count.fetch_add(self.executions, Ordering::Relaxed);
        m.request_duration_us
            .fetch_add(request_us, Ordering::Relaxed);
        m.queue_duration_us
            .fetch_add(self.queue_us, Ordering::Relaxed);
        m.compute_input_duration_us
            .fetch_add(self.input_us, Ordering::Relaxed);
        m.compute_infer_duration_us
            .fetch_add(self.infer_us, Ordering::Relaxed);
        m.compute_output_duration_us
            .fetch_add(self.output_us, Ordering::Relaxed);
        self.close();
    }

    /// The request failed with `status`. Counted once under the pinned reason
    /// if there is one, else the reason implied by the status code.
    pub fn fail(mut self, status: &Status) {
        let reason = self
            .reason
            .unwrap_or_else(|| FailureReason::from_status(status));
        self.record_failure(reason);
        self.close();
    }

    fn record_failure(&self, reason: FailureReason) {
        let index = FailureReason::ALL
            .iter()
            .position(|r| *r == reason)
            .expect("every reason is listed in ALL");
        self.model.request_failure[index].fetch_add(1, Ordering::Relaxed);
    }

    fn clear_pending(&mut self) {
        drop(self.pending.take());
    }

    fn close(&mut self) {
        self.clear_pending();
        self.finished = true;
    }
}

/// One request's claim on a model's pending gauge. Dropping it releases the
/// claim, so the gauge falls exactly once however the request ends — dropped in
/// the blocking worker when execution starts, or with the [`RequestTimer`] when
/// the request never got that far.
pub struct PendingSlot {
    model: Arc<ModelMetrics>,
}

impl Drop for PendingSlot {
    fn drop(&mut self) {
        self.model
            .pending_request_count
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for RequestTimer {
    fn drop(&mut self) {
        if !self.finished {
            // The handler's future was dropped mid-request: the client hung up
            // or the call was cancelled before a response could be recorded.
            // That is a cancellation whatever was observed before the drop —
            // a pinned reason is only ever committed by an explicit `fail`.
            self.record_failure(FailureReason::Canceled);
            self.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of the series `name{labels}` in rendered text.
    fn series(text: &str, name: &str, labels: &str) -> Option<u64> {
        let prefix = format!("{name}{{{labels}}} ");
        text.lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .map(|v| v.parse().expect("integer sample"))
    }

    const M3: &str = "model=\"model3\",version=\"1\"";

    #[test]
    fn renders_every_series_at_zero_for_each_model() {
        let metrics = InferenceMetrics::new(["model3", "pymul"]);
        let text = metrics.render();
        for name in [
            "nv_inference_request_success",
            "nv_inference_count",
            "nv_inference_exec_count",
            "nv_inference_request_duration_us",
            "nv_inference_queue_duration_us",
            "nv_inference_compute_input_duration_us",
            "nv_inference_compute_infer_duration_us",
            "nv_inference_compute_output_duration_us",
            "nv_inference_pending_request_count",
        ] {
            assert!(
                text.contains(&format!("# TYPE {name} ")),
                "missing TYPE line for {name}"
            );
            assert_eq!(series(&text, name, M3), Some(0), "{name} for model3");
            assert_eq!(
                series(&text, name, "model=\"pymul\",version=\"1\""),
                Some(0),
                "{name} for pymul"
            );
        }
        assert!(text.contains("# TYPE nv_inference_request_failure counter"));
        for reason in ["REJECTED", "CANCELED", "BACKEND", "OTHER"] {
            assert_eq!(
                series(
                    &text,
                    "nv_inference_request_failure",
                    &format!("{M3},reason=\"{reason}\"")
                ),
                Some(0),
                "failure reason {reason} must be pre-registered"
            );
        }
        assert!(text.contains("# TYPE nv_inference_pending_request_count gauge"));
    }

    #[test]
    fn pending_falls_when_execution_starts_and_only_once() {
        let metrics = InferenceMetrics::new(["model3"]);
        let pending =
            |m: &InferenceMetrics| series(&m.render(), "nv_inference_pending_request_count", M3);
        let mut timer = metrics.begin("model3").expect("registered model");
        assert_eq!(
            pending(&metrics),
            Some(1),
            "pending while awaiting execution"
        );

        // The slot travels to whoever starts the backend; the gauge falls when
        // it lands there, not when the execution finishes.
        let slot = timer.take_pending().expect("the slot is still held");
        assert_eq!(
            pending(&metrics),
            Some(1),
            "still pending until handed over"
        );
        assert!(
            timer.take_pending().is_none(),
            "the slot is taken only once"
        );
        drop(slot);
        assert_eq!(pending(&metrics), Some(0), "execution has begun");

        // Nothing that ends the request may decrement the gauge a second time —
        // it is unsigned, so a double release would wrap to u64::MAX.
        timer.executed(Duration::from_micros(7), ComputeTimes::default(), 1);
        assert_eq!(pending(&metrics), Some(0), "executed must not re-release");
        timer.succeed();
        assert_eq!(pending(&metrics), Some(0), "succeed must not re-release");
    }

    #[test]
    fn a_request_that_ends_after_execution_started_releases_pending_once() {
        let metrics = InferenceMetrics::new(["model3"]);
        let pending =
            |m: &InferenceMetrics| series(&m.render(), "nv_inference_pending_request_count", M3);

        let mut timer = metrics.begin("model3").expect("registered model");
        drop(timer.take_pending());
        timer.fail(&Status::internal("backend blew up"));
        assert_eq!(pending(&metrics), Some(0), "fail after the handoff");

        // The client hung up mid-execution: the timer is dropped unfinished
        // with its slot already gone.
        let mut timer = metrics.begin("model3").expect("registered model");
        drop(timer.take_pending());
        drop(timer);
        assert_eq!(pending(&metrics), Some(0), "drop after the handoff");
        assert_eq!(
            series(
                &metrics.render(),
                "nv_inference_request_failure",
                &format!("{M3},reason=\"CANCELED\"")
            ),
            Some(1)
        );
    }

    #[test]
    fn success_commits_counts_and_durations() {
        let metrics = InferenceMetrics::new(["model3"]);
        let mut timer = metrics.begin("model3").expect("registered model");
        assert_eq!(
            series(&metrics.render(), "nv_inference_pending_request_count", M3),
            Some(1),
            "pending while in flight"
        );
        // The frontend's own work (here: a sleep) belongs to no phase.
        std::thread::sleep(Duration::from_millis(5));
        let compute = ComputeTimes {
            input: Duration::from_micros(30),
            infer: Duration::from_micros(1500),
            output: Duration::from_micros(40),
        };
        timer.executed(Duration::from_micros(7), compute, 4);
        assert_eq!(
            series(&metrics.render(), "nv_inference_pending_request_count", M3),
            Some(0),
            "no longer pending once executing"
        );
        timer.succeed();

        let text = metrics.render();
        assert_eq!(series(&text, "nv_inference_request_success", M3), Some(1));
        assert_eq!(
            series(&text, "nv_inference_count", M3),
            Some(4),
            "batch of 4"
        );
        assert_eq!(series(&text, "nv_inference_exec_count", M3), Some(1));
        assert_eq!(series(&text, "nv_inference_queue_duration_us", M3), Some(7));
        assert_eq!(
            series(&text, "nv_inference_compute_infer_duration_us", M3),
            Some(1500)
        );
        assert_eq!(
            series(&text, "nv_inference_compute_input_duration_us", M3),
            Some(30),
            "compute_input is what the backend reported, not frontend time"
        );
        assert_eq!(
            series(&text, "nv_inference_compute_output_duration_us", M3),
            Some(40),
            "compute_output is what the backend reported, not the request's remainder"
        );
        assert!(
            series(&text, "nv_inference_request_duration_us", M3) >= Some(5000),
            "request_duration is end to end, frontend work included"
        );
        for reason in ["REJECTED", "CANCELED", "BACKEND", "OTHER"] {
            assert_eq!(
                series(
                    &text,
                    "nv_inference_request_failure",
                    &format!("{M3},reason=\"{reason}\"")
                ),
                Some(0)
            );
        }
    }

    /// Three requests served by one dynamically formed batch: three successes
    /// and their inferences, but a single model execution.
    #[cfg(feature = "dynamic-batching")]
    #[test]
    fn a_shared_batch_counts_one_execution() {
        let metrics = InferenceMetrics::new(["model3"]);
        for (index, size) in [2u64, 1, 3].into_iter().enumerate() {
            let mut timer = metrics.begin("model3").expect("registered model");
            let compute = ComputeTimes {
                infer: Duration::from_micros(100),
                ..ComputeTimes::default()
            };
            timer.executed_in_batch(Duration::ZERO, compute, size, index == 0);
            timer.succeed();
        }
        let text = metrics.render();
        assert_eq!(series(&text, "nv_inference_request_success", M3), Some(3));
        assert_eq!(series(&text, "nv_inference_count", M3), Some(6));
        assert_eq!(series(&text, "nv_inference_exec_count", M3), Some(1));
        assert_eq!(
            series(&text, "nv_inference_compute_infer_duration_us", M3),
            Some(300),
            "each request carries the batch's compute time"
        );
        assert_eq!(
            series(&text, "nv_inference_pending_request_count", M3),
            Some(0)
        );
    }

    #[test]
    fn failures_are_classified_by_reason() {
        let metrics = InferenceMetrics::new(["model3"]);
        let failure = |reason: &str| {
            series(
                &metrics.render(),
                "nv_inference_request_failure",
                &format!("{M3},reason=\"{reason}\""),
            )
        };

        metrics
            .begin("model3")
            .unwrap()
            .fail(&Status::invalid_argument("bad shape"));
        assert_eq!(failure("OTHER"), Some(1));

        metrics
            .begin("model3")
            .unwrap()
            .fail(&Status::resource_exhausted("queue full"));
        assert_eq!(failure("REJECTED"), Some(1));

        metrics
            .begin("model3")
            .unwrap()
            .fail(&Status::internal("model returned 2 outputs"));
        assert_eq!(failure("BACKEND"), Some(1));

        // A pinned reason wins over the status code.
        let mut timer = metrics.begin("model3").unwrap();
        timer.backend_failed();
        timer.fail(&Status::invalid_argument("backend rejected dtype"));
        assert_eq!(failure("BACKEND"), Some(2));

        // Dropping an unfinished timer is a cancellation — even when a reason
        // was pinned: the pin only takes effect through an explicit `fail`.
        drop(metrics.begin("model3").unwrap());
        assert_eq!(failure("CANCELED"), Some(1));
        let mut pinned_then_dropped = metrics.begin("model3").unwrap();
        pinned_then_dropped.backend_failed();
        drop(pinned_then_dropped);
        assert_eq!(failure("CANCELED"), Some(2));
        assert_eq!(failure("BACKEND"), Some(2), "the pin was not committed");

        let text = metrics.render();
        assert_eq!(series(&text, "nv_inference_request_success", M3), Some(0));
        assert_eq!(series(&text, "nv_inference_count", M3), Some(0));
        assert_eq!(
            series(&text, "nv_inference_pending_request_count", M3),
            Some(0),
            "every failure path must release its pending slot"
        );
    }

    #[test]
    fn unknown_model_has_no_timer() {
        let metrics = InferenceMetrics::new(["model3"]);
        assert!(metrics.begin("ghost").is_none());
    }

    #[test]
    fn label_values_are_escaped() {
        let metrics = InferenceMetrics::new(["we\"ird\\name"]);
        let text = metrics.render();
        assert!(
            text.contains(
                "nv_inference_request_success{model=\"we\\\"ird\\\\name\",version=\"1\"} 0"
            ),
            "{text}"
        );
    }
}
