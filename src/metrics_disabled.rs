//! The stand-in for `metrics.rs` in a build without the `metrics` Cargo
//! feature: the same types and methods the inference path calls, all empty.
//!
//! Every type here is zero-sized and every method body is empty, so the calls
//! threaded through the request path compile away: no counter is kept, nothing
//! is rendered, and `crate::http` serves no `/metrics` route.

use std::sync::Arc;
use std::time::Duration;

use tonic::Status;

/// A backend's split of one execution into the three compute phases. Still
/// produced by `crate::backend::ComputeClock`; nothing reads it in this build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeTimes {
    pub input: Duration,
    pub infer: Duration,
    pub output: Duration,
}

#[derive(Default)]
pub struct ModelMetrics;

// Not a unit struct, so it is built with `default()` like the real registry.
#[derive(Default)]
pub struct InferenceMetrics(());

impl InferenceMetrics {
    pub fn register(&self, _name: &str) -> Arc<ModelMetrics> {
        Arc::new(ModelMetrics)
    }
}

impl ModelMetrics {
    pub fn begin(self: &Arc<Self>) -> RequestTimer {
        RequestTimer
    }
}

pub struct RequestTimer;

impl RequestTimer {
    pub fn executed(&mut self, _queue: Duration, _compute: ComputeTimes, _batch: u64) {}

    /// There is no pending gauge, so there is never a slot to hand off.
    pub fn take_pending(&mut self) -> Option<PendingSlot> {
        None
    }

    pub fn backend_failed(&mut self) {}

    pub fn succeed(self) {}

    pub fn fail(self, _status: &Status) {}
}

/// Never constructed in this build; it exists so signatures that carry an
/// `Option<PendingSlot>` are the same with and without metrics.
#[allow(dead_code)]
pub struct PendingSlot(());

// Callers release the slot with an explicit `drop`, as they do in a metrics
// build where that is what lowers the pending gauge.
impl Drop for PendingSlot {
    fn drop(&mut self) {}
}
