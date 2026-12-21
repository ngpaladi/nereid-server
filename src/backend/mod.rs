//! The backend abstraction: one `Backend` trait every inference engine
//! implements, plus the `ModelManager` that owns each configured model and
//! dispatches to its backend. Core server code (gRPC surfaces, validation) is
//! backend-agnostic and talks only to this module — there is no `match` on
//! backend kinds outside `load`/detection.

pub mod contract;

// Shared tensor helpers for the in-process native backends. `pub(crate)` so the
// backend modules (which live under `crate::backends`) can reach them.
#[cfg(any(feature = "onnx", feature = "tensorflow"))]
pub(crate) mod native_common;

// The backends themselves live one folder each under `src/backends/` and are
// discovered by build.rs — see `crate::backends`. They self-register into the
// registry below, so nothing here enumerates them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Semaphore;
use tonic::Status;

use crate::config::{
    ModelConfig, ModelSettings, ServerConfig, load_server_config, validate_capacity,
};
use crate::metrics::{ComputeTimes, InferenceMetrics, PendingSlot, RequestTimer};
use crate::proto::{CheckpointResponse, TensorChunk};

pub use contract::{Contract, TensorSpec};

/// A backend-agnostic tensor at the dispatch boundary. `data` is row-major,
/// little-endian, for the element type named by the canonical `dtype`.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: String,
    pub data: Vec<u8>,
}

/// The Nereid `Checkpoint` streaming response.
pub type CheckpointStream =
    tonic::codegen::tokio_stream::wrappers::ReceiverStream<Result<CheckpointResponse, Status>>;

/// A backend's stopwatch over one `infer` call, splitting it into Triton's
/// three compute phases — all of them inside the backend:
///
/// - `compute_input`: from the start of `infer` to [`Self::infer_begins`] —
///   turning the request's tensors into the framework's inputs;
/// - `compute_infer`: from there to [`Self::infer_ends`] — executing the model;
/// - `compute_output`: from there to `infer` returning — extracting the
///   framework's outputs into response tensors.
///
/// A backend that marks neither boundary (it runs the request as one opaque
/// step) has its whole run counted as `compute_infer`.
#[derive(Debug)]
pub struct ComputeClock {
    started: Instant,
    infer_began: Option<Instant>,
    infer_ended: Option<Instant>,
}

impl ComputeClock {
    pub(crate) fn start() -> Self {
        Self {
            started: Instant::now(),
            infer_began: None,
            infer_ended: None,
        }
    }

    /// The inputs are ready and the model is about to execute: the end of
    /// `compute_input`.
    pub fn infer_begins(&mut self) {
        self.infer_began = Some(Instant::now());
    }

    /// The model has executed and its outputs are about to be extracted: the
    /// start of `compute_output`.
    pub fn infer_ends(&mut self) {
        self.infer_ended = Some(Instant::now());
    }

    /// Stop the clock (`infer` has returned) and split the run.
    pub(crate) fn finish(self) -> ComputeTimes {
        let finished = Instant::now();
        let began = self.infer_began.unwrap_or(self.started);
        // Clamped so a backend that marks the boundaries out of order cannot
        // produce a negative phase.
        let ended = self.infer_ended.unwrap_or(finished).max(began);
        ComputeTimes {
            input: began.duration_since(self.started),
            infer: ended.duration_since(began),
            output: finished.duration_since(ended),
        }
    }
}

/// A loaded inference backend. One boxed instance backs each model. `infer` is
/// blocking (run off the async runtime); the `ModelManager` serializes/bounds
/// concurrency, so implementations need only be thread-safe for shared `&self`.
pub trait Backend: Send + Sync {
    /// The Triton `platform` string reported by `ModelMetadata`.
    fn platform(&self) -> &'static str;

    /// Run one inference with already-validated inputs (in the model's declared
    /// input order); return outputs in the model's declared output order.
    ///
    /// Mark the phase boundaries on `clock` — [`ComputeClock::infer_begins`]
    /// once the framework's inputs are built, [`ComputeClock::infer_ends`]
    /// once the model has executed — so the run is split into Triton's
    /// `compute_input` / `compute_infer` / `compute_output`. Unmarked, the
    /// whole call counts as `compute_infer`.
    fn infer(&self, inputs: Vec<Tensor>, clock: &mut ComputeClock) -> Result<Vec<Tensor>, Status>;

    /// An optional richer `Checkpoint` stream (e.g. the Python backend streams
    /// stdout/stderr log chunks alongside the output tensor). Returning `None`
    /// (the default) makes the core run `infer` and stream just the output.
    fn checkpoint_stream(
        &self,
        _model_name: &str,
        _input: Option<Tensor>,
        _contract: &Contract,
    ) -> Option<CheckpointStream> {
        None
    }
}

pub struct ModelEntry {
    config: ModelConfig,
    pub metrics: Arc<crate::metrics::ModelMetrics>,
    backend: Arc<dyn Backend>,
    pub contract: Contract,
    permits: Arc<Semaphore>,
}

pub struct ModelManager {
    /// The name of the single model repository nereid serves: the configured
    /// `server.ml_backends_path`, verbatim (not canonicalized), which is what
    /// a client names in a `RepositoryIndex` request.
    repository_name: String,
    root: PathBuf,
    yaml_path: PathBuf,
    runtime_model_control: bool,
    lifecycle: Arc<tokio::sync::Mutex<()>>,
    active: std::sync::RwLock<ActiveModels>,
    /// Per-model Prometheus counters, shared with the `/metrics` endpoint.
    metrics: Arc<InferenceMetrics>,
}

struct ActiveModels {
    model_names: Vec<String>,
    entries: HashMap<String, Arc<ModelEntry>>,
}

fn model_log(msg: &str) {
    println!("[nereid-server] {msg}");
}

fn validate_name(name: &str) -> Result<(), Status> {
    if name.trim().is_empty()
        || name.contains(['/', '\\'])
        || !matches!(
            Path::new(name).components().next(),
            Some(std::path::Component::Normal(_))
        )
    {
        return Err(Status::invalid_argument(
            "model name must be one normal path component",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn model_names_are_single_components() {
    for invalid in ["", " ", ".", "..", "/a", "a/b", "a/", "a\\b"] {
        assert!(validate_name(invalid).is_err(), "{invalid:?}");
    }
    assert!(validate_name("model.v1").is_ok());
}

fn prepare_model(
    ml_backends_dir: &Path,
    model_cfg: &ModelConfig,
    metrics: &InferenceMetrics,
) -> Result<ModelEntry, Status> {
    validate_name(&model_cfg.name)?;
    let model_dir =
        std::fs::canonicalize(ml_backends_dir.join(&model_cfg.name)).map_err(|err| {
            Status::new(
                if err.kind() == std::io::ErrorKind::NotFound {
                    tonic::Code::NotFound
                } else {
                    tonic::Code::FailedPrecondition
                },
                format!(
                    "failed to resolve model directory for '{}' under '{}': {err}",
                    model_cfg.name,
                    ml_backends_dir.display()
                ),
            )
        })?;
    if !model_dir.starts_with(ml_backends_dir) || model_dir == ml_backends_dir {
        return Err(Status::invalid_argument(
            "model directory must be inside the repository",
        ));
    }
    if !model_dir.is_dir() {
        return Err(Status::failed_precondition(format!(
            "configured model '{}' is not a directory under '{}'",
            model_cfg.name,
            ml_backends_dir.display()
        )));
    }

    let registration = detect_backend(&model_dir, &model_cfg.name, model_cfg.backend.as_deref())?;
    let (backend, contract) = (registration.load)(&model_dir, model_cfg)?;
    model_log(&format!(
        "loaded model={} backend={} version={}",
        model_cfg.name, registration.name, registration.version
    ));

    Ok(ModelEntry {
        config: model_cfg.clone(),
        metrics: metrics.register(&model_cfg.name),
        backend: Arc::from(backend),
        contract,
        permits: Arc::new(Semaphore::new(model_cfg.queue_capacity)),
    })
}

impl ModelManager {
    pub fn from_config(config: &ServerConfig, yaml_path: &Path) -> Result<Self, Status> {
        let ml_backends_dir =
            std::fs::canonicalize(&config.server.ml_backends_path).map_err(|err| {
                Status::failed_precondition(format!(
                    "failed to resolve server.ml_backends_path '{}': {err}",
                    config.server.ml_backends_path
                ))
            })?;
        if !ml_backends_dir.is_dir() {
            return Err(Status::failed_precondition(format!(
                "server.ml_backends_path '{}' is not a directory",
                ml_backends_dir.display()
            )));
        }

        let metrics = Arc::new(InferenceMetrics::default());
        let mut model_names = Vec::with_capacity(config.models.len());
        let mut entries = HashMap::with_capacity(config.models.len());
        for model_cfg in &config.models {
            let entry = prepare_model(&ml_backends_dir, model_cfg, &metrics)?;
            model_names.push(model_cfg.name.clone());
            entries.insert(model_cfg.name.clone(), Arc::new(entry));
        }

        Ok(Self {
            root: ml_backends_dir,
            yaml_path: std::path::absolute(yaml_path)
                .map_err(|err| Status::internal(err.to_string()))?,
            runtime_model_control: config.server.enable_runtime_model_control,
            lifecycle: Default::default(),
            repository_name: config.server.ml_backends_path.clone(),
            active: std::sync::RwLock::new(ActiveModels {
                model_names,
                entries,
            }),
            metrics,
        })
    }

    fn require_runtime_model_control(&self) -> Result<(), Status> {
        if !self.runtime_model_control {
            return Err(Status::permission_denied(
                "runtime model control is disabled",
            ));
        }
        Ok(())
    }

    pub async fn load(
        self: &Arc<Self>,
        name: String,
        settings: ModelSettings,
    ) -> Result<(), Status> {
        self.require_runtime_model_control()?;
        validate_name(&name)?;
        if let Some(capacity) = settings.queue_capacity {
            validate_capacity(capacity).map_err(Status::invalid_argument)?;
        }
        let guard = self.lifecycle.clone().lock_owned().await;
        if let Ok(entry) = self.lookup(&name) {
            let conflict = if settings.device.is_some_and(|v| v != entry.config.device) {
                Some("device")
            } else if settings
                .queue_capacity
                .is_some_and(|v| v != entry.config.queue_capacity)
            {
                Some("queue_capacity")
            } else {
                None
            };
            return match conflict {
                Some(field) => Err(Status::failed_precondition(format!(
                    "{field} differs for loaded model '{name}'; unload it before reloading"
                ))),
                None => Ok(()),
            };
        }

        let manager = self.clone();
        // The worker owns the guard through publication, even if the caller disconnects.
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let config = load_server_config(&manager.yaml_path).map_err(|e| {
                Status::failed_precondition(format!("cannot read model settings: {e}"))
            })?;
            let mut model = config
                .models
                .into_iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| config.server.default_model(name.clone()));
            settings.apply(&mut model);
            let entry = prepare_model(&manager.root, &model, &manager.metrics)?;
            let mut active = manager.active.write().unwrap();
            active.entries.insert(name.clone(), Arc::new(entry));
            active.model_names.push(name);
            Ok(())
        })
        .await
        .map_err(|e| Status::internal(format!("load worker failed: {e}")))?
    }

    pub async fn unload(&self, name: &str) -> Result<(), Status> {
        self.require_runtime_model_control()?;
        validate_name(name)?;
        let _guard = self.lifecycle.lock().await;
        let removed = {
            let mut active = self.active.write().unwrap();
            active.model_names.retain(|n| n != name);
            active.entries.remove(name)
        };
        drop(removed);
        Ok(())
    }

    /// The name of the one model repository nereid serves: the configured
    /// `server.ml_backends_path`, as written in `nereid.yaml`.
    pub fn repository_name(&self) -> &str {
        &self.repository_name
    }

    pub fn configured_models(&self) -> Vec<String> {
        self.active.read().unwrap().model_names.clone()
    }

    /// Discover repository directories, including in-repository symlinks accepted by load.
    pub async fn repository_models(&self) -> Result<Vec<String>, Status> {
        fn is_model_dir(root: &Path, entry: &std::fs::DirEntry) -> std::io::Result<bool> {
            let kind = entry.file_type()?;
            if !kind.is_symlink() {
                return Ok(kind.is_dir());
            }
            let target = entry.path().canonicalize()?;
            Ok(target != root && target.starts_with(root) && target.metadata()?.is_dir())
        }

        let root = self.root.clone();
        tokio::task::spawn_blocking(move || -> std::io::Result<Vec<String>> {
            let mut names = Vec::new();
            for entry in std::fs::read_dir(&root)? {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(err) => {
                        eprintln!(
                            "[nereid-server] warning: skipping unreadable entry in {root:?}: {err}"
                        );
                        continue;
                    }
                };
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                if validate_name(&name).is_err() {
                    continue;
                }
                match is_model_dir(&root, &entry) {
                    Ok(true) => names.push(name),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "[nereid-server] warning: skipping repository entry {:?}: {err}",
                        entry.path()
                    ),
                }
            }
            names.sort_unstable();
            Ok(names)
        })
        .await
        .map_err(|err| Status::internal(format!("repository index worker failed: {err}")))?
        .map_err(|err| Status::internal(format!("cannot list model repository: {err}")))
    }

    /// The Prometheus registry every request is accounted in.
    pub fn metrics(&self) -> &Arc<InferenceMetrics> {
        &self.metrics
    }

    pub fn is_ready(&self) -> bool {
        !self.active.read().unwrap().entries.is_empty()
    }

    pub fn is_configured(&self, model_name: &str) -> bool {
        self.active.read().unwrap().entries.contains_key(model_name)
    }

    pub fn lookup(&self, name: &str) -> Result<Arc<ModelEntry>, Status> {
        self.active
            .read()
            .unwrap()
            .entries
            .get(name)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("model '{name}' is not loaded")))
    }
}

impl ModelEntry {
    pub fn platform(&self) -> &'static str {
        self.backend.platform()
    }

    /// Run one inference. Inputs must already be validated and in the model's
    /// declared input order. Bounds in-flight requests by the model's
    /// `queue_capacity` (full -> `ResourceExhausted`) and runs the blocking
    /// backend off the async runtime. Releases `timer`'s pending slot when a
    /// worker picks the request up, and records the queue wait, the backend's
    /// compute phases, and the batch size on it; the caller still ends the
    /// timer with the request's overall outcome.
    pub async fn infer(
        &self,
        model_name: &str,
        inputs: Vec<Tensor>,
        timer: &mut RequestTimer,
    ) -> Result<Vec<Tensor>, Status> {
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("model queue full, retry later"))?;
        let batch = inference_count(&self.contract, &inputs);
        let backend = self.backend.clone();
        let name = model_name.to_string();
        let execution = run_backend(backend, inputs, timer.take_pending(), Some(permit)).await;
        let result = match execution {
            Ok(execution) => {
                timer.executed(execution.queued, execution.compute, batch);
                execution.result
            }
            Err(status) => Err(status),
        };
        match &result {
            Ok(_) => model_log(&format!("job completed model={name}")),
            Err(status) => {
                timer.backend_failed();
                model_log(&format!(
                    "job failed model={name} error={}",
                    status.message()
                ))
            }
        }
        result
    }

    /// The backend's `Checkpoint` stream. Backends may provide a richer stream
    /// (Python: live log chunks); otherwise the output tensor is streamed. Takes
    /// over `timer` and ends it when the stream does: `done` with exit code 0
    /// is a success, anything else a failure.
    pub fn checkpoint(
        self: Arc<Self>,
        model_name: &str,
        input: Option<Tensor>,
        mut timer: RequestTimer,
    ) -> Result<CheckpointStream, Status> {
        let batch = inference_count(&self.contract, input.as_slice());
        if let Some(stream) =
            self.backend
                .checkpoint_stream(model_name, input.clone(), &self.contract)
        {
            // This path takes no permit: the backend starts the moment the
            // stream exists, so the request stops awaiting execution here.
            drop(timer.take_pending());
            return Ok(record_stream(stream, timer, batch, self));
        }
        // Default: run inference and stream the single output tensor.
        let backend = self.backend.clone();
        let permits = self.permits.clone();
        let name = model_name.to_string();
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<CheckpointResponse, Status>>(64);
        tokio::spawn(async move {
            let send_err = |status: Status| {
                let tx = tx.clone();
                async move {
                    let _ = tx.send(Err(status)).await;
                }
            };
            let permit = match permits.try_acquire_owned() {
                Ok(p) => p,
                Err(_) => {
                    let status = Status::resource_exhausted("model queue full, retry later");
                    timer.fail(&status);
                    send_err(status).await;
                    return;
                }
            };
            let inputs = input.into_iter().collect::<Vec<_>>();
            let execution = run_backend(backend, inputs, timer.take_pending(), Some(permit)).await;
            let outputs = match execution {
                Ok(execution) => {
                    timer.executed(execution.queued, execution.compute, batch);
                    match execution.result {
                        Ok(outputs) => outputs,
                        Err(status) => {
                            timer.backend_failed();
                            timer.fail(&status);
                            send_err(status).await;
                            return;
                        }
                    }
                }
                Err(status) => {
                    timer.backend_failed();
                    timer.fail(&status);
                    send_err(status).await;
                    return;
                }
            };
            stream_outputs(&tx, &name, outputs).await;
            timer.succeed();
        });
        Ok(CheckpointStream::new(rx))
    }
}

/// The number of inferences a request represents for `nv_inference_count`: its
/// batch size when the model declares a batch dimension, else 1 (an input-less
/// model runs once).
fn inference_count(contract: &Contract, inputs: &[Tensor]) -> u64 {
    inputs
        .first()
        .and_then(|tensor| contract.expected_batch(&tensor.shape))
        .map_or(1, |batch| u64::try_from(batch).unwrap_or(1).max(1))
}

/// One timed run of a backend's blocking `infer` on the blocking pool.
struct Execution {
    /// How long the request waited for a blocking worker to pick it up.
    queued: Duration,
    /// The backend's `infer`, split into the three compute phases and clocked
    /// on the worker that ran it.
    compute: ComputeTimes,
    result: Result<Vec<Tensor>, Status>,
}

/// Run `backend.infer` off the async runtime, timing the wait and the run.
/// Both are clocked on the blocking worker: the run ends when `infer` returns
/// there, not when the async caller gets to observe it, so a busy runtime
/// that is slow to resume the caller does not inflate any compute phase (that
/// wait shows up in `request_duration` only). `Err` only when the blocking
/// task itself fails to join (it panicked).
async fn run_backend(
    backend: Arc<dyn Backend>,
    inputs: Vec<Tensor>,
    pending: Option<PendingSlot>,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
) -> Result<Execution, Status> {
    let queued_at = Instant::now();
    let (started, compute, result) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut clock = ComputeClock::start();
        let started = clock.started;
        // Execution begins here: the request is no longer awaiting one.
        drop(pending);
        let result = backend.infer(inputs, &mut clock);
        (started, clock.finish(), result)
    })
    .await
    .map_err(|err| Status::internal(format!("inference task failed to join: {err}")))?;
    Ok(Execution {
        queued: started.duration_since(queued_at),
        compute,
        result,
    })
}

/// Relay a backend-provided `Checkpoint` stream, ending `timer` when it ends.
/// The backend ran the request as one opaque step, so its whole span — from
/// the stream being handed over to its terminal `done` — counts as
/// `compute_infer`; a terminal `done` with exit code 0 is a success, a non-zero
/// exit or an error status a backend failure, and a client that stops reading
/// a cancellation.
fn record_stream(
    inner: CheckpointStream,
    mut timer: RequestTimer,
    batch: u64,
    entry: Arc<ModelEntry>,
) -> CheckpointStream {
    let started = Instant::now();
    let mut inner = inner.into_inner();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<CheckpointResponse, Status>>(64);
    tokio::spawn(async move {
        let _entry = entry;
        let mut outcome: Option<Result<(), Status>> = None;
        while let Some(item) = inner.recv().await {
            match &item {
                Ok(response) if response.done => {
                    outcome = Some(if response.exit_code == 0 {
                        Ok(())
                    } else {
                        Err(Status::internal(format!(
                            "model process exited with code {}",
                            response.exit_code
                        )))
                    });
                }
                Err(status) => outcome = Some(Err(status.clone())),
                Ok(_) => {}
            }
            if tx.send(item).await.is_err() {
                outcome = Some(Err(Status::cancelled("client stopped reading the stream")));
                break;
            }
        }
        match outcome {
            Some(Ok(())) => {
                let compute = ComputeTimes {
                    infer: started.elapsed(),
                    ..ComputeTimes::default()
                };
                timer.executed(Duration::ZERO, compute, batch);
                timer.succeed();
            }
            Some(Err(status)) => {
                if status.code() != tonic::Code::Cancelled {
                    timer.backend_failed();
                }
                timer.fail(&status);
            }
            None => timer.fail(&Status::internal(
                "checkpoint stream ended without a result",
            )),
        }
    });
    CheckpointStream::new(rx)
}

/// Stream a completed inference's output tensor(s) as `Checkpoint` responses:
/// a leading text chunk, the output tensor in chunks, then a final `done`.
async fn stream_outputs(
    tx: &tokio::sync::mpsc::Sender<Result<CheckpointResponse, Status>>,
    model_name: &str,
    outputs: Vec<Tensor>,
) {
    const OUTPUT_CHUNK_BYTES: usize = 64 * 1024;
    let _ = tx
        .send(Ok(CheckpointResponse {
            chunk: format!("inference completed for model '{model_name}'"),
            done: false,
            exit_code: 0,
            output_chunk: None,
        }))
        .await;

    for out in &outputs {
        let num_chunks = out.data.len().div_ceil(OUTPUT_CHUNK_BYTES).max(1);
        for (chunk_index, data_chunk) in out
            .data
            .chunks(OUTPUT_CHUNK_BYTES)
            .chain(std::iter::once(&[][..]).filter(|_| out.data.is_empty()))
            .enumerate()
        {
            let _ = tx
                .send(Ok(CheckpointResponse {
                    chunk: String::new(),
                    done: false,
                    exit_code: 0,
                    output_chunk: Some(TensorChunk {
                        tensor_name: out.name.clone(),
                        shape: out.shape.clone(),
                        data: data_chunk.to_vec(),
                        chunk_index: chunk_index as u64,
                        end_of_tensor: chunk_index + 1 == num_chunks,
                    }),
                }))
                .await;
        }
    }

    let _ = tx
        .send(Ok(CheckpointResponse {
            chunk: String::new(),
            done: true,
            exit_code: 0,
            output_chunk: None,
        }))
        .await;
}

/// A backend's loader: file path + model config in, a boxed backend plus its
/// parsed contract out (or a missing-feature error when the engine is off).
pub type LoadFn = fn(&Path, &ModelConfig) -> Result<(Box<dyn Backend>, Contract), Status>;

/// A backend's self-registration, collected at link time via [`inventory`]. Each
/// backend module `submit!`s exactly one of these, so the core never enumerates
/// backends — it iterates the registrations. Every field is always compiled (no
/// backend dependency), so the registry is complete even for backends whose
/// engine feature is off; `load` then returns a "rebuild with --features" error.
pub struct BackendRegistration {
    /// The `backend:` value in `nereid.yaml` (and the Cargo feature that
    /// provides this backend).
    pub name: &'static str,
    /// The backend's own version, `major.minor.patch`, independent of the
    /// server's. Backends evolve on their own schedule — especially
    /// out-of-tree ones vendored as submodules — so each advertises where it
    /// is: bump the major when a revision changes the folder shape, the
    /// contract, or the config a model must supply. Reported in the startup log
    /// for every loaded model, so a deployment can be traced to the exact
    /// backend revision that served it.
    pub version: &'static str,
    /// Additional accepted `backend:` spellings (e.g. deprecated aliases).
    pub aliases: &'static [&'static str],
    /// A one-line description of the folder shape, for the ambiguity/no-match
    /// errors.
    pub describes: &'static str,
    /// Whether the backend can be auto-detected from folder contents. A backend
    /// whose code is compiled into the server (no on-disk signature) sets this
    /// `false` and is selectable only via an explicit `backend:` declaration.
    pub auto_detect: bool,
    /// File-signature detection — pure inspection, no backend dependency.
    pub detect: fn(&Path) -> bool,
    /// Load the model, or return a missing-feature error when this backend's
    /// feature is not compiled in.
    pub load: LoadFn,
}

inventory::collect!(BackendRegistration);

fn registrations() -> impl Iterator<Item = &'static BackendRegistration> {
    inventory::iter::<BackendRegistration>()
}

/// "Does the folder contain a file with this extension?" — the one file-signature
/// helper that is genuinely backend-agnostic (torch's `.pt`, ONNX's `.onnx`, and
/// any future single-file format). Used by the backends' `detect` predicates,
/// which live under `crate::backends`, hence `pub(crate)`. Anything specific to
/// one backend's folder shape belongs in that backend's own folder.
pub(crate) fn dir_has_ext(model_dir: &Path, ext: &str) -> bool {
    std::fs::read_dir(model_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .any(|e| e.path().extension().is_some_and(|x| x == ext))
        })
        .unwrap_or(false)
}

/// Pick the backend for a model: the explicitly-declared one, else the single
/// auto-detected match. Consults only the registry, so it never names a specific
/// backend — new backends slot in by registering.
fn detect_backend(
    model_dir: &Path,
    model_name: &str,
    declared: Option<&str>,
) -> Result<&'static BackendRegistration, Status> {
    if let Some(declared) = declared {
        let registration = registrations()
            .find(|r| r.name == declared || r.aliases.contains(&declared))
            .ok_or_else(|| {
                let known: Vec<&str> = registrations().map(|r| r.name).collect();
                Status::failed_precondition(format!(
                    "model '{model_name}' declares unknown backend \"{declared}\"; \
                 known backends: {}",
                    known.join(", ")
                ))
            })?;
        if registration.auto_detect && !(registration.detect)(model_dir) {
            return Err(Status::failed_precondition(format!(
                "model '{model_name}' declares backend \"{declared}\" but its folder is not {}",
                registration.describes
            )));
        }
        return Ok(registration);
    }

    let matches: Vec<&BackendRegistration> = registrations()
        .filter(|r| r.auto_detect && (r.detect)(model_dir))
        .collect();
    match matches.as_slice() {
        [only] => Ok(only),
        [] => {
            let shapes: Vec<&str> = registrations()
                .filter(|r| r.auto_detect)
                .map(|r| r.describes)
                .collect();
            Err(Status::failed_precondition(format!(
                "model '{model_name}' folder must match exactly one backend, one of: {}",
                shapes.join("; ")
            )))
        }
        many => {
            let names: Vec<&str> = many.iter().map(|r| r.name).collect();
            Err(Status::failed_precondition(format!(
                "model '{model_name}' folder matches multiple backends ({}); set `backend` in nereid.yaml to disambiguate",
                names.join(", ")
            )))
        }
    }
}

/// The "rebuild with --features" error a backend's `load` returns when its
/// engine feature is off. Kept in the core so every backend phrases it the same.
/// (Unused when every backend feature is enabled — no `load` hits its off-arm.)
#[allow(dead_code)]
pub(crate) fn missing_feature(model_name: &str, what: &str, feature: &str) -> Status {
    Status::failed_precondition(format!(
        "model '{model_name}' is a {what} model, but this server was built without that backend. \
         Rebuild with `--features {feature}` (or `./build.sh --{feature}`)."
    ))
}

#[cfg(test)]
mod tests {
    use super::{Backend, ComputeClock, ComputeTimes, Tensor, detect_backend, run_backend};
    use std::fs;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use tonic::Status;

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("nereid-detect-{prefix}-{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[cfg(all(unix, feature = "torch"))]
    #[tokio::test]
    async fn repository_scan_skips_bad_links_but_reports_missing_root() {
        use std::os::unix::fs::symlink;

        let root = temp_dir("repository");
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ml-backends/model3");
        let model = root.join("model3");
        fs::create_dir(&model).unwrap();
        for file in ["mlp.pt", "model_inference.textproto"] {
            fs::copy(fixture.join(file), model.join(file)).unwrap();
        }
        symlink("model3", root.join("alias")).unwrap();
        symlink("missing", root.join("dangling")).unwrap();
        symlink("loop", root.join("loop")).unwrap();
        symlink("..", root.join("outside")).unwrap();
        let path = root.join("nereid.yaml");
        fs::write(&path, format!(
            "server: {{bind_addr: 'localhost:1', ml_backends_path: '{}'}}\nmodels: [{{name: model3}}]",
            root.display()
        )).unwrap();
        let config = crate::config::load_server_config(&path).unwrap();
        let manager = super::ModelManager::from_config(&config, &path).unwrap();
        let listing = manager.repository_models().await;
        fs::remove_dir_all(root).unwrap();

        assert_eq!(listing.unwrap(), ["alias", "model3"]);
        assert_eq!(
            manager.repository_models().await.unwrap_err().code(),
            tonic::Code::Internal
        );
    }

    #[cfg(feature = "torch")]
    #[tokio::test]
    async fn reload_preserves_admitted_entry_and_metrics() {
        use crate::config::{ModelSettings, load_server_config};
        let dir = temp_dir("lifecycle");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ml-backends");
        let path = dir.join("nereid.yaml");
        let yaml = format!(
            "server: {{bind_addr: 'localhost:1', ml_backends_path: '{}', enable_runtime_model_control: true}}\nmodels: [{{name: model3}}]",
            root.display()
        );
        fs::write(&path, &yaml).unwrap();
        let config = load_server_config(&path).unwrap();
        let manager = Arc::new(super::ModelManager::from_config(&config, &path).unwrap());
        let original = manager.lookup("model3").unwrap();
        let mut timer = original.metrics.begin();
        manager.unload("model3").await.unwrap();
        assert!(manager.lookup("model3").is_err());
        fs::write(&path, "broken").unwrap();
        assert!(
            manager
                .load("model3".into(), Default::default())
                .await
                .is_err()
        );
        assert!(manager.configured_models().is_empty());
        fs::write(&path, yaml).unwrap();
        let settings = ModelSettings {
            queue_capacity: Some(2),
            ..Default::default()
        };
        manager.load("model3".into(), settings).await.unwrap();
        let current = manager.lookup("model3").unwrap();
        assert_eq!(current.permits.available_permits(), 2);
        assert!(!Arc::ptr_eq(&current, &original));
        assert!(Arc::ptr_eq(&current.metrics, &original.metrics));
        let inputs = vec![Tensor {
            name: "input".into(),
            dtype: "float32".into(),
            shape: vec![1, 16],
            data: vec![0; 64],
        }];
        assert!(
            !original
                .infer("model3", inputs, &mut timer)
                .await
                .unwrap()
                .is_empty()
        );
        timer.succeed();
        manager.load("model3".into(), settings).await.unwrap();
        let conflict = ModelSettings {
            queue_capacity: Some(1),
            ..Default::default()
        };
        assert_eq!(
            manager
                .load("model3".into(), conflict)
                .await
                .unwrap_err()
                .code(),
            tonic::Code::FailedPrecondition
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn detect_backend_recognizes_python_folder() {
        let base = temp_dir("python");
        fs::write(base.join("main.py"), b"print('hi')").expect("write main.py");
        fs::write(base.join("requirements.txt"), b"numpy").expect("write requirements.txt");

        assert_eq!(
            detect_backend(&base, "model", None)
                .expect("should detect python")
                .name,
            "python"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_backend_recognizes_torch_folder() {
        let base = temp_dir("torch");
        fs::write(
            base.join("model_inference.textproto"),
            b"input_shape: [16]\n",
        )
        .expect("write textproto");
        fs::write(base.join("model.pt"), b"x").expect("write model.pt");

        assert_eq!(
            detect_backend(&base, "model", None)
                .expect("should detect torch")
                .name,
            "torch"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_backend_declared_unknown_is_rejected() {
        let base = temp_dir("unknown");
        fs::write(base.join("main.py"), b"print('hi')").expect("write main.py");
        fs::write(base.join("requirements.txt"), b"numpy").expect("write requirements.txt");

        assert!(detect_backend(&base, "model", Some("nope")).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_backend_rejects_ambiguous_folder() {
        let base = temp_dir("ambiguous");
        fs::write(base.join("main.py"), b"print('hi')").expect("write main.py");
        fs::write(base.join("requirements.txt"), b"numpy").expect("write requirements.txt");
        fs::write(
            base.join("model_inference.textproto"),
            b"input_shape: [16]\n",
        )
        .expect("write textproto");
        fs::write(base.join("model.pt"), b"x").expect("write model.pt");

        assert!(detect_backend(&base, "model", None).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_backend_rejects_empty_folder() {
        let base = temp_dir("empty");
        assert!(detect_backend(&base, "model", None).is_err());
        let _ = fs::remove_dir_all(&base);
    }
    /// A backend whose `infer` returns at once.
    struct Instant;

    impl Backend for Instant {
        fn platform(&self) -> &'static str {
            "test"
        }

        fn infer(
            &self,
            _inputs: Vec<Tensor>,
            _clock: &mut ComputeClock,
        ) -> Result<Vec<Tensor>, Status> {
            Ok(Vec::new())
        }
    }

    /// A backend that spends a known time in each compute phase.
    struct Phased;

    impl Backend for Phased {
        fn platform(&self) -> &'static str {
            "test"
        }

        fn infer(
            &self,
            _inputs: Vec<Tensor>,
            clock: &mut ComputeClock,
        ) -> Result<Vec<Tensor>, Status> {
            std::thread::sleep(Duration::from_millis(20));
            clock.infer_begins();
            std::thread::sleep(Duration::from_millis(60));
            clock.infer_ends();
            std::thread::sleep(Duration::from_millis(30));
            Ok(Vec::new())
        }
    }

    /// The three compute phases are the backend's own marks, as in Triton.
    #[tokio::test]
    async fn run_backend_splits_the_run_at_the_backends_marks() {
        let execution = run_backend(Arc::new(Phased), Vec::new(), None, None)
            .await
            .expect("blocking task joins");
        let ComputeTimes {
            input,
            infer,
            output,
        } = execution.compute;
        let ms = Duration::from_millis;
        assert!(input >= ms(20) && input < ms(50), "input {input:?}");
        assert!(infer >= ms(60) && infer < ms(90), "infer {infer:?}");
        assert!(output >= ms(30) && output < ms(60), "output {output:?}");
    }

    /// A backend that marks nothing ran as one opaque step: all `compute_infer`.
    #[test]
    fn an_unmarked_clock_counts_the_whole_run_as_infer() {
        let clock = ComputeClock::start();
        std::thread::sleep(Duration::from_millis(5));
        let compute = clock.finish();
        assert_eq!(compute.input, Duration::ZERO);
        assert_eq!(compute.output, Duration::ZERO);
        assert!(compute.infer >= Duration::from_millis(5));
    }

    /// `compute_infer` is clocked on the blocking worker. If the async runtime
    /// is busy when `infer` returns, the time until the caller resumes must
    /// not be charged to the backend.
    #[tokio::test]
    async fn run_backend_times_infer_on_the_worker_not_on_resume() {
        let execution = tokio::spawn(run_backend(Arc::new(Instant), Vec::new(), None, None));
        // Let the task reach `spawn_blocking`, then hog the (single) runtime
        // thread so its completion cannot be observed for a while.
        tokio::task::yield_now().await;
        std::thread::sleep(Duration::from_millis(200));
        let execution = execution
            .await
            .expect("task joins")
            .expect("blocking task joins");
        assert!(execution.result.is_ok());
        let compute = execution.compute;
        let ran = compute.input + compute.infer + compute.output;
        assert!(
            ran < Duration::from_millis(100),
            "ran {ran:?} includes the runtime's resume delay"
        );
    }
}
