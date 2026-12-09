//! Works out what a model's folder in the repository holds: which layout it
//! uses, its tensor [`Contract`], and the directory the backend should load
//! from. Two layouts are understood:
//!
//! - **nereid's own**: `model_inference.textproto` and the model's files side
//!   by side at the folder root; the backend is detected from the files.
//! - **Triton's**: a `config.pbtxt` at the root and the model's files inside
//!   numbered version directories (`1/model.onnx`, `2/model.onnx`, ...); the
//!   backend is the one `config.pbtxt` names.
//!
//! A folder with a `model_inference.textproto` is always read the first way,
//! so an existing nereid repository behaves exactly as before.

use std::path::{Path, PathBuf};

use tonic::Status;

use crate::backend::Contract;

use super::pbtxt::{self, TritonModelConfig, VersionPolicy};

/// A model folder, resolved to what the core needs to load it.
#[derive(Debug)]
pub struct ResolvedModel {
    pub contract: Contract,
    /// The directory handed to the backend: the model folder itself in
    /// nereid's layout, the chosen version's directory (or the SavedModel
    /// inside it) in Triton's.
    pub load_dir: PathBuf,
    /// The nereid backend the layout itself names (Triton's `platform` /
    /// `backend`). `None` means "detect it from the files".
    pub backend: Option<&'static str>,
    /// The Triton version directory chosen, if this is a Triton-layout model.
    pub version: Option<u64>,
}

/// Resolve the model in `model_dir`. `config_name` is
/// `server.model_config_name`: when set, a Triton-layout model uses
/// `configs/<config_name>.pbtxt` if it has one, and `config.pbtxt` otherwise.
pub fn resolve(
    model_dir: &Path,
    model_name: &str,
    config_name: Option<&str>,
) -> Result<ResolvedModel, Status> {
    if !model_dir.join("model_inference.textproto").is_file()
        && let Some(config_path) = triton_config_path(model_dir, config_name)
    {
        return resolve_triton(model_dir, model_name, &config_path);
    }
    Ok(ResolvedModel {
        contract: super::contract::parse(model_dir)?,
        load_dir: model_dir.to_path_buf(),
        backend: None,
        version: None,
    })
}

/// The Triton model config to use for `model_dir`, following Triton's rule for
/// `--model-config-name`: the named file under `configs/` if it exists, else
/// the default `config.pbtxt`. `None` when the folder has no Triton config.
fn triton_config_path(model_dir: &Path, config_name: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = config_name {
        let custom = model_dir.join("configs").join(format!("{name}.pbtxt"));
        if custom.is_file() {
            return Some(custom);
        }
    }
    let default = model_dir.join("config.pbtxt");
    default.is_file().then_some(default)
}

fn resolve_triton(
    model_dir: &Path,
    model_name: &str,
    config_path: &Path,
) -> Result<ResolvedModel, Status> {
    let fail = |msg: String| Status::failed_precondition(format!("model '{model_name}': {msg}"));
    let config = pbtxt::read(config_path)?;

    if let Some(declared) = &config.name
        && declared != model_name
    {
        return Err(fail(format!(
            "{} names the model '{declared}', which must match its directory name",
            config_path.display()
        )));
    }

    let available = version_directories(model_dir).map_err(|err| {
        fail(format!(
            "cannot list version directories in {}: {err}",
            model_dir.display()
        ))
    })?;
    let selected = select_versions(&config.version_policy, &available).map_err(fail)?;
    // nereid serves one version of a model: the highest the policy selects.
    let version = *selected.last().ok_or_else(|| {
        fail(format!(
            "no version directory (a numbered subdirectory such as `1/`) in {}",
            model_dir.display()
        ))
    })?;
    let version_dir = model_dir.join(version.to_string());

    let backend = triton_backend(&config, &version_dir).map_err(fail)?;
    let load_dir = match backend {
        // A SavedModel is a directory of its own inside the version directory.
        "tensorflow" => version_dir.join(
            config
                .default_model_filename
                .as_deref()
                .unwrap_or("model.savedmodel"),
        ),
        _ => version_dir,
    };
    if !load_dir.is_dir() {
        return Err(fail(format!(
            "version {version} has no {} directory",
            load_dir.display()
        )));
    }

    Ok(ResolvedModel {
        contract: config.contract,
        load_dir,
        backend: Some(backend),
        version: Some(version),
    })
}

/// The version directories of a Triton-layout model, ascending. As in Triton,
/// a subdirectory counts only if its name is a positive integer with no
/// leading zero; anything else (`configs/`, `01/`, a labels file) is ignored.
fn version_directories(model_dir: &Path) -> std::io::Result<Vec<u64>> {
    let mut versions = Vec::new();
    for entry in std::fs::read_dir(model_dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('0') || !entry.path().is_dir() {
            continue;
        }
        if let Ok(version) = name.parse::<u64>() {
            versions.push(version);
        }
    }
    versions.sort_unstable();
    Ok(versions)
}

/// The versions `policy` selects out of `available` (ascending), ascending.
fn select_versions(policy: &VersionPolicy, available: &[u64]) -> Result<Vec<u64>, String> {
    match policy {
        VersionPolicy::All => Ok(available.to_vec()),
        VersionPolicy::Latest(count) => {
            Ok(available[available.len().saturating_sub(*count)..].to_vec())
        }
        VersionPolicy::Specific(wanted) => {
            let mut selected = Vec::with_capacity(wanted.len());
            for version in wanted {
                if !available.contains(version) {
                    return Err(format!(
                        "version_policy selects version {version}, which has no version directory"
                    ));
                }
                selected.push(*version);
            }
            selected.sort_unstable();
            Ok(selected)
        }
    }
}

/// Map a Triton config's `platform` / `backend` to the nereid backend that
/// serves it. With neither set, fall back to Triton's default file names in
/// the version directory, as Triton's own auto-detection does.
fn triton_backend(config: &TritonModelConfig, version_dir: &Path) -> Result<&'static str, String> {
    const SUPPORTED: &str = "supported: onnxruntime_onnx / onnxruntime, pytorch_libtorch / \
                             pytorch, tensorflow_savedmodel / tensorflow";

    if let Some(platform) = config.platform.as_deref() {
        return match platform {
            "onnxruntime_onnx" => Ok("onnx"),
            "pytorch_libtorch" => Ok("torch"),
            "tensorflow_savedmodel" => Ok("tensorflow"),
            "tensorflow_graphdef" => Err(
                "platform \"tensorflow_graphdef\" is not supported: nereid's TensorFlow backend \
                 loads SavedModels only (convert the GraphDef to a SavedModel)"
                    .to_string(),
            ),
            "ensemble" => Err(
                "platform \"ensemble\" is not supported: nereid has no ensemble scheduler"
                    .to_string(),
            ),
            other => Err(format!(
                "platform \"{other}\" is not supported ({SUPPORTED})"
            )),
        };
    }
    if let Some(backend) = config.backend.as_deref() {
        return match backend {
            "onnxruntime" => Ok("onnx"),
            "pytorch" => Ok("torch"),
            "tensorflow" => Ok("tensorflow"),
            "python" => Err(
                "backend \"python\" is not supported in a Triton-layout model: Triton's \
                 TritonPythonModel interface differs from nereid's main.py contract"
                    .to_string(),
            ),
            other => Err(format!(
                "backend \"{other}\" is not supported ({SUPPORTED})"
            )),
        };
    }
    if version_dir.join("model.onnx").is_file() {
        Ok("onnx")
    } else if version_dir.join("model.pt").is_file() {
        Ok("torch")
    } else if version_dir.join("model.savedmodel").is_dir() {
        Ok("tensorflow")
    } else {
        Err(format!(
            "config.pbtxt sets neither `platform` nor `backend`, and {} holds none of \
             model.onnx, model.pt or model.savedmodel/",
            version_dir.display()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{VersionPolicy, resolve, select_versions};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("nereid-repository-{prefix}-{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    const OUTPUT: &str = "output { name: \"y\" data_type: TYPE_FP32 dims: [ 4 ] }\n\
                          input { name: \"x\" data_type: TYPE_FP32 dims: [ 4 ] }\n";

    /// A Triton-layout model folder named `m` with the given config and an
    /// (empty) artifact in each listed version directory.
    fn triton_model(prefix: &str, config: &str, versions: &[&str], artifact: &str) -> PathBuf {
        let model = temp_dir(prefix).join("m");
        fs::create_dir_all(&model).expect("create model dir");
        fs::write(model.join("config.pbtxt"), config).expect("write config");
        for version in versions {
            let dir = model.join(version);
            if artifact.ends_with('/') {
                fs::create_dir_all(dir.join(artifact)).expect("create artifact dir");
            } else {
                fs::create_dir_all(&dir).expect("create version dir");
                fs::write(dir.join(artifact), b"x").expect("write artifact");
            }
        }
        model
    }

    fn cleanup(model: &Path) {
        let _ = fs::remove_dir_all(model.parent().expect("temp parent"));
    }

    #[test]
    fn native_folder_reads_the_textproto_and_loads_from_the_root() {
        let model = temp_dir("native").join("m");
        fs::create_dir_all(&model).expect("create model dir");
        fs::write(
            model.join("model_inference.textproto"),
            "input_shape: [16]\n",
        )
        .expect("write textproto");
        // A stray config.pbtxt does not change how a nereid folder is read.
        fs::write(model.join("config.pbtxt"), "not even a config").expect("write config");

        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.load_dir, model);
        assert_eq!(resolved.backend, None);
        assert_eq!(resolved.version, None);
        assert_eq!(resolved.contract.inputs[0].dims, vec![16]);
        cleanup(&model);
    }

    #[test]
    fn triton_folder_loads_the_latest_version_by_default() {
        let config = format!("platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\n{OUTPUT}");
        // Numeric, not lexical, order; `01` and `configs` are not versions.
        let model = triton_model("latest", &config, &["2", "10", "01", "notes"], "model.onnx");

        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.version, Some(10));
        assert_eq!(resolved.load_dir, model.join("10"));
        assert_eq!(resolved.backend, Some("onnx"));
        assert_eq!(resolved.contract.max_batch_size, 8);
        assert_eq!(resolved.contract.inputs[0].name, "x");
        cleanup(&model);
    }

    #[test]
    fn triton_version_policy_picks_the_version() {
        let config = format!(
            "backend: \"pytorch\"\nversion_policy: {{ specific {{ versions: [ 1, 2 ] }} }}\n{OUTPUT}"
        );
        let model = triton_model("specific", &config, &["1", "2", "3"], "model.pt");
        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.version, Some(2), "highest of the selected set");
        assert_eq!(resolved.backend, Some("torch"));
        cleanup(&model);

        let config = format!(
            "backend: \"pytorch\"\nversion_policy: {{ specific {{ versions: [ 4 ] }} }}\n{OUTPUT}"
        );
        let model = triton_model("missing-version", &config, &["1"], "model.pt");
        let err = resolve(&model, "m", None).expect_err("version 4 is absent");
        assert!(err.message().contains("version 4"), "{}", err.message());
        cleanup(&model);
    }

    #[test]
    fn select_versions_follows_the_policy() {
        let available = [1, 2, 10];
        assert_eq!(
            select_versions(&VersionPolicy::Latest(2), &available),
            Ok(vec![2, 10])
        );
        assert_eq!(
            select_versions(&VersionPolicy::Latest(9), &available),
            Ok(vec![1, 2, 10])
        );
        assert_eq!(
            select_versions(&VersionPolicy::All, &available),
            Ok(vec![1, 2, 10])
        );
        assert_eq!(
            select_versions(&VersionPolicy::Specific(vec![10, 1]), &available),
            Ok(vec![1, 10])
        );
        assert!(select_versions(&VersionPolicy::Specific(vec![3]), &available).is_err());
    }

    #[test]
    fn tensorflow_loads_from_the_savedmodel_directory() {
        let config = format!("platform: \"tensorflow_savedmodel\"\n{OUTPUT}");
        let model = triton_model("savedmodel", &config, &["1"], "model.savedmodel/");
        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.backend, Some("tensorflow"));
        assert_eq!(resolved.load_dir, model.join("1").join("model.savedmodel"));
        cleanup(&model);

        let config = format!(
            "platform: \"tensorflow_savedmodel\"\ndefault_model_filename: \"net\"\n{OUTPUT}"
        );
        let model = triton_model("savedmodel-named", &config, &["1"], "net/");
        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.load_dir, model.join("1").join("net"));
        cleanup(&model);
    }

    #[test]
    fn backend_falls_back_to_the_default_file_names() {
        let model = triton_model("autodetect", OUTPUT, &["1"], "model.pt");
        assert_eq!(
            resolve(&model, "m", None).expect("resolves").backend,
            Some("torch")
        );
        cleanup(&model);

        let model = triton_model("autodetect-none", OUTPUT, &["1"], "weights.bin");
        let err = resolve(&model, "m", None).expect_err("nothing to detect");
        assert!(err.message().contains("neither"), "{}", err.message());
        cleanup(&model);
    }

    #[test]
    fn unsupported_triton_models_are_refused_by_name() {
        for (config, expected) in [
            (
                format!("platform: \"tensorflow_graphdef\"\n{OUTPUT}"),
                "tensorflow_graphdef",
            ),
            (format!("platform: \"ensemble\"\n{OUTPUT}"), "ensemble"),
            (
                format!("backend: \"python\"\n{OUTPUT}"),
                "TritonPythonModel",
            ),
            (
                format!("platform: \"tensorrt_plan\"\n{OUTPUT}"),
                "tensorrt_plan",
            ),
            (
                format!("name: \"other\"\nplatform: \"onnxruntime_onnx\"\n{OUTPUT}"),
                "must match its directory name",
            ),
        ] {
            let model = triton_model("unsupported", &config, &["1"], "model.onnx");
            let err = resolve(&model, "m", None).expect_err(&config);
            assert_eq!(err.code(), tonic::Code::FailedPrecondition);
            assert!(err.message().contains(expected), "{}", err.message());
            assert!(err.message().contains("'m'"), "{}", err.message());
            cleanup(&model);
        }

        let config = format!("platform: \"onnxruntime_onnx\"\n{OUTPUT}");
        let model = triton_model("no-versions", &config, &[], "model.onnx");
        let err = resolve(&model, "m", None).expect_err("no version directory");
        assert!(err.message().contains("no version directory"));
        cleanup(&model);
    }

    /// Triton's `--model-config-name`: the named config wins when the model has
    /// one, and models without it keep using `config.pbtxt`.
    #[test]
    fn named_config_overrides_the_default_when_present() {
        let config = format!("platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\n{OUTPUT}");
        let model = triton_model("named-config", &config, &["1"], "model.onnx");
        fs::create_dir_all(model.join("configs")).expect("create configs");
        fs::write(
            model.join("configs").join("small.pbtxt"),
            format!("platform: \"onnxruntime_onnx\"\nmax_batch_size: 2\n{OUTPUT}"),
        )
        .expect("write named config");

        let batch = |name| {
            resolve(&model, "m", name)
                .expect("resolves")
                .contract
                .max_batch_size
        };
        assert_eq!(batch(None), 8);
        assert_eq!(batch(Some("small")), 2);
        assert_eq!(batch(Some("absent")), 8, "falls back to config.pbtxt");
        cleanup(&model);
    }
}
