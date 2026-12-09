//! Works out what a model's folder in the repository holds: which layout it
//! uses, which versions of the model it has, and for each version to serve its
//! tensor [`Contract`] and the directory the backend should load from. Two
//! layouts are understood:
//!
//! - **nereid's own**: `model_inference.textproto` and the model's files side
//!   by side in one folder; the backend is detected from the files. The model
//!   folder itself is such a folder (version 1), and so is each numbered
//!   subdirectory of it (`2/`, `3/`, ...) that holds a model.
//! - **Triton's**: a `config.pbtxt` at the root and the model's files inside
//!   numbered version directories (`1/model.onnx`, `2/model.onnx`, ...); the
//!   backend is the one `config.pbtxt` names, and every version shares its
//!   contract.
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
    /// The nereid backend the layout itself names (Triton's `platform` /
    /// `backend`). `None` means "detect it from each version's files".
    pub backend: Option<&'static str>,
    /// The versions to serve, ascending. Never empty.
    pub versions: Vec<ResolvedVersion>,
}

/// One version of a model, ready to hand to a backend.
#[derive(Debug)]
pub struct ResolvedVersion {
    pub version: u64,
    pub contract: Contract,
    /// The directory handed to the backend: a nereid model folder, or a Triton
    /// version directory (or the SavedModel inside it).
    pub load_dir: PathBuf,
}

/// Resolve the model in `model_dir`.
///
/// - `config_name` is `server.model_config_name`: when set, a Triton-layout
///   model uses `configs/<config_name>.pbtxt` if it has one, and `config.pbtxt`
///   otherwise.
/// - `wanted` is the model's `versions` list from `nereid.yaml`. `Some`: serve
///   exactly those, and fail if one is not in the repository. `None`: serve
///   the highest-numbered version (a Triton model's `version_policy` decides
///   instead, and may select several).
/// - `is_model_folder` says whether a directory holds a nereid-layout model.
///   It decides which numbered subdirectories are versions, so a folder that
///   merely contains a directory named `2` is not mistaken for a versioned
///   model.
pub fn resolve(
    model_dir: &Path,
    model_name: &str,
    config_name: Option<&str>,
    wanted: Option<&[u64]>,
    is_model_folder: &dyn Fn(&Path) -> bool,
) -> Result<ResolvedModel, Status> {
    if !model_dir.join("model_inference.textproto").is_file()
        && let Some(config_path) = triton_config_path(model_dir, config_name)
    {
        return resolve_triton(model_dir, model_name, &config_path, wanted);
    }
    resolve_native(model_dir, model_name, wanted, is_model_folder)
}

fn resolve_native(
    model_dir: &Path,
    model_name: &str,
    wanted: Option<&[u64]>,
    is_model_folder: &dyn Fn(&Path) -> bool,
) -> Result<ResolvedModel, Status> {
    let fail = |msg: String| Status::failed_precondition(format!("model '{model_name}': {msg}"));
    let mut available: Vec<u64> = version_directories(model_dir)
        .map_err(|err| fail(format!("cannot list {}: {err}", model_dir.display())))?
        .into_iter()
        .filter(|version| is_model_folder(&model_dir.join(version.to_string())))
        .collect();
    // A model at the folder root is the unversioned form every existing
    // repository uses: it is version 1. With no version directories at all the
    // root is taken to be the model either way, so a broken folder still gets
    // the error that says what is wrong with it.
    let root_is_model = available.is_empty() || is_model_folder(model_dir);
    if root_is_model {
        if available.contains(&1) {
            return Err(fail(format!(
                "{} holds a model at its root, which is version 1, and also a `1/` version \
                 directory; move one of them to another version number",
                model_dir.display()
            )));
        }
        available.insert(0, 1);
    }

    let selected = match wanted {
        Some(wanted) => listed_versions(wanted, &available).map_err(fail)?,
        None => vec![*available.last().expect("at least the root version")],
    };
    let versions = selected
        .into_iter()
        .map(|version| {
            let load_dir = if root_is_model && version == 1 {
                model_dir.to_path_buf()
            } else {
                model_dir.join(version.to_string())
            };
            Ok(ResolvedVersion {
                version,
                contract: super::contract::parse(&load_dir)?,
                load_dir,
            })
        })
        .collect::<Result<Vec<_>, Status>>()?;
    Ok(ResolvedModel {
        backend: None,
        versions,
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
    wanted: Option<&[u64]>,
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
    // `versions` in nereid.yaml overrides the model's own version_policy.
    let selected = match wanted {
        Some(wanted) => listed_versions(wanted, &available),
        None => select_versions(&config.version_policy, &available),
    }
    .map_err(fail)?;
    let Some(latest) = selected.last() else {
        return Err(fail(format!(
            "no version directory (a numbered subdirectory such as `1/`) in {}",
            model_dir.display()
        )));
    };

    let backend = triton_backend(&config, &model_dir.join(latest.to_string())).map_err(fail)?;
    let versions = selected
        .into_iter()
        .map(|version| {
            let version_dir = model_dir.join(version.to_string());
            let load_dir = match backend {
                // A SavedModel is a directory of its own inside the version
                // directory.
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
            Ok(ResolvedVersion {
                version,
                contract: config.contract.clone(),
                load_dir,
            })
        })
        .collect::<Result<Vec<_>, Status>>()?;

    Ok(ResolvedModel {
        backend: Some(backend),
        versions,
    })
}

/// The versions a `versions` list in `nereid.yaml` asks for, ascending. Every
/// one of them must be in the repository.
fn listed_versions(wanted: &[u64], available: &[u64]) -> Result<Vec<u64>, String> {
    let mut selected = Vec::with_capacity(wanted.len());
    for version in wanted {
        if !available.contains(version) {
            let found: Vec<String> = available.iter().map(u64::to_string).collect();
            return Err(format!(
                "nereid.yaml lists version {version}, which is not in the repository (found: {})",
                if found.is_empty() {
                    "none".to_string()
                } else {
                    found.join(", ")
                }
            ));
        }
        if !selected.contains(version) {
            selected.push(*version);
        }
    }
    selected.sort_unstable();
    Ok(selected)
}

/// The numbered subdirectories of a model folder, ascending. As in Triton, a
/// subdirectory counts only if its name is a positive integer with no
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
    use super::{ResolvedModel, ResolvedVersion, VersionPolicy, select_versions};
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

    /// Resolve with no `versions` list, treating any directory that has a
    /// `model_inference.textproto` as a nereid model folder.
    fn resolve(
        model_dir: &Path,
        model_name: &str,
        config_name: Option<&str>,
    ) -> Result<ResolvedVersion, tonic::Status> {
        resolve_versions(model_dir, model_name, config_name, None).map(|mut resolved| {
            assert_eq!(resolved.versions.len(), 1, "one version expected");
            resolved.versions.remove(0)
        })
    }

    fn resolve_versions(
        model_dir: &Path,
        model_name: &str,
        config_name: Option<&str>,
        wanted: Option<&[u64]>,
    ) -> Result<ResolvedModel, tonic::Status> {
        super::resolve(model_dir, model_name, config_name, wanted, &|dir| {
            dir.join("model_inference.textproto").is_file()
        })
    }

    fn versions_of(resolved: &ResolvedModel) -> Vec<u64> {
        resolved.versions.iter().map(|v| v.version).collect()
    }

    fn backend_of(model_dir: &Path) -> Option<&'static str> {
        resolve_versions(model_dir, "m", None, None)
            .expect("resolves")
            .backend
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
        assert_eq!(backend_of(&model), None);
        assert_eq!(resolved.version, 1, "an unversioned model is version 1");
        assert_eq!(resolved.contract.inputs[0].dims, vec![16]);
        cleanup(&model);
    }

    /// A nereid-layout model folder named `m`: optionally a model at the root,
    /// plus one in each listed subdirectory, each declaring `input_shape: [n]`
    /// with `n` its own version number so the contracts can be told apart.
    fn native_model(prefix: &str, root: bool, subdirs: &[&str]) -> PathBuf {
        let model = temp_dir(prefix).join("m");
        fs::create_dir_all(&model).expect("create model dir");
        if root {
            fs::write(
                model.join("model_inference.textproto"),
                "input_shape: [1]\n",
            )
            .expect("write root textproto");
        }
        for subdir in subdirs {
            let dir = model.join(subdir);
            fs::create_dir_all(&dir).expect("create version dir");
            fs::write(
                dir.join("model_inference.textproto"),
                format!("input_shape: [{}]\n", subdir.trim_start_matches('0')),
            )
            .expect("write version textproto");
        }
        model
    }

    /// With no `versions` list only the highest-numbered version is served,
    /// and "highest" is numeric: 10 comes after 2.
    #[test]
    fn native_folder_serves_only_the_highest_version_by_default() {
        let model = native_model("native-latest", true, &["2", "10", "03"]);
        // A numbered directory that holds no model is not a version.
        fs::create_dir_all(model.join("11")).expect("create data dir");

        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.version, 10);
        assert_eq!(resolved.load_dir, model.join("10"));
        assert_eq!(resolved.contract.inputs[0].dims, vec![10]);
        cleanup(&model);
    }

    /// A listed set is served exactly, each version with its own contract; the
    /// model at the root is version 1.
    #[test]
    fn native_folder_serves_exactly_the_listed_versions() {
        let model = native_model("native-listed", true, &["2", "3"]);
        let resolved = resolve_versions(&model, "m", None, Some(&[2, 1])).expect("resolves");
        assert_eq!(versions_of(&resolved), [1, 2]);
        assert_eq!(resolved.versions[0].load_dir, model);
        assert_eq!(resolved.versions[0].contract.inputs[0].dims, vec![1]);
        assert_eq!(resolved.versions[1].load_dir, model.join("2"));
        assert_eq!(resolved.versions[1].contract.inputs[0].dims, vec![2]);

        let err = resolve_versions(&model, "m", None, Some(&[2, 4])).expect_err("4 is absent");
        assert!(
            err.message().contains("version 4") && err.message().contains("found: 1, 2, 3"),
            "{}",
            err.message()
        );
        cleanup(&model);

        // Without a model at the root, version 1 is the `1/` directory.
        let model = native_model("native-dirs-only", false, &["1", "2"]);
        let resolved = resolve_versions(&model, "m", None, Some(&[1])).expect("resolves");
        assert_eq!(resolved.versions[0].load_dir, model.join("1"));
        cleanup(&model);
    }

    /// The root model is version 1, so a `1/` directory beside it claims the
    /// same version.
    #[test]
    fn native_folder_rejects_two_claims_to_version_one() {
        let model = native_model("native-clash", true, &["1", "2"]);
        let err = resolve_versions(&model, "m", None, None).expect_err("version 1 twice");
        assert!(err.message().contains("version 1"), "{}", err.message());
        cleanup(&model);
    }

    #[test]
    fn triton_folder_loads_the_latest_version_by_default() {
        let config = format!("platform: \"onnxruntime_onnx\"\nmax_batch_size: 8\n{OUTPUT}");
        // Numeric, not lexical, order; `01` and `configs` are not versions.
        let model = triton_model("latest", &config, &["2", "10", "01", "notes"], "model.onnx");

        let resolved = resolve(&model, "m", None).expect("resolves");
        assert_eq!(resolved.version, 10);
        assert_eq!(resolved.load_dir, model.join("10"));
        assert_eq!(backend_of(&model), Some("onnx"));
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
        let resolved = resolve_versions(&model, "m", None, None).expect("resolves");
        assert_eq!(versions_of(&resolved), [1, 2], "every selected version");
        assert_eq!(resolved.versions[1].load_dir, model.join("2"));
        assert_eq!(resolved.backend, Some("torch"));

        // A `versions` list in nereid.yaml overrides the model's own policy.
        let resolved = resolve_versions(&model, "m", None, Some(&[3, 1])).expect("resolves");
        assert_eq!(versions_of(&resolved), [1, 3]);
        let err = resolve_versions(&model, "m", None, Some(&[1, 7])).expect_err("7 is absent");
        assert!(
            err.message().contains("version 7") && err.message().contains("found: 1, 2, 3"),
            "{}",
            err.message()
        );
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
        assert_eq!(backend_of(&model), Some("tensorflow"));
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
        assert_eq!(backend_of(&model), Some("torch"));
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
