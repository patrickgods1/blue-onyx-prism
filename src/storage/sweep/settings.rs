//! What a storage sweep looks at ([`Settings`]), resolved from the config: the folders of each step
//! (temporary files, staging, hard-link probes, the dataset's, the logs), the model files there are now,
//! and the fixed temporary names of older versions. It only reads; nothing here deletes.

use super::{EXPORTS_PENDING_DIR, near_dataset_base};
use crate::config::Config;
use std::path::{Path, PathBuf};

/// What a sweep looks at, resolved from the config.
#[derive(Debug, Clone)]
pub struct Settings {
    config: Box<Config>,
    /// The config file, when known: its folder holds the config's and the benchmark files' temps.
    config_path: Option<PathBuf>,
}

impl Settings {
    pub fn for_config(config: &Config) -> Self {
        Self {
            config: Box::new(config.clone()),
            config_path: None,
        }
    }

    /// The same, also sweeping the temporary files beside the config file `path`.
    pub fn with_config_path(mut self, path: &Path) -> Self {
        self.config_path = Some(path.to_path_buf());
        self
    }

    /// The folders whose crash-left temporary files [`super::sweep_temp_files`] removes (not recursive):
    /// the config's folder, the data root, `auth/` and `auth/tls/`, `tools/hf/`, the ONNX Runtime
    /// folder, the training folder and its [`EXPORTS_PENDING_DIR`], the dataset and review folders
    /// with their `spots/` and `refine/`, the review folder's day folders when it is not the
    /// dataset folder, and `save_image_path`. The dataset folder's day folders are covered by the
    /// dataset prune ([`crate::retention`]).
    pub fn temp_dirs(&self) -> Vec<PathBuf> {
        let root = self.config.data_root();
        let auth = root.join(crate::private_dir::DIR_NAME);
        let training = self.training_dir();
        let mut v = vec![
            root.clone(),
            auth.join(crate::tls::DIR_NAME),
            auth,
            root.join(crate::resources::export::TOOLS_DIR).join("hf"),
            root.join("onnxruntime"),
            training.join(EXPORTS_PENDING_DIR),
            training,
        ];
        let dataset_dirs = self.dataset_dirs();
        for d in &dataset_dirs {
            v.push(d.join(crate::collect::labels::spots::SPOTS_DIR));
            v.push(d.join(crate::training::refine::report::REPORT_DIR));
        }
        // The review folder's day folders: label saves write there, and only the dataset folder's
        // are pruned. Listed from the known layout (scene/camera/day), never deeper.
        if let [dataset, review] = dataset_dirs.as_slice()
            && dataset != review
        {
            v.extend(crate::collect::layout::day_dirs(review));
        }
        if let Some(dir) = self.config_path.as_deref().and_then(Path::parent) {
            v.push(if dir.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                dir.to_path_buf()
            });
        }
        v.extend(dataset_dirs);
        // Annotated image saves go through `fsx::write_atomic` (`crate::image::save_annotated`),
        // flat in that folder; resolved as the saver and the retention prune resolve it.
        if let Some(p) = self
            .config
            .save_image_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            v.push(crate::resolve_path(p));
        }
        v.sort();
        v.dedup();
        v
    }

    /// Fixed temporary names that writers used before [`crate::fsx::write_atomic`]: a crash of
    /// an older version may have left one, and nothing writes them any more.
    pub(super) fn legacy_temp_names(&self) -> Vec<String> {
        let mut v = vec![
            "runs.json.tmp".to_string(),
            "tasks.json.tmp".to_string(),
            format!("{}.tmp", crate::backend::libs::ORT_ACTIVE_FILE),
        ];
        if let Some(name) = self
            .config_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        {
            v.push(format!("{name}.tmp"));
        }
        v
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// `cache_dir`, None when caching is off.
    pub fn cache_root(&self) -> Option<PathBuf> {
        self.config.cache_dir_path()
    }

    pub fn models_dir(&self) -> PathBuf {
        self.config.data_path(&self.config.models_dir)
    }

    pub fn training_dir(&self) -> PathBuf {
        crate::training::training_dir(&self.config)
    }

    /// Where training runs stage their model (`.<name>.train-staging`): the models folder and
    /// every distinct `install_dir` the run records name. `runs.json` is only read
    /// ([`crate::training::task::read_records`]: never moved aside or written, whatever it holds;
    /// the training queue deals with damage).
    pub fn staging_dirs(&self) -> Vec<PathBuf> {
        let runs: Vec<crate::training::service::RunRecord> =
            crate::training::task::read_records(&crate::training::runs_file(&self.config));
        let mut v = vec![self.models_dir()];
        v.extend(runs.iter().filter_map(|r| {
            r.request
                .install_dir
                .as_deref()
                .filter(|d| !d.as_os_str().is_empty())
                .map(|d| self.config.data_path(d))
        }));
        v.sort();
        v.dedup();
        v
    }

    /// Where hard-link probes ([`super::LINK_PROBE_PREFIX`]) are made: `<training dir>/runs` (a run's
    /// preflight), each [`Settings::near_dataset_bases`] (the dataset check's placement), and the
    /// training folder itself (where versions before the probes had a folder of their own made
    /// them).
    pub fn link_probe_dirs(&self) -> Vec<PathBuf> {
        let training = self.training_dir();
        let mut v = vec![
            training.join(crate::training::preflight::LINK_PROBE_DIR),
            training,
        ];
        v.extend(self.near_dataset_bases());
        v.sort();
        v.dedup();
        v
    }

    /// The model files there are now: `.onnx` files of the models folder and every configured
    /// model's path.
    pub fn model_files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(self.models_dir())
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.extension()
                            .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.extend(
            self.config
                .models
                .iter()
                .map(|m| self.config.data_path(&m.path)),
        );
        out.sort();
        out.dedup();
        out
    }

    /// Where [`super::NEAR_WORK_DIRS`] may be: [`near_dataset_base`] of each dataset folder.
    pub fn near_dataset_bases(&self) -> Vec<PathBuf> {
        let dirs = self.dataset_dirs();
        let mut out: Vec<PathBuf> = dirs
            .iter()
            .filter_map(|d| near_dataset_base(d, &dirs))
            .collect();
        out.dedup();
        out
    }

    /// The dataset folder and the folder under review (one entry when they are the same).
    pub fn dataset_dirs(&self) -> Vec<PathBuf> {
        let root = self.config.data_root();
        let mut v = vec![
            self.config.collect.resolved_dir(&root),
            self.config.collect.resolved_review_dir(&root),
        ];
        v.dedup();
        v
    }

    /// The log folder (`log_path`), None when logs go to stdout.
    pub fn log_dir(&self) -> Option<PathBuf> {
        self.config.log_path.as_deref().map(crate::resolve_path)
    }
}
