//! The Import and Auto-label tabs ([`ImportTab`], [`AutolabelTab`]) and the large downloads each
//! asks to confirm ([`large_downloads`]).

use super::env::{EnvView, GpuChoice, env_view};
use super::{TrainPage, one_separator};
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::TrainPaths;
use crate::training::capability::Capability;
use askama::Template;

/// The Import tab (`train/import.html`).
#[derive(Template)]
#[template(path = "train/import.html")]
pub(in crate::server) struct ImportTab {
    pub(super) shared: TrainPage,
    /// What an import may need over the large-download gate (`None` = the confirmation is not
    /// shown: nothing large is missing, large downloads are allowed or there is no GPU).
    import_large: Option<String>,
    /// The same for the auto-label run after it.
    autolabel_large: Option<String>,
    footage: Vec<crate::server::train::tasks::FootageRow>,
    dataset_dir: String,
    /// Imports listed in the folder auto-label runs on (`collect.resolved_review_dir`, the
    /// Review tab's folder), so their Auto-label buttons find the frames.
    imports: Vec<crate::training::import::write::ImportLine>,
    /// That folder.
    imports_dir: String,
}

/// The Auto-label tab (`train/autolabel.html`).
#[derive(Template)]
#[template(path = "train/autolabel.html")]
pub(in crate::server) struct AutolabelTab {
    pub(super) shared: TrainPage,
    /// Where the open-vocabulary labelers run (PyTorch on Metal or CUDA), or why they cannot.
    labeler_device: String,
    /// The GPUs the labelers may run on ([`super::train_tab::TrainTab::gpu_choices`]).
    gpu_choices: Vec<GpuChoice>,
    /// What a run may need over the large-download gate ([`ImportTab::import_large`]).
    autolabel_large: Option<String>,
    /// The folder a run looks in (`collect.resolved_review_dir`, the Review tab's), for the bar.
    review_dir: String,
}

pub(super) fn import_tab(
    page: TrainPage,
    config: &crate::config::Config,
    cap: &Capability,
) -> ImportTab {
    let paths = TrainPaths::for_config(config);
    let env = env_view(cap, &paths, Platform::current());
    let (import_large, autolabel_large) =
        large_downloads(cap, config.allow_large_downloads, &env, &paths);
    let imports_dir = config.collect.resolved_review_dir(&config.data_root());
    ImportTab {
        shared: page,
        import_large,
        autolabel_large,
        footage: crate::server::train::tasks::footage(),
        dataset_dir: crate::collect::CollectSettings::for_config(config)
            .dir
            .display()
            .to_string(),
        imports: recent_imports(&imports_dir),
        imports_dir: imports_dir.display().to_string(),
    }
}

pub(super) fn autolabel_tab(
    page: TrainPage,
    config: &crate::config::Config,
    cap: &Capability,
) -> AutolabelTab {
    let paths = TrainPaths::for_config(config);
    let env = env_view(cap, &paths, Platform::current());
    let (_, autolabel_large) = large_downloads(cap, config.allow_large_downloads, &env, &paths);
    AutolabelTab {
        shared: page,
        review_dir: one_separator(&config.collect.resolved_review_dir(&config.data_root())),
        labeler_device: cap.accelerator.as_ref().map_or_else(
            || "not available: needs an NVIDIA GPU or Apple silicon".to_string(),
            |a| format!("PyTorch on {}", a.torch_backend()),
        ),
        gpu_choices: env.gpu_choices,
        autolabel_large,
    }
}

/// What an import and an auto-label run may need over the large-download gate
/// ([`ImportTab::import_large`], [`ImportTab::autolabel_large`]): None for both
/// without an accelerator or when large downloads are allowed.
pub(super) fn large_downloads(
    cap: &Capability,
    allow_large: bool,
    env: &EnvView,
    paths: &TrainPaths,
) -> (Option<String>, Option<String>) {
    let large = |parts: Vec<String>| (!parts.is_empty()).then(|| parts.join("; "));
    match (&cap.accelerator, allow_large) {
        (Some(_), false) => {
            let env_part = (!env.ready).then(|| env.download.clone());
            let missing = |keys: &[&str]| {
                let list: Vec<_> = keys
                    .iter()
                    .filter_map(|k| catalog::autolabel_weights(k))
                    .chain(
                        keys.contains(&"rfdetr-large")
                            .then(|| catalog::base_weights(catalog::TrainFamily::Rfdetr, "large"))
                            .flatten(),
                    )
                    .map(|r| (r, crate::training::pyenv::weights_dir(paths, r)))
                    .collect();
                crate::training::pyenv::missing_bytes(&list)
            };
            let mut import = env_part.iter().cloned().collect::<Vec<_>>();
            let siglip = missing(&["siglip2-base"]);
            if siglip > 0 {
                import.push(format!(
                    "SigLIP 2 ({}) for the SigLIP selection",
                    catalog::format_size(siglip)
                ));
            }
            let mut label = env_part.into_iter().collect::<Vec<_>>();
            if let Some(o) = &env.other_env {
                label.push(format!(
                    "the training environment of another GPU if you choose it ({o})"
                ));
            }
            let defaults = missing(&[
                "mm-gdino-tiny",
                "rfdetr-large",
                "qwen3-vl-2b",
                "siglip2-base",
            ]);
            let others = missing(&[
                "mm-gdino-base",
                "mm-gdino-large",
                "qwen3-vl-4b",
                "qwen3-vl-8b",
            ]);
            // Never a reason for the box on its own: the page offers SAM 3 once it is installed.
            let sam3 = if missing(&[catalog::SAM3_KEY]) > 0 {
                "; SAM 3 has its own download under Advanced"
            } else {
                ""
            };
            if defaults > 0 {
                label.push(format!(
                    "the labeler weights ({} for the default set, more for larger sizes{sam3})",
                    catalog::format_size(defaults)
                ));
            } else if others > 0 {
                label.push(format!(
                    "the weights of a larger labeler size if you pick one{sam3}"
                ));
            }
            (large(import), large(label))
        }
        _ => (None, None),
    }
}

/// The ten newest imports listed in `dir`, newest first.
fn recent_imports(dir: &std::path::Path) -> Vec<crate::training::import::write::ImportLine> {
    let mut v = crate::training::import::write::read_imports(dir);
    v.reverse();
    v.truncate(10);
    v
}
