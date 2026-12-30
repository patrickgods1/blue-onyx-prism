//! The training environment as the Import, Auto-label and Train tabs show it ([`env_view`]):
//! whether it is set up, what its first run downloads, and the GPUs to choose from. Pure but for
//! the check whether the environment is there.

use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::training::capability::Capability;

/// One GPU of the page's GPU selects (a PC with more than one usable NVIDIA GPU).
pub(super) struct GpuChoice {
    /// `cuda:N` (the form's `gpu`).
    pub(super) value: String,
    /// `NVIDIA GeForce RTX 3090 (cuda:1, 24 GB, PyTorch cu126)`.
    pub(super) label: String,
}

/// The environment line, the GPU choices and the other lanes' downloads ([`env_view`]).
#[derive(Default)]
pub(super) struct EnvView {
    /// The training environment of the automatic pick's lane is set up.
    pub(super) ready: bool,
    pub(super) note: String,
    /// "the training environment (about 450 MB)": what the Train confirmation names; empty
    /// without an accelerator.
    pub(super) download: String,
    pub(super) gpu_choices: Vec<GpuChoice>,
    /// What a GPU on another PyTorch build than the automatic pick's would download, when not set
    /// up ([`super::train_tab::TrainTab::other_env`]).
    pub(super) other_env: Option<String>,
}

/// The environment card of `cap` with its environments under `paths` on `platform`: whether the
/// automatic pick's environment is set up (else what its first run downloads), the GPU choices
/// (only with more than one usable GPU) and what a chosen GPU on another lane would download (a
/// chosen GPU on another lane sets up that lane's environment, which replaces the other one).
pub(super) fn env_view(cap: &Capability, paths: &TrainPaths, platform: Platform) -> EnvView {
    let (ready, note) = match &cap.accelerator {
        Some(a) => {
            let ready = env::train_env_ready(paths, platform, a.lane());
            let (dl, disk) = a.lane().estimate();
            let note = if ready {
                format!(
                    "ready (PyTorch {}, {})",
                    a.lane().as_str(),
                    paths.export.env.display()
                )
            } else {
                format!(
                    "not set up: the first run downloads about {} (PyTorch {} and the trainers, \
                     {} on disk under {})",
                    catalog::format_size(dl),
                    a.lane().as_str(),
                    catalog::format_size(disk),
                    paths.export.tools.display()
                )
            };
            (ready, note)
        }
        None => (false, "not available on this machine".into()),
    };
    let download = cap.accelerator.as_ref().map_or_else(String::new, |a| {
        format!(
            "the training environment (about {})",
            catalog::format_size(a.lane().estimate().0)
        )
    });
    let gpu_choices: Vec<GpuChoice> = if cap.has_gpu_choice() {
        cap.cuda_options
            .iter()
            .map(|a| GpuChoice {
                value: a.device_arg(),
                label: a.choice_label(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let other_env = {
        let auto_lane = cap.accelerator.as_ref().map(|a| a.lane());
        let mut parts: Vec<String> = Vec::new();
        for a in cap.cuda_options.iter().skip(1) {
            let lane = a.lane();
            if Some(lane) == auto_lane {
                continue;
            }
            let name = a.name();
            let tag = format!("PyTorch {}", lane.as_str());
            match parts.iter_mut().find(|p| p.starts_with(&tag)) {
                Some(p) => {
                    p.push_str(", ");
                    p.push_str(name);
                }
                None if !env::train_env_ready(paths, platform, lane) => parts.push(format!(
                    "{tag}, about {}, for {name}",
                    catalog::format_size(lane.estimate().0)
                )),
                None => {}
            }
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    };
    EnvView {
        ready,
        note,
        download,
        gpu_choices,
        other_env,
    }
}

#[cfg(test)]
mod tests;
