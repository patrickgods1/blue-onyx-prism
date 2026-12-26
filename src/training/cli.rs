//! `blue-onyx-prism train ...`: what this machine can train (`capability`), estimates
//! (`estimate`), a dry run of the dataset assembly (`prepare`), one or several training runs in a
//! row (`run`), past runs (`list`), removing the training environment (`remove-env`), footage
//! import (`import`) and auto-labelling (`autolabel`, also the self-training re-label). One
//! `cmd_*` function per subcommand; the ones that queue jobs follow them through
//! [`follow::follow`] and print their own outcome.
//!
//! Its parts:
//! - `args`: the options of every subcommand (their doc comments are the help text);
//! - `tasks`: `import`, `autolabel`, `overlaps`, `refine`;
//! - `run`: `run`, and what a run prints; `runs`: `list`, `retry-export`, `remove-env`;
//! - `prepare`: `prepare` and `classes`;
//! - `follow`: a queued job polled to its end.
//!
//! This file picks the subcommand, and has `capability` and `estimate`.

mod args;
mod follow;
mod prepare;
mod run;
mod runs;
mod tasks;

pub use args::{
    AutolabelArgs, ClassesArgs, DataArgs, ImportArgs, OverlapsArgs, RefineArgs, RunArgs, TrainArgs,
    TrainCommand,
};
pub use prepare::dry_run_text;
use prepare::{cmd_classes, cmd_prepare};
pub use run::add_trained_model;
use run::cmd_run;
use runs::{cmd_list, cmd_remove_env, cmd_retry_export};
pub use tasks::{ImportChain, autolabel_request, import_chain, import_request, refine_request};
use tasks::{cmd_autolabel, cmd_import, cmd_overlaps, cmd_refine};

#[cfg(test)]
use super::capability;
use super::capability::Capability;
use super::estimate;
use super::recipe;
use crate::config::Config;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Run a `train` subcommand.
pub fn main(args: TrainArgs, config_path: Option<PathBuf>) -> ExitCode {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new("warn"))
        .with_writer(std::io::stderr)
        .try_init();
    match run(args, config_path) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn load_config(path: &Path) -> Result<Config> {
    Config::load_or_default(path)
}

pub(super) fn run(args: TrainArgs, config_path: Option<PathBuf>) -> Result<bool> {
    let path = config_path.unwrap_or_else(Config::default_config_path);
    let config = load_config(&path)?;
    match args.command {
        TrainCommand::Capability { json } => cmd_capability(json),
        TrainCommand::Estimate {
            model,
            images,
            epochs,
            batch,
            imgsz,
        } => cmd_estimate(&config, &model, images, epochs, batch, imgsz),
        TrainCommand::Prepare {
            data,
            out,
            dry_run,
            allow_large,
        } => cmd_prepare(&config, &data, out, dry_run, allow_large),
        TrainCommand::Run(a) => cmd_run(&config, &path, a),
        TrainCommand::Classes(a) => cmd_classes(&config, &a),
        TrainCommand::Import(a) => cmd_import(&config, &path, &a),
        TrainCommand::Autolabel(a) => cmd_autolabel(&config, &path, &a),
        TrainCommand::Overlaps(a) => cmd_overlaps(&config, &a),
        TrainCommand::Refine(a) => cmd_refine(&config, &a),
        TrainCommand::List => cmd_list(&config),
        TrainCommand::RetryExport {
            run,
            no_register,
            no_benchmark,
        } => cmd_retry_export(&config, &path, &run, no_register, no_benchmark),
        TrainCommand::RemoveEnv => cmd_remove_env(&config),
    }
}

/// `train capability`.
fn cmd_capability(json: bool) -> Result<bool> {
    let cap = super::capability_now();
    if json {
        println!("{}", serde_json::to_string_pretty(&cap)?);
    } else {
        print!("{}", capability_text(&cap));
    }
    Ok(cap.available)
}

/// `train estimate`.
fn cmd_estimate(
    config: &Config,
    model: &str,
    images: usize,
    epochs: Option<u32>,
    batch: Option<u32>,
    imgsz: Option<u32>,
) -> Result<bool> {
    let (family, size) =
        recipe::parse_label(model).with_context(|| format!("unknown model label '{model}'"))?;
    let cap = super::capability_now();
    let target = cap.accelerator.as_ref().map_or(
        estimate::Target::Cuda(crate::backend::detect::ComputeCapability::new(6, 1)),
        |a| a.target(),
    );
    let imgsz = imgsz.unwrap_or_else(|| family.default_imgsz(size));
    let batch = batch.unwrap_or(8);
    let epochs = epochs.unwrap_or(config.training.epochs_for(family));
    match estimate::estimate(family, size, imgsz, batch, images, epochs, target) {
        Some(e) => println!(
            "{} {size} at {imgsz} px, batch {batch}, {images} images x {epochs} epochs: about {} MB of GPU memory, {} per epoch, {} in total ({}; rough estimate)",
            family.title(),
            e.vram_mb,
            estimate::format_duration(e.epoch_s),
            estimate::format_duration(e.total_s),
            cap.accelerator
                .as_ref()
                .map_or_else(|| "a GTX 1080 class GPU".to_string(), |a| a.describe())
        ),
        None => println!("{} {size} does not train on this device", family.title()),
    }
    Ok(true)
}

/// The capability as text (`train capability`).
pub fn capability_text(cap: &Capability) -> String {
    let mut s = format!("{}\n", cap.summary());
    if cap.has_gpu_choice() {
        s.push_str("GPUs to choose from (--gpu; the first is the default):\n");
        for a in &cap.cuda_options {
            s.push_str(&format!("  {}\n", a.choice_label()));
        }
    }
    for r in &cap.reasons {
        s.push_str(&format!("  {r}\n"));
    }
    for f in &cap.families {
        let state = if f.available {
            String::new()
        } else {
            format!(" (not here: {})", f.why.as_deref().unwrap_or("unavailable"))
        };
        s.push_str(&format!("{} [{}]{state}\n", f.title, f.license));
        if !f.available {
            continue;
        }
        for z in &f.sizes {
            let est = match (z.vram_mb, z.epoch_s_per_100) {
                (Some(v), Some(t)) => format!(
                    "~{} MB at batch {}, ~{} per epoch per 100 images",
                    v,
                    z.suggested_batch.unwrap_or(1),
                    estimate::format_duration(t)
                ),
                _ => "no estimate".into(),
            };
            let fit = if z.fits {
                String::new()
            } else {
                format!(" -- does not fit: {}", z.why.as_deref().unwrap_or("?"))
            };
            s.push_str(&format!("  {:<7} {est}; {}{fit}\n", z.size, z.latency));
        }
    }
    s
}

#[cfg(test)]
mod tests;
