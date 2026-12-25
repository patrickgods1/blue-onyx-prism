//! On-demand resources (docs/history/PLAN.md, "On-demand resources"): the runtimes, provider libraries
//! and model files the service can download, and what the current config needs.
//!
//! - [`catalog`]: pinned URLs, SHA-256 and sizes per resource and platform (pure data).
//! - [`resolve`]: [`resolve::needed`] works out the missing resources for a config on given
//!   hardware (pure); [`resolve::detect_installed`] snapshots what is on disk.
//! - [`manager`]: the download manager (queue, verified resumable downloads, atomic installs,
//!   manifests, cross-process lock, backoff, progress and events).
//! - [`provision`]: service startup integration (what a registry generation waits for).
//! - [`status`]: the web UI's resource rows and groups (read-only view).
//! - [`actions`]: the Download / Remove / Add-to-config / Export actions and "Add a model by
//!   path" (mutate the disk, the download queue or the config).
//! - [`commands`]: the `fetch` and `list-resources` subcommands.
//! - [`hf_token`]: the Hugging Face token of gated downloads, `hf-login` / `hf-logout`.
//! - [`extract`]: whitelist-only archive extraction shared by the manager and `setup-*`.
//! - [`export`]: the user-triggered model export (pinned uv + Python env + each model's own
//!   exporter); the only module that executes downloaded code.

/// Download / Remove / Add-to-config / Export actions on resources and custom models.
pub mod actions;
pub mod catalog;
pub mod commands;
pub mod export;
pub mod extract;
pub mod hf_token;
pub mod manager;
pub mod provision;
pub mod resolve;
pub mod status;

pub use catalog::{Flavor, LARGE_DOWNLOAD_BYTES, Platform, Resource, ResourceKind};
pub use manager::{Event, Job, Manager, ManagerOptions, State, Status};
pub use resolve::{
    Installed, ModelPlan, Need, Resolution, detect_installed, download_root, needed,
};
