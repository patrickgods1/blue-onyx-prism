//! The commands about runs that are there: `train list`, `train retry-export` and `train remove-env`.

use super::follow;
use super::run::{BASELINE_NOTE, CliHooks, report_run, run_line};
use crate::config::Config;
use crate::resources::export::train::{self as env, TrainPaths};
use crate::training::job::Hooks;
use crate::training::service::{self, RunState, TrainingService};
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// What `train list` says when it found no run.
pub(super) fn no_runs_text(config: &Config) -> String {
    super::super::folder_problem(config).unwrap_or_else(|| {
        format!(
            "no training runs in {}",
            super::super::training_dir(config).display()
        )
    })
}

/// `train list`.
pub(super) fn cmd_list(config: &Config) -> Result<bool> {
    // A reader: never writes runs.json, and a run another process trains shows running.
    let runs = service::load_records(&super::super::runs_file(config));
    let dir = super::super::training_dir(config);
    if runs.is_empty() {
        println!("{}", no_runs_text(config));
    }
    for r in &runs {
        println!(
            "{}  {}  {}  {}",
            r.id,
            r.name,
            r.request.recipe.label(),
            r.describe()
        );
    }
    let unlisted = service::unlisted_run_dirs(&dir, &runs);
    if !unlisted.is_empty() {
        println!(
            "run folders no record names (their record was lost by an earlier version; \
             delete them by hand if you do not need them):"
        );
        for p in unlisted {
            println!(
                "  {}  {}",
                p.display(),
                crate::resources::catalog::format_size(super::super::retry::disk_use(&p))
            );
        }
    }
    Ok(true)
}

/// `train retry-export`.
pub(super) fn cmd_retry_export(
    config: &Config,
    path: &Path,
    run: &str,
    no_register: bool,
    no_benchmark: bool,
) -> Result<bool> {
    let hooks: Arc<dyn Hooks> = Arc::new(CliHooks {
        config_path: path.to_path_buf(),
        register: !no_register,
        benchmark: !no_register && !no_benchmark,
    });
    if !no_register && !no_benchmark {
        eprintln!("{BASELINE_NOTE}");
    }
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        hooks,
        super::super::runs_file(config),
        super::super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let rec = svc
        .get(run)
        .with_context(|| format!("no run {run} (train list shows the runs)"))?;
    // The record is a file of the training folder: as root, the install folder it names is asked too.
    if let Some(d) = &rec.request.install_dir {
        crate::cli::check_root_folder("blue-onyx-prism train retry-export", &config.data_path(d))?;
    }
    let job = super::super::retry::plan_retry(config, &rec, &super::super::capability_now())?;
    // A run that stopped with its process is hashed as this queue starts: wait for it, since a
    // second command would start over.
    svc.wait_settled(&rec.id);
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the export");
    let id = svc.enqueue_retry(job).map_err(anyhow::Error::msg)?;
    // Every change of the line is printed (keyed by the line itself); no log lines.
    let end = follow::follow(
        || svc.wait(&id, Duration::from_secs(1)).map(|r| (r, 0)),
        |r: &service::RunRecord| {
            let line = run_line(r);
            follow::Shown {
                busy: r.state.is_busy(),
                running: r.state == RunState::Running,
                key: line.clone(),
                line,
                log: &[],
            }
        },
        String::new(),
        &cancel,
        &|| {
            svc.cancel(&id);
        },
        false,
        &mut |_| {},
        &mut |l| eprintln!("{l}"),
    );
    let mut ok = false;
    if let Some(r) = end {
        report_run(&r);
        ok = r.state == RunState::Done;
    }
    svc.shutdown();
    Ok(ok)
}

/// `train remove-env`.
pub(super) fn cmd_remove_env(config: &Config) -> Result<bool> {
    let paths = TrainPaths::for_config(config);
    env::remove_train_env(&paths)?;
    println!(
        "removed the training environment under {}",
        paths.export.tools.display()
    );
    Ok(true)
}
