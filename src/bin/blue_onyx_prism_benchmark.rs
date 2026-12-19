//! Benchmark: compile each model, then time the production per-request pipeline
//! (decode -> preprocess -> infer -> postprocess, as in `worker.rs`) over N repeats.
//! Thin CLI over [`blue_onyx_prism::benchmark`]; also available as `blue-onyx-prism benchmark`.
//!
//! ```text
//! blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --device CPU --repeat 20
//! blue-onyx-prism-benchmark --model models/yolo26s.xml --compare-cpu      # GPU vs CPU + confidence diff
//! blue-onyx-prism-benchmark --json                                         # every enabled model in the config
//! blue-onyx-prism-benchmark --all-devices --apply                          # pick the best device per model
//! ```

#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::large_futures,
        clippy::unused_async,
        clippy::dbg_macro,
        missing_debug_implementations
    )
)]
#![deny(unsafe_code)]

use blue_onyx_prism::benchmark::cli::{BenchArgs, main as bench_main};
use blue_onyx_prism::cli;
use clap::Parser;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "blue-onyx-prism-benchmark",
    version = blue_onyx_prism::cli::long_version_str(),
    about = "Benchmark Blue Onyx Prism models with the production pre/post-processing pipeline"
)]
struct Cli {
    #[command(flatten)]
    args: BenchArgs,
}

fn main() -> ExitCode {
    blue_onyx_prism::panic::install();
    // Before any thread starts (Linux glibc: arena cap, fixed mmap threshold).
    blue_onyx_prism::backend::memory::tune_allocator();
    let args = Cli::parse().args;
    // S1d: this binary loads the runtimes only (not to list the image sets); an elevated run
    // checks their folders first.
    use blue_onyx_prism::backend::load_guard::{self, Class};
    let class = Class::of(!args.list_datasets, false);
    // First of all: root stays out of folders another account owns.
    if let Err(e) = cli::check_root_run(
        "blue-onyx-prism-benchmark",
        &cli::benchmark_writes(&args),
        args.config.as_deref(),
        cli::RootRun::current(),
    ) {
        eprintln!("error: {e:#}");
        return ExitCode::FAILURE;
    }
    if load_guard::install("blue-onyx-prism-benchmark", class).is_elevated() {
        let file = args
            .config
            .clone()
            .unwrap_or_else(blue_onyx_prism::config::Config::default_config_path);
        let checked = blue_onyx_prism::config::Config::load_or_default(&file)
            .map_err(|e| format!("{e:#}"))
            .and_then(|c| blue_onyx_prism::cli::guard_preflight(&c, class, false));
        if let Err(e) = checked {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let code = bench_main(args, None);
    let refusals = load_guard::refusals();
    if refusals.is_empty() {
        return code;
    }
    for r in refusals {
        eprintln!("error: {r}");
    }
    ExitCode::FAILURE
}
