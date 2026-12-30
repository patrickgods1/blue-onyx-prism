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
use blue_onyx_prism::cli::{self, Cli, Command};
use clap::Parser;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "blue-onyx-prism-benchmark",
    version = cli::long_version_str(),
    about = "Benchmark Blue Onyx Prism models with the production pre/post-processing pipeline"
)]
struct Program {
    #[command(flatten)]
    args: BenchArgs,
}

fn main() -> ExitCode {
    blue_onyx_prism::panic::install();
    // Before any thread starts (Linux glibc: arena cap, fixed mmap threshold).
    blue_onyx_prism::backend::memory::tune_allocator();
    blue_onyx_prism::main_thread::run(|| {
        let args = Program::parse().args;
        // The same run as `blue-onyx-prism benchmark`, under this program's name.
        let cli = Cli {
            command: Some(Command::Benchmark(Box::new(args.clone()))),
            ..Cli::default()
        };
        cli::start(Some("blue-onyx-prism-benchmark"), cli, |_| {
            bench_main(args, None)
        })
    })
}
