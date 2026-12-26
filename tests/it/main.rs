//! The integration tests, one binary: linking fifteen of them cost about half of a `cargo test
//! --no-run` after a one-line edit (`docs/PRODUCTION_REVIEW.md`, "Build times"). They share a
//! process, so a test here must not need the process to itself: `tests/pipeline.rs` installs its
//! own global tracing subscriber and stays a binary of its own for that reason.
//!
//! One file's tests: `cargo test --test it js_rules`. Fixtures: `tests/common/mod.rs`.

#[path = "../common/mod.rs"]
mod common;

mod backend_bench_read_ahead;
mod backend_cache;
mod backend_cpu;
mod backend_ort;
mod bounded_script;
mod config_disk_http;
mod data_folder_script;
mod dedup_eval;
mod diagnostics_http;
mod enabled_models_http;
mod families_http;
mod formats_020;
mod integration_http;
mod js_bench;
mod js_charts;
mod js_dom;
mod js_glossary;
mod js_harness;
mod js_home;
mod js_pickers;
mod js_poll;
mod js_review_bulk;
mod js_review_dates;
mod js_review_draft;
mod js_review_filters;
mod js_review_keys;
mod js_review_lock;
mod js_review_need;
mod js_review_pace;
mod js_review_refine;
mod js_review_spots;
mod js_review_touch;
mod js_rules;
mod js_shell;
mod js_sort;
mod js_theme;
mod js_time;
mod js_train_metrics;
mod js_training;
mod js_viewport;
mod js_web_low;
mod live_config;
mod msi_edit_script;
mod multi_model_http;
mod no_runtime_cli;
mod postprocess;
mod provision;
mod remove_data_folder;
mod resources;
mod review_walk;
mod select;
mod service_layout_script;
mod template_inputs;
