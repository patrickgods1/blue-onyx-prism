# Blue Onyx Prism

Cross-platform object-detection HTTP service for Blue Iris (CodeProject.AI-compatible API),
written in Rust on **native OpenVINO** via the `openvino` crate (runtime-linking), with
**ONNX Runtime** (`ort` crate, load-dynamic) as a second runtime for NVIDIA (CUDA/TensorRT),
DirectML and CoreML. Modeled on [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT), with
multi-model support, `auto` device selection by detected hardware, and a dataset collector, review,
auto-labelling and training pipeline for custom models.

Primary target: Windows 11, Intel i5-8500 + UHD 630 iGPU. Must also build/run on Linux x86_64 and macOS arm64.

Where detail lives: `docs/README.md` is the index.
- `docs/ARCHITECTURE.md`: how the parts fit, every area's rules (each naming its enforcing code), the Mermaid
  diagrams and the design decisions. It is the single source for the architecture: **read the section of
  the area you change before you change it** (the map below), and a change to a flow, rule or decision updates
  `docs/ARCHITECTURE.md` in the same PR.
- `docs/DEVELOPMENT.md`: prerequisites, build, tests, CI jobs and environment, conventions, repo layout.
- `docs/reference/` holds the exact lists (every config key `config.md`, route `http-api.md`, command `cli.md`,
  metric `metrics.md`, dataset file format `file-formats.md`, benchmark image set `bench-images.md`, generated
  `glossary.md`).
- `docs/guides/` holds the user guides (`install.md` incl. services and Docker, `devices.md`, `models.md` incl.
  exports, `network-and-accounts.md`: HTTPS / accounts / network rule / elevated runs, `web-ui.md`,
  `benchmark.md`, `night-ir.md`, `monitoring.md`, `troubleshooting.md`); `docs/research/` dated measurements.
- `docs/training/` the training journey (`README.md` overview + Train area, `collect.md`, `import.md`,
  `autolabel.md` incl. overlaps, `review.md` incl. the queue, `dataset-check.md` incl. the Refine tab, `export.md`
  incl. dataset assembly, `train.md` runs, `trained-models.md`); `docs/TRAINING.md` and `docs/DATASET.md` are
  forwarding pages; `docs/RELEASE_CHECKLIST.md`.
- `docs/WRITING_DOCS.md`: how docs are organised and written (read it before editing any doc).
- `docs/history/` (PLAN, REVIEW_PLAN, PRODUCTION_REVIEW: audit findings, measurements) is history and may not
  match the code.
- Every source file starts with a `//!` doc stating its responsibility (constants and their rationale are
  documented there); `src/lib.rs` has the module map.

Nested `CLAUDE.md` files in `src/server/`, `src/collect/`, `src/training/`, `src/backend/`, `src/resources/`,
`src/accounts/`, `packaging/` and `scripts/` repeat their area's must-not-break rules and point at its section.

## Build & run

```powershell
cargo build --release
cargo run -- setup-openvino                 # OpenVINO runtime libs into ./openvino (next to exe)
cargo run -- setup-onnxruntime [--flavor auto|cpu|cuda|directml] [--dir <d>]   # ORT libs into ./onnxruntime
cargo run -- list-devices                    # runnable device options and the `auto` pick
cargo run -- download-models --name IPcam-general
cargo run -- add-model --path <file|dir> [--name n] [--family rfdetr] [--classes c.yaml]   # custom model
cargo run -- fetch [--for-config] [--resource <id>] [--all-for-platform] [--allow-large]   # pre-download what the config needs
cargo run -- fetch --resource model:yolo26s --allow-large   # on-demand model export (pinned uv + Python env in <data root>/tools)
cargo run -- list-resources [--check-urls]   # installed / needed / available; --check-urls checks every pinned URL (weekly CI)
cargo run -- --model models/IPcam-general.onnx --family yolo5 --force-cpu
cargo run -- --model models/IPcam-general.onnx --family yolo5 --device ort:cpu
cargo run -- benchmark --all-devices [--apply] [--report r.html] [--dataset coco-cctv|bmd45-cctv|exdark-night|dir:<p>] [--max-images 20]
cargo run -- benchmark --list-datasets       # built-in image sets (assets/bench/*.json, resource bench:<id>)
cargo run -- train refine [--dry-run] [--with-model <name>]   # every `train` subcommand: docs/reference/cli.md, "Training commands"
cargo run -- train autolabel --sam3 [--dry-run]   # --dry-run previews frames and a rough time, runs nothing
cargo run -- train retry-export <run>        # a failed run's kept checkpoint: export, install, benchmark again
cargo run -- admin-token [--rotate] [--metrics] [--config <file>]   # API token for scripts; --metrics: the /prometheus-only token (stdout holds nothing else)
cargo run -- user add|remove|reset-password|unlock <name> | user list   # web UI accounts; passwords never in argv
cargo run -- setup-code | tls-fingerprint | tls-regenerate   # first-account code; cert SHA-256 + URLs; new self-signed cert
cargo run -- hf-login | hf-logout            # Hugging Face token for gated downloads (no echo or stdin, never argv)
cargo run -- service status|start|stop|restart   # control the installed service (start/stop/restart need admin)
cargo run -- diagnostics                     # bug-report zip (never tokens, frames or labels)
cargo run -- repair-index [--dir <d>] [--dry-run]   # index lines a folder copy left out, from the sidecars (adds lines only)
cargo run --bin blue-onyx-prism-tray -- [--port n] [--cli <path>]   # tray / menu bar app (Windows, macOS)
cargo run --bin test-blue-onyx-prism -- --rate <r/s> --duration <s>   # load test
cargo run -- --version                       # BLUE_ONYX_PRISM_GIT_SHA / _BUILD_DATE set at build time by release.yml, `unknown` locally
cargo build --no-default-features            # OpenVINO-only build (drops the `onnxruntime` feature / `ort`)
cargo test                                   # unit tests need no OpenVINO
cargo clippy --all-targets -- -D warnings
cargo fmt --check
npm ci --ignore-scripts; node node_modules/eslint/bin/eslint.js assets   # ESLint (CI job lint-js; eslint.config.js)
python3 -I scripts/ci/check_deps.py consistency|upstream|audit|conflicts   # Python pins (docs/RELEASE_CHECKLIST.md)
python scripts/research/eval_autolabel.py --self-test   # auto-label scoring (docs/training/autolabel.md, "Measuring auto-label")
```

Commands that act on a service (`admin-token`, `user`, `setup-code`, `tls-*`, `hf-login`) take `--config <file>` and
must run as the service's account.

## Map

Each area's rules are in its `docs/ARCHITECTURE.md` section. Read it before you change the area.

| Area | `docs/ARCHITECTURE.md` section | Key files |
|---|---|---|
| Parts, binaries, layout | [Overview](docs/ARCHITECTURE.md#overview), [Code layout](docs/ARCHITECTURE.md#code-layout) | `src/lib.rs`, `src/bin/`, `src/runner.rs`, `src/runner/` |
| HTTP routes, overload, request path | [HTTP server](docs/ARCHITECTURE.md#http-server) | `src/server.rs`, `src/server/` (`answer.rs`, `form.rs`, `detect.rs`, `detect/`, `body_budget.rs`, `deadline.rs`), `src/metrics.rs`, `src/metrics/`, `src/runner.rs` |
| Local network, listeners, TLS, sign-in, accounts | [Network, TLS and sign-in](docs/ARCHITECTURE.md#network-tls-and-sign-in) | `src/server/network*`, `src/server/guard.rs`, `src/server/listen*`, `src/server/auth*`, `src/accounts/`, `src/admin_token.rs`, `src/tls.rs`, `src/private_dir.rs` |
| Model loading, workers, health, recovery | [Model registry and workers](docs/ARCHITECTURE.md#model-registry-and-workers) | `src/registry.rs`, `src/registry/`, `src/worker/`, `src/startup.rs`, `src/supervisor.rs`, `src/prep.rs` |
| Config file, live changes, generations | [Configuration](docs/ARCHITECTURE.md#configuration) | `src/config.rs`, `src/config/`, `src/config_store.rs`, `src/config_merge.rs`, `src/config_file.rs`, `src/config_form.rs`, `src/runner/generation.rs` |
| Times shown and file names | [Time zone](docs/ARCHITECTURE.md#time-zone) | `src/clock.rs`, `assets/time.js` |
| Child processes, stopping, atomic writes | [Child processes and stopping](docs/ARCHITECTURE.md#child-processes-and-stopping) | `src/children.rs`, `src/backend/process.rs`, `src/command.rs`, `src/runner.rs`, `src/fsx.rs` |
| OpenVINO / ONNX Runtime libraries and pins | [Runtimes and libraries](docs/ARCHITECTURE.md#runtimes-and-libraries) | `src/backend/libs*`, `src/resources/catalog/` |
| Devices, load plans, `unsafe`, load guard | [Backend](docs/ARCHITECTURE.md#backend) | `src/backend/` (`ort.rs`, `spec.rs`, `select.rs`, `plan.rs`, `load_guard.rs`, `detect.rs`, `vram.rs`) |
| Model pre/post-processing | [Model families](docs/ARCHITECTURE.md#model-families) | `src/model/` |
| Night / IR routing, filters, verifier | [Night / IR and verify](docs/ARCHITECTURE.md#night--ir-and-verify) | `src/image_stats.rs`, `src/model/filters.rs`, `src/model/enhance.rs`, `src/static_memory.rs`, `src/verify.rs`, `src/worker/verify.rs` |
| Downloads, staged updates, gated tokens | [Resources and downloads](docs/ARCHITECTURE.md#resources-and-downloads) | `src/resources/` (`catalog/`, `resolve*`, `manager*`, `extract*`, `provision*`, `hf_token.rs`) |
| Model export toolchain | [Model export](docs/ARCHITECTURE.md#model-export) | `src/resources/export/`, `scripts/export_model.py`, `scripts/model-export/` |
| Collector | [Collector](docs/ARCHITECTURE.md#collector) | `src/collect/` |
| Rules for every writer of user data | [Data safety](docs/ARCHITECTURE.md#data-safety) | `src/json_aside.rs`, `src/fsx.rs`, `src/collect/layout*`, `src/collect/labels/` |
| Labels, Review queue, index, spots | [Review labels](docs/ARCHITECTURE.md#review-labels) | `src/collect/labels/`, `src/server/review.rs`, `src/server/review/`, `assets/review*.js` |
| Overlap suggestions | [Overlap suggestions](docs/ARCHITECTURE.md#overlap-suggestions) | `src/collect/labels/overlaps.rs`, `src/training/overlaps/` |
| Dataset check, Refine tab | [Dataset check (Refine)](docs/ARCHITECTURE.md#dataset-check-refine) | `src/training/refine/`, `src/collect/labels/refine.rs`, `src/server/refine/` |
| Train area pages and strip | [Train area](docs/ARCHITECTURE.md#train-area) | `src/server/train/`, `templates/train/`, `assets/train-*.js` |
| Training runs, queue, dataset assembly | [Training](docs/ARCHITECTURE.md#training) | `src/training/`, `scripts/train_model.py` |
| Footage import, auto-label | [Import and auto-label](docs/ARCHITECTURE.md#import-and-auto-label) | `src/training/import/`, `src/training/autolabel/`, `scripts/import_footage.py`, `scripts/autolabel.py` |
| Cleanup, disk, memory | [Storage and memory](docs/ARCHITECTURE.md#storage-and-memory) | `src/storage/`, `src/retention.rs`, `src/retention/`, `src/backend/memory.rs` |
| Benchmark, Compare, Tune, History | [Benchmark](docs/ARCHITECTURE.md#benchmark) | `src/benchmark/`, `src/server/benchmark/`, `assets/bench-*.js` |
| Pages, styles, scripts, node tests | [Web UI](docs/ARCHITECTURE.md#web-ui) | `assets/`, `templates/`, `src/server/page.rs`, `src/server/pages.rs`, `src/server/pages/`, `tests/it/js_*.rs` |
| Service, installers, install scripts, release | [Packaging and services](docs/ARCHITECTURE.md#packaging-and-services) | `src/bin/blue_onyx_prism_service.rs`, `packaging/`, `scripts/*.ps1`, `scripts/*.sh`, `deploy/` |
| Why it is built this way | [Design decisions](docs/ARCHITECTURE.md#design-decisions) | |

## Rules that must not break

Each one is irreversible when broken (lost data, a security hole, broken Blue Iris clients). The full rule
and its context are in the linked section.

- User data: One label write path: `labels::update` under `<dataset root>/.labels.lock` (`fs4`, CLI and
  service alike). Every write tries the lock again: a held lock is waited for up to `LOCK_WAIT` (30 s), then
  that write goes on without it, with a warning (a stopped holder must not block saving); while it stays held,
  each later write waits `HELD_WAIT` (1 s) and does the same. Only a lock that cannot work (will not open or
  lock) is left untried for `LOCK_RETRY` (60 s), the folder using the process lock alone.
  ([Data safety](docs/ARCHITECTURE.md#data-safety))
- User data: the sweeper deletes only rebuildable files. Never labels, datasets, exports, models, runs, a
  failed run's `work` (the retry checkpoint) or logs. Uninstall keeps data unless asked.
  ([Storage and memory](docs/ARCHITECTURE.md#storage-and-memory))
- User data: damaged JSON stores go through `json_aside`: a file that cannot be read is never moved or saved
  over; only a parse failure moves it aside. ([Data safety](docs/ARCHITECTURE.md#data-safety))
- Label fields: overlap suggestions: **Only ever writes `LabelFile.overlap_suggestions`**; the dataset check:
  **Writes only `LabelFile.refine`**; **SAM 3 boxes never triage `accept`**.
  ([Overlap suggestions](docs/ARCHITECTURE.md#overlap-suggestions),
  [Dataset check (Refine)](docs/ARCHITECTURE.md#dataset-check-refine),
  [Import and auto-label](docs/ARCHITECTURE.md#import-and-auto-label))
- Config lock order: Order `apply_lock` -> `writer` -> config file lock; nothing under it calls a store writer
  or `edit_file`. ([Configuration](docs/ARCHITECTURE.md#configuration))
- Config-file-only keys: `download_dir`, `onnxruntime_dir`, `openvino_dir`, `allowed_networks`,
  `detection_clients` and the TLS paths are config-file / CLI only, never web-editable (a loaded library runs
  with the service's rights). ([Configuration](docs/ARCHITECTURE.md#configuration))
- Network: Only the local network is answered (`server/network.rs`; default gateways refused unless `allowed_networks`
  lists them exactly, except in a container: `BOP_IN_CONTAINER=1`). Everything else is HTTPS and signed in, every
  address alike, except the open routes plain HTTP serves (`server::plain_gate`). `users.json` missing -> browsers 303
  `/setup`; broken -> 503, never setup. ([Network, TLS and sign-in](docs/ARCHITECTURE.md#network-tls-and-sign-in))
- Secrets: the Hugging Face token (`resources/hf_token.rs`): The value is never logged, returned by a route or
  passed to Python. ([Resources and downloads](docs/ARCHITECTURE.md#resources-and-downloads))
- Downloads: Pins, URLs, SHA-256 and sizes of everything downloadable live in `src/resources/catalog/`; change
  them only in reviewed commits. Model export (`src/resources/export/`) is the only code that runs downloaded
  programs; user-triggered only, never by `auto_download`.
  The training environment it builds (`export/train.rs`) runs the training area's jobs (training, import,
  auto-label, overlap and dataset checks), which a person starts too.
  ([Resources and downloads](docs/ARCHITECTURE.md#resources-and-downloads),
  [Model export](docs/ARCHITECTURE.md#model-export))
- Runtimes: The `ort` crate is built without an `api-NN` feature, so any ORT 1.17+ library loads; never add one
  above the oldest pinned flavor. ([Runtimes and libraries](docs/ARCHITECTURE.md#runtimes-and-libraries))
- Installers run as administrator: the path, link and ACL rules of `scripts/data_folder.ps1`,
  `scripts/install_service.ps1` and the MSI fail closed and are checked only by Windows CI.
  ([Packaging and services](docs/ARCHITECTURE.md#packaging-and-services))
- Blue Iris compatibility, `unsafe`, `ort` calls, weights, twins, frozen fixtures and the disk trap: see
  Conventions below.

## Conventions

- Edition 2024, `anyhow` for app errors, `tracing` for logs. No `build.rs`. No `unsafe` outside `backend/`
  (`#![deny(unsafe_code)]` elsewhere).
- Everything portable unless it must be `#[cfg(windows)]` (service, event log, DXGI).
- Copy ideas and API shapes from the blue-onyx reference freely (MIT, attributed in LICENSE), including its ONNX
  Runtime usage. Keep all `ort` crate calls in `src/backend/ort.rs`.
- Model weights, `models/`, `cache/`, `openvino/` and `*_config*.json` are git-ignored. Never commit weights (YOLO26 is
  AGPL-3.0).
- Keep the Blue Iris response shape byte-compatible with CodeProject.AI: `success, message, error,
  predictions[{x_min,y_min,x_max,y_max,confidence,label}], count, command, moduleId, executionProvider, canUseGPU,
  inferenceMs, processMs, analysisRoundTripMs`.
- A new config key needs a `| `key` |` row in `docs/reference/config.md`: tests in `src/config/tests.rs`,
  `src/training/config/tests.rs` and `src/collect/config/tests.rs` fail on a missing one. A new route needs a row
  in `docs/reference/http-api.md`'s "Routes" table (`server::tests::api_doc_names_every_route`). A new or changed
  command or option: `BOP_UPDATE_DOCS=1 cargo test --lib cli_reference` regenerates `docs/reference/cli.md`; a
  changed `assets/glossary.js`: `node scripts/docs/gen_glossary.mjs`. A moved or renamed doc heading or
  source file: run `python3 -I scripts/docs/check_refs.py --check` (CI runs it) and keep what names it working.
- Twins must stay equal: rules that decide what reaches exports live in `assets/review-rules.js` (pure, no DOM,
  `globalThis.ReviewRules`) with Rust twins, checked through `node` by `tests/it/js_rules.rs`; Python twins
  (`Convergence`, COCO tables) have parity tests.
- Frozen fixtures: `tests/data/overlaps_parity.json` and `tests/data/0.2.0/`. A difference is a change in the code,
  never a reason to edit them.
- CI sets `BOP_REQUIRE_PYTHON=1` and `BOP_REQUIRE_NODE=1`: a test that would skip for a missing Python, numpy or node
  fails there (local runs skip). Tests run scripts through `progress::test_python`. CI installs Python 3.13.9 and
  `scripts/ci/requirements-test.txt` (base install, because tests use `-I`) and runs `scripts/ci/python_self_tests.sh`.
- Tests: integration tests are one binary, `tests/it/` (`cargo test --test it`; `tests/pipeline.rs` stays apart, it
  installs a global tracing subscriber). Pure post-processing tests use synthetic tensors (`tests/it/postprocess.rs`).
  HTTP and backend tests (`tests/it/*_http.rs`, `backend_*.rs`, ...) are `#[ignore]`d and need the fixtures in
  `tests/common/mod.rs` (`models/IPcam-general.*`, `models/rt-detrv2-s.onnx`, `openvino/`, `onnxruntime/`; run with
  `cargo test -- --ignored --skip measure_ --test-threads=1`). An ignored test that CI cannot really run (it needs a
  variable, a GPU or a dataset copy, or only prints timings) is named `measure_...`: CI leaves those out, and each fails
  without what it needs. `common::temp_dir` returns a guard that removes the folder (keep with
  `BOP_KEEP_TEST_DIRS=1`). `measure_review_walks_on_a_big_folder` (`BOP_WALK_FRAMES=10000,50000`) measures the review
  queue.
- A pull request that only moves code comes from a branch named `move/...`. Beside the move it changes only what names
  the moved files (docs, module maps, workflow `paths:`), never behaviour. CI (job `move-check`) then fails on a lost
  test, served file or packaged file (`docs/DEVELOPMENT.md` "Move pull requests").
- When proving a test can fail, mutate a private copy with its own target dir, never a checkout other agents build from.
- Disk trap: `cargo clean` wipes data roots under `target/` (here `target/release` holds the OpenVINO / ORT libs, the
  training env, weights such as SAM 3's 3.4 GB, the config, and any dataset or training folder placed there). Do not
  run it without moving them first.
- uv cannot install Python onto exFAT (no links): a data root that builds Python environments must be on NTFS.

## Working style for agents

- Before changing an area, read its `docs/ARCHITECTURE.md` section (the Map above); a change to a flow, a rule or a
  design decision updates that section in the same PR.
- The main agent orchestrates; the work is delegated to the subagents in `.claude/agents/`: `porter` (moves, docs,
  boilerplate, well-specified porting), `engineer` (everything that needs judgment) and `reviewer` (every review; it
  changes nothing); each file's frontmatter sets its model. Parallel agents own disjoint
  files and build against the shared interfaces in `src/lib.rs`, `src/api.rs`, `src/config.rs`, `src/model/mod.rs`,
  `src/backend/mod.rs`, which they edit only when the task allows.
- **One task, one agent.** Never resume a builder after a review, a gate or a CI run: start a new one with a handoff
  (worktree, commit, decisions, open findings). Resume an agent only to answer a question about the report you have just
  received.
- **Gate.** Builders run cargo only if the brief gives them the build slot (one at a time), and then only the named
  commands.
  The main agent runs the full gate (`docs/DEVELOPMENT.md` "Gates", plus clippy with `--no-default-features`) once before
  the merge review and once after the last fix; what the gate forces to change is reviewed like any other fix. It logs to
  a file and reads only exit codes and failures.
- **Briefs quote what is needed** (finding, rule, file and line), never "read the plan". **Findings go out once:** wait
  for all reviewers of a round, check the findings, then send one list.
- **Reviews scale with risk.** High (user data, security, downloads, concurrency, `unsafe`, installers): three reviewers,
  and rounds until one finds nothing real. Ordinary: one reviewer, then one on the fixes. Light (docs, tests, moves): one
  short check on Sonnet; docs that tell users to delete, move or repair something are ordinary. A move-only PR is light
  whatever it moves, once `move-check` passed; its brief quotes "What the check does not see" from `docs/DEVELOPMENT.md`.
  In doubt, the higher level.
- Commit at the end of each phase. A commit message ends with `Co-Authored-By: Claude <model> <noreply@anthropic.com>`
  naming the model that actually made the commit (e.g. `Claude Opus 5.5`; see the agent files for which model a
  subagent runs), never a model that did not write it.
