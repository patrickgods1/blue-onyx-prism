# Development

How to build Blue Onyx Prism from source, run its tests and gates, and the conventions a change must
follow. For contributors, people and AI agents alike. How the code is organised and the rules each part
keeps are in [ARCHITECTURE.md](ARCHITECTURE.md); AI agents start from [`CLAUDE.md`](../CLAUDE.md).

## Quick path

1. Install the [prerequisites](#prerequisites) for your OS.
2. [Build and run](#build-and-run) the server once against a downloaded model.
3. Before you push, run the [gates](#gates) CI runs: tests, clippy, rustfmt, ESLint.
4. Read the [ARCHITECTURE.md](ARCHITECTURE.md) section of the area you change, and update it in the same
   pull request when you change a flow, a rule or a decision.

## Prerequisites

| | Windows | Linux (x86_64 / aarch64) | macOS (Apple silicon) |
|---|---|---|---|
| Rust | `winget install Rustlang.Rustup` (stable, MSVC) | `curl https://sh.rustup.rs -sSf \| sh` | `curl https://sh.rustup.rs -sSf \| sh` |
| C/C++ toolchain | Visual Studio 2022 Build Tools with the "Desktop development with C++" workload (`winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`) | `sudo apt install build-essential pkg-config` | `xcode-select --install` |
| Intel GPU (optional) | Intel graphics driver (OpenCL comes with it) | `sudo apt install intel-opencl-icd` and access to `/dev/dri` (`render` group) | not available (CPU only) |
| Python 3.13 (only for exporting models by hand; the Config page export brings its own) | `winget install astral-sh.uv` then `uv venv --python 3.13 .venv` | `uv venv --python 3.13 .venv` or `python3 -m venv .venv` | same |

The pinned Rust channel is in `rust-toolchain.toml`; `rustup` picks it up automatically. No `build.rs`,
no system OpenVINO install is needed to build: the `openvino` crate loads the runtime at run time.

## Build and run

```sh
git clone https://github.com/patrickgods1/blue-onyx-prism.git
cd blue-onyx-prism
cargo build --release

# 1. Fetch the OpenVINO runtime (~100 MB) into ./target/release/openvino (next to the exe).
cargo run --release -- setup-openvino
# 1b. Optional, for NVIDIA / DirectML / CoreML: ONNX Runtime into ./target/release/onnxruntime.
cargo run --release -- setup-onnxruntime        # --flavor auto|cpu|cuda|directml
cargo run --release -- list-devices             # what can run here and what `auto` picks

# 2. Get a model. Either download a ready-made ONNX model from Hugging Face ...
cargo run --release -- download-models --name IPcam-general
# ... or export a model (YOLO26, YOLO11, DEIMv2, ...) to OpenVINO IR by hand (needs the Python env, see below).

# 3. Run the server (CPU) and test it.
cargo run --release -- --model models/IPcam-general.onnx --family yolo5 --force-cpu
curl -F image=@test.jpg -F min_confidence=0.4 http://127.0.0.1:32168/v1/vision/detection
```

Drop `--force-cpu` to let `--device auto` (the default) pick the best device, e.g. the Intel GPU. The first
GPU start compiles the model (20-60 s on an iGPU); later starts load from `cache/`.

`cargo build --no-default-features` builds without ONNX Runtime (it drops the `onnxruntime` feature and the
`ort` crate): an OpenVINO-only binary. `cargo run -- --version` prints the git SHA and build date that
`release.yml` sets at build time (`BLUE_ONYX_PRISM_GIT_SHA` / `BLUE_ONYX_PRISM_BUILD_DATE`); a local build
prints `unknown`.

Every command and option is in the [command reference](reference/cli.md); [`CLAUDE.md`](../CLAUDE.md)
"Build & run" lists the ones used most while developing.

Models by hand:

- Exporting a model (YOLO26, YOLO11, DEIMv2, ...) with a Python environment of your own:
  [Exporting by hand](guides/models.md#exporting-by-hand), or on demand from the Config page:
  [Exporting models](guides/models.md#exporting-models).
- Converting an ONNX model to OpenVINO IR:
  [Converting ONNX models to OpenVINO IR](guides/models.md#converting-onnx-models-to-openvino-ir).

## Gates

CI runs these (`.github/workflows/ci.yml`: tests and clippy on Windows, Linux and macOS; the OpenVINO-only
build, ESLint and `check_refs.py` on Linux); run them before you push:

```sh
cargo test                                  # unit + synthetic post-processing tests, no OpenVINO needed
cargo build --no-default-features           # OpenVINO-only build without ONNX Runtime
cargo clippy --all-targets -- -D warnings
cargo fmt --all                             # CI checks with: cargo fmt --check
npm ci --ignore-scripts; node node_modules/eslint/bin/eslint.js assets   # ESLint (CI job lint-js; eslint.config.js)
python3 -I scripts/docs/check_refs.py --check   # doc links, section pointers, source paths (CI job supply-chain)
python3 -I scripts/docs/gen_readme_charts.py --check   # README charts match docs/images/charts/data.json (supply-chain)
```

The CI jobs:

| Job | What it runs |
|---|---|
| `build-test` (one per OS) | Python self-tests, rustfmt, clippy (also OpenVINO-only), unit tests, a release build to test with (without LTO; `release.yml` builds what ships, with thin LTO, and `packaging.yml` builds the same to test it), integration tests with real models, CPU smoke tests per runtime (CoreML on macOS, DirectML on Windows) |
| `lint-js` | ESLint over `assets/`, pinned in `package-lock.json` |
| `supply-chain` | cargo-deny, `THIRD_PARTY_LICENSES.md` against `Cargo.lock` (`python3 -I scripts/gen_third_party.py --check`), Python pins (`check_deps.py consistency`), doc links and source paths (`check_refs.py --check`), README charts (`gen_readme_charts.py --check`), the shipped README's pinned links |
| `move-check` (here and in `packaging.yml`) | Only for branches named `move/...`, skipped for all others: nothing got lost in a [move pull request](#move-pull-requests) |

`packaging.yml` builds and smoke-tests the native installers, upgrades published ones to them and tests the
service install of the release archive (on Windows its scripts with this build's programs, not the `.zip`), on
pushes to main and on pull requests that touch the code (`src/`, `Cargo.toml`, `Cargo.lock`, `assets/`,
`templates/`), packaging, `deploy/`, the install scripts, the scripts compiled into the program and the other
files the archive holds, `README.md` or `docs/`; `docker.yml` builds the image; `check-urls.yml` checks every
pinned download URL weekly and opens an issue when one fails. Python dependency pins are checked with
`python3 -I scripts/ci/check_deps.py consistency|upstream|audit|conflicts` (see
[RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md)).

The workflows save build caches only on main; a pull request restores them, and `release.yml` uses none. A
newer push to a pull request cancels its older runs of `ci.yml`, `packaging.yml` and `docker.yml`; a newer
push never cancels runs on main.

### Move pull requests

A pull request that only moves code comes from a branch named `move/...`. Beside the move it changes only what
names the moved files (docs, module maps, workflow `paths:`), never behaviour. For such a branch the job
`move-check` (`scripts/ci/check_move.py`) compares the merge that CI tests with its parent on main, and fails
on every difference in:

- the tests on each system, and on Linux also those of the OpenVINO-only build: the last part of each name,
  whether it is ignored, and whether CI skips it (`measure_` anywhere in its full name). A renamed module is
  no difference; one of two tests with the same name lost is;
- the files served under `/static/` and the root icons (Linux): type and SHA-256;
- the files in the release archive and in the deb, rpm, pkg and MSI: paths, and modes and owners where the
  format has them. For the deb, rpm and pkg the install scripts too, for the MSI the files only.

`build-test` and `installers` make both lists in their last steps, first the pull request's, then, with the
parent checked out in place, main's. Each list names its commit, and lists of any other two commits are
refused. The package lists are made by each commit's scripts with the pull request's programs. Only the CLI,
which writes the runtimes into the archive, is built for main too, when `src/resources/`, `src/setup_*` or a
dependency differs. `packaging/release/stage-archive.sh`, `packaging/release/pack-archive.sh` and
`packaging/build-installers.sh` must stay where they are, with the same arguments. When `packaging.yml` does
not run on the pull request, no file it packs from changed, and there is nothing to compare.

A served file changes only because a page script is split, or because a comment in it names a file that moved.
Name each in one block in the pull request's text, then run `move-check` again; the other jobs need not run:

````text
```move-allow
changed /static/review.js
added /static/review-save.js
changed /static/style.css
```
````

`changed` is for `.js` and `.css`, `added` and `removed` for `.js` only. The block must match what happened
exactly: a line for something that did not happen fails too. A block inside a comment or another code block
does not count. The job's log shows the diff of every file allowed to change. Nothing else can be allowed: a
pull request that drops, adds or renames a test, or changes what a package holds, is no move.

What the check does not see, so a reviewer must (`git diff --color-moved`):

- behaviour, and the content of a test whose name stays;
- a lost test, when the same pull request adds one with the same last name;
- the checks that `scripts/ci/python_self_tests.sh` runs;
- pages (`templates/`) and routes outside `/static/`, but for the root icons;
- a runtime file missing from the archive because of code outside `src/resources/` and `src/setup_*`, such as
  the options `src/bin/blue_onyx_prism.rs` passes on: then both lists come from the pull request's CLI;
- code behind a `cfg` for a system without a runner (Linux on ARM, for example), and the OpenVINO-only tests
  of Windows and macOS;
- the scripts a release build embeds: the served files are those of the debug build, which reads `assets/`;
- the content of the packed files;
- the MSI's custom actions, service, firewall rules, shortcuts and registry values.
  `packaging/windows/smoke-test.ps1` (packaging.yml) checks most of them on an installed MSI, but not that the
  service starts with Windows, its restart delays, where the shortcuts lead, the event log source after the
  install, the registry values `Installer` and `StartMenu`, and that setup closes the tray.

The check is there for the split of the large files and is removed once that is done. Then these go:

- `scripts/ci/check_move.py`, its line in `scripts/ci/python_self_tests.sh`, and
  `packaging/windows/msi-files.ps1`;
- the test `served_files_snapshot` (`src/server/pages/static_files/tests.rs`);
- in `ci.yml` and `packaging.yml`: the job `move-check`, the two steps for `move/` branches that end the job
  before it, and `fetch-depth: 2`;
- this section with its row in the jobs table, and the lines about it in `CLAUDE.md` and
  [ARCHITECTURE.md](ARCHITECTURE.md#packaging-and-services).

## Tests

- **Unit tests** sit beside the code and need no OpenVINO: `cargo test`.
- **Integration tests** are one binary, `tests/it/` (`cargo test --test it`). `tests/pipeline.rs` stays
  apart because it installs a global tracing subscriber.
- **Post-processing tests** use synthetic tensors (`tests/it/postprocess.rs`).
- **HTTP and backend tests** (`tests/it/*_http.rs`, `backend_*.rs`, ...) are `#[ignore]`d. They need the
  fixtures in `tests/common/mod.rs` (`models/IPcam-general.*`, `models/rt-detrv2-s.onnx`, `openvino/`,
  `onnxruntime/`) and fail without them; run them with
  `cargo test -- --ignored --skip measure_ --test-threads=1`, as CI does.
- An ignored test that CI cannot really run (it needs a variable, a GPU or a copy of a dataset, or only prints
  timings) is named `measure_...`: CI leaves those out, and each fails without what it needs, which its doc
  comment or its file's first lines name.
- `common::temp_dir` (unit tests: `crate::test_dirs::TempDir`) is a guard that removes the folder when dropped;
  set `BOP_KEEP_TEST_DIRS=1` to keep it.
- `measure_review_walks_on_a_big_folder` (`BOP_WALK_FRAMES=10000,50000`, `--ignored`) measures the review
  queue.
- **JavaScript**: the pure page modules are tested through `node` from `tests/it/js_*.rs`
  (`tests/it/js_harness.rs`; see [Web UI](ARCHITECTURE.md#web-ui)).
- **Python scripts** run through `progress::test_python`. The auto-label scoring has a self-test:
  `python scripts/research/eval_autolabel.py --self-test` (see
  [Measuring auto-label](training/autolabel.md#measuring-auto-label)).
- When proving a test can fail, mutate a private copy with its own target dir, never a checkout other agents
  build from.

### CI environment

CI sets `BOP_REQUIRE_PYTHON=1` and `BOP_REQUIRE_NODE=1`: a test that would skip for a missing Python, numpy
or node fails there (local runs skip). CI installs Python 3.13.9 and `scripts/ci/requirements-test.txt` (a
base install, because tests use `-I`) and runs `scripts/ci/python_self_tests.sh`.

## Conventions

### Code

- Edition 2024, `anyhow` for app errors, `tracing` for logs. No `build.rs`.
- No `unsafe` outside `backend/` (`#![deny(unsafe_code)]` elsewhere); every block there has a `// SAFETY:`
  comment. Non-test code warns on panicking or truncating constructs (`unwrap`, indexing, `as` casts), so a
  new one is justified at the site with `#[allow(..., reason = "...")]`; the lint policy is in
  [`src/lib.rs`](../src/lib.rs).
- Everything portable unless it must be `#[cfg(windows)]` (service, event log, DXGI).
- Copy ideas and API shapes from the [blue-onyx](https://github.com/xnorpx/blue-onyx) reference freely (MIT,
  attributed in `LICENSE`), including its ONNX Runtime usage. Keep all `ort` crate calls in
  `src/backend/ort.rs`.
- Model weights, `models/`, `cache/`, `openvino/` and `*_config*.json` are git-ignored. Never commit weights
  (YOLO26 is AGPL-3.0).
- Keep the Blue Iris response shape byte-compatible with CodeProject.AI: `success, message, error,
  predictions[{x_min,y_min,x_max,y_max,confidence,label}], count, command, moduleId, executionProvider,
  canUseGPU, inferenceMs, processMs, analysisRoundTripMs`.

### Docs that tests check

- A new config key needs a `` | `key` | `` row in [`reference/config.md`](reference/config.md): tests in
  `src/config/tests.rs`, `src/training/config/tests.rs` and `src/collect/config/tests.rs` fail on a missing one.
- A new route needs a row in [`reference/http-api.md`](reference/http-api.md)'s "Routes" table
  (`server::tests::api_doc_names_every_route`).
- A new or changed command or option: `BOP_UPDATE_DOCS=1 cargo test --lib cli_reference` regenerates
  [`reference/cli.md`](reference/cli.md).
- A changed `assets/glossary.js`: `node scripts/docs/gen_glossary.mjs` regenerates
  [`reference/glossary.md`](reference/glossary.md).
- A moved or renamed doc heading or source file: run `python3 -I scripts/docs/check_refs.py --check` (CI runs
  it) and keep the pointers to it and the docs and comments that name it working. `--apply` rewrites them from
  a list of moves. The formats are in [WRITING_DOCS.md](WRITING_DOCS.md).

### Twins and fixtures

- Twins must stay equal: rules that decide what reaches exports live in `assets/review-rules.js` (pure, no
  DOM, `globalThis.ReviewRules`) with Rust twins, checked through `node` by `tests/it/js_rules.rs`; Python
  twins (`Convergence`, COCO tables) have parity tests.
- Frozen fixtures: `tests/data/overlaps_parity.json` and `tests/data/0.2.0/`. A difference is a change in the
  code, never a reason to edit them.

## Disk and file systems

- `cargo clean` wipes data roots under `target/`: a development `target/release` often holds the OpenVINO /
  ORT libraries, the training environment, weights such as SAM 3's 3.4 GB, the config, and any dataset or
  training folder placed there. Move them before you run it. `cargo clean --profile dev` removes only the
  debug build.
- uv cannot install Python onto exFAT (no links): a data root that builds Python environments must be on
  NTFS.

## Repository layout

- `src/`: the Rust crate. [`src/lib.rs`](../src/lib.rs) has the module map; [ARCHITECTURE.md](ARCHITECTURE.md)
  explains the parts and their rules.
- `assets/`, `templates/`: the web pages' scripts, styles and askama templates.
- `scripts/`: service install and uninstall scripts (Windows PowerShell, systemd, launchd), the model export
  script, and the training and auto-label scripts for running by hand (the service runs copies embedded in
  the binary); `scripts/docs/` and `scripts/ci/` hold the docs and CI tools.
- `deploy/`: systemd unit, launchd plist, docker-compose and the container entrypoint; `Dockerfile` at the
  root.
- `packaging/`: the native installers (WiX MSI, deb / rpm, macOS pkg) and their smoke tests;
  `packaging/release/` holds the release archive's scripts (stage, pack, install test) and the release's CI
  gate.
- `tests/`: integration tests (`tests/it/`) and fixtures (`tests/data/`).
- `docs/`: the documentation ([index](README.md)); `docs/history/PLAN.md` is the original implementation
  plan and phase checklist.
- `.github/workflows/`: `ci.yml` builds, lints and tests on Windows, Linux and macOS with a CPU smoke test;
  `release.yml` builds the per-OS archives, attests their provenance and creates a draft release;
  `check-urls.yml` checks the pinned download URLs weekly and opens an issue when one fails; `packaging.yml`
  and `docker.yml` build the installers and the image.
- `.claude/`: Claude Code project configuration (agent definitions).

## Commits

Each commit message says what changed and why. A commit an AI agent made ends with
`Co-Authored-By: Claude <model> <noreply@anthropic.com>`, naming the model that actually made the commit (e.g.
`Claude Opus 5.5`), never a model that did not write it. Releases follow
[RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).

## Related

- [ARCHITECTURE.md](ARCHITECTURE.md): the parts, their rules and the design decisions
- [WRITING_DOCS.md](WRITING_DOCS.md): how the docs are written and the formats tests parse
- [Command reference](reference/cli.md)
- [Release checklist](RELEASE_CHECKLIST.md)
