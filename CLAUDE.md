# Blue Onyx Prism

Cross-platform object-detection HTTP service for Blue Iris (CodeProject.AI-compatible API),
written in Rust on **native OpenVINO** via the `openvino` crate (runtime-linking), with
**ONNX Runtime** (`ort` crate, load-dynamic) as a second runtime for NVIDIA (CUDA/TensorRT),
DirectML and CoreML. Modeled on [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT), with
multi-model support, `auto` device selection by detected hardware, and a dataset collector, review,
auto-labelling and training pipeline for custom models.

Primary target: Windows 11, Intel i5-8500 + UHD 630 iGPU. Must also build/run on Linux x86_64 and macOS arm64.

Where detail lives: `docs/README.md` is the index. `docs/reference/` holds the exact lists (every config key
`config.md`, route `http-api.md`, command `cli.md`, metric `metrics.md`, dataset file format `file-formats.md`,
benchmark image set `bench-images.md`, generated `glossary.md`). `docs/guides/` holds the user guides (`install.md`
incl. services and Docker, `devices.md`, `models.md` incl. exports, `network-and-accounts.md`: HTTPS / accounts /
network rule / elevated runs, `web-ui.md`, `benchmark.md`, `night-ir.md`, `monitoring.md`, `troubleshooting.md`);
`docs/research/` dated measurements. `docs/training/` the training journey (`README.md` overview + Train area,
`collect.md`, `import.md`, `autolabel.md` incl. overlaps, `review.md` incl. the queue, `dataset-check.md` incl. the
Refine tab, `export.md` incl. dataset assembly, `train.md` runs, `trained-models.md`); `docs/TRAINING.md` and
`docs/DATASET.md` are forwarding pages; `docs/RELEASE_CHECKLIST.md`. `docs/WRITING_DOCS.md`: how docs are organised and written (read it before editing
any doc). `docs/history/` (PLAN, REVIEW_PLAN, PRODUCTION_REVIEW: audit findings, measurements) is history and may
not match the code. Every source file starts with a
`//!` doc stating its responsibility (constants and their rationale are documented there); `src/lib.rs` has the module map.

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

**Runtimes and libraries.**
- OpenVINO is found through `openvino-finder`: `OPENVINO_INSTALL_DIR` (Windows; on Unix `backend/libs.rs` loads
  `openvino_c` by path) pointing at `<download root>/openvino` when present, else the OS library path.
  OpenVINO pins: a `.0` release is in Intel's `packages/<year>.<minor>/`, a patch in `.../<year>.<minor>.<patch>/`; per
  bump, check the `rhel8` archive's `GLIBC_` / `GLIBCXX_` needs (2026.5.0: 2.27 / 3.4.22) and run the iGPU check on the
  bump's branch (docs/RELEASE_CHECKLIST.md). A bump recompiles every GPU model once and leaves the earlier blob in its
  cache subfolder (the cache key ignores the runtime version).
- ONNX Runtime: `onnxruntime_dir` in the config, else `ORT_DYLIB_PATH`, else `onnxruntime/<flavor>/` named by
  `onnxruntime/active.txt`, else the old flat `onnxruntime/`, else any flavor dir. A process loads one ORT flavor only.
  `onnxruntime/cuda-libs` (opt-in NVIDIA wheels, ~1.9 GB) is preloaded by path before the CUDA provider loads.
- Pins are per flavor in `src/resources/catalog/` (`ONNXRUNTIME_VERSION` for cpu/directml/coreml: the last release with
  a DirectML package; `ONNXRUNTIME_CUDA_VERSION` for cuda; `DIRECTML_VERSION`; `CUDNN_VERSION`, which must stay < 9.11
  while the CUDA 12 lane covers Pascal, a test checks it). Which compute capabilities each ORT CUDA build has kernels for:
  `catalog::ORT_CUDA_BUILDS` (by OS and version).
- ORT sources (github.com/microsoft/onnxruntime answered 404 from 2026-11-18 and answers again by 2026-12-14; the pins
  stay on NuGet and the CUDA 12 feed): cpu/coreml/directml are nuget.org packages
  (`Microsoft.ML.OnnxRuntime[.DirectML]`, `Microsoft.AI.DirectML`); cuda is `Microsoft.ML.OnnxRuntime.Gpu.{Windows,
  Linux}` from Microsoft's `onnxruntime-cuda-12` Azure DevOps feed (`catalog::ORT_CUDA12_FEED`; nuget.org's GPU
  packages are CUDA 13, no Pascal), which 303-redirects to signed `vsblob.vsassets.io` URLs kept out of logs and state.
  `Layout::NugetOrt` keeps only the target's `runtimes/<rid>/native/`. Pins verified: Microsoft author signature,
  content hash, Authenticode on the Windows DLLs (the feed has no nuget.org countersignature or owner record). A feed
  package can be built from another commit than the release tag (1.32.0: 48bf328, the tag fab30a4): compare the
  nuspec `Commit` with the tag when bumping and say it in the `ORT_CUDA_BUILDS` row.
- The `ort` crate is built without an `api-NN` feature, so any ORT 1.17+ library loads; never add one above the
  oldest pinned flavor.
- Updates: an outdated runtime is updated in place, or, while a process has it loaded, staged as
  `<parent>/.<name>.pending` and swapped in by the next process before it loads (`manager::in_use`: every loader holds a
  shared lock on `.<name>.in-use`; covers OpenVINO, ORT flavors and `cuda-libs`). A pin bump reaches existing installs
  (OpenVINO and cuda-libs record their version; the old one stays usable; a large one without `allow_large_downloads` is
  only offered); a catalog model whose manifest names another version is re-downloaded; a model without a manifest stays.
  A folder is replaced as a whole only when `manager::exclusively_ours` (our manifest, not `merged`, nothing else in
  it); an install into a folder holding other files (`--dir`, `--dest`) is merged file by file and marked `merged`.

**On-demand resources.** Pins, URLs, SHA-256 and sizes of everything downloadable live in `src/resources/catalog/`;
change them only in reviewed commits. The service downloads what config + hardware need at startup (`auto_download`,
default true; `allow_large_downloads`, default false, gates > 500 MB; `download_dir`, default the exe dir).

**Model export** (`src/resources/export/`, the only code that runs downloaded programs; user-triggered only, never by
`auto_download`): `tool:uv` + hashed `scripts/model-export/locks/*.txt` (regenerate with `gen_locks.sh` /
`gen_train_locks.sh`) + the embedded `scripts/export_model.py`, all under `<data root>/tools/`.
- The lock scripts keep one global `--exclude-newer`; a bumped package gets its own later cutoff through
  `EXCLUDE_NEWER_PACKAGES` (`--exclude-newer-package`), so nothing else moves.
- Removing the toolchain or `train-env` holds `tools/.train.lock` and `tools/.model-export.lock` (`hold_tools`; refused
  with `ToolsBusy` while either is held, in any process) and never deletes a lock file. A venv whose `pyvenv.cfg` home
  is gone is not ready (rebuilt).
- Recipes (`catalog::ExportRecipe`): Ultralytics YOLOv8/9/10/11/12/26 (AGPL-3.0), RF-DETR L, DEIMv2 (code pinned to
  the last Apache-2.0 commit; marked non-commercial, the upstream licence now covers the weights), MegaDetector v6, the
  ExDark RF-DETRs. Static-shape ONNX checked against PyTorch with ONNX Runtime, stamped with `COREML_CACHE_KEY` (ORT's
  CoreML cache is otherwise keyed by path).
- A manifest of another exporter version = "needs export" (not loaded), except one listed in
  `catalog::EARLIER_EXPORTERS`. `catalog::F32_MODELS` overflow f16: OpenVINO compiles them in f32 on CPU and GPU.
- Transformers exports (RT-DETRv2, D-FINE, RF-DETR) hold no float64 (`export_model.py::check_no_float64` fails the
  export): ORT 1.24.4 (cpu/directml/coreml) has no float64 `Cos`. D-FINE's float64 encoder position embedding is baked
  in as a float32 constant during the trace (`train_model.py::baked_position_embeddings`); training is unchanged.
- By hand: `uv venv --python 3.11 .venv && uv pip install --require-hashes --no-deps --only-binary :all: --torch-backend
  cpu -r scripts/model-export/locks/torch-cpu-index.txt` (macOS: `locks/macos-arm64.txt`, no `--torch-backend`) plus
  `openvino==<OPENVINO_VERSION>`, then `.venv/bin/python scripts/export_model.py --name yolo26s` (Windows: `.venv/Scripts/python.exe`).

**Device spec** (`device` in config / model entry, `--device`): `auto` (default), `openvino:gpu[.N]`, `openvino:cpu`,
`openvino:npu`, `ort:cuda[:N]`, `ort:tensorrt[:N]`, `ort:directml[:N]`, `ort:coreml`, `ort:cpu`; legacy `GPU`/`GPU.N`/`CPU`
mean `openvino:*`. The `auto` ranking (discrete GPUs by VRAM, then integrated, CoreML, CPU last; CUDA skipped for a GPU the
build has no kernels for) is in docs/guides/devices.md "Hardware and device selection". A model with results in `benchmark.json`
orders its `auto` devices by measured speed. NPU is never auto. ORT needs `.onnx` files. `OrtProbe.version` is the
loaded library's version (the resolver's hypothetical probe carries the version the plan installs).
- CPU inference uses all physical cores but one (`backend/cpu_threads.rs`); ORT thread pools do not spin; benchmarks of
  CPU devices and training helpers run below normal priority (`backend/priority.rs`).
- Windows CPUs with AMX but no AMX-FP16 get `ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16` unless set (OpenVINO's AMX kernels
  raise #UD there; `backend/cpu_isa.rs`). RT-DETR runs on CoreML only with every input dim pinned (a dynamic batch dim
  aborts MPSGraph).

## Architecture

- **Layout.** Large modules are directories split by concern (`benchmark/`, `server/`, `resources/`, `training/`,
  `collect/labels/`, `backend/onnx_rewrite/`, `worker/`, ...).

- **HTTP** (`src/server.rs` + `src/server/`): axum on a 2-thread tokio runtime (`runner.rs`); fs-heavy handlers run in
  `server::blocking`. Routes are listed per area (`routes()` in `server/train/`, `review.rs`, `refine/`,
  `benchmark/`; the core lists in `server.rs`). URL rule: a route that is not a page (JSON, an image, a zip) is under
  `/v1/`; a page's form posts are under the page (`<page>/<action>`); no aliases (moved URLs answer 404, `MOVED` /
  `DROPPED` in `server.rs` tests). The listener is bound once per process (`bind` + `serve_on`) and serves `Shared`, the swappable
  current `AppState`, so it survives generation restarts. Shared route helpers (one way each; never a local copy): `server/answer.rs`
  (`json_fail` `{success,message}` for page routes, `json_error` `{success,message,error}` for core refusals,
  `Refused`/`Answer` (`into_parts` / `status` for an HTML or `json_error` answer), `json_body`, `body_bytes`),
  `server/form.rs` (`parse`, `value`, `field`, `all`, `num`, `truthy`, `checked`; `field_in` / `checked_in` for maps;
  `rejected` / `missing`: the one 400 wording for an unreadable form or query and for a missing field; values are
  trimmed), `server::wants_html` / `wants_json` (every Accept header, any case, parameters ignored, wildcards match
  nothing; without Accept a `wants_html` route answers JSON and a `wants_json` route the page), `server/walk_cache.rs`
  (the refine walks' `WalkCache`, one `static CACHE` per card), `review::folder_unavailable` (the one 503
  `folder_missing` answer); config entries by name through `Config::model*` / `ModelConfig::key` (pass raw names:
  `normalize_name` is not idempotent).
  - Blue Iris calls `POST /v1/vision/detection` (default model), `POST /v1/vision/custom/{model}`,
    `POST /v1/vision/custom/list`. Responses use `api.rs` structs (camelCase; `Prediction` snake_case), byte-compatible
    with CodeProject.AI (see Conventions).
  - Overload: a process-wide in-flight cap answers 503 (`metrics.rs`, `requests_rejected_total`; overload 503s drain the
    upload, `OVERLOAD_DRAINS`); uploads still arriving have a 10 s deadline, a per-address read limit
    (`BODY_READS_PER_PEER`, never a cap on one Blue Iris's total requests) and a shared byte budget
    (`server/body_budget.rs`). While two or more clients contend, in-flight and body-read slots are fair-shared
    (`metrics::fair_share_allows`; a client = `metrics::peer_group`: every loopback address is one, IPv6 by /64): below
    `limit/(contenders+1)` a client takes any free slot, the last free slot is kept for another client refused within
    `CONTENTION_WINDOW`, holders asking for nothing reserve nothing (`reason="fair_share"`). Decoded frames kept past
    preprocessing (`worker::frames::Kept`) are charged to `FRAMES` (1 GiB); a frame without room is answered without
    save, night routing or verify, warned only when one of those needed it. `GET /v1/status` is readiness (200/503; Docker HEALTHCHECK, systemd `Type=notify` +
    watchdog via `sdnotify.rs`). Every connection has a 30 s write-stall deadline below TLS and signed-in / login
    routes a 30 s body idle deadline (`server/deadline.rs`).

- **Network, TLS and sign-in** (security boundary; user view in docs/guides/network-and-accounts.md "HTTPS", "Local network only", "Accounts",
  "Signing in").
  - Only the local network is answered (`server/network.rs`, pure `verdict` over a `Lan` snapshot): loopback and this
    machine's own addresses, link-local, the subnets of this machine's up adapters that lie wholly inside
    `PRIVATE_RANGES` (RFC 1918, `fc00::/7`; any other subnet goes to `Lan::skipped`, logged once with its
    `allowed_networks` entry), plus config-file-only `allowed_networks`; never wider than the private ranges plus
    that list (own addresses aside). Every default gateway (IPv4 and IPv6, `fe80::` included) is refused after the
    own-address check and before the link-local allow, unless `allowed_networks` lists it exactly (/32 or /128).
    The table: `netdev` through `server/network/lan.rs`, an `ArcSwap` snapshot the `bop-lan` thread re-reads every
    30 s and on a refusal a fresh read could change (`reread_could_help`: private, ULA, link-local, never gateways),
    at most once per 5 s; a panicking read keeps the last table. The read starts first in a run
    (`server::start_network`) and is waited for before serving (at most 10 s, failing closed). Under
    `BOP_IN_CONTAINER=1` (`deploy/docker-entrypoint.sh`) the plain private ranges apply, no gateway refusal. Closed
    at accept by `guard::admit`, else 403 from the outermost middleware `guard::network_rule` (never drained);
    refusals name the exact `allowed_networks` entry. Forwarding headers (the one list in `guard::proxy_header`)
    can only refuse.
  - Detection API: config-file-only `detection_clients` (`"this machine"`, the default: loopback plus this machine's
    own addresses; `"lan"`; or IPs/CIDRs; `lan` in a container) gates the open `/v1/vision/*` routes
    (`server/network/clients.rs::gate`, innermost, after `plain_gate` and `open_post`; no sessions, no in-flight
    slot). A refused upload is drained by `detect::drain_refused`, then answered with a CodeProject.AI-shaped 403;
    ERROR once per new peer (5 s throttle), repeats at most once a minute per kind; Home lists refused peers with
    their config line (least-refused evicted first; never a forwarded address). No page links to `/v1/vision/*`;
    the Test page uses the signed-in `POST /v1/test/detect` (same handlers).
  - Two listeners (`server/listen.rs`), one router, marked `Transport::{Plain,Tls}` (none = plain): plain HTTP on `port`
    (startup error, `/v1/status`, `READY=1` and the Windows service's Running follow it) and HTTPS on `https_port`
    (retried every 30 s while its port or certificate fails; bound port in `Shared::https_port`). At accept:
    `guard::admit`, then connection caps, then the TLS handshake (10 s) in the connection task.
  - Plain serves `open_routes` only (`server::plain_gate`: browser GET/HEAD 308 to HTTPS, foreign host 403, HTTPS down
    503, a non-browser GET/HEAD `/` 200 JSON (Blue Iris's online check, `blue_iris_root`; a 403 there shows "AI is
    offline"), else 403 JSON; `Authorization` there is refused uncounted, an open-path upload drained by `detect::drain_refused`; `guard::legacy_cookie` clears `bop_admin`; no HSTS).
    Every redirect target goes through `safe_next` (a refused non-GET's `next` is its same-host `Referer`,
    `guard::referer_on_host`). Icons and the manifest stay open routes: browsers fetch them without cookies.
  - Everything else is HTTPS and signed in, every address alike (`admin_only` -> `auth::authenticate`): a
    `__Host-bop_session` cookie or `Authorization: Bearer <API token>` (`admin_token.rs`, read per check, own
    per-address `admin_failures` bucket, no /64 tier); the metrics token (`auth/metrics-token`, `admin-token --metrics`)
    passes only on exactly `GET|HEAD /prometheus` (`auth::Scope::Metrics`), elsewhere it is a wrong token. `X-Prism-Poll: 1` (or the `__Host-bop_poll` cookie) marks a poll that leaves the idle
    clock alone. `users.json` missing -> browsers 303 `/setup`; broken -> 503, never setup. Unauthenticated answers are
    `no-store`; HTML pages get the user name at `<!--bop:user-->` and the zone at `<html data-tz="<!--bop:tz-->">`
    (`auth::personalize`; the outermost `auth::fill_zone` fills the zone on pages without a session).
  - Routes answer only under an IP address, `localhost` or an `allowed_hosts` name (`guard::foreign_host`, DNS
    rebinding; `GET /v1/config` is open and applies the Host check and sign-in itself). CSRF on TLS: `Origin`/`Referer`
    must be `https://<Host>`, `Sec-Fetch-Site: same-site` refused. `direct_local` (loopback, no forwarding header) is
    only an extra condition, for `/v1/fs/pick` and token rotation.
  - `/login`, `/logout`, `/setup` (`login_routes`): per-address `FailureLimit::reserve` before hashing, lockout decided
    with in-flight attempts counted as failures (`accounts::process::Attempts`), a `Logins` permit, the result written
    after the answer (`auth::record_later`), a new session id each time. The IPv6 /64 tier keeps `NET_RETAIN` (16) failures and refuses at
    `NET_MAX_FAILURES` (10) from `NET_MIN_ADDRESSES` (4) addresses; fe80 is per address. Hashing: one address holds at
    most all permits but one; an attempt over its share waits its turn within `hash_wait` (`Logins::acquire`). Lockout
    only waits (doubling to 15 min from 20 in a row; never disabled, a deliberate departure from SP 800-63B-4; a legacy
    `disabled` loads as a wait); the stored count stops at `lockout::MAX_STORED_FAILURES` (99) so earlier builds never
    disable; a trusted device skips the wait until `DEVICE_FAILURE_BUDGET` (10) failures, in-flight included
    (`Attempts`). The Config page's Accounts tab
    (`server/accounts.rs`) re-checks the current password through the same path (`server::accounts::reauth`; wrong =
    403, never 401; the API token is refused).
  - Accounts (`src/accounts/`): `auth/users.json` fails closed (only a missing file is setup mode), Argon2id behind a
    hashing semaphore, every `auth/` read-modify-write under `auth/.lock` and never while hashing. Sessions and device
    cookies (`accounts/sessions.rs`, `devices.rs`, `cookies.rs`) store only SHA-256 of their ids; a new account
    starts at a random `generation` and a device stores its account's `created` (compared by equality), so a re-created
    name inherits no session or device trust; `Auth::flush` prunes both for removed accounts. One `accounts::Auth`
    and one `Logins` per process (`runner`), flushed at shutdown.
  - Every auth file (accounts, sessions, devices, setup code, API token) is under `Auth::data_root()`, the start's data
    root, never `running()` (a generation restart that changes `download_dir` only warns).
  - TLS (`tls.rs`): self-signed ECDSA P-256 in `<data root>/auth/tls/` (`private_dir.rs`: 0700/0600, protected DACL;
    an `auth` or `auth/tls` that is any reparse point (cloud-file placeholders too) is refused, `refuse_link`),
    stable, renewed under 30 days left, reloaded on file change; own `tls_cert_path`/`tls_key_path` are config-file only
    and never written. `tls::pinned_client` (reqwest pinned to the cert's SHA-256) serves the CLI's `diagnostics`, the
    load test and `tests/common`'s `admin_client`. No page shows the fingerprint (it would prove nothing).
  - `allow_remote_admin` is retired (read, `skip_serializing`, warned; true at start = one token rotation, marker
    `auth/.token-rotated-v1`).
  - Unit tests: `test_util::from_peer` adds `Transport::Tls` and the seeded `TEST_SESSION` (`seed_tester`, temp data
    roots only) unless `anonymous` / `plain` / `bearer` / `as_peer(PUBLIC)`.

- **Registry and workers** (`src/registry.rs`, `src/worker/`, `startup.rs`, `supervisor.rs`).
  - The registry loads every enabled model through shared `Runtimes` (one OpenVINO `Core`, one ORT library), in config
    order, one compile at a time; each model gets its own worker thread and bounded crossbeam channel. `startup.rs`
    tracks Initializing/Ready/Failed so HTTP serves while models compile.
  - A reload or restart loads the replacement beside the old worker, which serves until it is Ready (`Slots::pending`,
    `finish_replacement`); a memory failure retires the old worker and tries again (`LoadFailure` in
    `backend/plan.rs`, `make_room`). A Failed or stuck model is retired first. A model on a fallback after a memory or
    device-lost failure retries the better candidate (`retry_better`). `worker/reap.rs` frees abandoned backends.
  - Health: inference that never returns -> Failed("inference stuck ...") (`worker::watch::collect_watched`); repeated
    errors or all-zero/NaN outputs (a reset GPU) -> Failed("inference broken ...") (`note_health` in `worker/run.rs`);
    the generation's `supervisor` reloads models that failed while serving, with a doubling backoff. A warm-up past
    `worker::run::WARMUP_TIMEOUT` abandons that device (backend leaked, next candidate tried); a device a reaper
    still waits on is skipped and its upgrade tries held until the reaper ends (`worker::reap::hung_device`).
  - Logs: per-request debug line (`model/device/request_id/inference_ms/process_ms/round_trip_ms`) and an
    `X-Request-Id` header; `log_format: text|json` (file appender only); `cli::log_files` caps size and age, today's
    file never deleted (errors pass a capped day up to a reserve; `fileLogCapped`; the day a lasting fault began is
    kept first). A line a lasting fault repeats per request / frame / connection goes through its own
    `logthrottle::Throttle` (never one shared by unrelated lines, never a map keyed by client text). The Windows
    Event Log layer passes ERROR always, INFO/WARN once per call site per 10 s. Error messages state what happened,
    the likely cause and the next action.
  - Idle: background threads wait with `sync::nap` (parks; a token or parent cancel wakes it), never in short
    steps that only look at a token; documented intervals stay. Long in-process job work uses
    `parallel::Spawned::Background`.

- **Child processes and stopping** (`children.rs`, `backend/process.rs`, `command.rs`, `runner.rs` "Stopping").
  - Every child (export, training, auto-label, import, uv, video decode, the native file dialog) starts through
    `backend::process::prepare` (own process group; Linux `PR_SET_PDEATHSIG`; Windows: suspended, joined to a
    kill-on-close Job, resumed) and is recorded in `<data root>/.children.json` (pid, start time, exe, owner). Python
    scripts get a stdin pipe + `BOP_PARENT_PIPE=1`; `watch_parent()` kills their group on EOF
    (`scripts/ci/test_parent_watch.py`). A `Tree` dropped unreaped kills its group.
  - A start (and `fetch` / the job-running `train` commands, before taking a lock) sweeps orphans: only entries whose
    owner is dead and whose pid, start time and exe all match are killed (`children::decide`).
  - Short helper programs (port holder, service control, system info) run through `command` (output drained and
    capped, group stopped at the deadline).
  - Stop: one timeline from t0 (`runner::stop`), every bound measured from t0; hard bound `SHUTDOWN_DEADLINE` (60 s),
    then recorded child trees killed and the log flushed. Service managers wait `SERVICE_MANAGER_STOP` (75 s: systemd,
    launchd, compose, the Windows preshutdown timeout set by `install_service.ps1` and the MSI); a test reads the files.
  - Writes: `fsx::write_atomic` (unique `.<name>.<hex>.tmp`, fsync, keeps the mode; the sweep removes crash temps after
    1 h), `fsx::lock_wait`, `fsx::is_windows_reserved` for on-disk names built from user input.

- **Backend** (`src/backend/`, the only place `unsafe` is allowed): runtimes behind a `Backend` enum
  (`OpenVino | Ort`). OpenVINO wrapper (properties CACHE_DIR, f16 on GPU and the GPU hint: the hardware profile's choice
  or `performance_hint`, LATENCY by default on an integrated GPU, THROUGHPUT on Arc; cache dir
  `<cache>/openvino-<device>-<prec>/<stem>-<key16>/`, one per model file with its `model.txt`, TensorRT likewise in
  `tensorrt/`, the CPU cache hash ignores precision; `LoadRequest::no_cache` also turns off ORT's TensorRT/CoreML
  caches); `ort.rs` holds all `ort` crate calls (its crate-free rules: dependency checks, env switches, shape
  pinning in `ort_plan.rs`); `pdh.rs` owns the Windows PDH query handles; `spec.rs` parses device specs; `detect.rs` finds GPUs (DXGI / sysfs / Apple); `select.rs` builds the ranked, pure `DeviceOption`
  list and the `auto` pick; `plan.rs` turns it into per-model load candidates (compile + warm-up, falling down the list,
  CPU last); `vram.rs` reads free GPU memory live (NVML / DXGI / amdgpu sysfs, never a CUDA context); `memory.rs` the
  commit charge.
  - `onnx_rewrite/`: `ort:coreml` loads a cached copy without HardSigmoid/HardSwish/opset<13 Split (protobuf
    wire-level, `cache/coreml/`, `BOP_COREML_REWRITE=0` off).
  - Command line load guard (`load_guard.rs`; docs/guides/network-and-accounts.md "Commands run as administrator or root"):
    - Every CLI command has a `Class` (NoRuntime / LoadsRuntime / RunsTools / both; `cli::command_class` is exhaustive,
      no wildcard; the console server is both; the service exe installs none). Only NoRuntime latches: a runtime load
      or tool start there (`libs::prepare_environment`, `open_path`, the CUDA probes, `preload_cuda_libs`,
      `OrtRuntime::new`, export `Tree::spawn`) is an internal error naming the command. A command that loads no
      runtime finds system CUDA by its files (`resolve::system_cuda`).
    - Elevated runs (Windows TokenElevation or SYSTEM, Unix euid 0, Docker user 0) preflight their folders
      (`cli::preflight_config` + `guard_preflight`, the server's `--openvino-dir` / `--onnxruntime-dir` too) and every
      choke point admits again. Admitted = changeable only by Administrators, SYSTEM, TrustedInstaller and this account
      (`acl::admin_only_writers`; Unix: root or the user, no group/other write, sticky and `SUDO_UID` ancestors
      allowed); a link above is judged by its own DACL (inherit-only entries skipped); a drive root above
      is judged without DELETE (`acl::ROOT_REPLACE_BITS`, `is_drive_root`: Windows never deletes or renames one). `Depth::Tree` for runtime
      folders, `tools` and a retry's `<run>/work`; `Depth::Files` for system CUDA folders (the entries directly inside,
      a link judged at its target); `Depth::Shallow` for the training folder, a tool's cwd and one library. A missing
      path is judged by the folder it would be made in; only AdminOnly verdicts are cached (`forget`). Refusals fail
      the run (`load_guard::refusals()`).
    - An elevated run also pins the finder's `openvino_c` (`pin_openvino_c`), admits `cuda-libs` before `PATH` /
      `AddDllDirectory`, swaps in no staged update and settles no set-aside install nor takes a download lock for one
      (`manager::before_load`, `leftovers::recover_missing` / `settle_set_aside`), and reads no compiled-model cache
      (`load_guard::no_cache`). System CUDA comes from the PATH it started with plus `CUDA_PATH` (never the Windows
      folder, System32, SysWOW64 or Sysnative, `libs::without_system_folders`; a relative `CUDA_PATH` names nothing):
      a found folder that fails is skipped with one warning (`load_guard::passes`, records nothing; none left = not
      found), only a named one (`CUDA_PATH` / `CUDA_HOME`, the ORT dir, `cuda-libs`) is refused; a folder that passes
      goes first on the PATH. The TensorRT presence check uses the same search (`libs::cuda_search_dirs_here`).
    - Windows: an elevated run that loads or starts something has a PATH of System32, the Windows folder, Wbem,
      Windows PowerShell and admitted folders; its tools get the system folders only (`libs::child_path`); NoRuntime
      commands keep theirs (`load_guard::uses_none`). Hosted CI runners are elevated, so the Windows smoke runs its
      runtimes from `C:\Program Files\bop-ci`.

- **Model families** (`src/model/`): `yolo26` (YOLO26/YOLOv10 end-to-end `[1,300,6]`), `yolo5` (`[1,N,5+C]` + NMS), `yolo8`
  (YOLOv8/9/11/12 `[1,4+C,A]` + NMS), `detr` (D-FINE, RT-DETRv2 trained here: `pixel_values` -> `logits/pred_boxes`), `rfdetr`
  (same ports, ImageNet-normalized), `rtdetr` (RT-DETRv2, DEIMv2: `images` + i64 `orig_target_sizes`; `labels/boxes/scores`),
  `auto` (picked from the output shapes).
  - Preprocess: letterbox (YOLO) or stretch (DETRs) to the model's input size, RGB f32 0..1, CHW. Static input dims win;
    dynamic ones use `model::dynamic_input_size` (catalog hint, HF `preprocessor_config.json`, RF-DETR 560, else 640).
  - `model/name.rs` (`normalize_name`) and `model/coco.rs` (`coco_class`, `same_class`, `map_label`) are std-only leaves;
    parity tests cover `scripts/autolabel.py`, `train_model.py` (one extra alias on purpose), `export_model.py` and
    `assets/coco_classes.yaml`.

- **Night / IR and verify** (docs/NIGHT_IR.md).
  - `image_stats.rs` gives each request a `Scene` (day|night|ir, computed in `prep.rs` after decode); `model/filters.rs`
    (night / per-label thresholds, aspect, min area, overlap suppression; all default off, applied in
    `worker::run::finish` before `to_predictions`); `static_memory.rs` (per-camera static-box suppression);
    `model/enhance.rs` (`preprocess` / `night_preprocess`; the kept frame is always the original).
  - `night_model` routes night/IR frames, decoded, to another model's worker (`WorkItem::DetectDecoded`, weak
    `worker::Peers`; never re-forwarded; falls back to itself); `night_threshold` keeps the model and replaces its
    threshold (`LiveSettings::threshold_for_scene`).
  - `verify` (`src/verify.rs` pure decision, `worker/verify.rs` per-worker lane): night person candidates re-checked by
    another model, fail-open, never blocks the inference thread; reads `VisionDetectionResponse.dropped`, never message
    text. `benchmark --variants` (`benchmark/variant.rs`) runs stats -> enhance -> filters like the service.

- **Time zone** (`src/clock.rs`, std + chrono leaf): config `timezone` (default `local`; the retired `log_timezone` is
  read, `"utc"` = unset) for log stamps, file / folder names (run ids, dataset day folders and frame stems, exports,
  reports, log files) and every time shown (pages via `PrismTime` in `assets/time.js`, CLI, reports). Stored record
  timestamps stay UTC, and so does the Blue Iris `timestampUTC`. Pure `Zone` methods (`display`, `day`, `frame_stamp`,
  ...) plus wrappers over the process-wide zone (`clock::set` / `change` / `zone`); tests use the methods and never
  assert text from the global.

- **Config** (`src/config.rs`, `config_store.rs`, `config_merge.rs`): JSON next to the exe; CLI overrides only non-default
  values and writes back. Every UI writer goes through `save_config` (last write wins).
  - Every writer of the config file holds `.<config name>.lock` beside it (`config_file::lock`, never deleted): commands
    through `config_file::edit_file` (30 s wait; writes only when the text changed), `ConfigStore::update` right after
    `writer` (3 s). Order `apply_lock` -> `writer` -> config file lock; nothing under it calls a store writer or
    `edit_file`; `check_disk` / adopt take no file lock. The "file, else default" load is `Config::load_or_default`.
  - `ConfigStore` publishes an `Arc<Published>` through `ArcSwap` (`config_read()` = one atomic load, never waits for a
    save's fsync; writers serialize on `writer`, taken after `apply_lock`, never before); `config_store::spawn_disk_watch`
    applies on-disk edits within 2 s.
  - A save applies live: per-request settings swap into workers (`LiveSettings`), structural model changes reload only
    that model (`ModelRegistry::reload_model`), runtime-level fields wait for a restart (`config_merge::pending`).
  - One-off flags (`Config::one_off_flags`) are kept out of every write (`cli::without_one_off_flags`,
    `ConfigStore::update`). `download_dir`, `onnxruntime_dir`, `openvino_dir`, `allowed_networks`, `detection_clients` and the TLS paths are
    config-file / CLI only, never web-editable (a loaded library runs with the service's rights).
  - Formats: `Config.format` (`CONFIG_FORMAT`; a later one is refused at load, by the disk check and by
    `ConfigStore::update`; format 2 moves a `max_image_pixels` of 50000000 to 24000000, logged only by
    `config::log_format_moves` from `Config::load` and the disk check; a service start locks the file only when
    something moves), `task::RECORD_FORMAT` per runs/tasks record; `collect.*` warns on unknown keys.
  - Confidence: `ModelConfig.device_thresholds` win over `confidence_threshold` for the device the model actually loaded
    on (`LiveSettings::threshold_for`, so `auto` and fallbacks follow). A config with no models is seeded with
    IPcam-general.
  - Removing models: Resources Remove also drops the model's disabled config entries (an enabled one blocks it); the
    Models card's Remove (`POST /v1/models/remove`) drops a disabled entry, then deletes its files only inside
    `models_dir`, never a catalog model or one other entries use: only `.onnx`, `.xml` + `.bin` and `.yaml` / `.yml`
    classes, never inside `config::PROTECTED_DATA_DIRS`. Web folder edits pass `config::check_folder_edit`.

- **Resources** (`src/resources/`): `catalog` (pins), `resolve` (pure needs from config + hardware + installed),
  `manager` (one download thread, Range resume, SHA-256, staging + atomic rename, `.installed.json`, `.downloads.lock`,
  backoff, `SERVICE_MAX_ATTEMPTS`; a runtime missing a listed file is not installed, `manager::install_damage`),
  `extract` (whitelist-only, nothing executed), `provision` (models wait with progress; a new runtime starts a new
  registry generation), `status` (`/v1/resources`), `commands` (`fetch`, `list-resources`), `export` (fake-able
  `CommandRunner` / `Fetcher`, one at a time, cancellable).
  - Gated downloads (SAM 3; `catalog::GATED`): `resources/hf_token.rs` finds the token (`HF_TOKEN`,
    `<data root>/tools/hf/token`, the `hf` CLI's file). The value is never logged, returned by a route or passed to
    Python (`inherited()` drops `HF_*`); the bearer goes only to huggingface.co; a 401/403 there is a typed refusal
    (`Refusal::NeedsLogin|NeedsAccess`); `without_url()` keeps signed CDN URLs out of logs and state.

- **Collector** (`src/collect/`, `collect` config, default off; docs/training/collect.md): after the reply the worker `try_send`s the
  upload + a v1 sidecar to one collector thread (buckets, per-camera rate limits (shorter `empty.night_interval` for
  night/IR) and dedup keyed by `camera@peer_group(client)` (`store::limit_key`, likewise `static_memory::memory_key`;
  the dataset folder and `camera_key` ignore the client; the sidecar `peer` is only written), dedup that most buckets skip: dHash + `blockdiff` thumbnail both must agree, `collect.dedup_mode`,
  disk guard that re-arms; atomic writes under `<data root>/dataset/<scene>/<camera>/<date>/`;
  `retention::prune_dataset`). One frame writer, `layout::write_frame` (image, sidecar, index line, all or nothing),
  shared with the footage import. `collect/reindex.rs` (`repair-index`, Rescan `repair_index`) only adds the index lines of frames with a sidecar and no line (`labels::strays` "unlisted"), under the index lock. `collect/health.rs` feeds `GET /v1/dataset`. Collect tab `/train/collect`.

- **Data safety** (applies to every writer of user data).
  - Damaged JSON stores (runs/tasks, benchmark results/history/preds) go through `json_aside`: a file that cannot be
    read is never moved or saved over; only a parse failure moves it aside (copied once when the rename fails); a
    benchmark save that would drop unreadable entries copies the whole file aside first.
  - One label write path: `labels::update` under `<dataset root>/.labels.lock` (`fs4`, CLI and service alike; a held
    lock is never given up on, only one that cannot work falls back to the process lock). A failed label write keeps the
    job's `work` and is named in its summary.
  - `runs.json` / `tasks.json` have one owner, the queue holding `<training dir>/.queue.lock` (fs4, never deleted): only
    it uses `task::load_or_move_aside` (a damaged file to `.corrupt-<time>`, an unreadable one left alone, unwritten)
    and marks busy records interrupted. Readers (`service::load_records` / `load_bare_records`, `task::load_records`)
    never rename or write and show a busy record interrupted only when the lock is free and its run's `.busy` marker is
    not Live. Runs are never dropped. JSONL reads are lossy per line and appends repair a torn tail
    (`layout::read_lines`); `layout::compact_review` and appends to `review-queue.jsonl` share `.review-queue.lock`.
  - `heldout-days.json` (review folder) only grows: one writer, `labels::heldout::update` under `.heldout-days.lock`
    (fs4, never under `.labels.lock`); a newer or damaged one refuses the export and is never moved aside.
  - Exports are built hidden, then renamed. A crashed auto-label's `proposals.jsonl` is written through the job's own
    path first (`autolabel::job::recover_crashed`; refused while the review folder is unavailable, renamed
    `.applied` once written) and kept on failure. Every `index.jsonl` writer and retention's folder removals take
    `<dataset root>/.index.lock` (`layout::append_index`, `rewrite_index`).
  - An unavailable review folder is `folder_missing`, never an empty dataset. Uninstall keeps data unless asked.

- **Review labels** (`src/collect/labels/`, `/train/review`, `assets/review.js`; formats in docs/reference/file-formats.md,
  rules in docs/training/review.md, tiers and labelers in docs/training/autolabel.md).
  - Per-frame `<stem>.labels.json` (v1), written only through `labels::update`. A save checks `revision` (409). A save whose
    body lacks `refine`, `overlap_suggestions` or `review_pick` keeps the stored value (`server::review::SentLists`); a
    present key, `[]` included, is the client's.
  - Frames with a human decision or boxes awaiting review are never pruned (`labels::is_protected`). Reopened frames
    (`disagreement` + `reviewed_at`) stay out of exports until saved or restored.
  - Ignore regions (`LabelBox::is_ignore`: `difficult` / unsure and `too_small` rejects) are out of YOLO and listed in
    `ignore.json`. `collect.size_floor` (`labels::under_floor`, JS twin `underFloor`) applies at export, in the dataset
    check's judge and at a run's input only; accepted/added labels are never rewritten for it, so a floor change is a
    re-export and held-out scores across it do not compare. Its only writer is `bulk::bulk_resolve_small` (undo
    `bulk_restore_small`).
  - Dismissals (`bulk::is_dismissal`: `auto_dismissed`, `spot_dismissed`, `size_floor`) and duplicates are no negatives:
    out of `hard_negatives.json`, `rejected_boxes` and the repeats history. `reject_reason` is an enum (unknown =
    `RejectReason::Other`, round-trips); `reason` stays provenance.
  - Unwanted classes = labels mapping to no `collect.classes` entry plus `collect.hidden_classes`: out of prefill and
    auto-label runs, not drawn; making a class unwanted rejects pending model/auto boxes on unreviewed frames only
    (`bulk::bulk_reject_unwanted`); reviewed frames change only on the user's confirmation.
  - Duplicates (`stacks.rs`, twin of the page's `dupGroups`): human boxes are never dropped; nested or partial overlaps
    go to a human (`auto=overlaps`), never a bulk action; `overlaps_checked` marks a reviewer's look
    (`ReviewRules.overlapsCheckedOnSave`).
  - Queue (`queue.rs`): `queue::build` is the reference walk for bulk actions, previews, the CLI, coverage and spots
    (uncertainty order). `GET /v1/review/next` alone defaults to Recommended (`recommend.rs`: reopened; recall need
    (`need.rs`: class×scene and camera cells vs targets, rare floor, held-out recall + per-camera catch-up from
    `labels::recall`, κ per camera, cues missed/spot/region/day/gap, one object one term, hard-negative share, held-out
    steering to `HELDOUT_FLOOR` boxes per cell over listed + `export::hash_heldout` days, no missed/gap bonus
    there) divided by (1 + event rank·P) with rare-visit expansion, in bands; uncertainty. Walk and index call the
    same `need` functions on one `Filters.steer` snapshot per request (`server::review::steer`: recall from
    runs.json and listed days from heldout-days.json, both read-only; spot table from index rows or a small folder's walk, both through `need::spot_obs`, the export's rules). `order`
    is read by `server::review::next_order` only, never `Filters::from_query`; `order=newest|oldest` sort by the sidecar time
    and are refused with `balance=`; `date_from` / `date_to` (+ optional `time_from` / `time_to`, `HH:MM`, To minute inclusive; a time without its date is 400) are filters: the frame's own time (sidecar timestamp) in the
    configured zone, never its day folder (older collectors named those in UTC); the answer's `dates` hint is the earliest / latest frame day of the scene/camera/bucket-filtered frames; followed by the bulk actions and auto-label link; random slots are off under a range); `auto=` and `balance=` keep their
    own orders. Balance weighs each camera's kept share of a class's proposals
    (`queue::proposed_labels`, `BalanceTally.precision`).
  - Random picks: in the default view only (`recommend::random_slots`) one slot in `RANDOM_EVERY` is a frame of a fixed
    hash pool (`recommend::in_pool`; nothing a model or reviewer does moves a frame in or out). The page saves
    `LabelFile.review_pick: random` on frames served as one (`ReviewRules.servedPicks`); the server drops the mark on
    a non-pool frame; an unknown value round-trips (`ReviewPick::Other`). Training scores them apart (`heldout:random`).
  - Index (`labels/index/`): only `GET /v1/review/next`, for folders of `MIN_INDEXED_FRAMES` or more, answers from it;
    it must equal `queue::build` (`index/tests.rs` `equivalence` over the filter grid; review route tests run both ways,
    `both_ways!`). `index::written` (pushed only under the label write lock) makes the next query re-read a file; `index::rescan` (Rescan folder, `POST /v1/review/rescan`) asks a full pass now (never lost, coalesced; answers carry `indexing` until its swap) and `strays::find` lists images no frame names;
    `INDEX_CEILING_BYTES`, then walking. Walks use `layout::Walker` and `crate::parallel::map_all`; label writes stay on
    one thread. Its row sizes are asserted in tests (keep them compact).
  - Repeats (`repeats.rs`), rejected spots (`spots.rs`, `triage::apply_spots`) and parked spots (`<review_dir>/spots/`,
    own mutex, never under the label write lock): docs/training/autolabel.md "Spot memory of fixed cameras". Parking a spot
    (`POST /v1/review/spots/parked`) refuses a label that never parks (`statics::may_be_static`, 400); the labels
    answer lists `parkable` (wanted classes plus this frame's box labels) for the page's Real, parked. Spots parked
    before that rule still apply until retired.
  - Server routes: `server/review.rs` (page, `next`, labels) and `server/review/` (bulk, spots, folder, export);
    handlers return `Answer` (`Refused` via `?`). The review folder is `collect.review_dir` (default `collect.dir`);
    auto-label runs follow it.
  - Page-only decisions with no Rust twin (`refineCurrent`, `suggestionKey`, `refineForSave`, `adjustingBox`,
    `ignoreOverlap`, ...) are tested in `tests/it/js_review_refine.rs`; Shift+Q looks in zoomed quarters
    (`ReviewTouch.quarterView`).

- **Overlap suggestions** (`collect/labels/overlaps.rs`, job `training/overlaps/`, `train overlaps`; docs/training/autolabel.md
  "Overlap suggestions"): assist mode only, because a blind test of automatic drops removed a real object 13 of 99
  times. **Only ever writes `LabelFile.overlap_suggestions`** (`overlaps::apply` under `labels::update`; no box state,
  status, `reviewed_at` or `overlaps_checked`). The page's `e` (`acceptOverlap`, twin `overlaps::accept`) rejects as
  `Duplicate` and never leaves the object without a box; `r` ignores it for this visit only (`ReviewRules.ignoreOverlap`,
  page state, nothing saved). Ported from `scripts/research/eval_overlaps.py`, which was never
  committed: `tests/data/overlaps_parity.json` is frozen and cannot be regenerated, so a difference is a change in the
  code, never a reason to edit the fixture.

- **Dataset check / Refine** (`src/training/refine/`, `train refine`, Refine tab; docs/training/dataset-check.md "Dataset check
  (cross-check)", "Quick check with a model", "Closer look at loose labels", "Refine tab"; field format
  docs/reference/file-formats.md).
  - Fold models that never saw a camera day judge its reviewed frames (`refine/judge.rs`, pure, constants documented in
    docs/training/dataset-check.md); a quick check (`--with-model`, `refine/quick.rs`) judges with a trained model the frames it never
    trained or validated on, refused rather than guessed when that cannot be proven (`quick::seen_of`,
    `quick::check_weights`).
  - **Writes only `LabelFile.refine`** (`collect/labels/refine.rs`, pure) through `refine::apply` under
    `labels::update`; answered suggestions and other kinds are kept, an unchanged result leaves the file untouched. At most
    `refine::MAX_SUGGESTIONS`, strongest first: bands relabel > add > verify > tighten (what costs a model most per
    error), then score.
  - Fold safety: `check_unseen` hard-fails when a fold frame is in the fold model's train/valid lists (by name and by
    `image_sources.json`). Fold training registers and benchmarks nothing (`NoHooks`); the check holds the training lock
    from after the selection to the last fold's write. `tighten` comes only from the closer look (`refine/tighten.rs`).
  - `refine::live` decides staleness at read time; `accept` / `dismiss` are pure; JS twins `liveRefine` / `acceptRefine`
    / `dismissRefine` in `assets/review-rules.js`, and `refine::live_json` key for key, are parity-tested in
    `tests/it/js_rules.rs`.
  - Reports: `<review folder>/refine/report.json` (full) and `refine/report-quick.json` (quick); neither replaces the
    other; a newer format is "newer", never "damaged". Server: `server/refine/` (`mod.rs`, `spots.rs`,
    `floor.rs`, `coverage.rs`); pure page sentences in `globalThis.RefineFloor` (`assets/train-refine.js`,
    node-tested).

- **Train area** (`server/train/`, `templates/train/`, `assets/train-area.js`; docs/training/README.md "Train area"):
  nine tabs `/train/{collect,import,autolabel,review,refine,dataset,train,models,jobs}`, each a side-rail item; a tab's
  form posts are under it (`/train/<tab>/<action>`). Every tab includes `templates/train/head.html` (sr-only h1, the
  strip, train-area.js). The rail names `/train/models` "Trained models" (Review's narrow rail "Trained",
  `page::shortened`). The strip shows counts and one "Suggested next" line, hidden on the page it links to, on Jobs
  for a job, on Review, and for the model steps (`benchmark_model`, `use_model`) on Collect, Import, Auto-label and
  Refine (`TrainArea.nextShown`). `GET /v1/train/summary` + `train::next_step` fill the strip and
  the rail's badges and never wait for a walk (`queue::tally` on its own thread, a stale answer served while it walks;
  the rail's `?rail=1` ask off the Train tabs starts a walk at most every `RAIL_GAP` (5 min), also past `keep_for` or a
  rescan; `job.state` running|paused|queued, `jobs` counted from the Jobs tab's own list (`jobs::view`, memory only);
  the check steps' counts come from `server::refine::open_cached`, never waited for). Counts: one definition per word
  (docs/training/README.md "Counts"): collected = the dataset index count; to review = `Tally.queued_to_review` (Review's
  default Remaining plus frames whose details file does not read; a test pins it); `frames_not_sent` = unreviewed,
  never queued. A changed meaning gets a new JSON key, never an old key repurposed. `train::next_step` continues past
  training: `benchmark_model` (the only step that leaves the area; `benchmark.json` names cached per file stamp,
  `BENCHMARKED`), then `use_model` (`/train/models#run-<id>`, which opens that run's Details); GET /train never leaves the
  area (`entry_link`). Jobs tab: `server/train/jobs.rs`, `runs/history.rs` (`HistoryFilter` from `?kind=&failed=`,
  kept through job actions, applied on change; busy jobs first, never cut, then the newest `HISTORY_SHOWN` (25)
  finished ones, `shown=<n>` / `all=1` for more; a finished job is one line (`span.tr-done-head`, ellipsis) until its
  More opens; `LastLine` / `last_line_with`: the one Last line Import, Auto-label and Train show; disk use
  measured for failed or cancelled runs only), `training/eta.rs` (`JobClock`, memory only). The Jobs list is polled on
  the Jobs tab (riding the history's chain through `TrainArea.ride` while it follows a job) and, off it, only by a Last
  line naming a busy job. Import / Auto-label / Train / Models / Jobs have one template struct each over the shared
  `TrainPage` (`server/train/runs/view.rs::tab_view`; each builds only what its tab shows) and load one script each
  (`assets/train-{import,autolabel,train,models,jobs}.js`) over `TrainArea` (`train-area.js`: form helpers,
  `jobs(query)`, `latest(delay)` (latest wins + debounce), the Jobs card's `follow` poll, `here(loc)` (a reload keeps a
  tab's own query, never a POST address), pure `lastLine` / `importLine` / `refineLine` / `trainLine` for the bars;
  `tests/it/js_training.rs`). Models: one row per run (`CurrentDefault` line above, which names a disabled default and, for
  a default with no `benchmark.json` result, its earlier runs in History: `HISTORY_RUNS`, counted by History's loader),
  a fixed-layout table while its box is at least 40rem wide (container query `tr-results`), cards below; it never
  scrolls sideways, so an open Details row is never cut.

- **Training** (`src/training/`, `scripts/train_model.py`; docs/training/train.md): user-triggered only; `capability` gates by
  GPU (CUDA lanes by compute capability + driver, MPS on Apple); a separate `tools/train-env` from
  `scripts/model-export/locks/train-*.txt`; families YOLO26/11/v8, RF-DETR, RT-DETRv2, D-FINE.
  - Prepared image names: one rule, `dataset::names` (`image_name` cuts only the stem to fit 120 bytes, label
    stem from the same helper; readers also try `legacy_spelling`, the old whole-name cut).
  - Dataset assembly (`training/dataset.rs`, `dataset/`): held-out chosen from all review frames before the scene filter
    (`heldout_fingerprint`; random picks never in it), validation as whole camera days (`dataset/valid.rs`), ignore
    mode (`dataset::IgnoreMode`), static cap (`collect/labels/statics.rs`, pure: persons and animals never form spots),
    parked cap, opt-in balancing, size-floor restore at the run's input. `training/preflight.rs` is the one report
    behind the page, `balance-preview` and `train prepare --dry-run`. Listed held-out days (`Options.frozen_heldout`)
    are held out even from an older export's train split; validation adds whole days up to `VALID_CLASS_FLOORS`.
  - One convergence rule for every trainer: `Convergence` in `train_model.py`, Rust twin `progress::convergence_run`,
    parity-tested. `RunSettings` records what changes results (ignore mode, negative share, static cap) and
    `compare.rs` warns on mixed values.
  - Ownership: a queue that finds `.queue.lock` held is a guest (records read-only, every job and removal refused;
    the server's queue retries on each read through `refresh`); the CLI's job commands (`start_owner`) refuse while the
    service owns the folder, `train list` only reads. A run holds `<run dir>.busy` (`storage::busy`) for its whole
    training; Remove with files, Retry export and the Storage card's Remove export refuse while it is Live
    (`service::run_in_use`). `TrainingService::while_idle` (holds `admit`, which every enqueue takes first) runs
    remove-env, the training-folder move and SAM 3 Remove with no job queued under them.
  - Protection: a failed run keeps `work`'s checkpoints (scratch in `job::FAILED_RUN_SCRATCH` goes once the trainer
    is reaped; a shutdown keeps all) (`training/retry.rs`, `train retry-export`; training itself does not resume);
    an OOM never restarts a run whose checkpoint is kept (3 finished epochs or training ended); an early GPU OOM
    retries at half the batch, a host OOM halves the loader workers, never the batch (`training::workers_for`; the
    rule is pure `job/attempt.rs::next_attempt`, stages in `job/stages.rs`); `check_disk` refuses up front.
  - Worker count: `training::workers::learned` (pure) adjusts the automatic count from past runs' `RunRecord.resources`.
  - Model switch (`training/switch.rs`): Revert swaps `previous_default` (one level); a verifier is replaced only when
    named (`replace_verifier`); `Hooks::baseline` benchmarks into the run folder, never `benchmark.json`.
  - Jobs: import, auto-label, overlaps and refine are `task::Task`s on the one-at-a-time queue, recorded in
    `<training dir>/tasks.json` beside `runs.json`. A running job pauses / resumes (`PausableRunner`); paused time does
    not count toward timeouts. Epoch history is `<run dir>/history.jsonl`; readers that draw no charts use
    `TrainingService::records` (runs without history).

- **Import and auto-label** (`training/import/`, `training/autolabel/`; docs/training/import.md,
  "Auto-label"): import selects frames by scene change + dHash + SigLIP k-center, licence confirmed, free-space checked.
  Auto-label proposes pending `auto` boxes (MM-Grounding-DINO + RF-DETR L, VLM / SigLIP checks); a VLM no ranks, never
  hides.
  - Reruns (`triage::apply_labelers`) decide under the write lock by the frame's status at write time: reviewed frames
    only get votes and gated missing objects (a check that never ran is no evidence), confirmed-empty and skipped frames
    only votes and the marker. `--with-model --missing-only` (`triage::apply_missing`) skips frames the model trained
    on. Undo: `bulk::bulk_restore_reopened`.
  - SAM 3 (opt-in, gated, `catalog/autolabel.rs`) takes gdino's seat; nothing here claims it is better (its full
    evaluation has not run). **SAM 3 boxes never triage `accept`** (`ACCEPT_SCORE` was tuned for gdino + RF-DETR and a
    bulk accept reaches exports), are never dismissed by tier or spot. Access UI: `server/train/sam3_access.rs`.
  - Tiers (`triage::tier`, constants in `triage.rs`): dismissed boxes are `state: rejected` with a dismissal reason;
    `labels::needs_decision` refuses a save that would turn a flagged box into a label.

- **Storage and memory** (`src/storage/`): the sweeper deletes only rebuildable files (caches unused 60 days by a
  `.last-used` marker, no marker = the clock starts; per-model compiled subfolders whose model file is gone or
  changed, also inside a folder in use, `caches::sweep_compiled`; a leftover `tools/uv-cache` a day old under a try of
  the export lock; staging and job `work` whose `.busy` marker,
  `storage::busy`, is unlocked, `Busy::finish_removing` leaves it unlocked on a failed removal; crash leftovers matched
  by exact name only: atomic-write temps after 1 h, review-export `.building-*`, export staging, download leftovers
  under a try of the download / export lock, `manager::leftovers`, `export::leftovers`). Never labels, datasets, exports, models, runs, a failed run's `work` (the retry
  checkpoint) or logs. Saved-image retention touches only `retention::saved_images` (`<stem>_od.jpg` + its
  `<stem>.jpg`); the save thread keeps a running byte count and a `MIN_FREE_MB` floor. A training folder others can
  write is refused (`private_dir::open_to_others`). GPU memory: jobs warn, never refuse, on short free memory (except a labeler that cannot fit the
  card at all, `autolabel::memory::too_big`); loaded models register as holders (`vram::hold`). Freed host memory goes back through
  `backend::memory::trim_soon` (one coalescing `bop-trim` thread; called after loads, retires, reaps, jobs, benchmarks,
  exports, sign-in bursts), never per request; the prep pool drops a tensor size with its last model (`LengthHold`) or
  after 10 min. Linux glibc: `memory::tune_allocator` (arena max 2, 8 MiB mmap threshold) first in every binary unless
  the environment sets them; the systemd unit and Docker image set them too.

- **Benchmark** (`src/benchmark/`, `server/benchmark/`): grades models x devices into `benchmark.json` next to the config
  (preds in `benchmark-preds.json`). The CLI and the service save through one `benchmark/save.rs::commit` (merge,
  seeds, stamp, regrade, write); stored runs are picked by `StoredPreds::run_for`.
  - `history/`: `benchmark-history.json` (recent runs per model + one pinned baseline; failed runs never recorded); pure
    `comparable` / `compare` / `trust` with the noise rules as named constants in `history/compare.rs`.
  - `combos/`: which model x device combos hold each image set and on which fair frames (left-out frames, missing
    models, trained share via `trained_on.rs`), for Compare.
  - `eval/` (pure): `benchmark.goal`, cross-validation over camera-day groups, Wilson bounds for targets, cluster and
    paired bootstrap (fixed seed), rank groups, speed budget; `compare.rs` / `tune.rs` build `GET /v1/benchmark/compare`
    and `/tune`; `tune::suggestions` is the one rule every save uses (page, `apply all`, `--apply-threshold`).
  - Threshold picks: exact on the 0.01 grid (`threshold.rs`); "As served" results (`<model>+served`, `served.rs`,
    `variant.rs`) carry per-box threshold windows so filters and verifiers stay exact; `cameras/` is the "Your cameras"
    set (reviewed frames, read-only, `benchmark-gt.json` snapshot, rescore).
  - Profiles: `POST /v1/benchmark/apply-profiles` / `--apply-threshold` save `device_thresholds`. Re-ranking saved
    results: `benchmark/rescore.rs`. Pages: `/benchmark/{run,compare,tune,history,images}` (`server/benchmark/pages.rs`,
    `templates/benchmark/`, `assets/bench-*.js`; pure logic in `bench-core.js`, node-tested in `tests/it/js_bench.rs`).
    Compare's headline is `eval::compare::headline_parts` worded by `BenchCore.headlineText` (`headline` is the CLI's;
    both name the same ties). Tune grid points carry `missFrames` / `fpFrames` / `emptyAlerts` from the tallies behind
    tp/fp/fn, so the counts line and the strips agree; Run and Tune have sticky bars (`pickMissing`, `saveLine`).
    History opens on `?model=`, then `defaultModel`, then the newest run (`BenchCore.historyModel`), and its A/B on
    `pairs` (`history::default_pair`: the newest run against the pinned baseline when they compare, else the newest
    comparable pair).
  - A benchmark runs each model's own device by default; a sweep over two or more GPU devices needs `--confirm-gpus` / `confirm_gpus=1` (a sweep has hung a machine; a
    queue job refuses it); `benchmark-breadcrumb.json` names the last device after a hang.

- **Web UI assets** (`assets/`, `templates/`, askama): debug builds read `assets/` from the source tree per request
  (`embedded!` in `server/pages.rs`; a debug binary moved off its tree answers 500 on `/static/*`); release embeds them.
  Every `/static/` URL a page names carries `?v=` from `pages::asset_tag()` (release: a hash of the embedded assets;
  debug: the start time).
  - `assets/style.css` is on tokens: six type sizes `--fs-xs..--fs-2xl`, spacing `--sp-1..6`, radii
    `--r-sm/md/lg/pill`, tones `--{ok,warn,err,info,neutral,likely}-{bg,fg}` (plus `--drawn-fg`, `--refine-fg`); no raw
    colours outside the token blocks. Review box colours are `--rv-*`, equal to review.js `COLORS` (a test checks) and
    the same in both themes. One dark block, `:root[data-theme="dark"]`, set before the first paint by `assets/theme.js`
    (blocking in `<head>`; Auto/Light/Dark in localStorage `prism.theme`, which logout's `Clear-Site-Data: "cache"`
    keeps; `js_theme.rs`). One chip: `.chip` plus a tone (`ok warn bad info likely drawn refine`; none or `same` =
    neutral), painted from `--chip-bg/fg/bd` (also on `button.term.chip`).
  - Shell: `server/page.rs` `Page` (every template struct's `page`; `Page::SIGNED_OUT` for sign-in, setup and refusals,
    which get no rail; `Page::UNLISTED` for the browsers' 404, `templates/not_found.html`, the rail only for a valid
    session, never an API token tried; `Page::new` asserts its key is in `page::RAIL`, the one side rail;
    `page::assert_rail` checks every page has exactly one `aria-current` and one visible h1). base.html holds the rail (theme switch and Sign out at its foot), a top
    bar (`#live-status`, `#pending-restart`) and a `<dialog>` drawer under the NARROW query (style.css and shell.js
    share the string; a test checks); Review gets a narrow icon rail with visible labels via `body[data-page="review"]`.
    `assets/shell.js` (`PrismShell`, `js_shell.rs`): rail badges from `GET /v1/train/summary?rail=1` (its own 60 s poll
    off the Train tabs, sooner while not yet counted; on a Train tab train-area.js calls `PrismShell.show`; never two
    polls), the drawer, `details.row-menu`.
  - Shared components: `.action-bar` (sticky bottom, fixed on Review on a short screen; Config Save rows, Review
    phone dock, the Train tabs' long forms, whose `.action-summary` line says what the main button will do or what it
    still needs; live.js lifts the banner above sticky or fixed ones), `details.row-menu` (destructive row actions,
    each opening its form's confirm; `.in-place` inside a `.scroll` table: its items open in the row's flow, at
    their text's width, inside the scroller), `details.more-line` (one line, the rest behind More / Less), `.working` (a
    spinner before a line naming what runs) and `.field-label` (a label with its `?` beside it, the term outside the
    `<label>`). `.scroll` is `position: relative`, the containing block of a header's absolute `.sr-only` text, so
    nothing in a scroller widens the page (`scrollers_hold_what_is_inside_them`).
  - Words on every page: *threshold* is the score cut (config `confidence_threshold` / `device_thresholds` and API
    `min_confidence` keep their names), *confidence* only a detection's own score; runtimes are *in use* / *next
    start*; *Remove and delete files…* (Config Models), *Delete files…* (Resources), *Delete run…* (History) destroy,
    *Remove from list* keeps files. A refine job is a *Refine check* (`TaskKind::noun`), the feature the *Dataset
    check*. Sizes are SI (`text::bytes`, the twin of `PrismFmt.bytes`, parity-tested), except the Collect cap, in GiB.
    A device is written as its spec (`DeviceInfo::shown_spec`) with the adapter's name under it (`/v1/stats`
    `deviceSpec` / `deviceDetail`). When a setting applies is said only by `ui::applies("now"|"restart"|"process")`,
    beside its name in the `.field-label`.
  - Home (`server/home.rs`, pure `view` / `why_failed`): the Ready line follows the default model (the one
    `/v1/vision/detection` uses), never `/v1/status`' readiness; `server::status::kind_of` is the one per-model state
    rule for `/v1/status`, Stats and Home. A failed model's fix comes from provision state (`Provision::blocks` the
    manager has not installed since, `Provision::block_installed`), never from its message text. Dataset counts come
    from the shell's one summary poll (`PrismShell.onSummary`), with the Train area's definitions.
  - Config: four tabs, Models / Resources / Server / Accounts (Accounts and the API token; `#accounts` /
    `#admin-token` open it). Models lists enabled entries first, disabled ones hidden behind "Show N disabled" (still
    in the form, so Save posts them), row ids `mrow-<key>` (the link target from Home, Compare and Tune); the table
    shows while its box is at least 80rem wide (container query `mc`), cards below; Home's Models table and Stats
    likewise (`.cq-cards`: 46rem, `.cq-wide` 62rem). Buttons name what they save ("Save models", "Save server
    settings"). Home names who may call the detection API (`home::clients_line`, from `detection_clients`). The
    Storage card marks what is rebuilt when needed (`/v1/storage` items `rebuilt`, report `rebuilt_bytes`; `data_bytes`
    unchanged).
  - Glossary: `assets/glossary.js` (`PrismGlossary`, one sentence per term, `js_glossary.rs`) is the one source for
    `button.term[data-term]` (PrismTip, `PrismBench.term`); templates use `{% import "ui_macros.html" as ui %}` +
    `{% call ui::term("key", "word") %}{% endcall %}` (`term term-q`, `aria-label` "What is <word>?"), never inside a
    `<label>`; it draws only the `?`, so the text says the word right before it (`every_term_button_follows_its_word`). review.js's self-explaining chips are `termChip(tone, text, 'key', at)` (a literal key, which
    `js_glossary.rs` parses; `data-tip-id` keeps a pinned tip across re-renders, `PrismTip.refresh()` after
    `renderDecision`), only in the selected entry and the card: box-list rows keep plain chips (a term chip there
    would take the row's tap).
  - `assets/live.js`: `PrismPoll` (chained, never two in flight, nothing while hidden; `PrismPoll.latest` aborts a
    superseded request; `tests/it/js_poll.rs`; polls send
    `X-Prism-Poll: 1`, reloads they make go through `PrismPoll.navigate`), the in-page sign-in dialog on a 401 that
    replays waiting requests once (native POST forms check the session first unless `data-no-auth-check`),
    `PrismDraft` (sessionStorage drafts restored only at the same revision), `PrismViewport`, `PrismPointer`,
    `PrismTip` (information only in a `title` needs a tap-to-pin `button.term`, touch has no hover). Incremental polls: `server/train/runs/poll.rs`
    (`TrainMetrics.poll`, node parity test), `server/benchmark/poll.rs`.
  - `assets/dom.js` (loaded right after live.js), the one copy pages use (`tests/it/js_dom.rs`):
    - `PrismFetch.send(url, opts)` is the one request: resolves `{status, ok, statusText, body}` whatever the status
      (`body` null when not JSON, so a proxy's 502 keeps its status), rejects only without an answer (network, abort);
      `Accept: application/json` unless the headers (any HeadersInit) name one. Built on it: `json` /
      `postJson` (reject with `status` / `body` / `conflict`), bench-core's `PB.post` / `getJSON`, `data-ajax` forms,
      Config saves. It calls `fetch` synchronously, so a request made inside a poll run carries the poll mark; one made
      after an await in a poll goes through `PrismPoll.fetch` itself.
    - `PrismDom` (`el`, `clear`, `report`, `say(slot, tone, text)`: a status line's tone `''`/`muted`/`ok`/`error`/`alert`
      swapped on the slot's own classes; `bn-msg` lines box ok / error as `notice` / `bn-error`).
    - `PrismFmt` (`bytes` SI, `gib` for MiB figures, `duration`, `num`, `plural`, `cap`). bench-core.js and
      train-metrics.js look it up when a format runs (src tests load them without dom.js); sort.js stays standalone
      (inlined into exported reports).
    - Node tests run through `tests/it/js_harness.rs` (`run_node_ok` wants a final `ok` line) and load dom.js (and
      stub `PrismSort`) before a page script, as base.html does.
  - ESLint (`eslint.config.js`, pinned in `package-lock.json`): `no-undef`, `no-unused-vars`, `no-redeclare` over
    `assets/`; page globals are declared there once. Fix a hit in the code, never by a disable comment.
  - `PrismSort` (`assets/sort.js`, node-tested in `tests/it/js_sort.rs`) is the one table sorter (`data-sort="<key>"`
    or `PrismSort.attach`; re-renders call `PrismSort.apply`); ranked defaults come from Rust `data-best`, never
    a JS ranking twin.
  - Pure modules are node-tested from `tests/it/`: `review-rules.js` (`js_rules.rs`), `review-touch.js`
    (`js_review_touch.rs`), charts, viewport, poll, pickers (`js_pickers.rs`). review.js keeps the canvas and editing
    core (zoom, quarters, drawing, input, edits, side panel and decision card, suggestions, View menu, load/save,
    class pickers). Parts it initialises load before it, each `globalThis.Review<Part> = { init }` reading live page
    state through getters (`current()`): `review-{bulk,pace,keys,draft}.js`
    (`tests/it/js_review_{bulk,pace,keys,draft}.rs`), `review-filters.js` (filter form, query, URL;
    `js_review_filters.rs`), `review-view.js` (view-only image setting), `review-spots.js` (repeats history and spots
    caches, `js_review_spots.rs`; `REPEAT_*` / `ACCEPT_SPOT_IOU` pinned by `repeats.rs`; the spot actions that edit
    boxes stay in review.js), `review-panel-width.js`, `review-rescan.js`. A part moves out only with a clean seam
    (few inputs, no state review.js also writes). Keys: `review-keys.js` holds the one `KEYS` table (home-row map) and
    the pure `resolve(ev, state)` (an action id, `'held'` for a repeat of a once-per-press action, or null: the
    browser's key); letters match `ev.key`, digits `ev.code` (a Numpad code only with a digit key), AltGr never acts;
    every writing action acts once per press; every key label on the page comes from the table (`label`, `hint`,
    `fill` with `{action}` placeholders; `js_review_keys.rs` checks placeholders, card actions and `review.html`'s
    `<kbd>`s; every card / save sentence goes through `K.fill`). Buttons show their key in `kbd.rv-key` (hidden
    under `hover: none`).
  - Review layout (docs/training/review.md): the work area fits the window, so a frame never scrolls the page on load.
    `sizeStage` measures what is around the frame (the bars, `cardPeek`, an `aboveSizes` ResizeObserver; the Review
    strip's place is reserved before it fills). Two columns: `--rv-fit`, and with no width kept the panel's automatic
    width `--rv-side-auto`: at least `sideNeed` (its buttons and question line at their natural width), at most
    400 px unless that needs more.
    One column (<= 900 px, `oneColumn`): frame first in `--rv-stage-h` (the tallest frame ratio seen, `stage-ar`),
    under the top bar while the frame keeps `MIN_STAGE` of the window, else scrolled to the HUD with every row
    (`MIN_ROWS`), else the frame and view buttons only; the six answers sit in `.rv-decide-bar` (the card then shows
    score, tier and evidence in `.rv-q-meta`), the overview behind `o`, and on a short screen the bars are fixed.
    Refits after a frame lands keep the mode and never run mid-drag; on a phone Details' parts never count. A
    sentence the card's note shows is not repeated on the message line (`sayNote`); a message whose line is out of
    sight opens above the bars (`rv-msg-float`), never a green save note. The legend (`.rv-legend`, `lg-*`) wraps.
  - Phones (`assets/style.css`, *Phones and tablets*): every `vh` height is followed by `dvh`/`svh` and every `:hover`
    rule sits in `@media (hover: hover)` (pages.rs tests check both; iOS keeps `:hover` after a tap);
    `viewport-fit=cover`, never `maximum-scale` / `user-scalable`; side paddings `max(<pad>, env(safe-area-inset-*))`.
    Wide tables become cards under 700 px with `table.rcards` + `data-label`. Coarse pointers get 44 px hit boxes on `?`
    terms, `button.term.chip`, sortable headers and the brand. Selects clip their text on touch widths
    (WebKit otherwise widens the page). The
    Browse dialog is `templates/file_browser.html`, not `browse_dialog.html` (askama would include
    `train/browse_dialog.html` into itself). Page tests assert `<td>name</td>`, `<td class="state">` and the Stats
    table's class string, so add classes there with care. Icons: `scripts/gen_icons.py` (`--check` in a test and CI).
  - Browse: `/v1/fs/pick` (`server/pick.rs`, native dialog, loopback only, 409 without a desktop) falls back to
    `/v1/fs/browse` (`server/browse.rs`, roots only: data root, models, downloads, home, mounted drives, never a
    symlinked mount); a natively picked path passes `browse::allowed_path` for 1 h.

- **Packaging and services**: Windows service `src/bin/blue_onyx_prism_service.rs` (reports Running on `Event::Bound`
  only, gives up after `runner::BIND_GIVE_UP`); systemd / launchd / Docker in `deploy/`; install scripts in `scripts/`
  (re-own the data root, `bop_own_data_root`); native installers in `packaging/` (WiX MSI, cargo-deb /
  cargo-generate-rpm metadata in Cargo.toml, pkgbuild pkg; built and smoke-tested by `packaging/build-installers.sh` /
  `smoke-test-installers.sh` in `release.yml` and `packaging.yml`; unsigned).
  - The MSI makes and checks `C:\ProgramData\BlueOnyxPrism` only through `scripts/data_folder.ps1` (`BopDataFolder`,
    deferred as SYSTEM after InstallFiles; fails closed, never repairs a folder it did not make: wrong owner, link,
    open ACL; `PSModulePath` pinned first; `-BopRoot "[DATADIR]\"` and `-BopProgramFolder` must equal the known folders,
    the script must run from `<program folder>\scripts`) and sets the protected DACL itself (`icacls`, not
    `util:PermissionEx`, which merges). It installs only to `C:\Program Files\Blue Onyx Prism`. Over a version without
    the rule (<= 0.2.0 and no `HKLM\SOFTWARE\BlueOnyxPrism` `DataFolderRule` marker) launch conditions stop setup before
    any change when a folder or file sits at the data folder's place or the old service exe is outside that program
    folder (README "Upgrading from 0.2.0 or earlier"). The stop waits (`Wait="yes"`), then `BopWaitServiceExit`
    (install) and `BopWaitServiceExitOnRemove` (every `REMOVE=ALL`, before `BopDataFolderRemove` and RemoveFiles,
    `Return="ignore"`) wait up to 60 s for `blue-onyx-prism-service.exe` processes whose token user is LocalService
    or the service's SID, plus every process of `NT SERVICE\BlueOnyxPrismService` while that name resolves (never by
    path; a listed id now held by a process of another start time is not waited for; every CIM call 30 s, the whole
    line at most 90 s in a runspace; a process whose owner cannot be read counts as the service's; a list that cannot
    be made stops an install and is named on uninstall); one still running stops an install. The installer
    tests wait for the service's process after every `msiexec /x` and `Stop-Service` and end a hang through a Job
    object (`packaging/windows/bounded.ps1`: `Invoke-Bounded`, `Enter-BopJob`), never `taskkill /T`. `REMOVEDATA=1` deletes through `blue-onyx-prism-service.exe
    --remove-data-folder <folder>` (std `remove_dir_all`: every entry opened by handle relative to its parent, a link
    deleted as the link, never `rd`), run by `data_folder.ps1` after its trust check (`tests/it/remove_data_folder.rs`;
    smoke round 5 races it with `junction-racer.ps1 -RacerFlip` and requires `rd /s` to be caught, the cargo test only
    reports it). ACL writes in `data_folder.ps1` and `install_service.ps1` re-check the path for links from the data
    root (in `install_service.ps1` also the install dir) down, right before each write (`Assert-BopNoLink`,
    `Test-BopLink`; by path, not by handle). Both take plain drive paths only (`Get-BopPathProblem`: `X:\...`; no
    `\\?\`, `\\.\`, `\??\`, UNC, drive-relative, root-relative `\x`, a space at either end, control characters or `:` stream
    name). The MSI keeps only
    `SeChangeNotifyPrivilege`, scopes the firewall rule to the local subnet, sets `sc failureflag 1` (failure actions
    apply to an error exit) and runs the service as its virtual account `NT SERVICE\BlueOnyxPrismService` (`sc sidtype unrestricted`, custom
    action `SetServiceSidType`; `$BopSvc` in `data_folder.ps1` = `acl::SERVICE_SID`, a test compares them; up to 0.2.x
    it ran as LocalService and an upgrade switches it; smoke round 8 upgrades from a LocalService build made by
    `msi-edit.ps1`; before a release the user checks the iGPU is still used under it on the production box) with
    `--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json`; a service config outside the exe dir
    seeds `download_dir` / `cache_dir` / `log_path` beside it. `port_holder` names what holds a port.
  - The data root, `auth` and `tools\hf` are granted to that SID, never LocalService: Modify inherit-only plus the
    folder itself without DELETE, and `OWNER RIGHTS` read-permissions only (`Get-BopModifyAces`; what the service creates
    is owned by its virtual account, by LocalService under an older MSI); it shares no account or logon session with
    other services. A root with LocalService's (S1b) layout passes the trust check and
    is rewritten after `Reset-BopLocalServiceBelow` (below the root every explicit entry, protected DACL and NULL DACL
    is reset to inherit, as icacls `/reset` does; `auth` / `tools\hf` get exact DACLs next; a walk that never enters a
    reparse point; an entry it cannot reset is a `data folder WARNING:` line in the MSI log, which `smoke-test.ps1`
    fails on, and is never retried; a file with a name outside the root, a hard link, is left and named on one
    `data folder WARNING:` line, count plus up to 5, while hard links with every name inside are reset). A folder the service makes under the root inherits the root's private DACL
    (`private_dir::private_already`, an allowlist, `acl::only_trusted`: Administrators, SYSTEM, the service SID, this
    account unless LocalService / NetworkService, owner-limiting OWNER RIGHTS, inherit-only CREATOR OWNER; anything
    else, a NULL DACL or an unreadable DACL is repaired; debug log when private). `acl::protect` lets the token's groups decide first,
    grants LocalService only when `sc qsidtype` says NONE, and changes nothing when it cannot tell.
  - `install_service.ps1`: a `models_dir` / `cache_dir` / `save_image_path` / `log_path` outside the install dir and
    data root is never a drive root or anything in the Windows folder, Program Files, Program Files (x86), ProgramData
    or `C:\Users`, never a path through `AppData` / `Start Menu`, with an 8.3 name or a trailing dot or space
    (`Get-BopNamedFolderProblem`; nor under a profile root, `Get-BopProfileRoots`: `C:\Users`, `ProfilesDirectory`,
    every `ProfileImagePath`). An existing one that holds files must pass the data root's rule (owner, writers,
    protected DACL) and already have an Allow (OI)(CI) Modify entry for the service (`Test-BopServiceGranted`; read-only,
    deny or inherited ones do not count); an empty one is protected, a missing one made protected. One inside the install dir or data root
    follows that folder's rule, with no link from that root down to it (`Assert-BopNoLinkSoFar` at check time, again
    before `CreateDirectory` and before each grant). A separate `download_dir` gets the MSI's split grant. It refuses
    while the service is not Stopped and waits up to 60 s for its processes before any check, again before the old
    service is deleted, and once after; a file it grants Modify on must be a plain file with one name.
  - Archive installs (`install_service.ps1`, helpers in `scripts/service_layout.ps1`): the service runs with `--config
    <data root>\blue_onyx_prism_config_service.json`; the data root is `%ProgramData%\BlueOnyxPrism` or `-DataRoot`,
    under the MSI's data-folder rule; its config must name the data root as `download_dir` and name a `cache_dir`.
    `-InstallDir` / `-DataRoot` are full drive paths by their long names; the install dir is never under a profile
    root, is walked first (`Get-BopProgramTreeProblems`, inherited and inherit-only entries count), then gets an
    exact DACL and no service grant; its exe runs only after that. `-Account` LocalService / NetworkService is
    refused (shared accounts). Every refusal comes before the first change. An earlier layout
    (`Get-BopOldLayout`: a `blue_onyx_prism_config*.json`, or a non-empty `models` / `dataset` / `auth` / `training`,
    in the install dir or beside the registered service's exe) is refused, never moved (a move made as administrator
    could be redirected by the old account); the refusal and docs/guides/install.md "Upgrading an archive install" give the manual
    steps (`-NoStart`, robocopy `/E /XJD /XJF`, training `/XD work`, never openvino / onnxruntime / tools / cache /
    auth, rerun `-NoStart`, delete the old folder with `blue-onyx-prism-service.exe --remove-data-folder`, then a run
    without `-NoStart`) plus what to do about an old service account other than its virtual account
    (`Get-BopOldAccountNote`). `-NoStart` leaves the service Disabled; only a run without it sets Automatic and
    starts it. The service's ImagePath is read only as a double-quoted full drive path of an `.exe` with no `%`
    (`Get-BopImagePathExe`), else refused with `sc.exe delete`. Each run walks the data root without entering a
    reparse point (`Get-BopDataRootWalk`, `\\?\` paths): a link anywhere but under `tools`, or an entry letting an
    account in that `acl::only_trusted` would not (`Get-BopUntrustedEntry`; conditional entries, NULL or unreadable
    DACLs too), is refused, never rewritten; a data root whose DACL names LocalService likewise. Runtime dirs and
    file keys outside both roots (`models[].path` / `classes`, `tls_*`, `training.datasets`, `benchmark.datasets`)
    must be in no profile and pass the admin-only rule. `install_service.ps1` and `uninstall_service.ps1` pin
    `PSModulePath`.
  - deb/rpm and pkg share `scripts/systemd_common.sh` / `scripts/launchd_common.sh` with the archive install scripts;
    both source the POSIX `scripts/install_common.sh` (`bop_migrate_config`, `bop_print_urls`), shipped beside them;
    the Docker image starts through `deploy/docker-entrypoint.sh` (checks the volumes are writable). Uninstall keeps
    data unless asked (docs/guides/install.md "Uninstalling keeps your data").
  - `src/service_ctl/` (SCM / `launchctl` / `systemctl`, pure parsers tested everywhere) backs `service ...`;
    `src/tray/` + `src/bin/blue_onyx_prism_tray.rs` (Windows and macOS only; pure parts tested on every OS).
  - Release: `panic::install()` first in every binary, then the CLI's body runs on an 8 MiB thread named `main`
    (`main_thread::run`; the service's server thread gets the same stack): a debug build's clap parse alone
    overflows Windows' 1 MiB main stack; `blue-onyx-prism diagnostics` / `GET /v1/diagnostics`
    (`src/diagnostics.rs`) scrub known tokens and never include token files, frames or labels; app-local VC++ DLLs
    (`packaging/windows/stage-vcruntime.ps1`); `ci-green` gate (`packaging/release/ci_green.py`); glibc floor in
    `packaging/linux/glibc-floor`; `THIRD_PARTY_LICENSES.md` from `python3 -I scripts/gen_third_party.py` (CI `--check`).
    Steps in docs/RELEASE_CHECKLIST.md.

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
- A new config key needs a `| `key` |` row in `docs/reference/config.md`: tests in `src/config.rs`,
  `src/training/config.rs` and `src/collect/config.rs` fail on a missing one. A new route needs a row in
  `docs/reference/http-api.md`'s "Routes" table (`server::tests::api_doc_names_every_route`). A new or changed
  command or option: `BOP_UPDATE_DOCS=1 cargo test --lib cli_reference` regenerates `docs/reference/cli.md`; a
  changed `assets/glossary.js`: `node scripts/docs/gen_glossary.mjs`. A moved or renamed doc heading: run
  `python3 -I scripts/docs/check_refs.py --check` (CI runs it) and keep the pointers to it working.
- Twins must stay equal: rules that decide what reaches exports live in `assets/review-rules.js` (pure, no DOM,
  `globalThis.ReviewRules`) with Rust twins, checked through `node` by `tests/it/js_rules.rs`; Python twins
  (`Convergence`, COCO tables) have parity tests.
- Frozen fixtures: `tests/data/overlaps_parity.json` and `tests/data/0.2.0/`. A difference is a change in the code,
  never a reason to edit them.
- CI sets `BOP_REQUIRE_PYTHON=1` and `BOP_REQUIRE_NODE=1`: a test that would skip for a missing Python, numpy or node
  fails there (local runs skip). Tests run scripts through `progress::test_python`. CI installs Python 3.11.9 and
  `scripts/ci/requirements-test.txt` (base install, because tests use `-I`) and runs `scripts/ci/python_self_tests.sh`.
- Tests: integration tests are one binary, `tests/it/` (`cargo test --test it`; `tests/pipeline.rs` stays apart, it
  installs a global tracing subscriber). Pure post-processing tests use synthetic tensors (`tests/it/postprocess.rs`).
  HTTP and backend tests (`tests/it/*_http.rs`, `backend_*.rs`, ...) are `#[ignore]`d and need the fixtures in
  `tests/common/mod.rs` (`models/IPcam-general.*`, `openvino/`, `onnxruntime/`; run with
  `cargo test -- --ignored --test-threads=1`). `common::temp_dir` returns a guard that removes the folder (keep with
  `BOP_KEEP_TEST_DIRS=1`). `review_walk` (`BOP_WALK_FRAMES=10000,50000`, `--ignored`) measures the review queue.
- When proving a test can fail, mutate a private copy with its own target dir, never a checkout other agents build from.
- Disk trap: `cargo clean` wipes data roots under `target/` (here `target/release` holds the OpenVINO / ORT libs, the
  training env, weights such as SAM 3's 3.4 GB, the config, and any dataset or training folder placed there). Do not
  run it without moving them first.
- uv cannot install Python onto exFAT (no links): a data root that builds Python environments must be on NTFS.

## Working style for agents

- The main agent orchestrates; implementation is delegated to the subagents in `.claude/agents/`: `porter`
  (well-specified porting and boilerplate with a reference to follow) and `engineer` (backend, inference math,
  worker/registry concurrency, benchmarking); each file's frontmatter sets its model. Parallel agents own disjoint
  files and build against the shared interfaces in `src/lib.rs`, `src/api.rs`, `src/config.rs`, `src/model/mod.rs`,
  `src/backend/mod.rs`, which they edit only when the task allows.
- Every subagent finishes with `cargo build`, `cargo test` and `cargo clippy --all-targets -- -D warnings` passing for
  the whole crate (cargo's target lock serializes concurrent builds; that is fine).
- Commit at the end of each phase. A commit message ends with `Co-Authored-By: Claude <model> <noreply@anthropic.com>`
  naming the model that actually made the commit (e.g. `Claude Opus 5.5`; see the agent files for which model a
  subagent runs), never a model that did not write it.
