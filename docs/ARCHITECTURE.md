# Architecture

How Blue Onyx Prism is built: its parts, how a request, a download or a training run moves through
them, the rules that keep each part correct, and why it was built this way. It is for anyone about to
change the code, a person or an AI agent. What the program does for its users is in the
[guides](README.md); complete lists of keys, routes and commands are in [`reference/`](reference/).

Each area below starts with what it does and its key files, then its rules. A rule names the code that
enforces it (`labels::update`, `fsx::write_atomic`), so you can find it and check it.
[Design decisions](#design-decisions) at the end records the choices a change might be tempted to undo,
with their evidence.

This page is the single source for the architecture. A change to a flow, a rule or a decision updates
this page in the same pull request. [`CLAUDE.md`](../CLAUDE.md) is the agents' map into it, and
[DEVELOPMENT.md](DEVELOPMENT.md) covers building, testing and the code conventions.

Contents:

- [Overview](#overview)
- [Code layout](#code-layout)
- [HTTP server](#http-server)
- [Model registry and workers](#model-registry-and-workers)
- [Configuration](#configuration)
- [Time zone](#time-zone)
- [Child processes and stopping](#child-processes-and-stopping)
- [Network, TLS and sign-in](#network-tls-and-sign-in)
- [Runtimes and libraries](#runtimes-and-libraries)
- [Backend](#backend)
- [Model families](#model-families)
- [Night / IR and verify](#night--ir-and-verify)
- [Resources and downloads](#resources-and-downloads)
- [Model export](#model-export)
- [Collector](#collector)
- [Data safety](#data-safety)
- [Review labels](#review-labels)
- [Overlap suggestions](#overlap-suggestions)
- [Dataset check (Refine)](#dataset-check-refine)
- [Train area](#train-area)
- [Training](#training)
- [Import and auto-label](#import-and-auto-label)
- [Storage and memory](#storage-and-memory)
- [Benchmark](#benchmark)
- [Web UI](#web-ui)
- [Packaging and services](#packaging-and-services)
- [Design decisions](#design-decisions)

## Overview

One process serves the detection API to Blue Iris and the web pages to people. Each enabled model has
its own worker thread on a GPU or the CPU; the runtimes (OpenVINO, ONNX Runtime) are loaded once per
process and shared. Frames can be kept for a dataset, labelled in the browser and used to train a model,
which then serves like any other. Python runs only as child processes the user starts: model export,
footage import, auto-label and training.

The diagram shows the main parts and what each one calls or writes.

```mermaid
flowchart LR
    accTitle: Main components of Blue Onyx Prism
    accDescr: Blue Iris calls the detection API over plain HTTP and people use the web pages over HTTPS. Both listeners share one router. Detection requests go to the model's worker thread, which uses the shared decode pool and a runtime backend on a device. The registry loads the workers from the config, the supervisor reloads failed ones, and the resource manager downloads the runtimes and models they need. After a reply the worker hands the frame to the collector, which writes the dataset folder. The Train area reviews and labels that folder and runs jobs, which start Python child processes; a trained model is installed, benchmarked and served by the registry.

    BI[Blue Iris] -->|plain HTTP, /v1/vision/*| R[Router<br/>axum]
    U[Browser] -->|HTTPS, signed in| R
    R --> W[Model workers<br/>one thread per model]
    W --> P[Decode and<br/>preprocess pool]
    W --> B[Backend<br/>OpenVINO or ONNX Runtime]
    B --> D[GPU / NPU / CPU]
    C[(Config file)] --> CS[Config store]
    CS --> REG[Registry]
    REG --> W
    SUP[Supervisor] -->|reloads failed models| REG
    RES[Resource manager] -->|runtimes, models| REG
    W -->|after the reply| COL[Collector]
    COL --> DS[(Dataset folder)]
    R --> T[Train area<br/>review, jobs]
    T <--> DS
    T -->|child processes| PY[Python: import,<br/>auto-label, training, export]
    PY -->|ONNX file| T
    T -->|installed, added to the config| CS
    R --> BEN[Benchmark]
    BEN -->|benchmark.json| REG
```

One run of the server is a loop of *generations* (`src/runner.rs`, `src/runner/generation.rs`). A generation is
one registry with its workers and its `AppState`; a restart builds the next generation while the old one keeps
answering, and the listener is bound once per run. [Configuration](#configuration) shows what a config change
reloads, and [HTTP server](#http-server) follows one detection request.

## Code layout

Large modules are directories split by concern (`benchmark/`, `server/`, `resources/`, `training/`,
`collect/labels/`, `backend/onnx_rewrite/`, `worker/`, ...). Every source file starts with a `//!` doc that
states its responsibility; constants and their rationale are documented there.
[`src/lib.rs`](../src/lib.rs) lists every module with one line each.

The binaries in `src/bin/`:

| Binary | Source | What it is |
|---|---|---|
| `blue-onyx-prism` | `blue_onyx_prism.rs` | The command line and the HTTP service ([command reference](reference/cli.md)) |
| `blue-onyx-prism-service` | `blue_onyx_prism_service.rs` | The Windows service host (see [Packaging and services](#packaging-and-services)) |
| `blue-onyx-prism-tray` | `blue_onyx_prism_tray.rs` | The Windows tray / macOS menu bar app |
| `blue-onyx-prism-benchmark` | `blue_onyx_prism_benchmark.rs` | The benchmark without the server (also `blue-onyx-prism benchmark`) |
| `test-blue-onyx-prism` | `test_blue_onyx_prism.rs` | The load-test client ([Monitoring](guides/monitoring.md)) |

Other top-level folders: `assets/` and `templates/` (the web pages, see [Web UI](#web-ui)), `scripts/`
(service install scripts, the embedded Python scripts, docs and CI tools), `deploy/` (systemd, launchd,
Docker), `packaging/` (native installers), `tests/` (integration tests, see
[DEVELOPMENT.md](DEVELOPMENT.md)).

## HTTP server

The HTTP server answers Blue Iris's detection calls and serves the web UI, both from one axum router. A
connection is accepted by a listener, each request passes the router's gates (network rule, port, sign-in or
detection clients) and reaches a handler. A detection handler takes an in-flight slot, reads the upload and
queues it on the model's worker thread ([Model registry and workers](#model-registry-and-workers)), then waits
for the reply; page handlers render templates or answer JSON. The router serves `Shared`, the current
generation, so a restart swaps what answers without closing the listener
([Configuration](#configuration)).

Key files: `src/server.rs` (router, `Shared`, the core route lists), `src/server/` (`listen.rs` listeners,
`detect.rs` detection handlers, `detect/upload.rs` reading an upload, `detect/admit.rs` who may start one,
`answer.rs` and `form.rs` helpers, `deadline.rs`, `body_budget.rs`),
`src/metrics.rs` (counters; in `src/metrics/`: `admission.rs`, the in-flight cap and fair share, and
`prometheus.rs`), `src/runner.rs` (the tokio runtime).

One detection request from Blue Iris, from the plain-HTTP port to the reply and the dataset collector:

```mermaid
sequenceDiagram
    accTitle: One Blue Iris detection request
    accDescr: Blue Iris posts a frame to the plain HTTP listener. The listener admits the connection and the router's gates admit the request. The handler takes an in-flight slot, reads the upload under its deadline and budget, and queues it on the model's worker. The worker has the prep pool decode and preprocess the frame, runs inference on the backend, filters the detections and replies. The handler answers Blue Iris while the worker hands the frame to the collector.
    participant BI as Blue Iris
    participant L as Listener (listen.rs)
    participant R as Router gates (server.rs)
    participant H as Handler (detect.rs)
    participant W as Model worker thread
    participant P as Prep pool (prep.rs)
    participant B as Backend (OpenVINO or ORT)
    participant C as Collector thread
    BI->>L: POST /v1/vision/detection on the plain port
    L->>L: guard admit, connection caps, write-stall deadline
    L->>R: request with peer address and Transport Plain
    R->>R: network_rule, plain_gate, open_post, clients gate
    R->>H: detection_default
    H->>H: admit = in-flight cap, fair share, upload budget, peer read slot
    H->>H: read the multipart body within 10 s
    H->>W: try_send WorkItem DetectWithId on the bounded channel
    W->>P: PrepJob with the encoded bytes
    P->>P: decode, scene statistics, enhancement, letterbox or stretch
    P-->>W: Prepared tensor
    W->>B: submit_pooled into a free slot
    B-->>W: completion
    W->>W: postprocess, filters, static-box memory, to_predictions
    W-->>H: reply on the request's oneshot
    par
        H-->>BI: JSON answer with X-Request-Id
    and
        W-)C: try_send frame and record, never waits
    end
```

Left out of the diagram: a model that is not Ready or whose queue is full is answered at once and its upload
discarded (`answer_without_inference`); night routing (`night_model`), the verify lane and the annotated-image
save branch off inside the worker ([Night / IR and verify](#night--ir-and-verify)).

### Runtime, routes and URLs

- The server is axum on a 2-thread tokio runtime (`src/runner.rs`, `build_runtime`), so one slow handler cannot
  stall the detection routes ([The HTTP runtime has two
  threads](#the-http-runtime-has-two-threads-and-file-or-cpu-work-runs-on-the-blocking-pool)).
- fs-heavy handlers (file reads and walks, library probes, page rendering) run in `server::blocking`, tokio's
  blocking pool; a panic there becomes a 500 through the router's `catch_panic`.
- One file check stays on the two threads on purpose: `accounts::Cached::get` stats `auth/users.json` at every
  sign-in check, so that a removed account or a new password counts from the next request on. The file is read
  there too, but only after a change, or again while it cannot be read. On a local disk the stat takes about
  20 µs. Through the blocking pool it took about 55 µs, and on a busy machine 6 ms or more for one request in
  twenty (a small program that hands the same stat to a waiting thread; Apple M1, all 8 cores busy, 2026-12-25),
  and every signed-in request would pay it. In return, a data root that does not answer (a network share that is
  gone) can hold up both threads, and detection with them: keep it on a local disk.
- Routes are listed per area: `routes()` in `server/train/`, `review.rs`, `refine/`, `benchmark/`; the core
  lists (`open_routes`, `admin_routes`, `login_routes`) in `server.rs`.
- **URL rule.** A route that is not a page (JSON, an image, a zip) is under `/v1/`. A page's form posts are
  under the page (`<page>/<action>`). There are no aliases: moved URLs answer 404, checked by the `MOVED` /
  `DROPPED` lists in `server/tests.rs`.
- **The listener** is bound once per run (`bind` + `serve_on`) and serves `Shared`, the swappable current
  `AppState`, so it survives generation restarts. Each request reads the generation that is current when it
  arrives and keeps it alive until it finishes (`Shared::current`, one `Arc` clone per request).
- Middleware order, outermost first (`router` in `server.rs`): `guard::security_headers`, `auth::fill_zone`,
  `catch_panic`, `guard::legacy_cookie`, `guard::network_rule`, `plain_gate`, then per route group
  `guard::open_post` and, on `/v1/vision/*` only, `network::clients::gate`; the signed-in routes get
  `admin_only` (the sign-in routes `login_only`), `guard::csrf` and `deadline::idle_body` instead. The
  security side of these gates is in [Network, TLS and sign-in](#network-tls-and-sign-in).

### Shared route helpers

One way each, never a local copy in a handler:

- `server/answer.rs`:
  - `json_fail` answers `{success,message}`, for page routes;
  - `json_error` answers `{success,message,error}`, for core refusals;
  - `Refused`/`Answer`: a handler's refusal and answer (`into_parts` / `status` for an HTML or `json_error`
    answer);
  - `json_body` and `body_bytes` read a request body.
- `server/form.rs`:
  - `parse`, `value`, `field`, `all`, `num`, `truthy`, `checked` read a form or query;
  - `field_in` / `checked_in` do the same for maps;
  - `Params` replaces axum's `Query` on a JSON route that reads its query into a struct: a field given twice or
    a required one absent is answered with `rejected`, not with axum's plain text;
  - `encode_uri_component` writes a value into a URL's query, as JavaScript's `encodeURIComponent` does;
  - `rejected` / `missing` are the one 400 wording for an unreadable form or query and for a missing field;
  - values are trimmed.
- `server::wants_html` / `wants_json` read every Accept header, in any case, with parameters ignored, and
  wildcards match nothing. Without Accept a `wants_html` route answers JSON and a `wants_json` route the page.
- `server/walk_cache.rs`: the refine walks' `WalkCache`, one `static CACHE` per card.
- `review::folder_unavailable`: the one 503 `folder_missing` answer.
- Config entries by name go through `Config::model*` / `ModelConfig::key`. Pass raw names: `normalize_name` is
  not idempotent.

### Blue Iris routes

- Blue Iris calls `POST /v1/vision/detection` (the default model), `POST /v1/vision/custom/{model}` and
  `POST /v1/vision/custom/list`. Every route is listed in
  [reference/http-api.md](reference/http-api.md#routes).
- Responses use the `api.rs` structs (camelCase fields; `Prediction` snake_case), byte-compatible with
  CodeProject.AI ([Detection answers stay byte-compatible with
  CodeProject.AI](#detection-answers-stay-byte-compatible-with-codeprojectai)).
- A model that is still compiling, has failed or has a full queue is answered at once, its upload read and
  dropped within a bound, never buffered (`answer_without_inference`, `discard_body`).

### Overload

- A process-wide in-flight cap answers 503 (`metrics/admission.rs`; counted in `requests_rejected_total`).
  Overload 503s drain the upload, at most `OVERLOAD_DRAINS` at once, so the connection stays usable.
  Uploads of clients that the gates refuse have slots of their own (`REFUSED_DRAINS`): a host that may not use the
  detection API cannot take the overload's.
- Uploads still arriving have:
  - a 10 s deadline for the whole body (`MULTIPART_READ_TIMEOUT`);
  - a per-address read limit (`BODY_READS_PER_PEER`), never a cap on one Blue Iris's total requests: a frame
    queued or being inferred holds no read slot;
  - a shared byte budget (`server/body_budget.rs`). An upload it refuses is answered 503 `upload_budget`, also
    when its rest stalls until the deadline.
- **Fair share.** While two or more clients contend, in-flight and body-read slots are fair-shared
  (`metrics::fair_share_allows`):
  - a client is `metrics::peer_group`: every loopback address is one client, IPv6 is grouped by /64;
  - below `limit/(contenders+1)` (rounded up in the code) a client takes any free slot;
  - the last free slot is kept for another client refused within `CONTENTION_WINDOW`;
  - holders asking for nothing reserve nothing;
  - a refusal is counted as `reason="fair_share"`.
  - Why: [A lone Blue Iris may take every slot; slots are fair-shared only under
    contention](#a-lone-blue-iris-may-take-every-slot-slots-are-fair-shared-only-under-contention).
- **Kept frames.** Decoded frames kept past preprocessing (`worker::frames::Kept`, for saving, night routing
  or the verifier) are charged to `FRAMES` (1 GiB). A frame without room is answered without save, night
  routing or verify, and warned about only when one of those needed it.

### Readiness and connection deadlines

- `GET /v1/status` is readiness (200/503): Docker HEALTHCHECK and systemd `Type=notify` + watchdog (via
  `sdnotify.rs`) use it. User view: [guides/monitoring.md](guides/monitoring.md#readiness-v1status).
- Every connection has a 30 s write-stall deadline below TLS (`WriteStall`), so a client that stops reading
  gives its connection slot back.
- Signed-in routes have a 30 s body idle deadline (`server/deadline.rs`, `IdleBody`). The sign-in routes have
  10 s in total for the body (`TotalBody`), and the detection routes keep their own total read deadline.

## Model registry and workers

The registry turns the config's enabled models into running workers. It loads each model through the
generation's shared runtimes, one compile at a time, and gives each model its own worker thread that owns the
model's backend and takes requests from a bounded channel. The worker sends each request's decode and
preprocessing to the shared prep pool, runs inference, postprocesses on its own thread and answers in arrival
order. The registry replaces a model's worker on a config change; the supervisor reloads models that fail
while serving.

Key files: `src/registry.rs` with its parts in `src/registry/` (`plan.rs` what a model runs on, `start.rs` a
generation's start, `slots.rs` the served models, `reload.rs` replacing one, `retire.rs` stopping workers),
`src/worker/` (`mod.rs` what goes over a worker's channel, `handle.rs` starting a worker and its
`WorkerHandle`, `live.rs` `LiveSettings`, `gate.rs` the `LoadGate`, `run.rs` the run loop with its parts in
`run/`: `load.rs`, `intake.rs`, `slots.rs`, `finish.rs`, `log.rs`; `pipeline.rs`, `watch.rs`,
`reap.rs`, `save.rs`), `src/prep.rs`, `startup.rs`, `supervisor.rs`.

### Loading models

- The registry loads every enabled model through shared `Runtimes` (one OpenVINO `Core`, one ORT library), in
  config order, one compile at a time (each worker waits for its predecessor's `LoadGate`).
- Each model gets its own worker thread and bounded crossbeam channel. The channel exists before the compile,
  so the HTTP layer can route to it at once.
- `startup.rs` tracks Initializing/Ready/Failed, so HTTP serves while models compile.

### Replacing a model

- A reload or restart loads the replacement beside the old worker, which serves until it is Ready
  (`Slots::pending`, `finish_replacement`), so requests do not see "initializing" for a config change ([HTTP
  serves while models compile](#http-serves-while-models-compile-and-a-reload-keeps-the-old-worker-serving)).
- A memory failure retires the old worker and tries again (`LoadFailure` in `backend/plan.rs`, `make_room`).
- A Failed or stuck model is retired first: it has nothing worth keeping.
- A model on a fallback after a memory or device-lost failure retries the better candidate (`retry_better`).
  A try that fails leaves its reason on the worker that serves (`finish_replacement`), so Home can say that the
  device hangs; when the tries come does not change.
- `worker/reap.rs` frees abandoned backends.

### Model health

- Inference that never returns makes the model Failed("inference stuck ...") and its device hung
  (`worker::watch::collect_watched`, [Hung devices](#hung-devices)).
- Repeated errors or all-zero/NaN outputs (a reset GPU) make it Failed("inference broken ...") (`note_health`
  in `worker/run/slots.rs`).
- The generation's `supervisor` reloads models that failed while serving, with a doubling backoff.
- A warm-up that never answers abandons that device for the next candidate
  ([Model load and fallback](#model-load-and-fallback)).
- A device that hangs is left alone until it answers ([Hung devices](#hung-devices)). The model's row on Home
  says so while it lasts, and a banner for the default model (`server::home::gpu_hung`).
- A panic in a helper thread does not end its work:
  - The image writer (`worker/save.rs`, one for the process) loses only the image it was saving. Should its
    thread end, the next image starts a new one (`Global::submit`).
  - A verify lane (`worker/verify.rs`) that panicked is dropped and started again (`WorkerCtx::hand_off`). The
    requests inside it at that moment get an error; later ones are answered unverified until it runs again.
  - Each starts at most once per `worker::SPAWN_BACKOFF` (10 s), so that a panic that repeats starts no thread
    per request.

### Service logs

- Each request logs one debug line (`model/device/request_id/inference_ms/process_ms/round_trip_ms`) and its
  answer carries an `X-Request-Id` header ([guides/monitoring.md](guides/monitoring.md#logs)).
- `log_format: text|json` applies to the file appender only.
- A line's target is the path of the module that logs it, so it changes when the module moves: no code
  may filter by it. A target that must stay the same is a constant that its writers and readers share
  (`resources::export::CHILD_LOG_TARGET`, `training::service::CHILD_LOG_TARGET`, `cli::log_files::TARGET`,
  `panic::TARGET`, `worker::ORDER_TARGET`); `logbuf::tests::named_targets_keep_their_text` pins their text.
- `cli::log_files` caps size and age; today's file is never deleted. Errors pass a capped day up to a reserve
  (`fileLogCapped` reports the cap); the day a lasting fault began is kept first.
- A line a lasting fault repeats per request / frame / connection goes through its own
  `logthrottle::Throttle`: never one shared by unrelated lines (a flood of one would hide the other), never a
  map keyed by client text (it would grow without bound).
- The Windows Event Log layer passes ERROR always, INFO/WARN once per call site per 10 s.
- Error messages state what happened, the likely cause and the next action.

### Idle waits

- Background threads wait with `sync::nap` (parks; a token or parent cancel wakes it), never in short steps
  that only look at a token. Documented intervals stay as they are.
- Long in-process job work uses `parallel::Spawned::Background`.

## Configuration

The config is a JSON file next to the exe; every key is listed in [reference/config.md](reference/config.md).
In the service, one `ConfigStore` holds it in memory and publishes each version for readers that never wait.
Every change a page or a command makes is written under the config file lock (an edit of the file on disk is
adopted without it); each is then applied to the running service as far as it can be without a restart. A
restart, or a runtime that got installed, builds a new *generation* (one model registry plus its `AppState`)
while the old one keeps serving.

Key files: `src/config.rs` and `src/config/`, `config_store.rs` (with `config_store/file_error.rs`),
`config_merge.rs`, `src/config_file.rs`, `src/cli/resolve.rs` (what a start runs with),
`src/cli/service_config.rs` (the service's own file), `src/server/apply.rs`, `src/runner.rs`,
`src/runner/generation.rs`, `src/resources/provision.rs`.

How a change reaches the running service: live settings at once, one model's reload, or a new generation:

```mermaid
flowchart TD
    accTitle: How a config change reaches the running service
    accDescr: A save from a page or an edit of the file is applied by comparing it with what runs. Per-request settings swap into the workers at once. A structural change of one model reloads only that model, beside the old worker when that one serves, else in its place at once. Runtime-level fields wait for a restart. A restart, an installed runtime or a model switched to one installed since the start builds a new generation while the old one serves, swaps it in behind the same listener and retires the old one.
    save["Page save: save_config, ConfigStore::update"] --> apply["apply_config: compare the new config with what runs"]
    disk["File edited on disk: disk watch, sync_config"] --> apply
    apply -->|per-request field| live["LiveSettings swapped into each worker, apply_live"]
    apply -->|structural model field| reload["ModelRegistry::reload_model, that model only"]
    reload -->|old copy serves, new plan not lazy and spawns| beside["Replacement loads beside the old worker, Slots::pending"]
    beside -->|replacement Ready| takeover["finish_replacement: replacement serves, old worker retires"]
    reload -->|any other case| first["Replacement takes the slot at once, replace_at_once: an old worker that served finishes its requests"]
    apply -->|runtime-level field| wait["Running value kept, listed by config_merge::pending"]
    wait -.->|Restart server| gen
    apply -->|"a model needs a runtime installed since the start"| gen
    installed["Runtime installed: Provision::restart_for"] --> gen["Next generation built: new registry and AppState, old one serves"]
    gen -->|models the old one serves done loading, at most TAKEOVER_WAIT| swap["Shared::swap: same listener, new generation serves"]
    swap --> retire["Old generation drains for DRAIN, then its workers stop"]
```

### The config file and its writers

- The file is JSON next to the exe. The CLI overrides only non-default values and writes them back.
- Every UI writer goes through `save_config` (`server/save.rs`); saving is last write wins.
- "File, else default" loading is `Config::load_or_default` (`load_if_there` tells the two apart). A file this
  account may not look for (the service's folder is closed to others) is an error that says how to run the
  command (`cli::shown::if_refused`), never "no file": the command would answer for the default config.
- **A file without models means the default model**, IPcam-general, wherever the service reads it. The start
  writes it to the file (`cli::seed_default_model`). A check of the disk and a restart add it in memory only
  (`Config::seed_default_model`), since the file is the user's; the next save from a page writes it. So an
  edit that empties `models` stops the models that ran and starts the default one, without a restart. Memory
  is without models only after a page removed the last one, until the next edit by hand or restart; what a
  failed restart goes back to is therefore seeded too. The store knows that nobody chose that model
  (`ConfigRef::seeded`, until an edit changes the models), so its start downloads nothing with `auto_download`
  off. `fetch` and `list-resources` count it as needed (`config_with_model` in `src/bin/blue_onyx_prism.rs`).

### Config file lock

- Every writer of the config file holds `.<config name>.lock` beside it (`config_file::lock`; the lock file is
  never deleted).
- Commands write through `config_file::edit_file`: a 30 s wait for the lock, and a write only when the text
  changed (or there is no file yet).
- `ConfigStore::update` takes the lock right after `writer`, with a 3 s wait.
- Order `apply_lock` -> `writer` -> config file lock; nothing under it calls a store writer or `edit_file`
  (the store's mutex is not reentrant, and fs4 locks are per open file, so a second take waits for itself).
- `check_disk` / adopt take no file lock (they only read, and every save is an atomic rename).

### Published config

- `ConfigStore` publishes an `Arc<Published>` through `ArcSwap`: `config_read()` is one atomic load and never
  waits for a save's fsync.
- Writers serialize on `writer`, taken after `apply_lock`, never before.
- `config_store::spawn_disk_watch` applies on-disk edits within 2 s, exactly like a Save.

### A config file the service cannot use

- `config_store::judge` is the one check of the file's bytes (a UTF-8 byte order mark dropped, a later format
  first, then the parse, `normalize`, `validate`), for `Config::load`, the disk check, a restart (`adopt`) and a
  save, so the start and the banner name the same reason. The running config stays, and `FileError` holds the
  words for the log, `fileError` and the pages (`fileNotice`).
- **Bytes are the store's own only when memory holds them: it took them over, or wrote them** (`Writer::taken`).
  They are not adopted again, and a save needs no copy of them, even when they would be refused by now. Refused
  bytes are checked again every time, because `validate` looks at the folders they name, but parsed once, so the
  parse logs its warnings once. Two short gaps, where a save replaces an edit without a copy: the start takes a
  usable file as the one it loaded just before, so an edit between the two is not adopted either; and an edit
  between a save's last look at the file and its rename.
- After a restart, a file that differs from what the restart read was edited meanwhile, and the next check
  adopts it, also when the restart failed. A file with the config it failed with (`Restarted::Restored`,
  `Writer::failed`) is not adopted, or that config would be back, but it is not the store's own either. The
  runner says so as soon as the build fails (`ConfigStore::restart_failed`): a page can ask before the previous
  config has loaded again.
- After a save the next check reads the file once, so an edit right after the write is seen as one.
- A save writes the one-off flags of the bytes last taken, never this run's or those of a refused file, and one
  that is off in memory is off in the file.
- **The file error is there exactly while the file on disk cannot be used, except bytes already in use.**
  Every read of the file sets or clears it, also one that finds the bytes stamped before. A deleted file has
  no error: the next save writes one. The revision stays; the store's `serial` and the answer's `ETag` change,
  so polls see it come and go.
- A file that ends too early, or cannot be read, is looked at again for `SETTLE` before it is reported: an
  editor may be writing it. A save meanwhile is refused at once, without a banner. On Windows a change of the
  file's permissions alone shows once a save cannot read it.
- **Everything that is not the store's own is copied before a save replaces it.** Right before it writes,
  `ConfigStore::update` looks at the bytes on disk again (`keep_replaced`) and keeps a copy beside the file,
  `<name>.bad-<time>`: once per content, 0600 on Unix. That is a file the service cannot use, one a restart
  failed with, or an edit that landed since the save's first look. It is a copy, not a move, because a crash
  before the save must not leave the service without a config. No copy, no save.
- Where the copy is (`Replaced`) is in the store, so no route has to pass it on: the log, `save_config`'s
  message and, for `REPLACED_SHOWN` (10 min), every page say it. A restart of the server keeps it, a new
  process does not.
- **A file of a later format, or one that cannot be read, is never replaced:** the save is refused (`NotSaved`).
- The pages show it in one place, `#file-notice` of `templates/base.html`, filled by `shell.js`: the file
  error or, without one, the replaced file, or else the names that are no setting (`fileNotice.kind`). The
  Config page asks before a save that would replace the file (`fileNotice.saveQuestion`, in config.js's one
  submit handler, together with the button's `data-confirm`); without JavaScript a form saves as always.

### Names in the file that are no setting

- **A misspelled or unknown setting never keeps a file from being used, but it is said.** The parse ignores
  the name and the next write of the file leaves it out. `config::unknown_keys` (`src/config/unknown.rs`)
  looks through every section for such names.
- What is known comes from serde's own field lists (`serde_fields`), so a new key is known by itself. A new
  *section* needs a line in the table of `unknown.rs`, and a map whose names are the user's own
  (`label_thresholds`) is not looked at. The test `every_section_of_the_config_is_looked_through` fails until
  a new key is in its full config, and a new section in one of the two lists.
- **Only names are shown or logged, never a value**: a password can stand under a misspelled name. For the
  same reason an entry of a list is named by its number (`models[0].treshold`), not by its `name`. A name is
  cut, escaped and quoted; ten are named and the rest counted. Only signed-in answers have them.
- Names that start with `_`, `/`, `#` or `$` are notes (`_comment`) and are not mentioned. A write drops them
  too.
- The log line comes from `config::log_unknown_keys`, in `Config::load` and the store, through
  `logbuf::early`, because a start reads the config before logging is set up. It is said once, and again only
  after a read found other names or none.
- The pages show the names exactly while the usable file on disk has them (`Writer::unknown`, set by every
  read in `look`). The config is mostly the same with and without them, so `ConfigStore::show_unknown`
  publishes them on its own, right after `look`. A start that writes the file itself (a command-line option,
  an older format, no models) or a command that saves (`add-model`) removes the names right after its read:
  then only the log line says them, and its words hold for that too.
- The models JSON of the Config page is saved without such names, and the answer names them
  (`config_form::left_out`).

### A save applies live

- Per-request settings swap into workers (`LiveSettings`, `ModelRegistry::apply_live`). A request keeps the
  settings it arrived with for its whole life.
- Structural model changes reload only that model (`ModelRegistry::reload_model`): beside the old worker when
  that one serves, the model is not lazy and its plan spawns a worker (`Slots::pending`); in every other case
  (the old copy failed, is stuck or still loads, a lazy model, a plan that fails) the new worker takes the
  slot at once (`replace_at_once`) and an old one that served finishes its requests. A disabled model's worker
  stops after its queue drains.
- Runtime-level fields wait for a restart (`config_merge::pending` lists them, some as needing a process
  restart: `PROCESS_GLOBALS`; *Restart server* leaves those as they run, so they stay listed,
  `runner::generation::Process::in_force`). The Windows service starts its server several times in one process
  (control code 131, a retry after a failed start): the ports are bound anew each time, but the log file and the
  runtime folders stay, so `runner::OsProcess` holds those and goes from run to run. The *Restart server*
  buttons show only when that applies one of them (`Pending::server_restart_helps`). A key read live must be in
  `config_merge::live_global` (a model entry's in `LIVE_MODEL_FIELDS`), or its change is reported as waiting for
  a restart. The test
  `config_reference_says_when_each_key_applies` holds these lists against the "Applies" words of
  [reference/config.md](reference/config.md).
- **The log level and the time zone follow the store.** `LogReloadHandle::follow` sets both, and holds the
  level's lock from the read of the store to the set, so of two callers the one with the older config never has
  the last word. Every `apply_config` calls it (a save, an edit on disk, the runner after
  `ConfigStore::adopt`), and so does the Logs page's route after its save. The reload of the file for a restart
  (`Process::reload_config`) sets neither, so zone and level are always those of the settings in use. A run
  starts with those of its config, compared with the log's own level, not with the last one of the file.
- **Generations.** *Restart server* (`POST /config/restart`) cancels the generation token: the runner reloads
  the config file and builds the next generation while the old one serves, swaps it into `Shared` once none of
  the models the old one serves is still loading there (at most `TAKEOVER_WAIT`; a model that failed there
  takes over as failed), then retires the old one after its in-flight requests (at most `DRAIN`). If the new
  config fails to start, the previous one is restored.
- **A restart never ends a server that was serving.** The first attempt is strict: it fails when no runtime
  loads and nothing is missing, so an `openvino_dir` whose library does not load brings the previous config
  back. Where the server runs without a runtime there is less to lose: the new config then applies also when there
  is no runtime anywhere, and only a library that does not load brings the previous one back. The attempt that restores the previous config starts without any runtime if it must
  (`registry::NoRuntime`): its models fail with the reason, HTTP and the pages stay up.
- **The first start of a process goes on without a runtime only when there is none**
  (`Runtimes::library_found`): the next try would find nothing either, and no page would say why. A library that
  is there but does not load, or whose folder the load guard refused, ends the process with the error, whatever
  the config names: its service starts it again, and what kept the library from loading (a lock of antivirus
  software, memory short at boot) may have passed. A model that waits for a missing runtime comes first
  (`Provision::has_needs`, also with `auto_download` off): then the server starts in any case.
- **What does not heal by itself:** a runtime that turns up later without a download, for example on a drive that
  is mounted after the start, is loaded only by *Restart server* or a restart of the service.
- **A failed restart takes back no applied save.** The previous config is what the leaving generation runs
  (`AppState::running`), never what it started with, plus the saved settings only the next process applies and
  the log level just saved on the Logs page (`config_merge::restart_fallback`). The store adopts it, except after
  a restart for a runtime, and when no runtime loads for it either: then the new config was not to blame, and
  stays, shown as pending. A config file that cannot be read leaves the live config.
- An installed runtime starts a new generation the same way, from the live in-memory config, when its download
  ends or when a model is switched to it ([Loading an installed runtime](#loading-an-installed-runtime)). An
  installed model file reloads only the models that failed without it, in the same generation.

### Config-file-only keys

- One-off flags (`Config::one_off_flags`) are kept out of every write (`cli::resolve::without_one_off_flags`,
  `ConfigStore::update`). A flag typed on the command line (`Cli::one_off_flags`, passed on in
  `runner::StartConfig`) stays on in memory until the process ends or a page switches it off: the store keeps
  which were typed (`ConfigStore::typed_flags`) and puts them on every config read from the file, for the disk
  check, *Restart server* and a restart that fails. A save counts a flag as changed against what the page
  showed: unticked and saved it ends, ticked again and saved it is in the file. The bytes' own flags go into
  `Writer::take`, never the typed ones, or the next save would write those.
- `download_dir`, `onnxruntime_dir`, `openvino_dir`, `allowed_networks`, `detection_clients` and the TLS paths
  are config-file / CLI only, never web-editable (a loaded library runs with the service's rights). User
  view: [Library
  folders](guides/network-and-accounts.md#library-folders-config-file-or-command-line-only); the reasoning:
  [Library folders and the network settings are config-file or command-line
  only](#library-folders-and-the-network-settings-are-config-file-or-command-line-only).

### Config formats

- `Config.format` is the file's layout version (`CONFIG_FORMAT`). A later one is refused at load, by the disk
  check and by `ConfigStore::update`.
- Format 2 moves a `max_image_pixels` of 50000000 to 24000000. The move is logged only by
  `config::log_format_moves`, from `Config::load` and the disk check. A service start locks the file only when
  something moves.
- `task::RECORD_FORMAT` versions each runs/tasks record.

### Confidence thresholds

- `ModelConfig.device_thresholds` win over `confidence_threshold` for the device the model actually loaded on
  (`LiveSettings::threshold_for`), so `auto` and fallbacks follow.

### Removing models

- Resources Remove also drops the model's disabled config entries; an enabled one blocks it.
- The Models card's Remove (`POST /v1/models/remove`) drops a disabled entry, then deletes its files only
  inside `models_dir`, never a catalog model or one other entries use.
- It deletes only `.onnx`, `.xml` + `.bin` and `.yaml` / `.yml` classes, never inside
  `config::PROTECTED_DATA_DIRS`.
- Web folder edits pass `config::check_folder_edit`.

## Time zone

One time zone, config `timezone`, governs everything a person reads: log stamps, file and folder names, and
every time shown. Times stored inside records stay UTC and are converted only when shown. `src/clock.rs` is a
leaf (std + chrono only) with pure methods and a process-wide zone.

Key files: `src/clock.rs`, `assets/time.js`.

- `timezone` defaults to `local`. The retired `log_timezone` is still read; its `"utc"` means unset
  ([reference/config.md](reference/config.md#the-config-file)).
- The zone applies to log stamps, file / folder names (run ids, dataset day folders and frame stems, exports,
  reports, log files) and every time shown (pages via `PrismTime` in `assets/time.js`, CLI, reports).
- Stored record timestamps stay UTC, and so does the Blue Iris `timestampUTC`.
- Pure `Zone` methods (`display`, `day`, `frame_stamp`, ...) take the instant and the zone; wrappers use the
  process-wide zone (`clock::set` / `change` / `zone`).
- Tests use the methods and never assert text from the global.

## Child processes and stopping

The service starts other programs (model export, training, auto-label, import, uv, video decode, the native
file dialog) and must never leave one running after it stops or crashes. Every child starts in its own process
group (on Windows, a job) and is recorded with enough to recognise it later; a later start kills only the
recorded orphans it can prove are ours. Stopping the service follows one timeline with fixed bounds.

Key files: `children.rs`, `backend/process.rs`, `command.rs`, `src/runner.rs` (its "Stopping" doc), `src/fsx.rs`.

### Starting a child

- Every child (export, training, auto-label, import, uv, video decode, the native file dialog) starts through
  `backend::process::prepare`:
  - own process group;
  - Linux `PR_SET_PDEATHSIG` (the kernel kills it when the spawning thread exits, so spawn it from a thread
    that outlives it);
  - Windows: started suspended, joined to a kill-on-close Job, resumed.
- Each child is recorded in `<data root>/.children.json` (pid, start time, exe, owner).
- Python scripts get a stdin pipe + `BOP_PARENT_PIPE=1`; their `watch_parent()` kills their group on EOF
  (`scripts/ci/test_parent_watch.py` tests it).
- Each of the four scripts is embedded as one file and runs with `-I`, so what they share is copied:
  `watch_parent()` in all four, `jsonable()` in the three that send events. The same test compares the copies.
- `jsonable()` makes a line the service can read of any value: a NaN or infinity becomes `null`, half of a
  surrogate pair (a title cut inside an emoji) becomes U+FFFD. `serde_json` refuses both, and the whole line
  would be lost.
- A `Tree` dropped unreaped kills its group.

### Orphan sweep

- A start (and `fetch` / the job-running `train` commands, before taking a lock) sweeps orphans.
- Only entries whose owner is dead and whose pid, start time and exe all match are killed
  (`children::decide`), so a reused PID is never touched.
- The list is in the data root, which the service's account can write, so an elevated run on Windows never
  sweeps, and root sweeps only when the data root passes the ownership test below (`children::may_sweep`).

### Short helper programs

- Short helper programs (port holder, service control, system info) run through `command`: output drained and
  capped, group stopped at the deadline.

### Stop timeline

- One timeline from t0 (`runner::stop`); every bound is measured from t0, so waits overlap instead of adding
  up.
- Hard bound `SHUTDOWN_DEADLINE` (60 s); then recorded child trees are killed and the log flushed.
- Service managers wait `SERVICE_MANAGER_STOP` (75 s: systemd, launchd, compose, the Windows preshutdown
  timeout set by `install_service.ps1` and the MSI), longer than the hard bound so the app's own end always
  runs; a test reads the files. User view: [guides/install.md](guides/install.md#stopping).

### File writes

- `fsx::write_atomic`: unique `.<name>.<hex>.tmp`, fsync, keeps the mode; the sweep removes crash temps after
  1 h.
- It sets the mode only when the new file does not have it already, because some mounts refuse every chmod. One
  that is needed and refused fails the write: a file never gets other rights without a word.
- Every such write waits up to 1 s (`fsx::RENAME_ATTEMPTS` x `RENAME_PAUSE`) for a file another program holds
  on Windows (an antivirus, the search indexer). A rename that needs a wait of its own takes
  `fsx::rename_retrying`, as the publish of an export folder does (`PUBLISH_ATTEMPTS`).
- Windows answers "Access is denied" for a real refusal too, and many writes happen under a lock. So after 3
  waits in vain at one place within 60 s, writes there try once until 60 s after the last of them
  (`fsx::UsedUp`). The place is the file's folder; for the files of a dataset's day folders it is the dataset
  (`layout::write_atomic`).
- `fsx::lock_wait` takes a file lock with a deadline. `fsx::take_lock` opens a lock file (through a read handle
  when another account made it), waits, and answers held, busy or broken; the waits and what an answer means stay
  with each caller ([Data safety](#data-safety)).
- `fsx::is_windows_reserved` checks on-disk names built from user input.

## Network, TLS and sign-in

This part is the project's security boundary: who may open a connection, which port serves what, and how a
person or a script signs in. A connection is first judged by the client's address (only the local network is
answered), then counted against the connection caps; on the plain HTTP port it may only reach the open routes
(Blue Iris's detection API, status, static files), and everything else is served over HTTPS to a signed-in
account or the API token. The network rule is `server/network.rs` with its live table in
`server/network/lan.rs`, the listeners are `server/listen.rs`, the request guards `server/guard.rs`, sign-in
at the HTTP layer `server/auth.rs` (its pages `server/auth/pages.rs`, its limits `server/auth/limits.rs`), the
accounts store `src/accounts/` and the certificate `tls.rs`. The user's view of all of this is in
[HTTPS](guides/network-and-accounts.md#https),
[Local network only](guides/network-and-accounts.md#local-network-only),
[Accounts](guides/network-and-accounts.md#accounts) and
[Signing in](guides/network-and-accounts.md#signing-in); the keys named here are rows of
[the config file reference](reference/config.md#the-config-file).

Key files: `src/server/network.rs`, `src/server/network/lan.rs`, `src/server/network/clients.rs`,
`src/server/listen.rs`, `src/server/guard.rs`, `src/server.rs` (`router`, `plain_gate`, `admin_only`),
`src/server/auth.rs`, `src/server/auth/limits.rs`, `src/server/auth/pages.rs`, `src/server/accounts.rs`,
`src/accounts/`, `src/admin_token.rs`, `src/tls.rs`, `src/private_dir.rs`, `src/server/test_util.rs`.

A request passes the accept loop's checks, then the router's layers from the outside in; the plain port stops
at the open routes, HTTPS goes on to the host check and the sign-in.

```mermaid
flowchart TD
    accTitle: The security boundary of the HTTP server
    accDescr: A new connection is judged by guard::admit, then the connection caps, then reaches the plain listener or the HTTPS listener with its TLS handshake. Every request then passes guard::network_rule and server::plain_gate. The plain port serves only the open routes, the Blue Iris root answer, a redirect to HTTPS, a 503 while HTTPS is down, or a 403. Open routes pass guard::open_post, which refuses a browser's cross-site write or one under a foreign host name, and the detection routes then pass the detection_clients gate; over HTTPS, open routes are served without sign-in. Admin routes go through the host check, auth::authenticate and the CSRF guard. Login routes go through the host check and the CSRF guard.
    conn["Incoming TCP connection"] --> admit{"guard::admit: local-network verdict"}
    admit -->|"refused"| closed["Closed, nothing read or written"]
    admit -->|"allowed"| caps{"Connection caps (ConnCaps)"}
    caps -->|"over a cap"| closed
    caps -->|"plain listener on port"| plain["Transport::Plain"]
    caps -->|"HTTPS listener on https_port"| hs["TLS handshake, 10 s"]
    hs --> tls["Transport::Tls"]
    plain --> rule{"guard::network_rule: peer and forwarding headers"}
    tls --> rule
    rule -->|"refused"| r403["403 JSON"]
    rule --> gate{"server::plain_gate"}
    gate -->|"plain, Authorization header"| cred403["403, open-path upload drained"]
    gate -->|"plain, open route / HTTPS, any route"| routes{"Which route"}
    gate -->|"plain, non-browser GET or HEAD /"| bi["200 JSON, blue_iris_root"]
    gate -->|"plain, other non-browser request"| p403["403 JSON"]
    gate -->|"plain, browser GET or HEAD"| redirect["308 to HTTPS, foreign host 403, HTTPS down 503"]
    routes -->|"open route"| openpost["guard::open_post"]
    openpost -->|"browser's cross-site POST, PUT, PATCH or DELETE"| op403["403"]
    openpost -->|"/v1/vision/*"| clients{"network::clients::gate: detection_clients"}
    clients -->|"refused"| d403["Upload drained, CodeProject.AI-shaped 403"]
    clients --> detect["Detection handlers"]
    openpost -->|"other open routes"| open["Status, /v1/config, static files, icons"]
    routes -->|"admin route"| host{"admin_only: guard::foreign_host"}
    routes -->|"/login, /logout, /setup"| lhost{"login_only: guard::foreign_host"}
    host -->|"foreign name"| h403["403"]
    lhost -->|"foreign name"| h403
    host --> authn{"auth::authenticate"}
    authn -->|"no valid credential"| refused["303 to /login or /setup, 401, 429 or 503"]
    authn -->|"session cookie, API token, or metrics token on GET or HEAD /prometheus"| csrf["guard::csrf"]
    lhost --> lcsrf["guard::csrf"]
    csrf --> admin["deadline::idle_body, then the admin route"]
    lcsrf --> login["deadline::total_body, then the sign-in pages"]
```

Outside `guard::network_rule` sit only layers that act on the answer or catch a panic (`guard::legacy_cookie`,
`catch_panic`, `auth::fill_zone`, `guard::security_headers`, outermost last, in `router` in `src/server.rs`).
Inside `admin_only` the host check comes before the credential, and the CSRF guard runs after a credential
passed.

### Local network only

Only the local network is answered (`server/network.rs`, pure `verdict` over a `Lan` snapshot). What the
rule lets in:

- loopback and this machine's own addresses;
- link-local addresses;
- the subnets of this machine's up adapters that lie wholly inside `PRIVATE_RANGES` (RFC 1918, `fc00::/7`).
  Any other subnet goes to `Lan::skipped` and is logged once with the `allowed_networks` entry that would add
  it, because a public or CGNAT subnet is shared with strangers;
- plus the networks of the config-file-only `allowed_networks`.

So the rule is never wider than loopback, link-local, the private ranges and that list (this machine's own
addresses aside).

**Default gateways.** Every default gateway of this machine (IPv4 and IPv6, `fe80::` included) is refused,
because a router that forwards a port from the internet makes those clients arrive from its own address. In
`verdict` the gateway refusal comes after the own-address check (a PPP / RAS adapter can name itself as its
gateway) and before the link-local allow, so it also holds inside an adapter subnet or a listed network. Only
an `allowed_networks` entry that lists the gateway exactly (/32 or /128) lets it in.

**The interface table.** `netdev` is read through `server/network/lan.rs` into an `ArcSwap` snapshot that the
accept loop and the router read without waiting.

- The `bop-lan` thread re-reads it every 30 s, and also on a refusal that a fresh read could change
  (`reread_could_help`: private, ULA, link-local addresses, never gateways), at most once per 5 s.
- A panicking read keeps the last table.
- The read starts first in a run (`server::start_network`) and is waited for before serving, at most 10 s;
  past that the rule fails closed until the read lands.

**Network rule in a container.** Under `BOP_IN_CONTAINER=1` (set in the image, so `docker exec` has it too, and
by `deploy/docker-entrypoint.sh`) the plain private ranges apply, with no gateway refusal: every client arrives from the bridge network, and the published
port's binding is the gate there.

**Where the network rule is enforced.**

- A connection from outside is closed at accept by `guard::admit`, before anything is read or written.
- Otherwise the request gets a 403 from `guard::network_rule` (never drained), on every route: the outermost
  middleware that refuses (only `legacy_cookie`, `catch_panic`, `auth::fill_zone` and
  `guard::security_headers` wrap it).
- Refusals name the exact `allowed_networks` entry to add.
- Forwarding headers (the one list in `guard::proxy_header`) can only refuse: a header naming an address
  outside the rule, or one that cannot be read, refuses the request, and a header never lets one in.

### Detection API clients

The config-file-only `detection_clients` gates the open `/v1/vision/*` routes on top of the
network rule (`server/network/clients.rs::gate`, the innermost layer, after `plain_gate` and `open_post`). Its
values:

- `"this machine"`, the default: loopback plus this machine's own addresses;
- `"lan"`: every client the network rule lets in;
- or IPs/CIDRs;
- `lan` is the default in a container.

The gate uses no sessions (a damaged `users.json` never affects detection) and takes no in-flight slot.

- A refused upload is drained by `detect::drain_refused` (at most `REFUSED_DRAINS` at once), then answered with
  a CodeProject.AI-shaped 403, so the client reads the answer rather than a reset connection.
- Logging: an ERROR once per new peer (5 s throttle), repeats at most once a minute per kind, since a refused
  Blue Iris misses alerts.
- Home lists the refused peers with their config line; when the list is full the least-refused peer is evicted
  first. The remembered address is never a forwarded address.
- No page links to `/v1/vision/*`; the Test page uses the signed-in `POST /v1/test/detect` (same handlers, not
  subject to the allowlist).

User view: [Detection clients](guides/network-and-accounts.md#detection-clients).

### Two listeners

Two listeners (`server/listen.rs`), one router; each request is marked `Transport::{Plain,Tls}` (none =
plain).

- Plain HTTP on `port`: the startup error, `/v1/status`, `READY=1` and the Windows service's Running follow
  it, so HTTP never depends on HTTPS.
- HTTPS on `https_port`: retried every 30 s while its port or certificate fails; the bound port is in
  `Shared::https_port`.
- The address this machine reaches the service at comes from `bind_address` through `src/local_url.rs` alone
  (`local_ip`, `web_url`, `plain_url`): the watchdog, `diagnostics`, the tray app, the log lines, `setup-code`
  and `tls-fingerprint`. The last two also list this machine's other addresses, only those the bind answers on
  (`0.0.0.0` is IPv4 only).
- At accept, in this order: `guard::admit`, then the connection caps, then the TLS handshake (10 s), which
  runs in the connection task so a client that never handshakes holds only its own slot.

**Connection caps** (`listen::ConnCaps`; a connection over a cap is closed). An address counts as itself, an IPv6
client by its /64, and this machine's own addresses one by one.

- HTTPS: 256 in total, 32 per address.
- HTTP total (`PlainCaps::of`): twice the in-flight cap plus `KEPT_FOR_THIS_MACHINE` (64), within 256 and
  `plain_ceiling`: the soft open-file limit less `OTHER_FILES` and the HTTPS connections, between 256 and 2048.
- Other hosts together get the total less the 64, so they cannot shut out a Blue Iris on this machine; one
  address gets at most half of that, and this machine's own the 64 on top.
- Per address on HTTP: 32. An address `detection_clients` permits gets the in-flight cap plus
  `OVER_INFLIGHT` (16) instead when that is larger, so a busy Blue Iris meets the detection API's own 503 and not a closed connection.
- The systemd unit and the launchd plist set the soft open-file limit to 4096, which fits the whole 2048; a test
  reads both.

### The plain port

Plain serves `open_routes` only (`server::plain_gate`). On the plain port:

- a browser GET/HEAD gets a 308 to HTTPS; under a foreign host a 403; while HTTPS is down a 503;
- a non-browser GET/HEAD `/` gets 200 JSON (Blue Iris's online check, `blue_iris_root`; a 403 there shows
  "AI is offline" in Blue Iris);
- anything else gets 403 JSON;
- a request with `Authorization` there is refused uncounted (the API token is for HTTPS only), and an
  open-path upload is drained by `detect::drain_refused`, under the same slots;
- `guard::legacy_cookie` clears the `bop_admin` cookie of earlier versions;
- no HSTS (with a self-signed certificate it would make the browser's warning impossible to click through).

Every redirect target goes through `safe_next`; a refused non-GET's `next` is its same-host `Referer`
(`guard::referer_on_host`). Icons and the manifest stay open routes, because browsers fetch them without
cookies.

### Everything else is HTTPS and signed in

Every other route is HTTPS and signed in, every address alike (`admin_only` -> `auth::authenticate`). A
request passes with one of:

- a `__Host-bop_session` cookie;
- `Authorization: Bearer <API token>` (`admin_token.rs`, read per check; wrong tokens count in their own
  per-address `admin_failures` bucket, with no /64 tier);
- the metrics token (`auth/metrics-token`, `admin-token --metrics`), which passes only on exactly
  `GET|HEAD /prometheus` (`auth::Scope::Metrics`); elsewhere it is a wrong token.

Further rules of the signed-in routes:

- `X-Prism-Poll: 1` (or the `__Host-bop_poll` cookie) marks a poll, which leaves the session's idle clock
  alone.
- `users.json` missing -> browsers get 303 `/setup`; broken -> 503, never setup.
- `GET /setup` takes `auth/.lock` only to make a code. One that is there is found without it
  (`accounts::setup::ensure_code`), so that a process stuck with the lock does not hold up every request. The
  code is read before `users.json`, because the first account is written before its code is deleted.
- Unauthenticated answers are `no-store`.
- HTML pages get the user name at `<!--bop:user-->` and the zone at `<html data-tz="<!--bop:tz-->">`
  (`auth::personalize`; the outer `auth::fill_zone`, inside only `guard::security_headers`, fills the zone on
  pages without a session).

User view: [Signing in](guides/network-and-accounts.md#signing-in) and
[The metrics token, for Prometheus](guides/network-and-accounts.md#the-metrics-token-for-prometheus).

### Host names and cross-site requests

- Signed-in and login routes answer only under an IP address, `localhost` or an `allowed_hosts` name
  (`guard::foreign_host`, checked in `admin_only` and `login_only`, and by the plain port before its
  redirect), against DNS rebinding.
- A write to an open route (the detection API) that a browser sends, told by `Origin` or `Sec-Fetch-Site`, needs
  the same Host and an `Origin` equal to it (`guard::open_post`). One without either header passes under any
  name, because Blue Iris sends none and may call the server by a name; open GET routes ignore the Host (test
  `open_routes_ignore_the_host`).
  `GET /v1/config` is open and applies the Host check and sign-in itself.
- CSRF on TLS: `Origin`/`Referer` must be `https://<Host>`, and `Sec-Fetch-Site: same-site` is refused
  (`guard::csrf`).
- `direct_local` (loopback, no forwarding header) is only an extra condition, never a way in, for
  `/v1/fs/pick` and token rotation.

- Open routes say that something failed, never why: `VisionDetectionResponse::for_open_route` (`api.rs`) swaps in the public
  text, `/v1/status` gives `detail` only for a model that is still loading, and a failed update check points to
  the log. The signed-in pages and `/v1/test/detect` keep the reason.

User view:
[Other sites, host names and proxies](guides/network-and-accounts.md#other-sites-host-names-and-proxies).

### Commands shown to a person

- **`cli/shown.rs` words the commands a person copies** (first account, forgotten password, API token, SAM 3
  login, the fetch of `auto_download: false`): the whole line for this install (`shown_for`: exe folder,
  config file, account) and one note on how to run it there (`ShownCommand`). Commands named in passing stay
  short (`` `blue-onyx-prism setup-code` ``). Under a command's error or list that names some, one line on
  stderr says what the short name stands for here. Under a list a second one says how to run them
  (`shown::explain`); under an error it does not (`shown::explain_error`), because the error may ask for
  administrator rights or another account. The log lines on signing in and on the
  API token show the whole line; most others stay short. An installed service (`installed`): PowerShell as
  administrator, or `sudo -u <account>`; started by hand: the plain command. In a container
  (`system_info::in_container`, the one reader of `BOP_IN_CONTAINER`): `docker exec`, with `-it` only for a
  command that asks something.
- An error that knows no command (`users.json` refused) ends with `if_refused`: one fixed sentence per system and
  the address of the guide's repair,
  [The service may not read its own files](guides/troubleshooting.md#the-service-may-not-read-its-own-files). It does
  not look at who owns the file: that does not say which account the service has, and a `chown` of a shown path
  would follow a link.
- A running service hears only of its own downloads (`runner::watcher::spawn_watcher`), so the fetch command's
  note ends with the restart (`fetch_for`).
- A command to copy has `NAME` where a name goes, never `<name>`, which a shell takes for a file.
- **`/setup` shows the line, `/login` never does**: whoever reaches the port reads `/login`, so its text is fixed
  and names no folder, config file, account or container. `/setup` is open only while no account exists.

### Sign-in attempts and lockout

`/login`, `/logout`, `/setup` (`login_routes`):

- a per-address `FailureLimit::reserve` before hashing;
- lockout decided with in-flight attempts counted as failures (`accounts::process::Attempts`);
- a `Logins` permit;
- the result written after the answer (`auth::pages::record_later`);
- a new session id each time.

**Reading the body.** Anyone on the network reaches these routes before signing in, so the whole body has
10 s from the first read of it (`deadline::total_body`, `BODY_TOTAL_TIMEOUT`), however it trickles in. Past
that the answer is 408 and the connection closes. Hashing and the wait for a permit come after the body and
are not counted.

**IPv6 /64 tier.** It keeps `NET_RETAIN` (16) failures and refuses at `NET_MAX_FAILURES` (10) from
`NET_MIN_ADDRESSES` (4) addresses; fe80 is per address.

**Hashing permits.** One address holds at most all permits but one; an attempt over its share waits its turn
within `hash_wait` (`Logins::acquire`).

**Per-account lockout.**

- Lockout only waits (doubling to 15 min from 20 in a row); it never disables, a deliberate departure from
  SP 800-63B-4, because a lockout anyone could cause would be an outage. A legacy `disabled` loads as a wait.
- The stored count stops at `lockout::MAX_STORED_FAILURES` (99), so earlier builds never disable.
- A trusted device skips the wait until `DEVICE_FAILURE_BUDGET` (10) failures, in-flight included
  (`Attempts`).

**Re-checking the password.** The Config page's Accounts tab (`server/accounts.rs`) re-checks the current
password through the same path (`server::accounts::reauth`): wrong = 403, never 401; the API token is refused.

User view: [Wrong passwords](guides/network-and-accounts.md#wrong-passwords).

### Accounts store

Accounts (`src/accounts/`):

- `auth/users.json` fails closed: only a missing file is setup mode.
- Argon2id behind a hashing semaphore.
- Every `auth/` read-modify-write is under `auth/.lock` (`accounts/lock.rs`), and never while hashing. An
  account change fails closed without the lock; only the [TLS certificate](#tls-certificate) may go on.
- Sessions and device cookies (`accounts/sessions.rs`, `devices.rs`, `cookies.rs`) store only SHA-256 of their
  ids.
- A new account starts at a random `generation` and a device stores its account's `created` (compared by
  equality), so a re-created name inherits no session or device trust. `Auth::flush` prunes both for removed
  accounts.
- One `accounts::Auth` and one `Logins` per process (`runner`), flushed at shutdown.

User view:
[Passwords and how they are stored](guides/network-and-accounts.md#passwords-and-how-they-are-stored).

### Where the auth files live

Every auth file (accounts, sessions, devices, setup code, API token) is under `Auth::data_root()`, the start's
data root, never `running()`: a generation restart that changes `download_dir` only warns.

### TLS certificate

TLS (`tls.rs`):

- self-signed ECDSA P-256 in `<data root>/auth/tls/` (`private_dir.rs`: 0700/0600, protected DACL);
- an `auth` or `auth/tls` that is any reparse point (cloud-file placeholders too) is refused (`refuse_link`);
- names the `bind_address` of the time it is made, when that is one address (`Identity::of_this_machine`); a later
  change of address does not replace it;
- stable (browsers remember the exception per certificate), renewed under 30 days left, reloaded on file
  change; files that do not load or are gone are one warning per change, and the one in memory keeps serving. They
  are tried again at each check (at most every `tls::CHECK_EVERY`, 10 s), because a repair of their rights does
  not change their time or size;
- one writer: the service, `setup-code`, `tls-fingerprint` and `tls-regenerate` write the pair only under
  `auth/.lock`, and all but `tls-regenerate` read it again under the lock and use what another process made
  meanwhile (`tls::make_pair`), so a printed fingerprint is that of the certificate in use (until the service
  renews it: `tls-fingerprint` prints one that is due for renewal and leaves it). The key is written before the
  certificate, so a pair that does not go together is judged only under the lock. A good pair needs no lock, and
  a handshake never waits for it (`Resolver::refresh` has its own thread);
- when the lock cannot be had: if locks do not work there at all, the certificate is written without one, with a
  warning. If another process still holds it after `tls::LOCK_WAIT` (5 s, so that process is stuck), a command
  stops with an error and writes nothing. The service puts off renewing a certificate that is still valid, but
  replaces a missing, damaged or expired one without the lock, so that HTTPS does not stay down;
- own `tls_cert_path`/`tls_key_path` are config-file only and never written;
- `tls::pinned_client` (reqwest pinned to the cert's SHA-256) serves the CLI's `diagnostics`, the load test
  and `tests/common`'s `admin_client`;
- no page shows the fingerprint (it would prove nothing).

User view: [Trusting the certificate](guides/network-and-accounts.md#trusting-the-certificate).

### Retired `allow_remote_admin`

`allow_remote_admin` is retired: read, `skip_serializing`, warned. `true` at start = one token rotation, with
the marker `auth/.token-rotated-v1`.

### Sign-in unit tests

`test_util::from_peer` adds `Transport::Tls` and the seeded `TEST_SESSION` (`seed_tester`,
temp data roots only) unless the request is `anonymous` / `plain` / `bearer` / `as_peer(PUBLIC)`.

## Runtimes and libraries

Blue Onyx Prism runs models on two inference runtimes it loads at run time, never links at build time:
OpenVINO (the `openvino` crate, through `openvino-finder`) and ONNX Runtime (the `ort` crate, load-dynamic).
Both are downloaded on demand into the download root (see [Resources and
downloads](#resources-and-downloads)), or taken from a folder you name. This area says where each library is
looked for, where its pins live and how a new version reaches an install that already runs. The calls into the
runtimes themselves are in [Backend](#backend).

Key files: `src/backend/libs.rs` with its parts in `src/backend/libs/` (`ov.rs` OpenVINO, `onnxruntime.rs`,
`cuda.rs`, `loader.rs` how a library is opened), `src/backend/ort.rs`, `src/resources/catalog/`,
`src/resources/manager/in_use.rs`, `src/setup_onnxruntime.rs`.

### OpenVINO runtime

- **A named folder without the library counts as not named**, for `openvino_dir` and `onnxruntime_dir` alike,
  so a deleted, empty or mistyped folder never keeps the service from starting. The downloaded runtime is planned,
  used and updated instead. A folder with the library is the user's, never updated or replaced.
  - Until ours is installed, the system's OpenVINO is loaded where there is one (`libs::openvino_source` is what
    the load and the warning ask). It never counts as installed, with a useless key as without one: it may be too
    old or not load, and ours stays planned, so the server starts all the same and says what to download.
  - Where another OpenVINO is loaded, the system's or one from a folder the config no longer names, a model that
    lacks only ours neither fails nor waits for it: it runs on its device or what that falls back to
    (`registry::plan::runs_without_ours`).
  - The rule is asked in one place per runtime: `Config::usable_openvino_dir` (`libs::holds_openvino`, the
    loader's own search) and `OrtLookup::source`. `Config::openvino_dir_effective` builds on the first, so the
    load, the plan and the elevated run's preflight see the same folder.
  - The choke point admits the folder it is handed at the load: a library that appears in a named folder after
    the preflight is judged there ([Elevated runs](#elevated-runs)).
  - `provision::folder_warnings` says which key, which folder, what belongs there, what is used and what to do:
    in the log at every server start, and on Home (made with the generation's plan, so a page reads no disk for
    it). An `OPENVINO_INSTALL_DIR` set outside the process wins over the key, and the text says so; Home shows it
    beside the warning about what the variable overrides. The config is never rewritten.
- **`OPENVINO_INSTALL_DIR` set outside the process wins over ours too**, unless it names the folder ours is
  downloaded into (`libs::openvino_dir_instead_of`). With the library in its folder it counts as installed, like
  `openvino_dir`: ours is neither downloaded nor updated, and when it does not load and no other runtime does,
  the start ends with that error. Without it, it does not count, `folder_warnings` names
  the variable, and ours would not be used (`resolve::openvino_unused`): no plan, change of device or
  *Resources* row needs it (`resolve::needed_here`), no device is offered with its download, and one that a
  person downloads starts no generation. Only beside an OpenVINO of the system does ours stay planned, so that
  the server starts also when that one does not load, until ours is installed.
- OpenVINO is found through `openvino-finder`. The folder is `openvino_dir`, else `<download root>/openvino`,
  else `openvino` beside the program. When it has the library, `OPENVINO_INSTALL_DIR` points the finder at it on
  Windows, and on Unix `backend/libs/ov.rs` loads `openvino_c` from it by path. Without such a folder the finder
  looks for the system's: other variables, the OS library path, the folders of Intel's packages.
- A process keeps the first OpenVINO library it loads, also one that is too old or fails to start; on Windows it
  keeps the folder it put in `OPENVINO_INSTALL_DIR` even before that, which is never one without the library.
  From then on (`libs::openvino_folder_fixed`) a changed `openvino_dir` needs a process restart; until then
  *Restart server* applies it, and the pending changes say so (`config_merge::pending`; ONNX Runtime alike).
  Not on Linux and macOS after a load that failed halfway: the libraries under OpenVINO that `ov.rs` loaded
  first stay (`PRELOADED`), so a repaired or another folder can need a process restart, and no page says so.
  When a library loads but its core fails, the error names it (`libs::diagnostics`). Home counts the loaded one
  as another OpenVINO only when it is not in `<data root>/openvino`
  (`pages::welcome::another_openvino_runs`).
- **OpenVINO pins.** A `.0` release is in Intel's `packages/<year>.<minor>/`, a patch release in
  `.../<year>.<minor>.<patch>/`.
- Per bump, check the `rhel8` archive's `GLIBC_` / `GLIBCXX_` needs (2026.5.0: 2.27 / 3.4.22) and run the iGPU
  check on the bump's branch ([release checklist](RELEASE_CHECKLIST.md)).
- A bump recompiles every GPU model once and leaves the earlier blob in its cache subfolder, because the cache
  key ignores the runtime version.

### ONNX Runtime

- ONNX Runtime is looked for in this order: `onnxruntime_dir` in the config, else `ORT_DYLIB_PATH`, else
  `onnxruntime/<flavor>/` named by `onnxruntime/active.txt`, else the old flat `onnxruntime/`, else any flavor
  dir. The full row: [`onnxruntime_dir`](reference/config.md#the-config-file).
- A process loads one ORT library only and keeps it: once it holds one, the lookup (`OrtOptions::lookup`) gives
  that one whatever the config says, so *Restart server* with an `onnxruntime_dir` that was changed, mistyped or
  removed goes on with it (the change stays pending until a process restart). `Runtimes::new_with` logs the
  library that waits.
- A device whose flavor is installed while the process holds another one can be chosen all the same
  (`DeviceOption::after_restart`, `resolve::restart_options`): the choice is what makes
  `Resolution::ort_activation` write the flavor to `active.txt` for the next process. The first model that
  uses ONNX Runtime decides, the default model before the others. Not where the library is the user's.
- `onnxruntime/cuda-libs` (opt-in NVIDIA wheels, ~1.9 GB) is preloaded by path before the CUDA provider loads.
- **Pins per flavor** live in `src/resources/catalog/`:
  - `ONNXRUNTIME_VERSION` for cpu/directml/coreml: the last release with a DirectML package;
  - `ONNXRUNTIME_CUDA_VERSION` for cuda;
  - `DIRECTML_VERSION`;
  - `CUDNN_VERSION`, which must stay < 9.11 while the CUDA 12 lane covers Pascal (a test checks it).
- Which compute capabilities each ORT CUDA build has kernels for: `catalog::ORT_CUDA_BUILDS` (by OS and
  version).
- The `ort` crate is built without an `api-NN` feature, so any ORT 1.17+ library loads. Never add one above
  the oldest pinned flavor.

### ORT sources

github.com/microsoft/onnxruntime answered 404 from 2026-11-18 and answers again by 2026-12-14; the pins stay
on NuGet and the CUDA 12 feed.

- cpu/coreml/directml are nuget.org packages (`Microsoft.ML.OnnxRuntime[.DirectML]`, `Microsoft.AI.DirectML`).
- cuda is `Microsoft.ML.OnnxRuntime.Gpu.{Windows,Linux}` from Microsoft's `onnxruntime-cuda-12` Azure DevOps
  feed (`catalog::ORT_CUDA12_FEED`), because nuget.org's GPU packages are CUDA 13, which has no Pascal.
- The feed 303-redirects to signed `vsblob.vsassets.io` URLs, which are kept out of logs and state.
- `Layout::NugetOrt` keeps only the target's `runtimes/<rid>/native/`.
- Pins verified: Microsoft author signature, content hash, Authenticode on the Windows DLLs. The feed has no
  nuget.org countersignature or owner record.
- A feed package can be built from another commit than the release tag (1.32.0: 48bf328, the tag fab30a4).
  When bumping, compare the nuspec `Commit` with the tag and say it in the `ORT_CUDA_BUILDS` row.

### Runtime updates

An outdated runtime is updated in place, or, while a process has it loaded, staged as
`<parent>/.<name>.pending` and swapped in by the next process before it loads. The flow is drawn in [Resources
and downloads](#resources-and-downloads).

- `manager::in_use`: every loader holds a shared lock on `.<name>.in-use`. This covers OpenVINO, ORT flavors
  and `cuda-libs`.
- A pin bump reaches existing installs: OpenVINO and cuda-libs record their version; the old one stays usable
  until the new one is in.
- A large update without `allow_large_downloads` is only offered, not downloaded.
- A catalog model whose manifest names another version is re-downloaded, except
  [a file that is not ours](#the-users-own-model-files); a model without a manifest stays.
- A folder is replaced as a whole only when `manager::exclusively_ours`: our manifest, not `merged`, nothing
  else in it.
- An install into a folder holding other files (`--dir`, `--dest`) is merged file by file and marked `merged`.

## Backend

`src/backend/` is the only place `unsafe` is allowed. It puts both runtimes behind one `Backend` enum
(`OpenVino | Ort`), finds the machine's devices, ranks them, and turns a model's device spec into an ordered
list of load candidates. A model's worker walks that list: it compiles and warms up on each candidate until
one works, CPU last. `select.rs` decides what can run and in which order, `plan.rs` what one model tries, and
the worker (`src/worker/run/load.rs`) does the trying; the registry (`src/registry.rs`) and the supervisor
(`src/supervisor.rs`) decide when a model loads again.

Key files: `src/backend/mod.rs`, `src/backend/device.rs` with its parts in `src/backend/device/`,
`src/backend/ort.rs`, `src/backend/ort_plan.rs`, `src/backend/spec.rs`, `src/backend/detect.rs`,
`src/backend/select.rs`, `src/backend/plan.rs`, `src/backend/vram.rs`, `src/backend/hang.rs`,
`src/backend/memory.rs`, `src/backend/load_guard.rs`, `src/worker/run.rs`, `src/worker/run/load.rs`,
`src/worker/reap.rs`.

### Model load and fallback

One model's load, from the ranked candidates to Ready or Failed, and the later retry of a better device.

```mermaid
flowchart TD
  accTitle: Model load and fallback
  accDescr: The worker walks the ranked candidates. A device that hangs is skipped. Each other candidate is compiled and warmed up. A memory failure of the first candidate of a replacement retires the old worker and retries once. A warm-up past the timeout, or one that fails while another slot still runs, hands the backend to a reaper. Failures move to the next candidate, CPU last; none left means Failed. A model on a fallback gets its better device tried again later by the supervisor.
  rank["select.rs ranks the devices; plan.rs turns them into candidates (plan_for, auto_candidates)"] --> next{"Next candidate?"}
  next -->|"none left"| failed["Failed: every device failed"]
  next -->|"yes"| hung{"Does this device hang? (hung_device; asked again under the runtimes lock)"}
  hung -->|"yes: skipped as a lost device"| better
  hung -->|"no"| load["load_on: compile under the runtimes lock, then warm-up"]
  load -->|"warm-up past WARM_UP_LIMIT, or failed with a slot still running"| reap["Reapers::hand_off: a reaper thread frees the backend"]
  reap --> room
  load -->|"compile or warm-up error"| room{"First candidate, LoadFailure::Memory, replacement beside a serving worker?"}
  room -->|"yes: make_room retires the old worker; same candidate once more"| load
  room -->|"no"| better["First Memory or DeviceLost failure kept as Better"]
  better --> next
  load -->|"loaded"| ready["Ready (fell_back as the plan marked that candidate)"]
  ready -->|"Better kept: supervisor retry_better, 5 min doubling to 1 h"| retry["Replacement on the better candidate only, beside the serving worker"]
  retry -->|"Ready: finish_replacement swaps it in"| ready
  retry -->|"fails: the serving worker stays; a failure that will not pass ends the tries"| ready
```

- `select.rs` builds the ranked, pure `DeviceOption` list and the `auto` pick; `plan.rs` turns it into
  per-model load candidates: compile + warm-up, falling down the list, CPU last (`try_candidates`).
- A failure is classified by `LoadFailure` (`backend/plan.rs`): `Memory`, `DeviceLost` or `Other`. Only the
  first two may pass, so only they are kept as the better device to try again (`Better`).
- A memory failure retires the old worker and tries again (`LoadFailure`, `make_room` in
  `src/registry/reload.rs`). This happens only for the first candidate of a replacement loading beside the
  worker that serves; the old worker is retired and the same candidate tried once more.
- A warm-up past `backend::hang::WARM_UP_LIMIT` (180 s) abandons that device: the backend is handed to a
  reaper (`worker/reap.rs`), which frees it once the device answers, and the next candidate is tried.
- A warm-up that fails in another way goes to a reaper too while one of its slots still runs. With none running
  the worker frees the backend itself, before anything else is tried. The retry after a memory failure needs
  that memory, so it waits up to 2 s (`FREED_WAIT` in `worker/run/load.rs`) when a reaper frees that copy.
- A device that hangs is skipped ([Hung devices](#hung-devices)).
- A model on a fallback after a memory or device-lost failure retries the better candidate (`retry_better`):
  the supervisor starts a replacement on that candidate only, beside the worker that serves, which takes over
  only when it is Ready (`finish_replacement`).
- The registry's side of a reload (the replacement beside the old worker, `Slots::pending`) and the
  supervisor's backoff are in [Registry and workers](#model-registry-and-workers).

### Hung devices

A device hangs while a call into it does not return. Until it answers, or the service is restarted, no model
is loaded on it: the candidate walk skips it (a reload lands on the next device, the CPU last), the supervisor
holds its upgrade tries, and `ModelRegistry::retry_better` and the benchmark refuse it. They all ask
`Reapers::hung` (`worker::reap::hung_device`), which answers from two sources:

- **Marks** (`backend::hang::Hangs`), for a hang no reaper waits on. A mark lives as long as a token the
  blocked call owns, so it ends when the call returns, with a result, an error or a panic. It takes no
  reaper's place. Marks belong to the process: *Restart server* on the web UI does not clear them.
  - The stuck watchdog's mark counts at once; it is made before the model is Failed (`collect_watched`).
  - A worker that stops with an inference in flight marks its device while it cancels it (`WorkerCtx::run`),
    until its engine is freed: OpenVINO's cancel waits for the device. It counts `BLOCKED_AFTER` (30 s) after
    that inference started.
  - `OrtBackend`'s `Drop` waits a bounded time, then leaves the session thread behind and marks its device,
    one mark per backend. The earliest of the inferences still running decides from when it counts:
    `BLOCKED_AFTER` after its start, or for a session that never answered, once the warm-up has had
    `WARM_UP_LIMIT` (180 s): a first inference can be slow. With none running it counts `BLOCKED_AFTER` after
    the drop: a session that only frees slowly sends no model to the CPU.
- **Reapers**, each from the instant its caller gave: at once after a warm-up timeout, `WARM_UP_LIMIT` after
  the start of a warm-up that was stopped or failed in another slot, `BLOCKED_AFTER` after the oldest running
  inference of an engine given up on. While all `MAX_REAPERS` are busy a new hang could not be freed. So no
  device is tried then that one of them frees a backend of, counted or not, and no device but a CPU once they
  all count; that alone is not shown as a hung GPU.

Rules:

- A CPU is never hung: it is the last fallback.
- A model already serving on that card is not moved: it stays until its own inference gets stuck.
- Devices are compared as cards (`hang::same_card`): CUDA, TensorRT, DirectML and OpenVINO on one card are one
  GPU, whatever their numbers; without a detected adapter, the same runtime, kind and number. Limit: only
  Intel GPUs are counted for `openvino:gpu.N`, so where OpenVINO lists another vendor's card as `GPU.0`, a
  hang on bare `openvino:gpu` does not keep `openvino:gpu.1` from being tried.
- `load_on` asks again once it holds the runtimes lock: that wait can last another model's compile.
- The text of `Hung` reads as `LoadFailure::DeviceLost`, so the device stays the better one to try again.
- `backend/` never depends on `worker/`: the marks are in `backend/`, the reapers read them.
- Not seen: a hang inside a compile, a compiled model dropped before its backend exists, a backend leaked past
  `MAX_REAPERS`, the benchmark's own inference (no watchdog), the time before the watchdog fires (two request
  timeouts), and a hang in another process.
- Not seen either: an ONNX Runtime session that hangs in a warm-up which was stopped or failed in another slot,
  from about 12 s after that (its reaper has given it up) to 180 s after the start (its mark counts).

### Runtime wrappers

- `unsafe` is allowed in `src/backend/` only (`#![deny(unsafe_code)]` elsewhere), and every block has a
  `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks`, the lint policy in `src/lib.rs`).

- **OpenVINO wrapper** properties: `CACHE_DIR`; f16 on GPU, f32 for the models that need it; and
  the GPU hint: the hardware profile's choice or `performance_hint`, LATENCY by default on an integrated GPU,
  THROUGHPUT on Arc.
- Cache dir: `<cache>/openvino-<device>-<prec>/<stem>-<key16>/`, one per model file with its `model.txt`.
  TensorRT likewise in `tensorrt/`.
- The CPU cache hash ignores precision, so the precision is part of the folder's name: a model that moves from
  f16 to f32 compiles once more, and the unused folder goes with the sweep.
- **Precision** (`device/compile.rs`, `needs_f32`): f32 for `catalog::F32_MODELS`, by file name, and for every
  trained RF-DETR, by its record and only with DETR ports. It holds on a CPU too (f16 is the default on ARM);
  on a GPU an explicit `gpu_precision` wins. The family `rfdetr` in the config does not count: stock RF-DETR
  nano to base have it too and run in f16.
- `LoadRequest::no_cache` also turns off ORT's TensorRT/CoreML caches.
- `ort.rs` holds all `ort` crate calls. Its crate-free rules (dependency checks, env switches, shape
  pinning) are in `ort_plan.rs`.
- `pdh.rs` owns the Windows PDH query handles.

### Devices and memory

- `spec.rs` parses device specs (below).
- `detect.rs` finds GPUs (DXGI / sysfs / Apple).
- `vram.rs` reads free GPU memory live (NVML / DXGI / amdgpu sysfs), never through a CUDA context.
- `memory.rs` reads the commit charge.

### Device spec

The device spec is the `device` value in the config or a model entry, and `--device`. The specs:

| Spec | Meaning |
|---|---|
| `auto` | The default: the ranked pick below |
| `openvino:gpu[.N]`, `openvino:cpu`, `openvino:npu` | OpenVINO devices |
| `ort:cuda[:N]`, `ort:tensorrt[:N]`, `ort:directml[:N]`, `ort:coreml`, `ort:cpu` | ONNX Runtime execution providers |
| `GPU`/`GPU.N`/`CPU` | Legacy: mean `openvino:*` |

- The `auto` ranking: discrete GPUs by VRAM, then integrated, CoreML, CPU last; CUDA is skipped for a GPU the
  build has no kernels for. The full order: [Hardware and device
  selection](guides/devices.md#hardware-and-device-selection).
- A model with results in `benchmark.json` orders its `auto` devices by measured speed, those that refused
  too many burst requests after the others and the CPU still last (`benchmark::speed_order`,
  `Selection::apply_measured_order`). The order is computed at each start, not saved.
- NPU is never ranked by `auto`; only a model's benchmark results can put it in its order.
- ORT needs `.onnx` files.
- `ort:cuda:N` counts as the CUDA driver does (`select::cuda_ordinals`): when `CUDA_VISIBLE_DEVICES` hides some
  of several cards, only the others are offered. Without an answer from the driver N is the position among the
  NVIDIA cards, and with more than one the option names no card.
- `OrtProbe.version` is the loaded library's version. The resolver's hypothetical probe carries the version
  the plan installs.
- CPU inference uses all physical cores but one (`backend/cpu_threads.rs`; on machines with at least 4
  physical cores, unless `intra_threads` is set).
- ORT thread pools do not spin.
- Benchmarks of CPU devices and training helpers run below normal priority (`backend/priority.rs`).
- Windows CPUs with AMX but no AMX-FP16 get `ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16` unless it is set, because
  OpenVINO's AMX kernels raise #UD there (`backend/cpu_isa.rs`).
- RT-DETR runs on CoreML only with every input dim pinned, because a dynamic batch dim aborts MPSGraph.

### `onnx_rewrite/`

- `ort:coreml` loads a cached copy of the model without HardSigmoid/HardSwish/opset<13 Split, so CoreML takes
  the graph as one partition.
- The rewrite works at the protobuf wire level; the copy is kept in `cache/coreml/`.
- `BOP_COREML_REWRITE=0` turns it off.

### Command line load guard

The command line load guard (`load_guard.rs`) keeps commands from loading code they should not. The user's
view: [Commands run as administrator or
root](guides/network-and-accounts.md#commands-run-as-administrator-or-root).

#### Command classes

- Every CLI command has a `Class`: NoRuntime / LoadsRuntime / RunsTools / both.
- `cli::command_class` is exhaustive, with no wildcard. The console server is both; the service exe installs
  none.
- Only NoRuntime latches: a runtime load or tool start there (`libs::prepare_environment`, `open_path`, the
  CUDA probes, `preload_cuda_libs`, `OrtRuntime::new`, export `Tree::spawn`) is an internal error naming the
  command.
- A command that loads no runtime finds system CUDA by its files (`resolve::system_cuda`).

#### Elevated runs

- Elevated runs are Windows TokenElevation or SYSTEM, Unix euid 0, Docker user 0.
- They preflight their folders (`cli::preflight_config` + `guard_preflight`, the server's `--openvino-dir` /
  `--onnxruntime-dir` too), and every choke point admits again.
- Admitted (`load_guard/folder_rule.rs`) = changeable only by Administrators, SYSTEM, TrustedInstaller and
  this account (`acl::admin_only_writers`). On Unix: root or the user, no group/other write; sticky and
  `SUDO_UID` ancestors are allowed.
- A link above is judged by its own DACL (inherit-only entries skipped).
- A drive root above is judged without DELETE (`acl::ROOT_REPLACE_BITS`, `is_drive_root`), because Windows
  never deletes or renames one.
- Depth per folder:
  - `Depth::Tree` for runtime folders, `tools` and a retry's `<run>/work`;
  - `Depth::Files` for system CUDA folders: the entries directly inside, a link judged at its target;
  - `Depth::Shallow` for the training folder, a tool's cwd and one library.
- A missing path is judged by the folder it would be made in.
- Only AdminOnly verdicts are cached. `forget` drops those of a folder that something was put into
  (`in_use::place`, `before_load`).
- Refusals fail the run (`load_guard::refusals()`).

#### What an elevated run pins and skips

- An elevated run also pins the finder's `openvino_c` (`pin_openvino_c`).
- It admits `cuda-libs` before `PATH` / `AddDllDirectory`.
- It swaps in no staged update, settles no set-aside install and takes no download lock for one
  (`manager::before_load`, `leftovers::recover_missing` / `settle_set_aside`).
- It reads no compiled-model cache (`load_guard::no_cache`).
- System CUDA comes from the PATH it started with plus `CUDA_PATH`, never the Windows folder, System32,
  SysWOW64 or Sysnative (`libs::cuda::without_system_folders`). A relative `CUDA_PATH` names nothing.
- A found folder that fails is skipped with one warning (`load_guard::passes`, which records nothing; none
  left = not found). Only a named one (`CUDA_PATH` / `CUDA_HOME`, the ORT dir, `cuda-libs`) is refused.
- A folder that passes goes first on the PATH.
- The TensorRT presence check uses the same search (`libs::cuda_search_dirs_here`).

#### Root writes only where nobody else leads the way

- On Linux and macOS a command that writes (`cli::command_writes`, exhaustive, no wildcard) refuses as root
  unless the config file, its folder, the data root, every folder it writes to, and every folder and link above
  them belong to root or `SUDO_UID` (`cli/root_run.rs`, `load_guard/owner.rs`). The service's account can edit
  its config and plant links in its folders, so it could otherwise steer what root writes.
- Only the owner counts, not the mode. `diagnostics` is asked as well, though it only reads:
  its zip holds the config file and the logs. Never asked: the server, `service`, other read-only commands, and a container
  (`BOP_IN_CONTAINER=1`), where the published port and the volume are the boundary.
- As a second line, the files of secrets, the locks of accounts, downloads, runtimes and children, the downloads
  themselves and what is extracted are opened by
  `private_dir/nofollow.rs`: never through a link, as root never a file with a second name, and mode and owner
  are set through the open file.
- Windows has no such refusal: an elevated command holds the folders of secrets (`auth`, `tools\hf`) open while
  it sets their permissions and writes (`private_dir::hold`, `acl::hold_folders`), so none can be swapped for a
  junction. Elevated downloads still write pinned, hash-checked files by path.

User view: [Commands that write, run as root](guides/network-and-accounts.md#commands-that-write-run-as-root).

#### Windows elevated PATH

- On Windows an elevated run that loads or starts something has a PATH of System32, the Windows folder,
  Wbem, Windows PowerShell and admitted folders.
- Its tools get the system folders only (`libs::child_path`).
- NoRuntime commands keep theirs (`load_guard::uses_none`).
- Hosted CI runners are elevated, so the Windows smoke runs its runtimes from `C:\Program Files\bop-ci`.

## Model families

A model family is the code that knows one kind of model's inputs and outputs: it turns a decoded frame into
the input tensor and the raw outputs into boxes. The worker picks the family from the config's `family` (or
from the output shapes with `auto`) when the model loads, and checks it on the warm-up's outputs, so a
mismatch fails the load instead of every request.

Key files: `src/model/` (`src/model/mod.rs`), `src/model/record.rs`, `src/model/name.rs`, `src/model/coco.rs`.

### Families and their tensors

| Family | Models | Inputs -> outputs |
|---|---|---|
| `yolo26` | YOLO26/YOLOv10 end-to-end | `[1,300,6]` |
| `yolo5` | YOLOv5 | `[1,N,5+C]` + NMS |
| `yolo8` | YOLOv8/9/11/12 | `[1,4+C,A]` + NMS |
| `detr` | D-FINE, RT-DETRv2 trained here | `pixel_values` -> `logits/pred_boxes` |
| `rfdetr` | RF-DETR | same ports, ImageNet-normalized |
| `rtdetr` | RT-DETRv2, DEIMv2 | `images` + i64 `orig_target_sizes`; `labels/boxes/scores` |
| `auto` | any of the above | picked from the output shapes, and for a trained RF-DETR from its record |

- A trained RF-DETR has the ports of `detr`, so only a record tells it (`model::record`): `family` in
  `<stem>.yaml`, else `service_family` in `<stem>.provenance.json`; the first that names a family counts.
- `model::make_family` takes the model's path. The config's family wins unless it is `auto`; then the ports
  decide, and only where they say `detr` can a record make it `rfdetr`. A record left behind by another model
  therefore does nothing to one with other ports, but it does turn a D-FINE of the same name into an RF-DETR.
- It is read at each load, not when the model is added, so entries saved as `auto` are right too.
- A damaged or unknown record is passed over with a warning; it never fails a load.

### Model preprocessing

- A frame is letterboxed (YOLO) or stretched (DETRs) to the model's input size, as RGB f32 0..1, CHW.
- Static input dims win.
- Dynamic ones use `model::dynamic_input_size`: the catalog hint, then HF `preprocessor_config.json`, then
  RF-DETR 560, else 640.

### Name and class leaves

- `model/name.rs` (`normalize_name`) and `model/coco.rs` (`coco_class`, `same_class`, `map_label`) are
  std-only leaves.
- Parity tests cover `scripts/autolabel.py`, `train_model.py` (one extra alias on purpose), `export_model.py`
  and `assets/coco_classes.yaml`.

## Night / IR and verify

Every request gets a scene (day, night or IR) right after decode. The scene can change the model's threshold,
route the frame to another model, and trigger a second model that re-checks night person boxes. All of it is
off by default. The user's view, settings and measurements: [Night / IR detection](guides/night-ir.md).

Key files: `src/image_stats.rs`, `src/model/filters.rs`, `src/static_memory.rs`, `src/model/enhance.rs`,
`src/verify.rs`, `src/worker/verify.rs`, `src/benchmark/variant.rs`.

### Scene, filters and enhancement

- `image_stats.rs` gives each request a `Scene` (day|night|ir), computed in `prep.rs` after decode.
- `model/filters.rs`: night / per-label thresholds, aspect, min area, overlap suppression. All default off;
  applied in `src/worker/run/finish.rs` before `to_predictions`.
- `static_memory.rs`: per-camera static-box suppression.
- `model/enhance.rs`: `preprocess` / `night_preprocess`. The kept frame is always the original.

### Night model routing

- `night_model` routes night/IR frames, decoded, to another model's worker (`WorkItem::DetectDecoded`, weak
  `worker::Peers`).
- A forwarded frame is never re-forwarded.
- The model falls back to answering the frame itself while the night model is not served, not loaded or
  busy.
- `night_threshold` keeps the model and replaces its threshold (`LiveSettings::threshold_for_scene`).

### Verifier

- `verify`: `src/verify.rs` holds the pure decision, `worker/verify.rs` the per-worker lane.
- Night person candidates are re-checked by another model, fail-open.
- It never blocks the inference thread.
- A lane that panicked is started again ([Model health](#model-health)).
- It reads `VisionDetectionResponse.dropped`, never message text.
- `benchmark --variants` (`benchmark/variant.rs`) runs stats -> enhance -> filters like the service.

## Resources and downloads

Everything the service can download (runtimes, models, benchmark images, tools) is pinned in one catalog. At
each start the resolver works out, from the config, the hardware and what is installed, what is still needed;
the download manager fetches it on one thread, verifies it and puts it in place; provisioning makes the models
that wait for it wait with progress, and starts a new registry generation when a runtime lands. The user's
view: [`fetch`](reference/cli.md#blue-onyx-prism-fetch) and
[`list-resources`](reference/cli.md#blue-onyx-prism-list-resources),
[`/v1/resources`](reference/http-api.md#routes).

Key files: `src/resources/catalog/`, `src/resources/resolve.rs` with `resolve/detect.rs` (what is installed),
`src/resources/manager/` (`queue.rs`, `job.rs`, `manifest.rs`, `lock.rs`, `worker.rs` with `http.rs`,
`hash.rs`, `space.rs` and `install.rs` in `worker/`, `in_use.rs`, `leftovers.rs`),
`src/resources/extract/`, `src/resources/provision.rs`, `src/resources/status.rs`,
`src/resources/commands.rs`, `src/resources/hf_token.rs`.

### Downloads and staged updates

From a need to an installed runtime, including an update that waits for the next process.

```mermaid
flowchart TD
  accTitle: Downloads and staged updates
  accDescr: The resolver computes the needs from config, hardware and what is installed. The download manager fetches each one on one thread with Range resume, checks the SHA-256 and renames it into place. A runtime folder that a process has loaded gets the new version staged beside it as .name.pending; the next process swaps it in, before its first plan or before it loads the runtime; so does a later generation once no process has the old one loaded. An installed runtime that a model waits for starts a new registry generation.
  needs["resolve::needed: config + hardware + installed"] -->|"auto_download: queued"| dl["manager: one download thread, .downloads.lock"]
  dl --> get["Stream to .partial, resume with Range"]
  get --> sha["Check size and SHA-256"]
  sha -->|"model file"| model["Once all are there and no file that is not ours is in the way: each renamed into place, then the model's manifest"]
  sha -->|"archive"| staging["Extract the whitelist into staging, write .installed.json"]
  staging --> loaded{"Runtime folder of ours loaded by a process? (.name.in-use lock held)"}
  loaded -->|"no"| inplace["Atomic rename into place (or merged)"]
  loaded -->|"yes"| pending["Staged as .name.pending"]
  pending -->|"next process, or a generation once nothing has it loaded: apply_pending, before_load"| inplace
  inplace -->|"a model waits for this runtime"| gen["New registry generation loads it"]
```

**An install survives a power cut.** Its manifest vouches for its files by their size, so it comes last: every
file is synced before it gets its name, then the folder, then the manifest is written, synced and renamed into
place (`manifest::write_manifest`, the one writer, for downloads and exports). An archive is synced in its
staging folder; merged into a folder with other files, its manifest is moved last (`install::merge_dir`). Only
our own files are synced, never a whole models folder. A file system that cannot sync is no error, a full disk
is one (`fsx::sync_written`). On Windows the renames wait up to a second for a scanner that holds a file
(`fsx::rename_waiting`), except the one that notices a loaded library.

Before every plan the service applies what waits itself (`Provisioner::prepare`): for every runtime of this
platform in the download root, also one no model uses and one that has lost its library, when the staged copy is
the catalog's version (`in_use::waits_for_next_start`, `apply_pending`). The in-use lock refuses one that a
process has loaded. So a restart of the service or the program puts all of them in place, except in an elevated
server, which [never swaps one in](#what-an-elevated-run-pins-and-skips): there the texts say to start it once
without administrator rights (`in_use::next_start`, the one place for that advice; `in_use::to_use` for a
download that may not replace a copy in use), and the *Resources* row
keeps *Delete files*. When
the whole folder is gone, with its manifest, the staged copy is left alone and the runtime is downloaded again.

On Windows a rename that fails because the runtime is loaded stages the update too (`in_use::place`), which also
catches a process that takes no in-use lock.

Remove of a runtime holds the same lock exclusively until the deletion has ended (`in_use::ExclusiveUse`), and
is refused (409) while any process that could mark it has the runtime loaded, this one included, also when it
loaded but did not start. Without a working lock file nobody can tell, so it is refused too (500), with what
to do. Every start loads what is installed, whichever models are enabled, so for a runtime the server itself
holds the texts say to delete the folder by hand while the service is stopped (`status::remove_by_hand`). Not
for a loaded library outside our folder: that runtime is the user's.

An OpenVINO folder without its library is not marked in use, because nothing is loaded from it
(`libs::prepare_environment`). Its repair is put in place at once, and the watcher starts the generation that
loads it. The question is asked again just before the load: a library that came meanwhile is marked, and one that
comes later is not loaded by this generation.

### Free disk space

**The download manager leaves at least 1 GB free** (`manager::check_space`, the floor
`retention::MIN_FREE_MB` that collecting stops at too). The manager asks before the first request, for the
bytes still missing, on the volume they go to, and again before it unpacks an archive, for its unpacked size,
on the target's volume (`extract::unpacked_size`: exact for a zip, three times the archive for a tar.gz). A
refusal (`NoSpace`) is not retried: the error names the folder and what to free, what is downloaded stays for
the next try, an installed version stays in use, and *Download* or the next start tries again. When the free
space cannot be read, the download goes on. The SAM 3 route asks the same before it queues.

A training run (`training::preflight`) and a footage import (`training::import::disk`) keep a larger margin,
5 % of the volume between 1 and 5 GiB (`disk::margin`). Both ask before they are queued and again when they
run; a size of 0 bytes, which some network mounts answer, counts as unknown and refuses nothing. Before it is
queued, a training run also counts the environment and base weights that are missing (`tools_needs`); an import
counts its download and frames only.

**The room for a Python environment is asked for in one place, `prepare_env` (`export/stages.rs`), just before
it is built.** Every model export and every job of the training area comes through it, also one that waited in
the queue. It refuses before anything is fetched, run or deleted. It uses the download manager's check and
leaves the same 1 GB, not the larger margin: a setup that was interrupted has already deleted the environment it
replaces, and is then more likely to fit again. Two things take no room, by their measured size
(`stages::check_room`):

- the outdated environment, because it is deleted before the new packages are written;
- the wheels an interrupted setup finished (`tools/uv-cache/archive-v0`), because uv clones or hard-links them
  into the environment. They count only when the lock file in `tools/`, which names the lock of the last setup, is
  the one to install; nothing else of the cache counts.

`tools_needs` does not measure: it counts nothing for an environment that was finished once (its marker is
there), and the whole estimate for a missing or unfinished one.

### The user's own model files

**A model download or export never touches a file that is not ours**: it fails before it fetches or runs
anything and says which file is in the way and what to do (`manifest::not_ours_in_the_way`, checked again
before the first rename; not retried). Ours is a file with the hash of the pin or the one our manifest records
(`manager::is_ours`). A provenance file counts with the `.onnx`, because it tells of a trained model; an empty
file does not count. Every download of a model ends there (start with `auto_download`, a device change,
*Download*, `fetch`, `download-models`), and the other downloads and the rest of the command go on. A stopped
update blocks no model: the old one is served.

An export has no pin: without a manifest its files count as the user's own. A model exported by hand is one,
and so is what a crash between the files and the manifest left; the message covers both. *Export*, `fetch` and
an auto-label run that exports its model all end in `export::run_export`, which asks. An edited class file of
an outdated export stops the new one, and the old one is not loaded (`export::pending_export`) until the
person renames or deletes that file. Nothing exports by itself, so nothing repeats.

The resolver asks by size, without hashing (`manager::is_own_model`): an `.onnx` with neither the pinned size
nor one that our manifest records needs no update, and with only its class file missing no download either. It
runs with the COCO-80 names, and `ModelPlan::note`, its *Resources* row and `list-resources` say so. A
manifest without sizes (written before 0.3.0) cannot tell: such a model gets no update until its files are
deleted and downloaded again.

*Remove* of a config entry and *Delete files…* of a catalog model or an export leave the class file and the
provenance file while the same model stays in the folder in the other format (`actions::model_beside`):
`cam.yaml` names the classes of `cam.onnx` and of `cam.xml`.

*Delete files…* of a catalog model or an export asks the same question (`manager::is_ours`) and deletes only
files that are ours or empty, then the manifest, and for an export its weights and work files. An OpenVINO
model of an export's name always stays: no export writes one. When the `.onnx` is the user's own, everything
stays, also a class file of ours and the config entry. When only the class file is theirs, it stays, the
answer names it, and it stops the next download or export as above. A class file that an entry which stays in
the config names in `classes` is kept as well. One of ours stops the next download only when the pin has
changed since, but it always stops the next export: without the manifest nothing tells whose it is.

D-FINE and RF-DETR models come without a class file but use one of their name
(`classes::resolve_class_names`), so a `.yaml` there would give the next download the names of a trained
model. *Delete files…* therefore deletes the provenance file only when no class file of theirs stays: beside
one it stops that download, and the message names both files. A `.yaml` without a provenance file stops
nothing; the download then logs a warning (`install::warn_of_class_file`).

The *Resources* row goes by the size (`status::own_by_size`), so it can still offer *Delete files…* for a
model of the user's own that has the size of the download, or beside a manifest without sizes (of a download
before 0.3.0, of an export before 0.3.1); pressing it is refused. The sizes in an export's manifest serve that
row and the Models card only: `is_exported` and `pending_export` do not ask them, because a size cannot tell a
damaged file from one a person put there.

### Loading an installed runtime

A generation loads its runtimes once, when it starts. One that arrives later is loaded by a new generation, and
these ask for that (`AppState::restart_for_runtime`):

- **A download ends.** Every generation has a watcher (`runner::watcher::spawn_watcher`), also one that needed
  nothing. It hears of every download of the run: the `Provisioner` owns the list of listeners, because the
  download manager is made only when something is first downloaded, and the generation joins the list before
  it makes its plan. The watcher waits for a config change that is being applied, then restarts when the
  latest plan lists the runtime and `Provision::restart_for` allows it: a model is blocked on the runtime or
  not ready. It acts on events only, never on what it finds installed.
- **A large download fetched by hand ends.** With `allow_large_downloads` off the plan only offers it
  (`Resolution::optional`) and the model runs on another device; the same watcher restarts once every first
  install offered for that model and device is there (the CUDA flavor and its libraries: one restart). An
  update never counts.
- **A model is switched to a runtime that is there already**: fetched by hand while nothing needed it, or
  downloaded just before the new plan was made. No event follows, so the config change asks
  (`provision::runtime_to_load`): the planned runtime of a model, changed or not, is installed now, was not
  when the generation started, and is not loaded. One that was there at the start counts too when it was
  downloaded again since: the watcher notes every download that is in place (`AppState::landed`), but not an
  update that waits for the next process. The comparison with the start makes a library that does not load be
  tried by one new generation and not again at every save.
- **A runtime that did not load is downloaded again.** No plan lists it: it was installed when the generation
  started, and Remove makes no plan. The watcher restarts when it is not loaded and a model is planned on it,
  also one that is ready on another device meanwhile (`Provision::restart_for`). An OpenVINO library that
  opened but failed stays in the process: then only a process restart uses the new copy.

Our OpenVINO beside one that is loaded (the system's) starts no generation either: a process keeps the first. A
model runs on that one meanwhile, also with `auto_download` off, where a save then queues none
(`actions::queue_needs`). One whose file is missing too needs that file only, also when ours was given up
(`Provision::wait_for`, `manual_failure`).

An install whose files are gone again when the next plan is made (an antivirus program) is downloaded again, and
each one restarts the server. So `Provisioner::count_lost` counts them per resource and folder, across
generations. After `MAX_LOST_INSTALLS` (3) in one run nothing queues that resource for that folder by itself
any more; a new `download_dir` is another folder. The log says so, and a model that needs it serves on what
else runs it (`plan_model`) or is `Failed` with the reason and what to do. A press on *Download* (for every
folder), or a restart of the service or the program, starts the count again. A copy staged for the next
process does not count, nor does a model download that stopped at [a file that is not
ours](#the-users-own-model-files): that is a failure, tried again at the next start or when a
model is reloaded after a config change.

A download that is only staged, because a process has the installed copy in use, restarts nothing: the next
generation could not load it either, would need it again, and would hear at once that it is there. The log, the
model's state, the Download button's answer and the *Resources* row say what to do
(`in_use::waits_for_next_start`, `next_start`). A staged copy left beside a whole install of the catalog's version does not
count.

None of them asks for an ONNX Runtime library while the process holds one, nor for the CUDA libraries while it
holds a flavor other than CUDA or once it has tried to preload them (it does so once, also when none loaded):
a process restart takes those. What the process holds decides (`provision::Loaded::rules_out`), not the plan,
which the first generation makes before it loads its flavor. A runtime that is only a model's CPU fallback
starts no generation while every model is ready; the next one loads it.

### On-demand resources

- Pins, URLs, SHA-256 and sizes of everything downloadable live in
  `src/resources/catalog/`. Change them only in reviewed commits.
- The service downloads what config + hardware need at startup:
  - `auto_download`, default true;
  - `allow_large_downloads`, default false, gates > 500 MB;
  - `download_dir`, default the exe dir.
- A `download_dir` that changed applies to the downloads with the next generation
  (`Provisioner::start_generation`), never through a page or a save: a new download manager works in the new root
  (archives, lock file, Hugging Face token) and the old one is stopped. While a download still runs, that
  generation goes on with the old one and the next generation moves. One that waits for its next try is
  cancelled, unless a training, an import, an auto-label run or an export waits for it. A manager whose thread is
  gone is replaced by the next download, never after the run's stop. The model exporter lives as long as the run,
  so it asks for the manager of now at each download (`DownloadsNow`).
- The rows: [The config file](reference/config.md#the-config-file).

### Resource modules

`src/resources/` is split by concern:

- `catalog`: the pins.
- `resolve`: pure needs from config + hardware + installed.
- `manager`: one download thread, Range resume, SHA-256, staging + atomic rename, `.installed.json`,
  `.downloads.lock`, backoff, `SERVICE_MAX_ATTEMPTS`. A cancelled download that is asked for again while it
  still stops is queued once it has (`Cancels::again`), and nobody hears that it was cancelled.
- A runtime missing a listed file is not installed (`manager::install_damage`).
- `extract`: whitelist-only, nothing executed.
- `provision`: models wait with progress; a new runtime starts a new registry generation ([Loading an installed
  runtime](#loading-an-installed-runtime)).
- `status`: `/v1/resources`.
- `commands`: `fetch`, `list-resources`.
- `export`: fake-able `CommandRunner` / `Fetcher`, one at a time, cancellable (see [Model
  export](#model-export)).

### Gated downloads

Gated downloads (SAM 3; `catalog::GATED`) need a Hugging Face token.

- `resources/hf_token.rs` finds the token: `HF_TOKEN`, `<data root>/tools/hf/token`, the `hf` CLI's file.
- The value is never logged, returned by a route or passed to Python (`inherited()` drops `HF_*`).
- The bearer goes only to huggingface.co.
- A 401/403 there is a typed refusal (`Refusal::NeedsLogin|NeedsAccess`).
- `without_url()` keeps signed CDN URLs out of logs and state.

## Model export

Model export (`src/resources/export/`) is the only code that runs downloaded programs. It is
user-triggered only, never by `auto_download`. It turns a model's upstream weights into a static-shape ONNX
file on this machine with a pinned Python toolchain: `tool:uv` + hashed `scripts/model-export/locks/*.txt`
(regenerate with `gen_locks.sh` / `gen_train_locks.sh`) + the embedded `scripts/export_model.py`, all under
`<data root>/tools/`. The user's view: [Exporting models](guides/models.md#exporting-models).

The training environment this module also builds (`tools/train-env`, `export/train.rs`) runs the training
area's jobs: training runs, footage import, auto-label, overlap checks and dataset checks. They too run
downloaded, hash-pinned packages, and only when a person starts them; `src/training` starts them through
`resources::export::CommandRunner`.

Key files: `src/resources/export/`, `scripts/export_model.py`, `scripts/model-export/`.

### Export toolchain and locks

- The lock scripts keep one global `--exclude-newer`. A bumped package gets its own later cutoff through
  `EXCLUDE_NEWER_PACKAGES` (`--exclude-newer-package`), so nothing else moves.
- The scripts run offline (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `YOLO_OFFLINE`) and with
  `USE_HUB_KERNELS=NO`: since 5.25 transformers loads compute kernels, code from the Hugging Face Hub, by default
  whenever a model is loaded. Only hash-pinned code may run.
- Both environments use one Python, `export::PYTHON_VERSION` (3.13). The locks are resolved for it
  (`--python-version`), and `ci.yml`, `scripts/ci/check_deps.py` (`PYTHON`) and
  `scripts/ci/requirements-test.txt` name the same one: change them together. Not 3.14 yet: on Linux it starts
  data loader workers by `forkserver` instead of `fork`, which no training here has run with.
- Removing the toolchain, `train-env` or an exported model holds `tools/.train.lock` and
  `tools/.model-export.lock` (`hold_tools`): a running export or training may read the weights.
- It is refused with `ToolsBusy` while either is held, in any process, so also while another model is
  exported.
- It never deletes a lock file.
- A venv whose `pyvenv.cfg` home is gone is not ready (rebuilt).

### Export recipes

- Recipes (`catalog::ExportRecipe`):
  - Ultralytics YOLOv8/9/10/11/12/26 (AGPL-3.0);
  - RF-DETR L;
  - DEIMv2: code pinned to the last Apache-2.0 commit; marked non-commercial, because the upstream licence now
    covers the weights;
  - MegaDetector v6;
  - the ExDark RF-DETRs.
- Every export is a static-shape ONNX checked against PyTorch with ONNX Runtime.
- It never replaces a file that is not ours ([The user's own model files](#the-users-own-model-files)).
- It is stamped with `COREML_CACHE_KEY`, because ORT's CoreML cache is otherwise keyed by path.

### Exporter versions and precision

- A manifest of another exporter version = "needs export" (not loaded), except one listed in
  `catalog::EARLIER_EXPORTERS`.
- `catalog::F32_MODELS` do not work in f16: OpenVINO compiles them in f32 on CPU and GPU
  ([Runtime wrappers](#runtime-wrappers)).

### No float64 in Transformers exports

- Transformers exports (RT-DETRv2, D-FINE, RF-DETR) hold no float64; `export_model.py::check_no_float64` fails
  the export, because ORT 1.24.4 (cpu/directml/coreml) has no float64 `Cos`.
- D-FINE's float64 encoder position embedding is baked in as a float32 constant during the trace
  (`train_model.py::baked_position_embeddings`); training is unchanged.

### Exporting by hand

By hand: create the environment from the lock, then run the export script. Linux and Windows:

```sh
uv venv --python 3.13 .venv && uv pip install --require-hashes --no-deps --only-binary :all: --torch-backend cpu -r scripts/model-export/locks/torch-cpu-index.txt
```

- macOS: `locks/macos-arm64.txt`, no `--torch-backend`.
- Plus `openvino==<OPENVINO_VERSION>`.
- Then `.venv/bin/python scripts/export_model.py --name yolo26s` (Windows: `.venv/Scripts/python.exe`).

## Collector

The collector saves the frames Blue Iris sends, so the later stages (review, auto-label, training) have data
from your own cameras. It is off by default (the `collect` config section). After a request is answered, the
worker hands the upload and a v1 sidecar (what the model saw and did) to one collector thread with a
`try_send`; that thread decides the buckets, applies the rate limits and the dedup, writes the frame and
prunes the folder. The user view is [Collecting frames](training/collect.md); the folder layout and the
sidecar are in [Dataset file formats](reference/file-formats.md).

Key files: `src/collect/` (`store.rs` the thread, `record.rs` buckets, `layout/frame.rs` the frame writer,
`blockdiff.rs` / `dhash.rs` the dedup, `reindex.rs`, `health.rs`), `src/retention.rs` with its parts in
`src/retention/`, `src/static_memory.rs`.

### Hand-off to the collector thread

- The worker sends only after the reply, through a `try_send` into a bounded channel, so the inference thread
  never waits and the reply is never delayed (a full channel drops the frame and counts it).
- One collector thread does everything else: buckets, per-camera rate limits, dedup, the disk guard, the
  writes and the prune.

### Rate limits and dedup

- Per-camera rate limits apply per bucket; night and IR frames of the empty bucket use the shorter
  `empty.night_interval`.
- Rate limits and dedup are keyed by `camera@peer_group(client)` (`store::limit_key`), and so is the static
  memory (`static_memory::memory_key`), because a client elsewhere on the LAN that names its uploads like a
  camera must not use up that camera's limits or make its frames look like duplicates.
- The dataset folder and `camera_key` ignore the client. The sidecar's `peer` is only written; nothing reads
  it back.
- Most buckets skip the dedup. Where it applies, a dHash match and a `blockdiff` thumbnail match must both
  agree before a frame counts as a duplicate; `collect.dedup_mode` chooses the checks
  ([Near duplicates](training/collect.md#near-duplicates)).
- A disk guard stops collecting on low free space and re-arms when space is back
  ([Disk](training/collect.md#disk)).

### The dataset folder's drive

- One rule says whether a folder that is not there is missing or still to be made
  (`collect::config::folder_problem`), used by the collector, imports and everything that reads the folder under
  review: the default folder may be made, a chosen `collect.dir` when its parent is there, a chosen
  `collect.review_dir` never. A link whose target is gone is missing for all three.
- A parent that is there does not prove that the drive is: another writer (saved images, logs) can have made the
  drive's folder again. So the process remembers the chosen folders it asked for (`config::ASKED`). One it saw,
  made or reported missing is never new again; only the folder itself being there ends that. The default folder
  has no such history.
- That memory ends with the process. After a restart with the drive gone, a parent made again before the first
  look, or an empty mount point, reads as a place for a new dataset
  ([Disk](training/collect.md#disk) says how to choose a folder where this cannot happen). A look before the logs
  and caches are opened would close only the first case, not the mount point, and could hold up the start of the
  service on a dead share.
- A dataset folder is made one level at a time, from the dataset folder down (`config::make_dataset_folder`,
  `layout::create_day`), never with `create_dir_all`: on the path of an unplugged drive that would make a second
  dataset on the system disk. The frame writer and an import's `imports.jsonl` are all that make it, and neither
  makes one the process remembers; the frame writer's retry makes only levels below it. The `train import`
  command remembers nothing, so while a chosen `collect.dir` or `collect.review_dir` is not there it makes no
  dataset folder, whatever the paths are (`training::cli::tasks::plan_import`): in a drive's place the running service
  would go on collecting, and a training run would read an empty list of held-out days. Inside a folder that
  is there, a camera's `spots/` and the dataset check's `refine/` are made, one level each. Locks, indexes, the
  queue and label files are only written into folders that exist.
- While it is missing (`store::Store::look`) no frame is written and retention walks nothing. What was
  remembered of it (summary, usage, day cache) is dropped, so an old or empty figure is never adopted, and is
  read again on return. The folder is looked for every 30 s on the collector thread, also with no frame arriving,
  and at once when a write fails.
- The pages ask the rule themselves (`Collector::status_for`), so they are right before the collector notices.
- A folder that goes while a save or a bulk tool runs is named too: the save asks again before it answers
  "changed" or "failed", a bulk tool when not every frame went through (`ReviewCtx::bulk_answer`).
- The proposals of a crashed auto-label wait for the folder the run labelled, whatever the config says of it
  now: it was there, so it is missing, not new (`autolabel::job::recover_crashed`).
- Auto-label (preview, plan and start) and the overlap check ask it too. A run an import chains asks only when it
  starts, because the import may still have to make the folder (`autolabel::plan_after_import`).
- Training runs need the list of camera days held out for good in it (`training::frozen_heldout`): with the
  folder missing the list is unknown, not empty, so no run and no plan preview starts. This is stricter than the
  rule: a chosen folder that the collector may still make stops a run too, because a new process cannot tell it
  from a drive that is gone. Only the default folder may be missing. An export retry plans no dataset and needs
  neither.

### The frame writer

- Writes are atomic, under `<data root>/dataset/<scene>/<camera>/<date>/`.
- Whether a day folder changed since it was read has one answer, `layout::DayStamp` (the folder's time, its
  index's length and time, and the 2 s within which a change may not show). Retention's day cache and the review
  index both go by it, each with its own rule of when to rely on it (`settled`, `changed_from`).
- There is one frame writer, `layout::write_frame`, shared with the footage import: it writes the image, the
  sidecar and the index line all or nothing (a failed sidecar write removes the image, a failed index append
  removes both).
- The folder's caps are applied by `retention::prune_dataset`. It deletes only what this writer wrote: an image
  its day's index lists, or, without a line (a dataset copied without its index), one with a frame's name
  (`layout::is_frame_stem`) and a sidecar that reads as that frame's record (`reindex::sidecar_of`, the rule of
  the index repair and of the orphan sidecars too). Any other image was put there by a person,
  also one with a LabelMe `<stem>.json` beside it: it is kept with the files beside it, and counted on its own
  (`DatasetUsage::hand_placed_bytes`). A LabelMe file saved over the sidecar of a frame the index lists goes with
  that frame. A day whose index cannot be read keeps such images too.
- The first dataset lock another process keeps ends the pass ([Data safety](#data-safety)). The walk before the
  deletions stops cleaning there but counts on, because `Store::prune` goes by the report's figures. When the next
  pass comes: [Disk](training/collect.md#disk).

### Frames another process writes

- The pages show the collector's own figures for its folder (`Collector::status_with`). `train import` and
  `repair-index` on the command line write there without a word to the service, so the collector looks for their
  frames: it compares the length of every `index.jsonl` with the length its figures stand for
  (`layout::IndexLengths`) and reads the folder again when one differs (`store::Store::look_for_others`).
- The length alone decides. The figures come from index lines, and these are only appended, but for retention's
  rewrite, which reads the folder again anyway. A folder's time would move with every label saved in Review, and a
  file's time is not reliable on every share.
- A frame the collector saves moves the known length along by its own line (`IndexLengths::appended`), and the
  file is not looked at: a line another process wrote in between would be taken for known. So the collector's own
  frames bring no scan on (but one after a torn last line), and a foreign line on the same day always does.
- Lengths are taken first, then the sizes and the index files are read (`Store::read`), also after a clean-up
  that deleted or repaired something. So a frame written meanwhile shows at the next look, in the sizes too.
- Only an index the scan read to the length taken before has a known length (`IndexLengths::only_read`). So
  one that was not found for a moment (a share that dropped, a drive that was unmounted) is read at the next
  look. One that could not be read is tried again at each look, that file alone, and the folder is read again
  once it opens. A file that never can be read costs no scan.
- A known day that is not listed is gone only when its index certainly is (`layout::file_gone`): a camera
  folder that is a link is written to but never listed. When no day is listed at all, that is no change (an
  empty mount point, a share coming up). So a dataset emptied by hand keeps its frame counts until a frame is
  in it again or the service restarts; its sizes go to 0 at the daily pass.
- Sizes that may be too low say so (`Survey::incomplete`, `PruneReport::incomplete`): a scene or camera folder
  could not be listed, a day not be read, or no day is there where some were (unless a clean-up deleted the
  last one). The next pass is then due an hour after the last (`DAY_CACHE_TRUST`) instead of a day. Meanwhile
  the days that were read stay in the day cache for a day instead of an hour, so a day that never can be read
  costs a walk of that day every hour, not of the whole folder. Over the size cap it stays an hour, because
  frames are then deleted on what the cache says. A pass over an incomplete folder deletes no
  more than one over the whole: what it did not see counts toward no cap.
- In that walk, "not found" of a day's index, of an image or of a sidecar counts as unread too, unless
  `layout::file_gone` proves that the file is gone. Without its index or sidecar a collected frame looks like
  an image someone put there by hand, which counts outside the size cap.
- A reading that did not get to its end is not kept. When the folder went, what was known before is dropped
  with it, and the next frame asks for the folder at once. At a stop nothing half is shown, and when the
  thread ends, by a stop or a panic, the status describes no folder any more (`collect::Ended`). The pages
  then read the folder themselves.
- Every signed-in page in a visible tab asks for a look (`Collector::ask_look`): the rail asks for the Train
  area's counts once a minute, the strip every 30 s. No page waits for it: it shows the new figures the next
  time it asks (Home and the strip by themselves, the Collect tab when it is loaded again). While nobody asks,
  the size cap learns of such frames from the daily pass.
- So with any such page open the dataset's disk is asked about once a minute: a listing of each camera folder
  and one stat for each day folder (13 ms for 1,000 days, measured with a debug build on a Mac's own SSD). The
  look and the scan run on the collector thread, and no frame is saved meanwhile. So looks are at least 30 s
  apart, and after a slow one 20 times as long as it took (`look_pause`).
- What is asked of the thread this way, and the rescan at the end of an import in the service, stands beside the
  channel (`collect::Asks`); the thread looks there after every message, so a full queue loses neither.
- When the collector does not describe the folder (no thread has read it), the pages scan it themselves; Home and
  the strip keep that for 10 s (`Collector::brief_of`).

### Index repair

- `collect/reindex.rs` (the `repair-index` command, and the Review tab's Rescan with `repair_index`) only adds
  index lines, for the frames `labels::strays` calls "unlisted": a sidecar is there, and neither an index line
  this version can read (of its day or another) nor a line of the review queue names the frame.
- A line it cannot use does not count when a byte of it is damaged (it is no UTF-8): the frame gets a good line
  beside it. A line of whole text may be a newer version's, and a second one would count the frame twice there. So
  that frame stays unlisted, and the log names it (`reindex::named_frames`).
- A day whose index cannot be read has no unlisted frames, and with the review queue unreadable no day has. The
  report counts each such file as failed (`failed_days`) and names the first ones, folders that could not be
  listed among them.
- It writes under the index lock and never changes or removes a line already there, nor touches an image,
  sidecar or label file.

### Collector health

- `collect/health.rs` feeds `GET /v1/dataset` (and the Dataset and Home pages), so an unwritable folder never
  looks like a quiet camera.
- The Collect tab is `/train/collect`.

## Data safety

These rules apply to every writer of user data: label files, the dataset's index and review queue, the
held-out list, the training records and the benchmark stores. Each dataset file has one write path and one
lock, and a file that cannot be read is never treated as empty. The user view of what an export protects is
[Safety](training/export.md#safety).

Key files: `src/json_aside.rs`, `src/collect/labels/store.rs` (`labels::update`) and `lock.rs`, `src/collect/layout*`,
`src/collect/labels/heldout.rs`, `src/collect/labels/xany.rs`, `src/training/task.rs`,
`src/training/service.rs`, `src/training/service/store.rs`.

Each dataset writer takes its process mutex first, then its zero-byte lock file (`fsx::take_lock`, never
deleted):

```mermaid
flowchart LR
  accTitle: Locks a dataset write takes
  accDescr: Label writes take WRITE_LOCK then .labels.lock, index writes take INDEX_LOCK then .index.lock, review-queue writes take REVIEW_LOCK then .review-queue.lock, and held-out updates take HELDOUT_LOCK then .heldout-days.lock.
  L["Label file: labels::update, write, write_checked, unless_protected"] --> LM["WRITE_LOCK (process mutex)"]
  LM --> LF["dataset root: .labels.lock"]
  I["Index: append_index, or lock_index for rewrite_index, reindex, retention"] --> IM["INDEX_LOCK (process mutex)"]
  IM --> IXF["dataset root: .index.lock"]
  Q["Review queue: append_review, compact_review"] --> QM["REVIEW_LOCK (process mutex)"]
  QM --> QF["dataset root: .review-queue.lock"]
  H["Held-out list: heldout::update"] --> HM["HELDOUT_LOCK (process mutex)"]
  HM --> HF["review folder: .heldout-days.lock"]
```

### Damaged JSON stores

- Damaged JSON stores (runs/tasks, benchmark results/history/preds) go through `json_aside`.
- A file that cannot be read is never moved or saved over, because a failed read says nothing about the
  content (antivirus or a backup can hold it for a moment; another account's file can be unreadable here).
- Only a parse failure moves the file aside; when the rename fails it is copied once instead.
- A benchmark save that would drop unreadable entries copies the whole file aside first.
- The config file is only ever copied aside, by the save that replaces it
  ([A config file the service cannot use](#a-config-file-the-service-cannot-use)).

### One label write path

- Every label file is written through `labels::update` under `<dataset root>/.labels.lock` (`fs4`), in the CLI
  and the service alike, after this process's own mutex.
- Every write tries the folder lock again, so writes respect a held lock the moment it frees; a held lock
  never goes on the no-lock list below, because that would let later writes race the holder.
- A write waits for a held lock up to 30 s (`LOCK_WAIT`). A lock held past that wait means a stopped process:
  that write goes on under the process mutex alone, with a warning (saving wins over waiting). While the lock
  stays held, each later write waits only 1 s (`HELD_WAIT`) and then does the same, with a warning each time.
- Only a lock that cannot work (it will not open or lock: a network share, a read-only folder) is left
  untried by saves: the folder uses the process lock alone for 60 s (`LOCK_RETRY`) before it is tried again, with
  one warning per folder.
- A delete does not go on without a held lock: the holder may be writing a person's work on that very frame. So
  `labels::unless_protected`, which only retention uses, tries the lock each time, waits 2 s (`DELETE_LOCK_WAIT`)
  and then deletes nothing (`labels::Removal::Busy`). It does not shorten the next save's wait. Where locks cannot
  work it deletes under the process mutex, or such a dataset would never be cleaned. A frame without a label file
  is deleted only while its day folder can be looked at ("gone" in [Index lock](#index-lock) says why).
- The first held lock, this one or the index's, ends the whole retention pass, or each frame and day would wait
  again (`PruneReport::busy`); the day in hand gets its index in step first. This is a state of the collector, not
  an error in saving frames (`collect::Status::busy`): the Collect tab shows it where the last error stands while
  there is none, and `health::note` never gives it as the reason that no frame was saved. It is over with a pass
  that meets no held lock, with another dataset folder, once nothing is cleaned up any more, and when the collector
  thread ends.
- A failed label write keeps the job's `work` folder and is named in the job's summary.
- A review save replaces the whole file (`labels::write_checked`, the same lock) and never loses one it could
  not use. The file sent is checked first, so a refused save changes nothing; then:
  - a stored file that cannot be read refuses the save and is left alone;
  - so does one of a newer `version`: it is not damaged. `labels::store::parse_bytes` lets the version decide even
    when the rest does not parse, since a newer version may change its shape;
  - one that does not parse is copied aside as `<stem>.labels.json.corrupt-<time>`
    (`json_aside::keep_copy`), then replaced. When no copy can be kept, the save is refused. It is a copy, not
    a move, so a write that then fails leaves the frame protected as before.
- Every other writer (`labels::update`) leaves all three kinds alone and reports the frame as failed.
- A label file set aside ends in no suffix a dataset walk takes: it is no label file, goes into no export, and
  retention never deletes it.

### `runs.json` and `tasks.json`

- `runs.json` / `tasks.json` have one owner, the queue holding `<training dir>/.queue.lock` (fs4, never
  deleted).
- Only the owner uses `task::load_or_move_aside`: a damaged file goes to `.corrupt-<time>`; an unreadable one
  is left alone and not written.
- Only the owner marks busy records interrupted.
- **A save replaces only what the queue read or wrote last** (`Inner::save` in `service/store.rs`, by the file's
  SHA-256, `task::mark`). Another file at the path came with a drive that was connected after the queue opened
  the folder (`Inner::merge_found`): its records are loaded as at an open and added to the list. Of a record in
  both, the one that finished later stays (`goes_over`), and always the queue's own while that job waits or
  runs. First the queue lets its lock go and takes the lock of the folder that is there now. When another
  process has it, nothing is written: the queue goes on taking jobs, keeps them in memory, and saves once that
  process is done. A file that cannot be read is left for the next save.
- An empty list makes no file, and a file with an empty list (a stop of 0.3.0 left them) counts as none
  (`task::mark`): a queue that has saved nothing goes on looking for the drive's records.
- Nothing is saved while the training folder is not there: a save would make it in the drive's place.
- Readers (`service::load_records` / `load_bare_records`, `task::load_records`) never rename or write. They
  show a busy record as interrupted only when the queue lock is free and its run's `.busy` marker is not Live.
- **A record that was not read may exist.** `task::read_known` reads the file and says why it may not have
  every record: the file cannot be read, is damaged, holds records of a newer version, or an earlier load left a
  `.corrupt-<time>` beside it. Where a missing record changes what a person is told, that reason is shown, with
  the file's name, and no cause is guessed:
  - `train list` and the Storage card's row of run folders without a record (`service::unlisted_runs`). They say
    that such a folder can be deleted only when every record is known. Otherwise it may be a finished run with
    its checkpoints. With no `runs.json` beside the folders, or one that names a folder the shown list does not,
    the records count as not known too, and so they do while a training uses one of the folders (its busy marker is
    Live): a queue that cannot save keeps its records in memory. Why a folder has no record is never stated as a
    fact, only what it may be.
  - the dataset check: the recipe it takes from the newest finished run, and the run folder of a model.
- Runs are never dropped.

### JSONL files and the review queue

- JSONL reads are lossy per line: a damaged line costs only that line (`layout::read_lines`).
- A read that failed is never "empty". An index file, the review queue and a folder's listing are read through
  `layout::index_lines`, `layout::queue_lines` and `layout::list`, which say when they failed (a listing that broke
  off part way too, with the entries read so far) and log each such file or folder once until it reads again.
  What a caller does with it:
  - lists and counts add 1 to what they call unreadable (`queue::candidates_checked`,
    `Summary::damaged_lines`, `queue::labelled_map_checked`), and the page says it beside the numbers it makes
    too low: the Train area's strip, the Dataset tab's coverage, and the Findings, Static objects and Coverage
    cards of Refine;
  - those of the Train area count each frame that could not be looked at as well (`labels::scan::Unseen`, which asks a day folder that does not answer once per walk): one that
    did not resolve and is not certainly gone. Symlinks and folders in the place of a frame's files stay out
    without a word. The review queue's walk and its index leave such a frame out alike, not counted;
  - an export warns and names it (`labels::scan_labels`, `ExportReport::unreadable_folders`);
  - `labels::strays` and the index repair judge no frame whose line may be in the unread file, and the repair
    names each file and folder that kept it from doing so (`Found::unread`);
  - an export adds no day to those held out for good ([Held-out days](#held-out-days));
  - a label file without its image in a complete listing is an orphan. When the listing broke off, it is one only
    if `layout::file_gone` proves that the image is gone.
- "Not found" is a failed read too, unless `layout::file_gone` proves that the file is gone: Windows answers it for
  every file of a share that is away. A dataset folder that is not there at all is an empty dataset for these
  readers; whether it should be there is asked first (`CollectSettings::folder_problem`).
- `layout::append_review` queues the frames that are there and names those that are gone (`Queued::gone`), so one
  frame deleted meanwhile neither fails an import or an auto-label nor makes a crash recovery write its proposals
  again. Gone is only what `layout::file_gone` proves; a frame that is there but cannot be used, and a dataset
  folder that is away, are errors with nothing queued.
- Appends repair a torn tail first, ending a cut-off last line before writing.
- `layout::compact_review` and appends to `review-queue.jsonl` share `.review-queue.lock`.

### Held-out days

- `heldout-days.json` (in the review folder) only grows, because a shorter list would let held-out days flip
  to training ([Camera days held out for good](training/export.md#camera-days-held-out-for-good)).
- It has one writer, `labels::heldout::update`, under `.heldout-days.lock` (fs4), never under `.labels.lock`.
  When the lock stays held for 30 s, or cannot work while there are days to add, the export is refused.
- Only an export of the default split that names no class adds days (`heldout::adds_days`). One filtered for a
  rare class has few days, and each would take more of them from training for good.
- An export that could not list every folder adds nothing (`heldout::Growth::Nothing`): a camera whose
  held-out days are in them looks like one without, and a day once added is held out for good.
- A listed day without a frame in the export counts as held out while one may come back
  (`Selection::label_days`): a label file does not read, has a class that is no longer in the class list or a
  pending box, or waits for review. So no other day is added in its place, and the report names the day while its
  camera has fewer than two held-out days in the export. Skipped or deleted frames do not come back: such a day
  does not count, or its camera would lose its testing for good. Nor does a day the class filter left a frame
  out of. An export that names a class adds no day, so it counts none of these. When it would hold out none (two
  or more camera days, none of them listed or held out by its hash), it holds out one of its own.
- `heldout::decide` never adds a day that a run trained or validated on, or that a queued run may
  (`training::seen_days`): the days in the lists of every run, and for a run whose dataset is not written yet
  every day of its exports, held out there or not (a run may split them again). They come from the `splits` of
  `export.json`, so one damaged label file does not make them unknown. A damaged `runs.json`, or a record of a
  newer version in it, may be a queued run (`task::read_present`). When one of these does not read, only the days
  are added that hash under the default fraction: every default export holds them out anyway.
- When no day of an export hashes under the fraction, `assign_splits` holds out the one with the lowest hash.
  `heldout::decide` does that last, and only when no listed day and no day added for a camera is held out: so a
  new camera's only day is not taken for good. It takes the lowest one no run has seen. If a run has seen every
  day, all of them train and a run holds out a share itself. An export that names a class, or cannot tell what
  the runs have seen or list every folder, takes the lowest one for itself and does not list it.
- A newer or damaged file refuses the export and is never moved aside.

### X-AnyLabeling imports

- An import never replaces work done in Review since the export unless the user says so for that file
  ([X-AnyLabeling](training/export.md#x-anylabeling)). `xany::Importer::decide` decides per frame inside the
  `labels::update` closure, so no save lands between the check and the write.
- What was exported is known from `export-record.json` in the exported folder (`xany::record`), written from
  the same labels as the shapes. It sits there because people move that folder, and in one file because
  refreshing each frame's JSON could write over one X-AnyLabeling is saving.
- A file whose shapes and checked state are as recorded holds nothing new, so it is no clash, unless the
  frame's label file is gone: then there is no work of Review to protect, and the file can restore it. It is
  imported only when the frame was exported unreviewed and its labels did not change since (**Import unchecked
  files too**).
- Without a usable record of a frame, a file that differs from the frame's labels is a clash, never a silent
  import.
- The record's `labels` fingerprint holds a person's work only (`record::labels_print`), so an auto-label run
  on an unreviewed frame is no clash. A change to what a fingerprint holds needs a new `RECORD_VERSION`.
- Rejects by score, class or stacked duplicate on an unreviewed frame are not in it, since a run makes them
  too. The labels count as changed when a shape of the file would bring such a box back
  (`xany::brings_back_a_reject`, with the match the import itself uses; a dismissal does not count).
- A missing model or auto box is a person's rejection only when the file showed it (`record::Entry::showed`).
  Any other box, accepted and drawn ones too, is taken out before the import rejects what is left
  (`xany::leave_out_unseen`), because a wrong hard negative does more harm than a missing one. When the record
  does not say, only boxes nobody decided on are taken out. They are dropped, not dismissed (each dismissal
  reason names a rule that set the box aside).
- A box that would have become a label is never left out silently: the report counts it, and the log names its
  frame. The log gives no class and no place, because the diagnostics zip takes the log and holds no labels.
- A model or auto box that a rectangle of the same object covers (`xany::is_covered`: `labels::covers`) becomes
  a `duplicate`, which is no negative; a box a person drew is replaced by the rectangle. That holds for the boxes
  the file showed, and for accepted ones in a folder without a record. For any other box, only a rectangle that
  matches no box counts, and only for the box of the frame it overlaps best, whatever that one's state or class,
  at IoU 0.5 or more (`xany::spoken_for`): any other box it covers may be a second object nobody saw, so that one
  is left out and told.
- A rectangle that matches a box (IoU 0.9) is that box with the rectangle's label, also when the file had not
  shown the box: it is taken for a corrected class, not for a second object in the same place.
- An unchecked file is never imported where that would leave out a box nobody decided on, unless the frame is
  reviewed: it would count as complete although a run found something on it.
- One file per frame: `<flat name>.json`, else the first that names the frame. Any other is an error of that
  file, or two files would overwrite each other's import.
- *Import anyway* names files with the revision they were listed at; a frame at another revision is listed
  again. File names are only looked up in the folder's listing, never joined to a path before that.
- A record that cannot be read, is damaged or is of another version is never written over. One that cannot be
  saved is a note in the report: the labels are written.

### Exports and crash recovery

- Exports are built hidden, synced to the disk, then renamed (`export::durable`, `Staging::publish`). A rename
  can reach the disk before the files' bytes, and after a power cut an empty label file would read as "nothing
  here". Each file the export wrote is synced, several at once, then the folders, the innermost first, then
  after the rename the folder it is in. A file the disk refuses fails the export; a file system that cannot sync
  only logs a warning, and so does, on Windows, a file that is read-only or that another program keeps open.
  Hard-linked images are left alone: the frame writer synced them. The dataset check's
  folds (`export::run_selected`) are not synced: they lie in its work folder, which goes after a crash. The
  dataset that `train prepare` writes is synced in the same way (`dataset::write`), a training run's own is not:
  a run that was cut off builds it again.
- On macOS the files get a plain `fsync` and the folders the full one, which empties the drive's cache for all
  of them: `sync_all` on each file took from a quarter to four fifths of the export's own time.
- Images go into an export or a training dataset as hard links where the disk allows, so writing onto such a
  name writes the dataset's own image. `fsx::link_or_copy` and `fsx::copy_new` therefore refuse a name that
  exists. Never rewrite an exported image in place.
- A crashed auto-label's `proposals.jsonl` is written through the job's own path first
  (`autolabel::job::recover_crashed`):
  - refused while the review folder is unavailable, or holds no scene folder though frames of the run are missing
    (an unmounted drive or its empty mount point would read as every frame gone);
  - refused while the run's list of frames (`frames.jsonl`) is missing or has no readable line;
  - a frame is gone only when `layout::frame_gone` proves it; any other frame that cannot be used is a failed one,
    and so is one a damaged list lost: its proposals are kept, never dropped;
  - queued is every frame written that is unreviewed and has a box a labeler found or confirmed and no person
    decided (`has_undecided_find`), not only those this recovery changed: the run may have died, or its queueing
    failed, after the write. A box a rule accepted or dismissed counts, as in a run that ends well;
  - renamed `.applied` once all are written and queued, so it is never applied twice. While some frames failed, it
    is replaced by the lines of those, so a later sweep writes nothing on the others;
  - kept on failure, for the next sweep, or until a person deletes the folder.

### Index lock

- Every `index.jsonl` writer and retention's folder removals take `<dataset root>/.index.lock`
  (`layout::append_index`, `rewrite_index`), so a retention rewrite never drops the line of a frame an import
  appended meanwhile.
- Both wait up to 10 s (`INDEX_LOCK_WAIT`). Then an append goes on without the lock, because saving a frame wins,
  with one warning; until the lock is taken again, appends and rewrites wait only 1 s, so the collector's queue
  does not fill up behind a stopped process. A rewrite, a folder removal and the index repair leave the day as it
  is.
- When the dataset folder is not there, the lock file cannot be made. That does not mean that locks cannot work
  there: a rewrite, a folder removal and a delete (`labels::Removal::Away`) then change nothing. Saves and appends
  go on without it.
- A rewrite takes out only lines of frames whose image is gone. Every other line stays byte for byte: fields this
  build does not know, a newer version's line, a damaged one.
- "Gone" is one rule (`layout::file_gone`), for index lines, for label files and sidecars without an image and
  for the review queue's lines: nothing is at the path, its folder can be looked at, and then still nothing is
  there. Windows answers "not found" for every file of a share or drive that is itself gone, so that answer alone
  proves nothing; any other error never does. A deleted frame's day folder may be gone too, so the queue's lines
  ask for the dataset folder.
- A line that names no frame (`layout::line_frame`) stays while its folder holds any image, since it may be
  about that one. It goes, with the index, once there is none, so that the emptied day folder can go. Until then
  it counts as damaged.

### Unavailable folders and uninstall

- An unavailable review folder is `folder_missing`, never an empty dataset
  ([The dataset folder's drive](#the-dataset-folders-drive)). Every Review route that counts, queues or changes
  something asks `ReviewCtx::require_folder` first, dry runs too, and one that looks a frame up answers through
  `ReviewCtx::no_frame`.
- Nothing makes the folder in the drive's place.
- Uninstall keeps data unless asked
  ([Uninstalling keeps your data](guides/install.md#uninstalling-keeps-your-data)).

## Review labels

A reviewer decides each collected frame's boxes on the Review tab (`/train/review`, `assets/review.js`); the
decisions live in a label file beside the frame, and exports, training and the benchmark read them. The server
picks the next frame from the review queue (a walk over the files, or a background index of it for large
folders) and saves through the one label write path. Formats are in
[Label file (version 1)](reference/file-formats.md#label-file-version-1); the reviewer's rules in
[Review labels](training/review.md); tiers and labelers in [Auto-label](training/autolabel.md).

Key files: `src/collect/labels/` (`mod.rs` with its parts `model.rs`, `prefill.rs`, `normalize.rs`, `store.rs`,
`lock.rs`, `scan.rs`; `queue.rs` + `queue/`, `recommend.rs`, `need.rs`, `index/`, `bulk.rs` + `bulk/`,
`stacks.rs`, `repeats.rs`, `spots.rs`, `statics.rs`, `strays.rs`), `src/server/review.rs`,
`src/server/review/`, `assets/review.js`, `assets/review-rules.js`, `assets/review-lock.js`.

### Label files and saves

- Each frame has a per-frame `<stem>.labels.json` (v1), written only through `labels::update`.
- A save checks `revision`: a frame changed since the page read it answers 409
  ([Saving, revisions and bulk accept](training/review.md#saving-revisions-and-bulk-accept)).
- Only a stale revision answers 409, because the page offers to reload the frame on any 409. A stored file
  that cannot be read answers 503, one of a newer version 422 (`server::review::not_saved`;
  [One label write path](#one-label-write-path)).
- A save whose body lacks `refine`, `overlap_suggestions` or `review_pick` keeps the stored value
  (`server::review::SentLists`); a present key, `[]` included, is the client's.
- A box under `MIN_BOX_PX` inside the frame that no person drew, moved or relabelled is left out of a save
  (`labels::normalize`): nobody can see it to decide it. A person's is refused. A bulk accept fails a frame
  whose only boxes to accept are such slivers (`bulk::drop_slivers`): without a box it would train as background.
  For the same reason an X-AnyLabeling file that holds one as a label is an error of that file.

### The lock of a save

From a save until the next frame is on screen the Review page is locked, so an edit is never lost with the
frame it was made on, never lands on the next one, and an error always belongs to the frame on screen
([While a save is on its way](training/review.md#while-a-save-is-on-its-way)).

- One rule says what is stopped: `ReviewRules.lockRule`. One capture-phase listener per event type of
  `ReviewRules.LOCK_STOPS` applies it (`assets/review-lock.js`): keys on the whole page, everything else
  inside Review. A new control is covered without knowing of it, and no handler asks whether a save is running.
- What ends a gesture (keyup, pointerup, pointercancel), scrolling, links and an open dialog's keys pass. So
  do the sliders: each changes the view only. A new slider that edits needs a rule of its own.
- A key held or a button pressed across the lock's start or end stays stopped until it is pressed again. That
  goes by new presses, not keyups, because macOS sends no keyup for a key let go while Cmd is down.
- Keys that only set a held state (Space to pan, `h` to hide the boxes; `holds` in `assets/review.js`) reach
  the page all the same: Space may still be down on the next frame, where a drag must pan and not draw. A
  control with the focus that uses the key itself keeps it (Space: a button, select, checkbox, slider or text
  field; `h`: a select, slider or text field).
- Page work that is no event (a filter's delayed reload, a job's or a bulk action's end, Rescan, the index
  refresh, the answer to *this spot on all frames*) goes through `whenFree` and runs after the lock. New code
  that changes the frame or its boxes after a request does the same. The other spot answers (forget, park,
  camera moved) touch neither and do not wait.
- *This spot on all frames* changes the frame on screen right after the question, before the request
  (`spotEverywhere`), so a save before the answer holds the decision. It asks about the box as it was counted:
  a box edited meanwhile (class, place, reason) stops it. The answer drops the labels fetched ahead for the next
  frame (`prefetched`), which are from before the server wrote.
- After a save that did not land, `whenFree` in `assets/review.js` refreshes the counts only: the frame and
  the error stay. A result is added after that error (`sayToo`), which goes when its frame goes (`sayHere`).
- `save` in `assets/review.js` calls off a frame change still on its way (`callOffNext`) and stops a drag
  (`abortGesture`) before it reads the boxes. Every other key ends a drag first, where the box is (`endDrag`
  in the keydown handler; not Space and `h`), and so does an edit that comes without a key (`snapshot`). The
  undo step `abortGesture` takes back is then always the drag's own. A frame that was coming goes back where it
  came from (`putBack`: Back's and Next's stacks, the queue), so the save goes on to it.
- The lock ends after `MAX_MS` (20 s, save and next frame together). The requests are aborted and a late
  answer is ignored. The server does not stop with the request and may wait longer (`labels::lock::LOCK_WAIT`), so
  the save may still land: `cur.sent` keeps what it sent and words the next refusal.
- Only a 4xx, or a refusal in the body, says that a save was not stored (`notStored`). After a 5xx, which can
  come after the write, or an answer that could not be read, `cur.sent` stays.
- The sign-in dialog opens during a save and holds its request. The time limit does not run out while it is
  open and starts again when it closes.
- `cur.revision` takes the save answer's revision as soon as it lands, so a second save of the same frame is
  no conflict when the next frame failed to load.
- A draft kept while its save has no answer holds what that save sent (`ReviewDraft.draftOf`). A reload then
  tells its own save from someone else's, and says so when edits made after that save were dropped.

### Protected and reopened frames

- Frames with a human decision or boxes awaiting review are never pruned (`labels::is_protected`; an
  unreadable label file counts as protected too).
- A class name only brought to another spelling of the same class (`coco::same_class`) is no human decision;
  a model's box changed to another class is one (`LabelBox::has_human_decision`).
- Every other rule that asks whether a person gave a box another class goes by `LabelBox::relabelled_from` (JS
  twin `relabelledFrom`): the keeper of a stack, the dataset check, the parked spots of an export, a save's
  slivers and the classes a model proposed. With a class list that holds both spellings, a person's change
  between them reads as a respelling too. A blank `model_label` is no name there; for deletion it counts
  as another class, so the frame stays. The guard of an overlap suggestion (`overlaps::guarded`) asks the class
  list instead.
- Retention deletes through `labels::unless_protected`, which checks under the label write lock, so a save
  cannot land between the check and the delete ([One label write path](#one-label-write-path)).
- Reopened frames (`disagreement` + `reviewed_at`) stay out of exports until saved or restored.

### Ignore regions

- Ignore regions (`LabelBox::is_ignore`: `difficult` / unsure boxes and `too_small` rejects) are left out of
  YOLO labels and listed in `ignore.json`
  ([Size floor and ignore regions](training/review.md#size-floor-and-ignore-regions)).
- `collect.size_floor` (`labels::under_floor`, JS twin `underFloor`) applies only at export, in the dataset
  check's judge and at a run's input.
- Accepted/added labels are never rewritten for the size floor, so a floor change is a re-export, and held-out
  scores across a floor change do not compare.
- The only writer of size-floor rejects is `bulk::bulk_resolve_small` (undo `bulk_restore_small`).

### Dismissals

- Dismissals (`bulk::is_dismissal`: `auto_dismissed`, `spot_dismissed`, `size_floor`) and duplicates are no
  negatives: they stay out of `hard_negatives.json`, `rejected_boxes` and the repeats history.
- `reject_reason` is an enum; an unknown value loads as `RejectReason::Other` and round-trips.
- `reason` stays provenance (a suppression reason or another note); the reject reason is `reject_reason`.

### Unwanted classes

- Unwanted classes are labels mapping to no `collect.classes` entry, plus `collect.hidden_classes`
  ([Unwanted classes](training/review.md#unwanted-classes)).
- They are left out of the prefill and of auto-label runs, and not drawn.
- Making a class unwanted rejects pending model/auto boxes on unreviewed frames only
  (`bulk::bulk_reject_unwanted`).
- Reviewed frames change only on the user's confirmation. One question, `TrainArea.unwantedQuestion`, serves
  Review, Dataset and Auto-label; it and the server's message after it say how many boxes a person drew
  (`ReviewedUnwanted::drawn`): `labels::normalize` drops those at the frame's next save, so they are not "kept".
- What a bulk question says it will do is counted by the code that does it (`bulk::accept_edit` for the dry run
  and the run of accept-auto), never estimated from the filter.
- A frame accept-auto cannot accept takes no place of its limit: it stays at the head of the queue, and enough
  of them would hold up every frame behind them. "Run it again" is said only when another run would accept more.

### Duplicates

- Duplicates are found by `stacks.rs`, the twin of the page's `dupGroups`
  ([Duplicates and overlapping boxes](training/review.md#duplicates-and-overlapping-boxes)).
- Human boxes are never dropped.
- Nested or partial overlaps go to a human (`auto=overlaps`), never a bulk action, because neither size nor
  score tells the fragment from the real box.
- `overlaps_checked` marks a reviewer's look (`ReviewRules.overlapsCheckedOnSave`).

### Bulk edits

- The bulk edits of `bulk.rs` go through one runner (`bulk/run.rs`): find, limit, edit. The accept
  (`bulk::bulk_accept`) shares its find and its edit of one frame, but has a limit loop of its own.
- *Accept the N at this spot* on the Refine tab (`src/server/refine/spots.rs`) is separate code: it does not
  use the runner.
- The find runs on the threads of a walk and reads each label file once: `queue::listed_map` for the
  unreviewed frames the queue lists, `queue::over_days` or `queue::labelled_map` for label files whichever
  queue they are in. The frames are put in order before the limit, so a limit takes the head of the queue.
- A dry run answers with the counts of the find, on every frame found; only the accept's stops at its limit.
- A run edits one frame at a time on one thread. Each label file is read again under the write lock
  (`labels::update`), so a decision made since the find is never written over.

### Review queue

The queue (`queue.rs`, its parts in `queue/`) filters and orders the frames to review. The page's
walk-through is [How the queue orders frames](training/review.md#how-the-queue-orders-frames).

**The reference walk.**

- `queue::build` is the reference walk for previews, the CLI, coverage and spots; it sorts in uncertainty
  order. Bulk actions take the same walk and order through `queue::listed_map` ([Bulk edits](#bulk-edits)).

**Recommended order.**

- `GET /v1/review/next` alone defaults to Recommended (`recommend.rs`;
  [Recommended (default)](training/review.md#recommended-default)). Within that order:
  - reopened frames come first;
  - then the recall need, divided by (1 + event rank·P) with rare-visit expansion, compared in bands;
  - then uncertainty decides within a band.
- The recall need (`need.rs`; [The need](training/review.md#the-need)) weighs:
  - class×scene and camera cells against targets, with a rare floor;
  - held-out recall and a per-camera catch-up, both from `labels::recall`;
  - κ per camera (the camera's kept share of a class's proposals);
  - the cues missed / spot / region / day / gap;
  - one object, one term (one object proposed as several classes counts once);
  - a hard-negative share.
- Held-out steering pulls each cell to `HELDOUT_FLOOR` boxes over the listed days plus the
  `export::hash_heldout` days; held-out days get no missed or gap bonus.
- Walk and index call the same `need` functions on one `Filters.steer` snapshot per request
  (`server::review::steer`), so both give the same order. The snapshot takes:
  - recall from runs.json, read-only;
  - the listed days from heldout-days.json, read-only;
  - both are kept until the file's time or size changes, a damaged file's nothing too. After a read that
    failed the next request reads again: neither changes when the file can be read again (`steer.rs`);
  - the spot table from the index rows or a small folder's walk, both through `need::spot_obs` (the export's
    rules).

**Orders and filters.**

- `order` is read by `server::review::next_order` only, never `Filters::from_query`.
- `order=newest|oldest` sort by the sidecar time and are refused with `balance=`
  ([Date range and the two date orders](training/review.md#date-range-and-the-two-date-orders)).
- `date_from` / `date_to` (plus optional `time_from` / `time_to`, `HH:MM`) are filters:
  - the To minute is inclusive; a time without its date is 400;
  - they test the frame's own time (the sidecar timestamp) in the configured zone, never its day folder,
    because older collectors named day folders in UTC;
  - the answer's `dates` hint is the earliest / latest frame day of the scene/camera/bucket-filtered frames;
  - the bulk actions and the auto-label link follow the range;
  - random slots are off under a range.
- `auto=` and `balance=` keep their own orders.
- Balance weighs each camera's kept share of a class's proposals (`queue::proposed_labels`,
  `BalanceTally.precision`; [Balancing the dataset](training/review.md#balancing-the-dataset)).

### Random picks

- Random picks are in the default view only (`recommend::random_slots`): one slot in `RANDOM_EVERY` is a frame
  of a fixed hash pool ([Random picks](training/review.md#random-picks)).
- Pool membership is a hash of the frame's path (`recommend::in_pool`): nothing a model or reviewer does moves
  a frame in or out, so the held-out set includes frames nobody chose.
- The page saves `LabelFile.review_pick: random` on frames served as one (`ReviewRules.servedPicks`).
- The server drops the mark on a non-pool frame.
- An unknown value round-trips (`ReviewPick::Other`).
- Training scores random picks apart (`heldout:random`).

### Review index

- The index (`labels/index/`) answers only `GET /v1/review/next`, and only for folders of `MIN_INDEXED_FRAMES`
  frames or more.
- Its answer must equal `queue::build`: `index/tests.rs` `equivalence` compares them over the filter grid, and
  the review route tests run both ways (`both_ways!`).
- `index::written` (pushed only under the label write lock) makes the next query re-read that file.
- A day index or review queue that could not be read is marked (`unread` in `index/walk.rs`), because getting its
  rights back moves neither its length nor its time. Every scan tries the file, and walks its day again only once
  it reads: with a line of another day in the index, a day that counts as changed makes the scan a full pass.
- `index::rescan` (Rescan folder, `POST /v1/review/rescan`; [Rescan folder](training/review.md#rescan-folder))
  asks for a full pass now: never lost, coalesced, and answers carry `indexing` until its swap.
- `strays::find` lists images no frame names.
- Past `INDEX_CEILING_BYTES` the index is dropped and the route walks until the service restarts or another
  folder is chosen.
- Walks use `layout::Walker` and `crate::parallel::map_all`; label writes stay on one thread.
- Its row sizes are asserted in tests: keep them compact.

### Repeats and spots

- Repeats (`repeats.rs`), rejected spots (`spots.rs`, `triage::apply_spots`) and parked spots
  (`<review_dir>/spots/`) are explained in
  [Spot memory of fixed cameras](training/autolabel.md#spot-memory-of-fixed-cameras).
- The parked-spot store has its own mutex, never held together with the label write lock (which is not
  reentrant).
- Parking a spot (`POST /v1/review/spots/parked`) refuses a label that never parks (`statics::may_be_static`,
  400).
- The labels answer lists `parkable` (the wanted classes plus this frame's box labels) for the page's *Real,
  parked*.
- Spots parked before that rule still apply until retired.

### Review server routes

- `server/review.rs` holds the page, `next` and the labels routes; `server/review/` holds bulk, spots, folder
  and export.
- Handlers return `Answer` (a `Refused` propagates via `?`).
- The review folder is `collect.review_dir` (default `collect.dir`); auto-label runs follow it.

### Page-only decisions

- Page-only decisions with no Rust twin (`refineCurrent`, `suggestionKey`, `refineForSave`, `adjustingBox`,
  `ignoreOverlap`, ...) are tested in `tests/it/js_review_refine.rs`.
- Shift+Q looks in zoomed quarters (`ReviewTouch.quarterView`).

## Overlap suggestions

An overlaps run (`train overlaps`, the job in `training/overlaps/`) looks at pairs of nested or partly
overlapping boxes and stores a suggestion (which box to drop, or that they are two objects); a reviewer
answers it on the Review tab.
It works in assist mode only, because a blind test of automatic drops removed a real object 13 of 99 times.
The user view is [Overlap suggestions](training/autolabel.md#overlap-suggestions).

Key files: `collect/labels/overlaps.rs` (pure rules), `training/overlaps/` (the job),
`assets/review-rules.js`.

### Only ever writes `LabelFile.overlap_suggestions`

- The run writes through `overlaps::apply` under `labels::update`.
- It never changes a box's state, the frame's status, `reviewed_at` or `overlaps_checked`.
- Files it cannot read are counted and named in the summary (`Selection::unreadable`). A folder under review
  that goes during the run ends it as an error, never as a finished run.
- A suggestion's `why` has at most `MAX_WHY_LEN` (300) characters: `overlaps::suggest` cuts a longer one after
  a whole word, and `overlaps::shorten` does the same to a stored one wherever a label file is read. The page
  sends suggestions back as served, so a longer one would make its frame impossible to save. The check of
  what clients send (`overlaps::check`) stays strict.

### Answering a suggestion

- The page's `e` (`acceptOverlap`, Rust twin `overlaps::accept`) rejects the dropped box as `Duplicate` and
  never leaves the object without a box.
- `r` ignores the suggestion for this visit only (`ReviewRules.ignoreOverlap`): page state, nothing saved.

### Frozen parity fixture

- The rules (`src/collect/labels/overlaps.rs`) are ported from a research script that is not in the repository
  or its history.
- `tests/data/overlaps_parity.json` holds that script's answers on synthetic pairs. It is frozen and cannot be
  regenerated, so a difference is a change in the code, never a reason to edit the fixture.

## Dataset check (Refine)

The dataset check (`train refine`, the Refine tab) looks for label mistakes in reviewed frames: fold models
that never saw a camera day judge that day's frames, and their disagreements become suggestions stored on the
label file for a reviewer to accept or dismiss. A quick check does the same with one trained model. The check
runs as a job on the training queue and writes only the suggestion field. User views:
[Dataset check (cross-check)](training/dataset-check.md),
[Quick check with a model](training/dataset-check.md#quick-check-with-a-model),
[Closer look at loose labels](training/dataset-check.md#closer-look-at-loose-labels-tighten),
[Refine tab](training/dataset-check.md#refine-tab); the field format in
[Label file (version 1)](reference/file-formats.md#label-file-version-1).

Key files: `src/training/refine/` (`request.rs`, `selection.rs`, `pace.rs` and `outlook.rs`: the request, its
frames, the time and the preview; `judge.rs`, `quick.rs` with `quick/seen.rs`, `tighten.rs`, `job.rs` with its
parts in `job/`, `report.rs`), `collect/labels/refine.rs`, `src/server/refine/`, `assets/train-refine.js`.

### Fold and quick-check judging

- Fold models that never saw a camera day judge its reviewed frames (`refine/judge.rs`, pure; its constants
  are documented in [Judge constants](training/dataset-check.md#judge-constants)).
- A quick check (`--with-model`, `refine/quick.rs`) judges, with a trained model, the frames it never trained
  or validated on.
- The quick check is refused rather than guessed when that cannot be proven (`quick::seen_of`,
  `quick::check_weights`).

### Writes only `LabelFile.refine`

- The check writes through `refine::apply` under `labels::update`; the rules are in `collect/labels/refine.rs`
  (pure).
- Answered suggestions and suggestions of other kinds are kept.
- An unchanged result leaves the file untouched.
- A frame holds at most `refine::MAX_SUGGESTIONS`, strongest first: by band relabel > add > verify > tighten
  (what costs a model most per error), then by score.

### Fold safety

- `check_unseen` hard-fails when a fold frame is in the fold model's train/valid lists, by name and by
  `image_sources.json`.
- Fold training registers and benchmarks nothing (`NoHooks`).
- The check holds the training lock from after the selection to the last fold's write.
- `tighten` comes only from the closer look (`refine/tighten.rs`).

### Frames and folders that go during a check

- A frame whose image is gone or cannot be read gets no result and is counted in a warning. The model runs on
  the others (`relabel::skipping_unreadable`, shared with auto-label).
- When frames got no result or could not be written, `RefineJob::write_into` asks
  `CollectConfig::review_folder_problem` again. A folder that went fails the fold or the quick check; it never
  counts as done. A pass in which no frame got a result fails the same way with the folder there.
- When selected frames are gone before a pass, the folder is asked for before they count as deleted. After the
  selection it is asked for before a dataset with too few frames is refused.
- A folder that is itself a Linux mount point stays behind as an empty folder after an unmount and counts as
  there, so a check can still end as done.

### Staleness and JS twins

- `refine::live` decides staleness at read time.
- `accept` / `dismiss` are pure.
- The JS twins `liveRefine` / `acceptRefine` / `dismissRefine` in `assets/review-rules.js`, and
  `refine::live_json` key for key, are parity-tested in `tests/it/js_rules.rs`.

### Dataset check reports

- The full check writes `<review folder>/refine/report.json`; the quick check writes
  `refine/report-quick.json`. Neither replaces the other.
- A report of a newer format reads as "newer", never "damaged".
- Server: `server/refine/`: `mod.rs` the page and `GET /v1/refine`, `start.rs` the preview and the start of a
  check, `report.rs` reading the reports, `open.rs` the kept counts of open suggestions, and one file per card
  (`spots.rs`, `floor.rs`, `coverage.rs`).
- The page's pure sentences are in `globalThis.RefineFloor` (`assets/train-refine.js`, node-tested).

## Train area

The Train area is the part of the web UI where you collect, label, check and train: nine tabs, each its
own page and its own item of the side rail. The server renders each tab from shared parts
(`server/train/`, `templates/train/`); a status strip at the top of every tab shows counts and one
suggested next step, which the browser fills after the page is up from `GET /v1/train/summary`. That
route never walks the dataset on the request path: a walk runs on its own thread and its answer is kept.
Jobs started from the tabs (import, auto-label, refine, training) run on the one training queue described
under [Training](#training). The user view is
[training/README.md, "Train area"](training/README.md#train-area).

Key files: `server/train/`, `templates/train/`, `assets/train-area.js`, `server/train/jobs.rs`,
`server/train/runs/history.rs`, `server/train/runs/view.rs` with its parts in `server/train/runs/view/`,
`training/eta.rs`.

### Tabs, rail and strip

- The nine tabs are `/train/{collect,import,autolabel,review,refine,dataset,train,models,jobs}`, each a
  side-rail item.
- A tab's form posts are under it: `/train/<tab>/<action>`.
- Every tab includes `templates/train/head.html`: the sr-only h1, the strip and `train-area.js`.
- The rail names `/train/models` "Trained models"; Review's narrow rail calls it "Trained"
  (`page::shortened`).
- The strip shows counts and one "Suggested next" line. `TrainArea.nextShown` hides that line:
  - on the page it links to;
  - on Jobs, for a job;
  - on Review;
  - for the model steps (`benchmark_model`, `use_model`) on Collect, Import, Auto-label and Refine.
- **A machine that cannot train says so before anyone collects for weeks**: Home beside *Turn on collecting*,
  the Collect tab under its switch, and the steps that lead to collecting. One wording,
  `Capability::no_training_note`; the hardware is read at the start, so it is never "not known yet".

### Summary route

- `GET /v1/train/summary` + `train::next_step` fill the strip and the rail's badges, and never wait for
  a walk.
- `queue::tally` runs on its own thread; a stale answer is served while it walks. A walk's answer is
  kept for `keep_for` (20 times what the walk took, at least 10 s), so a large dataset costs little
  however often the strip asks.
- The rail's `?rail=1` ask off the Train tabs starts a walk at most every `RAIL_GAP` (5 min), also past
  `keep_for` or a rescan, so an open Home or Stats tab on the machine that runs Blue Iris walks the
  review folder at most that often.
- `job.state` is running|paused|queued.
- `jobs` is counted from the Jobs tab's own list (`jobs::view`, memory only).
- The check steps' counts come from `server::refine::open_cached`, never waited for.
- `unreadable` is `Tally.unreadable`. An `export.json` that is not there is an export without a report; one
  that is there and gives no frame count is `export_unread` (`exports::export_row`).

### Train area counts

One definition per word (user view [training/README.md, "Counts"](training/README.md#counts)):

- collected = the dataset index count;
- to review = `Tally.queued_to_review`: Review's default Remaining plus frames whose details file does
  not read (a test pins it);
- `frames_not_sent` = unreviewed, never queued.

A changed meaning gets a new JSON key, never an old key repurposed.

### Suggested next step

- `train::next_step` continues past training: `benchmark_model`, then `use_model`.
- `benchmark_model` is the only step that leaves the area. The names in `benchmark.json` are cached per
  file stamp (`BENCHMARKED`).
- `use_model` links to `/train/models#run-<id>`, which opens that run's Details.
- With `export_unread` no step says how many frames were reviewed since the last export. With nothing else to
  do, the last step says why (`export_unread`) in the place of "All caught up".
- GET /train never leaves the area (`entry_link`).

### Jobs tab

The Jobs tab is `server/train/jobs.rs`, `runs/history.rs` and `training/eta.rs`:

- `HistoryFilter` comes from `?kind=&failed=`, is kept through job actions and is applied on change.
- Busy jobs come first and are never cut, then the newest `HISTORY_SHOWN` (25) finished ones;
  `shown=<n>` / `all=1` show more.
- A finished job is one line (`span.tr-done-head`, ellipsis) until its More opens.
- `LastLine` / `last_line_with` build the one Last line that Import, Auto-label and Train show.
- Disk use is measured for failed or cancelled runs only, as on the Models tab
  ([Trained models tab](#trained-models-tab)).
- `JobClock` (`training/eta.rs`) is memory only.
- The Jobs list is polled on the Jobs tab (riding the history's chain through `TrainArea.ride` while it
  follows a job) and, off it, only by a Last line naming a busy job.

### Tab pages and scripts

- Import / Auto-label / Train / Models / Jobs have one template struct each over the shared `TrainPage`
  (`server/train/runs/view.rs::tab_view`); each builds only what its tab shows.
- Each loads one script (`assets/train-{import,autolabel,train,models,jobs}.js`) over `TrainArea`
  (`train-area.js`), which holds:
  - form helpers;
  - `jobs(query)`;
  - `latest(delay)` (latest wins + debounce);
  - the Jobs card's `follow` poll;
  - `here(loc)`: a reload keeps a tab's own query, never a POST address;
  - pure `lastLine` / `importLine` / `refineLine` / `trainLine` for the bars (`tests/it/js_training.rs`);
  - pure `unwantedQuestion`, the one question before boxes of reviewed frames are rejected
    (`tests/it/js_review_bulk.rs`).

### Trained models tab

The Models tab shows one row per run:

- A `CurrentDefault` line above the rows names a disabled default and, for a default with no
  `benchmark.json` result, its earlier runs in History (`HISTORY_RUNS`, counted by History's loader).
- Runs share a group by their held-out frames, classes and merges. The key names the whole held-out set, not its
  labels nor how many of its images an image limit left: `BenchSummary::heldout_labels` differs for both, and when
  it does in a group, or is known of some runs only, the head says so (`labels_note`). The Comparison card does
  not compare such runs, nor runs on other held-out frames: only the time keeps a best mark, and the runs stay in
  queue order (`Comparison::comparable`).
- The rows are a fixed-layout table while its box is at least 40rem wide (container query
  `tr-results`), cards below.
- It never scrolls sideways, so an open Details row is never cut.
- A row's size (what deleting the run's folder frees) is read from every file of the run, so it is kept
  (`training/retry/sizes.rs`):
  - for 10 minutes (`KEEP`), and only while the run has the same state and end;
  - one view walks folders for about 300 ms (`PAGE_BUDGET`), the newest runs first, but always one. The other
    rows have no size, and later views measure them. A folder that could not be read whole has none for the
    10 minutes, so that it does not take the time of the others on every view;
  - all kept sizes are dropped when a run's folder is deleted (`retry::delete_run_files`), when the Storage
    card or the daily sweep deletes something (`storage::remove_counted`), when a run's dataset is prepared
    and when a run fails or is cancelled, because runs, exports and staging folders share files as hard
    links. What anything else changes (another process, a person, a frame deleted from the dataset) shows
    after the 10 minutes at the latest.
- *Remove and delete files* shows while the run's folder is there, whether its size is known or not. An
  unknown size is left out of the button and its question, never shown as 0. The removal measures for itself.

## Training

Training turns the frames you collected and reviewed into a model of your own. It is user-triggered
only: nothing starts a run but you, from the Train tab or `train run`. A run is one job on the training
queue: it sets up a separate Python environment, assembles the dataset in Rust from review exports, runs
`scripts/train_model.py` (which trains and exports a static ONNX in one process), installs and registers
the model, and benchmarks it on its held-out frames. Switching the default model to it is a separate
step you take. The user view is [training/train.md](training/train.md); the dataset steps are in
[training/export.md, "Dataset"](training/export.md#dataset).

Key files: `src/training/`, `scripts/train_model.py`, `training/plan.rs`, `training/job.rs` with `job/stages.rs`,
`job/stages/attempts.rs`, `job/install.rs` and `job/failure.rs`, `training/dataset.rs` with its parts in
`training/dataset/`, `training/service.rs` with `service/store.rs`, `service/worker.rs` and `service/settle.rs`,
`training/ledger.rs`, `training/switch.rs`.

From a camera frame to a model in use: frames enter the dataset folder, labels are written under the
label write lock, reviewed frames leave as a review export, and a training run reads exports, trains,
installs and benchmarks; the switch is your own step.

```mermaid
flowchart TD
    accTitle: Dataset and training pipeline
    accDescr: Collector and footage import write frames into the dataset folder. Auto-label adds pending auto boxes and Review saves decisions into the label files, both under the label write lock. The dataset check judges reviewed frames and writes only refine suggestions, which Review answers. The review export reads the reviewed frames and holds out whole camera days. A training run assembles the dataset from exports, holding out and validating by camera day, trains with train_model.py in the train-env, then installs the model and registers and benchmarks it through Hooks. Using the model as default is a separate user action.
    COL["Collector (collect::store)"] --> DS
    IMP["Footage import (training::import::write)"] --> DS
    DS["Dataset folder: image + sidecar + index.jsonl line (layout::write_frame)"]
    DS --> AL["Auto-label: pending auto boxes (labels::update)"]
    AL --> LF["Label files (stem.labels.json)"]
    DS --> RV
    RV["Review save (labels::write_checked, label write lock)"] --> LF
    LF --> RF["Dataset check / Refine: writes only LabelFile.refine"]
    RF -->|"suggestions answered on Review"| RV
    LF --> EX["Review export: reviewed frames, held out by camera day"]
    EX --> ASM["Dataset assembly (training::dataset): held-out and validation by camera day"]
    ASM --> TR["Training run: train-env, train_model.py, ONNX export"]
    TR --> HK["Install (job::install), then register and benchmark (Hooks)"]
    HK -.->|"user: Use as default"| SW["Model switch (training::switch)"]
```

### Training environment and families

- Training is user-triggered only.
- `capability` gates by GPU: CUDA lanes by compute capability + driver, MPS on Apple.
- Training uses a separate `tools/train-env`, built from `scripts/model-export/locks/train-*.txt`.
- Families: YOLO26/11/v8, RF-DETR, RT-DETRv2, D-FINE.
- A run trains on the one GPU it was given (`--device cuda:N`). transformers' Trainer (RT-DETRv2, D-FINE) takes
  every GPU it sees, so for it alone `train_model.py` (`own_card`) sets `CUDA_VISIBLE_DEVICES` to that card before
  PyTorch looks. N counts within a list the operator set, in the order of `CUDA_DEVICE_ORDER`, as the service's
  own count does. The events keep the name `cuda:N`. Tested by `scripts/ci/test_train_script.py` without a GPU.

### Installed files

- `job::install` writes `<name>.provenance.json`, `<name>.yaml` and, last, `<name>.onnx`.
- **It never replaces or removes a file that is there already.** `job::in_the_way` names what holds one of the
  three names, and an OpenVINO `<name>.xml`, which would get the new class names. It is asked when the page picks
  a default name, when the run is planned, when it starts and again before the first write.
- Each file takes its name only while nothing is there (`install::place`): by a hard link or, on a file system
  without them, with an empty file of its own that the model file then replaces. So a file that comes at any
  moment stays, and of two installs of one name the second is refused.
- An install that fails takes back only the files it put there itself, and only while they hold what it wrote
  (`install::put_all`). The run keeps its checkpoint for *Retry export*. When its class file or its own empty
  file cannot be removed, the provenance stays with it and says whose it is.
- The class file and the `.onnx` are written out to the disk before they get their names (`fsx::sync_written`)
  and the folder after (`fsx::sync_dir`): the checkpoint goes once the model is registered. A file system that
  cannot do that fails no install.
- Files that a crash left of the run's own install do not stop its *Retry export*: the provenance, written first,
  names the run. A class file beside it counts as the run's only with the content the export writes again.
- **An install folder outside the data root follows the dataset folder's rule for a missing drive**
  (`job::install_folder_problem`; [The dataset folder's drive](#the-dataset-folders-drive)): it is
  asked when the run is planned, when it starts, before staging and before the install, and made one level only.
  A *Retry export* never makes it, because the run that left the checkpoint had it.
- `train_model.py` writes the `.yaml`, for the service as for a run by hand: the class names plus `family`
  (the service's word) and `size`, because people copy only it and the `.onnx` to another machine. Facts only,
  no precision; nothing reads `size`. Older versions read the names and ignore the rest.

### Prepared image names

- One rule: `dataset::names`.
- `image_name` cuts only the stem to fit 120 bytes; the label stem comes from the same helper.
- No two images share a stem, whatever their extension or case (the second gets `-2`): a stem names one label
  file, and names that differ only in case are one file on NTFS, APFS and exFAT.
- Readers also try `legacy_spelling`, the old whole-name cut.

### Dataset assembly

`training/dataset.rs` (the frames, options and plan) and `dataset/`, whose `read.rs`, `plan.rs` and
`write.rs` are the three steps (user view [training/export.md, "Assembly"](training/export.md#assembly)):

- A file or folder of an export that is not there and one that cannot be read are two answers
  (`dataset::read::if_there`; "not there" is proved by `layout::file_gone`). The second stops the assembly and
  names the file: `heldout.txt` / `test.txt`, `manifest.json`, `export.json`, `ignore.json`, the class list, a
  label file or its folder, an image or an image folder. Else a run would train on held-out images, or on
  objects as background. The same goes for a list of held-out images, a class list or a label file that is not
  UTF-8. `frames.json` and `hard_negatives.json` only rank and mark frames, so for them it is a warning. A
  `manifest.json` that reads but is no manifest is a warning, because it may be another tool's. An
  `export.json` that reads but is damaged counts as the export's own: every image must have its label file.
- These warnings (`Source::warnings`) come before the plan's in the pre-flight report, in `train prepare
  --dry-run` and in the written dataset (`dataset::source_warnings`). They are not in `Plan::warnings`, which
  the plan's fingerprint covers.
- The held-out set is chosen from all review frames before the scene filter, so runs with other scene
  filters are benchmarked on the same frames (`heldout_fingerprint`; random picks never in it: the
  random-pick flag neither chooses held-out frames nor changes the fingerprint; a held-out random pick is
  tagged `heldout:random` and scored apart). When every frame is from one camera on one day, frames are held
  out one by one, with a warning.
- Validation is whole camera days (`dataset/valid.rs`), because frames of one camera day are
  near-duplicates and validation on them cannot see overfitting. Without camera/day tags or with fewer than
  `MIN_VALID_GROUPS` (3) camera days it falls back to a frame-by-frame split, with a warning.
- Validation adds whole days up to `VALID_CLASS_FLOORS`.
- Listed held-out days (`Options.frozen_heldout`) are held out even from an older export's train split.
- A camera day the exports of a run disagree about (held out in one, not in another) is used for testing only,
  with a warning (`disputed_days`, `Stats.disputed_days`): frames of one day are near copies, so the scores
  would read too high. It is found after the duplicates are removed and then treated like a listed day, so no
  fallback split trains on it; but where one other day is left, it is used whole for training and validation
  instead of being split frame by frame. A split inside one export stays that export's.
- Ignore mode: `dataset::IgnoreMode`.
- Static cap (`Options::static_cap`): `collect/labels/statics.rs`, pure; persons and animals never
  form spots.
- Parked cap: frames with nothing but parked-spot boxes are capped at `PARKED_CAP` per spot, because the
  same crop again and again would dominate training.
- Opt-in balancing.
- Size-floor restore at the run's input (`restore_floor`).
- `training/preflight.rs` is the one report behind the page, `balance-preview` and
  `train prepare --dry-run`.

### One convergence rule for every trainer

- `Convergence` in `train_model.py`, Rust twin `progress::convergence_run`, parity-tested.
- `RunSettings` (`training/progress.rs`) records what changes results (ignore mode, negative share,
  static cap), and `compare.rs` (`training/compare.rs`) warns on mixed values.

### Training queue ownership

- A queue that finds `.queue.lock` held is a guest: its records are read-only and every job and removal
  is refused. The server's queue retries on each read through `refresh`.
- Cancel, Finish now, Pause and Resume answer whose jobs the page shows then (`train::runs::foreign_jobs`),
  also before the server's queue has started. They never start it: a started queue owns the folder. Finish now
  names the run's stop file (`job::stop_file`), because Ctrl+C in that command loses the training. When the lock
  file cannot be opened or locked (`task::Holder::Unknown`), the folder counts as owned for readers, until the
  queue starts (it then owns the folder without the lock), but the answer names that file and no other process.
- **A stop for the process's exit tells the running job first** (`TrainingService::stop_for_exit`), then writes
  the queued ones as interrupted: that write can hang on the folder's drive, and the job would lose the time it
  has to end in. The running job is told once more after it, for one that started in between.
- A run that failed by itself before the stop keeps its own error, also when the stop comes while its scratch is
  deleted or its checkpoint hashed: what ended it is decided once, as it ends (`TrainError::interrupted`). Until
  that is done the run shows as running: Cancel, Finish now and Pause then say that it has ended
  (`TrainingService::ending`).
- **A training folder that is not there is not an empty one.** The rule is the dataset folder's ([The dataset
  folder's drive](#the-dataset-folders-drive)), asked by `training::folder_problem_at`: the default folder may
  be made, a chosen `training.dir` when the folder above it is there and the process never saw it.
  - A queue that opens such a folder is *away* (`Stores::away`): it makes nothing, takes no lock, has no
    records, writes nothing, and refuses every job and removal with the folder's name. `refresh` opens the
    folder once it is there. The CLI's job commands end with the same sentence, and settle no ledger entry.
  - A chosen folder that cannot be made is missing from then on, and not tried again
    (`training::folder_not_made`).
  - A folder that goes while the queue owns it is asked for before every job and removal
    (`TrainingService::folder_there`), and again when a queued job's turn comes (`worker_loop`): that job
    fails with the folder's name. The records stay in memory and are saved once it is back.
  - `while_idle` is not refused, because choosing another folder is one of its actions.
  - An empty mount point passes the rule, so the queue makes its files under the mount. Until it has read or
    written a record, `refresh` looks whether one has appeared (`task::holds_records`) and opens the folder
    again. After that the rule for saves holds ([`runs.json` and `tasks.json`](#runsjson-and-tasksjson)).
  - The Train area's pages, the Storage card and `train list` say that the folder is not available instead of
    "nothing yet" (`training::folder_problem`), and the strip gives no other advice
    (`training_folder_missing`).
  - A review export and `train prepare` that would write into the missing folder are refused. A review export
    to another folder leaves no note of its scratch folder (`exports-pending/`).
  - `queue_busy`, which the supervisor asks all the time, reads the folder again only for a guest.
- The CLI's job commands (`start_owner`) refuse while the service owns the folder; `train list` only
  reads.
- A run holds `<run dir>.busy` (`storage::busy`) for its whole training.
- Remove with files, Retry export and the Storage card's Remove export refuse while it is Live
  (`service::run_in_use`).
- `TrainingService::while_idle` (holds `admit`, which every enqueue takes first) runs remove-env, the
  training-folder move and SAM 3 Remove with no job queued under them. Remove with files holds `admit` too, so
  no Retry export of the run is queued while its files are deleted.
- **Runs asked for together are all queued, or none is** (`TrainingService::enqueue_all`, for the Train tab's
  form and `train run`): a page that says "Not queued" has started nothing. Under one hold of `admit` and of
  the list, every run is checked against the list and the runs before it (model name, ID) before the first is
  recorded; then one save. When the queue's thread is gone, all that still wait fail.

### Protection

`src/training/job/attempt.rs` points here (user view
[training/train.md, "When a run fails"](training/train.md#when-a-run-fails)):

- A failed run keeps `work`'s checkpoints (`training/retry.rs`, `train retry-export`), because
  training and export share one process and a late failure would otherwise cost the whole training.
  Training itself does not resume.
- Scratch in `job::FAILED_RUN_SCRATCH` goes once the trainer is reaped; a shutdown keeps all.
- An OOM never restarts a run whose checkpoint is kept (3 finished epochs or training ended).
- A restart empties `work` but for the stop request, which Finish now may write at any moment.
- Retry export runs on the CPU: when the GPU a run was given is gone, it uses the environment of another GPU
  here, one that is installed first, else the automatic pick's (`retry::stand_in`), which is downloaded only
  with `allow_large_downloads`. A run with the automatic GPU takes the present automatic pick. A machine
  without a GPU it can train on still refuses.
- Only a finished run whose training ended keeps its measured batch as the suggestion
  (`training::measured_peaks`): one that ran out of memory falls back to the 90% rule, also after its Retry
  export.
- An early GPU OOM (before `OOM_RETRY_EPOCHS` finished epochs) retries at half the batch.
- A host OOM halves the loader workers, never the batch (`training::workers_for`).
- The rule is pure: `job/attempt.rs::next_attempt`; the stages are in `job/stages.rs`, the attempts in
  `job/stages/attempts.rs`.
- `check_disk` refuses up front.

### Training ledger

`<data root>/.training-runs.json` (`src/training/ledger.rs`, format in
[reference/file-formats.md](reference/file-formats.md#training-ledger)) is the only thing that decides whether
a run may be retried. Retry export unpickles a checkpoint, which can run code from it with the service's
rights, and a training folder can be prepared or edited by someone else, so nothing in that folder is asked,
`runs.json` least of all.

- An entry holds the run ID, the training folder and the family. It is **open** from the start of the training
  (`service::settle::record_start`) and changes exactly once, before `runs.json` is written (`service::settle::record_end`): to
  **failed** with the SHA-256 of every file the trainer's export reads, or with "no checkpoint"; or to
  **closed** (done, cancelled, or removed with its files while still open). Files that cannot be read count as
  no checkpoint.
- Retries never write to it, whether they work, fail, are cancelled or are interrupted.
- An entry still open when a queue that owns the folder starts (after a crash or a stop) becomes failed then,
  on a thread of its own (`service::settle::settle_open`), so neither the start nor the request behind it waits. Until
  then a retry is refused with "try again shortly"; `train retry-export` waits instead
  (`TrainingService::wait_settled`).
- The web queue usually starts at its first use, because it then owns the folder and `train` commands are
  refused. When the ledger has open entries of the configured folder, the service starts it at once instead
  (`train::runs::begin`, from `src/runner.rs`, on a thread of its own), so the files are trusted no longer than
  until the next start with the folder's drive.
- Only a start does that, or the return of a drive (below). A switch of the training folder while the service
  runs (before the queue's first use too: `TrainingService::start_unsettled`), a guest, and a guest that becomes
  the owner leave entries as they are, and so does a start while the run's `.busy` marker is Live.
- A start without the training folder's drive must not take a checkpoint that is on it for none, because that
  is for good. All entries stay open while the folder is away. In a chosen folder that is there (a mount point,
  perhaps with records written meanwhile), so does the entry of each run that is not there and is not in
  `runs.json` (`service::settle::may_be_on_drive`). In the default folder such a run was deleted: no checkpoint.
  - "There" means the run's `data/dataset.json` (`service::records::run_is_there`). A trainer that outlives its drive
    makes the run's folder again in the mount point, but never that file.
  - The queue remembers exactly those entries (`Stores::owed`). `refresh` has them checked when it finds them as
    the folder's owner: not as a guest, not after a switch of the folder, and no entry opened since.
  - Runs that may be on a drive do not alone make the service start the queue (`service::start_settles`), or
    `train` commands would be refused for good after a chosen folder was emptied. The first use checks them.
- A run that got as far as training and is not there when it ends, in a chosen training folder, counts as one
  whose drive went (`service::settle::look_at`). Its entry stays open and is owed too (`Inner::drive_went`), as is one
  that goes while its checkpoint is hashed. An owner's `refresh` has it checked once the run is there again
  (`TrainingService::check_returned`), else the next start does.
  - When reading the checkpoint fails as on a device that is gone (`ledger::Unreachable`), only the next start
    checks it: the folder still seems to be there, and every `refresh` would try again.
  - The run's record says so (`RunRecord::drive_went`), because the queue may save `runs.json` into the mount
    point meanwhile. Without that, a later start would find the run listed but not there and take it for deleted.
    A record that is still running in the file (a crash) says nothing about a deletion either.
  - A run's files deleted by hand from a chosen folder while it trains look the same: its entry stays open.
- Nothing is hashed during the stop (it has a deadline) or while a lock of the queue is held.
- `enqueue_retry` requires `run_dir` = `<training folder>/<id>` (`retry::is_run_dir`, shared with
  `delete_run_files`) and compares the hash. `stages::export_retry` compares it again just before the script
  starts, after it removed the script's own scratch, which the script would read back.
- The Retry export button asks the ledger on every view, by file names and sizes only (`ledger::Offers`). When
  the ledger cannot be read, no run has the button, and a failed run with a checkpoint says why in its row
  (`Offers::withheld`).
- A run without an entry (an earlier version's, or from another installation's folder) is refused: train it
  again.
- Every change holds `<data root>/.training-runs.lock` (fs4), since the service and a `train` command may both
  write. A file that cannot be read, or a newer version's, is never written over; a damaged one goes through
  `json_aside`, and its runs are then unknown.
- Known limit: a file changed between a crash or stop and the next start is trusted; when that start is
  without the drive, or the drive goes while the run trains, one changed until the queue finds the drive again
  too. Accepted by the owner (2026-12-25), so that such a run keeps its Retry export.

### Training worker count

- `training::workers::learned` (pure) adjusts the automatic count from past runs'
  `RunRecord.resources`.

### Model switch

`training/switch.rs` (user view [training/trained-models.md, "Use as"](training/trained-models.md#use-as)):

- Revert swaps `previous_default` (one level).
- A verifier is replaced only when named (`replace_verifier`).
- `Hooks::baseline` benchmarks into the run folder, never `benchmark.json`.

### Training jobs

- Import, auto-label, overlaps and refine are `task::Task`s on the one-at-a-time queue, recorded in
  `<training dir>/tasks.json` beside `runs.json`.
- A running job pauses / resumes (`PausableRunner`); paused time does not count toward timeouts.
- Epoch history is `<run dir>/history.jsonl`; readers that draw no charts use
  `TrainingService::records` (runs without history).

## Import and auto-label

Footage import and auto-label are the two jobs that fill the dataset before review. Import
(`training/import/`) extracts frames from footage (your videos, Blue Iris clip and alert folders, a
video URL, the pinned public clips), keeps the ones worth labelling and writes them through the
collector's frame writer. Auto-label (`training/autolabel/`) runs labeler models over frames and writes
their proposals as pending `auto` boxes into each frame's label file, deciding per frame under the
label write lock. The user views are [training/import.md](training/import.md) and
[training/autolabel.md](training/autolabel.md).

Key files: `training/import/`, `training/autolabel/` (`request.rs`, `plan.rs`, `job.rs` with its parts in `job/`,
`triage.rs` with its parts in `triage/`), `catalog/autolabel.rs`, `server/train/sam3_access.rs`.

### Footage import selection

- Import selects frames by scene change + dHash + SigLIP k-center.
- The licence is confirmed and free space checked.

### Images an import cannot read

- A folder or file the listing cannot read is counted in a warning (`Discovered::unreadable`). The chosen
  folder itself is an error.
- The chosen folder is asked for again after the listing: one that went meanwhile is an error too, never an
  empty folder. A Linux mount point, which stays as an empty folder after an unmount, counts as there.
- A kept image that is gone or cannot be read at the write is left out and counted (`ImportReport::unread`).
  It stops the import when the folder it came from went, or when no frame could be written and none was
  imported before.
- A Cancel during the write keeps the frames written and says how many. A full disk stays an error, also when
  frames were written.
- Frames that cannot be queued for review stay in the dataset, and the import is still listed in
  `imports.jsonl` (`record_written`). The import fails and says that the frames are there; after a Cancel its
  summary says so. A rerun skips them as imported before, except those of a URL import that was stopped or could
  not be listed: that one names the frames to delete first (`url_again`).

### Never the same footage twice

Assembly holds whole camera days out for testing, so a second copy of a picture under another day or camera could be
trained on and tested on.

- An import never reads our own pictures (`source::Own`, `import::own_folders`): the dataset folder and the training
  folder whole; of the folder under review and the folder it writes to only the scene folders, because those can be
  a person's own folder with clips in it. The walk leaves them out and says so; a source that is one of them or
  lies in one is refused. Links are resolved on both sides.
- A video that is in already is skipped before its extraction (`import::repeats`, owner's decision). It is known by
  its print (size, SHA-256 of the first and last MiB) or by the id of a site in `repeats::ID_SITES`, among the
  videos of earlier imports into the same dataset folder and those of the import itself. The id alone is enough
  there: such a site sends the same video in other bytes.
- `ID_SITES` is a short allow list: yt-dlp extractors whose ids name one video across the whole site, each checked in
  yt-dlp's source. Skipping another video is worse than missing a copy, and a rule by exclusion would depend on the
  yt-dlp version (`telegram:embed` ids are message numbers within a channel, `Txxx` stands for
  several sites). For every other site only the print decides. An id with a character of a query is no id either.
- What the provenance keeps of a site is a separate, wider rule. Extractors that read a player on any page
  (`generic...`, `wordpress:...` and the exact names in `NO_SITE`, such as `html5`) mostly make the id from the URL,
  so it can hold a token and is dropped or cut. `repeats::is_site` and its twin `no_site` in
  `scripts/import_footage.py` decide.
- A URL has no recording time: its frames count from the time of the import (`job/url.rs`), so a second import does
  not find them. The message of a stopped URL import says which frames to delete before the next
  (`ImportJob::url_again`).
- Of copies in one import the first whose name gives the recording time is read, else the first (`repeats::split`,
  for the job and the preview).
- `imports.jsonl` records the videos an import finished (`finished_videos`): those of which every kept frame is in the
  dataset. Frames that were there already count (`write::Step::Already`) and are recorded with the video, but the
  line's `frames` counts only what this import wrote. A stopped write or a frame that was not found again at full
  resolution leaves a video unfinished.
- Nobody is locked out: a recorded video counts only while one of its frames is certainly or possibly there
  (`layout::frame_gone`). Deleting them is the one way to import it again; the message names those that are still
  there and all their folders.
- A video that cannot be read, or an unreadable line of the list, never makes a video count as imported. The
  line is said in a warning when the import has videos.
- An import that finds only such videos, and maybe some that cannot be read, ends as done
  (`ImportJob::nothing_new`) and lists nothing.
- The preview leaves the same videos out of its counts. It opens only files whose size matches another one, and
  says how many it had no time for.
- A skipped part of a segmented Blue Iris recording still counts for the start time of the later parts.

### Downloading a video URL

The URL comes from a signed-in user and the site's answers from anywhere, so the fetch is closed in
(`scripts/import_footage.py`, `training/import/source/url.rs`):

- Internal addresses are refused by name, after resolving, and for every connection the process opens
  (`ConnectGuard`, a Python audit hook), so a redirect, a segment or a changed DNS answer cannot lead to one.
  Behind a proxy only the proxy is seen. `tests/data/import_internal_ips.json` is the shared list of cases for
  the Rust and the Python check.
- yt-dlp loads no plugins (`YTDLP_NO_PLUGINS=1` in every child, and `no_plugins` in the script) and starts no
  program: only formats its own downloader can fetch over http(s), HLS or DASH are chosen.
- A URL with a user name or password is refused. The full URL reaches the script in `<work>/url.json` (0600), never
  in argv; logs, titles and records get it without query and fragment (`Redactor`, `source/url.rs`).
- `scripts/ci/test_import_fetch.py` runs the script against a local server with the pinned yt-dlp.

### Auto-label proposals

- Auto-label proposes pending `auto` boxes: MM-Grounding-DINO + RF-DETR L, with VLM / SigLIP checks.
- A VLM no ranks a box, never hides it.

### Frames without a result

- A frame without a result (its image is gone or cannot be read, or its proposals line does not parse) is left
  as it was: no marker, no reopening, never "found nothing". The report counts it (`frames_no_result`), and
  the summary names the first one.
- A run in which no frame got a result fails.
- A model run detects through `relabel::skipping_unreadable`. A pass takes the images in order. When it fails
  and the first image without a result can be read, that is the model's own error, and no other image is read.
  Else the frames finished keep their results (`relabel::PassFailed`), the images that cannot be read are left
  out, and only the rest run again. After `MAX_PASSES` the rest counts as without a result.
- When the folder under review goes during the run, the run names it (`check_folder`). When it goes during the
  writes, the error also says how many frames were saved (nothing queues them for review), where the proposals
  are kept, and to run again (`folder_went`). The storage sweep does not write them: that is for a crash.
- What the selection cannot read is counted (`preview::unread_text`), in the preview and in the run's summary.

### Auto-label reruns

`triage::apply_labelers` decides under the write lock by the frame's status at write time (user view
[Auto-label, "What happens to reviewed frames"](training/autolabel.md#what-happens-to-reviewed-frames)):

- Reviewed frames only get votes and gated missing objects (a check that never ran is no evidence).
- Confirmed-empty and skipped frames only get votes and the marker.
- `--with-model` over reviewed frames (`triage::apply_relabel`) sends a frame back when the model disagrees with
  its labels (`triage::disagreement`). A detection the merge drops for a box a person rejected is no
  disagreement: there is nothing to look at. A box that went with its class or as a duplicate is none of
  these, also when a person drew it: nobody said that there is no such object.
- `--with-model --missing-only` (`triage::apply_missing`) skips frames the model trained on.
- Undo: `bulk::bulk_restore_reopened`.

### SAM 3

Opt-in, gated, `catalog/autolabel.rs` (user view
[Auto-label, "SAM 3"](training/autolabel.md#sam-3-as-the-open-vocabulary-labeler)):

- It takes gdino's seat; nothing here claims it is better (its full evaluation has not run).
- **SAM 3 boxes never triage `accept`**, because `ACCEPT_SCORE` was tuned for gdino + RF-DETR and a
  bulk accept reaches exports.
- SAM 3 boxes are never dismissed by tier or spot.
- Access UI: `server/train/sam3_access.rs`.

### Auto-label tiers

- `triage::tier`, constants in `triage.rs`: dismissed boxes are `state: rejected` with a dismissal
  reason.
- `labels::needs_decision` refuses a save that would turn a flagged box into a label.

## Storage and memory

Disk and memory the service gives back without losing anything. A sweeper (`src/storage/`, at startup
and once a day) deletes only files that are rebuilt or downloaded again when needed; your data is never
among them. Saved-image retention has its own narrow rule. For memory, jobs warn about short GPU memory,
freed host memory goes back to the OS in coalesced trims, and Linux binaries bound the glibc allocator.
The Storage card shows what is safe to clear:
[guides/web-ui.md, "Disk use: the Storage card"](guides/web-ui.md#disk-use-the-storage-card).

Key files: `src/storage/` (`busy.rs`, `caches.rs`, `sweep.rs` with its parts in `src/storage/sweep/`,
`usage.rs`, `usage/count.rs`), `retention.rs` with its parts in `src/retention/`, `private_dir.rs`,
`backend/vram.rs`, `backend/memory.rs`, `prep.rs`.

### What the sweeper deletes

The sweeper deletes only rebuildable files:

- caches unused 60 days by a `.last-used` marker; no marker = the clock starts;
- per-model compiled subfolders whose model file is gone or changed, also inside a folder in use
  (`caches::sweep_compiled`);
- a leftover `tools/uv-cache` a day old, under a try of the export lock;
- staging and job `work` whose `.busy` marker (`storage::busy`) is unlocked; `Busy::finish_removing`
  leaves it unlocked on a failed removal;
- crash leftovers matched by exact name only:
  - atomic-write temps after 1 h;
  - review-export `.building-*`;
  - export staging;
  - download leftovers under a try of the download / export lock (`manager::leftovers`,
    `export::leftovers`).

### What the sweeper never deletes

- Never labels, datasets, exports, models, runs, a failed run's `work` (the retry checkpoint) or logs.
- The dataset's own size and age caps ([The frame writer](#the-frame-writer)) never delete an image a person put
  into a day folder.

### What Clear and Remove say

- Clear (`storage::sweep::clear`) names in `Report::kept` what it could not delete. The answer is then
  `success: false`, never "nothing to clear".
- Remove of a review export asks the training runs first. While another process owns the training folder
  (`task::queue_owned`), only its `runs.json` says which exports it uses. When that file cannot be read in
  full, a record of a later version included, the export stays (409, `runs_to_check` in `server/storage.rs`).
  The service's queue is the owner only while its lock file is the one at the path
  (`TrainingService::owns_folder`): it may lie under the mount of a drive that was connected since.
  Nor is it the owner after it let its own lock go and another process held the one at the path.
  In a folder nobody owns a damaged `runs.json` blocks nothing; one that cannot be read now still does.

### What the Storage card counts

One file can have names in several rows, because exports hard-link the dataset's images and training runs the
exports'. `storage/usage/count.rs` (`Disk`) has the one rule for the "your data" rows:

- The total (`data_bytes`, and `rebuilt_bytes` of it) counts each byte once over all rows. It is not the sum of
  the rows: an image only two exports still have is in the total and in neither row.
- A folder things live in (dataset, folder under review, models, tools, runtimes) shows all it holds. A folder
  made from the dataset (exports, runs, work folders) shows what deleting it frees, since Remove names that
  size, and its note says what it shares.
- What is safe to clear is in no data row (`Disk::without`), wherever it lies.
- A row inside another row's folder is noted "included in ..." (`note_nested`).
- A dataset, review, training or models folder with a `collect::config::folder_problem` is not measured: its
  `bytes` is null and its size "unknown", because 0 B would say that what it holds is gone. A training or
  models folder that may still be made is 0 B: the training folder by `training::folder_problem`, the models
  folder anywhere in the data folder.
- `training::retry::disk_use` stays "what deleting frees" for the sweep, Clear and Remove. The runs' rows show
  the same number, kept for a while ([Trained models tab](#trained-models-tab)).

### Saved-image retention

- Saved-image retention touches only `retention::saved_images` (`<stem>_od.jpg` + its `<stem>.jpg`).
- The save thread keeps a running byte count and a `MIN_FREE_MB` floor.

### Training folder access

- A training folder others can write is refused (`private_dir::open_to_others`).

### GPU memory for jobs

- Jobs warn, never refuse, on short free memory, except a labeler that cannot fit the card at all
  (`autolabel::memory::too_big`).
- Loaded models register as holders (`vram::hold`).

### Host memory trims

- Freed host memory goes back through `backend::memory::trim_soon`: one coalescing `bop-trim` thread,
  called after loads, retires, reaps, jobs, benchmarks, exports and sign-in bursts, never per request.
- The prep pool drops a tensor size with its last model (`LengthHold`) or after 10 min.

### Linux glibc

- `memory::tune_allocator` (arena max 2, 8 MiB mmap threshold) runs first in every binary unless the
  environment sets them, because many threads touching image-sized buffers otherwise leave fragmented
  arenas and resident memory creeps up for days.
- The systemd unit and Docker image set them too.

## Benchmark

The benchmark grades models x devices on image sets and keeps the results in `benchmark.json` next to
the config. A run comes from the CLI (`benchmark`) or the service (the Benchmark pages, or a training
run's `Hooks`); both save through one commit path, so a result is merged, stamped and regraded the same
way whoever ran it. Pure evaluation code (`eval/`, `history/`) turns stored results into the Compare,
Tune and History pages and the threshold suggestions that Tune and the saves of several use. The user view is
[guides/benchmark.md](guides/benchmark.md).

Key files: `src/benchmark/` (`run.rs` one device's run, `service.rs` with `service/run.rs` the service's
runs), `server/benchmark/` (`apply/` the saves), `benchmark/save.rs`, `benchmark/search.rs`,
`benchmark/search/stored.rs`, `benchmark/metrics/`, `benchmark/threshold/`, `benchmark/report/` (`mod.rs` the
results file, `load.rs` reading a store without losing it), `benchmark/history/`, `benchmark/eval/`,
`benchmark/cli/` (`plan.rs` what a run is made of, `run_ctx.rs` its steps, `search.rs` `--threshold-search`,
`apply.rs` the saves and the report of the command line), `assets/bench-core.js`.

### Results and saving

- Results: models x devices into `benchmark.json` next to the config (preds in
  `benchmark-preds.json`).
- The CLI and the service save through one `benchmark/save.rs::save`, under the results lock: load, merge, keep
  what the write takes away, labels snapshot, stamp, regrade, write, history, predictions. The CLI saves a run
  once, the service after each model.
- A save never takes away the only saved result of a model: when History has no entry of the model, the result
  goes into it before `benchmark.json` is replaced (`history::keep_replaced`), also when the run that replaces it
  failed. (A run missing beside others was deleted there, its record failed with a warning, or the process ended
  between `benchmark.json` and the record.) When History cannot take it, the file is copied aside
  (`.bad-<time>`, once per run while that copy holds what is at risk). Without that copy nothing is saved, the
  labels snapshot included.
- Removing a model (`forget.rs`) and a re-score of Your cameras copy the file aside before they save it when it
  holds entries of other models that this version cannot read.
- A cancelled run's save waits 5 s more for another process that holds the results, then ends and says that its
  last model is not saved (`results_io::lock_for_run`).
- Stored runs are picked by `StoredPreds::run_for`.
- On Compare, Tune, Images, History and the Config page "no results yet" means that there is no file. One that
  is there and does not load is a 500 with the reason (`server::benchmark::not_loaded`), so that nobody takes
  an hour of results for lost. The Config page shows the reason in that sentence's place
  (`live::bench_summary`, which keeps an unreadable file's answer for 10 s: `UNREADABLE_KEPT`).
- `GET /v1/benchmark` goes on without a damaged history or predictions file (`unless_damaged`): only the
  History page needs the whole history. `?only=run` answers whatever does not load, because the next run is
  what replaces a damaged file.
- The caches of these answers, keyed by the files' times and lengths, keep the answer of a damaged file, never
  that of a results, history or predictions file that cannot be read now (`report::is_unreadable`): its key
  stays the same once it can be read. A labels snapshot that cannot be read is only a warning
  (`snapshot::overlay`), and "Your cameras" can stay unscored in those caches; the image index is not kept.
- What runs under such a cache's lock looks at no image folder (`goal_order`): a share that is switched off
  would hold up Home, Stats and the benchmark poll.

### Benchmark history (`history/`)

- `benchmark-history.json` holds recent runs per model + one pinned baseline; failed runs are never
  recorded.
- Without the file the history starts from `benchmark.json`. An edit (pin, delete) is refused when that does
  not load: it would save an empty history, and a model's saved result gets into that only when a run
  replaces or drops it.
- Pure `comparable` / `compare` / `trust`, with the noise rules as named constants in
  `history/compare.rs`.
- Accuracy is not judged between runs scored on other labels (`compare::labels_changed`): a better score can be
  the corrected labels alone. The runs still compare: speed is judged, the baseline is chosen as ever, and the
  figures show with the reason.
  - A run records a fingerprint of its labels per dataset (`ModelResult::label_prints`, `label_print.rs`), over
    the images the model was scored on. It holds no order and no `s<N>-` prefix. Labels of a reference model
    have none: they differ a little at every run.
  - A missing fingerprint (a run saved before 0.3.1) says nothing: judged as before.
  - A re-score of Your cameras renews it. When a device keeps figures of other labels, because it has no stored
    predictions, the model gets a fingerprint that equals no run's (`label_print::mixed`).

### Benchmark combos (`combos/`)

- Which model x device combos hold each image set and on which fair frames (left-out frames, missing
  models, trained share via `trained_on.rs`), for Compare.

### Benchmark evaluation (`eval/`)

- Pure: `benchmark.goal`, cross-validation over camera-day groups, Wilson bounds for targets, cluster
  and paired bootstrap (fixed seed), rank groups, speed budget (user view
  [Benchmark, "Goal, cross-validation and ranks"](guides/benchmark.md#goal-cross-validation-and-ranks)).
- `compare.rs` / `tune.rs` build `GET /v1/benchmark/compare` and `/tune`.
- Groups are camera days on every set whose frames name one (`ImageInfo::group_key`: Your cameras, held-out
  and exported sets), else single images; a frame of an unknown camera or date is its own group. Compare,
  Tune and the history build their frames through one place (`eval/frames.rs`), so a pick is never judged on
  near copies of the frames it was picked on.
- No interval, and so no "clearly" anything, with labelled objects on fewer than 2 camera days
  (`assess::MIN_INTERVAL_DAYS`; the labels alone decide it), nor, for ROC AUC and Youden's J, with the frames
  without an object on fewer than 2. A grade without a labelled object is no goal figure.
- History does not judge the goal metric of an entry before 0.3.1 on a set other than Your cameras and the
  built-in ones (`history/compare.rs`, `folded_by_image`): it took each frame as a group, so on a held-out or
  exported set its interval is too narrow, and an entry holds only the ids of its sets.
- Too slow: more than 5% of the burst requests refused (`burst::refused_too_many`, budget or not), else
  over the budget; once burst requests were sent the idle p95 never counts (`Speed::judged_p95_ms`,
  twin `BenchCore.speedOf`).
- The Benchmark's saves of a suggested threshold all take the Tune view's. `tune::to_save` gives it to `all=1` and
  `--apply-threshold`, for the saved goal (the command line's `--goal` options choose another) and each
  model's own default set, and to the report (`export/saves.rs`) and the command line after a run, which print it
  with that set as the value Tune saves there; `--apply-threshold` runs first and saves what that run picks, or
  with `--threshold-search` takes the stored results. `saves::Kept::how` is the one text on this: of results or
  predictions that were not stored it names no way to save, because the stored ones are another run's. The
  sweep's own best (`ThresholdAdvice`) is shown as the curve's only. The Config page is apart: it fills that one
  in when a person chooses another device (`BenchFacts::best_on`), without a look at what the model trained on.
- A pick on images its model trained on, or on Your cameras may have (its record cannot be read, or could not when
  the model ran and is gone since, and the run left nothing out), is left out of the Benchmark's saves of several
  and named: *Save all*, `all=1` with or without `confirm=1`, `--apply-threshold`, and so the report
  (`tune::to_save`); `--threshold-search` shows the reason. The single Save on Tune asks first
  (`TuneView::trained_on`), and only for the suggestion: a value of the slider or in the form is a person's
  choice. The rule is Compare's, on the frames of the pick (`Parts::pick_caution`, `combos::Training`), with two
  differences: Compare does not look at a record that is gone, and it leaves out a model whose record cannot be
  read now also when its run could read it and left those frames out.
  `tune::suggestions` itself does not look at it: *Use as default* saves the threshold of a trained model.
- The page asks for the same views on the set and the goal it shows (`compare?picks=1`: `tune::Pick`). It saves
  those and shows them in its table, never a Compare row's suggestion: that one is picked on the classes every
  compared model has, so another model in the table would change it.
- A save writes a device only for a model whose device a person changed on the page (`newDevice` in
  `bench-tune.js`): one written without that would stop following the global device. *Save all* writes only one
  that its table has a row for, and names the others.
- An "As served" row and a model that is not in the config are never saved (`no_model_of`,
  `src/server/benchmark/eval.rs`).
- The recommended device (`report/recommend.rs`) passes over one that refused too many burst requests while
  an as accurate one did not; when all did, the lowest refused share wins. The measured `auto` order
  (`speed_order`) follows the same rule (`burst::refused_too_many`): among as accurate devices those that
  kept up come first, then those that refused, each group by speed. None is dropped (it stays a fallback), and
  when all refused the order is by speed.
- `--apply`, `--apply-threshold` and `--report` go through `Found::apply_and_report`
  (`benchmark/cli/apply.rs`), for the results of a sweep and for the stored ones `--threshold-search` reads
  without a run. Each model that was not changed is named with its reason; "already" needs every model to have
  the value.
- With `--json` a finished run, or a search of stored predictions, prints one document on stdout, at its end;
  everything else goes to stderr. A step that fails after the measuring (saving, `--apply`, `--report`, the
  search) does not take it away: the error is in its `errors` and on stderr, and the exit code is 1. A run
  that is refused before it measures, or cancelled, prints none.
- `--apply` and `POST /v1/benchmark/apply` with `all=1` (409) leave the devices of stored results of other
  hardware (`HardwareSummary::difference`) as they are: a device named there can be another one here.
  Suggested thresholds of such results are saved, and the answer says so (`picked_elsewhere`; for Tune's
  saves the `picksNote` of `compare?picks=1`). An explicit `model` + `device` is a person's choice.
- A folder in the data folder that is typed on the command line as a relative path keeps its short set id,
  `dir:pics` (`plan::typed_dir`), so the config's set, a run of the service and earlier results are one set.
  An absolute path stays the id of its set.
- The note on how the figures were counted (cross-validated or not) is `compare::counted_note`, for the page
  and the terminal.

### Threshold picks

- Exact on the 0.01 grid (`threshold.rs`).
- "As served" results (`<model>+served`, `served.rs`, `variant.rs`) carry per-box threshold windows, so
  filters and verifiers stay exact ([guides/benchmark.md, "As served"](guides/benchmark.md#as-served)).
- `cameras/` is the "Your cameras" set: reviewed frames, read-only, a `benchmark-gt.json` snapshot,
  rescore ([guides/benchmark.md, "Your cameras"](guides/benchmark.md#your-cameras)).

### Threshold profiles

- `POST /v1/benchmark/apply-profiles` / `--apply-threshold` save `device_thresholds`.
- Re-ranking saved results: `benchmark/rescore.rs`. Not while the predictions do not load: a pick from the
  0.05 grid would replace the exact one for good (`run::rescore_saved`).
- The answer to a saved device says what the save did (`save::Saved`): the reloads, a download that started, a
  model that was not reloaded. All three apply routes name the config file that a save replaced.
- The Goal dialog saves the goal and the accuracy weight in one `POST /v1/benchmark/goal`: both or none.

### Benchmark pages

- Pages: `/benchmark/{run,compare,tune,history,images}` (`server/benchmark/pages.rs`,
  `templates/benchmark/`, `assets/bench-*.js`); pure logic is in `bench-core.js`, node-tested in
  `tests/it/js_bench.rs`.
- Compare's headline is `eval::compare::headline` on the page and in the CLI. With ties the page words
  its own from `headline_parts` (`BenchCore.headlineText`); both name the same ties. Without `headline_parts`
  no combo is the best: none meets the goal, or none scores above a model that finds nothing
  (`compare::none_scores`: above 0, for the ROC AUC above 0.5; a Grade counts speed too, so it also needs an
  AP50 above 0). Then nothing on the page calls a row the best. The ranking of the command line and the report
  is by grade, not by the goal: it names no best model where no accuracy score, or not that of its first
  row, is above that, nor of models scored on different images or labels (`report::best_text`), so the two can
  differ.
- Tune grid points carry `missFrames` / `fpFrames` / `emptyAlerts` from the tallies behind tp/fp/fn,
  so the counts line and the strips agree.
- Run and Tune have sticky bars (`pickMissing`, `saveLine`).
- History shows a goal metric of another goal with that goal's name and compares it with nothing
  (`GoalSnap::same_goal`; `otherGoal` in the answer). A Grade with another accuracy weight is another goal;
  an entry before 0.3.1 has no weight and counts as the same.
- A run on other labels than the newest (`otherLabels` in the answer) is hollow on the trend of the goal metric
  only; its speed compares, and the saved threshold is a setting of the run.
- History opens on `?model=`, then `defaultModel`, then the newest run (`BenchCore.historyModel`).
- History's A/B opens on `pairs` (`history::default_pair`): the newest run against the pinned baseline
  when they compare, else the newest comparable pair.

### GPU sweeps

- A benchmark runs each model's own device by default.
- A sweep over two or more GPU devices needs `--confirm-gpus` / `confirm_gpus=1`, because a sweep has
  hung a machine; the Benchmark page answers 409 without it. A training run's own end-of-run benchmark over
  the devices ticked for it only logs `SEVERAL_GPUS_WARNING` (`benchmark/sweep.rs`).
- The Benchmark page refuses to start while a queue job runs (`server/benchmark/run.rs`), because the two
  would compete for the same CPU and GPU.
- A device that hangs is refused with the `Hung` error before anything compiles on it (`Reapers::check`); a
  run that has a next candidate goes on there. This covers what detects through `Bench` in the service:
  benchmarks, *Label with a model* and the dataset check's detection, not the Python jobs. A command such as
  `benchmark` is its own process and does not know the service's hangs ([Hung devices](#hung-devices)).
- `benchmark-breadcrumb.json` names the last device after a hang. In the service it is empty between two
  models, so a stop while the results are saved names no device, unless the model left one busy: a burst
  test's worker that hangs or still compiles, or a call that has not returned. Then it names that one, which
  need not be the last (`busy_device` in `benchmark/service/run.rs`).

## Web UI

The web UI is server-rendered HTML: askama templates in `templates/` filled by the page handlers in
`src/server/`, plus plain scripts and one stylesheet in `assets/`, served under `/static/` (no build step, no
inline scripts: the CSP allows `script-src 'self'` only, so pages pass server values through `data-*`
attributes). Every signed-in page shares one shell (side rail, top bar, phone drawer) and loads `live.js`
(polls, sign-in, tips) and `dom.js` (requests, status lines, formats) before its own script. Logic a test must
pin lives in pure modules that node runs from `tests/it/js_*.rs`; rules with a Rust twin are parity-tested
there. What each page shows and does: [Web UI](guides/web-ui.md#the-pages); the Review tab's layout and keys:
[Review labels](training/review.md#what-is-around-the-frame).

Key files: `src/server/pages.rs`, `src/server/pages/`, `src/server/page.rs`, `src/server/home.rs`,
`templates/base.html`, `templates/ui_macros.html`, `assets/style.css`, `assets/theme.js`, `assets/shell.js`,
`assets/live.js`, `assets/dom.js`, `assets/glossary.js`, `assets/sort.js`, `assets/review.js`,
`assets/review-keys.js`, `eslint.config.js`.

### Web UI assets

The assets are `assets/` (scripts, `assets/style.css`, icons) and `templates/` (askama).

- A debug build reads `assets/` from the source tree on every request (`embedded!` in
  `server/pages/static_files.rs` is empty there; `static_body` reads the file), so an edited asset shows on the
  next reload without a rebuild (templates are compiled by askama and still need one). A debug binary moved off
  its tree answers 500 on `/static/*`.
- A release build embeds them (`embedded!` is `include_str!`).
- Every `/static/` URL a page names carries `?v=` from `pages::asset_tag()`: in a release, a hash of the
  embedded assets; in a debug build, the start time.

### Style tokens and theme

`assets/style.css` is on tokens:

- six type sizes `--fs-xs..--fs-2xl`;
- spacing `--sp-1..6`;
- radii `--r-sm/md/lg/pill`;
- tones `--{ok,warn,err,info,neutral,likely}-{bg,fg}`, plus `--drawn-fg` and `--refine-fg`;
- no raw colours outside the token blocks.

**Review box colours.** The Review canvas's box colours are the `--rv-*` tokens. They equal review.js `COLORS`
(the test `the_review_box_tokens_are_the_canvas_colours` checks) and are the same in both themes.

**Dark theme.** There is one dark block, `:root[data-theme="dark"]`.

- `assets/theme.js` sets it before the first paint, because it loads blocking in `<head>`.
- The choice (Auto, Light or Dark) is kept in localStorage `prism.theme`, which logout's
  `Clear-Site-Data: "cache"` keeps.
- Node test: `js_theme.rs`.

**Chips.** There is one chip: `.chip` plus a tone (`ok warn bad info likely drawn refine`; no tone or `same`
is neutral). A tone is painted from `--chip-bg/fg/bd` (the custom properties `--chip-bg`, `--chip-fg`,
`--chip-bd`), also on `button.term.chip`.

### Page shell

**Page.** `server/page.rs` `Page` is every template struct's `page` field: the rail item the page is.

- `Page::SIGNED_OUT` is for sign-in, setup and refusals; those pages get no rail.
- `Page::UNLISTED` is for the browsers' 404 (`templates/not_found.html`). It shows the rail only for a valid
  session, never for an API token that was tried.
- `Page::new` asserts (`debug_assert!`) that its key is in `page::RAIL`, the one side rail.
- `page::assert_rail` checks that every page has exactly one `aria-current` and one visible h1.

**base.html.** `templates/base.html` holds:

- the rail, with the theme switch and Sign out at its foot;
- a top bar (`#live-status`, `#pending-restart`);
- under it `#file-notice` (`role="status"`), while the config file on disk cannot be used or has names that
  are no setting, and for a while after a save replaced a file with edits not in use. It is in the page's
  flow, never sticky, and shell.js touches it only when its words change, so a poll does not announce it
  again;
- a `<dialog>` drawer under the NARROW query. style.css and shell.js share that query string; the test
  `the_drawer_and_the_rail_switch_at_one_query` checks they are equal.

Review gets a narrow icon rail with visible labels, through `body[data-page="review"]`.

**shell.js.** `assets/shell.js` (`PrismShell`, node-tested in `js_shell.rs`) runs:

- the rail badges, from `GET /v1/train/summary?rail=1`. Off the Train tabs this is its own poll every 60 s,
  sooner while a count is not yet made. On a Train tab train-area.js's summary poll calls `PrismShell.show`
  instead. There are never two polls.
- the drawer;
- `details.row-menu` (closing on a click outside, on Esc and when another opens);
- `#file-notice`, from `fileNotice` of `GET /v1/config` (`PrismLive.onConfig`).

### Shared components

- `.action-bar`: a bar sticky at the bottom of the screen; fixed on Review on a short screen. Used by the
  Config Save rows, the Review phone dock and the Train tabs' long forms. On those forms its `.action-summary`
  line says what the main button will do, or what it still needs. live.js lifts the banner above sticky or
  fixed bars.
- `details.row-menu`: destructive row actions, each opening its form's confirm. With `.in-place` inside a
  `.scroll` table, its items open in the row's flow, at their text's width, inside the scroller.
- `details.more-line`: one line, the rest behind More / Less.
- `.working`: a spinner before a line naming what runs.
- `.field-label`: a label with its `?` beside it; the term button stays outside the `<label>`.
- `.scroll` is `position: relative`, the containing block of a header's absolute `.sr-only` text, so nothing
  in a scroller widens the page (`scrollers_hold_what_is_inside_them`).

### Words on every page

The words are the glossary's ([Glossary](reference/glossary.md)); these are the ones the code keeps fixed:

- *threshold* is the score cut. The config keys `confidence_threshold` / `device_thresholds` and the API's
  `min_confidence` keep their names.
- *confidence* is only a detection's own score.
- Runtimes are *in use* or *next start*.
- Actions that destroy files: *Remove and delete files…* (Config Models), *Delete files…* (Resources),
  *Delete run…* (History). *Remove from list* keeps the files.
- A refine job is a *Refine check* (`TaskKind::noun`); the feature is the *Dataset check*.
- Sizes are SI (`text::bytes`, the twin of `PrismFmt.bytes`, parity-tested in `tests/it/js_dom.rs`), except
  the Collect cap, which is in GiB.
- A device is written as its spec (`DeviceInfo::shown_spec`) with the adapter's name under it (`/v1/stats`
  `deviceSpec` / `deviceDetail`).
- When a setting applies is said only by `ui::applies("now"|"restart"|"process")` (the askama macro in
  `templates/ui_macros.html`), beside the setting's name in the `.field-label`.

### Home page

Home is `server/home.rs`, with pure `view` / `why_failed`.

- The Ready line follows the default model (the one `/v1/vision/detection` uses), never `/v1/status`'
  readiness, because the default model alone answers that route.
- `server::status::kind_of` is the one per-model state rule for `/v1/status`, Stats and Home.
- A failed model's fix comes from provision state (`Provision::blocks` the manager has not installed since,
  `Provision::block_installed`), never from its message text.
- Dataset counts come from the shell's one summary poll (`PrismShell.onSummary`), with the Train area's
  definitions.
- Home names who may call the detection API (`home::clients_line`, from `detection_clients`).

### Config page

**Tabs.** Config has four tabs: Models / Resources / Server / Accounts. Accounts holds the accounts and the
API token; `#accounts` and `#admin-token` open it.

**Answers.** Every answer with the page is made for the one who asks: `config_page::config_template` takes a
`PageCtx` (who is signed in, the client's address, the headers), so none can leave out the API token card or
the "you" mark. A refused form gets the page with the status its JSON answer has (`page_answer`), the Server
form as typed (`ConfigView::overlay`) and the username of *Add an account* as typed
(`AccountsPanel::typed_name`). A password is never written back into a page.

**Models tab.**

- Enabled entries are listed first; disabled ones are hidden behind "Show N disabled". They stay in the form,
  so Save posts them.
- Row ids are `mrow-<key>`: the link target from Home, Compare and Tune.
- The table shows while its box is at least 80rem wide (container query `mc`); below that, cards.

**Container queries elsewhere.** Home's Models table and Stats switch the same way: `.cq-cards` at 46rem,
`.cq-wide` at 62rem.

**Buttons.** Buttons name what they save ("Save models", "Save server settings").

**Storage card.** It marks what is rebuilt when needed: `/v1/storage` items carry `rebuilt`, the report
`rebuilt_bytes`, which `data_bytes` includes. What each size counts:
[What the Storage card counts](#what-the-storage-card-counts). The user's view:
[Disk use: the Storage card](guides/web-ui.md#disk-use-the-storage-card).

### Page glossary

- `assets/glossary.js` (`PrismGlossary`, one sentence per term, node-tested in `js_glossary.rs`) is the one
  source for `button.term[data-term]`, shown through PrismTip and `PrismBench.term`. The generated
  [Glossary](reference/glossary.md) page holds the same sentences.
- Templates use `{% import "ui_macros.html" as ui %}` and `{% call ui::term("key", "word") %}{% endcall %}`,
  which draws `term term-q` with `aria-label` "What is <word>?". Never inside a `<label>`.
- The macro draws only the `?`, so the text must say the word right before it
  (`every_term_button_follows_its_word`).
- review.js's self-explaining chips are `termChip(tone, text, 'key', at)`:
  - the key is a literal, which `js_glossary.rs` parses;
  - `data-tip-id` keeps a pinned tip across re-renders, and `PrismTip.refresh()` runs after `renderDecision`;
  - they appear only in the selected entry and the card. Box-list rows keep plain chips, because a term chip
    there would take the row's tap.

### Polls, sign-in and tips (`assets/live.js`)

`assets/live.js` holds:

- `PrismPoll` (`tests/it/js_poll.rs`): polls are chained, never two in flight, and run nothing while the page
  is hidden.
  - `PrismPoll.latest` aborts a superseded request.
  - Polls send `X-Prism-Poll: 1`, so they leave the idle clock alone; reloads a poll makes go through
    `PrismPoll.navigate`.
- The in-page sign-in dialog on a 401, which replays the waiting requests once. Native POST forms check the
  session first unless they carry `data-no-auth-check`.
- `PrismDraft`: sessionStorage drafts, restored only at the same revision.
- `PrismViewport` and `PrismPointer`.
- `PrismTip`: information that is only in a `title` needs a tap-to-pin `button.term`, because touch has no
  hover.

**Incremental polls.** Two poll answers are built to be cheap: `server/train/runs/poll.rs` (merged by
`TrainMetrics.poll`, node parity test) and `server/benchmark/poll.rs`.

### Requests, status lines and formats (`assets/dom.js`)

`assets/dom.js` loads right after live.js and is the one copy pages use (`tests/it/js_dom.rs`).

**PrismFetch.** `PrismFetch.send(url, opts)` is the one request.

- It resolves `{status, ok, statusText, body}` whatever the status. `body` is null when the answer is not
  JSON, so a proxy's 502 keeps its status.
- It rejects only without an answer (network failure, abort).
- It sends `Accept: application/json` unless the headers (any HeadersInit) name one.
- Built on it: `json` / `postJson` (they reject, with `status` / `body` / `conflict`), bench-core's
  `PB.post` / `getJSON`, `data-ajax` forms and the Config saves.
- It calls `fetch` synchronously, so a request made inside a poll run carries the poll mark. A request made
  after an await in a poll goes through `PrismPoll.fetch` itself.

**PrismDom.** `PrismDom` has `el`, `clear`, `report` and `say(slot, tone, text)`: a status line whose tone
(`''`/`muted`/`ok`/`error`/`alert`) is swapped on the slot's own classes. `bn-msg` lines box ok / error as
`notice` / `bn-error`.

`copy` is the one way the pages copy: the clipboard, else the old copy command, else the text is selected and
the line says which key copies it. `copyButtons` (live.js calls it on every page) turns on each
`button[data-copy="<id>"]`, which the macro `ui::command` writes beside a shown command, `hidden` until then.

**PrismFmt.** `PrismFmt` has `bytes` (SI), `gib` (for MiB figures), `duration`, `num`, `plural` and `cap`.
bench-core.js and train-metrics.js look it up when a format runs, because src tests load them without dom.js.
sort.js stays standalone, because it is inlined into exported reports.

**Node harness.** Node tests run through `tests/it/js_harness.rs` (`run_node_ok` wants a final `ok` line).
They load dom.js (and stub `PrismSort`) before a page script, as base.html does.

### ESLint

ESLint (`eslint.config.js`, pinned in `package-lock.json`) runs `no-undef`, `no-unused-vars` and
`no-redeclare` over `assets/`. Page globals are declared once in `eslint.config.js`. Fix a hit in the code,
never by a disable comment.

### Table sorting (`PrismSort`)

`PrismSort` (`assets/sort.js`, node-tested in `tests/it/js_sort.rs`) is the one table sorter.

- A table opts in with `data-sort="<key>"` or `PrismSort.attach`; re-renders call `PrismSort.apply`.
- Ranked default orders come from Rust as `data-best`, never from a JS ranking twin.

The user's view: [Sorting tables](guides/web-ui.md#sorting-tables).

### Pure modules and node tests

Pure modules are node-tested from `tests/it/`:

- `review-rules.js` (`js_rules.rs`);
- `review-touch.js` (`js_review_touch.rs`);
- charts (`js_charts.rs`), viewport (`js_viewport.rs`), poll (`js_poll.rs`);
- pickers (`js_pickers.rs`).

### Review page scripts

**review.js core.** review.js keeps the canvas and editing core: zoom, quarters, drawing, input, edits, the
side panel and decision card, suggestions, the View menu, load/save and the class pickers.

**Parts.** The parts review.js initialises load before it. Each is `globalThis.Review<Part> = { init }` and
reads live page state through getters (`current()`):

- `review-{bulk,pace,keys,draft}.js` (`review-bulk.js`, `review-pace.js`, `review-keys.js`,
  `review-draft.js`), tested by `tests/it/js_review_{bulk,pace,keys,draft}.rs`;
- `review-filters.js`: the filter form, query and URL (`js_review_filters.rs`);
- `review-view.js`: the view-only image setting;
- `review-spots.js`: the repeats history and spots caches (`js_review_spots.rs`). `REPEAT_*` and
  `ACCEPT_SPOT_IOU` are pinned by `repeats/tests.rs`. The spot actions that edit boxes stay in review.js;
- `review-panel-width.js`;
- `review-rescan.js`;
- `review-lock.js`: the lock of a save (`js_review_lock.rs`;
  [The lock of a save](#the-lock-of-a-save)).

A part moves out of review.js only with a clean seam: few inputs and no state review.js also writes.

### Review keys

`review-keys.js` holds the one `KEYS` table (the home-row map) and the pure `resolve(ev, state)`. The user's
view: [Keyboard](training/review.md#keyboard).

- `resolve` answers an action id, `'held'` for a repeat of a once-per-press action, or null (the browser's
  key).
- Letters match `ev.key`; digits match `ev.code` (a Numpad code only with a digit key); AltGr never acts.
- Every writing action acts once per press.
- Every key label on the page comes from the table (`label`, `hint`, `fill` with `{action}` placeholders), and
  every card / save sentence goes through `K.fill`.
- `js_review_keys.rs` checks the placeholders, the card actions and `review.html`'s `<kbd>`s.
- Buttons show their key in `kbd.rv-key`, hidden under `hover: none`.

### Review layout

The user's view: [What is around the frame](training/review.md#what-is-around-the-frame).

**Fit.** The work area fits the window, so a frame never scrolls the page on load.

- `sizeStage` measures what is around the frame: the bars, `cardPeek` and an `aboveSizes` ResizeObserver.
- The Review strip's place is reserved before it fills.

**Two columns.** The frame takes `--rv-fit`. With no width kept, the panel takes its automatic width
`--rv-side-auto`: at least `sideNeed` (its buttons and question line at their natural width), at most
400 px unless that needs more.

**One column** (<= 900 px, `oneColumn`):

- The frame comes first, in `--rv-stage-h` (the tallest frame ratio seen, `stage-ar`).
- The work area sits under the top bar while the frame keeps `MIN_STAGE` of the window. Else the page is
  scrolled to the HUD with every row, while the frame keeps `MIN_ROWS`; else to the frame and view buttons
  only.
- The six answers sit in `.rv-decide-bar`, and the card then shows score, tier and evidence in `.rv-q-meta`.
- The overview is behind `o`.
- On a short screen the bars are fixed.

**Refits.** Refits after a frame lands keep the mode and never run mid-drag. On a phone, Details' parts never
count.

**Messages.**

- A sentence the card's note shows is not repeated on the message line (`sayNote`).
- A message whose line is out of sight opens above the bars (`rv-msg-float`); a green save note never does.
- The legend (`.rv-legend`, `lg-*`) wraps.

### Phones

The rules live in `assets/style.css`, section *Phones and tablets*.

- Every `vh` height is followed by `dvh`/`svh` (`heights_follow_the_visible_screen_and_text_keeps_its_size`).
- Every `:hover` rule sits in `@media (hover: hover)` (`hover_styles_apply_only_where_a_pointer_hovers`),
  because iOS keeps `:hover` after a tap. Both checks are tests in `server/pages/tests/style.rs`.
- `viewport-fit=cover`; never `maximum-scale` / `user-scalable`.
- Side paddings are `max(<pad>, env(safe-area-inset-*))`.
- Wide tables become cards under 700 px with `table.rcards` + `data-label`.
- Coarse pointers get 44 px hit boxes on `?` terms, `button.term.chip`, sortable headers and the brand.
- Selects clip their text on touch widths, because WebKit otherwise widens the page.

**Template pitfalls.**

- The Browse dialog is `templates/file_browser.html`, not `browse_dialog.html`: askama would include
  `train/browse_dialog.html` into itself.
- Page tests assert `<td>name</td>`, `<td class="state">` and the Stats table's class string, so add classes
  there with care.
- Icons come from `scripts/gen_icons.py` (`--check` in a test, `the_committed_icons_are_what_gen_icons_draws`,
  and in CI).

### Browse

- `/v1/fs/pick` (`server/pick.rs`) opens a native dialog on the server's screen. It is for loopback only and
  answers 409 without a desktop.
- The page then falls back to `/v1/fs/browse` (`server/browse.rs`), which lists inside its roots only: the
  data root, models, downloads, home and mounted drives, never a symlinked mount.
- A natively picked path passes `browse::allowed_path` for 1 h.

## Packaging and services

Blue Onyx Prism ships as a background service with four ways in: on Windows the MSI or a release archive plus
`scripts/install_service.ps1`; on Linux a deb / rpm package or an archive plus the systemd scripts; on macOS a
pkg or an archive plus the launchd scripts; and a Docker image. Every installer runs as administrator or root,
and the Windows data folder (`C:\ProgramData\BlueOnyxPrism` by default) holds the config, `auth` (the HTTPS
key and the accounts) and the OpenVINO / ONNX Runtime DLLs the service loads, so whoever can write that folder
controls the service. One rule guards it, `scripts/data_folder.ps1`, which the MSI runs as SYSTEM and
`install_service.ps1` dot-sources: a folder is used only when nobody but Administrators, SYSTEM and the
service's own account could ever have written it, and nothing that fails is repaired or moved. The user's view
is [Installing and running](guides/install.md) and, for an upgrade over 0.2.0 or earlier,
[the README's upgrade steps](../README.md#upgrading-from-020-or-earlier).

Key files: `src/bin/blue_onyx_prism_service.rs`, `packaging/windows/main.wxs`, `scripts/data_folder.ps1`,
`scripts/install_service.ps1`, `scripts/service_layout.ps1`, `scripts/uninstall_service.ps1`,
`packaging/windows/smoke-test.ps1`, `packaging/windows/bounded.ps1`, `scripts/systemd_common.sh`,
`scripts/launchd_common.sh`, `scripts/install_common.sh`, `deploy/`, `src/service_ctl/`, `src/tray/`,
`src/private_dir/acl.rs`, `src/backend/acl.rs`.

The MSI's own steps on an install and on an uninstall, in the order Windows Installer runs them (each arrow
means "runs before"; standard actions in between are left out):

```mermaid
flowchart TD
    accTitle: Order of the MSI's service and data-folder steps
    accDescr: On an install, repair or upgrade the MSI refuses another program folder, removes an older version inside its transaction, stops the service and waits for its processes, installs the files, runs data_folder.ps1 on the data folder, registers the service and sets its account, privileges and failure actions, then starts it. On an uninstall it stops the service, waits for its processes, deletes the data folder only with REMOVEDATA=1, removes the files, then the program folder.
    subgraph install["Install, repair, upgrade (NOT REMOVE=ALL)"]
        I1["RefuseInstallFolder (before InstallValidate)"] --> I2["RemoveExistingProducts: the older version, inside this transaction"]
        I2 --> I3["StopServices, Wait=yes"]
        I3 --> I4["BopWaitServiceExit, Return=check"]
        I4 --> I5["InstallFiles"]
        I5 --> I6["BopDataFolder: data_folder.ps1 -BopMode Install, Return=check"]
        I6 --> I7["InstallServices"]
        I7 --> I8["SetServiceFailureActions, SetServiceFailureFlag, SetServicePrivileges, SetServiceSidType, SetServicePreshutdownTimeout"]
        I8 --> I9["StartServices, Wait=no"]
    end
    subgraph remove["Uninstall (REMOVE=ALL)"]
        R1["StopServices, Wait=yes"] --> R2["BopWaitServiceExitOnRemove, Return=ignore"]
        R2 --> R3["BopDataFolderRemove: only REMOVEDATA=1, no KEEPDATA, not an upgrade's removal"]
        R3 --> R4["RemoveFiles"]
        R4 --> R5["RemoveProgramFolder: the default folder only, not an upgrade's removal"]
    end
```

### Services and binaries

- **Windows service host.** `src/bin/blue_onyx_prism_service.rs` reports Running on `Event::Bound` only (its
  HTTP listener is bound) and gives up after `runner::BIND_GIVE_UP` (60 s) with a service-specific exit code,
  so the service manager's recovery actions apply. `port_holder` names what holds a port, in every binary's
  bind error and the HTTPS listener's retries.
- **Unix services and Docker.** The systemd unit, the launchd plists and the Docker files are in `deploy/`.
- **Install scripts** are in `scripts/`; their steps in the data root are in
  [deb, rpm, pkg and Docker](#deb-rpm-pkg-and-docker).
- **Native installers** are in `packaging/`: the WiX MSI, cargo-deb / cargo-generate-rpm metadata in
  Cargo.toml, and a pkgbuild pkg. `packaging/build-installers.sh` builds them and `smoke-test-installers.sh`
  smoke-tests them, in `release.yml` and `packaging.yml`. All of them are unsigned.
  `packaging/upgrade-test.sh` (`packaging.yml` only) upgrades the published packages of the latest release and
  of 0.2.0 to them: the MSI, the deb and the pkg as a running service, the rpm in a Fedora container without
  systemd (`rpm-upgrade-test.sh`: files, data, what the scriptlets ask of systemd). The Unix tests share
  `packaging/unix-test-lib.sh`.
- **The MSI's service.** The MSI registers `BlueOnyxPrismService` with
  `--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json` and:
  - keeps only `SeChangeNotifyPrivilege` (`SetServicePrivileges`; the service manager removes every privilege
    not listed from the process);
  - scopes the firewall rules to the local subnet and to the service's program
    (`blue-onyx-prism-service.exe` in the program folder), so they open the ports for nothing else;
  - remembers `PORT` and `HTTPS_PORT` in `HKLM\SOFTWARE\BlueOnyxPrism`: the command line wins, then the
    remembered ports, then 32168 / 32169, and on an installed product (repair, uninstall) the remembered ones
    win, so its rules are found again;
  - runs every helper program through `WixQuietExec`, without a console window;
  - sets `sc failureflag 1`, so the failure actions also apply to an error exit (a start that gave up on a
    busy port);
  - runs the service as its virtual account `NT SERVICE\BlueOnyxPrismService` with `sc sidtype unrestricted`
    (custom action `SetServiceSidType`). `$BopSvc` in `data_folder.ps1` equals `acl::SERVICE_SID`
    (`src/private_dir/acl.rs`); a test compares them.
- **Upgrading the service account.** Up to 0.2.x the MSI ran the service as LocalService, and an upgrade
  switches it to the virtual account. Smoke round 8 upgrades from a LocalService build made by `msi-edit.ps1`.
  Before a release the user checks on the production box that the iGPU is still used under the virtual
  account.
- **Config outside the exe dir.** A service config outside the exe dir seeds `download_dir` / `cache_dir` /
  `log_path` beside it (`cli::service_default_config`).

### The MSI's data folder (`data_folder.ps1`)

**Who makes the folder.**

- The MSI makes and checks `C:\ProgramData\BlueOnyxPrism` only through `scripts/data_folder.ps1`, run by the
  custom action `BopDataFolder`: deferred, as SYSTEM, after InstallFiles (the script must be there).
- It fails closed and never repairs a folder it did not make: a wrong owner, a link, or an open ACL stops
  setup, which rolls back (an upgrade puts the old version back).
- As the MSI's step it pins `PSModulePath` first, because PowerShell loads a cmdlet's module from the first
  folder of that path, and a folder other accounts can write there could plant one.
- `-BopRoot "[DATADIR]\"` and `-BopProgramFolder` must equal the folders Windows knows, and the script must
  run from `<program folder>\scripts` (`Get-BopMsiFolderProblem`), because a `DATADIR=` on the msiexec command
  line would otherwise have setup check one folder while the service uses another.
- It sets the protected DACL itself, through .NET (`New-BopProtectedFolder`, `Set-BopDacl`): not `icacls` (its
  `/grant:r` keeps an entry of the same account with other inheritance flags) and not `util:PermissionEx`
  (which merges into what it finds).

**Install folder and older versions.**

- The MSI installs only to `C:\Program Files\Blue Onyx Prism` (`RefuseInstallFolder`), because its custom
  actions run files from there as SYSTEM.
- Over a version without the rule (<= 0.2.0 and no `HKLM\SOFTWARE\BlueOnyxPrism` `DataFolderRule` marker),
  launch conditions stop setup before any change when a folder or file sits at the data folder's place, or
  when the old service exe is outside that program folder. The user's steps are
  [Upgrading from 0.2.0 or earlier](../README.md#upgrading-from-020-or-earlier).

**A second build of one version.**

- Each WiX build has its own ProductCode, and Windows Installer compares only the first three fields of the
  version. `MajorUpgrade` therefore sets `AllowSameVersionUpgrades="yes"`: without it, a rebuilt MSI of the
  installed version (a draft build, then the release) was installed beside it, as two products that own the
  same files and service.
- Smoke round 9 installs two builds of one version, one over the other, and checks that one product, the
  second build's program files and the data are left. `packaging.yml` runs it; `release.yml` does not, since
  it makes one build.

**The MSI's stop wait.**

- The stop waits (`Wait="yes"`) for the service to report Stopped. Then `BopWaitServiceExit` (install) and
  `BopWaitServiceExitOnRemove` (every `REMOVE=ALL`, before `BopDataFolderRemove` and RemoveFiles,
  `Return="ignore"`) wait for its processes to end, up to 60 s.
- They wait for `blue-onyx-prism-service.exe` processes whose token user is LocalService or the service's SID,
  plus every process of `NT SERVICE\BlueOnyxPrismService` while that name resolves. Never by path: a path can
  be hidden or forged.
- A listed id now held by a process of another start time is not waited for.
- Every CIM call has a 30 s timeout, and the whole line runs at most 90 s in a runspace of its own.
- A process whose owner cannot be read counts as the service's.
- A process list that cannot be made stops an install and is named on an uninstall.
- One process still running after the wait stops an install.
- The installer tests wait for the service's process after every `msiexec /x` and `Stop-Service`, and end a
  hang through a Job object (`packaging/windows/bounded.ps1`: `Invoke-Bounded`, `Enter-BopJob`), never
  `taskkill /T`.

**Deleting the data folder (`REMOVEDATA=1`).**

- `REMOVEDATA=1` deletes through `blue-onyx-prism-service.exe --remove-data-folder <folder>`, run by
  `data_folder.ps1` after its trust check (`Invoke-BopMsiRemove`).
- That delete is std `remove_dir_all`: every entry is opened by handle relative to its parent and a link is
  deleted as the link, never `rd`, because the service's account may swap a subfolder for a link during the
  delete, and a delete by path would follow it as SYSTEM.
- `tests/it/remove_data_folder.rs` races it. Smoke round 5 races it with `junction-racer.ps1 -RacerFlip` and
  requires `rd /s` to be caught; the cargo test only reports it.

**Link re-checks and plain paths.**

- ACL writes in `data_folder.ps1` and `install_service.ps1` re-check the path for links from the data root (in
  `install_service.ps1` also from the install dir) down, right before each write (`Assert-BopNoLink`,
  `Test-BopLink`). The check is by path, not by handle.
- Both scripts take plain drive paths only (`Get-BopPathProblem`: `X:\...`). Refused: `\\?\`, `\\.\`, `\??\`,
  UNC, drive-relative, root-relative `\x`, a space at either end, control characters, and a `:` stream name.

### The data root's grants

- The data root and `auth` are granted to the service's SID, never to LocalService: Modify inherit-only plus
  the folder itself without DELETE, and `OWNER RIGHTS` read-permissions only (`Get-BopModifyAces`).
  `tools\hf` gets read and execute only for the service's SID, with no `OWNER RIGHTS` entry
  (`Get-BopTokenDacl`). OWNER RIGHTS is limited because what the
  service creates is owned by its virtual account (by LocalService under an older MSI), and an owner could
  otherwise rewrite the DACL.
- The service shares no account or logon session with other services.
- **A LocalService root.** A root with LocalService's (S1b) layout passes the trust check and is rewritten
  after `Reset-BopLocalServiceBelow`:
  - below the root, every explicit entry, protected DACL and NULL DACL is reset to inherit, as icacls `/reset`
    does;
  - `auth` / `tools\hf` get exact DACLs next;
  - the walk never enters a reparse point;
  - an entry it cannot reset becomes a `data folder WARNING:` line in the MSI log, which `smoke-test.ps1`
    fails on, and is never retried;
  - a file with a name outside the root (a hard link) is left as it is and named on one `data folder WARNING:`
    line, count plus up to 5, while hard links with every name inside the root are reset.
- **Folders the service makes.** A folder the service makes under the root inherits the root's private DACL.
  `private_dir::private_already` accepts it through an allowlist, `acl::only_trusted` (`src/backend/acl.rs`):
  Administrators, SYSTEM, the service SID, this account unless LocalService / NetworkService, owner-limiting
  OWNER RIGHTS, and inherit-only CREATOR OWNER. Anything else, a NULL DACL or an unreadable DACL is repaired;
  a private one gets a debug log line only.
- **`acl::protect`** (`src/private_dir/acl.rs`) lets the token's groups decide first, grants LocalService only
  when `sc qsidtype` says NONE, and changes nothing when it cannot tell.

### `install_service.ps1` folder rules

- **Folders named by the config.** A `models_dir` / `cache_dir` / `save_image_path` / `log_path` outside the
  install dir and data root (the script applies the same to `collect.dir`, `collect.review_dir` and
  `training.dir`) is never:
  - a drive root;
  - anything in the Windows folder, Program Files, Program Files (x86), ProgramData or `C:\Users`;
  - a path through `AppData` / `Start Menu`;
  - a path with an 8.3 name or a trailing dot or space (`Get-BopNamedFolderProblem`);
  - under a profile root (`Get-BopProfileRoots`: `C:\Users`, `ProfilesDirectory`, every `ProfileImagePath`).
- An existing one that holds files must pass the data root's rule (owner, writers, protected DACL) and already
  have an Allow (OI)(CI) Modify entry for the service (`Test-BopServiceGranted`; read-only, deny or inherited
  ones do not count).
- An empty one is protected; a missing one is made protected.
- One inside the data root follows the data root's rule, with no link from the data root down to it
  (`Assert-BopNoLinkSoFar` at check time, again before `CreateDirectory` and before each grant). One inside
  the install dir is refused: the install dir holds only the program and the service gets no permission there.
- There is no separate `download_dir`: the script refuses a config whose `download_dir` is not the data root.
  The folders the config names that the script makes or protects get the MSI's split grant
  (`Get-BopRootDacl`).
- **The script's stop wait.** The script refuses while the service is not Stopped, and waits up to 60 s for
  its processes before any check, again before the old service is deleted, and once after.
- A file it grants Modify on must be a plain file with one name, because a hard link would carry the grant to
  its other name.

### Archive installs

The user's view of these rules is [What the script checks](guides/install.md#what-the-script-checks) and
[Service account and permissions](guides/install.md#service-account-and-permissions).

- **Archive layout.** `install_service.ps1`, with helpers in `scripts/service_layout.ps1`, runs the service
  with `--config <data root>\blue_onyx_prism_config_service.json`. The data root is
  `%ProgramData%\BlueOnyxPrism` or `-DataRoot`, under the MSI's data-folder rule. Its config must name the
  data root as `download_dir` and name a `cache_dir`.
- **The archive's install dir.** `-InstallDir` / `-DataRoot` are full drive paths by their long names. The
  install dir is never under a profile root, is walked first (`Get-BopProgramTreeProblems`; inherited and
  inherit-only entries count), then gets an exact DACL and no service grant. Its exe runs only after that.
- **Archive service account.** `-Account` LocalService / NetworkService is refused, because those accounts are
  shared.
- **Refusals first.** Every refusal comes before the first change.
- **Earlier layouts.** An earlier layout (`Get-BopOldLayout`: a `blue_onyx_prism_config*.json`, or a non-empty
  `models` / `dataset` / `auth` / `training`, in the install dir or beside the registered service's exe) is
  refused, never moved, because a move made as administrator could be redirected by the old account. The
  refusal and [Upgrading an archive install](guides/install.md#upgrading-an-archive-install) give the manual
  steps:
  1. a run with `-NoStart`;
  2. copy with robocopy `/E /XJD /XJF`, training with `/XD work`, never openvino / onnxruntime / tools / cache
     / auth;
  3. rerun with `-NoStart`;
  4. delete the old folder with `blue-onyx-prism-service.exe --remove-data-folder`;
  5. then a run without `-NoStart`.

  They also say what to do about an old service account other than its virtual account
  (`Get-BopOldAccountNote`).
- **Archive start type.** `-NoStart` leaves the service Disabled; only a run without it sets Automatic and
  starts it.
- **Existing service's ImagePath.** The service's ImagePath is read only as a double-quoted full drive path of
  an `.exe` with no `%` (`Get-BopImagePathExe`); anything else is refused, with `sc.exe delete` as the step.
- **Data root walk.** Each run walks the data root without entering a reparse point (`Get-BopDataRootWalk`,
  `\\?\` paths). A link anywhere but under `tools`, or an entry letting an account in that `acl::only_trusted`
  would not (`Get-BopUntrustedEntry`; conditional entries, NULL or unreadable DACLs too), is refused, never
  rewritten. A data root whose DACL names LocalService is refused likewise.
- **Paths the service reads.** Runtime dirs and file keys outside both roots (`models[].path` / `classes`,
  `tls_*`, `training.datasets`, `benchmark.datasets`) must be in no profile and pass the admin-only rule.
- **Pinned module path.** `install_service.ps1` and `uninstall_service.ps1` pin `PSModulePath`.

### deb, rpm, pkg and Docker

- deb/rpm and pkg share `scripts/systemd_common.sh` / `scripts/launchd_common.sh` with the archive install
  scripts.
- Both source the POSIX `scripts/install_common.sh` (the steps in the data root, `bop_migrate_config`,
  `bop_print_urls`), shipped beside them.
- **Root does no work inside the data root**, because the service's account can put links there. Order of every
  install: stop the service and the pre-rename one, end everything else that runs as the account
  (`bop_stop_service`, `bop_end_processes`), hand over the files of an earlier account (`bop_own_tree`), make
  the top folder, then make folders, copy models and write the config as the account (`bop_as_service`:
  `setsid` and `runuser`, which the packages depend on through util-linux; `sudo -n -u` on macOS). The addresses
  an install prints are read from the config before the service starts.
- `bop_own_tree` is the one exception. It runs only when nothing is left running as the account, nor as the
  system account the files belong to (`bop_owner_runs`: an earlier account's process is never ended, the files are
  left instead). It also ends a process of the account that has made its own PID and user namespaces. It follows no link (`-P`, `chown -h`, each folder changed from inside it), and leaves and names a
  file that also has a name outside the folder. **Every name it hands to a command begins with `./`**: macOS' `find`
  passes `-execdir` the bare name, which `chown` would take as an option.
- **The archive's unit file hides the package's.** `install_systemd.sh` writes
  `/etc/systemd/system/blue-onyx-prism.service`, which systemd prefers to the package's in `/usr/lib`. The deb
  and rpm scripts, on an install and on an upgrade, move it aside when it is what `bop_install_unit` writes for
  its program folder (comments aside: they change between versions), and enable the service again only if it was (`bop_unhide_unit`). Any other file, a link,
  and every one where systemd does not run stay, with a warning. A link to `/dev/null` stays without one: the
  admin masked the unit. Drop-ins stay.
- Removing a package or purging ends what else runs as the account before its data and the account go.
- **macOS `stdout.log`** is in `/var/log/blue-onyx-prism-launchd`, root's own folder, because newsyslog rotates it
  as root; the daemon only writes the file, so the installer makes it. A test compares the paths in the plist,
  the scripts and `service_ctl/macos.rs`.
- **Release archives** are staged by `packaging/release/stage-archive.sh`, the one list of what an archive
  holds. The Linux and macOS ones are packed by `packaging/release/pack-archive.sh` with every entry owned by
  0:0 and writable by root only, and checked. `release.yml` and `packaging.yml` run the same scripts, so they
  do not first run at the tag; only packing the Windows `.zip` does.
- **The archive's service install is tested as the guide tells it.** `packaging/release/archive-smoke-test.sh`
  (Linux, macOS; both workflows) runs the commands of `docs/guides/install.md` as they are there: the first
  `sh` block under [Linux service (systemd)](guides/install.md#linux-service-systemd) or
  [macOS service (launchd)](guides/install.md#macos-service-launchd), which must be the install block and have
  exactly one `V=` line. It installs, updates, uninstalls with the data kept, installs again and purges. On
  Windows, `packaging/windows/zip-smoke-test.ps1` runs the archive's install scripts with the build's
  programs, not the `.zip`.
- The Docker image starts through `deploy/docker-entrypoint.sh`, which checks the volumes are writable.
- `.dockerignore` lists what the image build may read; everything else in the checkout (your config, accounts,
  dataset, logs) stays out of it.
- Uninstall keeps data unless asked
  ([Uninstalling keeps your data](guides/install.md#uninstalling-keeps-your-data)).

### Service control and tray

- `src/service_ctl/` (SCM / `launchctl` / `systemctl`, pure parsers tested everywhere) backs `service ...`
  ([`blue-onyx-prism service`](reference/cli.md#blue-onyx-prism-service)).
- `src/tray/` + `src/bin/blue_onyx_prism_tray.rs` is the tray / menu bar app (Windows and macOS only; its pure
  parts are tested on every OS).
- **The address the tray asks** (`tray::config::Finder`). It starts from the service's config, which a
  signed-in user on macOS may not read (mode 0640), or from 32168. The config is read again only in a round
  without a status answer, and the address it names is taken over only when a status answer comes from it:
  `port` and `bind_address` apply with a new process, so a saved one is not in force yet, and a new
  `generation` in `/v1/status` says nothing about it. A config that cannot be read or parsed changes nothing.
  With `--port` the tray asks that port only; its host follows `bind_address` in the same way.
- **The page the tray opens** (`tray::config::web_ui_url`) is the plain port of the server that answers.
  `server::plain_gate` redirects the browser to the HTTPS port really bound, or says why there is none.
- **A service that stays silent** (`tray::schedule::Schedule::silent_too_long`): running or starting for
  `SILENT_FOR` (60 s) without a status answer, counted anew after an action that was done, not after one that
  was declined or failed. Unless an action runs, the menu then names the address, also when something there
  answers without a status report, and the tooltip names `--port` (the error of a failed action comes first).
- The tray compares the `version` of `/v1/status` with its own and names both in the tooltip when they differ.
  `uptimeSecs` stays out of `tray::probe::HttpStatus`: `Schedule::next_wait` takes any difference for a
  change, so the tray would poll every 3 s for ever.

### Release builds

- **Binary startup.** `panic::install()` runs first in every binary. Then the CLI's body runs on an 8 MiB
  thread named `main` (`main_thread::run`; the service's server thread gets the same stack), because a debug
  build's clap parse alone overflows Windows' 1 MiB main stack.
- **Before and after a command.** `blue-onyx-prism` and `blue-onyx-prism-benchmark` run through `cli::start`
  (`src/cli/entry.rs`): the check of a run as root, the config's time zone, the load guard, then the command,
  then its error. Only the server also logs its error: a command's is on the terminal.
- **Diagnostics bundle.** `blue-onyx-prism diagnostics` saves the zip of the running service
  (`GET /v1/diagnostics`, asked with the API token): only the service has its recent log and knows every token
  to scrub. When that gives none, the command builds one from the files and says why. What cannot be read is
  named in `problems.txt`, never left out in silence. Both (`src/diagnostics.rs`) scrub known tokens, on the
  web page also those of the data root the service started with (`Auth::data_root`), and never include token
  files, frames or labels
  ([Collecting diagnostics](guides/troubleshooting.md#collecting-diagnostics-for-a-bug-report)).
- **VC++ runtime.** The VC++ DLLs ship app-local (`packaging/windows/stage-vcruntime.ps1`).
- **Release gates.** The `ci-green` gate is `packaging/release/ci_green.py`: a push must have started `ci.yml`
  on the commit, and that run must have succeeded (a skipped one tested nothing); the latest run of every
  workflow of the repository on it (except `release.yml`) and every check must have passed. A pull request's
  run, with its checks, does not count either way: it tests the merge with the base, not the commit. It reads
  the runs as well as the checks because a run cancelled while pending, one that failed to start and one whose
  jobs GitHub has not created yet have no checks. The glibc floor is in `packaging/linux/glibc-floor`;
  `THIRD_PARTY_LICENSES.md` comes from `python3 -I scripts/gen_third_party.py` (CI runs it with `--check`).
- **Moves lose nothing.** For a branch named `move/...`, `scripts/ci/check_move.py` (job `move-check` of
  `ci.yml` and `packaging.yml`) compares the tests, the served files and the files in every package with those
  of its parent on main, listed in the same job
  ([Move pull requests](DEVELOPMENT.md#move-pull-requests)). `packaging.yml`'s `paths:` filter must name every
  file the archive and the installers are made from: without a run nothing is compared.
- **No build cache in a release.** `.github/workflows/release.yml` restores no build cache (no
  `Swatinem/rust-cache`), so the files it attests and releases are built from the checked-out commit, never
  from stored output.
- The steps are in the [release checklist](RELEASE_CHECKLIST.md).

## Design decisions

Why Blue Onyx Prism is built the way it is, for a person or an agent about to change it. Each entry says what
was chosen (and what was not), the reason, and where the evidence is: a measurement in `docs/research/`, an
audit finding in [`history/PRODUCTION_REVIEW.md`](history/PRODUCTION_REVIEW.md), a test, or the code that
enforces the rule. The entries run by area: runtimes and devices, the API, security, models and serving,
dataset and labels, training and benchmark, data safety, packaging, development.

### OpenVINO is called natively and loaded at run time, with no `build.rs`

**Decision.** OpenVINO's C API through the `openvino` crate with `runtime-linking` (`=0.11.0`), loaded when
the process runs; not ONNX Runtime's OpenVINO execution provider, and no `build.rs`.

**Why.** blue-onyx reaches OpenVINO only through that provider, on Linux, with a `build.rs` that compiles ONNX
Runtime; the crate needs no libclang, so the service ships as one executable plus a library folder on every
OS. A community report (not measured here) found the provider about 2x slower on an HD 630.

**Evidence.** [`history/PLAN.md`](history/PLAN.md#context), "Context"; the `openvino` / `openvino-sys` lines
of `Cargo.toml`.

### ONNX Runtime is a second runtime, and a process loads one flavor of it

**Decision.** ONNX Runtime (`ort`, `load-dynamic`) serves CUDA, TensorRT, DirectML and CoreML. A process loads
one ONNX Runtime library; another flavor needs a restart. No `api-NN` feature, so any 1.17+ library loads.

**Why.** OpenVINO cannot accelerate NVIDIA or AMD GPUs and runs on the CPU only on Apple silicon.

**Evidence.** [`history/PLAN.md`](history/PLAN.md#multi-runtime-backend-and-auto-device-selection);
`load_library` in [`backend/ort.rs`](../src/backend/ort.rs) keeps the first library and warns.

### `auto` ranks devices by hardware, measured speed reorders them, and NPU is never ranked

**Decision.** `auto` ranks discrete GPUs by VRAM, then integrated GPUs, CoreML, the CPU last; `benchmark.json`
results reorder a model's devices by measured speed (one that refused too many burst requests after the
others), the CPU still last. NPU is selectable and never ranked by hardware: only a model's benchmark results
can put it in its order. TensorRT follows CUDA only when its libraries load.

**Why.** NPU support for these models varies; TensorRT's first engine build takes minutes, so it is a fallback
for a CUDA failure.

**Evidence.** [`history/PLAN.md`](history/PLAN.md#auto-ranking-srcbackendselectrs-pure), "Auto ranking"; the
module doc of [`backend/select.rs`](../src/backend/select.rs) and `Selection::apply_measured_order`.

### ONNX Runtime stays at 1.24.4 for DirectML, and CUDA has its own lane that keeps Pascal

**Decision.** cpu, directml and coreml pin `ONNXRUNTIME_VERSION` 1.24.4; cuda pins `ONNXRUNTIME_CUDA_VERSION`
1.32.0 from Microsoft's CUDA 12 feed; `CUDNN_VERSION` (9.10.2.21) stays below 9.11.

**Why.** 1.24.4 is the newest release with a DirectML package. nuget.org and PyPI carry only CUDA 13 GPU
builds, which dropped Pascal; 1.28+ CUDA 12 builds have `sm_61` kernels again; cuDNN 9.11 removed them.

**Evidence.** The constants' doc comments in [`resources/catalog/mod.rs`](../src/resources/catalog/mod.rs);
the test `cudnn_pin_keeps_pascal_while_the_cuda12_lane_has_pascal_kernels`.

### Detection answers stay byte-compatible with CodeProject.AI

**Decision.** `/v1/vision/*` answers use the `api.rs` structs with exactly CodeProject.AI's keys; internal
fields never reach the wire. The Prometheus histograms keep `_ms` in their names instead of `_seconds`.

**Why.** Blue Iris speaks this API, so the field names are the contract; `_ms` keeps existing blue-onyx
dashboards working.

**Evidence.** The test `dropped_kind_is_not_serialized` in [`api.rs`](../src/api.rs); RR-U4 in the [November
2026 release review](history/PRODUCTION_REVIEW.md#november-2026-release-review);
[Metrics](reference/metrics.md).

### A lone Blue Iris may take every slot; slots are fair-shared only under contention

**Decision.** One client (`metrics::peer_group`: every loopback address is one, IPv6 by /64) may take every
in-flight slot up to the server-wide cap. Only while two or more clients contend does
`metrics::fair_share_allows` step in: below `ceil(limit / (contenders + 1))` a client takes any free slot, at
or above it any but the last, which is kept for another client refused within `CONTENTION_WINDOW`. Uploads
still arriving are the one per-address limit: `BODY_READS_PER_PEER` (32, at most three quarters of the cap).

**Why.** Blue Iris is one address sending every camera's frames; a fixed per-address cap on its requests would
refuse frames the detection path could serve, while a cap on reads still arriving stops one slow client from
holding every read slot. Next to 32 addresses holding one slot each, Blue Iris still takes the other 32
of 64.

**Evidence.** RR-S7 (the per-address read limit) in the
[November 2026 release review](history/PRODUCTION_REVIEW.md#november-2026-release-review); the docs of
`fair_share_allows` and `try_begin_peer_read` in [`metrics/admission.rs`](../src/metrics/admission.rs).

### The HTTP runtime has two threads, and file or CPU work runs on the blocking pool

**Decision.** axum runs on a 2-thread tokio runtime; fs-heavy and CPU-heavy handlers go through
`server::blocking`.

**Why.** One slow handler must not stall the detection routes; the first review found benchmark handlers
parsing multi-MB JSON on the async threads.

**Evidence.** `runner::build_runtime`;
[SV-06](history/PRODUCTION_REVIEW.md#sv-06--benchmark-api-handlers-do-blocking-file-io-multi-mb-json-parsing-config-writes-and-cpu-work-on-the-2-thread-async-runtime).

### Plain HTTP is for Blue Iris, HTTPS with sign-in is for people

**Decision.** Plain HTTP on `port` serves only the open routes and refuses any `Authorization` header; every
page and admin action is HTTPS on `https_port` with a session or the API token. HTTP never waits for HTTPS.

**Why.** Blue Iris can neither sign in nor speak TLS, and a token sent over plain HTTP is readable on the
network.

**Evidence.** `server::plain_gate`; the module doc of [`server/listen.rs`](../src/server/listen.rs); [What
answers where](guides/network-and-accounts.md#what-answers-where).

### Only the local network is answered, and default gateways are refused

**Decision.** Loopback, this machine's addresses, link-local and the up adapters' subnets wholly inside
`PRIVATE_RANGES`, plus `allowed_networks`. Every default gateway is refused unless listed exactly (`/32`,
`/128`); forwarding headers only refuse.

**Why.** A public or CGNAT subnet is shared with strangers; a router forwarding a port from the internet makes
those clients arrive from its own address; any client can send a forwarding header.

**Evidence.** `server::network::allowed` and the module doc of
[`server/network.rs`](../src/server/network.rs); `guard::admit`.

### The detection API answers this machine only by default

**Decision.** `detection_clients` defaults to `"this machine"` (loopback and this machine's own addresses);
`lan` (the default only in a container) and address lists are opt-in.

**Why.** Blue Iris cannot sign in, so the API has its own allowlist on top of the network rule, reading no
session or account file. `"this machine"` serves Blue Iris on the same PC whether it calls `127.0.0.1` or the
LAN address.

**Evidence.** The rule is enforced in `server::network::clients::gate`; `DetectionClients::effective` in
[`config/detection_clients.rs`](../src/config/detection_clients.rs).

### Library folders and the network settings are config-file or command-line only

**Decision.** `download_dir`, `onnxruntime_dir`, `openvino_dir`, `allowed_networks`, `detection_clients` and
the TLS paths cannot be changed from a page.

**Why.** Whoever could change a library folder could run code as the service. A page that could widen the
network lists could open the server to the internet or hand detections and the collector to the LAN; moved TLS
paths could serve someone else's certificate.

**Evidence.** The doc comments of `config_form::LIBRARY_PATH_SETTINGS` and `FILE_ONLY_SETTINGS` in
[`config_form.rs`](../src/config_form.rs); RR-S2 in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review).

### Wrong passwords only add waits; an account is never disabled

**Decision.** From 10 failures in a row each attempt waits, doubling to 15 minutes at 20; the account is never
disabled, a deliberate departure from NIST SP 800-63B-4 (disable at 100).

**Why.** Disabling lets anyone who reaches the sign-in page lock the owner out; against blocklist-checked
passwords of 15+ characters a guesser's 96 tries a day find nothing.

**Evidence.** The module doc of [`accounts/lockout.rs`](../src/accounts/lockout.rs);
`lockout::MAX_STORED_FAILURES` (99) keeps earlier builds from disabling.

### A damaged accounts file closes sign-in and never reopens setup

**Decision.** Only a missing `auth/users.json` is setup mode. A file that cannot be read, does not parse,
holds an invalid entry or has a newer format is an error, never moved aside or replaced.

**Why.** A file that does not read is no proof that no account exists, and setup creates a first account
(`accounts/setup.rs`: a damaged accounts file must not reopen setup).

**Evidence.** "Fail closed" in [`accounts/mod.rs`](../src/accounts/mod.rs) (`Store::load`); the test asserting
"an empty list is no setup mode" in `accounts/tests.rs`.

### Downloads are pinned and hashed, and only jobs a person starts run downloaded programs

**Decision.** Every download is pinned by URL, SHA-256 and size (`src/resources/catalog/`); archives are
extracted by whitelist and libraries loaded, never run. Downloaded programs (uv, Python, hash-locked packages,
yt-dlp) run only in a model export or a training-area job a person starts.

**Why.** Some models are published only as PyTorch weights, so exporting them on the user's machine is the
only way to offer them: a deliberate, contained exception.

**Evidence.** The module doc of [`resources/export/mod.rs`](../src/resources/export/mod.rs);
[NR-10](history/PRODUCTION_REVIEW.md#nr-10--readme-says-nothing-downloaded-is-executed).

### A GPU that hangs is left alone until it answers or the service restarts

**Decision.** A model whose GPU stopped answering moves to the next device, the CPU last, and stays there
until the blocked call returns or the service restarts. The GPU is not tried on a schedule meanwhile, and Home
says so.

**Why.** A call into a hung driver cannot be interrupted: each new try leaves another thread and another
session's memory behind, and a driver that never answered the last call will not answer the next one.

**Evidence.** [`backend/hang.rs`](../src/backend/hang.rs) and [Hung devices](#hung-devices); the tests
`a_reload_during_a_stuck_inference_leaves_the_gpu_alone` and
`a_session_left_behind_marks_its_device_until_the_call_returns`.

### HTTP serves while models compile, and a reload keeps the old worker serving

**Decision.** The server answers before any model is loaded (the detection API answers
`Model '<name>' is initializing (...)`, `/v1/status` 503 until a model is usable). A reload or restart loads
the replacement beside the old worker, which serves until the new one is Ready.

**Why.** The first GPU start compiles each model, 20-60 s on an iGPU ([Install](guides/install.md)); the old
worker keeps a healthy reload out of that wait.

**Evidence.** `startup::ModelState`; `Slots::pending` in [`registry/slots.rs`](../src/registry/slots.rs) and
`finish_replacement` in [`registry/reload.rs`](../src/registry/reload.rs); RR-R4 in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review).

### A verifier that cannot check a box keeps it (fail-open)

**Decision.** A candidate the `verify` model could not check (missing, not ready, busy, late, failing) is kept
as unverified. The verify lane never blocks the inference thread: sends are `try_send`, and it waits at most
until the request's deadline.

**Why.** A verifier is a second opinion on a detection the serving model already made: when that opinion is
missing, the detection stands, so an alert is never lost to a verifier that is down or busy. A verifier check
is never verified or forwarded again, so two models that verify each other cannot wait on each other.

**Evidence.** `verify::outcomes` (the fail-open `Unverified` outcome), `complete_unverified` in
`worker/verify.rs`, and the module docs of [`verify.rs`](../src/verify.rs) and
[`worker/verify.rs`](../src/worker/verify.rs); the [measured
trade](research/night-ir-2026-10.md#verifier-cascade-verify-2026-10-apple-m1-openvinocpu-threshold-05).

### The collector drops a near-duplicate only when dHash and the block test agree

**Decision.** `collect.dedup_mode` defaults to `both`: a frame is dropped only when it is within
`dedup_hamming` dHash bits of a kept frame *and* `blockdiff` (`Params::COLLECTOR`) finds no change against
that same frame.

**Why.** On reviewed pairs, dHash alone called 55.5% (560 of 1,009) of the pairs that differ by an object
duplicates; `both` missed none (0 of 1,009).

**Evidence.** [`research/collector-dedup-2026-11.md`](research/collector-dedup-2026-11.md#results);
`DedupMode` in [`collect/config.rs`](../src/collect/config.rs).

### Every label write goes through `labels::update` under the dataset's lock file

**Decision.** One write path for label files, `labels::update`: a read-modify-write under
`<dataset root>/.labels.lock` (fs4) for the service and the CLI alike. A held lock is waited for (30 s, then
1 s per write while it stays held, each write that goes on without it warned); only a lock that cannot work is
left untried, for 60 s.

**Why.** A first version treated a held lock like a broken one, and CI on Windows lost 90 of 300 writes.

**Evidence.** RR-D10 in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review); the test
`two_processes_never_lose_each_others_writes` in [`collect/labels/tests.rs`](../src/collect/labels/tests.rs).

### Label file fields keep their order

**Decision.** The fields of `LabelBox` and `LabelFile` are not reordered, even where it would read better.

**Why.** A label file's `revision` is the first 16 hex digits of the SHA-256 of its bytes (`revision_of`); new
bytes for the same labels would make an open Review tab's next save on that frame be refused as stale.

**Evidence.** RR-U7 ("rejected: moving `LabelBox.reason` last") in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review).

### Overlap suggestions never drop a box on their own

**Decision.** The overlap check writes only `LabelFile.overlap_suggestions` (`overlaps::apply`); a person
accepts or ignores each one.

**Why.** In a blind test of automatic drops, 13 of 99 removed a real object.

**Evidence.**
[`research/autolabel-2026-11.md`](research/autolabel-2026-11.md#overlap-suggestions-blind-test-and-speed); the
frozen fixture `tests/data/overlaps_parity.json` (RR-T4: its generator was never committed).

### SAM 3 boxes are never triaged `accept`

**Decision.** A proposal SAM 3 found is always reviewed: never pre-accepted, dismissed by tier or hidden by a
spot.

**Why.** `ACCEPT_SCORE` (0.6) was tuned for MM-Grounding-DINO + RF-DETR, a bulk accept reaches the exports,
and SAM 3's full evaluation has not run.

**Evidence.** `triage::triage` in
[`training/autolabel/triage/propose.rs`](../src/training/autolabel/triage/propose.rs) and the test
`a_box_sam3_found_is_never_accepted` in
[`training/autolabel/triage/tests.rs`](../src/training/autolabel/triage/tests.rs); [SAM
3](training/autolabel.md#sam-3-as-the-open-vocabulary-labeler).

### Validation and held-out sets are whole camera days

**Decision.** Exports hold out whole camera days, listed for good in `heldout-days.json`; a run's validation
takes whole `camera/day` groups, never one that also trains. Only a dataset too small for that (one camera
day, or fewer than three for validation) falls back to single frames, with a warning.

**Why.** Frames of one camera on one day are near-duplicates, so validation on them cannot see overfitting;
the list keeps a later export from ever training on a held-out day.

**Evidence.** The module doc of [`training/dataset/valid.rs`](../src/training/dataset/valid.rs);
[Split](training/export.md#split) and [Camera days held out for
good](training/export.md#camera-days-held-out-for-good).

### A trained model's own frames are left out of its scores on your cameras

**Decision.** The frames of a model's `train.txt` and `valid.txt` are left out of its "Your cameras" scores
and of the Compare view of every model beside it; other results show the share the model trained on
(`trained_on::share`).

**Why.** A score on a model's own training frames says little about the frames it will see next.

**Evidence.** The module docs of [`benchmark/trained_on.rs`](../src/benchmark/trained_on.rs) and
[`benchmark/cameras/seen.rs`](../src/benchmark/cameras/seen.rs).

### A benchmark over two or more GPU devices needs a confirmation

**Decision.** A benchmark runs each model's own device by default; a sweep over two or more GPU devices (each
runtime of a card counts) needs `--confirm-gpus` / `confirm_gpus=1` on the command line and the Benchmark
page; a training run's end-of-run benchmark only logs a warning (`SEVERAL_GPUS_WARNING`).

**Why.** A sweep across several GPUs once hung a machine. That hang is fixed; the confirmation stays as a
precaution, and `benchmark-breadcrumb.json` still names the last device after a hang. A training run's
end-of-run benchmark is deliberately not refused, only warned about.

**Evidence.** RR-G1 and RR-U5 in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review).

### Automatic deletion only touches files that can be rebuilt

**Decision.** The sweeper deletes caches, staging, crashed jobs' `work` and leftovers matched by exact name;
never labels, datasets, exports, models, runs, a failed run's `work`, configs or logs. Retention keeps every
frame `labels::is_protected` names; uninstall keeps data unless asked.

**Why.** The 2026-11 audit's rule: only files that are provably superseded or rebuildable go without a person
deciding; user data gets a size and a Remove action at most.

**Evidence.** "Decisions" of the [2026-11
audit](history/PRODUCTION_REVIEW.md#audit-2026-11-resources-cleanup-and-code-quality); the module doc of
[`storage/mod.rs`](../src/storage/mod.rs); RR-D1 and RR-M5.

### A damaged JSON store is moved aside, and an unreadable one is left alone

**Decision.** `runs.json`, `tasks.json` and the benchmark files go through `json_aside`: a file that was read
and does not parse is moved aside; one that cannot be read is never moved or saved over.

**Why.** A failed read says nothing about the content (antivirus or a backup can hold a file on Windows), and
saving over a damaged `benchmark.json` lost every other model's results.

**Evidence.**
[BM-01](history/PRODUCTION_REVIEW.md#bm-01--a-corrupt-or-unloadable-benchmarkjson-is-silently-overwritten-losing-every-other-models-results);
RR-D3; the module doc of [`json_aside.rs`](../src/json_aside.rs).

### Config readers never wait for a save

**Decision.** `ConfigStore` publishes each committed config as an immutable value behind an `ArcSwap`, so a
read is one atomic load; writers serialize on `writer` and publish after the file is written.

**Why.** A request handler must not wait for a save's `fsync`.

**Evidence.** RR-Q3 in the [November 2026 release
review](history/PRODUCTION_REVIEW.md#november-2026-release-review); the test
`readers_are_not_blocked_while_a_save_writes` in [`config_store/tests.rs`](../src/config_store/tests.rs).

### A start after a crash kills only children it can prove are its own

**Decision.** Every child is recorded in `<data root>/.children.json` with its PID, start time, executable and
owner; a start kills only entries whose owner is dead and whose PID, start time and exe all still match. When
the recorded child is gone, it kills the members of its group that it can prove are ours (`group_orphans`:
recorded in this boot, started at or after the child, running a program under `tools`).

**Why.** A reused PID must never be touched, and a second live process (a CLI `train` beside the service)
keeps its own children.

**Evidence.** `children::decide` and its tests in [`children.rs`](../src/children.rs); RA-012 in the [2026-11
audit](history/PRODUCTION_REVIEW.md#audit-2026-11-resources-cleanup-and-code-quality).

### The Windows service runs as its own virtual account

**Decision.** The MSI runs the service as `NT SERVICE\BlueOnyxPrismService`, not LocalSystem or LocalService.

**Why.** As LocalSystem, a local user reaching the then-open admin UI could make SYSTEM write files anywhere
(NR-02); as LocalService (the MSI up to 0.2.x), another such service could read its memory: the HTTPS key,
sessions ([`CHANGELOG.md`](../CHANGELOG.md), 0.3.0).

**Evidence.**
[NR-02](history/PRODUCTION_REVIEW.md#nr-02--windows-service-runs-as-localsystem-while-the-admin-ui-trusts-every-local-loopback-user);
`acl::SERVICE_SID` and the test `the_service_sid_matches_the_installers` in
[`private_dir/acl.rs`](../src/private_dir/acl.rs).

### Debug builds read the web assets from the source tree

**Decision.** A release build embeds `assets/`; a debug build embeds nothing and reads each file per request
(`embedded!`, `static_body`), so a debug binary moved off its tree answers 500 on `/static/*`.

**Why.** `include_str!` alone makes cargo recompile the crate when the file changes, so a JS or CSS edit would
need a rebuild instead of a reload.

**Evidence.** The doc comments of `embedded!` and `static_body` in
[`server/pages/static_files.rs`](../src/server/pages/static_files.rs).
