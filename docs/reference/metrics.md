# Prometheus metrics

What `/prometheus` exports: per-model request counters and latency histograms, refusals, process
memory, downloads and the dataset collector.

## Metrics

Counters and histograms live for the whole process and survive in-process restarts; a model removed
from the config keeps its series. Per model: `blue_onyx_prism_requests_total`,
`blue_onyx_prism_dropped_total{reason="queue_full|timeout|initializing|failed|worker_gone"}`, and the
histograms `blue_onyx_prism_inference_ms`, `blue_onyx_prism_process_ms` and
`blue_onyx_prism_round_trip_ms` (`_bucket{le=...}`, `_sum`, `_count`; bounds 1, 2, 5, 10, 20, 50,
100, 200, 500, 1000, 2000, 5000 ms and `+Inf`). The histograms keep the `_ms` unit in their names
instead of the Prometheus-conventional `_seconds`, for compatibility with existing blue-onyx
dashboards; the `_avg`/`_min`/`_max` gauges are still exported. Process level:
`blue_onyx_prism_restarts_total` and `blue_onyx_prism_requests_rejected_total{reason="overloaded"}`
(detections answered 503 at once because more requests were in flight than every model's queue
can hold plus 16; `/v1/stats` shows the same as `rejectedOverloaded` and `inflightRequests`).
Other `requests_rejected_total` reasons count detection requests refused before they reach a
model (`body_too_large`, `decode_error`, `bad_request`, `peer_body_reads`: one address already has
the most uploads allowed in progress, `body_timeout`: an upload took over 10 s to arrive,
`upload_budget`: the shared upload byte budget was full, `unknown_model`: the request named no loaded
model, `fair_share`: several addresses sent detections at once and this one already held its share
of the in-flight or upload-read slots; a single Blue Iris is never refused for it). Gauges: `model_info`, `model_ready`,
`queue_length`, `queue_capacity`, `inflight_requests`. (`rejected_initializing_total` is now
`dropped_total{reason="initializing"}`.) Process and build:

- `blue_onyx_prism_build_info{version,git_sha,build_date}`: always 1; the labels identify the binary (the older `info{version}` series stays).
- `blue_onyx_prism_download_bytes_total`: bytes downloaded by the resource manager (runtimes, models, datasets).
- `blue_onyx_prism_download_failures_total`: downloads that failed (network, size or SHA-256 mismatch).
- `blue_onyx_prism_process_resident_memory_bytes`: resident memory of the process (the working set on Windows; also `residentMemoryBytes` in `/v1/stats`).
- `blue_onyx_prism_process_private_bytes`: memory the process owns alone: private bytes (the commit) on Windows, which a working-set trim by the OS does not lower, so it is the one to watch for a leak there; the physical footprint on macOS; `RssAnon` on Linux.
- `blue_onyx_prism_process_memory_footprint_bytes`: macOS only, the process's physical footprint, which also counts compressed and GPU-backed memory the resident size misses (also `memoryFootprintBytes` in `/v1/stats`).
- `blue_onyx_prism_process_open_fds`: open file descriptors (Linux only).
- `blue_onyx_prism_dataset_requests_total`, `blue_onyx_prism_dataset_offered_total`, `blue_onyx_prism_dataset_saved_total`, `blue_onyx_prism_dataset_no_bucket_total`, `blue_onyx_prism_dataset_frames_total{bucket}`, `blue_onyx_prism_dataset_dropped_total{reason="queue_full|rate|dup|disk|error"}`, `blue_onyx_prism_dataset_bytes` and `blue_onyx_prism_dataset_collect_disabled`: the dataset collector (`collect`).

`log_path`, `port`, `https_port`, `tls_cert_path`, `tls_key_path` and `bind_address` changes need
a full process restart. `/prometheus` needs the metrics token (`blue-onyx-prism admin-token
--metrics`, which opens nothing else) or the API token over HTTPS; see [Signing in](../guides/network-and-accounts.md#signing-in)
for a scrape config.
