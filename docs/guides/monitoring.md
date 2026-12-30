# Monitoring

How to tell whether the service is ready and how it is doing: the readiness route, the Stats page,
Prometheus metrics, the logs, and the load-test client `test-blue-onyx-prism`. For people who run
the service and for scripts and agents that watch it.

## Quick path

1. Poll `GET /v1/status` for readiness: HTTP 200 when a model can serve, 503 while none can
   ([Readiness](#readiness-v1status)).
2. Open the *Stats* page for per-model state, queues and latency ([The Stats page](#the-stats-page)).
3. Scrape `/prometheus` with the metrics token ([Prometheus metrics](#prometheus-metrics)).
4. Read the *Logs* page, or the log files under `log_path` ([Logs](#logs)).
5. Send test detections, or a steady load, with `test-blue-onyx-prism` ([Test client](#test-client)).

## Readiness: `/v1/status`

`GET /v1/status` is the readiness check for Blue Iris, Docker's `HEALTHCHECK` and systemd. It is an
open route: it needs no sign-in and answers on the plain HTTP port.

- **HTTP 200**: `ready`, or `degraded` (a usable model next to one that failed or is still loading).
- **HTTP 503**: `initializing` (no model usable yet) or `failed` (none can load).

The body names each model's state and device, the models still downloading or compiling
(`loading`), and `fileLogCapped` (today's log file reached its cap). The full field list is the
`/v1/status` row of the [HTTP API routes](../reference/http-api.md#routes).

- A Windows service reports Running as soon as its HTTP port is bound; models compile after that,
  and `/v1/status` says when they are ready.
- The Docker image's health check polls `/v1/status`; under systemd the service uses `Type=notify`
  with a watchdog (`sdnotify.rs`). See [install.md](install.md).
- Home's *Ready* line follows the default model only, so it can say *Not ready* while `/v1/status`
  answers ready because another model serves ([web-ui.md](web-ui.md)).

## The Stats page

`/stats` (signed in) shows each model's state, runtime, device, CPU fallback, requests, dropped
requests, queue and inference / process / round-trip times, updated every 5 s from `GET /v1/stats`.
The columns are described in [web-ui.md](web-ui.md).

## Prometheus metrics

`/prometheus` exports per-model request counters and latency histograms, refusals, process memory,
downloads and the dataset collector. Every series is listed in
[the metrics reference](../reference/metrics.md).

1. Make the metrics token: `blue-onyx-prism admin-token --metrics` (run as the service's account,
   with `--config <file>` for a service). It opens `GET /prometheus` and nothing else; the API token
   works there too.
2. Scrape over HTTPS (`https_port`, default 32169) with that token as a bearer token. The scrape
   config and certificate pinning are in [network-and-accounts.md](network-and-accounts.md).

## Logs

- **The Logs page** (`/logs`): the last 2,000 log events of this process, live, with a level filter
  and search. It also sets the log level (`log_level`), which applies at once.
- **Log files**: set `log_path` for daily rolling files; `log_format` picks `text` or `json`;
  `timezone` sets the time stamps. The keys, their caps and when a change applies are in
  [the config reference](../reference/config.md#the-config-file).
- **Per-request lines**: at `debug`, each request logs `model`, `device`, `request_id`,
  `inference_ms`, `process_ms` and `round_trip_ms`; the response carries the same id in its
  `X-Request-Id` header.
- **Bug reports**: `blue-onyx-prism diagnostics` packs the newest logs with the rest of a report; see
  [troubleshooting.md](troubleshooting.md).

## Test client

`test-blue-onyx-prism` ships in the release archives beside `blue-onyx-prism`. It sends detections
to a running server and prints the answers and their timings. From a source tree, run it with
`cargo run --bin test-blue-onyx-prism -- <options>`.

```sh
test-blue-onyx-prism                                   # embedded sample image -> /v1/vision/detection
test-blue-onyx-prism --model ipcam-general --image cam.jpg --min-confidence 0.4
test-blue-onyx-prism --repeat 50 --parallel 4          # latency summary (client, inferenceMs, processMs)
test-blue-onyx-prism --list                            # /v1/vision/custom/list
test-blue-onyx-prism --save out.jpg                    # annotated copy of the image
```

| Option | Default | What it does |
|---|---|---|
| `--url` | `http://127.0.0.1:32168` | The server. Another machine's address works only when that server lists this machine in its `detection_clients`. |
| `--model <name>` | the default model | Posts to `/v1/vision/custom/<name>` instead of `/v1/vision/detection`. |
| `--image <file>` | the embedded sample | The image to send. |
| `--min-confidence` | 0 (the server's threshold) | The request's `min_confidence`. |
| `--repeat`, `--parallel` | 1, 1 | How many requests, and how many at once. |
| `--interval-ms` | 0 | Delay between requests. |
| `--list` | off | Lists the configured models (`/v1/vision/custom/list`) and exits. |
| `--save <file>` | off | Saves an annotated copy of the image from the last response. |

The client exits non-zero if any response has `success: false` or a non-200 status, so a script can
use it as a check.

### Open-loop load test

`--rate R --duration S` starts R requests per second for S seconds on schedule, whatever is still in
flight, and measures latency from each request's scheduled start. It also samples the server's
memory every second from `/prometheus` (`--metrics-path`, default `/prometheus`), which needs the
metrics token (or the API token) over HTTPS. Give it one of:

- **`--token-file <file>`** with `--https-port` (default 32169), and `--cert <pem>` (the server's
  certificate) or, on a throwaway server, `--insecure`. `--token-file -` reads the token from stdin:

  ```sh
  blue-onyx-prism admin-token --metrics | test-blue-onyx-prism --token-file - ...
  ```

  Never pass the token's value on the command line, where `ps` shows it.
- **`--config <the server's config>`**: reads the metrics token (the API token while there is none)
  and pins the certificate from the server's files. Run it as an account that may read them.

`--cert <pem>` names the certificate to pin. `--insecure` accepts any certificate, for throwaway
test servers only: it gives up the protection the pin gives the token. Without a token or a certificate
to pin, the run still goes on and says the server's memory will not be sampled.

## Related

- [Troubleshooting](troubleshooting.md)
- [Prometheus metrics reference](../reference/metrics.md)
- [HTTP API reference](../reference/http-api.md)
- [Network and accounts](network-and-accounts.md): the metrics token and the scrape config
- [Web UI](web-ui.md)
