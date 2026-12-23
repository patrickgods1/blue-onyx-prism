# Documentation

Where to read about each part of Blue Onyx Prism, by what you want to do. The
[project README](../README.md) is the front page; this index lists every page behind it.

## Run it

| To | Read |
|---|---|
| Install it (installer, archive, service, Docker) and connect Blue Iris | [Installing and running](guides/install.md) |
| Upgrade to a new version | [Upgrading](guides/install.md#upgrading) |
| Choose the GPU or CPU a model runs on | [Devices and hardware](guides/devices.md) |
| Serve several models, add your own, export more | [Models](guides/models.md) |
| Sign in, HTTPS, who may connect | [HTTPS, network access and accounts](guides/network-and-accounts.md) |
| Use the web pages | [Web UI](guides/web-ui.md) |
| Compare models and devices, tune thresholds | [Benchmark](guides/benchmark.md) |
| Night and infrared cameras | [Night / IR detection](guides/night-ir.md) |
| Watch it run: readiness, metrics, logs, load tests | [Monitoring](guides/monitoring.md) |
| Fix a problem | [Troubleshooting](guides/troubleshooting.md) |

## Train on your own cameras

| To | Read |
|---|---|
| See the steps, check this machine can train, find your way in the Train area | [Training on your own cameras](training/README.md) |
| Collect frames from Blue Iris | [Collecting frames](training/collect.md) |
| Import footage | [Footage import](training/import.md) |
| Propose boxes automatically | [Auto-label](training/autolabel.md) |
| Review labels | [Review labels](training/review.md) |
| Check the labels with fold models, answer suggestions | [Dataset check](training/dataset-check.md) |
| Export the reviewed frames, see how a run builds its training set | [Exporting and assembling the training set](training/export.md) |
| Train a model, follow a run, retry a failed export | [Training runs](training/train.md) |
| Use a trained model, read its metrics, compare day and night models | [Trained models](training/trained-models.md) |

## Reference

| What | Page |
|---|---|
| Every config key | [Configuration reference](reference/config.md) |
| Every HTTP route | [HTTP API](reference/http-api.md) |
| Every command | [Command line](reference/cli.md) |
| Prometheus metrics | [Prometheus metrics](reference/metrics.md) |
| Files the collector and the Review tab write | [Dataset file formats](reference/file-formats.md) |
| The built-in benchmark image sets | [Benchmark image sets](reference/bench-images.md) |
| Terms the pages use | [Glossary](reference/glossary.md) |

## Measurements

| What | Page |
|---|---|
| Night / IR filters, verifier and night models (2026-10) | [Night / IR measurements](research/night-ir-2026-10.md) |
| Footage import speed (2026-10, 2026-11) | [Footage import measurements](research/footage-import-2026-10.md) |
| Auto-label accuracy, tiers, spot memory, overlap test (2026-11) | [Auto-label measurements](research/autolabel-2026-11.md) |
| Collector near-duplicate test (2026-11) | [Collector dedup](research/collector-dedup-2026-11.md) |
| Auto-label runs on an M1 (2026-10) | [Auto-label on an M1](research/autolabel-m1-run-2026-10.md) |
| Dataset check: static spots, fold replays, closer look (2026-11) | [Dataset check measurements](research/dataset-check-2026-11.md) |
| Training on an M1: MPS smoke runs, speed and memory, export retries (2026-10, 2026-11) | [Training on an Apple M1](research/training-m1-2026-10.md) |
| Training: data loader workers, memory commit check, convergence replay (2026-11) | [Training memory and convergence](research/training-memory-and-convergence-2026-11.md) |
| Fine-tuning RF-DETR nano on one camera setup: stock against fine-tuned (2026-11) | [Fine-tuning on one camera setup](research/fine-tune-own-cameras-2026-11.md) |
| Model speed and accuracy per device on an Apple M1 (2026-12) | [Speed and accuracy on an Apple M1](research/performance-m1-2026-12.md) |
| Prepared image size and seed reuse (2026-11) | [Training dataset measurements](research/training-dataset-2026-11.md) |

## Work on the code

| To | Read |
|---|---|
| Build, test, follow the code conventions | [Development](DEVELOPMENT.md) |
| Understand how the parts fit, their rules and the design decisions | [Architecture](ARCHITECTURE.md) |
| Write or move documentation | [Writing the docs](WRITING_DOCS.md) |
| Release a version | [Release checklist](RELEASE_CHECKLIST.md) |
| Audit records and plans | [`history/`](history/) |

AI agents start from [`CLAUDE.md`](../CLAUDE.md), the map of the code and its rules.
