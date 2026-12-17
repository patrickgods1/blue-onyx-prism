# Documentation

Where to read about each part of Blue Onyx Prism, by what you want to do. The
[project README](../README.md) is the front page; this index lists every page behind it.

## Run it

| To | Read |
|---|---|
| Install it (installer, archive, service, Docker) | [Install with an installer](../README.md#install-with-an-installer), [Quick start](../README.md#quick-start), [Running as a service](../README.md#running-as-a-service) |
| Connect Blue Iris | [Blue Iris setup](../README.md#blue-iris-setup) |
| Choose the GPU or CPU a model runs on | [Hardware and device selection](../README.md#hardware-and-device-selection) |
| Serve several models, add your own, export more | [Multiple models](../README.md#multiple-models), [Exporting models](../README.md#exporting-models) |
| Sign in, HTTPS, who may connect | [HTTPS](../README.md#https), [Local network only](../README.md#local-network-only), [Detection clients](../README.md#detection-clients), [Signing in](../README.md#signing-in) |
| Use the web pages | [Web UI](../README.md#web-ui) |
| Compare models and devices, tune thresholds | [Per-model devices and benchmarking](../README.md#per-model-devices-and-benchmarking) |
| Night and infrared cameras | [Night / IR detection](NIGHT_IR.md) |
| Fix a problem | [Troubleshooting](../README.md#troubleshooting) |

## Train on your own cameras

| To | Read |
|---|---|
| Collect frames and review labels | [Dataset collector](DATASET.md) |
| Import footage, auto-label, check the dataset, train | [Training custom models](TRAINING.md) |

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

## Work on the code

| To | Read |
|---|---|
| Build, test, find your way around the source | [Developer setup](../README.md#developer-setup) |
| Write or move documentation | [Writing the docs](WRITING_DOCS.md) |
| Release a version | [Release checklist](RELEASE_CHECKLIST.md) |
| Audit records and plans | [`history/`](history/) |

AI agents start from [`CLAUDE.md`](../CLAUDE.md), the map of the code and its rules.
