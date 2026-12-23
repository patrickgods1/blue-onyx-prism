# Blue Onyx Prism: Linux x86_64 image with Intel GPU support via /dev/dri.
# Build:  docker build -t blue-onyx-prism .
# Run:    docker run --rm -p 127.0.0.1:32168:32168 -p 127.0.0.1:32169:32169 --device /dev/dri:/dev/dri \
#           --read-only --tmpfs /tmp -v bop-models:/app/models -v bop-data:/app/data \
#           -v $PWD/cache:/app/cache -v $PWD/config:/app/config \
#           --group-add $(getent group render | cut -d: -f3) blue-onyx-prism
# The image user (`openvino`) must be able to write ./cache and ./config: create them yourself
# before the first run (docker creates missing ones as root), or chown them to the uid that
# `docker run --rm --entrypoint id blue-onyx-prism` prints. The entrypoint refuses to start, naming
# the uid, when they are not writable.
# A named volume for /app/models starts with the models baked in at build time; a bind mount
# (e.g. -v $PWD/models:/app/models) replaces them with your own. `-p 127.0.0.1:...` keeps the port
# on this host; for a Blue Iris on another machine use `-p <LAN address>:32168:32168` (see docs/guides/install.md, "Docker").

# Base images are pinned by digest, the tag next to it says what it was; dependabot moves the
# digests (.github/dependabot.yml). Multi-arch index of rust:1-bookworm, read 2026-11-06.
FROM rust:1-bookworm@sha256:e8e9a26557403bec5a37ba8b0c3f57ec0992f984ade7dee820071ab418a86b85 AS builder
WORKDIR /src
COPY . .
RUN cargo build --release --locked

# Builder glibc 2.36 (bookworm) <= runtime glibc 2.39 (ubuntu24), so the binary runs unchanged.
# Keep the tag equal to OPENVINO_VERSION in src/resources/catalog/mod.rs, and update the digest with it.
# openvino/ubuntu24_runtime ships the OpenVINO runtime, Intel compute runtime (OpenCL) and sets
# INTEL_OPENVINO_DIR, which openvino-finder honours.
# Manifest of openvino/ubuntu24_runtime:2026.5.0 (amd64 only), read 2026-12-14.
FROM openvino/ubuntu24_runtime:2026.5.0@sha256:2c30e8daebc5bec3dd605d028c018ce97c1bdaeb1a9a908c550d7fd7eb859f49
USER root
# tini: PID 1 of the container (ENTRYPOINT below), so the orphans of a killed training or export
# process tree are reaped instead of staying zombies for the container's lifetime.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl tini && rm -rf /var/lib/apt/lists/*
# The base image gives OpenVINO to its user, the one the service runs as below: root's instead, so that
# the service cannot change the libraries it loads, and a container run as user 0 may load them.
RUN chown -hR root:root /opt/intel && chmod -R go-w /opt/intel
WORKDIR /app
COPY --from=builder /src/target/release/blue-onyx-prism /app/blue-onyx-prism
COPY --from=builder /src/target/release/blue-onyx-prism-benchmark /app/blue-onyx-prism-benchmark
# ONNX Runtime (CPU flavor, pinned in src/resources/catalog/mod.rs) so `ort:cpu` works; OpenVINO comes
# from the base image. NVIDIA/CUDA is not supported by this image.
RUN /app/blue-onyx-prism setup-onnxruntime --flavor cpu --dir /app/onnxruntime
# Default config (deploy/docker-config.json): IPcam-general on `auto`, OpenVINO from the base
# image, `auto_download: false` (the container never downloads at run time). Everything it
# needs is fetched here, at build time, so the image works offline. To bake other models, edit
# the config and rebuild, or run `fetch --for-config` once with network.
COPY deploy/docker-config.json /app/docker-config.json
COPY deploy/docker-entrypoint.sh /app/docker-entrypoint.sh
RUN /app/blue-onyx-prism --config /app/docker-config.json fetch --for-config \
    && /app/blue-onyx-prism --config /app/docker-config.json list-resources
# /app itself stays root-owned (the binaries, runtimes and default config are not writable by
# the service); only the volume mount points belong to the image user. /app/data is the config's
# `download_dir` (web UI downloads, benchmark datasets, the model-export toolchain).
RUN mkdir -p /app/models /app/cache /app/config /app/data \
    && chown -R openvino:openvino /app/models /app/cache /app/config /app/data \
    && chmod 0755 /app/docker-entrypoint.sh
USER openvino
# glibc gives each thread that allocates its own malloc arena (up to 8 per core); the HTTP,
# worker, collector and runtime threads all touch image-sized buffers, so a long run leaves many
# fragmented arenas that are rarely returned and resident memory creeps up. Two keep it bounded.
# A fixed 8 MiB mmap threshold (glibc's own climbs to 32 MiB) returns big one-off buffers to the
# system when freed. The binary sets both itself when unset; `docker run -e` values win.
ENV MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=8388608
# What runs here is in a container, whoever starts it: `docker exec` does not see what the entrypoint
# exports. The network rule and the root check of the commands that write data read it.
ENV BOP_IN_CONTAINER=1
# 32168: plain HTTP (Blue Iris, detection API); 32169: HTTPS (web UI, self-signed certificate in
# the data volume, `tls-fingerprint` prints its fingerprint).
EXPOSE 32168 32169
# GET /v1/status answers 200 while a model can serve (ready, or degraded: another one failed or is
# still loading) and 503 while no model can serve yet (downloading or compiling) or none loaded, so
# `docker ps` shows "starting" until the service can detect. The
# start period covers the first model download + compile (--start-period only suppresses
# failures; a healthy answer ends it early). curl is installed above.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -fsS -o /dev/null http://127.0.0.1:32168/v1/status || exit 1
# The config lives in the /app/config volume; the entrypoint (deploy/docker-entrypoint.sh, no
# network access) checks that the volumes are writable, copies the image's default config there on
# first start and execs the service with any extra arguments. tini runs it, forwards SIGTERM to
# the service and reaps orphans; `-s` keeps it a reaper when `docker run --init` or compose's
# `init: true` puts another init in front. Stop with a grace above the service's own 60 s bound:
# `docker stop -t 75` (compose sets stop_grace_period: 75s).
ENTRYPOINT ["/usr/bin/tini", "-s", "--", "/bin/sh", "/app/docker-entrypoint.sh"]
