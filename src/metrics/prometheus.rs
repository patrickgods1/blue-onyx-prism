//! The metrics as Prometheus text ([`render_prometheus`]): the process-wide families, each
//! model's counters, latency histograms and gauges, and what is read at the scrape itself, the
//! process's memory and open files ([`ProcessStats`]) and the GPU memory.

use super::{
    BUCKET_BOUNDS_MS, DOWNLOADS, DropReason, Histogram, Metrics, ModelGauges, ModelMetrics,
    ModelStateLabel, RejectReason, RouteFallback,
};
use crate::model::filters::SuppressReason;
use crate::sync::RwLockExt;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Process resource gauges that are cheap to read on this platform (`None`: not available
/// here, so the series is left out). Linux reads `/proc/self/status` and `/proc/self/fd`;
/// macOS and Windows ask the OS for the memory ([`crate::backend::memory::process_memory`]) and
/// have no open-descriptor count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessStats {
    pub resident_memory_bytes: Option<u64>,
    /// macOS only: [`crate::backend::memory::ProcessMemory::footprint`], for a soak test on a Mac:
    /// the resident size misses GPU-backed memory there.
    pub memory_footprint_bytes: Option<u64>,
    /// Memory the process owns alone (audit 2026-11, memgap-2): private bytes on Windows (the
    /// commit, which a working-set trim does not lower), the footprint on macOS, `RssAnon` on
    /// Linux ([`crate::backend::memory::ProcessMemory::private`]).
    pub private_memory_bytes: Option<u64>,
    pub open_fds: Option<u64>,
}

impl ProcessStats {
    #[cfg(target_os = "linux")]
    pub fn read() -> Self {
        let status = std::fs::read_to_string("/proc/self/status").ok();
        let resident_memory_bytes = status.as_deref().and_then(parse_vm_rss);
        let private_memory_bytes = status.as_deref().and_then(parse_rss_anon);
        // The count includes the descriptor `read_dir` itself holds open.
        let open_fds = std::fs::read_dir("/proc/self/fd")
            .ok()
            .map(|d| d.count() as u64)
            .map(|n| n.saturating_sub(1));
        Self {
            resident_memory_bytes,
            memory_footprint_bytes: None,
            private_memory_bytes,
            open_fds,
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn read() -> Self {
        let memory = crate::backend::memory::process_memory();
        Self {
            resident_memory_bytes: memory.map(|m| m.resident),
            memory_footprint_bytes: memory.and_then(|m| m.footprint),
            private_memory_bytes: memory.and_then(|m| m.private),
            open_fds: None,
        }
    }
}

/// `VmRSS` of a `/proc/<pid>/status` text, in bytes (the kernel prints it in kB).
#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, reason = "used on Linux and in tests")
)]
fn parse_vm_rss(status: &str) -> Option<u64> {
    parse_status_kb(status, "VmRSS:")
}

/// `RssAnon` of a `/proc/<pid>/status` text, in bytes: resident anonymous memory (heap, arenas,
/// runtime pools), what the process owns alone, without its mapped files and shared memory.
#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, reason = "used on Linux and in tests")
)]
fn parse_rss_anon(status: &str) -> Option<u64> {
    parse_status_kb(status, "RssAnon:")
}

/// The `<key>   <n> kB` line of a `/proc/<pid>/status` text, in bytes.
#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, reason = "used on Linux and in tests")
)]
fn parse_status_kb(status: &str, key: &str) -> Option<u64> {
    let line = status.lines().find(|l| l.starts_with(key))?;
    let mut it = line.trim_start_matches(key).split_whitespace();
    let kb: u64 = it.next()?.parse().ok()?;
    match it.next() {
        Some("kB") | None => kb.checked_mul(1024),
        Some(_) => None,
    }
}

/// `gpu_memory_total_bytes` and `gpu_memory_free_bytes` per adapter with a live reading
/// ([`crate::backend::vram`]): `adapter` (the platform index), `name`, `kind` (dedicated, or shared
/// for an integrated GPU's shared-memory budget) and `source` (nvml, dxgi, sysfs). Nothing at all
/// when no adapter can be read (macOS, a machine without a GPU).
fn render_gpu_memory(out: &mut String, readings: &[crate::backend::vram::VramReading]) {
    if readings.is_empty() {
        return;
    }
    type Get = fn(&crate::backend::vram::VramReading) -> u64;
    const MIB: u64 = 1024 * 1024;
    let series: [(&str, &str, Get); 2] = [
        (
            "gpu_memory_total_bytes",
            "GPU memory of the adapter in bytes (kind=shared: the shared-memory budget of an integrated GPU, not VRAM).",
            |r| r.total_mb,
        ),
        (
            "gpu_memory_free_bytes",
            "Free GPU memory of the adapter in bytes, read live (NVML: the whole card; DXGI: this process's budget minus its usage).",
            |r| r.free_mb,
        ),
    ];
    for (name, help, get) in series {
        family(out, name, Kind::Gauge, help);
        for r in readings {
            let kind = match r.kind {
                crate::backend::vram::MemoryKind::Dedicated => "dedicated",
                crate::backend::vram::MemoryKind::Shared => "shared",
            };
            let _ = writeln!(
                out,
                "{PREFIX}{name}{{adapter=\"{}\",name=\"{}\",kind=\"{kind}\",source=\"{}\"}} {}",
                r.index,
                escape_label(&r.name),
                r.source.as_str(),
                get(r).saturating_mul(MIB)
            );
        }
    }
}

fn escape_label(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

const PREFIX: &str = "blue_onyx_prism_";

/// Exposition type of a metric family (`# TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Counter,
    Gauge,
    Histogram,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Counter => "counter",
            Kind::Gauge => "gauge",
            Kind::Histogram => "histogram",
        }
    }
}

/// The `# HELP` and `# TYPE` lines that open family `name` (without [`PREFIX`]).
fn family(out: &mut String, name: &str, kind: Kind, help: &str) {
    let _ = writeln!(out, "# HELP {PREFIX}{name} {help}");
    let _ = writeln!(out, "# TYPE {PREFIX}{name} {}", kind.as_str());
}

/// One unlabelled sample of family `name`.
fn sample(out: &mut String, name: &str, value: impl std::fmt::Display) {
    let _ = writeln!(out, "{PREFIX}{name} {value}");
}

/// One sample of family `name` per model: `name{model="..."} value`.
fn per_model<T: std::fmt::Display>(
    out: &mut String,
    name: &str,
    models: &[Arc<ModelMetrics>],
    get: impl Fn(&ModelMetrics) -> T,
) {
    for mm in models {
        let _ = writeln!(
            out,
            "{PREFIX}{name}{{model=\"{}\"}} {}",
            escape_label(&mm.name),
            get(mm)
        );
    }
}

/// One sample of family `name` per model and value of `all`, model by model:
/// `name{model="...",<label>="<as_str(r)>"} get(model, r)`.
fn per_model_labeled<R: Copy>(
    out: &mut String,
    name: &str,
    label: &str,
    models: &[Arc<ModelMetrics>],
    all: &[R],
    as_str: fn(R) -> &'static str,
    get: impl Fn(&ModelMetrics, R) -> u64,
) {
    for mm in models {
        for &r in all {
            let _ = writeln!(
                out,
                "{PREFIX}{name}{{model=\"{}\",{label}=\"{}\"}} {}",
                escape_label(&mm.name),
                as_str(r),
                get(mm, r)
            );
        }
    }
}

/// The `requests_rejected_total` HELP text, built from [`RejectReason::ALL`] so it names every
/// reason the family is exported with.
fn rejected_help() -> String {
    let reasons: Vec<String> = RejectReason::ALL
        .iter()
        .map(|r| format!("{}: {}", r.as_str(), r.help()))
        .collect();
    format!(
        "Detection requests rejected before inference, by reason ({}).",
        reasons.join("; ")
    )
}

/// The build and process-wide families: build info, uptime, restarts, rejections, downloads, the
/// dataset collector, process resources, GPU memory and the in-flight gauge.
fn render_process(out: &mut String, m: &Metrics) {
    family(out, "info", Kind::Gauge, "Build information.");
    let _ = writeln!(
        out,
        "{PREFIX}info{{version=\"{}\"}} 1",
        escape_label(&m.version)
    );
    family(
        out,
        "build_info",
        Kind::Gauge,
        "Build information: version, git commit and build date; value is always 1.",
    );
    let _ = writeln!(
        out,
        "{PREFIX}build_info{{version=\"{}\",git_sha=\"{}\",build_date=\"{}\"}} 1",
        escape_label(&m.version),
        escape_label(crate::GIT_SHA),
        escape_label(crate::BUILD_DATE)
    );
    family(
        out,
        "uptime_seconds",
        Kind::Gauge,
        "Seconds since the service started.",
    );
    sample(out, "uptime_seconds", m.uptime().as_secs());

    family(
        out,
        "restarts_total",
        Kind::Counter,
        "Registry restarts since the process started.",
    );
    sample(out, "restarts_total", m.restarts.load(Ordering::Relaxed));

    family(
        out,
        "requests_rejected_total",
        Kind::Counter,
        &rejected_help(),
    );
    for reason in RejectReason::ALL {
        let _ = writeln!(
            out,
            "{PREFIX}requests_rejected_total{{reason=\"{}\"}} {}",
            reason.as_str(),
            m.rejected(reason)
        );
    }
    let downloads = [
        (
            "download_bytes_total",
            "Bytes received by on-demand resource downloads.",
            &DOWNLOADS.bytes,
        ),
        (
            "download_failures_total",
            "On-demand resource download jobs that failed.",
            &DOWNLOADS.failures,
        ),
    ];
    for (name, help, counter) in downloads {
        family(out, name, Kind::Counter, help);
        sample(out, name, counter.load(Ordering::Relaxed));
    }
    crate::collect::metrics::render_prometheus(out, PREFIX);
    let p = ProcessStats::read();
    let process: [(&str, &str, Option<u64>); 4] = [
        (
            "process_resident_memory_bytes",
            "Resident memory of the process in bytes.",
            p.resident_memory_bytes,
        ),
        (
            "process_private_bytes",
            "Memory the process owns alone in bytes (Windows: private bytes, the commit; macOS: the footprint; Linux: RssAnon).",
            p.private_memory_bytes,
        ),
        (
            "process_memory_footprint_bytes",
            "Physical footprint of the process in bytes (macOS: counts compressed and GPU-backed memory).",
            p.memory_footprint_bytes,
        ),
        (
            "process_open_fds",
            "Open file descriptors of the process.",
            p.open_fds,
        ),
    ];
    for (name, help, value) in process {
        if let Some(v) = value {
            family(out, name, Kind::Gauge, help);
            sample(out, name, v);
        }
    }
    render_gpu_memory(out, &crate::backend::vram::readings());
    family(
        out,
        "inflight_requests",
        Kind::Gauge,
        "Detection requests being handled now (body read, queue wait, inference).",
    );
    sample(out, "inflight_requests", m.inflight());
}

/// The per-model counters: requests, drops, suppressed detections, night-model routing and the
/// verifier's outcomes.
fn render_model_counters(out: &mut String, models: &[Arc<ModelMetrics>]) {
    family(
        out,
        "requests_total",
        Kind::Counter,
        "Detection requests received.",
    );
    per_model(out, "requests_total", models, |mm| {
        mm.requests.load(Ordering::Relaxed)
    });
    family(
        out,
        "dropped_total",
        Kind::Counter,
        "Requests not served by inference, by reason (queue_full|timeout|initializing|failed|worker_gone).",
    );
    per_model_labeled(
        out,
        "dropped_total",
        "reason",
        models,
        &DropReason::ALL,
        DropReason::as_str,
        ModelMetrics::dropped,
    );

    family(
        out,
        "detections_suppressed_total",
        Kind::Counter,
        "Detections removed by the night / IR rules and the verifier, by reason (night_threshold|label_threshold|aspect|min_area|overlap|static|verify).",
    );
    per_model_labeled(
        out,
        "detections_suppressed_total",
        "reason",
        models,
        &SuppressReason::ALL,
        SuppressReason::as_str,
        ModelMetrics::suppressed,
    );

    family(
        out,
        "night_model_routed_total",
        Kind::Counter,
        "Night / IR frames forwarded to the model's night_model.",
    );
    per_model(out, "night_model_routed_total", models, |mm| {
        mm.night_routed()
    });
    family(
        out,
        "night_model_fallback_total",
        Kind::Counter,
        "Night / IR frames that ran on the model itself because its night_model was unavailable, by reason (unknown|not_ready|queue_full|stopped).",
    );
    per_model_labeled(
        out,
        "night_model_fallback_total",
        "reason",
        models,
        &RouteFallback::ALL,
        RouteFallback::as_str,
        ModelMetrics::night_fallback,
    );

    family(
        out,
        "verify_total",
        Kind::Counter,
        "Candidate boxes checked by the model's verifier (verify), by outcome (kept|rejected|unverified; unverified = the verifier was unavailable, busy, late or failed, or over max_crops, and the box was kept).",
    );
    per_model_labeled(
        out,
        "verify_total",
        "outcome",
        models,
        &crate::verify::Outcome::ALL,
        crate::verify::Outcome::as_str,
        ModelMetrics::verified,
    );
}

/// The latency histograms per model, each followed by its `_avg`, `_min` and `_max` gauges.
fn render_latency(out: &mut String, models: &[Arc<ModelMetrics>]) {
    type Getter = fn(&ModelMetrics) -> &Histogram;
    let stats: [(&str, &str, Getter); 3] = [
        ("inference_ms", "Model inference time in ms", |mm| {
            &mm.inference_ms
        }),
        ("process_ms", "Total processing time in ms", |mm| {
            &mm.process_ms
        }),
        ("round_trip_ms", "Request round trip time in ms", |mm| {
            &mm.round_trip_ms
        }),
    ];
    for (base, help, get) in stats {
        // The histogram keeps the `_ms` unit in its name (blue-onyx dashboard compatibility).
        family(out, base, Kind::Histogram, &format!("{help} (histogram)."));
        for mm in models {
            let h = get(mm);
            let label = escape_label(&mm.name);
            let counts = h.bucket_counts();
            let mut cum = 0u64;
            for (i, c) in counts.iter().enumerate() {
                cum += c;
                let le = BUCKET_BOUNDS_MS
                    .get(i)
                    .map_or_else(|| "+Inf".to_string(), |b| b.to_string());
                let _ = writeln!(
                    out,
                    "{PREFIX}{base}_bucket{{model=\"{label}\",le=\"{le}\"}} {cum}"
                );
            }
            let _ = writeln!(out, "{PREFIX}{base}_sum{{model=\"{label}\"}} {}", h.sum());
            let _ = writeln!(out, "{PREFIX}{base}_count{{model=\"{label}\"}} {cum}");
        }
        family(
            out,
            &format!("{base}_avg"),
            Kind::Gauge,
            &format!("{help} (avg)."),
        );
        per_model(out, &format!("{base}_avg"), models, |mm| {
            format!("{:.3}", get(mm).avg())
        });
        family(
            out,
            &format!("{base}_min"),
            Kind::Gauge,
            &format!("{help} (min)."),
        );
        per_model(out, &format!("{base}_min"), models, |mm| get(mm).min());
        family(
            out,
            &format!("{base}_max"),
            Kind::Gauge,
            &format!("{help} (max)."),
        );
        per_model(out, &format!("{base}_max"), models, |mm| get(mm).max());
    }
}

/// The per-model gauges the registry reads at the scrape ([`ModelGauges`]).
fn render_gauges(out: &mut String, gauges: &[ModelGauges]) {
    family(
        out,
        "model_info",
        Kind::Gauge,
        "Model device, execution provider and state (initializing|ready|failed|lazy); value is always 1.",
    );
    for g in gauges {
        let _ = writeln!(
            out,
            "{PREFIX}model_info{{model=\"{}\",device=\"{}\",provider=\"{}\",state=\"{}\"}} 1",
            escape_label(&g.name),
            escape_label(&g.device),
            escape_label(&g.provider),
            g.state.as_str()
        );
    }
    type Value = fn(&ModelGauges) -> usize;
    let series: [(&str, &str, Value); 3] = [
        (
            "model_ready",
            "1 when the model is compiled and serving requests, else 0.",
            |g| usize::from(g.state == ModelStateLabel::Ready),
        ),
        (
            "queue_length",
            "Requests waiting in the worker queue.",
            |g| g.queue_length,
        ),
        (
            "queue_capacity",
            "Effective worker queue depth limit (sized after warm-up).",
            |g| g.queue_capacity,
        ),
    ];
    for (name, help, value) in series {
        family(out, name, Kind::Gauge, help);
        for g in gauges {
            let _ = writeln!(
                out,
                "{PREFIX}{name}{{model=\"{}\"}} {}",
                escape_label(&g.name),
                value(g)
            );
        }
    }
}

/// Render all metrics in the Prometheus text exposition format. `gauges` adds the per-model
/// `model_info`, `model_ready`, `queue_length` and `queue_capacity` series.
pub fn render_prometheus(m: &Metrics, gauges: &[ModelGauges]) -> String {
    let models: Vec<Arc<ModelMetrics>> = m.models.read_recover().clone();
    let mut out = String::new();
    render_process(&mut out, m);
    render_model_counters(&mut out, &models);
    render_latency(&mut out, &models);
    render_gauges(&mut out, gauges);
    out
}

#[cfg(test)]
mod tests;
