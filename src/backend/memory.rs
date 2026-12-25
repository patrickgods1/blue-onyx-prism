//! Total and available physical memory, the commit charge, the paging files, the page-in rate and
//! this process's own memory from the OS, without spawning a process.
//!
//! Windows asks `GlobalMemoryStatusEx` and the registry (the FFI calls are why this lives in
//! `backend/`, the only place `unsafe` is allowed); other platforms return `None` and
//! `system_info` reads `/proc/meminfo` or `sysctl` there instead. [`process_memory`] asks
//! `K32GetProcessMemoryInfo` on Windows and `proc_pid_rusage` on macOS; Linux reads
//! `/proc/self/status` in [`crate::metrics`], with no FFI. [`PageIns`] is the system's page-in
//! (hard fault) rate: PDH on Windows, `/proc/vmstat` on Linux, none elsewhere. Never panics; a
//! failed call is `None`. [`trim`] asks the allocator to give freed heap memory back to the OS
//! (glibc `malloc_trim`, macOS `malloc_zone_pressure_relief`, Windows `HeapCompact`);
//! [`trim_soon`] asks for one from a short-lived `bop-trim` thread, coalescing bursts.
//! [`tune_allocator`] (Linux glibc, first thing in every binary's `main`) caps the malloc arenas
//! and fixes the mmap threshold unless the environment already chose ([`allocator_plan`], pure).
//!
//! Paging files: [`parse_paging_files`] reads the registry's `PagingFiles` lines and
//! [`growable_bytes`] (pure) how far they can still grow. That is commit a process gets on
//! demand: Windows grows a paging file whose maximum is above its current size as the commit
//! charge nears the limit (measured on a 16 GB box with `c:\pagefile.sys 2935 24576`: the file
//! went from 7.6 to 16.9 GB during one training run, with no WinError 1455). Each volume keeps
//! [`PAGING_DISK_MARGIN_BYTES`] free; a system-managed file may reach [`system_managed_max`]
//! (3 x RAM, at least 4 GB, Windows' own rule).

use crate::sync::LockExt;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// The system commit charge (Windows): what every process may commit in total (RAM + paging
/// file) and what is still free. A process that needs more fails with WinError 1455 ("the paging
/// file is too small") even when RAM is free, which is what spawned PyTorch processes hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Commit {
    /// Commit limit in bytes (`ullTotalPageFile`: physical memory + paging files).
    pub limit: u64,
    /// Commit still available in bytes (`ullAvailPageFile`).
    pub available: u64,
}

impl Commit {
    /// Bytes committed now (`limit - available`).
    pub fn in_use(&self) -> u64 {
        self.limit.saturating_sub(self.available)
    }
}

/// Physical memory (Windows): what is installed and what is available now (free + standby).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Physical {
    /// Bytes of RAM (`ullTotalPhys`).
    pub total: u64,
    /// Bytes available now (`ullAvailPhys`): what new working sets get without paging others out.
    pub available: u64,
}

/// Bytes in a MiB (the registry's paging file sizes are MB = MiB).
const MIB: u64 = 1 << 20;

/// Free space kept on a paging file's volume when counting how far the file can grow: Windows
/// grows the file until the disk is nearly full, and other writers need that room. The paging
/// file is usually on the system drive, which on a Blue Iris box often holds the recordings too:
/// an auto-label job grew `c:\pagefile.sys` to its 24 GB maximum and left C: with 236 MB free
/// (2026-11-18), so 4 GB was not enough to protect them.
pub const PAGING_DISK_MARGIN_BYTES: u64 = 16 << 30;

/// One line of the registry's `PagingFiles` value
/// (`HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management`):
/// `<path> <initial MB> <maximum MB>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagingFile {
    /// As written, e.g. `c:\pagefile.sys`; `?:\pagefile.sys` = Windows picks the drive.
    pub path: String,
    /// Initial size in MB (0 when system-managed).
    pub initial_mb: u64,
    /// Maximum size in MB (0 when system-managed).
    pub max_mb: u64,
    /// Windows sizes the file: a `?:\` path ("Automatically manage paging file size for all
    /// drives" writes `?:\pagefile.sys`), sizes `0 0` or no sizes ("System managed size").
    pub system_managed: bool,
}

impl PagingFile {
    /// Initial == maximum: the file never grows.
    pub fn fixed(&self) -> bool {
        !self.system_managed && self.initial_mb == self.max_mb
    }

    /// The largest the file may become, in bytes.
    pub fn max_bytes(&self, total_phys: u64) -> u64 {
        if self.system_managed {
            system_managed_max(total_phys)
        } else {
            self.max_mb.saturating_mul(MIB)
        }
    }

    /// The drive letter of the path, uppercase; None for `?:` (Windows picks).
    pub fn drive(&self) -> Option<char> {
        self.path
            .chars()
            .next()
            .filter(char::is_ascii_alphabetic)
            .map(|c| c.to_ascii_uppercase())
    }
}

/// The maximum of a system-managed paging file: 3 x RAM, at least 4 GB.
pub fn system_managed_max(total_phys: u64) -> u64 {
    total_phys.saturating_mul(3).max(4 << 30)
}

/// `X:\...` or `?:\...`.
fn is_paging_path(path: &str) -> bool {
    matches!(path.as_bytes(), [d, b':', b'\\', _, ..] if d.is_ascii_alphabetic() || *d == b'?')
}

/// The uppercase drive letter `s` starts with (`C:...`).
fn drive_letter(s: &str) -> Option<char> {
    match s.as_bytes() {
        [d, b':', ..] if d.is_ascii_alphabetic() => Some(char::from(d.to_ascii_uppercase())),
        _ => None,
    }
}

/// The registry's `PagingFiles` lines as [`PagingFile`]s (pure). `?:\pagefile.sys`, sizes `0 0`
/// or no sizes are system-managed; a line that is not `<X:\path> [<initial> <max>]` with whole
/// numbers and initial <= max is skipped.
pub fn parse_paging_files(lines: &[String]) -> Vec<PagingFile> {
    lines
        .iter()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let path = parts.next()?;
            if !is_paging_path(path) {
                return None;
            }
            let sizes: Vec<&str> = parts.collect();
            let (initial_mb, max_mb) = match sizes.as_slice() {
                [] => (0, 0),
                [a, b] => (a.parse::<u64>().ok()?, b.parse::<u64>().ok()?),
                _ => return None,
            };
            if initial_mb > max_mb {
                return None;
            }
            let system_managed = path.starts_with('?') || max_mb == 0;
            Some(PagingFile {
                path: path.to_string(),
                initial_mb: if system_managed { 0 } else { initial_mb },
                max_mb: if system_managed { 0 } else { max_mb },
                system_managed,
            })
        })
        .collect()
}

/// The volume root (`C:\`) of `file`: its own drive letter; for `?:` the drive of the first
/// `ExistingPageFiles` entry (`\??\C:\pagefile.sys`, the file Windows actually uses), else
/// `system_drive` (`SystemDrive`, `C:`). None when none of them names a drive.
pub fn volume_root(
    file: &PagingFile,
    existing: &[String],
    system_drive: Option<&str>,
) -> Option<String> {
    file.drive()
        .or_else(|| {
            existing
                .iter()
                .find_map(|e| drive_letter(e.trim().trim_start_matches(r"\??\")))
        })
        .or_else(|| system_drive.and_then(|d| drive_letter(d.trim())))
        .map(|c| format!("{c}:\\"))
}

/// Bytes the paging files can still grow by (pure): over `files`, the maximum less the current
/// size, each volume's total capped by its free space (`free_space` of the root `volume_of`
/// names) less [`PAGING_DISK_MARGIN_BYTES`].
///
/// The current sizes are what the commit limit holds beyond RAM (`commit_limit - total_phys`;
/// the limit runs a few hundred MB below RAM + paging files, so this errs a little high), shared
/// out in proportion to the initial sizes (a system-managed file weighs its maximum, so its share
/// is large and its room small; all weights 0 = equal shares). Fixed files (initial == maximum)
/// give 0, and so does a file whose volume or free space cannot be read: nothing is assumed.
pub fn growable_bytes(
    files: &[PagingFile],
    commit_limit: u64,
    total_phys: u64,
    volume_of: impl Fn(&PagingFile) -> Option<String>,
    free_space: impl Fn(&str) -> Option<u64>,
) -> u64 {
    let current_total = u128::from(commit_limit.saturating_sub(total_phys));
    let weight = |f: &PagingFile| {
        u128::from(if f.system_managed {
            f.max_bytes(total_phys)
        } else {
            f.initial_mb.saturating_mul(MIB)
        })
    };
    let weights: u128 = files.iter().map(weight).sum();
    let count = files.len() as u128;
    // Room per volume root, in file order.
    let mut volumes: Vec<(String, u64)> = Vec::new();
    for f in files {
        // All weights 0 = equal shares (`count` > 0 inside the loop).
        let share = current_total
            .saturating_mul(weight(f))
            .checked_div(weights)
            .unwrap_or_else(|| current_total.checked_div(count).unwrap_or(0));
        let current = u64::try_from(share).unwrap_or(u64::MAX);
        let room = if f.fixed() {
            0
        } else {
            f.max_bytes(total_phys).saturating_sub(current)
        };
        let Some(root) = volume_of(f) else { continue };
        let key = root.to_ascii_uppercase();
        match volumes.iter_mut().find(|(k, _)| *k == key) {
            Some((_, r)) => *r = r.saturating_add(room),
            None => volumes.push((key, room)),
        }
    }
    volumes
        .iter()
        .map(|(root, room)| {
            let free = free_space(root).map_or(0, |b| b.saturating_sub(PAGING_DISK_MARGIN_BYTES));
            (*room).min(free)
        })
        .fold(0, u64::saturating_add)
}

/// The registry's `PagingFiles` (parsed) and `ExistingPageFiles` (the files in use,
/// `\??\C:\pagefile.sys`) values; None when `PagingFiles` cannot be read. Not cached: the value
/// is read once per training run.
#[cfg(windows)]
pub fn paging_registry() -> Option<(Vec<PagingFile>, Vec<String>)> {
    use windows::core::w;
    let files = read_multi_sz(w!("PagingFiles"))?;
    let existing = read_multi_sz(w!("ExistingPageFiles")).unwrap_or_default();
    Some((parse_paging_files(&files), existing))
}

/// None: Windows only.
#[cfg(not(windows))]
pub fn paging_registry() -> Option<(Vec<PagingFile>, Vec<String>)> {
    None
}

/// A REG_MULTI_SZ value under `Memory Management` as its strings; None when it cannot be read.
#[cfg(windows)]
fn read_multi_sz(value: windows::core::PCWSTR) -> Option<Vec<String>> {
    use windows::Win32::Foundation::{ERROR_MORE_DATA, ERROR_SUCCESS};
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
    use windows::core::w;
    let key = w!(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    // Paging file lists are a few dozen characters; on ERROR_MORE_DATA (a longer value) grow to
    // the size the call asked for, a few times, then give up.
    let mut buf: Vec<u16> = vec![0; 512];
    for _ in 0..4 {
        let mut bytes = u32::try_from(buf.len() * 2).ok()?;
        // SAFETY: `key` and `value` are NUL-terminated wide strings; `buf` is live and writable
        // for `bytes` bytes, which the call sets to what it wrote (or needs); nothing is kept.
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key,
                value,
                RRF_RT_REG_MULTI_SZ,
                None,
                Some(buf.as_mut_ptr().cast()),
                Some(&mut bytes),
            )
        };
        if rc == ERROR_MORE_DATA {
            buf = vec![0; (bytes as usize).div_ceil(2) + 64];
            continue;
        }
        if rc != ERROR_SUCCESS {
            return None;
        }
        buf.truncate(bytes as usize / 2);
        return Some(
            buf.split(|c| *c == 0)
                .filter(|s| !s.is_empty())
                .map(String::from_utf16_lossy)
                .collect(),
        );
    }
    None
}

/// What this process holds in memory now, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Pages in RAM: the working set on Windows, the resident size on macOS.
    pub resident: u64,
    /// macOS only: the physical footprint, what Activity Monitor calls Memory. It counts
    /// compressed and swapped pages and GPU-backed memory charged to the process, which the
    /// resident size misses.
    pub footprint: Option<u64>,
    /// Memory the process owns alone, whether in RAM or not (audit 2026-11, memgap-2): Windows'
    /// private bytes (`PrivateUsage`, the commit charge WinError 1455 is about; the OS trims the
    /// working set under pressure without lowering it), the physical footprint on macOS. Linux
    /// reads `RssAnon` in [`crate::metrics::ProcessStats`].
    pub private: Option<u64>,
}

/// [`ProcessMemory`] from `K32GetProcessMemoryInfo` (the `_EX` counters, for `PrivateUsage`);
/// None when the call fails.
#[cfg(windows)]
pub fn process_memory() -> Option<ProcessMemory> {
    use windows::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;
    let cb = u32::try_from(std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>()).ok()?;
    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb,
        ..PROCESS_MEMORY_COUNTERS_EX::default()
    };
    // SAFETY: the pseudo-handle of the current process is always valid and needs no closing;
    // `counters` is live and writable for `cb` bytes (its own size). The EX struct starts with
    // the plain one's fields, and the API takes it through this pointer type when `cb` is the EX
    // size (documented for GetProcessMemoryInfo); it is only written during the call.
    let done = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            std::ptr::from_mut(&mut counters).cast::<PROCESS_MEMORY_COUNTERS>(),
            cb,
        )
    };
    done.as_bool().then_some(ProcessMemory {
        resident: counters.WorkingSetSize as u64,
        footprint: None,
        private: Some(counters.PrivateUsage as u64),
    })
}

/// [`ProcessMemory`] from `proc_pid_rusage`; None when the call fails.
#[cfg(target_os = "macos")]
pub fn process_memory() -> Option<ProcessMemory> {
    let pid = libc::c_int::try_from(std::process::id()).ok()?;
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: `usage` is live, writable and sized for the flavor asked for; the kernel only writes
    // that struct, during the call (the parameter's type is a C API quirk: it is the struct's address).
    let rc = unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, usage.as_mut_ptr().cast()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: the struct is plain integers, zeroed above and filled in by the successful call.
    let usage = unsafe { usage.assume_init() };
    Some(ProcessMemory {
        resident: usage.ri_resident_size,
        footprint: Some(usage.ri_phys_footprint),
        // macOS has no separate private-bytes counter; the footprint is what the process owns.
        private: Some(usage.ri_phys_footprint),
    })
}

/// None: Linux reads `/proc/self/status` ([`crate::metrics::ProcessStats`]).
#[cfg(not(any(windows, target_os = "macos")))]
pub fn process_memory() -> Option<ProcessMemory> {
    None
}

/// What one [`trim`] call did and could measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trimmed {
    /// The allocator was asked to give memory back (false on musl and other platforms, where
    /// [`trim`] is a no-op).
    pub asked: bool,
    /// Bytes the allocator reports it released: macOS only (`malloc_zone_pressure_relief`'s
    /// answer). glibc's `malloc_trim` answers only "something / nothing" and `HeapCompact` the
    /// largest free block, neither of which is a released amount.
    pub released: Option<u64>,
    /// This process's resident memory before and after the call (working set on Windows, the
    /// resident size on macOS, `VmRSS` on Linux), when it can be read.
    pub resident_before: Option<u64>,
    pub resident_after: Option<u64>,
    /// macOS only: the physical footprint before and after (what Activity Monitor shows).
    pub footprint_before: Option<u64>,
    pub footprint_after: Option<u64>,
    /// Private bytes before and after ([`ProcessMemory::private`]; `RssAnon` on Linux): on
    /// Windows the figure that shows whether the trim lowered the commit, which the working set
    /// alone cannot.
    pub private_before: Option<u64>,
    pub private_after: Option<u64>,
}

/// Give freed heap memory back to the OS, once, on the calling thread (audit 2026-11, memgap-1):
/// Linux glibc `malloc_trim(0)` (also returns free pages in the middle of every arena), macOS
/// `malloc_zone_pressure_relief(NULL, 0)` (every zone), Windows `HeapCompact` on the process heap
/// only (the heap Rust std and the UCRT malloc of ONNX Runtime / OpenVINO use; other modules'
/// heaps may be `HEAP_NO_SERIALIZE` and are never touched; never `EmptyWorkingSet`, which lowers
/// no commit and makes the next detection fault the model back in). No-op elsewhere.
///
/// It recovers only what the allocator holds free: live runtime pools (ORT's CPU arena, OpenVINO
/// compiled models) count as in use. Cheap, but it takes the allocator's locks while it walks
/// them, so callers run it after a big release (a retired generation or worker), never per
/// request. Logs one debug line with the before / after resident memory.
pub fn trim() -> Trimmed {
    let before = crate::metrics::ProcessStats::read();
    let (asked, released) = trim_now();
    let after = crate::metrics::ProcessStats::read();
    let out = Trimmed {
        asked,
        released,
        resident_before: before.resident_memory_bytes,
        resident_after: after.resident_memory_bytes,
        footprint_before: before.memory_footprint_bytes,
        footprint_after: after.memory_footprint_bytes,
        private_before: before.private_memory_bytes,
        private_after: after.private_memory_bytes,
    };
    let mb = |b: Option<u64>| b.map_or_else(|| "?".to_string(), |b| format!("{:.1}", mib(b)));
    tracing::debug!(
        "memory trim: asked={asked} released_mb={} resident_mb={} -> {} private_mb={} -> {} \
         footprint_mb={} -> {}",
        mb(out.released),
        mb(out.resident_before),
        mb(out.resident_after),
        mb(out.private_before),
        mb(out.private_after),
        mb(out.footprint_before),
        mb(out.footprint_after),
    );
    out
}

/// Quiet time after the last [`trim_soon`] request before the trim runs: a burst of releases (a
/// generation's workers retiring one by one, the last sign-ins of a burst) becomes one trim.
pub const TRIM_QUIET: Duration = Duration::from_secs(2);
/// A trim runs at most this long after the first request of a burst, however long requests keep
/// coming (a steady stream must not postpone it forever).
pub const TRIM_MAX_DELAY: Duration = Duration::from_secs(15);
/// Least time between two trims: each takes the allocator's locks while it walks the heap, so a
/// caller that asks often (many small jobs) costs at most one walk per this interval.
pub const TRIM_MIN_GAP: Duration = Duration::from_secs(10);

/// Trims run by [`trim_soon`]'s thread so far (tests and the debug log).
static TRIMS_RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
struct TrimState {
    /// First and latest request of the pending burst; `None` = nothing pending.
    first: Option<Instant>,
    latest: Option<Instant>,
    reasons: Vec<&'static str>,
    /// When the previous trim ran.
    last: Option<Instant>,
    /// A `bop-trim` thread is alive (it exits once nothing is pending).
    thread: bool,
}

static TRIM: (Mutex<TrimState>, Condvar) = (
    Mutex::new(TrimState {
        first: None,
        latest: None,
        reasons: Vec::new(),
        last: None,
        thread: false,
    }),
    Condvar::new(),
);

/// When the pending burst's trim runs (pure): [`TRIM_QUIET`] after its latest request, at most
/// [`TRIM_MAX_DELAY`] after its first, and never sooner than [`TRIM_MIN_GAP`] after the last trim.
pub fn trim_due(first: Instant, latest: Instant, last: Option<Instant>) -> Instant {
    let quiet = (latest + TRIM_QUIET).min(first + TRIM_MAX_DELAY);
    last.map_or(quiet, |l| quiet.max(l + TRIM_MIN_GAP))
}

/// Ask for a [`trim`] soon, off the calling thread (audit 2026-11, phase 5 trim points). Returns at
/// once; requests close together become one trim ([`trim_due`]). For callers that just released a
/// lot (a retired worker or generation, a finished job, benchmark or export, the end of a sign-in
/// burst). `reason` names the caller in the debug log. The `bop-trim` thread lives only while a
/// trim is pending; a failed thread spawn skips that trim (logged).
pub fn trim_soon(reason: &'static str) {
    let (lock, wake) = &TRIM;
    let mut s = lock.lock_recover();
    let now = Instant::now();
    s.first.get_or_insert(now);
    s.latest = Some(now);
    if !s.reasons.contains(&reason) {
        s.reasons.push(reason);
    }
    if s.thread {
        wake.notify_all();
        return;
    }
    s.thread = true;
    drop(s);
    let spawned = std::thread::Builder::new()
        .name("bop-trim".into())
        .spawn(trim_thread);
    if let Err(e) = spawned {
        tracing::debug!("memory trim skipped: could not start its thread ({e})");
        let mut s = lock.lock_recover();
        s.thread = false;
        s.first = None;
        s.latest = None;
        s.reasons.clear();
    }
}

fn trim_thread() {
    let (lock, wake) = &TRIM;
    let mut s = lock.lock_recover();
    loop {
        let (Some(first), Some(latest)) = (s.first, s.latest) else {
            s.thread = false;
            return;
        };
        let due = trim_due(first, latest, s.last);
        let now = Instant::now();
        if now < due {
            s = wake
                .wait_timeout(s, due - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
            continue;
        }
        let reasons = std::mem::take(&mut s.reasons);
        s.first = None;
        s.latest = None;
        drop(s);
        tracing::debug!("memory trim for: {}", reasons.join(", "));
        let _ = trim();
        TRIMS_RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        s = lock.lock_recover();
        s.last = Some(Instant::now());
    }
}

/// How many trims [`trim_soon`] has run in this process.
pub fn trims_run() -> u64 {
    TRIMS_RUN.load(std::sync::atomic::Ordering::Relaxed)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 20)
}

/// glibc malloc arenas [`tune_allocator`] allows when the environment does not say (the systemd
/// unit and the Docker image have set `MALLOC_ARENA_MAX=2` since 0.2): glibc otherwise gives each
/// allocating thread its own arena, up to 8 per core, and the HTTP, worker, prep, collector and
/// runtime threads all touch image-sized buffers, so a long run leaves many fragmented arenas
/// that are rarely given back and resident memory creeps up for days. Two keep that bounded for
/// a little allocator contention.
pub const ARENA_MAX: i32 = 2;

/// The fixed glibc mmap threshold [`tune_allocator`] sets when the environment does not say:
/// 8 MiB. Blocks at least this large are mmapped and go back to the OS when freed.
///
/// glibc's threshold is dynamic by default: it starts at 128 KiB and rises to the size of every
/// mmapped block freed, up to 32 MiB, so after the first 4K frame (24.9 MB decoded) or 1280-input
/// tensor (19.7 MB) every later buffer of that size is served from an arena and stays there after
/// a burst (and the trim threshold follows to twice that). Fixing it also stops that climb and
/// keeps the trim threshold at 128 KiB. 8 MiB sits above every per-request buffer of a 640 model
/// (the 4.9 MB tensor, a 1080p frame's 6.2 MB, a 2.8 MB output), so the hot path pays no
/// mmap / munmap and ~1,200 zeroed page faults per buffer; frame-sized tensors are pooled
/// ([`crate::prep::TensorPool`]) and the decode buffer is reused per thread, so what goes to mmap
/// is the rare big one-off (a 1440p or 4K frame that is kept, a benchmark image) that should not
/// pin heap after it is freed.
pub const MMAP_THRESHOLD: i32 = 8 << 20;

/// The GLIBC_TUNABLES names of the two settings (`name=value` entries separated by `:`).
const ARENA_TUNABLE: &str = "glibc.malloc.arena_max";
const MMAP_TUNABLE: &str = "glibc.malloc.mmap_threshold";

/// What [`tune_allocator`] sets (`None`: left as the environment chose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocatorPlan {
    /// `mallopt(M_ARENA_MAX, ..)`.
    pub arena_max: Option<i32>,
    /// `mallopt(M_MMAP_THRESHOLD, ..)`.
    pub mmap_threshold: Option<i32>,
}

/// What to set given the environment `var` reads (pure, every OS): [`ARENA_MAX`] unless
/// `MALLOC_ARENA_MAX` is set or `GLIBC_TUNABLES` names `glibc.malloc.arena_max`; [`MMAP_THRESHOLD`]
/// unless `MALLOC_MMAP_THRESHOLD_` is set or `GLIBC_TUNABLES` names `glibc.malloc.mmap_threshold`.
/// A value set by the user (any value: glibc has already applied or rejected it) always wins.
pub fn allocator_plan(var: impl Fn(&str) -> Option<std::ffi::OsString>) -> AllocatorPlan {
    let tunables = var("GLIBC_TUNABLES");
    let tunables = tunables.as_ref().map(|t| t.to_string_lossy());
    let tuned = |name: &str| {
        tunables.as_deref().is_some_and(|t| {
            t.split(':')
                .any(|entry| entry.split('=').next().is_some_and(|n| n.trim() == name))
        })
    };
    let unset = |env: &str, tunable: &str| var(env).is_none() && !tuned(tunable);
    AllocatorPlan {
        arena_max: unset("MALLOC_ARENA_MAX", ARENA_TUNABLE).then_some(ARENA_MAX),
        mmap_threshold: unset("MALLOC_MMAP_THRESHOLD_", MMAP_TUNABLE).then_some(MMAP_THRESHOLD),
    }
}

/// Linux glibc: apply [`allocator_plan`] of this process's environment with `mallopt` (audit
/// 2026-11, memgap-3 / platform-16), so a tarball run, another supervisor and every CLI command get
/// what the systemd unit and the Docker image set. Call it first thing in `main`, after
/// `panic::install()` and before any thread starts: an arena cap set later does not bound arenas
/// already made. `mallopt` does not survive `exec`, so child processes keep their own defaults.
/// No-op elsewhere (macOS and Windows have no per-thread arenas of this kind).
pub fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let plan = allocator_plan(|k| std::env::var_os(k));
        if let Some(n) = plan.arena_max {
            // SAFETY: mallopt takes glibc's own locks; M_ARENA_MAX with a positive count is a
            // documented parameter, and a refused value (return 0) leaves glibc's default.
            let _ = unsafe { libc::mallopt(libc::M_ARENA_MAX, n) };
        }
        if let Some(n) = plan.mmap_threshold {
            // SAFETY: as above; M_MMAP_THRESHOLD with a value under glibc's 32 MiB maximum.
            let _ = unsafe { libc::mallopt(libc::M_MMAP_THRESHOLD, n) };
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_now() -> (bool, Option<u64>) {
    // SAFETY: malloc_trim takes glibc's arena locks itself and is safe to call from any thread;
    // 0 = keep no extra padding at the top of the main heap.
    let _ = unsafe { libc::malloc_trim(0) };
    (true, None)
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    /// libsystem_malloc (macOS 10.7+): ask `zone` (null = every zone) to release free memory,
    /// `goal` bytes (0 = as much as possible); returns the bytes released.
    fn malloc_zone_pressure_relief(
        zone: *mut libc::malloc_zone_t,
        goal: libc::size_t,
    ) -> libc::size_t;
}

#[cfg(target_os = "macos")]
fn trim_now() -> (bool, Option<u64>) {
    // SAFETY: a null zone means "every registered zone"; the allocator takes its own locks.
    let released = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    (true, u64::try_from(released).ok())
}

#[cfg(windows)]
fn trim_now() -> (bool, Option<u64>) {
    use windows::Win32::System::Memory::{GetProcessHeap, HEAP_FLAGS, HeapCompact};
    // SAFETY: GetProcessHeap has no preconditions; the process heap lives as long as the process.
    let Ok(heap) = (unsafe { GetProcessHeap() }) else {
        return (false, None);
    };
    // SAFETY: the process heap is serialized (no HEAP_NO_SERIALIZE), so HeapCompact may run
    // beside other threads' allocations; it returns the largest free block (not a released size).
    let _ = unsafe { HeapCompact(heap, HEAP_FLAGS(0)) };
    (true, None)
}

#[cfg(not(any(
    all(target_os = "linux", target_env = "gnu"),
    target_os = "macos",
    windows
)))]
fn trim_now() -> (bool, Option<u64>) {
    (false, None)
}

/// One `GlobalMemoryStatusEx` call; None when it fails.
#[cfg(windows)]
fn status() -> Option<windows::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()).ok()?,
        ..MEMORYSTATUSEX::default()
    };
    // SAFETY: `status` is a live, writable MEMORYSTATUSEX with `dwLength` set to its size, as
    // the API requires; the call only writes into it for its duration.
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(status)
}

/// Total physical memory in bytes as reported by the OS (`GlobalMemoryStatusEx` on Windows);
/// `None` on other platforms or when the call fails.
#[cfg(windows)]
pub fn total_physical_bytes() -> Option<u64> {
    Some(status()?.ullTotalPhys).filter(|b| *b > 0)
}

/// Total physical memory in bytes as reported by the OS (`GlobalMemoryStatusEx` on Windows);
/// `None` on other platforms or when the call fails.
#[cfg(not(windows))]
pub fn total_physical_bytes() -> Option<u64> {
    None
}

/// Installed and available physical memory (`GlobalMemoryStatusEx` on Windows); `None` on other
/// platforms or when the call fails.
#[cfg(windows)]
pub fn physical_bytes() -> Option<Physical> {
    let s = status()?;
    Some(Physical {
        total: s.ullTotalPhys,
        available: s.ullAvailPhys,
    })
    .filter(|p| p.total > 0)
}

/// Installed and available physical memory (`GlobalMemoryStatusEx` on Windows); `None` on other
/// platforms or when the call fails.
#[cfg(not(windows))]
pub fn physical_bytes() -> Option<Physical> {
    None
}

/// The commit limit and the commit still available now (`GlobalMemoryStatusEx` on Windows);
/// `None` on other platforms (Linux overcommits and macOS grows its swap, so there is no fixed
/// limit to plan against) or when the call fails.
#[cfg(windows)]
pub fn commit_bytes() -> Option<Commit> {
    let s = status()?;
    Some(Commit {
        limit: s.ullTotalPageFile,
        available: s.ullAvailPageFile,
    })
    .filter(|c| c.limit > 0)
}

/// The commit limit and the commit still available now (`GlobalMemoryStatusEx` on Windows);
/// `None` on other platforms (Linux overcommits and macOS grows its swap, so there is no fixed
/// limit to plan against) or when the call fails.
#[cfg(not(windows))]
pub fn commit_bytes() -> Option<Commit> {
    None
}

/// The system's page-in rate, pages read from disk per second because a process touched memory
/// that was not in RAM (hard faults): what a box short of RAM does instead of failing. Each
/// [`PageIns::rate`] is the average since the previous call (or since [`PageIns::open`]).
///
/// Windows: the PDH counter `\Memory\Pages Input/sec` (English name, so a localized Windows
/// finds it too), the figure Resource Monitor's "Hard Faults/sec" is close to. Linux:
/// `pgmajfault` of `/proc/vmstat` ([`parse_vmstat_majfault`]; major faults, which read a page
/// from disk or swap). Elsewhere none: [`PageIns::open`] is None. Owned by one thread (the PDH
/// handles are not `Send`).
pub struct PageIns {
    #[cfg(windows)]
    pdh: super::pdh::PdhQuery,
    #[cfg(target_os = "linux")]
    last: (u64, std::time::Instant),
}

impl std::fmt::Debug for PageIns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PageIns").finish_non_exhaustive()
    }
}

#[cfg(windows)]
impl PageIns {
    /// Opens the counter and takes its first reading; None when PDH refuses (a broken
    /// performance counter registry).
    pub fn open() -> Option<Self> {
        // SAFETY: a NUL-terminated wide string literal.
        let pdh =
            unsafe { super::pdh::PdhQuery::open(windows::core::w!(r"\Memory\Pages Input/sec")) }?;
        Some(Self { pdh })
    }

    /// Pages read in per second since the last call; None when a reading fails.
    pub fn rate(&mut self) -> Option<f64> {
        use windows::Win32::System::Performance::{
            PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE,
            PdhGetFormattedCounterValue,
        };
        if !self.pdh.collect() {
            return None;
        }
        let mut value = PDH_FMT_COUNTERVALUE::default();
        // SAFETY: the counter belongs to the open query; `value` is a live out-parameter
        // written only during the call; the type out-parameter is not asked for.
        let rc = unsafe {
            PdhGetFormattedCounterValue(self.pdh.counter(), PDH_FMT_DOUBLE, None, &mut value)
        };
        if rc != 0 || !matches!(value.CStatus, PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA) {
            return None;
        }
        // SAFETY: PDH_FMT_DOUBLE asked for the `doubleValue` member, which the call filled.
        let v = unsafe { value.Anonymous.doubleValue };
        (v.is_finite() && v >= 0.0).then_some(v)
    }
}

#[cfg(target_os = "linux")]
impl PageIns {
    /// Takes the first reading of `/proc/vmstat`; None when it cannot be read.
    pub fn open() -> Option<Self> {
        let n = read_majfault()?;
        Some(Self {
            last: (n, std::time::Instant::now()),
        })
    }

    /// Major faults per second since the last call; None when a reading fails.
    pub fn rate(&mut self) -> Option<f64> {
        let n = read_majfault()?;
        let now = std::time::Instant::now();
        let (before, at) = std::mem::replace(&mut self.last, (n, now));
        let secs = now.duration_since(at).as_secs_f64();
        (secs > 0.0).then(|| n.saturating_sub(before) as f64 / secs)
    }
}

#[cfg(target_os = "linux")]
fn read_majfault() -> Option<u64> {
    parse_vmstat_majfault(&std::fs::read_to_string("/proc/vmstat").ok()?)
}

#[cfg(not(any(windows, target_os = "linux")))]
impl PageIns {
    /// None: no page-in counter is read on this platform.
    pub fn open() -> Option<Self> {
        None
    }

    /// None (never opened here).
    pub fn rate(&mut self) -> Option<f64> {
        None
    }
}

/// `pgmajfault` of `/proc/vmstat` text (pure; `<name> <count>` lines).
pub fn parse_vmstat_majfault(text: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(' ')?;
        (k == "pgmajfault").then(|| v.trim().parse().ok()).flatten()
    })
}

#[cfg(test)]
mod tests;
