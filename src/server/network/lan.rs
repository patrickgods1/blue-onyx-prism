//! The live side of the network rule: this machine's interfaces and default gateways, read
//! through `netdev` into a [`Lan`] snapshot that the accept loop and the router read without
//! waiting ([`NetworkState::snapshot`], one atomic load).
//!
//! - Read first when the process starts ([`NetworkState::system`], first thing in the runner, so
//!   a slow first read overlaps the rest of the start; [`NetworkState::system_ready`] waits for
//!   it before the router serves, up to [`FIRST_READ_WAIT`] from the start, and fails closed
//!   past it), then by the same thread, `bop-lan`, every [`REFRESH_EVERY`]: a service that
//!   started before DHCP gave it an address, an adapter added later (a VPN, Hyper-V, WSL,
//!   Docker) and IPv6 temporary addresses all show up without a restart. Adapters that are down
//!   count for nothing; a read that panics keeps the last table and the thread.
//! - A refusal a fresh read could change (`network::reread_could_help`: a private, unique-local
//!   or link-local peer, never a gateway; at the detection API a peer's first refusal) wakes that
//!   thread ([`NetworkState::kick`]), so a client refused because the table was stale gets in on
//!   its next try. Kicking only cancels a token; the read itself never runs on the accept or
//!   request path: on Windows `netdev` may call `SendARP` for a gateway missing from the
//!   neighbour cache, which blocks (about 3 s). Reads are at least [`MIN_REFRESH_GAP`] apart, so
//!   a scanner that is refused on every connection costs one read per gap.
//! - `BOP_IN_CONTAINER=1` (set by `deploy/docker-entrypoint.sh`) is read once, with the first
//!   table ([`Lan::container`]).
//! - The thread waits with [`crate::sync::nap`] on a per-cycle child of the state's stop token,
//!   which [`NetworkState::kick`] cancels; dropping the state (tests) ends the thread.
//!
//! The detection API's refused peers ([`super::clients::Refusals`]) live here too: one handle per
//! process, shared by every generation (`server::ProcessParts`).

use super::{Interface, Lan};
use crate::logthrottle::Throttle;
use crate::sync::LockExt;
use arc_swap::ArcSwap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

/// How often the table is read again without a refusal asking for it.
pub(crate) const REFRESH_EVERY: Duration = Duration::from_secs(30);

/// Shortest time between two reads, however often refusals kick.
pub(crate) const MIN_REFRESH_GAP: Duration = Duration::from_secs(5);

/// Longest the process start waits for the first read of the adapters. Measured on a Windows 11
/// box with Hyper-V / WSL adapters: 5.4 s for the first read of a process (later reads 80-125
/// ms); `netdev` may also block in `SendARP` for a gateway missing from the neighbour cache. A
/// read past this leaves the rule closed (loopback, link-local, `allowed_networks`) until it
/// lands.
pub(crate) const FIRST_READ_WAIT: Duration = Duration::from_secs(10);

/// Environment variable naming a container run (`deploy/docker-entrypoint.sh` sets it to `1`).
pub(crate) const IN_CONTAINER_ENV: &str = "BOP_IN_CONTAINER";

/// Where a [`NetworkState`] reads its tables.
type Source = Box<dyn Fn() -> Lan + Send + Sync>;

/// The current [`Lan`] snapshot, its refresher and the detection API's refused peers.
pub(crate) struct NetworkState {
    snapshot: ArcSwap<Lan>,
    /// Cancelled by [`Self::kick`]; the refresher naps on it and replaces it each cycle.
    kick: Mutex<CancellationToken>,
    /// Ends the refresher (cancelled on drop; never for the process-wide state).
    stop: CancellationToken,
    /// Cancelled once the refresher's first read ended ([`NetworkState::wait_first_read`]).
    first_read: CancellationToken,
    /// The detection API's refused peers, for the Home page.
    pub(crate) detection: super::clients::Refusals,
}

impl std::fmt::Debug for NetworkState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkState")
            .field("snapshot", &self.snapshot.load())
            .finish_non_exhaustive()
    }
}

impl Drop for NetworkState {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

impl NetworkState {
    /// The process's state: the first call reads `BOP_IN_CONTAINER` and starts the `bop-lan`
    /// refresher, whose first read runs while the rest of the start goes on (the runner calls
    /// this first thing, `server::start_network`); later calls share it. Never waits:
    /// [`Self::system_ready`] does.
    pub(crate) fn system() -> Arc<Self> {
        system_slot().0.clone()
    }

    /// [`Self::system`] once its first read landed, waiting up to [`FIRST_READ_WAIT`] counted
    /// from its start (called before the router serves). The first call logs the table, or that
    /// the read is slow: until it lands the rule is closed (loopback, link-local and
    /// `allowed_networks` only; in a container the private ranges) and it is used the moment it
    /// lands.
    pub(crate) fn system_ready() -> Arc<Self> {
        static LOGGED: OnceLock<()> = OnceLock::new();
        let (state, started) = system_slot();
        let landed = state.wait_first_read(*started + FIRST_READ_WAIT);
        LOGGED.get_or_init(|| {
            let lan = state.snapshot();
            if landed {
                info!(
                    subnets = ?lan.subnets,
                    gateways = ?lan.gateways,
                    container = lan.container,
                    since_start_ms = started.elapsed().as_millis(),
                    "local network: answering loopback, link-local and these subnets, \
                     refusing these default gateways"
                );
            } else {
                warn!(
                    since_start_ms = started.elapsed().as_millis(),
                    "reading the network adapters is slow; until it finishes only this \
                     machine (loopback), link-local addresses and allowed_networks are \
                     answered. It is used as soon as it ends (logged as \"local network \
                     changed\"); if it never does, check the network adapters' drivers"
                );
            }
        });
        state.clone()
    }

    /// A state read from `source` by a refresher that reads again only when kicked, with no gap
    /// (router tests of the refusal's re-read).
    #[cfg(test)]
    pub(crate) fn from_source(source: impl Fn() -> Lan + Send + Sync + 'static) -> Arc<Self> {
        Self::spawn(
            Box::new(source),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::from_secs(10),
        )
    }

    /// A state that never changes (tests and `AppState::new`): no thread, a kick does nothing.
    pub(crate) fn fixed(lan: Lan) -> Arc<Self> {
        let state = Self::new(lan);
        state.first_read.cancel();
        Arc::new(state)
    }

    fn new(lan: Lan) -> Self {
        let stop = CancellationToken::new();
        Self {
            snapshot: ArcSwap::from_pointee(lan),
            kick: Mutex::new(stop.child_token()),
            first_read: CancellationToken::new(),
            stop,
            detection: super::clients::Refusals::default(),
        }
    }

    /// A state whose table comes from `source`, read by a refresher thread at once, then every
    /// `every` or on a kick, reads at least `gap` apart. Waits up to `wait` for the first read;
    /// until it lands the table is empty (`container` kept).
    fn spawn(
        source: Source,
        container: bool,
        every: Duration,
        gap: Duration,
        wait: Duration,
    ) -> Arc<Self> {
        let state = Arc::new(Self::new(Lan {
            container,
            ..Lan::default()
        }));
        let weak = Arc::downgrade(&state);
        let stop = state.stop.clone();
        let spawned = std::thread::Builder::new()
            .name("bop-lan".into())
            .spawn(move || refresh_loop(&weak, &source, &stop, every, gap));
        match spawned {
            Ok(_) => {
                crate::sync::nap(wait, &state.first_read);
            }
            Err(e) => warn!(
                error = %e,
                "could not start the thread that reads the network adapters; only this machine \
                 (loopback), link-local addresses and allowed_networks are answered until the \
                 service restarts"
            ),
        }
        state
    }

    /// The current snapshot (one atomic load, never waits).
    pub(crate) fn snapshot(&self) -> Arc<Lan> {
        self.snapshot.load_full()
    }

    /// Wait until the first read landed or `deadline` passed (never past it); true when it
    /// landed.
    pub(crate) fn wait_first_read(&self, deadline: Instant) -> bool {
        let left = deadline.saturating_duration_since(Instant::now());
        crate::sync::nap(left, &self.first_read);
        self.first_read.is_cancelled()
    }

    /// Ask the refresher for a fresh read (a peer was refused). Never blocks on the read.
    pub(crate) fn kick(&self) {
        self.kick.lock_recover().cancel();
    }

    /// Replace the snapshot; true when it changed. Each adapter subnet newly left out of the rule
    /// ([`Lan::skipped`]) is logged once, with the `allowed_networks` entry that adds it.
    fn store(&self, lan: Lan) -> bool {
        let old = self.snapshot.load_full();
        if *old == lan {
            return false;
        }
        for net in lan.skipped.iter().filter(|n| !old.skipped.contains(n)) {
            info!(
                subnet = %net,
                "not answering the subnet {net} of a network adapter: it is no private range \
                 (RFC 1918 or IPv6 unique-local), so others may share it (a bridge-mode modem, a \
                 VPS, a VPN in a public or CGNAT range); only this machine's own address on it \
                 is answered. If it is a network of your own and allowed_networks does not list \
                 it yet, add \"{net}\" to allowed_networks in the config file \
                 (\"allowed_networks\": [\"{net}\"] when it is empty)"
            );
        }
        self.snapshot.store(Arc::new(lan));
        true
    }
}

/// The process-wide state and when it started ([`NetworkState::system`]).
fn system_slot() -> &'static (Arc<NetworkState>, Instant) {
    static SYSTEM: OnceLock<(Arc<NetworkState>, Instant)> = OnceLock::new();
    SYSTEM.get_or_init(|| {
        let container = std::env::var(IN_CONTAINER_ENV).is_ok_and(|v| v.trim() == "1");
        let started = Instant::now();
        let state = NetworkState::spawn(
            Box::new(move || read_system(container)),
            container,
            REFRESH_EVERY,
            MIN_REFRESH_GAP,
            Duration::ZERO,
        );
        (state, started)
    })
}

/// The ERROR lines of reads that panicked.
static READ_PANICS: Throttle = Throttle::new(Duration::from_secs(60));

/// One read of `source`; None when it panicked (logged, throttled), so the caller keeps the last
/// table and the refresher lives on.
fn read_guarded(source: &Source) -> Option<Lan> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(source)) {
        Ok(lan) => Some(lan),
        Err(_) => {
            if let Some(dropped) = READ_PANICS.allow_now() {
                error!(
                    dropped,
                    "reading the network adapters failed (a panic while listing them, logged just \
                     before this line); the last table is kept and the read is tried again in \
                     {} s or on the next refusal. If this repeats, update the network adapters' \
                     drivers and report it with `blue-onyx-prism diagnostics`",
                    REFRESH_EVERY.as_secs()
                );
            }
            None
        }
    }
}

/// The refresher: the first read at once (then `first_read` is cancelled, also when it failed),
/// then nap until the period ends or a kick, keep [`MIN_REFRESH_GAP`], read, store. The kick
/// token is renewed before the read, so a kick during it asks for one more. A read that panics
/// keeps the last table ([`read_guarded`]).
fn refresh_loop(
    weak: &Weak<NetworkState>,
    source: &Source,
    stop: &CancellationToken,
    every: Duration,
    gap: Duration,
) {
    let first = read_guarded(source);
    let mut last = Instant::now();
    match weak.upgrade() {
        Some(s) => {
            if let Some(lan) = first {
                s.store(lan);
            }
            s.first_read.cancel();
        }
        None => return,
    }
    loop {
        let Some(token) = weak.upgrade().map(|s| s.kick.lock_recover().clone()) else {
            return;
        };
        crate::sync::nap(every, &token);
        if stop.is_cancelled() {
            return;
        }
        if let Some(wait) = gap.checked_sub(last.elapsed())
            && !crate::sync::nap(wait, stop)
        {
            return;
        }
        match weak.upgrade() {
            Some(s) => *s.kick.lock_recover() = stop.child_token(),
            None => return,
        }
        let read = read_guarded(source);
        last = Instant::now();
        let Some(lan) = read else {
            continue;
        };
        let Some(state) = weak.upgrade() else {
            return;
        };
        let (subnets, gateways) = (lan.subnets.clone(), lan.gateways.clone());
        if state.store(lan) {
            info!(
                subnets = ?subnets,
                gateways = ?gateways,
                "local network changed (a network adapter, address or default gateway)"
            );
        }
    }
}

/// The table of `adapters` (`(up, interface)`): an adapter that is down counts for nothing (the
/// OS may still list its address and subnet after it stopped reporting its gateway).
fn table(adapters: impl IntoIterator<Item = (bool, Interface)>, container: bool) -> Lan {
    let list: Vec<Interface> = adapters
        .into_iter()
        .filter_map(|(up, i)| up.then_some(i))
        .collect();
    Lan::from_interfaces(&list, container)
}

/// This machine's table through `netdev`: every interface's addresses with their prefix and its
/// default gateways (all of them, IPv4 and IPv6; `netdev::get_default_gateway` names only one).
fn read_system(container: bool) -> Lan {
    let adapters = netdev::get_interfaces().into_iter().map(|i| {
        let up = i.is_up();
        let iface = Interface {
            addrs: i
                .ipv4
                .iter()
                .map(|n| ipnet::IpNet::V4(*n))
                .chain(i.ipv6.iter().map(|n| ipnet::IpNet::V6(*n)))
                .collect(),
            gateways: i
                .gateway
                .map(|g| {
                    g.ipv4
                        .into_iter()
                        .map(IpAddr::V4)
                        .chain(g.ipv6.into_iter().map(IpAddr::V6))
                        .collect()
                })
                .unwrap_or_default(),
        };
        (up, iface)
    });
    table(adapters, container)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn lan_with(subnet: &str) -> Lan {
        Lan::from_interfaces(
            &[Interface {
                addrs: vec![subnet.parse().unwrap()],
                gateways: Vec::new(),
            }],
            false,
        )
    }

    /// Wait (bounded) until `f` holds.
    fn eventually(what: &str, f: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !f() {
            assert!(Instant::now() < end, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// An adapter that appears after start: a kick (a refusal) makes the refresher read again
    /// long before its period, and the next snapshot has the new subnet.
    #[test]
    fn a_kick_reads_the_table_again() {
        let reads = Arc::new(AtomicUsize::new(0));
        let r = reads.clone();
        let state = NetworkState::spawn(
            Box::new(move || {
                if r.fetch_add(1, Ordering::SeqCst) == 0 {
                    lan_with("192.168.1.10/24")
                } else {
                    lan_with("10.50.0.2/24")
                }
            }),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::from_secs(10),
        );
        let ip: IpAddr = "10.50.0.7".parse().unwrap();
        assert!(!super::super::allowed(ip, &[], &state.snapshot()));
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        state.kick();
        eventually("the second read", || {
            super::super::allowed(ip, &[], &state.snapshot())
        });
        assert_eq!(reads.load(Ordering::SeqCst), 2);
    }

    /// A first read slower than the start waits for: the rule stays closed (loopback only) and
    /// opens the moment the read lands.
    #[test]
    fn a_slow_first_read_fails_closed_until_it_lands() {
        let release = CancellationToken::new();
        let r = release.clone();
        let started = Instant::now();
        let state = NetworkState::spawn(
            Box::new(move || {
                crate::sync::nap(Duration::from_secs(30), &r);
                lan_with("192.168.1.10/24")
            }),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::from_millis(50),
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        let peer: IpAddr = "192.168.1.20".parse().unwrap();
        let me: IpAddr = "127.0.0.1".parse().unwrap();
        assert!(!super::super::allowed(peer, &[], &state.snapshot()));
        assert!(super::super::allowed(me, &[], &state.snapshot()));
        release.cancel();
        eventually("the first read", || {
            super::super::allowed(peer, &[], &state.snapshot())
        });
    }

    /// A start waits for a first read that takes a moment (up to the bound), so the first
    /// clients after a start see the real table.
    #[test]
    fn the_start_waits_for_the_first_read() {
        let state = NetworkState::spawn(
            Box::new(|| {
                std::thread::sleep(Duration::from_millis(200));
                lan_with("192.168.1.10/24")
            }),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::from_secs(10),
        );
        let peer: IpAddr = "192.168.1.20".parse().unwrap();
        assert!(super::super::allowed(peer, &[], &state.snapshot()));
    }

    /// A down adapter (cable out, VPN disconnected, Wi-Fi off) counts for nothing: the OS may
    /// still list its address and subnet after it stopped reporting its gateway.
    #[test]
    fn a_down_adapter_counts_for_nothing() {
        let iface = |addr: &str, gw: &str| Interface {
            addrs: vec![addr.parse().unwrap()],
            gateways: vec![gw.parse().unwrap()],
        };
        let lan = table(
            [
                (true, iface("192.168.1.10/24", "192.168.1.1")),
                (false, iface("10.50.0.2/24", "10.50.0.1")),
                (true, iface("127.0.0.1/8", "0.0.0.0")),
            ],
            false,
        );
        let ip = |s: &str| -> IpAddr { s.parse().unwrap() };
        assert!(super::super::allowed(ip("192.168.1.20"), &[], &lan));
        assert!(super::super::allowed(ip("127.0.0.1"), &[], &lan));
        for a in ["10.50.0.7", "10.50.0.2"] {
            assert!(!super::super::allowed(ip(a), &[], &lan), "{a}");
        }
        assert_eq!(lan.gateways, vec![ip("192.168.1.1")]);
    }

    /// A read that panics (a driver returning something the crate did not expect) keeps the
    /// last table and the refresher: the next read is used.
    #[test]
    fn a_panicking_read_keeps_the_last_table_and_the_thread() {
        let reads = Arc::new(AtomicUsize::new(0));
        let r = reads.clone();
        let state = NetworkState::spawn(
            Box::new(move || match r.fetch_add(1, Ordering::SeqCst) {
                0 => lan_with("192.168.1.10/24"),
                1 => panic!("a broken adapter table"),
                _ => lan_with("10.50.0.2/24"),
            }),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::from_secs(10),
        );
        let peer = |s: &str| -> IpAddr { s.parse().unwrap() };
        state.kick();
        eventually("the panicking read", || reads.load(Ordering::SeqCst) >= 2);
        assert!(super::super::allowed(
            peer("192.168.1.20"),
            &[],
            &state.snapshot()
        ));
        eventually("the read after it", || {
            state.kick();
            super::super::allowed(peer("10.50.0.7"), &[], &state.snapshot())
        });
    }

    /// The process's state starts reading at once and waits later, so a slow first read
    /// overlaps the rest of the start; the wait is bounded by a deadline from the start.
    #[test]
    fn the_first_read_overlaps_the_start() {
        let release = CancellationToken::new();
        let r = release.clone();
        let started = Instant::now();
        let state = NetworkState::spawn(
            Box::new(move || {
                crate::sync::nap(Duration::from_secs(30), &r);
                lan_with("192.168.1.10/24")
            }),
            false,
            Duration::from_secs(3600),
            Duration::ZERO,
            Duration::ZERO,
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        // A deadline already past: no wait.
        let t = Instant::now();
        assert!(!state.wait_first_read(Instant::now()));
        assert!(t.elapsed() < Duration::from_secs(5));
        release.cancel();
        assert!(state.wait_first_read(Instant::now() + Duration::from_secs(10)));
        let peer: IpAddr = "192.168.1.20".parse().unwrap();
        assert!(super::super::allowed(peer, &[], &state.snapshot()));
    }

    /// Kicks closer than the gap cost one read per gap, not one per kick.
    #[test]
    fn kicks_are_throttled_by_the_gap() {
        let reads = Arc::new(AtomicUsize::new(0));
        let r = reads.clone();
        let state = NetworkState::spawn(
            Box::new(move || {
                r.fetch_add(1, Ordering::SeqCst);
                Lan::default()
            }),
            false,
            Duration::from_secs(3600),
            Duration::from_millis(400),
            Duration::from_secs(10),
        );
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(300) {
            state.kick();
            std::thread::sleep(Duration::from_millis(2));
        }
        // The start's read, then at most one more inside the first gap.
        assert!(reads.load(Ordering::SeqCst) <= 2, "{reads:?}");
        eventually("a read after the gap", || reads.load(Ordering::SeqCst) >= 2);
    }

    /// Dropping the state ends its thread (a test's state does not leak a refresher).
    #[test]
    fn dropping_the_state_ends_the_refresher() {
        let reads = Arc::new(AtomicUsize::new(0));
        let r = reads.clone();
        let state = NetworkState::spawn(
            Box::new(move || {
                r.fetch_add(1, Ordering::SeqCst);
                Lan::default()
            }),
            false,
            Duration::from_millis(20),
            Duration::ZERO,
            Duration::from_secs(10),
        );
        eventually("a periodic read", || reads.load(Ordering::SeqCst) >= 2);
        drop(state);
        std::thread::sleep(Duration::from_millis(100));
        let n = reads.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(200));
        assert!(reads.load(Ordering::SeqCst) <= n + 1);
    }

    /// This machine's table, printed with how long the read took (run by hand:
    /// `cargo test read_this_machine -- --ignored --nocapture`).
    #[test]
    #[ignore = "reads this machine's adapters; prints them"]
    fn read_this_machine() {
        for _ in 0..3 {
            let t = Instant::now();
            let lan = read_system(false);
            eprintln!("read in {:?}: {lan:#?}", t.elapsed());
        }
    }
}
