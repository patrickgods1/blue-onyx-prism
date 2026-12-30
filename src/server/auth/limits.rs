//! How many sign-in attempts may be made: the limit per address ([`FailureLimit`]), and the
//! password-hashing permits with each address's share of them ([`Logins`]).
//!
//! - **Per address** ([`FailureLimit`]): at most [`MAX_FAILURES`] wrong attempts a [`WINDOW`],
//!   then 429 with `Retry-After`; an IPv6 /64 whose failures come from [`NET_MIN_ADDRESSES`]
//!   addresses or more also meets [`NET_MAX_FAILURES`] (passwords and setup codes only). A
//!   password or setup-code attempt reserves its slot under the lock *before* hashing ([`FailureLimit::reserve`]) and gets it back on
//!   success, so concurrent guesses cannot pass the limit. Bearer failures count in a bucket of
//!   their own (`AppState::admin_failures`, per address only), so a misconfigured scraper never
//!   blocks a person's sign-in from the same address.
//! - **Hashing** takes a permit of the process's semaphore ([`Logins::hashing`]) within
//!   [`HASH_WAIT`], else 503 with `Retry-After`, and runs on the blocking pool. One address
//!   holds or waits for at most all permits but one ([`Logins::per_address`]; one more of it
//!   waits for its turn within the same [`HASH_WAIT`], then the same 503), so it cannot take
//!   every slot from everyone else.

use crate::accounts::password;
use crate::sync::LockExt;
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::AtomicU64;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Wrong attempts one address may make in [`WINDOW`] (per bucket).
pub(crate) const MAX_FAILURES: usize = 5;
/// Wrong passwords and setup codes all addresses of one IPv6 /64 together may make in [`WINDOW`],
/// counted only once [`NET_MIN_ADDRESSES`] of its addresses are among them (see [`FailureLimit`]).
pub(crate) const NET_MAX_FAILURES: usize = 10;
/// Distinct addresses of one IPv6 /64 among its recent failures before [`NET_MAX_FAILURES`]
/// applies. One host that picks a new address of its prefix for every guess (privacy addresses,
/// any of 2^64) shows up as many addresses at once; a LAN's hosts each mistyping a password
/// within the same minute, four of them, practically never. Below it the /64 adds nothing to
/// the per-address limit, so one host at its limit never blocks its neighbours.
pub(crate) const NET_MIN_ADDRESSES: usize = 4;
/// Failures the /64 tier keeps per /64: one more than [`NET_MIN_ADDRESSES`] - 1 addresses can
/// make at [`MAX_FAILURES`] each, so the kept failures of a window always show the fourth
/// address. Keeping only [`NET_MAX_FAILURES`] would let a host rotate in runs of five (A x5,
/// B x5, C x5, ...): no ten kept failures would ever come from four addresses.
pub(crate) const NET_RETAIN: usize = (NET_MIN_ADDRESSES - 1) * MAX_FAILURES + 1;
const _: () =
    assert!(NET_RETAIN > (NET_MIN_ADDRESSES - 1) * MAX_FAILURES && NET_RETAIN >= NET_MAX_FAILURES);
/// How long a wrong attempt counts.
pub(crate) const WINDOW: Duration = Duration::from_secs(60);
/// Peers [`FailureLimit`] remembers.
pub(crate) const MAX_PEERS: usize = 1024;
/// Longest wait for a hashing permit before answering 503.
pub(crate) const HASH_WAIT: Duration = Duration::from_secs(2);

/// The prefix key of `ip`: an IPv4 address (also one mapped into IPv6) as it is, an IPv6 address
/// by its /64. One host can pick any of the 2^64 addresses of its prefix (privacy addresses), so
/// the connection caps count by it, and [`FailureLimit`] by it too once a /64 shows several
/// addresses (link-local ones excepted, [`net_key`]).
pub(crate) fn peer_key(ip: IpAddr) -> IpAddr {
    match ip.to_canonical() {
        IpAddr::V6(v6) => {
            let prefix = u128::from(v6) & !(u128::from(u64::MAX));
            IpAddr::V6(std::net::Ipv6Addr::from(prefix))
        }
        v4 => v4,
    }
}

/// Recent wrong attempts, oldest first (with the address each came from), in two tiers: per exact
/// address (IPv4, IPv6 /128; [`MAX_FAILURES`]) and, for IPv6 other than link-local, per /64
/// ([`peer_key`]). The /64 tier keeps its last [`NET_RETAIN`] failures and refuses when those
/// in the window are [`NET_MAX_FAILURES`] or more and come from at least [`NET_MIN_ADDRESSES`]
/// addresses (so at most [`NET_RETAIN`] guesses a [`WINDOW`] from one /64): one address
/// is limited by itself, so one IPv6 host at its limit does not block its neighbours, and one
/// that rotates through addresses of its prefix meets the /64 cap after a few. Link-local
/// addresses (`fe80::/10`) are counted per address only: every host of a link shares
/// `fe80::/64`, so grouping them would let one neighbour block all. The API token's bucket
/// ([`Self::per_address`]) has no /64 tier: a 256-bit token cannot be guessed, the limit only
/// keeps a wrong scraper from filling the log, and it must not block a correct one beside it.
/// Both tiers are checked and counted under one lock. Bounded: at most [`MAX_PEERS`] keys per
/// tier (the one whose last failure is oldest goes), each with at most [`MAX_FAILURES`] or
/// [`NET_RETAIN`] entries. Every method takes the time, so the tests need no sleep.
#[derive(Debug)]
pub(crate) struct FailureLimit {
    peers: Tier,
    /// None: per address only ([`Self::per_address`]).
    nets: Option<Tier>,
}

/// One tier of [`FailureLimit`]: the failures of each key, oldest first, with their address.
type Tier = HashMap<IpAddr, VecDeque<(Instant, IpAddr)>>;

impl Default for FailureLimit {
    /// Both tiers: the passwords' and setup codes' limit.
    fn default() -> Self {
        Self {
            peers: Tier::new(),
            nets: Some(Tier::new()),
        }
    }
}

/// An attempt [`FailureLimit::reserve`] counted in advance: give it back with
/// [`FailureLimit::refund`] when the attempt succeeded (or never happened).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub(crate) struct Reserved {
    ip: IpAddr,
    at: Instant,
}

/// The exact address `ip` counts under (an IPv4 address mapped into IPv6 is IPv4).
fn exact_key(ip: IpAddr) -> IpAddr {
    ip.to_canonical()
}

/// The /64 `ip` also counts under: IPv6 only, never a link-local address (see [`FailureLimit`]).
fn net_key(ip: IpAddr) -> Option<IpAddr> {
    match ip.to_canonical() {
        IpAddr::V6(v6) if v6.segments()[0] & 0xffc0 != 0xfe80 => Some(peer_key(ip)),
        _ => None,
    }
}

/// One tier: seconds until `key` may try again under `max` failures a [`WINDOW`] from at least
/// `min_addresses` distinct addresses, counted over every failure the tier keeps for it.
fn tier_blocked(
    map: &mut Tier,
    key: IpAddr,
    max: usize,
    min_addresses: usize,
    now: Instant,
) -> Option<u64> {
    let times = map.get_mut(&key)?;
    while times
        .front()
        .is_some_and(|(t, _)| now.saturating_duration_since(*t) >= WINDOW)
    {
        times.pop_front();
    }
    let Some((oldest, _)) = times.front().copied() else {
        map.remove(&key);
        return None;
    };
    if times.len() < max {
        return None;
    }
    if min_addresses > 1 {
        let mut seen: Vec<IpAddr> = Vec::with_capacity(min_addresses);
        for (_, ip) in times.iter() {
            if !seen.contains(ip) {
                seen.push(*ip);
                if seen.len() >= min_addresses {
                    break;
                }
            }
        }
        if seen.len() < min_addresses {
            return None;
        }
    }
    // The wait ends when enough of the oldest have left the window (fewer than `max` remain).
    let decisive = times.get(times.len() - max).map_or(oldest, |(t, _)| *t);
    let left = WINDOW.saturating_sub(now.saturating_duration_since(decisive));
    Some(left.as_secs() + u64::from(left.subsec_nanos() > 0))
}

/// One tier: one more failure of `key`, from `ip`; the tier keeps the last `retain` of them.
fn tier_fail(map: &mut Tier, key: IpAddr, ip: IpAddr, retain: usize, now: Instant) {
    if !map.contains_key(&key) && map.len() >= MAX_PEERS {
        map.retain(|_, times| {
            times
                .back()
                .is_some_and(|(t, _)| now.saturating_duration_since(*t) < WINDOW)
        });
        if map.len() >= MAX_PEERS {
            let oldest = map
                .iter()
                .min_by_key(|(_, times)| times.back().map(|(t, _)| *t))
                .map(|(ip, _)| *ip);
            if let Some(ip) = oldest {
                map.remove(&ip);
            }
        }
    }
    let times = map.entry(key).or_default();
    times.push_back((now, ip));
    while times.len() > retain {
        times.pop_front();
    }
}

/// One tier: take back the failure of `key` from `ip` made at `at`.
fn tier_refund(map: &mut Tier, key: IpAddr, ip: IpAddr, at: Instant) {
    if let Some(times) = map.get_mut(&key) {
        if let Some(i) = times.iter().rposition(|e| *e == (at, ip)) {
            times.remove(i);
        }
        if times.is_empty() {
            map.remove(&key);
        }
    }
}

impl FailureLimit {
    /// Per address only, no /64 tier: the API token's bucket (see the type's docs).
    pub(crate) fn per_address() -> Self {
        Self {
            peers: Tier::new(),
            nets: None,
        }
    }

    /// The /64 tier and key `ip` also counts under, if any.
    fn net(&mut self, ip: IpAddr) -> Option<(&mut Tier, IpAddr)> {
        Some((self.nets.as_mut()?, net_key(ip)?))
    }

    /// Seconds (rounded up, at least 1) until `ip` may try again; `None` when it may now.
    pub(super) fn blocked(&mut self, ip: IpAddr, now: Instant) -> Option<u64> {
        let exact = tier_blocked(&mut self.peers, exact_key(ip), MAX_FAILURES, 1, now);
        let net = self
            .net(ip)
            .and_then(|(tier, k)| tier_blocked(tier, k, NET_MAX_FAILURES, NET_MIN_ADDRESSES, now));
        exact.max(net)
    }

    /// One more wrong attempt from `ip`.
    pub(super) fn fail(&mut self, ip: IpAddr, now: Instant) {
        let exact = exact_key(ip);
        tier_fail(&mut self.peers, exact, exact, MAX_FAILURES, now);
        if let Some((tier, k)) = self.net(ip) {
            tier_fail(tier, k, exact, NET_RETAIN, now);
        }
    }

    /// Check and count in one step: `Err(seconds to wait)` when `ip` is over either limit, else
    /// the attempt counts as a failure in both tiers from now on until it is
    /// [refunded](Self::refund). Callers do this under the lock before any slow work, so
    /// concurrent attempts cannot pass the limits.
    pub(crate) fn reserve(&mut self, ip: IpAddr, now: Instant) -> Result<Reserved, u64> {
        if let Some(wait) = self.blocked(ip, now) {
            return Err(wait);
        }
        self.fail(ip, now);
        Ok(Reserved { ip, at: now })
    }

    /// Give back a [`Self::reserve`]d attempt (it succeeded): one entry with its time goes, in
    /// both tiers.
    pub(crate) fn refund(&mut self, r: Reserved) {
        let exact = exact_key(r.ip);
        tier_refund(&mut self.peers, exact, exact, r.at);
        if let Some((tier, k)) = self.net(r.ip) {
            tier_refund(tier, k, exact, r.at);
        }
    }

    #[cfg(test)]
    fn peers(&self) -> usize {
        self.peers.len()
    }

    /// Attempts counted for the exact address `ip` now (tests).
    #[cfg(test)]
    pub(crate) fn count(&self, ip: IpAddr) -> usize {
        self.peers.get(&exact_key(ip)).map_or(0, VecDeque::len)
    }

    /// Make every failure `by` older.
    #[cfg(test)]
    pub(crate) fn age(&mut self, by: Duration) {
        for (t, _) in self
            .peers
            .values_mut()
            .chain(self.nets.iter_mut().flat_map(|n| n.values_mut()))
            .flatten()
        {
            *t = t.checked_sub(by).unwrap();
        }
    }
}

/// The sign-in guards of the process (one for every generation, like `admin_failures`): the
/// per-address limit of passwords and setup codes, the hashing semaphore, how long a request
/// waits for it and the permits each address holds or waits for ([`Self::acquire`]), how many
/// hashes ran (a counter for tests and diagnostics), and a pause before a sign-in's result is
/// written (zero; tests make the write slow to show nobody waits for it).
#[derive(Debug)]
pub(crate) struct Logins {
    pub(crate) failures: Mutex<FailureLimit>,
    pub(crate) hashing: &'static password::Semaphore,
    pub(crate) hash_wait: Duration,
    pub(crate) hashed: AtomicU64,
    pub(crate) record_delay: Duration,
    /// Attempts per address holding or waiting for a hashing permit; an entry exists only while
    /// one does (so at most one per request in flight).
    pub(super) hashers: Mutex<HashMap<IpAddr, usize>>,
    /// Notified when an attempt leaves [`Self::hashers`]: an attempt over its address's share
    /// waits on it for its turn.
    pub(super) turn: Condvar,
}

impl Default for Logins {
    fn default() -> Self {
        Self {
            failures: Mutex::default(),
            hashing: password::semaphore(),
            hash_wait: HASH_WAIT,
            hashed: AtomicU64::new(0),
            record_delay: Duration::ZERO,
            hashers: Mutex::default(),
            turn: Condvar::new(),
        }
    }
}

/// A hashing permit and its address's share of them ([`Logins::acquire`]); dropping it gives
/// both back.
pub(crate) struct Hashing<'a> {
    pub(crate) permit: password::Permit<'a>,
    _hold: AddressHold<'a>,
}

/// One attempt of an address in [`Logins::hashers`].
struct AddressHold<'a> {
    logins: &'a Logins,
    ip: IpAddr,
}

impl Drop for AddressHold<'_> {
    fn drop(&mut self) {
        let mut map = self.logins.hashers.lock_recover();
        if let Some(n) = map.get_mut(&self.ip) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                map.remove(&self.ip);
            }
        }
        drop(map);
        self.logins.turn.notify_all();
    }
}

impl Logins {
    /// Permits one address may hold or wait for at once: all but one, so one address (one
    /// script sending sign-ins side by side) never holds every hashing slot and someone else
    /// can still sign in; one when there is a single permit (a machine of three physical cores
    /// or fewer, `password::permits_for`: nothing can be left over there). Addresses count one
    /// by one, an IPv6 /64 is not grouped: the per-address limit's /64 tier already bounds how
    /// many attempts a rotating host gets in, and a household's addresses share one /64.
    pub(crate) fn per_address(&self) -> usize {
        self.hashing.total().saturating_sub(1).max(1)
    }

    /// A hashing permit for an attempt from `peer`, waiting at most `hash_wait` in all
    /// (blocking): first for the address's turn while it holds or waits for its share
    /// ([`Self::per_address`]; a double-click or a second tab waits for the first), then for a
    /// free permit. None when either did not come in time: the caller answers "busy".
    pub(crate) fn acquire(&self, peer: Option<SocketAddr>) -> Option<Hashing<'_>> {
        let ip = peer.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip().to_canonical());
        let deadline = Instant::now() + self.hash_wait;
        let cap = self.per_address();
        let mut map = self.hashers.lock_recover();
        while map.get(&ip).is_some_and(|n| *n >= cap) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            map = self
                .turn
                .wait_timeout(map, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        *map.entry(ip).or_insert(0) += 1;
        drop(map);
        let hold = AddressHold { logins: self, ip };
        let permit = self
            .hashing
            .acquire(deadline.saturating_duration_since(Instant::now()))?;
        Some(Hashing {
            permit,
            _hold: hold,
        })
    }
}

#[cfg(test)]
mod tests;
