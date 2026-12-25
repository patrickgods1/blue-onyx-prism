//! The slots of the detection path: the requests in flight and the uploads being read. While two
//! or more clients ([`peer_group`]) contend for them each gets its fair share
//! ([`fair_share_allows`]). A lone client may take every request slot; the uploads being read are
//! also limited per address. A slot is held by a permit ([`InflightPermit`], [`BodyReadPermit`])
//! and goes back when that is dropped.

use super::Metrics;
use crate::sync::LockExt;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// How long a client refused a slot still counts as asking for one: a client that holds none is
/// otherwise never seen, and one that took every slot alone would win each freed slot back
/// first. The upload read deadline: a refused camera asks again within seconds.
pub const CONTENTION_WINDOW: Duration = Duration::from_secs(10);

/// Most refused clients remembered at once ([`CONTENTION_WINDOW`]); past it the oldest is
/// forgotten. Addresses of the local network only, but a LAN client can use many.
const MAX_WAITING_PEERS: usize = 256;

/// The client an address belongs to, for the fair share and every per-client key (the
/// static-box memory, the collector's rate limits): an IPv4 client on a dual-stack socket is
/// its plain IPv4 address; every loopback address is `127.0.0.1` (a Blue Iris on this machine,
/// the usual setup, may connect over `::1` one time and `127.0.0.1` the next); any other IPv6
/// address is its /64, since one host can take as many addresses of its /64 as it likes
/// (temporary, ULA, link-local). An IPv4 address is itself. An unspecified address (the
/// key of a drain pool, `server::detect::upload`) stays unspecified.
pub fn peer_group(ip: IpAddr) -> IpAddr {
    let ip = ip.to_canonical();
    if ip.is_loopback() {
        return IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
    }
    match ip {
        IpAddr::V6(v6) => IpAddr::V6(std::net::Ipv6Addr::from(
            u128::from(v6) & !u128::from(u64::MAX),
        )),
        v4 => v4,
    }
}

/// Clients refused a slot of one pool lately, with when (ms on [`Metrics::now_ms`]).
#[derive(Debug, Default)]
pub(super) struct Waiting(HashMap<IpAddr, u64>);

impl Waiting {
    /// Remember that `peer` was refused at `now_ms` (bounded, see [`MAX_WAITING_PEERS`]).
    fn refused(&mut self, peer: IpAddr, now_ms: u64) {
        let window = u64::try_from(CONTENTION_WINDOW.as_millis()).unwrap_or(u64::MAX);
        let waiting = &mut self.0;
        if !waiting.contains_key(&peer) && waiting.len() >= MAX_WAITING_PEERS {
            waiting.retain(|_, at| now_ms.saturating_sub(*at) <= window);
            if waiting.len() >= MAX_WAITING_PEERS
                && let Some(oldest) = waiting.iter().min_by_key(|(_, at)| **at).map(|(p, _)| *p)
            {
                waiting.remove(&oldest);
            }
        }
        waiting.insert(peer, now_ms);
    }

    /// Whether a client other than `peer` was refused within [`CONTENTION_WINDOW`] of `now_ms`,
    /// and whether one of those holds no slot (`holds` says which clients hold slots).
    fn asking(&self, peer: IpAddr, now_ms: u64, holds: impl Fn(&IpAddr) -> bool) -> (bool, bool) {
        let window = u64::try_from(CONTENTION_WINDOW.as_millis()).unwrap_or(u64::MAX);
        let mut any = false;
        for p in self
            .0
            .iter()
            .filter(|(p, at)| **p != peer && now_ms.saturating_sub(**at) <= window)
            .map(|(p, _)| p)
        {
            if !holds(p) {
                return (true, true);
            }
            any = true;
        }
        (any, false)
    }
}

/// The fair-share inputs of `peer` in a pool where `held` maps each client to its slots and
/// `waiting` holds the clients refused lately: (its slots, the other contenders, whether another
/// client is asking). The contenders are the other clients holding slots plus one for all those
/// refused lately that hold none: they count as one together, so addresses that only ask never
/// shrink a client's share.
fn contention(
    held: &HashMap<IpAddr, usize>,
    waiting: &Waiting,
    peer: IpAddr,
    now_ms: u64,
) -> (usize, usize, bool) {
    let mine = held.get(&peer).copied().unwrap_or(0);
    let holding = held.keys().filter(|p| **p != peer).count();
    let (asking, idle) = waiting.asking(peer, now_ms, |p| held.contains_key(p));
    (mine, holding + usize::from(idle), asking)
}

/// The per-client state of the in-flight cap ([`Metrics::try_begin_detection_from`]).
#[derive(Debug, Default)]
pub(super) struct InflightPeers {
    /// Requests in flight per client; an entry exists only while its count is above zero.
    held: HashMap<IpAddr, usize>,
    /// Clients refused a slot lately.
    waiting: Waiting,
}

/// Why [`Metrics::try_begin_detection_from`] or [`Metrics::try_begin_peer_read`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Every slot is taken (the in-flight cap, or the peer's own read limit).
    Full,
    /// Two or more peers contend for the slots and this one already holds its share
    /// ([`fair_share_allows`]).
    FairShare,
}

/// Whether a client holding `held` of the `limit` slots of a pool may take one more, while
/// `used` slots are taken in all, `contenders` other clients contend for them ([`contention`])
/// and `asking` says whether another client was refused one lately (Pure; the fair share of
/// [`Metrics::try_begin_detection_from`] and [`Metrics::try_begin_peer_read`]).
///
/// A client below its share, `ceil(limit / (contenders + 1))`, takes any free slot. One at or
/// above it takes a free slot too unless that is the last one while another client is asking:
/// that slot is kept for the asking one, which is below its share and gets it next. So:
/// - a lone client (one Blue Iris sending every camera) may take every slot;
/// - clients that hold slots but ask for no more reserve nothing: next to 32 addresses holding
///   one slot each, Blue Iris still takes the other 32 of 64;
/// - two clients that keep asking end up with half each, as slots come back.
pub fn fair_share_allows(
    held: usize,
    contenders: usize,
    asking: bool,
    used: usize,
    limit: usize,
) -> bool {
    used < limit && (held < limit.div_ceil(contenders + 1) || limit - used > usize::from(asking))
}

/// One upload being read from a peer; gives the peer's slot back when dropped, which removes the
/// peer's entry when it was the last one. Held only for the body read, unlike
/// [`InflightPermit`], so a client's total requests are never capped by it: frames waiting for a
/// model hold none.
#[derive(Debug)]
pub struct BodyReadPermit {
    metrics: Arc<Metrics>,
    peer: IpAddr,
}

impl Drop for BodyReadPermit {
    fn drop(&mut self) {
        let mut reads = self.metrics.body_reads.lock_recover();
        if let Some(n) = reads.get_mut(&self.peer) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                reads.remove(&self.peer);
            }
        }
    }
}

/// A detection request admitted under the server-wide in-flight cap; releases its slot (and its
/// peer's count) when dropped (the handler holds it from before the body read until the reply is
/// built).
#[derive(Debug)]
pub struct InflightPermit {
    metrics: Arc<Metrics>,
    peer: Option<IpAddr>,
}

impl Drop for InflightPermit {
    fn drop(&mut self) {
        if let Some(peer) = self.peer {
            let mut peers = self.metrics.inflight_peers.lock_recover();
            if let Some(n) = peers.held.get_mut(&peer) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    peers.held.remove(&peer);
                }
            }
        }
        self.metrics.inflight.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Metrics {
    /// Admit one more detection request when fewer than `limit` are in flight; `None` when the
    /// server is at its cap (the caller answers 503 and counts it as
    /// [`RejectReason::Overloaded`](super::RejectReason::Overloaded)).
    pub fn try_begin_detection(self: &Arc<Self>, limit: usize) -> Option<InflightPermit> {
        self.inflight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < limit).then_some(n + 1)
            })
            .ok()
            .map(|_| InflightPermit {
                metrics: self.clone(),
                peer: None,
            })
    }

    /// [`Self::try_begin_detection`] for a request from `peer`, under the fair share
    /// ([`fair_share_allows`]) per client ([`peer_group`]). No peer (none outside tests): the
    /// plain cap.
    pub fn try_begin_detection_from(
        self: &Arc<Self>,
        peer: Option<IpAddr>,
        limit: usize,
    ) -> Result<InflightPermit, Refused> {
        let Some(peer) = peer.map(peer_group) else {
            return self.try_begin_detection(limit).ok_or(Refused::Full);
        };
        let now = self.now_ms();
        let mut peers = self.inflight_peers.lock_recover();
        let (held, contenders, asking) = contention(&peers.held, &peers.waiting, peer, now);
        let used = self.inflight();
        let refusal = if used >= limit {
            Some(Refused::Full)
        } else if !fair_share_allows(held, contenders, asking, used, limit) {
            Some(Refused::FairShare)
        } else {
            // Peer-less admissions (tests) do not take the map's lock: the cap is checked again.
            self.inflight
                .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                    (n < limit).then_some(n + 1)
                })
                .err()
                .map(|_| Refused::Full)
        };
        if let Some(r) = refusal {
            peers.waiting.refused(peer, now);
            return Err(r);
        }
        // Still counted as asking for the rest of its window: a client that just got a slot
        // back is likely to ask again, and the other keeps the slot it was given back for it.
        peers.held.insert(peer, held + 1);
        drop(peers);
        Ok(InflightPermit {
            metrics: self.clone(),
            peer: Some(peer),
        })
    }

    /// Detection requests in flight from `peer` (tests and the fair-share warning).
    pub fn inflight_of(&self, peer: IpAddr) -> usize {
        self.inflight_peers
            .lock_recover()
            .held
            .get(&peer_group(peer))
            .copied()
            .unwrap_or(0)
    }

    /// Start reading one more upload from `peer` when it has fewer than `limit` being read; `None`
    /// when it has them all (the caller answers 503 and counts it as
    /// [`RejectReason::PeerBodyReads`](super::RejectReason::PeerBodyReads)). An IPv4 client on a
    /// dual-stack socket is one peer with its plain IPv4 address. The address is the whole key on
    /// purpose: a shared IPv6 /64 would tie a Blue Iris machine to whatever else sits on its LAN.
    pub fn try_begin_body_read(
        self: &Arc<Self>,
        peer: IpAddr,
        limit: usize,
    ) -> Option<BodyReadPermit> {
        let peer = peer.to_canonical();
        let mut reads = self.body_reads.lock_recover();
        let held = reads.get(&peer).copied().unwrap_or(0);
        if held >= limit {
            return None;
        }
        reads.insert(peer, held.saturating_add(1));
        drop(reads);
        Some(BodyReadPermit {
            metrics: self.clone(),
            peer,
        })
    }

    /// Start reading one more upload from `peer`: at most `limit` of its own address at once
    /// (the per-peer read limit, [`Refused::Full`]), and under the fair share per client
    /// ([`peer_group`], [`fair_share_allows`]) of a pool of `pool` reads (the in-flight cap, which
    /// bounds the reads; [`Refused::FairShare`], or [`Refused::Full`] when the pool is full).
    /// Unspecified addresses (`::` and `0.0.0.0`, the keys of the two drain pools in
    /// `server::detect::upload`) are no client here.
    pub fn try_begin_peer_read(
        self: &Arc<Self>,
        peer: IpAddr,
        limit: usize,
        pool: usize,
    ) -> Result<BodyReadPermit, Refused> {
        let peer = peer.to_canonical();
        let group = peer_group(peer);
        let now = self.now_ms();
        let mut reads = self.body_reads.lock_recover();
        let own = reads.get(&peer).copied().unwrap_or(0);
        if own >= limit {
            return Err(Refused::Full);
        }
        let mut groups: HashMap<IpAddr, usize> = HashMap::new();
        for (p, n) in reads.iter().filter(|(p, _)| !p.is_unspecified()) {
            *groups.entry(peer_group(*p)).or_default() += n;
        }
        let used: usize = groups.values().sum();
        let pool = pool.max(limit);
        let mut waiting = self.read_waiting.lock_recover();
        let (held, contenders, asking) = contention(&groups, &waiting, group, now);
        if used >= pool {
            waiting.refused(group, now);
            return Err(Refused::Full);
        }
        if !fair_share_allows(held, contenders, asking, used, pool) {
            waiting.refused(group, now);
            return Err(Refused::FairShare);
        }
        drop(waiting);
        reads.insert(peer, own.saturating_add(1));
        drop(reads);
        Ok(BodyReadPermit {
            metrics: self.clone(),
            peer,
        })
    }

    /// Uploads being read now, over every peer.
    pub fn body_reads(&self) -> usize {
        self.body_reads.lock_recover().values().sum()
    }

    /// Peers with an upload being read now (the size of the per-peer map).
    pub fn body_read_peers(&self) -> usize {
        self.body_reads.lock_recover().len()
    }

    /// Detection requests being handled now.
    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests;
