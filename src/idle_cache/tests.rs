//! Tests of the idle cache ([`super`]): a read keeps an entry, the cap, and the thread that drops idle
//! entries and ends with the last one.

use super::*;
use std::sync::Arc;

/// M10: an entry nobody reads goes after the idle time, a read keeps it, and the thread that
/// drops it ends with it.
#[test]
fn an_idle_cache_entry_is_dropped_and_a_read_keeps_it() {
    let cache: &'static IdleCache<u32, Arc<String>> =
        Box::leak(Box::new(IdleCache::new(Duration::from_secs(600))));
    let v = Arc::new("parsed".to_string());
    cache.put(1, v.clone());
    assert_eq!(cache.get(&2), None, "another key");
    let t0 = Instant::now();
    assert!(cache.get(&1).is_some());
    assert!(cache.sweep(t0 + Duration::from_secs(599)), "read just now");
    assert!(!cache.is_empty());
    assert!(!cache.sweep(t0 + Duration::from_secs(1200)));
    assert!(cache.is_empty());
    assert_eq!(Arc::strong_count(&v), 1, "the cache let go of it");
    assert_eq!(cache.get(&1), None);
    // Under the lock: a compute for the same key happens once.
    let made = std::sync::atomic::AtomicUsize::new(0);
    let make = || {
        made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Arc::new("x".to_string())
    };
    cache.get_or_insert_with(3, make);
    cache.get_or_insert_with(3, make);
    assert_eq!(made.load(std::sync::atomic::Ordering::Relaxed), 1);
}

/// RA-098: a cache of several entries keeps at most its cap (the least recently used goes),
/// drops each idle entry on its own and ends its thread with the last one.
#[test]
fn a_multi_entry_idle_cache_is_bounded_and_drops_idle_entries() {
    let cache: &'static IdleCache<u32, Arc<String>> = Box::leak(Box::new(
        IdleCache::with_capacity(Duration::from_secs(600), 3),
    ));
    let vals: Vec<Arc<String>> = (0..5).map(|i| Arc::new(format!("v{i}"))).collect();
    for (i, v) in vals.iter().enumerate().take(3) {
        cache.put(i as u32, v.clone());
    }
    assert_eq!(cache.len(), 3);
    // A read keeps 0 the most recent of the first ones: 1 goes when 3 comes in.
    std::thread::sleep(Duration::from_millis(2));
    assert!(cache.get(&0).is_some());
    cache.put(3, vals[3].clone());
    assert_eq!(cache.len(), 3);
    assert!(cache.get(&1).is_none(), "the least recently used went");
    assert_eq!(Arc::strong_count(&vals[1]), 1);
    // A put under a key already there replaces it, the count stays.
    cache.put(3, vals[4].clone());
    assert_eq!(cache.len(), 3);
    assert_eq!(Arc::strong_count(&vals[3]), 1);
    // Idle entries go one by one: one left unread for the idle time goes, the others stay.
    let t0 = Instant::now();
    let old = t0.checked_sub(Duration::from_secs(700)).unwrap();
    if let Some(e) = cache
        .state
        .lock_recover()
        .entries
        .iter_mut()
        .find(|e| e.0 == 0)
    {
        e.2 = old;
    }
    assert!(cache.sweep(t0));
    assert_eq!(cache.len(), 2);
    assert!(cache.get(&0).is_none());
    assert_eq!(Arc::strong_count(&vals[0]), 1);
    // The rest go together once idle; the thread's loop then ends.
    assert!(!cache.sweep(Instant::now() + Duration::from_secs(600)));
    assert!(cache.is_empty());
    assert!(vals.iter().all(|v| Arc::strong_count(v) == 1), "all let go");
    // Clear empties it at once.
    cache.put(9, vals[0].clone());
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(Arc::strong_count(&vals[0]), 1);
}

/// The real thread drops an idle entry and ends; a later put starts another.
#[test]
fn the_idle_thread_drops_the_entry_on_its_own() {
    let cache: &'static IdleCache<u32, u32> =
        Box::leak(Box::new(IdleCache::new(Duration::from_millis(40))));
    for round in 0..2 {
        cache.put(round, round);
        let until = Instant::now() + Duration::from_secs(30);
        while !cache.is_empty() {
            assert!(Instant::now() < until, "round {round}: never dropped");
            std::thread::sleep(Duration::from_millis(5));
        }
        let until = Instant::now() + Duration::from_secs(30);
        while cache.state.lock_recover().sweeping {
            assert!(
                Instant::now() < until,
                "round {round}: the thread never ended"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
