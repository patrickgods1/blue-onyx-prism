//! Tests of the upload budget ([`super`]): charges, their release (also after a panic) and the
//! limit under threads.

use super::*;

#[test]
fn a_charge_takes_what_fits_and_gives_it_back_on_drop() {
    let b = leaked(100);
    let mut c = b.charge();
    assert!(c.add(60));
    assert!(c.add(40));
    assert_eq!(b.used(), 100);
    assert!(!c.add(1), "over the limit");
    assert_eq!(c.held(), 100, "a refused add takes nothing");
    let mut other = b.charge();
    assert!(!other.add(1));
    assert!(b.has_room(0) && !b.has_room(1));
    drop(c);
    assert_eq!(b.used(), 0);
    assert!(other.add(100));
    drop(other);
    assert_eq!(b.used(), 0);
    assert!(!b.charge().add(usize::MAX), "no overflow");
    assert_eq!(b.used(), 0);
}

#[test]
fn charged_bytes_hold_the_charge_until_the_last_clone_drops() {
    let b = leaked(1000);
    let mut c = b.charge();
    assert!(c.add(5));
    let bytes = charged_bytes(BytesMut::from(&b"hello"[..]), c);
    assert_eq!(&bytes[..], b"hello");
    let clone = bytes.clone();
    let part = bytes.slice(1..3);
    drop(bytes);
    assert_eq!(b.used(), 5);
    drop(clone);
    assert_eq!(b.used(), 5, "a slice holds it too");
    assert_eq!(&part[..], b"el");
    drop(part);
    assert_eq!(b.used(), 0);
    // Nothing charged: plain bytes.
    let plain = charged_bytes(BytesMut::from(&b"x"[..]), b.charge());
    assert_eq!(&plain[..], b"x");
}

/// S2b: part of a charge goes back, or moves to another charge of the budget without the
/// budget seeing it; a charge of another budget gets nothing.
#[test]
fn a_charge_releases_and_moves_part_of_its_bytes() {
    let b = leaked(100);
    let mut wire = b.charge();
    assert!(wire.add(60));
    wire.release(10);
    assert_eq!((wire.held(), b.used()), (50, 50));
    let mut image = b.charge();
    assert_eq!(wire.move_into(&mut image, 30), 30);
    assert_eq!((wire.held(), image.held(), b.used()), (20, 30, 50));
    assert_eq!(
        wire.move_into(&mut image, 1000),
        20,
        "at most what it holds"
    );
    let other = leaked(100);
    let mut foreign = other.charge();
    assert_eq!(image.move_into(&mut foreign, 5), 0);
    wire.release(usize::MAX);
    assert_eq!(wire.held(), 0);
    drop(image);
    assert_eq!(b.used(), 0);
}

#[test]
fn a_panic_gives_the_bytes_back() {
    let b = leaked(10);
    let r = std::panic::catch_unwind(|| {
        let mut c = b.charge();
        assert!(c.add(7));
        panic!("mid-read");
    });
    assert!(r.is_err());
    assert_eq!(b.used(), 0);
}

#[test]
fn concurrent_charges_never_pass_the_limit() {
    let b = leaked(1000);
    let threads: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(move || {
                let mut held = Vec::new();
                for _ in 0..500 {
                    let mut c = b.charge();
                    if c.add(30) {
                        held.push(c);
                    }
                    assert!(b.used() <= 1000);
                    if held.len() > 3 {
                        held.remove(0);
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(b.used(), 0);
}
