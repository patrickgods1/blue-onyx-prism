//! Tests of the cross-validated picks ([`super`]): the folds, a pick that never sees its fold, and
//! a single group.

use super::*;
use crate::benchmark::eval::tally::Step;

fn ids(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| format!("cam{}/2026-11-{:02}", i % 3, i))
        .collect()
}

#[test]
fn folds_are_stable_and_balanced() {
    for n in [1, 2, 4, 5, 6, 13, 145] {
        let g = ids(n);
        let (k, f) = folds(&g);
        assert_eq!(k, n.min(5));
        let mut sizes = vec![0usize; k];
        for &x in &f {
            sizes[x] += 1;
        }
        let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(hi - lo <= 1, "{n}: {sizes:?}");
        // The same group lands in the same fold whatever the input order.
        let mut rev = g.clone();
        rev.reverse();
        let (_, fr) = folds(&rev);
        for (i, id) in g.iter().enumerate() {
            let j = rev.iter().position(|x| x == id).unwrap();
            assert_eq!(f[i], fr[j], "{id}");
        }
    }
    assert_eq!(folds(&[]), (0, vec![]));
    // Pinned: the assignment is part of the results' reproducibility.
    let (_, f) = folds(&ids(6));
    assert_eq!(f, folds(&ids(6)).1);
}

/// An image with `objects` objects, found (all) at grid indices below `found_until` and
/// with `fp` false positives at indices below `fp_until`.
fn img(objects: u32, found_until: usize, fp: u32, fp_until: usize, n: usize) -> ImageTally {
    ImageTally {
        objects,
        positive: objects > 0,
        negative: objects == 0,
        frame: true,
        steps: (0..n)
            .map(|k| Step {
                tp: if k < found_until { objects } else { 0 },
                fp: if k < fp_until { fp } else { 0 },
                alerts: u8::from(k < found_until.max(fp_until)),
            })
            .collect(),
    }
}

#[test]
fn a_folds_pick_never_sees_the_fold() {
    let n = 20;
    let groups: Vec<String> = ids(10);
    let images: Vec<ImageTally> = (0..10).map(|_| img(4, 12, 1, 6, n)).collect();
    let g = Groups::new(groups.iter().map(String::as_str));
    let base = cross_validate(Objective::F1, &images, &g, n);
    assert_eq!(base.k, 5);
    // Make the groups of fold 0 wildly different: many objects found only at indices
    // 12..18, which moves any pick trained on them there.
    let fold0: Vec<usize> = (0..10).filter(|&i| base.fold_of_group[i] == 0).collect();
    let mut changed = images.clone();
    for &i in &fold0 {
        let mut t = img(40, 0, 0, 0, n);
        for (k, s) in t.steps.iter_mut().enumerate() {
            if (12..18).contains(&k) {
                s.tp = 40;
                s.alerts = 1;
            }
        }
        changed[i] = t;
    }
    let after = cross_validate(Objective::F1, &changed, &g, n);
    // Fold 0's pick is made on the other folds only: unchanged.
    assert_eq!(after.fold_pick[0], base.fold_pick[0]);
    // Every other fold trained on fold 0: their picks moved.
    assert!((1..5).any(|f| after.fold_pick[f] != base.fold_pick[f]));
    // The pooled counts hold every group once.
    assert_eq!(after.oof.len(), 10);
    let mut pooled = At::default();
    for g in &after.oof {
        pooled.add(g);
    }
    assert_eq!(pooled.objects(), 4 * (10 - fold0.len()) + 40 * fold0.len());
}

/// A fold that borrows the pick says what its other folds lacked: objects, frames without one, or
/// (a precision without any detection) detections.
#[test]
fn a_borrowed_pick_says_what_was_missing() {
    let n = 10;
    let ids = ids(5);
    let g = Groups::new(ids.iter().map(String::as_str));
    let (found, empty, missed) = (img(4, 6, 0, 0, n), img(0, 0, 1, 3, n), img(4, 0, 0, 0, n));
    let one_of = |first: &ImageTally, rest: &ImageTally| {
        let mut v = vec![rest.clone(); 5];
        v[0] = first.clone();
        v
    };
    let precision = Objective::Precision(0.9);
    for (objective, images, what) in [
        (
            Objective::F1,
            one_of(&found, &empty),
            "labelled object of the counted classes",
        ),
        (
            Objective::Youden,
            one_of(&found, &empty),
            "labelled object of the counted classes",
        ),
        (
            Objective::Youden,
            one_of(&empty, &found),
            "frame without an object of the counted classes",
        ),
        (
            precision,
            one_of(&found, &missed),
            "detection of the counted classes",
        ),
    ] {
        let cv = cross_validate(objective, &images, &g, n);
        assert_eq!((cv.borrowed, cv.missing), (1, vec![what]), "{objective:?}");
    }
    let cv = cross_validate(Objective::F1, &one_of(&empty, &found), &g, n);
    assert_eq!((cv.borrowed, cv.missing), (0, vec![]));
}

#[test]
fn one_group_is_in_sample() {
    let n = 10;
    let images = vec![img(3, 5, 1, 2, n), img(2, 7, 0, 0, n)];
    let g = Groups::new(["a/1", "a/1"]);
    let cv = cross_validate(Objective::F2, &images, &g, n);
    assert_eq!(cv.k, 1);
    assert!(!cv.validated());
    assert_eq!(cv.fold_pick[0], cv.all);
    assert_eq!(cv.image_index, vec![cv.all.map(|p| p.index); 2]);
}

#[test]
fn groups_keep_first_seen_order() {
    let g = Groups::new(["b", "a", "b", "c"]);
    assert_eq!(g.ids, ["b", "a", "c"]);
    assert_eq!(g.of_image, [0, 1, 0, 2]);
}
