//! Tests of the stored predictions ([`super`]): the cap per image and the cache of the parsed file.

use super::super::tests::fixture;
use super::*;

#[test]
fn stored_preds_keep_the_most_confident_in_order() {
    let p = |c: f32| StoredPred {
        class: 0,
        confidence: c,
        bbox: [c, 0.0, 1.0, 1.0],
        window: None,
    };
    let conf = |v: &[StoredPred]| v.iter().map(|p| p.confidence).collect::<Vec<_>>();
    let few = vec![p(0.1), p(0.9)];
    assert_eq!(most_confident(few.clone(), 2), few);
    // Top 3 of 0.2 .9 .5 .9 .1 .7: .9 .9 .7, in their original order; ties keep the first.
    let v = vec![p(0.2), p(0.9), p(0.5), p(0.9), p(0.1), p(0.7)];
    assert_eq!(conf(&most_confident(v, 3)), [0.9, 0.9, 0.7]);
    let v = vec![p(0.5), p(0.6), p(0.6), p(0.6)];
    let kept = most_confident(v, 2);
    assert_eq!(conf(&kept), [0.6, 0.6]);
    assert_eq!(kept.len(), 2);
    // NaN goes last.
    assert_eq!(conf(&most_confident(vec![p(f32::NAN), p(0.3)], 1)), [0.3]);
    // The per-image cap applies to previously stored runs on merge.
    let many: Vec<StoredPred> = (0..250).map(|i| p(i as f32 / 1000.0)).collect();
    let (results, mut preds) = fixture();
    preds.runs[0].images[0].preds = many;
    let merged = StoredPreds::merge(Some(preds), &results, &[]);
    let img = &merged.runs[0].images[0].preds;
    assert_eq!(img.len(), MAX_STORED_PREDS_PER_IMAGE);
    assert_eq!(img[0].confidence, 0.15);
    assert_eq!(img.last().unwrap().confidence, 0.249);
}

#[test]
fn stored_preds_cache_hits_until_the_file_changes() {
    let dir = std::env::temp_dir().join(format!("bop-preds-cache-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(PREDS_FILE);
    let cache: &'static PredsCache = Box::leak(Box::new(IdleCache::new(CACHE_IDLE)));
    assert!(StoredPreds::load_cached_in(cache, &path).unwrap().is_none());
    let (_, preds) = fixture();
    preds.save(&path).unwrap();
    let a = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert_eq!(*a, preds);
    let b = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert!(Arc::ptr_eq(&a, &b), "same stamp: no re-parse");
    // A changed file (other length) is parsed again.
    let mut fewer = preds.clone();
    fewer.runs.truncate(1);
    fewer.save(&path).unwrap();
    let c = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    assert_eq!(*c, fewer);
    std::fs::remove_dir_all(&dir).ok();
}
