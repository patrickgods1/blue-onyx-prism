//! Tests of the image folders ([`super`]): the manifest lookup and hidden files.

use super::super::tests::temp_set;
use super::*;

/// `load_dir`'s manifest lookup (RA-114): 200 000 names resolve in one pass with no file I/O
/// (a scan per name would be 2e10 comparisons, minutes even optimized), and a name listed
/// twice keeps its first entry as the old linear `find` did.
#[test]
fn the_manifest_lookup_is_one_map_built_once() {
    const N: usize = 200_000;
    let image = |file: String, width: u32| ManifestImage {
        file,
        url: None,
        sha256: None,
        size: None,
        width: Some(width),
        height: None,
        tags: Vec::new(),
        objects: None,
    };
    let mut images: Vec<ManifestImage> = (0..N).map(|i| image(format!("f{i:06}.jpg"), 1)).collect();
    images.push(image("f000007.jpg".into(), 2));
    let manifest = Manifest {
        images,
        ..Manifest::default()
    };
    let t0 = std::time::Instant::now();
    let by_file = manifest_by_file(Some(&manifest));
    let found = (0..N)
        .filter(|i| by_file.contains_key(format!("f{i:06}.jpg").as_str()))
        .count();
    let took = t0.elapsed();
    assert_eq!(found, N);
    assert_eq!(by_file.len(), N);
    assert_eq!(
        by_file["f000007.jpg"].width,
        Some(1),
        "the first entry wins"
    );
    assert!(manifest_by_file(None).is_empty());
    // Linear: well under a second even in a debug build on a slow runner; quadratic: minutes.
    assert!(took < std::time::Duration::from_secs(20), "{took:?}");
}

/// macOS AppleDouble files (`._a.jpg`, not a JPEG) are not images of the set.
#[test]
fn hidden_files_are_not_images() {
    let dir = temp_set(&[("a.jpg", None), ("._a.jpg", Some(b"\0\x05\x16\x07"))]);
    let files: Vec<String> = list_images(&dir)
        .unwrap()
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files, ["a.jpg"]);
    std::fs::remove_dir_all(&dir).ok();
}
