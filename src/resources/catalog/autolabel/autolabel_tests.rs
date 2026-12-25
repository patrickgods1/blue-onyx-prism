//! Tests of the footage import and auto-label pins ([`super`]): every entry is complete, and the
//! gated ones are named.

use super::*;

#[test]
fn labeler_and_footage_pins_are_complete() {
    let mut ids = std::collections::HashSet::new();
    for r in AUTOLABEL_WEIGHTS.iter().chain(IMPORT_DATASETS) {
        assert!(ids.insert(r.id), "duplicate {}", r.id);
        assert!(r.kind.is_plain_files(), "{}", r.id);
        assert!(!r.parts.is_empty(), "{}", r.id);
        let mut names = std::collections::HashSet::new();
        for p in r.parts {
            assert!(p.url.starts_with("https://"), "{}", p.url);
            assert_eq!(p.sha256.len(), 64, "{}", p.url);
            assert!(p.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{}", p.url);
            assert!(p.size > 0, "{}", p.url);
            assert!(names.insert(p.file_name), "{}: {} twice", r.id, p.file_name);
            assert!(p.url.ends_with(p.file_name), "{}", p.url);
            assert!(!p.file_name.contains('/') && !p.file_name.contains('\\'));
        }
        assert!(!install_key(r).contains(':'), "{}", r.id);
    }
    for r in AUTOLABEL_WEIGHTS {
        match gated(r.id) {
            Some(g) => assert_eq!(r.license, g.license, "{}", r.id),
            None => assert_eq!(r.license, APACHE, "{}", r.id),
        }
        assert!(
            r.parts.iter().any(|p| p.file_name == "config.json"),
            "{}",
            r.id
        );
        assert!(
            r.parts
                .iter()
                .any(|p| p.file_name.ends_with(".safetensors")),
            "{}",
            r.id
        );
        // Pinned to a commit, never a branch.
        assert!(r.parts.iter().all(|p| !p.url.contains("/resolve/main/")));
    }
    assert_eq!(
        autolabel_weights("MM-GDINO-TINY").map(|r| r.id),
        Some("autolabel:mm-gdino-tiny")
    );
    assert_eq!(
        autolabel_weights("autolabel:qwen3-vl-2b").map(install_key),
        Some("qwen3-vl-2b")
    );
    assert!(autolabel_weights("gdino").is_none());
    let meva = import_dataset("meva-sample").unwrap();
    assert_eq!(meva.license, MEVA_LICENSE);
    assert!(
        !MEVA_ATTRIBUTION.contains("  "),
        "a run of spaces in {MEVA_ATTRIBUTION:?}"
    );
    assert_eq!(meva.parts.len(), 6);
    assert!(meva.size() < 1_000_000_000);
    // The four docs/training/autolabel.md lists as large downloads are over the gate.
    assert!(autolabel_weights("qwen3-vl-2b").unwrap().is_large());
}

#[test]
fn sam3_is_pinned_and_gated() {
    let r = autolabel_weights(SAM3_KEY).unwrap();
    assert_eq!(r.id, SAM3_ID);
    assert_eq!(install_key(r), SAM3_KEY);
    assert_eq!(r.license, "SAM License");
    assert_eq!(
        r.version, "hf-3c879f39826c281e95690f02c7821c4de09afae7",
        "pinned commit"
    );
    // Every file of the repo but these two.
    assert!(
        r.parts
            .iter()
            .all(|p| p.file_name != "README.md" && p.file_name != "sam3.pt")
    );
    assert_eq!(r.parts.len(), 10);
    let model = r
        .parts
        .iter()
        .find(|p| p.file_name == "model.safetensors")
        .unwrap();
    assert_eq!(model.size, 3_439_938_512);
    assert_eq!(
        model.sha256,
        "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"
    );
    assert!(r.is_large());
    let g = gated(SAM3_ID).unwrap();
    assert!(g.repo_url.starts_with("https://huggingface.co/"));
    assert!(r.parts.iter().all(|p| p.url.starts_with(g.repo_url)));
    assert_eq!(g.license, r.license);
}

#[test]
fn gated_entries_name_real_pins_and_only_they_are_gated() {
    for g in GATED {
        assert!(autolabel_weights(g.id).is_some(), "{}", g.id);
    }
    assert_eq!(gated("autolabel:mm-gdino-tiny"), None);
    assert_eq!(gated("model:IPcam-general"), None);
}
