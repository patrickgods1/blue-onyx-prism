//! Tests of the image sets to compare on ([`super`]): which set opens first, and the sets that the
//! saved results give.

use super::*;

fn cand(id: &str, models: usize, role: SetRole, fair: usize, images: usize) -> Candidate {
    Candidate {
        id: id.into(),
        models,
        role,
        fair_models: fair,
        images,
        cameras: false,
    }
}

#[test]
fn most_models_win() {
    let c = [
        cand("public", 3, SetRole::Public, 3, 500),
        cand("own", 2, SetRole::HeldOut, 2, 800),
    ];
    assert_eq!(default_set(&c), Some("public"));
}

#[test]
fn among_equals_held_out_then_own_camera_then_size() {
    let c = [
        cand("public", 2, SetRole::Public, 2, 900),
        cand("own", 2, SetRole::OwnCamera, 2, 300),
        cand("held", 2, SetRole::HeldOut, 2, 23),
    ];
    assert_eq!(default_set(&c), Some("held"));
    assert_eq!(default_set(&c[..2]), Some("own"));
    let s = [
        cand("small", 2, SetRole::Public, 2, 10),
        cand("big", 2, SetRole::Public, 2, 20),
    ];
    assert_eq!(default_set(&s), Some("big"));
}

#[test]
fn a_set_with_training_frames_gives_way_to_a_clean_one() {
    // The real case: 251 frames with custom's training frames, 23 clean ones of the same export.
    let c = [
        cand("all", 2, SetRole::OwnCamera, 1, 251),
        cand("val", 2, SetRole::HeldOut, 2, 23),
    ];
    assert_eq!(default_set(&c), Some("val"));
    // The clean set wins even when the contaminated one is called held-out.
    let c = [
        cand("a", 2, SetRole::HeldOut, 1, 100),
        cand("b", 2, SetRole::Public, 2, 100),
    ];
    assert_eq!(default_set(&c), Some("b"));
}

#[test]
fn no_scored_model_no_default() {
    assert_eq!(default_set(&[]), None);
    assert_eq!(default_set(&[cand("a", 0, SetRole::HeldOut, 0, 9)]), None);
}

#[test]
fn ties_keep_the_first() {
    let c = [
        cand("a", 2, SetRole::Public, 2, 10),
        cand("b", 2, SetRole::Public, 2, 10),
    ];
    assert_eq!(default_set(&c), Some("a"));
}

fn info(file: &str, tags: &[&str], labelled: bool) -> ImageInfo {
    ImageInfo {
        file: file.into(),
        width: 10,
        height: 10,
        tags: tags.iter().map(ToString::to_string).collect(),
        objects: labelled.then(Vec::new),
        scene: None,
        group: None,
    }
}

fn set(id: &str, kind: SetKind, images: Vec<ImageInfo>) -> ImageSetInfo {
    ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: id.into(),
        title: format!("{id} title"),
        kind,
        dir: None,
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: crate::benchmark::images::GroundTruth::Yolo,
        scored_labels: None,
        images,
    }
}

#[test]
fn sets_are_datasets_their_held_out_frames_and_the_lists_models_ran() {
    let mut r = super::super::tests::results();
    r.image_sets = vec![
        set(
            "dir:/export",
            SetKind::Dir,
            vec![
                info("a.jpg", &["split:train"], true),
                info("b.jpg", &["split:val"], true),
                info("c.jpg", &[], false),
            ],
        ),
        set(
            "heldout-x",
            SetKind::Dir,
            vec![info("d.jpg", &["split:val"], true)],
        ),
        set("coco", SetKind::Builtin, vec![info("e.jpg", &[], true)]),
        set("sample", SetKind::Sample, vec![info("f.jpg", &[], false)]),
    ];
    r.models.push(super::super::tests::model(
        "m",
        &["coco", "dir:/export"],
        Vec::new(),
    ));
    let s = compare_sets(&r);
    let ids: Vec<&str> = s.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "dir:/export#split:val",
            "dir:/export",
            "heldout-x",
            "coco",
            "coco+dir:/export"
        ],
        "the label-free sample is left out; a set wholly held out has no slice"
    );
    assert_eq!(s[0].role, SetRole::HeldOut);
    assert_eq!(s[0].images.len(), 1);
    assert_eq!(s[0].title, "Held-out frames of dir:/export title");
    assert_eq!(s[1].role, SetRole::OwnCamera);
    assert_eq!(s[1].images.len(), 2, "only labelled images");
    assert_eq!(s[2].role, SetRole::HeldOut);
    assert_eq!(s[3].role, SetRole::Public);
    assert_eq!(s[4].images.len(), 3);
    assert_eq!(s[4].title, "coco title + dir:/export title");
}
