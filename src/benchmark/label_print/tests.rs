//! Tests of the label fingerprint ([`super`]): what changes it and what does not.

use super::*;
use crate::benchmark::images::GroundTruth;

fn gt(label: &str, x: f32) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: [x, 10.1, x + 20.3, 50.7],
        ignore: false,
        crowd: false,
    }
}

fn set(images: Vec<(&str, Option<Vec<GtBox>>)>) -> ImageSet {
    let one = ImageSet::sample().images.remove(0);
    ImageSet {
        ground_truth: GroundTruth::Yolo,
        scored_labels: Some(vec!["person".into(), "car".into()]),
        images: images
            .into_iter()
            .map(|(file, gt)| SetImage {
                file: file.into(),
                gt,
                ..one.clone()
            })
            .collect(),
        ..ImageSet::sample()
    }
}

fn base() -> ImageSet {
    set(vec![
        ("s0-a.jpg", Some(vec![gt("person", 1.0), gt("car", 200.0)])),
        ("s0-b.jpg", Some(vec![])),
    ])
}

fn print(s: &ImageSet) -> String {
    of(s, &s.images).expect("a labelled set")
}

#[test]
fn a_changed_label_or_image_changes_the_print() {
    let first = print(&base());
    assert_eq!(first.len(), DIGITS);
    type Edit = fn(&mut ImageSet);
    let edits: [(&str, Edit); 9] = [
        ("a moved box", |s| {
            s.images[0].gt.as_mut().unwrap()[0].bbox[0] += 0.1
        }),
        ("another class", |s| {
            s.images[0].gt.as_mut().unwrap()[0].label = "dog".into()
        }),
        ("ignored", |s| {
            s.images[0].gt.as_mut().unwrap()[0].ignore = true
        }),
        ("a crowd", |s| {
            s.images[0].gt.as_mut().unwrap()[0].crowd = true
        }),
        ("a new box", |s| {
            s.images[1].gt = Some(vec![gt("person", 3.0)])
        }),
        ("a removed box", |s| {
            s.images[0].gt.as_mut().unwrap().pop();
        }),
        ("another image", |s| s.images[1].file = "s0-c.jpg".into()),
        ("an added image", |s| {
            let mut i = s.images[1].clone();
            i.file = "s0-c.jpg".into();
            s.images.push(i);
        }),
        ("other scored classes", |s| s.scored_labels = None),
    ];
    let mut seen = vec![first];
    for (what, edit) in edits {
        let mut s = base();
        edit(&mut s);
        let p = print(&s);
        assert!(!seen.contains(&p), "{what}");
        seen.push(p);
    }
}

#[test]
fn the_order_and_the_place_of_the_export_do_not() {
    let mut s = base();
    s.images.reverse();
    s.images[1].gt.as_mut().unwrap().reverse();
    s.scored_labels.as_mut().unwrap().reverse();
    assert_eq!(print(&s), print(&base()));
    s.images[0].file = "s1-b.jpg".into();
    s.images[1].file = "s12-a.jpg".into();
    assert_eq!(print(&s), print(&base()));
    // An image without labels is not scored.
    s.images.push(SetImage {
        file: "x.jpg".into(),
        gt: None,
        ..s.images[0].clone()
    });
    assert_eq!(print(&s), print(&base()));
}

#[test]
fn two_images_of_one_name_both_count() {
    let two = |a: f32, b: f32| {
        print(&set(vec![
            ("s0-a.jpg", Some(vec![gt("person", a)])),
            ("s1-a.jpg", Some(vec![gt("person", b)])),
        ]))
    };
    assert_eq!(two(1.0, 2.0), two(2.0, 1.0), "whichever export came first");
    assert_ne!(two(1.0, 2.0), two(1.0, 1.0));
    assert_ne!(
        two(1.0, 1.0),
        print(&set(vec![("s0-a.jpg", Some(vec![gt("person", 1.0)]))]))
    );
}

#[test]
fn only_a_set_with_labels_of_its_own_has_one() {
    let mut reference = base();
    reference.id = "r".into();
    reference.ground_truth = GroundTruth::Pseudo("yolo26s".into());
    let mut own = base();
    own.id = "own".into();
    let unlabelled = set(vec![("a.jpg", None)]);
    let got = of_sets(&[reference, own.clone(), unlabelled]);
    assert_eq!(got, [("own".to_string(), print(&own))].into());
    // Two states of the labels are neither of them.
    let m = mixed("a", "b");
    assert!(m != "a" && m != "b" && m.len() == DIGITS);
}
