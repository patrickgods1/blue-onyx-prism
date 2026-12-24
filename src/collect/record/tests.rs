//! Tests of the per-frame record ([`super`]): the bucket decision on synthetic records, and round
//! trips.

use super::*;

fn det(label: &str, score: f32, b: BoxPx) -> Det {
    Det {
        label: label.into(),
        score,
        bbox: b,
    }
}

pub(crate) fn record() -> Record {
    Record {
        camera: "cam".into(),
        near_margin: Some(0.1),
        ..empty_record()
    }
}

const B: BoxPx = [10.0, 10.0, 50.0, 90.0];

#[test]
fn empty_frame_is_only_empty() {
    assert_eq!(decide(&record(), 0.1), vec![Bucket::Empty]);
}

#[test]
fn sure_positive() {
    let mut r = record();
    r.raw = vec![det("person", 0.9, B)];
    r.predictions = r.raw.clone();
    assert_eq!(decide(&r, 0.1), vec![Bucket::Positive]);
}

#[test]
fn near_threshold_band_is_inclusive_and_per_label() {
    let mut r = record();
    r.raw = vec![det("person", 0.6, B)];
    r.predictions = r.raw.clone();
    assert_eq!(
        decide(&r, 0.1),
        vec![Bucket::Positive, Bucket::NearThreshold]
    );
    assert_eq!(decide(&r, 0.05), vec![Bucket::Positive]);
    // A sure person does not hide an uncertain dog.
    r.raw = vec![det("person", 0.95, B), det("dog", 0.52, B)];
    r.predictions = r.raw.clone();
    assert!(decide(&r, 0.1).contains(&Bucket::NearThreshold));
    // Per label the top score counts: a second, weaker person box does not.
    r.raw = vec![det("person", 0.95, B), det("person", 0.52, B)];
    assert!(!decide(&r, 0.1).contains(&Bucket::NearThreshold));
}

#[test]
fn below_threshold_boxes_make_an_empty_frame_near_threshold() {
    let mut r = record();
    r.below_threshold = vec![det("person", 0.42, B)];
    assert_eq!(decide(&r, 0.1), vec![Bucket::Empty, Bucket::NearThreshold]);
    r.below_threshold = vec![det("person", 0.3, B)];
    assert_eq!(decide(&r, 0.1), vec![Bucket::Empty]);
}

#[test]
fn suppressed_boxes_count_and_their_scores_too() {
    let mut r = record();
    r.raw = vec![det("person", 0.55, B)];
    r.suppressed = vec![Suppressed {
        label: "person".into(),
        score: 0.55,
        bbox: B,
        reason: "night_threshold".into(),
    }];
    assert_eq!(
        decide(&r, 0.1),
        vec![Bucket::Suppressed, Bucket::NearThreshold]
    );
    // A verifier rejection alone is not `suppressed`.
    r.suppressed[0].reason = "verify".into();
    r.raw = vec![det("person", 0.9, B)];
    assert_eq!(decide(&r, 0.1), Vec::<Bucket>::new());
}

fn verify(outcomes: &[&str], found: Vec<Det>) -> VerifyInfo {
    VerifyInfo {
        verifier: "v".into(),
        mode: "frame".into(),
        failure: None,
        candidates: outcomes
            .iter()
            .map(|o| VerifyCandidate {
                label: "person".into(),
                score: 0.7,
                bbox: B,
                outcome: (*o).into(),
            })
            .collect(),
        found,
        min_confidence: 0.3,
        iou: 0.5,
    }
}

#[test]
fn verify_outcomes_and_disagreement() {
    let mut r = record();
    r.raw = vec![det("person", 0.9, B)];
    r.predictions = r.raw.clone();
    r.verify = Some(verify(&["kept"], vec![det("person", 0.8, B)]));
    assert_eq!(decide(&r, 0.1), vec![Bucket::Positive, Bucket::VerifyKept]);
    // Rejected: verify_rejected and disagreement (the reply lost the box).
    r.predictions.clear();
    r.verify = Some(verify(&["rejected"], Vec::new()));
    assert_eq!(
        decide(&r, 0.1),
        vec![Bucket::VerifyRejected, Bucket::Disagreement]
    );
    // Unverified only: nothing from the verifier.
    r.predictions = r.raw.clone();
    r.verify = Some(verify(&["unverified"], Vec::new()));
    assert_eq!(decide(&r, 0.1), vec![Bucket::Positive]);
}

#[test]
fn verifier_box_the_model_missed_is_a_disagreement() {
    let mut r = record();
    r.raw = vec![det("person", 0.9, B)];
    r.predictions = r.raw.clone();
    let car = det("car", 0.6, [60.0, 60.0, 95.0, 95.0]);
    r.verify = Some(verify(&["kept"], vec![det("person", 0.8, B), car.clone()]));
    assert!(decide(&r, 0.1).contains(&Bucket::Disagreement));
    // Below the verifier's min_confidence: not a miss.
    let mut weak = car;
    weak.score = 0.2;
    r.verify = Some(verify(&["kept"], vec![weak]));
    assert!(!decide(&r, 0.1).contains(&Bucket::Disagreement));
}

#[test]
fn routing_alone_is_no_disagreement() {
    let mut r = record();
    r.routed_from = Some("primary".into());
    r.raw = vec![det("dog", 0.9, B)];
    r.predictions = r.raw.clone();
    assert_eq!(decide(&r, 0.1), vec![Bucket::Positive]);
}

#[test]
fn record_round_trips() {
    let mut r = record();
    r.raw = vec![det("person", 0.9, B)];
    r.verify = Some(verify(&["kept"], Vec::new()));
    r.buckets = decide(&r, 0.1);
    let text = serde_json::to_string(&r).unwrap();
    assert!(text.contains("\"box\":[10.0,10.0,50.0,90.0]"), "{text}");
    assert!(text.contains("\"buckets\":[\"verify_kept\"]"), "{text}");
    let back: Record = serde_json::from_str(&text).unwrap();
    assert_eq!(back, r);
    assert_eq!(Bucket::parse("near_threshold"), Some(Bucket::NearThreshold));
    assert_eq!(Bucket::parse("x"), None);
}

// QA-183: the stored outcome strings are the verifier's own spelling, and an unknown one is
// none of them.
#[test]
fn a_candidate_is_its_stored_outcome_only() {
    let c = |o: &str| VerifyCandidate {
        label: "person".into(),
        score: 0.5,
        bbox: B,
        outcome: o.into(),
    };
    assert!(c("kept").is(Outcome::Kept));
    assert!(c("rejected").is(Outcome::Rejected));
    assert!(c("unverified").is(Outcome::Unverified));
    for o in Outcome::ALL {
        assert!(c(o.as_str()).is(o));
        assert!(!c("later").is(o));
        assert!(!c("Rejected").is(o), "exact spelling");
    }
    assert_eq!(SuppressReason::Verify.as_str(), "verify");
}

// QA-182: the one mapping from an index line to its frame.
#[test]
fn an_index_line_names_its_frame() {
    let mut r = record();
    r.id = "20261021T010203004Z_a".into();
    r.scene = "night".into();
    let line = IndexLine::of(&r, 10);
    assert_eq!(
        line.rel("2026-10-21"),
        "night/cam/2026-10-21/20261021T010203004Z_a.jpg"
    );
}
