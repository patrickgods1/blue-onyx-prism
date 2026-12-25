//! Tests of "Your cameras" on the Benchmark pages ([`super`]): changed labels, a re-score, a stale
//! snapshot, the images and the Run step's row.

use super::super::tests::{call, get, post, state};
use super::*;
use crate::benchmark::cameras::tests::{
    flat, labels_path, lb, put, ready, reviewed, scored_results,
};
use crate::benchmark::images::CamerasLoaded;
use crate::collect::labels::{self, BoxState};

/// Two reviewed frames of the state's dataset folder, a scored run of them saved with its
/// snapshot; returns the dataset folder.
fn seeded(st: &Arc<AppState>) -> std::path::PathBuf {
    let cfg = st.config_read().clone();
    let dir = cfg.collect.resolved_review_dir(&cfg.data_root());
    let person = lb("person", [4.0, 4.0, 40.0, 40.0], BoxState::Accepted);
    put(
        &dir,
        "day/front/2026-11-01/a",
        &reviewed(vec![person.clone()]),
    );
    put(&dir, "day/front/2026-11-02/b", &reviewed(vec![person]));
    let src = Source::of(&cfg);
    let l = ready(crate::benchmark::cameras::load(&src));
    let (results, m) = scored_results(&l.set);
    let path = results_path(&st.config_path);
    let id = crate::benchmark::cameras::write_snapshot(
        &path,
        std::slice::from_ref(&l.set),
        Some(&CamerasLoaded {
            source: src.clone(),
            reviewed: l.reviewed.clone(),
        }),
        None,
    )
    .unwrap()
    .unwrap();
    let mut results = results;
    crate::benchmark::cameras::snapshot::stamp(&mut results, &id);
    results.save(&path).unwrap();
    crate::benchmark::search::StoredPreds::merge(None, &results, &[m])
        .save(&crate::benchmark::search::preds_path(&st.config_path))
        .unwrap();
    live::walk(&src);
    dir
}

fn st_with_classes() -> Arc<AppState> {
    let st = state();
    st.config
        .update("test", |c| {
            c.collect.classes = vec!["person".into(), "car".into()];
            Ok(())
        })
        .unwrap();
    st
}

#[tokio::test]
async fn labels_changed_counts_edits_and_a_rescore_catches_up() {
    let st = st_with_classes();
    let dir = seeded(&st);
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["labelsChanged"]["frames"], 0, "{}", v["labelsChanged"]);
    // An edit through the label write path, seen by the next walk.
    labels::update(&labels_path(&dir, "day/front/2026-11-02/b"), |f| {
        let mut f = f.unwrap();
        f.boxes
            .push(lb("person", [44.0, 4.0, 60.0, 40.0], BoxState::Accepted));
        Ok(Some(f))
    })
    .unwrap();
    live::walk(&Source::of(&st.config_read()));
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let c = &v["labelsChanged"];
    assert_eq!(
        (c["frames"].as_u64(), c["changed"].as_u64()),
        (Some(1), Some(1)),
        "{c}"
    );
    let (s, v) = call(&st, post("/v1/benchmark/rescore", "")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["rescored"]["runs"], 1, "{v}");
    assert_eq!(v["rescored"]["changes"]["changed"], 1, "{v}");
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["labelsChanged"]["frames"], 0, "{}", v["labelsChanged"]);
    // The folder gone: refused as folder_missing, never an empty set.
    st.config
        .update("test", |c| {
            c.collect.review_dir = Some(dir.join("unplugged"));
            Ok(())
        })
        .unwrap();
    let (s, v) = call(&st, post("/v1/benchmark/rescore", "")).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
    assert_eq!(v["folder_missing"], true);
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(
        v["labelsChanged"]["folderMissing"], true,
        "{}",
        v["labelsChanged"]
    );
}

/// D2: a run does not start while a Re-score holds the saved results (and a Re-score checks
/// for a run under the same lock).
#[tokio::test]
async fn a_start_is_refused_while_a_rescore_holds_the_results() {
    use crate::benchmark::results_io::{Holder, lock};
    let st = st_with_classes();
    seeded(&st);
    let held = lock(&results_path(&st.config_path), Holder::Rescore).unwrap();
    let (s, v) = call(&st, post("/v1/benchmark", "dataset=sample")).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap_or_default()
            .contains("re-scored"),
        "{v}"
    );
    assert!(!st.benchmark.is_running());
    drop(held);
}

/// D3: results whose snapshot was replaced without them (an interrupted save) are reported
/// stale through `labelsChanged`, so the page offers a Re-score, which clears it.
#[tokio::test]
async fn a_snapshot_the_results_were_not_saved_with_is_reported_stale() {
    let st = st_with_classes();
    seeded(&st);
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert!(
        v["labelsChanged"].get("stale").is_none(),
        "{}",
        v["labelsChanged"]
    );
    let gt = snapshot::path_beside(&results_path(&st.config_path));
    let mut snap = GtSnapshot::load(&gt).unwrap().unwrap();
    snap.created = "2030-01-01T00:00:00Z".into();
    snap.save(&gt).unwrap();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let c = &v["labelsChanged"];
    assert_eq!(c["stale"], true, "{c}");
    assert_eq!(c["frames"], 2, "{c}");
    assert!(c["message"].as_str().unwrap().contains("Re-score"), "{c}");
    let (s, v) = call(&st, post("/v1/benchmark/rescore", "")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert!(
        v["labelsChanged"].get("stale").is_none(),
        "{}",
        v["labelsChanged"]
    );
}

#[tokio::test]
async fn the_image_route_serves_only_frames_of_the_snapshot() {
    let st = st_with_classes();
    let dir = seeded(&st);
    let url = |file: &str| format!("/v1/benchmark/image?set={ID}&file={file}");
    let (s, _) = call(&st, get(&url(&flat("day/front/2026-11-01/a")))).await;
    assert_eq!(s, StatusCode::OK);
    // A frame of the folder no run scored, a traversal, a nested path, another file.
    put(
        &dir,
        "day/front/2026-11-03/c",
        &reviewed(vec![lb(
            "person",
            [4.0, 4.0, 40.0, 40.0],
            BoxState::Accepted,
        )]),
    );
    for bad in [
        flat("day/front/2026-11-03/c"),
        "..%2F..%2Fcfg.json".to_string(),
        "day%2Ffront%2F2026-11-01%2Fa.jpg".to_string(),
        "day.front.2026-11-01.a.labels.json".to_string(),
    ] {
        let (s, v) = call(&st, get(&url(&bad))).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{bad}: {v}");
    }
    // A frame of the results that is no longer in the snapshot is not served either.
    let gt = snapshot::path_beside(&results_path(&st.config_path));
    let mut snap = GtSnapshot::load(&gt).unwrap().unwrap();
    snap.frames
        .retain(|f| f.file != flat("day/front/2026-11-01/a"));
    snap.save(&gt).unwrap();
    let (s, _) = call(&st, get(&url(&flat("day/front/2026-11-01/a")))).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (s, _) = call(&st, get(&url(&flat("day/front/2026-11-02/b")))).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn the_run_step_lists_your_cameras_first() {
    let st = st_with_classes();
    seeded(&st);
    let (s, v) = call(&st, get("/benchmark/run")).await;
    assert_eq!(s, StatusCode::OK);
    let html = v.as_str().unwrap();
    let cams = html
        .find("name=\"dataset\" value=\"cameras\"")
        .expect("listed");
    let coco = html.find("name=\"dataset\" value=\"coco-cctv\"").unwrap();
    assert!(cams < coco, "first");
    assert!(
        html.contains("name=\"dataset\" value=\"cameras\" data-images=\"2\" checked"),
        "selected by default, with its frame count for the estimate"
    );
    assert!(
        html.contains("2 frames \u{b7} 1 camera \u{b7} 2 camera days"),
        "the line"
    );
    // Counted: no reload link.
    assert!(!html.contains("reload for the numbers"), "{html}");
    // No reviewed frame: shown, not selectable, with what to do.
    let st = state();
    let (_, v) = call(&st, get("/benchmark/run")).await;
    let html = v.as_str().unwrap();
    assert!(
        html.contains("name=\"dataset\" value=\"cameras\" data-images=\"0\" disabled"),
        "disabled"
    );
    assert!(html.contains("No reviewed frame yet"));
}
