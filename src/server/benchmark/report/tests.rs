//! Tests of saving the HTML report ([`super`]): its file name and the folders it may go to.

use super::super::tests::{call, post, state};
use super::*;
use crate::server::save_config;

fn enc(p: &Path) -> String {
    crate::server::encode_uri_component(&p.display().to_string())
}

/// The state's folder as the data root (a browsable root).
fn rooted() -> (Arc<AppState>, PathBuf) {
    let st = state();
    let dir =
        crate::server::browse::plain(&st.config_path.parent().unwrap().canonicalize().unwrap());
    let d = dir.clone();
    save_config(&st, "test", move |c| {
        c.download_dir = Some(d);
        Ok(())
    })
    .unwrap();
    (st, dir)
}

#[test]
fn report_file_name_is_zone_stamped() {
    use chrono::TimeZone;
    let at = chrono::Utc.with_ymd_and_hms(2026, 10, 25, 9, 3, 7).unwrap();
    assert_eq!(
        report_path(Path::new("out"), crate::clock::Zone::Utc, at),
        Path::new("out").join("benchmark-report-20261025-090307.html")
    );
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    assert_eq!(
        report_path(Path::new("out"), la, at),
        Path::new("out").join("benchmark-report-20261025-020307.html")
    );
}

#[tokio::test]
async fn saves_the_report_into_an_allowed_folder() {
    let (st, dir) = rooted();
    let out = dir.join("reports");
    std::fs::create_dir_all(&out).unwrap();

    // No results yet: a clear 404.
    let (s, v) = call(
        &st,
        post("/v1/benchmark/report", &format!("dir={}", enc(&out))),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("No benchmark results"),
        "{v}"
    );

    let (results, _) = crate::benchmark::search::tests::fixture();
    results.save(&results_path(&st.config_path)).unwrap();
    let (s, v) = call(
        &st,
        post("/v1/benchmark/report", &format!("dir={}", enc(&out))),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    let path = PathBuf::from(v["path"].as_str().unwrap());
    assert_eq!(path.parent(), Some(out.as_path()));
    let name = path.file_name().unwrap().to_str().unwrap();
    assert!(
        name.starts_with("benchmark-report-") && name.ends_with(".html") && !name.contains('Z'),
        "{name}"
    );
    let html = std::fs::read_to_string(&path).unwrap();
    assert!(html.contains("Blue Onyx Prism benchmark report"));
    // Nothing else (no temporary file) is left in the folder.
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);

    // No folder, or a file instead of a folder.
    let (s, _) = call(&st, post("/v1/benchmark/report", "dir=")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, v) = call(
        &st,
        post("/v1/benchmark/report", &format!("dir={}", enc(&path))),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["message"].as_str().unwrap().contains("not a folder"),
        "{v}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// B4: the values to save are picked for the config's goal, as the page's are.
#[tokio::test]
async fn the_report_picks_for_the_configs_goal() {
    let (st, dir) = rooted();
    let out = dir.join("reports");
    std::fs::create_dir_all(&out).unwrap();
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.save(&results_path(&st.config_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&st.config_path))
        .unwrap();
    for (goal, unmet) in [("f1", false), ("precision:0.95", true)] {
        save_config(&st, "test", move |c| {
            c.benchmark.goal.optimize_for = goal.parse().unwrap();
            Ok(())
        })
        .unwrap();
        let (s, v) = call(
            &st,
            post("/v1/benchmark/report", &format!("dir={}", enc(&out))),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let html = std::fs::read_to_string(v["path"].as_str().unwrap()).unwrap();
        assert!(html.contains("Confidence threshold to save"), "{goal}");
        assert!(!html.contains("no stored predictions"), "{goal}");
        // dfine-s is never that precise.
        assert_eq!(html.contains("the target is not met"), unmet, "{goal}");
    }
}

/// P11: results or stored predictions that are there and do not load are no report without them: the
/// answer says which file and why, and nothing is written. Without the predictions file (older
/// results) the report is made.
#[tokio::test]
async fn no_report_from_files_that_do_not_load() {
    let (st, dir) = rooted();
    let out = dir.join("reports");
    std::fs::create_dir_all(&out).unwrap();
    let results = results_path(&st.config_path);
    let preds = crate::benchmark::search::preds_path(&st.config_path);
    let (r, _) = crate::benchmark::search::tests::fixture();
    let ask = || post("/v1/benchmark/report", &format!("dir={}", enc(&out)));
    for (file, what) in [
        (&results, "benchmark results did not load"),
        (&preds, "stored predictions did not load"),
    ] {
        r.save(&results).unwrap();
        std::fs::write(file, "{ broken").unwrap();
        let (s, v) = call(&st, ask()).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.starts_with("The report was not saved."), "{m}");
        assert!(m.contains(what), "{m}");
        assert!(m.contains(&file.display().to_string()), "{m}");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 0);
    }
    std::fs::remove_file(&preds).unwrap();
    let (s, v) = call(&st, ask()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
}

/// No report inside the data root's protected folders, also through a link; the folder
/// holding the data root stays fine.
#[tokio::test]
async fn report_into_a_protected_folder_is_refused() {
    let (st, dir) = rooted();
    let outer = crate::test_dirs::TempDir::new("report-protected");
    let root = outer.join("data");
    for d in ["tools/x", "openvino"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    crate::test_dirs::link_dir(&root.join("tools"), &root.join("link"));
    crate::server::pick::record_pick(&outer.display().to_string());
    let r = root.clone();
    save_config(&st, "test", move |c| {
        c.download_dir = Some(r);
        Ok(())
    })
    .unwrap();
    let (results, _) = crate::benchmark::search::tests::fixture();
    results.save(&results_path(&st.config_path)).unwrap();
    for bad in ["tools", "tools/x", "openvino", "link", "link/x"] {
        let body = format!("dir={}", enc(&root.join(bad)));
        let (s, v) = call(&st, post("/v1/benchmark/report", &body)).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{bad}: {v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains("the programs it runs"), "{bad}: {m}");
    }
    assert_eq!(std::fs::read_dir(root.join("tools/x")).unwrap().count(), 0);
    let body = format!("dir={}", enc(&outer));
    let (s, v) = call(&st, post("/v1/benchmark/report", &body)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Outside every browsable root: refused. (Unix only: on Windows every drive is a root.)
#[cfg(unix)]
#[tokio::test]
async fn refuses_a_folder_outside_the_roots() {
    let (st, dir) = rooted();
    let (results, _) = crate::benchmark::search::tests::fixture();
    results.save(&results_path(&st.config_path)).unwrap();
    let outside = crate::test_dirs::TempDir::new("bench-out");
    let (s, v) = call(
        &st,
        post("/v1/benchmark/report", &format!("dir={}", enc(&outside))),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN, "{v}");
    let m = v["message"].as_str().unwrap();
    assert!(
        m.contains("outside the browsable folders") && m.contains("Browse..."),
        "{m}"
    );
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
