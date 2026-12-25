//! Tests of the Storage card ([`super`]): what it lists, clears and removes.

use super::super::test_util::*;
use axum::body::Body;
use axum::http::{Request, StatusCode};

fn post(uri: &str, body: &str) -> Request<Body> {
    Request::post(uri)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn the_card_lists_clears_and_removes() {
    let state = test_state();
    let (root, training) = {
        let c = state.config_read();
        (c.data_root(), crate::training::training_dir(&c))
    };
    let staging = root.join("models/.m.train-staging/x.onnx");
    std::fs::create_dir_all(staging.parent().unwrap()).unwrap();
    std::fs::write(&staging, b"12345").unwrap();
    let export = training.join("exports/e1/classes.txt");
    std::fs::create_dir_all(export.parent().unwrap()).unwrap();
    std::fs::write(&export, b"person\n").unwrap();
    let uv = root.join("tools/uv-cache/wheels-v5/a.whl");
    std::fs::create_dir_all(uv.parent().unwrap()).unwrap();
    std::fs::write(&uv, b"123").unwrap();

    // The answer says `computing` while the measurement takes longer than the handler
    // waits (a loaded CI machine): ask again, as the page does.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let v = loop {
        let (code, _, body) = call(
            &state,
            Request::get("/v1/storage").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if v["computing"] != true || std::time::Instant::now() > deadline {
            break v;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    };
    let report = &v["report"];
    assert!(
        report["safe"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["id"] == "staging" && i["action"] == "clear"),
        "{v}"
    );
    assert!(
        report["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["id"] == "export:e1" && i["action"] == "remove"),
        "{v}"
    );

    assert!(
        report["safe"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["id"] == "uv-cache" && i["action"] == "clear" && i["bytes"] == 3),
        "{v}"
    );

    let (code, _, body) = call(&state, post("/v1/storage/clear", "id=staging")).await;
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(code, StatusCode::OK, "{v}");
    assert_eq!(v["freed"], 5);
    assert!(!staging.exists());

    // The uv cache, whatever its age, while no export or setup holds the export lock.
    let (code, _, body) = call(&state, post("/v1/storage/clear", "id=uv-cache")).await;
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(code, StatusCode::OK, "{v}");
    assert_eq!(v["freed"], 3);
    assert!(!root.join("tools/uv-cache").exists());

    let (code, _, _) = call(&state, post("/v1/storage/clear", "id=cache%3A..%2Fmodels")).await;
    assert_eq!(code, StatusCode::BAD_REQUEST);

    // A missing or blank field, or a form that cannot be read, is a 400 that names it
    // (an empty `name` reached the removal before and answered 409).
    for (uri, body, key) in [
        ("/v1/storage/clear", "", "`id`"),
        ("/v1/storage/clear", "id=+", "`id`"),
        ("/v1/storage/exports/remove", "name=", "`name`"),
    ] {
        let (code, _, b) = call(&state, post(uri, body)).await;
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(code, StatusCode::BAD_REQUEST, "{uri} {body}: {v}");
        assert_eq!(v["success"], false);
        assert!(v["message"].as_str().unwrap().contains(key), "{v}");
    }
    let (code, _, b) = call(
        &state,
        Request::post("/v1/storage/clear")
            .body(Body::from("id=staging"))
            .unwrap(),
    )
    .await;
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(code, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .starts_with("the request could not be read"),
        "{v}"
    );

    let (code, _, _) = call(
        &state,
        post("/v1/storage/exports/remove", "name=..%2Fexports"),
    )
    .await;
    assert_eq!(code, StatusCode::CONFLICT);
    assert!(export.is_file());
    let (code, _, body) = call(&state, post("/v1/storage/exports/remove", "name=e1")).await;
    assert_eq!(code, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(!export.exists());
    let _ = std::fs::remove_dir_all(&root);
}
