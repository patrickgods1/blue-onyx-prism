//! Tests of the steps after an import chain ([`super`]): their order and scope, failures as
//! warnings, and hidden classes.

use super::*;
use crate::collect::labels::Triage;
use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
use crate::config::Config;
use std::sync::Mutex;

/// Records the folder it saved; fails when `fail`.
struct Writer {
    saved: Mutex<Option<PathBuf>>,
    fail: bool,
}

impl ConfigWriter for Writer {
    fn update(
        &self,
        edit: &mut dyn FnMut(&mut Config) -> anyhow::Result<()>,
    ) -> anyhow::Result<(Config, String)> {
        if self.fail {
            anyhow::bail!("the config file is read-only");
        }
        let mut c = Config::default();
        edit(&mut c)?;
        *self.saved.lock().unwrap() = c.collect.review_dir.clone();
        Ok((c, "saved".into()))
    }
}

/// A chain's accept honours the hidden classes as the Review page's does.
#[test]
fn the_accept_step_never_accepts_a_hidden_class() {
    use crate::collect::labels::{BoxState, Status};
    let dir = std::env::temp_dir().join(format!("bop-finish-{}", uuid::Uuid::new_v4()));
    let rel = put_frame(&dir, "a", None, vec![auto_box("car", 0.9, Triage::Accept)]);
    let f = Finish {
        accept_auto: true,
        ..Finish::default()
    };
    let classes = vec!["person".to_string(), "car".into()];
    let lines = f.apply(&dir, None, &classes, &["car".to_string()]);
    // One count, no warning that something failed.
    assert_eq!(
        lines.get(1..),
        Some(&["1 frame(s) cannot be accepted in bulk and are left for you to review".into()][..]),
        "{lines:?}"
    );
    let l = labels_of(&dir, &rel);
    assert_eq!(l.boxes[0].state, BoxState::Pending);
    assert_ne!(l.status, Status::Reviewed);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn steps_run_in_order_scoped_to_the_import_and_failures_are_warnings() {
    let dir = std::env::temp_dir().join(format!("bop-finish-{}", uuid::Uuid::new_v4()));
    let mine = put_frame(
        &dir,
        "a",
        Some("import:x"),
        vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.2, Triage::Review),
        ],
    );
    let theirs = put_frame(
        &dir,
        "b",
        Some("import:y"),
        vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.2, Triage::Review),
        ],
    );
    assert!(Finish::default().is_empty());
    assert!(
        Finish::default()
            .apply(&dir, Some("x"), &[], &[])
            .is_empty()
    );
    let w = Arc::new(Writer {
        saved: Mutex::new(None),
        fail: false,
    });
    let f = Finish {
        reject_below: Some(0.3),
        accept_auto: true,
        review_folder: Some(dir.clone()),
        config_writer: Some(w.clone()),
    };
    assert!(!f.is_empty());
    assert!(format!("{f:?}").contains("config_writer: true"));
    let classes = vec!["person".to_string(), "car".into()];
    let lines = f.apply(&dir, Some("x"), &classes, &[]);
    assert_eq!(
        lines,
        [
            "rejected 1 auto box(es) scoring below 0.3 on 1 frame(s) of import x".to_string(),
            "accepted 1 frame(s) of import x whose boxes were all auto: accept (1 boxes; \
                 saved as reviewed)"
                .into(),
            format!("the Review tab now shows {}", dir.display()),
        ]
    );
    assert_eq!(
        labels_of(&dir, &mine).status,
        crate::collect::labels::Status::Reviewed
    );
    let t = labels_of(&dir, &theirs);
    assert_eq!(
        t.status,
        crate::collect::labels::Status::Unreviewed,
        "another import's frame"
    );
    assert!(
        t.boxes
            .iter()
            .all(|b| b.state == crate::collect::labels::BoxState::Pending)
    );
    assert_eq!(*w.saved.lock().unwrap(), Some(dir.clone()));

    // The folder switch fails or has no writer: a warning line.
    let mut g = Finish {
        review_folder: Some(dir.clone()),
        config_writer: Some(Arc::new(Writer {
            saved: Mutex::new(None),
            fail: true,
        })),
        ..Finish::default()
    };
    let l = g.apply(&dir, None, &classes, &[]);
    assert_eq!(l.len(), 1);
    assert!(
        l[0].starts_with("warning: the Review tab was not switched"),
        "{l:?}"
    );
    assert!(l[0].contains("read-only"), "{l:?}");
    g.config_writer = None;
    assert!(g.apply(&dir, None, &classes, &[])[0].starts_with("warning: "));

    // Without a scope, every frame: the other import's frame now.
    let h = Finish {
        reject_below: Some(0.3),
        ..Finish::default()
    };
    assert_eq!(
        h.apply(&dir, None, &classes, &[]),
        ["rejected 1 auto box(es) scoring below 0.3 on 1 frame(s)"]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lines_are_appended_to_the_outcome() {
    let mut out = TaskOutcome {
        summary: "2 frames labelled".into(),
        result: serde_json::json!({ "frames": 2, "warnings": ["w0"] }),
    };
    append(&mut out, vec![]);
    assert_eq!(out.summary, "2 frames labelled");
    append(
        &mut out,
        vec!["accepted 2 frame(s)".into(), "warning: not switched".into()],
    );
    assert_eq!(
        out.summary,
        "2 frames labelled; then: accepted 2 frame(s); warning: not switched"
    );
    assert_eq!(
        out.result["warnings"],
        serde_json::json!(["w0", "not switched"])
    );
    assert_eq!(out.result["finish"].as_array().unwrap().len(), 2);
    assert_eq!(out.result["frames"], 2);
}
