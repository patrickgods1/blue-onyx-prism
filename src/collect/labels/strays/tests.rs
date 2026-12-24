//! Tests of the stray images ([`super`]) in temporary dataset folders: what is a stray, what is
//! unlisted, and what is not followed.

use super::*;
use crate::collect::layout::ReviewLine;
use crate::collect::record::IndexLine;
use std::path::PathBuf;

/// A folder of its own, removed when the test ends.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("bop-strays-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn put(&self, rel: &str) {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }

    /// An index line for `id` in the day folder `day` (`scene/camera/date`), naming
    /// `scene`/`camera`.
    fn index(&self, day: &str, scene: &str, camera: &str, id: &str) {
        let line = IndexLine {
            id: id.into(),
            timestamp: "2026-11-20T00:00:00Z".into(),
            scene: scene.into(),
            camera: camera.into(),
            model: "m".into(),
            buckets: Vec::new(),
            labels: Vec::new(),
            bytes: 1,
        };
        let path = self.0.join(day).join(INDEX_FILE);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut text = std::fs::read_to_string(&path).unwrap_or_default();
        text.push_str(&serde_json::to_string(&line).unwrap());
        text.push('\n');
        std::fs::write(path, text).unwrap();
    }

    fn queue(&self, frame: &str) {
        let r = layout::parse_rel(frame).unwrap();
        let line = ReviewLine {
            version: layout::REVIEW_VERSION,
            frame: frame.into(),
            sidecar: frame.replace(".jpg", ".json"),
            id: r.stem,
            buckets: Vec::new(),
            scene: r.scene,
            camera: r.camera,
            queued_at: "2026-11-20T00:00:00Z".into(),
        };
        let path = self.0.join(REVIEW_QUEUE_FILE);
        let mut text = std::fs::read_to_string(&path).unwrap_or_default();
        text.push_str(&serde_json::to_string(&line).unwrap());
        text.push('\n');
        std::fs::write(path, text).unwrap();
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            // A test may have made a folder unlistable.
            for day in layout::day_dirs(&self.0) {
                let _ = std::fs::set_permissions(day, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const DAY: &str = "day/drive/2026-11-20";

#[test]
fn an_empty_or_missing_folder_has_none() {
    let d = Dir::new();
    assert_eq!(find(&d.0), Strays::default());
    assert_eq!(find(&d.0.join("gone")), Strays::default());
}

#[test]
fn indexed_and_queued_frames_are_no_strays_and_the_rest_are_in_sorted_order() {
    let d = Dir::new();
    // Indexed, with its sidecar and label file beside it (not images).
    d.put(&format!("{DAY}/20261120T000000000Z_a.jpg"));
    d.put(&format!("{DAY}/20261120T000000000Z_a.json"));
    d.put(&format!("{DAY}/20261120T000000000Z_a.labels.json"));
    d.index(DAY, "day", "drive", "20261120T000000000Z_a");
    // Queued only: its line in the review queue, none in the index.
    d.put(&format!("{DAY}/20261120T000000000Z_q.jpg"));
    d.queue(&format!("{DAY}/20261120T000000000Z_q.jpg"));
    // Strays: no line, another image type, wrong depths.
    for rel in [
        format!("{DAY}/copied.jpg"),
        format!("{DAY}/photo.png"),
        "top.jpg".to_string(),
        "night/scene-level.jpeg".to_string(),
        "ir/gate/camera-level.bmp".to_string(),
    ] {
        d.put(&rel);
    }
    // Not walked: other subfolders, other files.
    d.put("export/images/x.jpg");
    d.put("refine/a.png");
    d.put(&format!("{DAY}/sub/deeper.jpg"));
    d.put("day/Not A Camera/y.jpg");
    d.put("day/drive/not-a-date/z.jpg");
    d.put(&format!("{DAY}/notes.txt"));
    let s = find(&d.0);
    assert_eq!(s.count, 5, "{s:?}");
    assert_eq!(
        s.sample,
        [
            "day/drive/2026-11-20/copied.jpg",
            "day/drive/2026-11-20/photo.png",
            "ir/gate/camera-level.bmp",
            "night/scene-level.jpeg",
            "top.jpg",
        ]
    );
    assert_eq!(s.unreadable, 0);
}

#[test]
fn a_frame_with_its_sidecar_and_no_line_is_unlisted_not_a_stray() {
    let d = Dir::new();
    // Whole frame, line lost: image + sidecar.
    d.put(&format!("{DAY}/20261120T000000000Z_w.jpg"));
    d.put(&format!("{DAY}/20261120T000000000Z_w.json"));
    // A label file is no sidecar; a png or an upper-case name is no frame of the writer.
    d.put(&format!("{DAY}/20261120T000100000Z_l.jpg"));
    d.put(&format!("{DAY}/20261120T000100000Z_l.labels.json"));
    d.put(&format!("{DAY}/20261120T000200000Z_p.png"));
    d.put(&format!("{DAY}/20261120T000200000Z_p.json"));
    // Indexed: neither.
    d.put(&format!("{DAY}/20261120T000300000Z_i.jpg"));
    d.put(&format!("{DAY}/20261120T000300000Z_i.json"));
    d.index(DAY, "day", "drive", "20261120T000300000Z_i");
    let f = scan(&d.0);
    assert_eq!(f.unlisted, [format!("{DAY}/20261120T000000000Z_w.jpg")]);
    assert_eq!(
        f.strays,
        [
            format!("{DAY}/20261120T000100000Z_l.jpg"),
            format!("{DAY}/20261120T000200000Z_p.png"),
        ]
    );
    let s = find(&d.0);
    assert_eq!((s.count, s.unlisted), (2, 1), "{s:?}");
    assert_eq!(s.unlisted_sample, f.unlisted);
}

#[test]
fn extensions_are_read_in_any_case() {
    let d = Dir::new();
    for name in ["a.PNG", "b.Jpeg", "c.BMP", "d.jpG", "e.gif", "f"] {
        d.put(&format!("{DAY}/{name}"));
    }
    let s = find(&d.0);
    assert_eq!(s.count, 4, "{s:?}");
    assert!(s.sample.iter().all(|p| !p.ends_with(".gif")), "{s:?}");
}

#[test]
fn an_upper_case_jpg_of_a_known_frame_is_a_stray_only_where_it_does_not_open() {
    let d = Dir::new();
    d.put(&format!("{DAY}/20261120T000000000Z_u.JPG"));
    d.index(DAY, "day", "drive", "20261120T000000000Z_u");
    let opens = std::fs::symlink_metadata(d.0.join(DAY).join("20261120T000000000Z_u.jpg")).is_ok();
    let s = find(&d.0);
    assert_eq!(s.count, u64::from(!opens), "{s:?}");
}

#[test]
fn more_than_the_sample_are_counted_and_the_first_named() {
    let d = Dir::new();
    for i in 0..12 {
        d.put(&format!("{DAY}/s{i:02}.jpg"));
    }
    let s = find(&d.0);
    assert_eq!(s.count, 12);
    assert_eq!(s.sample.len(), SAMPLE);
    assert_eq!(s.sample[0], format!("{DAY}/s00.jpg"));
    assert_eq!(s.sample[4], format!("{DAY}/s04.jpg"));
}

#[test]
fn a_line_of_another_day_folder_names_the_frame_it_points_at() {
    let d = Dir::new();
    d.put(&format!("{DAY}/20261120T000000000Z_f.jpg"));
    // The line is in the yard's index, and names the drive's frame.
    d.index(
        "day/yard/2026-11-20",
        "day",
        "drive",
        "20261120T000000000Z_f",
    );
    // A frame of the yard no line names: still a stray.
    d.put("day/yard/2026-11-20/lost.jpg");
    let s = find(&d.0);
    assert_eq!(s.sample, ["day/yard/2026-11-20/lost.jpg"], "{s:?}");
}

#[test]
fn a_frame_line_of_another_day_does_not_cover_a_same_named_image_here() {
    let d = Dir::new();
    d.put(&format!("{DAY}/20261120T000000000Z_x.jpg"));
    d.index(
        "day/yard/2026-11-20",
        "day",
        "yard",
        "20261120T000000000Z_x",
    );
    d.queue("ir/drive/2026-11-20/20261120T000000000Z_x.jpg");
    assert_eq!(find(&d.0).count, 1);
}

#[cfg(unix)]
#[test]
fn symlinked_files_and_folders_are_not_followed() {
    let d = Dir::new();
    let outside = Dir::new();
    outside.put("real.jpg");
    outside.put("2026-11-21/inside.jpg");
    std::fs::create_dir_all(d.0.join(DAY)).unwrap();
    std::os::unix::fs::symlink(outside.0.join("real.jpg"), d.0.join(DAY).join("link.jpg")).unwrap();
    std::os::unix::fs::symlink(outside.0.join("real.jpg"), d.0.join("top-link.jpg")).unwrap();
    // A symlinked day folder and a symlinked scene folder.
    std::os::unix::fs::symlink(
        outside.0.join("2026-11-21"),
        d.0.join("day/drive/2026-11-21"),
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.0.join("2026-11-21"), d.0.join("night")).unwrap();
    let s = find(&d.0);
    assert_eq!(s, Strays::default());
}

#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_listed_is_counted_not_an_error() {
    use std::os::unix::fs::PermissionsExt as _;
    let d = Dir::new();
    d.put(&format!("{DAY}/hidden.jpg"));
    d.put("day/drive/2026-11-21/seen.jpg");
    let day = d.0.join(DAY);
    std::fs::set_permissions(&day, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read_dir(&day).is_ok() {
        // Running as root: permissions do not stop a listing.
        return;
    }
    let s = find(&d.0);
    assert_eq!(s.unreadable, 1, "{s:?}");
    assert_eq!(s.sample, ["day/drive/2026-11-21/seen.jpg"]);
}

/// N87: with a day's index or the review queue unreadable nobody knows which frames have a line, so
/// none is called unlisted or a stray; what no line could name still is.
#[test]
fn frames_whose_lines_could_not_be_read_are_not_called_unlisted() {
    let d = Dir::new();
    let other = "day/drive/2026-11-21";
    for day in [DAY, other] {
        d.put(&format!("{day}/20261120T000000000Z_a.jpg"));
        d.put(&format!("{day}/20261120T000000000Z_a.json"));
        d.put(&format!("{day}/copied.jpg"));
        d.put(&format!("{day}/photo.png"));
    }
    let whole = scan(&d.0);
    assert_eq!((whole.unlisted.len(), whole.strays.len()), (2, 4));
    assert_eq!((whole.unreadable, whole.unread.len()), (0, 0));
    // One day's index: a folder in its place fails a read on every OS.
    std::fs::create_dir(d.0.join(DAY).join(INDEX_FILE)).unwrap();
    let s = scan(&d.0);
    assert_eq!(s.unlisted, [format!("{other}/20261120T000000000Z_a.jpg")]);
    assert_eq!(
        s.strays,
        [
            format!("{DAY}/photo.png"),
            format!("{other}/copied.jpg"),
            format!("{other}/photo.png"),
        ]
    );
    assert_eq!((s.unreadable, s.unread.len()), (1, 1), "{:?}", s.unread);
    assert!(s.unread[0].starts_with(DAY), "{:?}", s.unread);
    // The queue: it could name a frame of any day.
    std::fs::create_dir(d.0.join(REVIEW_QUEUE_FILE)).unwrap();
    let s = scan(&d.0);
    assert!(s.unlisted.is_empty(), "{:?}", s.unlisted);
    assert_eq!(
        s.strays,
        [format!("{DAY}/photo.png"), format!("{other}/photo.png")]
    );
    assert_eq!((s.unreadable, s.unread.len()), (2, 2), "{:?}", s.unread);
}
