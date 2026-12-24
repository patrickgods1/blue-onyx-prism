//! Test of the JSONL files ([`super`]): where a write counts its waits in vain.

use super::super::REVIEW_QUEUE_FILE;
use super::*;
use std::path::PathBuf;

/// Frames of every camera day of a dataset that refuses count together.
#[test]
fn a_write_counts_its_waits_with_the_whole_dataset() {
    let root = Path::new("data");
    let place = |path: PathBuf| write_options(&path).place.map(Path::to_path_buf);
    let label = root.join("ir/cam/2026-10-22/a.labels.json");
    assert_eq!(place(label), Some(root.to_path_buf()));
    assert_eq!(
        place(root.join(REVIEW_QUEUE_FILE)),
        Some(root.to_path_buf())
    );
    // Not in the layout: the file's own folder.
    assert_eq!(
        place(root.join("run/history.jsonl")),
        Some(root.join("run"))
    );
}
