//! What an import does not bring in a second time: our own folders inside the source.

use super::*;
use crate::test_dirs::TempDir;

/// A folder that holds the dataset and the training folder (the data root, a whole drive) gives its own
/// pictures only, in the plan and in the job; the two folders themselves are refused.
#[test]
fn an_import_of_the_folder_that_holds_the_dataset_leaves_the_dataset_out() {
    let t = TempDir::new("import-holds-dataset");
    std::fs::create_dir_all(t.join("snaps")).unwrap();
    for i in 0..2 {
        let name = format!("snaps/Gate.2024010{}_120000.jpg", i + 1);
        std::fs::write(t.join(name), jpeg(i, false)).unwrap();
    }
    let import = |p: PathBuf| plan_import(&config(&t), path_request(p), &host());
    let job = import(t.join("snaps")).unwrap();
    run(&job, &ImportFake::new(0, 0)).0.unwrap();
    std::fs::create_dir_all(t.join("training/exports")).unwrap();
    std::fs::write(t.join("training/exports/x.jpg"), jpeg(3, false)).unwrap();
    let job = import(t.to_path_buf()).unwrap();
    let rep = run(&job, &ImportFake::new(0, 0)).0.unwrap().result;
    assert_eq!(rep["images"], 2, "{rep}");
    assert_eq!(records(&t.join("dataset")).len(), 2);
    assert!(
        warnings(&rep).contains(
            &"the dataset folder and the training folder in it are left out, so that no picture \
              comes in twice"
                .to_string()
        ),
        "{rep}"
    );
    for (dir, says) in [
        ("dataset", "is the dataset folder"),
        ("dataset/day", "is in the dataset folder"),
        ("training/exports", "is in the training folder"),
    ] {
        let e = import(t.join(dir)).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
}
