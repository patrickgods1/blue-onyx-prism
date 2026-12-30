//! Test-only scratch folders: [`TempDir`] is a fresh folder under the OS temp dir that is removed
//! on drop, also when the test panics (keep them with `BOP_KEEP_TEST_DIRS=1`, as `tests/common`'s
//! `temp_dir` does), so no test leaves a folder behind. [`of_this_test`] is one without a guard.

use std::path::{Path, PathBuf};

/// A scratch folder removed when dropped.
#[derive(Debug)]
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    /// A new, empty folder `bop-<tag>-<uuid>`.
    #[allow(clippy::unwrap_used, reason = "test helper")]
    pub(crate) fn new(tag: &str) -> Self {
        let dir = Self::unmade(tag);
        std::fs::create_dir_all(&dir.0).unwrap();
        dir
    }

    /// The same, but the folder is not created (for a test that checks nothing exists yet);
    /// whatever the test creates there is removed on drop.
    pub(crate) fn unmade(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("bop-{tag}-{}", uuid::Uuid::new_v4())))
    }
}

thread_local! {
    /// The folders of [`of_this_test`].
    static OF_THIS_TEST: std::cell::RefCell<Vec<TempDir>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A new folder ([`TempDir::new`]) that goes when this thread, and so the test, ends: for a helper whose
/// callers keep no guard.
pub(crate) fn of_this_test(tag: &str) -> PathBuf {
    let dir = TempDir::new(tag);
    let path = dir.to_path_buf();
    OF_THIS_TEST.with_borrow_mut(|dirs| dirs.push(dir));
    path
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !kept() {
            let gone = std::fs::remove_dir_all(&self.0);
            // A test that failed before it gave a folder its rights back.
            #[cfg(unix)]
            if gone.is_err() {
                give_rights_back(&self.0);
                let _ = std::fs::remove_dir_all(&self.0);
            }
            #[cfg(not(unix))]
            let _ = gone;
        }
    }
}

/// Whether test folders are to stay (`BOP_KEEP_TEST_DIRS`).
fn kept() -> bool {
    std::env::var_os("BOP_KEEP_TEST_DIRS").is_some()
}

/// Every folder under `dir`, itself included, can be listed and emptied again. Links are not followed.
#[cfg(unix)]
fn give_rights_back(dir: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return;
    }
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        give_rights_back(&entry.path());
    }
}

/// For a test that changes what holds for a whole process (a loaded library, an environment
/// variable): it runs once more, alone in a process of its own, and `true` is returned there.
/// `false`: that process passed, and the caller has nothing left to do. `name` is the test's
/// full path. The child knows of no ONNX Runtime and no OpenVINO of this shell's (one in the
/// system's own folders is still found).
pub(crate) fn in_own_process(name: &str) -> bool {
    in_own_process_with(name, &[])
}

/// [`in_own_process`] whose process has these environment variables too.
#[allow(clippy::unwrap_used, reason = "test helper")]
pub(crate) fn in_own_process_with(name: &str, vars: &[(&str, &Path)]) -> bool {
    const CHILD: &str = "BOP_TEST_OWN_PROCESS";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args([name, "--exact", "--nocapture"]).env(CHILD, "1");
    for var in [
        "OPENVINO_BUILD_DIR",
        "OPENVINO_INSTALL_DIR",
        "INTEL_OPENVINO_DIR",
        "ORT_DYLIB_PATH",
    ] {
        child.env_remove(var);
    }
    let openvino = crate::backend::libs::openvino_c_file_name();
    for var in ["PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"] {
        if let Some(dirs) = std::env::var_os(var) {
            let kept = std::env::split_paths(&dirs).filter(|d| !d.join(&openvino).exists());
            child.env(var, std::env::join_paths(kept).unwrap());
        }
    }
    child.envs(vars.iter().copied());
    let out = child.output().unwrap();
    // A name that fits no test passes as well: count it.
    let ran = String::from_utf8_lossy(&out.stdout).contains("1 passed");
    assert!(out.status.success() && ran, "{out:?}");
    false
}

/// `link` as a folder link to `target`: a symlink, on Windows a junction (needs no privilege).
#[allow(clippy::unwrap_used, reason = "test helper")]
pub(crate) fn link_dir(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(windows)]
    {
        // mklink takes `/link` in a path joined from `a/link` for a switch.
        let backslashes = |p: &Path| p.to_str().unwrap().replace('/', "\\");
        let out = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(backslashes(link))
            .arg(backslashes(target))
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }
}

/// Let openvino-sys hold a library, for the life of the process ([`in_own_process`]). Any does: what
/// counts is that it holds one.
#[allow(clippy::unwrap_used, reason = "test helper")]
pub(crate) fn hold_a_library() {
    let name = if cfg!(windows) {
        "kernel32.dll"
    } else if cfg!(target_os = "macos") {
        "/usr/lib/libSystem.B.dylib"
    } else {
        "libc.so.6"
    };
    openvino_sys::load_from(name.into()).unwrap();
}

/// Put a file named like OpenVINO's library into the install folder `dir`, where the loader looks
/// for it. It is no library: loading it fails.
#[allow(clippy::unwrap_used, reason = "test helper")]
pub(crate) fn put_openvino(dir: &Path) {
    let libs = dir.join("runtime/lib/intel64");
    std::fs::create_dir_all(&libs).unwrap();
    std::fs::write(libs.join(crate::backend::libs::openvino_c_file_name()), b"").unwrap();
}

/// The same for ONNX Runtime.
#[allow(clippy::unwrap_used, reason = "test helper")]
pub(crate) fn put_onnxruntime(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(crate::backend::libs::ort_library_file_name()), b"").unwrap();
}

/// Where the real-runtime unit tests find `openvino/`, `onnxruntime/` and `models/`:
/// `$BLUE_ONYX_TEST_ROOT` (CI points it at `target/release`, as for `tests/common`), else the
/// repo root.
pub(crate) fn fixture_root() -> PathBuf {
    std::env::var_os("BLUE_ONYX_TEST_ROOT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

/// The folder of the ONNX Runtime library the service would load (`ORT_DYLIB_PATH`, then the
/// flavor `active.txt` names, the flat layout, any flavor) from `<fixture root>/onnxruntime`, else
/// from `target/release/onnxruntime` for local runs.
#[cfg(feature = "onnxruntime")]
pub(crate) fn ort_lib_dir() -> Option<PathBuf> {
    use crate::backend::libs;
    let env = std::env::var_os(libs::ENV_ORT_DYLIB_PATH)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    [
        fixture_root().join(libs::ORT_DIR_NAME),
        repo.join("target/release").join(libs::ORT_DIR_NAME),
    ]
    .iter()
    .find_map(|dir| libs::find_onnxruntime_from(None, env.as_deref(), dir).library)
    .and_then(|lib| lib.parent().map(Path::to_path_buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dropping removes the folder and what is in it.
    #[test]
    fn drop_removes_the_folder() {
        if kept() {
            return;
        }
        let path = {
            let d = TempDir::new("guard");
            std::fs::write(d.join("f"), b"x").unwrap();
            assert!(d.is_dir());
            d.to_path_buf()
        };
        assert!(!path.exists());
    }

    /// One without a guard stays until its thread ends.
    #[test]
    fn the_end_of_the_thread_removes_its_folders() {
        if kept() {
            return;
        }
        let test = std::thread::spawn(|| {
            let d = of_this_test("thread");
            assert!(d.is_dir());
            d
        });
        assert!(!test.join().unwrap().exists());
    }

    /// Also when a test ended before it gave its folders their rights back; a folder behind a link
    /// keeps its own.
    #[cfg(unix)]
    #[test]
    fn drop_removes_folders_without_rights() {
        use std::os::unix::fs::PermissionsExt as _;
        if kept() {
            return;
        }
        let mode = |p: &Path, m: u32| {
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        };
        let outside = TempDir::new("guard-outside");
        std::fs::write(outside.join("f"), b"x").unwrap();
        mode(&outside, 0o555);
        let path = {
            let d = TempDir::new("guard-rights");
            std::fs::create_dir_all(d.join("a/b")).unwrap();
            std::fs::write(d.join("a/b/f"), b"x").unwrap();
            link_dir(&outside, &d.join("a/link"));
            mode(&d.join("a/b"), 0o000);
            mode(&d.join("a"), 0o555);
            d.to_path_buf()
        };
        assert!(!path.exists());
        assert!(outside.join("f").is_file());
        let rights = std::fs::metadata(&*outside).unwrap().permissions().mode();
        assert_eq!(rights & 0o777, 0o555);
    }
}
