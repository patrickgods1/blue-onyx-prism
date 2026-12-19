//! A command run as root that changes the service's data: refused when another account owns the way
//! there. The service's account owns the data root and the config of an installed service, so it can
//! edit `download_dir`, or put a link where root would write, change a mode or hand a file over.
//!
//! - [`Writes`] is what a command changes, chosen per command by [`super::command_writes`] (an
//!   exhaustive `match`, so a new command has to choose).
//! - [`check`] runs first thing, before the command reads or makes anything in the data root. It asks
//!   who owns the config file, the data root and every folder the command writes to, each with all
//!   folders and links on the way ([`load_guard::ownership`]): root and the user `sudo` ran for pass.
//! - Never asked: the server and `service` (the install scripts run them), and anything in a container
//!   (`BOP_IN_CONTAINER=1`), where `docker exec` is the only way in and the container is the fence.
//! - Only as root on Unix. On Windows the folders of secrets are held instead
//!   ([`crate::backend::acl::hold_folders`]).

use crate::backend::load_guard::{self, Elevation, Ownership};
use crate::config::Config;
use std::path::{Path, PathBuf};

/// What a command changes ([`super::command_writes`]).
///
/// `diagnostics` changes nothing, but packs the config file and the logs into a zip that others are
/// given. The service's account could put a link to a file only root may read in their place, so it is
/// asked about them as well.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Writes {
    /// The server and `service`: never asked.
    Exempt,
    /// Nothing.
    Nothing,
    /// A zip of the config file and the logs, in this folder.
    Diagnostics(PathBuf),
    /// The config or the data root, and these places.
    Data(Vec<Place>),
}

/// A folder a command writes to besides the data root itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    /// `auth` and the certificate's folder in it.
    Auth,
    /// The Hugging Face login (`tools/hf`).
    Login,
    /// Unfinished downloads.
    Downloads,
    /// The OpenVINO runtime.
    Openvino,
    /// The ONNX Runtime flavors.
    Onnxruntime,
    /// `uv` and the Python environments.
    Tools,
    /// The benchmark's image sets.
    BenchImages,
    /// The models folder.
    Models,
    /// The folder of every model the config names.
    ModelEntries,
    /// The log files.
    Logs,
    /// The dataset folder.
    Dataset,
    /// The folder under review.
    Review,
    /// The training folder.
    Training,
    /// A folder named on the command line (relative: under the data root).
    Named(PathBuf),
}

impl Place {
    fn folders(&self, config: &Config) -> Vec<PathBuf> {
        let root = config.data_root();
        match self {
            Place::Auth => vec![crate::tls::generated_dir(&root)],
            Place::Login => vec![crate::resources::hf_token::saved_token_path(&root)],
            Place::Downloads => vec![root.join(crate::resources::manager::DOWNLOADS_DIR)],
            Place::Openvino => vec![root.join(crate::backend::libs::BUNDLED_DIR_NAME)],
            Place::Onnxruntime => vec![root.join("onnxruntime")],
            Place::Tools => vec![root.join(crate::resources::export::TOOLS_DIR)],
            Place::BenchImages => vec![root.join(crate::benchmark::images::BENCH_DIR)],
            Place::Models => vec![config.data_path(&config.models_dir)],
            Place::ModelEntries => config
                .models
                .iter()
                .filter_map(|m| config.data_path(&m.path).parent().map(Path::to_path_buf))
                .collect(),
            Place::Logs => config
                .log_path
                .iter()
                .map(|p| crate::resolve_path(p))
                .collect(),
            Place::Dataset => vec![config.collect.resolved_dir(&root)],
            Place::Review => vec![config.collect.resolved_review_dir(&root)],
            Place::Training => vec![crate::training::training_dir(config)],
            Place::Named(p) => vec![config.data_path(p)],
        }
    }
}

/// How root runs this command: what [`check`] goes by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootRun {
    /// The user `sudo` ran it for.
    pub sudo: Option<u32>,
    /// In a container.
    pub container: bool,
}

impl RootRun {
    /// This process; None when it does not run as root.
    pub fn current() -> Option<Self> {
        (load_guard::elevation() == Elevation::Root).then(|| Self {
            sudo: load_guard::sudo_user(),
            container: std::env::var("BOP_IN_CONTAINER").is_ok_and(|v| v.trim() == "1"),
        })
    }
}

/// Refuse `command`, which writes `writes` and reads the config file `config_file` (None: the one
/// beside the program), when root would write where another account points it. See the module docs.
pub fn check(
    command: &str,
    writes: &Writes,
    config_file: Option<&Path>,
    run: Option<RootRun>,
) -> anyhow::Result<()> {
    let Some(run) = run.filter(|r| !r.container) else {
        return Ok(());
    };
    let zip;
    let places = match writes {
        Writes::Exempt | Writes::Nothing => return Ok(()),
        Writes::Diagnostics(out) => {
            zip = [Place::Logs, Place::Named(out.clone())];
            &zip[..]
        }
        Writes::Data(places) => places,
    };
    let file = match config_file {
        Some(f) => f.to_path_buf(),
        None => {
            // Looking for the default file may rename one of the project's old name.
            ask(command, &crate::exe_dir(), run)?;
            Config::default_config_path()
        }
    };
    // The file before what it says: whoever owns it chose the folders it names.
    ask(command, &file, run)?;
    let config = match Config::load_or_default(&file) {
        Ok(c) => c,
        // A report about a config that does not load is wanted most: what it reads then.
        Err(_) if matches!(writes, Writes::Diagnostics(_)) => {
            let mut c = Config::parse_file(&file).unwrap_or_default();
            c.normalize();
            c
        }
        Err(e) => return Err(e),
    };
    ask(command, &config.data_root(), run)?;
    places
        .iter()
        .flat_map(|p| p.folders(&config))
        .try_for_each(|f| ask(command, &f, run))
}

/// [`check`] for one folder that `command` learns of only later (the install folder of a training
/// run's record).
pub fn check_folder(command: &str, path: &Path) -> anyhow::Result<()> {
    match RootRun::current() {
        Some(run) if !run.container => ask(command, path, run),
        _ => Ok(()),
    }
}

/// The refusal of `command` when the way to `path` is not root's.
fn ask(command: &str, path: &Path, run: RootRun) -> anyhow::Result<()> {
    match load_guard::ownership_for(path, run.sudo) {
        Ownership::Ours => Ok(()),
        Ownership::Foreign { path: found, uid } => {
            let exe_dir = crate::exe_dir();
            let account = load_guard::account_name_of(uid);
            anyhow::bail!(refusal(
                command,
                path,
                &found,
                uid,
                account.as_deref(),
                &exe_dir
            ))
        }
        Ownership::Unreadable { path: found, error } => anyhow::bail!(
            "refused: `{command}` runs as root and would use {}, but who owns {} could not be \
             read ({error}). Run it as the service's account instead",
            path.display(),
            found.display()
        ),
    }
}

/// The error text: what root would have used (`path`), what stands in the way (`found`, of
/// `uid`, named `account`) and the command to use instead.
fn refusal(
    command: &str,
    path: &Path,
    found: &Path,
    uid: u32,
    account: Option<&str>,
    exe_dir: &Path,
) -> String {
    let who = account.map_or_else(|| format!("uid {uid}"), |a| format!("{a} (uid {uid})"));
    let as_account = format!(
        "sudo -u {}",
        account.map_or(format!("'#{uid}'"), str::to_string)
    );
    let why = format!(
        "refused: `{command}` runs as root and would use {}, but {} belongs to {who}, which \
         could put a link to another file there.",
        path.display(),
        found.display()
    );
    // The program's own folder: an archive root unpacked keeps the owner it was packed with.
    if found.starts_with(exe_dir) {
        let chown = format!("sudo chown -R root: {}", exe_dir.display());
        return match account {
            None => format!("{why} Give the program folder to root: `{chown}`"),
            Some(a) => format!(
                "{why} Run it as that account instead: `{as_account} {command} ...`. Or, when {a} \
                 is not the service's account and only unpacked the program, give the folder to \
                 root: `{chown}`"
            ),
        };
    }
    format!("{why} Run it as that account instead: `{as_account} {command} ...`")
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::cli::{Cli, command_writes, config_arg};
    use crate::test_dirs::TempDir;
    use clap::Parser;
    use std::os::unix::fs::{MetadataExt, symlink};

    /// Root with no `sudo` user: this test's own account stands for the service's.
    const ROOT: Option<RootRun> = Some(RootRun {
        sudo: None,
        container: false,
    });

    fn run_as(argv: &[&str], run: Option<RootRun>) -> anyhow::Result<()> {
        let mut v = vec!["blue-onyx-prism"];
        v.extend_from_slice(argv);
        let cli = Cli::try_parse_from(v).unwrap();
        let cmd = cli.command.as_ref();
        check(
            "blue-onyx-prism test",
            &command_writes(cmd),
            config_arg(&cli).as_deref(),
            run,
        )
    }

    /// True (and the test ends) when the tests run as root: every folder would be root's.
    fn tests_run_as_root(d: &Path) -> bool {
        std::fs::metadata(d).unwrap().uid() == 0
    }

    /// Root's own config (in `/`, it does not exist) and `repair-index` on a folder of another
    /// account whose `index.jsonl` is a link: refused, and the link's target is not made.
    #[test]
    fn repair_index_in_another_accounts_folder_is_refused() {
        let d = TempDir::new("root-repair");
        if tests_run_as_root(&d) {
            return;
        }
        let day = d.join("day/front/2026-01-02");
        std::fs::create_dir_all(&day).unwrap();
        let target = d.join("made-by-root");
        symlink(&target, day.join("index.jsonl")).unwrap();
        let dir = d.to_string_lossy().into_owned();
        let argv = [
            "--config",
            "/no-such-config.json",
            "repair-index",
            "--dir",
            &dir,
        ];
        let e = run_as(&argv, ROOT).unwrap_err().to_string();
        assert!(e.contains("refused") && e.contains("sudo -u"), "{e}");
        assert!(!target.exists());
    }

    #[test]
    fn the_config_and_what_it_names_are_asked() {
        let d = TempDir::new("root-config");
        if tests_run_as_root(&d) {
            return;
        }
        let file = d.join("c.json");
        std::fs::write(&file, "{}").unwrap();
        let file = file.to_string_lossy().into_owned();
        for argv in [
            &["--config", &file, "fetch"][..],
            &["--config", &file, "hf-logout"],
            &["admin-token", "--config", &file],
            &["user", "list", "--config", &file],
            &["tls-fingerprint", "--config", &file],
            &["benchmark", "--config", &file],
            &["--config", &file, "train", "remove-env"],
        ] {
            assert!(run_as(argv, ROOT).is_err(), "{argv:?}");
        }
        // Reading, the server and `service` go on.
        for argv in [
            &["--config", &file][..],
            &["--config", &file, "service", "restart"],
            &["--config", &file, "list-models"],
            &["--config", &file, "train", "list"],
            &["--config", &file, "repair-index", "--dry-run"],
        ] {
            assert!(run_as(argv, ROOT).is_ok(), "{argv:?}");
        }
    }

    /// Not root, the user `sudo` ran for, and a container: not refused.
    #[test]
    fn who_is_not_refused() {
        let d = TempDir::new("root-who");
        let me = std::fs::metadata(&*d).unwrap().uid();
        let file = d.join("c.json");
        let text = serde_json::json!({ "download_dir": d.join("data") }).to_string();
        std::fs::write(&file, text).unwrap();
        let argv = ["--config", &file.to_string_lossy(), "fetch"];
        assert!(run_as(&argv, None).is_ok());
        for (sudo, container) in [(Some(me), false), (None, true)] {
            run_as(&argv, Some(RootRun { sudo, container })).unwrap();
        }
    }

    /// The folders a run is asked for, from the config: the config's own, not the defaults.
    #[test]
    fn places_follow_the_config() {
        let config: Config = serde_json::from_value(serde_json::json!({
            "download_dir": "/data",
            "models_dir": "/disk/models",
            "collect": { "dir": "set", "review_dir": "/disk/review" },
            "training": { "dir": "/disk/training" },
        }))
        .unwrap();
        let at = |p: Place| p.folders(&config);
        let one = |p: &str| vec![PathBuf::from(p)];
        assert_eq!(at(Place::Auth), one("/data/auth/tls"));
        assert_eq!(at(Place::Login), one("/data/tools/hf/token"));
        assert_eq!(at(Place::Downloads), one("/data/.downloads"));
        assert_eq!(at(Place::Models), one("/disk/models"));
        assert_eq!(at(Place::Dataset), one("/data/set"));
        assert_eq!(at(Place::Review), one("/disk/review"));
        assert_eq!(at(Place::Training), one("/disk/training"));
        assert_eq!(at(Place::Named("/n".into())), one("/n"));
        assert_eq!(at(Place::Named("n".into())), one("/data/n"));
    }

    /// `diagnostics` packs the config file and the logs: both are asked, like the zip's folder, and
    /// a config that does not load does not stop a report root may make.
    #[test]
    fn a_diagnostics_zip_holds_no_file_another_account_names() {
        let d = TempDir::new("root-zip");
        if tests_run_as_root(&d) {
            return;
        }
        let out = d.to_string_lossy().into_owned();
        assert!(run_as(&["diagnostics", "--out", &out], ROOT).is_err());
        let me = std::fs::metadata(&*d).unwrap().uid();
        let file = d.join("c.json");
        // A link where the service's config is.
        symlink("/etc/hosts", &file).unwrap();
        let name = file.to_string_lossy().into_owned();
        let argv = ["--config", &name, "diagnostics", "--out", "/"];
        let e = run_as(&argv, ROOT).unwrap_err().to_string();
        assert!(e.contains("c.json"), "{e}");
        std::fs::remove_file(&file).unwrap();
        std::fs::write(&file, "{ not json").unwrap();
        let sudo = Some(RootRun {
            sudo: Some(me),
            container: false,
        });
        run_as(&argv, sudo).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "log_path": "/logs",
            "models": [{ "path": "/disk/a/m.onnx" }],
        }))
        .unwrap();
        assert_eq!(Place::Logs.folders(&config), [PathBuf::from("/logs")]);
        assert_eq!(
            Place::ModelEntries.folders(&config),
            [PathBuf::from("/disk/a")]
        );
    }

    #[test]
    fn the_refusal_names_the_command_to_use() {
        let p = Path::new;
        let exe = p("/opt/bop");
        let t = refusal(
            "bop fetch",
            p("/data"),
            p("/data"),
            998,
            Some("blueonyx"),
            exe,
        );
        assert!(t.contains("`sudo -u blueonyx bop fetch ...`"), "{t}");
        assert!(!t.contains("chown"), "{t}");
        // Unpacked by root: the account in the archive does not exist here.
        let t = refusal("bop fetch", p("/opt/bop"), p("/opt/bop"), 1001, None, exe);
        assert!(t.contains("`sudo chown -R root: /opt/bop`"), "{t}");
        assert!(!t.contains("sudo -u"), "{t}");
        let t = refusal(
            "bop fetch",
            p("/opt/bop"),
            p("/opt/bop"),
            501,
            Some("pat"),
            exe,
        );
        assert!(t.contains("chown") && t.contains("sudo -u pat"), "{t}");
    }
}
