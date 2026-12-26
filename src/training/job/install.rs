//! The install stage: the exported `<name>.onnx` and `<name>.yaml` checked against the dataset and put
//! into the install folder ([`install`]), with `<name>.provenance.json` ([`Provenance`]); and what is said
//! of a model that was installed but not registered ([`not_in_config`]).
//!
//! No file that is there already is replaced or removed, whoever put it there and whenever:
//! [`in_the_way`] names it before the run costs anything and again before the first write, [`place`] only
//! ever takes a free name (so of two installs of one name one is refused), and [`put_all`] takes back only
//! what it put there itself. The folder can be on a drive that is gone ([`install_folder_problem`]).

use super::*;
use crate::collect::config::{Absent, folder_problem, make_dataset_folder};
use std::io::ErrorKind;

/// `<models>/<name>.provenance.json`.
pub fn provenance_path(models: &Path, name: &str) -> PathBuf {
    models.join(format!("{name}.provenance.json"))
}

/// What a run that installed `o` but did not register it tells the user: Retry export has nothing
/// to do there, and each of its files refuses the name to a new run ([`in_the_way`]).
pub fn not_in_config(o: &TrainOutput) -> String {
    let name = |p: &Path| p.file_name().unwrap_or_default().display().to_string();
    format!(
        "The model is installed as {} but is not in the config: add it on the Config page (Add a \
         model by path), or delete it together with {} and {} to train under that name again",
        o.onnx.display(),
        name(&o.yaml),
        name(&o.provenance)
    )
}

/// What in the folder `dir` keeps the model `name` from being installed there, with what to do about
/// it; None when nothing does. Anything under one of its three names counts, also a folder, an empty
/// file or a link to nothing, and so does `<name>.xml`: that OpenVINO model would get the new class
/// file. Not what a crash left of an earlier install of the run `run_id` itself, which its Retry export
/// finds: [`install`] looks at that class file again. An error when it cannot be told.
pub fn in_the_way(dir: &Path, name: &str, run_id: Option<&str>) -> Result<Option<String>> {
    let mut there = Vec::new();
    let mut only_left = true;
    for ext in ["onnx", "xml", "yaml", "provenance.json"] {
        let file = format!("{name}.{ext}");
        let path = dir.join(&file);
        let meta = match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            r => r.with_context(|| format!("whether {} exists cannot be told", path.display()))?,
        };
        only_left &= match ext {
            "onnx" => is_empty_file(&meta),
            ext => ext != "xml",
        };
        there.push(file);
    }
    if there.is_empty()
        || only_left && run_id.is_some_and(|id| is_of_run(&provenance_path(dir, name), id))
    {
        return Ok(None);
    }
    let (exist, them) = match there.len() {
        1 => ("exists", "it"),
        _ => ("exist", "them"),
    };
    Ok(Some(format!(
        "{} already {exist} in {}; move {them} to another folder or rename {them}",
        there.join(", "),
        dir.display()
    )))
}

fn is_empty_file(meta: &std::fs::Metadata) -> bool {
    meta.is_file() && meta.len() == 0
}

/// Whether `provenance` is the one an install of the run `id` wrote. One that cannot be read is not.
fn is_of_run(provenance: &Path, id: &str) -> bool {
    std::fs::read(provenance)
        .ok()
        .and_then(|b| serde_json::from_slice::<Provenance>(&b).ok())
        .is_some_and(|p| p.run_id == id)
}

/// Whether the install folder of `job` may be on a drive of its own: it is neither in the data root
/// nor in the run's folder (a fold of the dataset check).
fn may_be_on_a_drive(job: &TrainJob) -> bool {
    let dir = job.install_dir();
    let leads_out = dir
        .components()
        .any(|c| c == std::path::Component::ParentDir);
    leads_out || !(dir.starts_with(&job.root) || dir.starts_with(&job.run_dir))
}

/// Why no model can be installed into the folder of `job` now, None when one can: the dataset folder's
/// rule for a drive that is gone ([`folder_problem`]). Asked as the run is planned too: a folder seen
/// then is not made anew in the drive's place when the run's turn comes.
pub fn install_folder_problem(job: &TrainJob) -> Option<String> {
    const WHAT: &str = "The folder to install the model in";
    if !may_be_on_a_drive(job) {
        return None;
    }
    let dir = job.install_dir();
    if job.export_only.is_some() {
        // The run that left the checkpoint had the folder: missing now, it is not a new one.
        let _ = folder_problem(WHAT, dir, Absent::Never);
    }
    folder_problem(WHAT, dir, Absent::MakeInParent)
}

/// The install folder of `job`, made when it is not there and may be ([`install_folder_problem`]).
pub(super) fn make_install_folder(job: &TrainJob) -> Result<()> {
    if let Some(why) = install_folder_problem(job) {
        bail!("{why}");
    }
    let dir = job.install_dir();
    if may_be_on_a_drive(job) {
        make_dataset_folder(dir)
    } else {
        std::fs::create_dir_all(dir)
    }
    .with_context(|| format!("creating {}", dir.display()))
}

/// `<name>.provenance.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub version: u32,
    pub name: String,
    pub created: String,
    pub run_id: String,
    pub license: String,
    pub license_note: String,
    pub family: TrainFamily,
    pub size: String,
    pub service_family: String,
    pub trainer: String,
    pub recipe: TrainRecipe,
    pub base_weights: BaseWeights,
    pub classes: Vec<String>,
    pub datasets: Vec<dataset::SourceSummary>,
    /// ExDark (non-commercial) is never used for training.
    pub exdark_used: bool,
    pub device: String,
    pub train_seconds: f64,
    pub onnx_sha256: String,
    pub blue_onyx_prism: String,
}

/// The pinned base weights of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaseWeights {
    pub id: String,
    pub version: String,
    pub license: String,
    pub files: Vec<(String, String)>,
}

/// Move `a` to `b`: a rename, else (another volume) `copy` to a temporary name in `b`'s folder,
/// flushed and renamed into place. `b` is complete or absent: a partial `.onnx` would pass for the
/// model and refuse its name to the next run. A crash in the copy leaves only a hidden
/// `.<name>.<uuid>.tmp`.
pub(super) fn move_file(
    a: &Path,
    b: &Path,
    copy: impl Fn(&Path, &Path) -> std::io::Result<u64>,
) -> Result<()> {
    if crate::fsx::rename_waiting(a, b).is_ok() {
        return Ok(());
    }
    let name = b.file_name().unwrap_or_default().to_string_lossy();
    let tmp = b.with_file_name(format!(".{name}.{}.tmp", uuid::Uuid::new_v4().simple()));
    let copied = copy(a, &tmp)
        .and_then(|_| {
            // Opened to write: flushing a read-only handle fails on Windows.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&tmp)?
                .sync_all()
        })
        .and_then(|()| crate::fsx::rename_waiting(&tmp, b));
    if copied.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    copied.with_context(|| format!("moving {} to {}", a.display(), b.display()))
}

/// Put the finished file `src` at `dst`, which must not exist: what is there stays, also when it came
/// just now. `link` (`std::fs::hard_link`) does both in one step and leaves `src` to the caller. Where the
/// file system has no hard links, an empty file of our own takes the name first, and only that one is
/// replaced. `dst` is complete, absent, or after a crash that empty file.
pub(super) fn place(
    src: &Path,
    dst: &Path,
    link: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let not_put = |e: std::io::Error| match e.kind() {
        ErrorKind::AlreadyExists => anyhow!(
            "{} already exists, it came during the run; move it to another folder or rename it",
            dst.display()
        ),
        _ => anyhow::Error::new(e).context(format!("creating {}", dst.display())),
    };
    match link(src, dst) {
        Ok(()) => return Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => return Err(not_put(e)),
        Err(_) => {}
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
        .map_err(not_put)?;
    move_file(src, dst, |from, to| std::fs::copy(from, to)).inspect_err(|_| {
        if std::fs::symlink_metadata(dst).is_ok_and(|m| is_empty_file(&m)) {
            let _ = std::fs::remove_file(dst);
        }
    })
}

/// A small file of an install: where the finished one is, where it goes and what it holds.
pub(super) struct Part<'a> {
    pub(super) from: &'a Path,
    pub(super) to: &'a Path,
    pub(super) bytes: &'a [u8],
}

/// `put` ([`place`]) the `parts` in their order and then the `onnx` (from, to), all or none: when one
/// fails, those put there before it are removed again. Only those, and only while they hold what we
/// wrote: by then a file can be another one, someone else's. The `.onnx` is the last, so never removed.
pub(super) fn put_all(
    parts: &[Part<'_>],
    onnx: (&Path, &Path),
    put: impl Fn(&Path, &Path) -> Result<()>,
) -> Result<()> {
    let mut done = 0;
    let mut all = || -> Result<()> {
        for p in parts {
            put(p.from, p.to)?;
            done += 1;
        }
        put(onnx.0, onnx.1)
    };
    let Err(e) = all() else {
        return Ok(());
    };
    for p in parts[..done].iter().rev() {
        let removed = match std::fs::read(p.to) {
            Ok(b) if b == p.bytes => std::fs::remove_file(p.to),
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        };
        if let Err(why) = removed
            && why.kind() != ErrorKind::NotFound
        {
            // Those before it stay too: the provenance tells a Retry export whose the class file is.
            return Err(e.context(format!(
                "{} could not be removed again ({why})",
                p.to.display()
            )));
        }
    }
    Err(e)
}

/// What a crash left of this run's own install (its provenance is there), made ready for the next one:
/// an empty file ([`place`]) goes. Whether the class file `yaml` is there already, holding `text`; one
/// that holds anything else is not ours and refuses the install.
fn own_leftovers(onnx: &Path, yaml: &Path, text: &[u8]) -> Result<bool> {
    for f in [onnx, yaml] {
        if std::fs::symlink_metadata(f).is_ok_and(|m| is_empty_file(&m)) {
            std::fs::remove_file(f).with_context(|| format!("removing {}", f.display()))?;
        }
    }
    match std::fs::read(yaml) {
        Ok(b) if b == text => Ok(true),
        Ok(_) => bail!(
            "{} is not the class file this run wrote; move it to another folder or rename it",
            yaml.display()
        ),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("reading {}", yaml.display())),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn install(
    job: &TrainJob,
    recipe: &TrainRecipe,
    staging: &Path,
    prepared: &Prepared,
    base: &Resource,
    family: ModelFamilyKind,
    device: Option<&str>,
    seconds: Option<f64>,
) -> Result<TrainOutput> {
    let models = job.install_dir();
    let name = &job.name;
    // Never made here: it was there when the trainer started.
    if let Some(why) = install_folder_problem(job) {
        bail!("{why}");
    }
    let (onnx_name, yaml_name) = (format!("{name}.onnx"), format!("{name}.yaml"));
    let src_onnx = staging.join(&onnx_name);
    let src_yaml = staging.join(&yaml_name);
    let len = std::fs::metadata(&src_onnx)
        .with_context(|| format!("the trainer wrote no {onnx_name}"))?
        .len();
    if len < 1024 {
        bail!("{onnx_name} is only {len} bytes");
    }
    let yaml_text = std::fs::read_to_string(&src_yaml)
        .with_context(|| format!("the trainer wrote no {yaml_name}"))?;
    let names = crate::model::classes::parse_class_names(&yaml_text)
        .with_context(|| format!("parsing {yaml_name}"))?;
    if names != prepared.classes {
        bail!(
            "{yaml_name} lists {names:?}, the dataset {:?}",
            prepared.classes
        );
    }
    let fam = recipe.family;
    let prov = Provenance {
        version: 1,
        name: name.clone(),
        created: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        run_id: job.id.clone(),
        license: fam.license().into(),
        license_note: fam.notice().into(),
        family: fam,
        size: recipe.size.clone(),
        service_family: family.name().into(),
        trainer: fam.trainer().as_str().into(),
        recipe: recipe.clone(),
        base_weights: BaseWeights {
            id: base.id.into(),
            version: base.version.into(),
            license: base.license.into(),
            files: base
                .parts
                .iter()
                .map(|p| (p.url.to_string(), p.sha256.to_string()))
                .collect(),
        },
        classes: prepared.classes.clone(),
        datasets: dataset::read_summary_sources(&prepared.dir),
        exdark_used: false,
        device: device.unwrap_or_default().into(),
        train_seconds: seconds.unwrap_or_default(),
        onnx_sha256: manager::sha256_file(&src_onnx)?,
        blue_onyx_prism: crate::long_version(),
    };
    let prov = serde_json::to_vec_pretty(&prov)?;
    let dst_onnx = models.join(&onnx_name);
    let dst_yaml = models.join(&yaml_name);
    let dst_prov = provenance_path(models, name);
    // Training takes hours: what came meanwhile.
    if let Some(what) = in_the_way(models, name, Some(&job.id))? {
        bail!("{what}");
    }
    // The provenance first (after a crash it tells whose the files are), the `.onnx` (what makes the
    // model present) last.
    let again = is_of_run(&dst_prov, &job.id);
    let has_yaml = again && own_leftovers(&dst_onnx, &dst_yaml, yaml_text.as_bytes())?;
    let src_prov = provenance_path(staging, name);
    let written = if again { &dst_prov } else { &src_prov };
    crate::collect::layout::write_atomic(written, &prov)
        .with_context(|| format!("writing {}", written.display()))?;
    let mut parts = Vec::new();
    if !again {
        parts.push(Part {
            from: &src_prov,
            to: &dst_prov,
            bytes: &prov,
        });
    }
    if !has_yaml {
        parts.push(Part {
            from: &src_yaml,
            to: &dst_yaml,
            bytes: yaml_text.as_bytes(),
        });
    }
    put_all(&parts, (&src_onnx, &dst_onnx), |from, to| {
        place(from, to, |a, b| std::fs::hard_link(a, b))
    })
    .with_context(|| format!("{onnx_name} was not installed into {}", models.display()))?;
    Ok(TrainOutput {
        name: name.clone(),
        onnx: dst_onnx,
        yaml: dst_yaml,
        provenance: dst_prov,
        family,
        classes: prepared.classes.clone(),
        license: fam.license().into(),
        heldout: prepared.heldout_dir.clone(),
        device: device.unwrap_or_default().into(),
        train_seconds: seconds.unwrap_or_default(),
    })
}
