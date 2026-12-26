//! The install stage: the exported `<name>.onnx` and `<name>.yaml` checked against the dataset and moved
//! into the install folder ([`install`], [`move_file`]), with `<name>.provenance.json` ([`Provenance`]);
//! and what is said of a model that was installed but not registered ([`not_in_config`]).

use super::*;

/// `<models>/<name>.provenance.json`.
pub fn provenance_path(models: &Path, name: &str) -> PathBuf {
    models.join(format!("{name}.provenance.json"))
}

/// What a run that installed `o` but did not register it tells the user: Retry export has nothing
/// to do there, and the file refuses the name to a new run.
pub fn not_in_config(o: &TrainOutput) -> String {
    format!(
        "The model is installed as {} but is not in the config: add it on the Config page (Add a \
         model by path), or delete it to train under that name again",
        o.onnx.display()
    )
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
    if std::fs::rename(a, b).is_ok() {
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
        .and_then(|()| std::fs::rename(&tmp, b));
    if copied.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    copied.with_context(|| format!("moving {} to {}", a.display(), b.display()))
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
    std::fs::create_dir_all(models).with_context(|| format!("creating {}", models.display()))?;
    let dst_onnx = models.join(&onnx_name);
    let dst_yaml = models.join(&yaml_name);
    let dst_prov = provenance_path(models, name);
    if dst_onnx.exists() {
        bail!(
            "{} appeared during the run; not replaced",
            dst_onnx.display()
        );
    }
    let mv = |a: &Path, b: &Path| move_file(a, b, |from, to| std::fs::copy(from, to));
    // `.yaml` and the provenance first, the `.onnx` (what makes the model present) last.
    crate::collect::layout::write_atomic(&dst_prov, &serde_json::to_vec_pretty(&prov)?)
        .with_context(|| format!("writing {}", dst_prov.display()))?;
    let r = mv(&src_yaml, &dst_yaml).and_then(|()| mv(&src_onnx, &dst_onnx));
    if let Err(e) = r {
        for p in [&dst_yaml, &dst_prov, &dst_onnx] {
            let _ = std::fs::remove_file(p);
        }
        return Err(e.context(format!(
            "installing {onnx_name} into {} failed and was undone; check free disk space",
            models.display()
        )));
    }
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
