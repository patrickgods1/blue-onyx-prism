//! The SigLIP 2 embeddings of the unique candidates: the helper's run (`import_footage.py embed`,
//! `ImportJob::embed`), the file it writes ([`read_embeddings`]) and the fall back to the dHash
//! selection when they could not be computed (`embeddings_or_dhash`).

use super::super::disk::{self, Guard, Trip};
use super::{Candidate, ImportJob, STAGES};
use crate::resources::export::CommandRunner;
use crate::training::capability::Accelerator;
use crate::training::pyenv::{self, stage};
use crate::training::task::TaskReport;
use anyhow::{Context, Result, bail};
use std::ffi::OsString;
use std::path::Path;
use std::sync::atomic::AtomicBool;

impl ImportJob {
    /// The SigLIP 2 embeddings of the `unique` candidates (`import_footage.py embed`, step 6),
    /// flat with their dimension ([`read_embeddings`]).
    pub(super) fn embed(
        &self,
        cands: &[Candidate],
        unique: &[usize],
        script: &dyn Fn() -> Result<OsString>,
        runner: &dyn CommandRunner,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, usize)> {
        self.step(report, 6, 0, "SigLIP 2 embeddings");
        if let Some(Accelerator::Cuda {
            ordinal,
            compute_capability,
            ..
        }) = &self.accelerator
            && let Some(w) = crate::backend::vram::check_cuda_job(
                *ordinal,
                &crate::training::autolabel::memory::embed_need(Some(compute_capability.major)),
            )
        {
            tracing::warn!("import: SigLIP 2 embeddings: {w}");
        }
        let list = self.work.join("candidates.txt");
        let text: String = unique
            .iter()
            .filter_map(|i| cands.get(*i))
            .map(|c| format!("{}\n", c.file.display()))
            .collect();
        std::fs::create_dir_all(&self.work)?;
        std::fs::write(&list, text)?;
        let emb = self.work.join("embeddings.f32");
        let s = self.siglip()?;
        let mut dim = None;
        let total = unique.len();
        pyenv::run_script(
            runner,
            &self.paths,
            self.platform,
            &self.work,
            self.timeout,
            vec![
                script()?,
                "embed".into(),
                "--list".into(),
                list.into_os_string(),
                "--model".into(),
                pyenv::weights_dir(&self.paths, s).into_os_string(),
                "--out".into(),
                emb.clone().into_os_string(),
                "--device".into(),
                self.device().into(),
            ],
            "import",
            &mut |ev, report| match ev.get("event").and_then(serde_json::Value::as_str) {
                Some("progress") => {
                    let done = ev
                        .get("done")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    let pct = u8::try_from(done * 90 / u64::try_from(total.max(1)).unwrap_or(1))
                        .unwrap_or(90);
                    stage(
                        report,
                        STAGES[5],
                        6,
                        STAGES.len(),
                        pct,
                        &format!("SigLIP 2 embeddings {done} of {total}"),
                    );
                }
                Some("done") => dim = ev.get("dim").and_then(serde_json::Value::as_u64),
                _ => {}
            },
            report,
            cancel,
        )
        .context("computing the SigLIP 2 embeddings")?;
        read_embeddings(&emb, total, dim)
    }
}

/// The SigLIP 2 embeddings, or None for the dHash selection when they could not be computed
/// (Audit 2026-11, QA-263): one image the embedder cannot decode (a truncated Blue Iris alert JPEG
/// the Rust decoder reads with zero-filled rows, PIL refuses) must not cost an import its hours
/// of extraction and analysis. A Cancel or a full disk still ends the import, as everywhere else.
pub(super) fn embeddings_or_dhash(
    embedded: Result<(Vec<f32>, usize)>,
    guard: &Guard,
    warnings: &mut Vec<String>,
) -> Result<Option<(Vec<f32>, usize)>> {
    match embedded {
        Ok(e) => Ok(Some(e)),
        Err(e) if pyenv::is_cancel(&e) => Err(e),
        Err(e) if disk::is_disk_full(&e) => {
            guard.trip(Trip::Full);
            Err(e)
        }
        Err(e) => {
            tracing::warn!("import: SigLIP 2 embeddings failed, using dHash: {e:#}");
            warnings.push(format!(
                "the SigLIP 2 embeddings could not be computed ({e:#}; a damaged image?), so \
                 the frames were picked by dHash instead"
            ));
            Ok(None)
        }
    }
}

/// Bytes read at a time by [`read_embeddings`] (a multiple of 4: whole floats).
const EMBED_READ_CHUNK: usize = 1 << 16;

/// Read `n` L2-normalized float32 rows (little endian) of `dim` values from `path`: all of them in
/// one flat `Vec<f32>` (row `i` at `i * dim ..`) and the row length. The file is decoded as it is
/// read, a chunk at a time, so the floats are the only full copy held (audit 2026-11, RA-101: the
/// bytes, a flat copy and a `Vec` per row used to be alive at once, about 3 x 61 MB for 20,000
/// rows of 768).
pub fn read_embeddings(path: &Path, n: usize, dim: Option<u64>) -> Result<(Vec<f32>, usize)> {
    use std::io::Read as _;
    let reading = || format!("reading {}", path.display());
    let mut file = std::fs::File::open(path).with_context(reading)?;
    let len = file.metadata().with_context(reading)?.len();
    if n == 0 {
        return Ok((Vec::new(), 0));
    }
    let bytes = usize::try_from(len).unwrap_or(usize::MAX);
    let floats = bytes / 4;
    let d = dim
        .and_then(|d| usize::try_from(d).ok())
        .unwrap_or(floats / n);
    if d == 0 || n.checked_mul(d) != Some(floats) || bytes % 4 != 0 {
        bail!(
            "{}: {len} bytes are not {n} embeddings of {d} floats",
            path.display()
        );
    }
    let mut all: Vec<f32> = Vec::with_capacity(floats);
    let mut buf = vec![0u8; EMBED_READ_CHUNK];
    while all.len() < floats {
        let want = (floats - all.len()).saturating_mul(4).min(EMBED_READ_CHUNK);
        let chunk = buf.get_mut(..want).unwrap_or_default();
        file.read_exact(chunk).with_context(|| {
            format!(
                "reading {}: it ended before its {n} embeddings of {d} floats (did \
                 something change it while it was read?); run the import again",
                path.display()
            )
        })?;
        all.extend(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
    }
    Ok((all, d))
}

#[cfg(test)]
mod tests;
