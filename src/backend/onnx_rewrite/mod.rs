//! Graph rewrites that let the ONNX Runtime CoreML execution provider take a whole model.
//!
//! The CoreML EP (ONNX Runtime 1.24) has no `HardSigmoid`/`HardSwish` builder and accepts `Split`
//! only from opset 13 (`split` as an input) and `Flatten` not at all in MLProgram mode. YOLOv5
//! exports use Hardswish in every layer, so the graph falls apart into ~50 CoreML partitions with
//! CPU hops in between and runs slower than the plain CPU. Replacing those nodes by equivalent
//! elementwise ops CoreML supports makes it one partition:
//!
//! - `HardSigmoid(x; alpha, beta)` -> `Clip(Add(Mul(x, alpha), beta), 0, 1)`
//! - `HardSwish(x)` -> `Mul(x, Clip(Add(Mul(x, 1/6), 0.5), 0, 1))`
//! - `Split(x; axis, split)` -> one `Slice` per output (starts/ends/axes as int64 initializers)
//! - `Flatten(x; axis)` -> `Reshape(x, [0 | 1 | d0*..*d(axis-1), -1])` (opt-in: not part of
//!   [`RewriteOptions::COREML`], since on yolo26n it raised the partition count from 5 to 6
//!   without a speed-up; its other unsupported ops stay anyway)
//!
//! Clip takes min/max as inputs from opset 11 and as attributes before; Slice takes
//! starts/ends/axes as inputs from opset 10 and as attributes before.
//!
//! The model is handled at the protobuf wire-format level: every field the rewrite does not touch
//! (weights, doc strings, metadata, unknown fields, subgraphs) is copied byte for byte, only
//! `ModelProto.graph` and the replaced `GraphProto.node`s are re-encoded and new initializers are
//! appended. A model without anything to rewrite is reported as [`Outcome::Unchanged`]; models
//! with external data are left alone ([`Outcome::ExternalData`]), since a copy elsewhere would
//! lose the relative data paths. [`rewrite_cached`] writes the result next to other caches;
//! [`rewrite_file`] keeps it in memory, for a model that must leave no copy behind
//! (`LoadRequest::no_cache`: a dataset check's fold model, loaded from the bytes).
//!
//! Layout: `proto` (protobuf wire format), `onnx` (the ONNX messages the rewrite reads), `emit`
//! (graph analysis, replacement nodes, re-serialization); this file holds the options, the
//! `rewrite` entry point and the cached copies.

mod emit;
mod onnx;
mod proto;
#[cfg(test)]
mod test_models;

pub use emit::reencode;
pub use onnx::{DT_DOUBLE, DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT64};

use crate::resources::manager::sha256_hex;
use anyhow::{Context, Result, bail};
use emit::{Builder, Emit, Graph, assemble, emit_flatten, emit_hard_sigmoid, emit_split};
use onnx::{MODEL_GRAPH, onnx_opset};
use proto::{len_of, parse_fields};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Bumped whenever the rewrite output changes, so cached copies are regenerated.
pub const REWRITER_VERSION: u32 = 1;

// ---- options and results -----------------------------------------------------------------------

/// Which `Split` nodes to replace by `Slice`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitRewrite {
    Never,
    /// Only below opset 13 (sizes as the `split` attribute), which the CoreML EP rejects.
    BelowOpset13,
    Always,
}

/// Which rewrites to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewriteOptions {
    pub hard_sigmoid: bool,
    pub hard_swish: bool,
    pub split: SplitRewrite,
    pub flatten: bool,
}

impl RewriteOptions {
    /// What the ONNX Runtime 1.24 CoreML EP (MLProgram) cannot take but supports once rewritten.
    /// Measured on YOLOv5 (IPcam-*, delivery, package, ipcam-bird): one CoreML partition instead
    /// of 2-53, outputs bit-identical on the CPU EP.
    pub const COREML: Self = Self {
        hard_sigmoid: true,
        hard_swish: true,
        split: SplitRewrite::BelowOpset13,
        flatten: false,
    };
    /// Every rewrite (tests).
    pub const ALL: Self = Self {
        hard_sigmoid: true,
        hard_swish: true,
        split: SplitRewrite::Always,
        flatten: true,
    };
}

/// A rewritten model.
#[derive(Debug, Clone)]
pub struct Rewrite {
    pub bytes: Vec<u8>,
    /// Rewritten nodes per op type.
    pub counts: BTreeMap<String, usize>,
    /// Nodes that matched but could not be rewritten, with the reason.
    pub skipped: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum Outcome {
    /// Nothing to rewrite (`skipped`: candidates that could not be rewritten).
    Unchanged {
        skipped: Vec<String>,
    },
    /// The model keeps its weights in external files; left alone.
    ExternalData,
    Rewritten(Rewrite),
}

/// "HardSigmoid x51, Split x3".
pub fn summary(counts: &BTreeMap<String, usize>) -> String {
    counts
        .iter()
        .map(|(k, v)| format!("{k} x{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---- rewrite -----------------------------------------------------------------------------------

/// Rewrite `model` (serialized ModelProto) as `opts` asks.
pub fn rewrite(model: &[u8], opts: &RewriteOptions) -> Result<Outcome> {
    let mfields = parse_fields(model).context("parsing ModelProto")?;
    let Some(gi) = mfields.iter().rposition(|f| f.num == MODEL_GRAPH) else {
        bail!("model has no graph");
    };
    let gbytes = mfields
        .get(gi)
        .and_then(len_of)
        .context("graph field is not length-delimited")?;
    let opset = onnx_opset(&mfields)?;
    let mut g = Graph::parse(gbytes).context("parsing GraphProto")?;
    if g.external_data {
        return Ok(Outcome::ExternalData);
    }
    let mut skipped = Vec::new();
    let Some(opset) = opset else {
        return Ok(Outcome::Unchanged { skipped });
    };

    let mut names = std::mem::take(&mut g.names);
    let mut b = Builder {
        names: &mut names,
        inits: Vec::new(),
        consts: HashMap::new(),
    };
    // field index of a replaced node -> replacement nodes
    let mut replaced: HashMap<usize, Vec<Vec<u8>>> = HashMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut maybe_dead: Vec<&str> = Vec::new();
    for (fi, n) in &g.nodes {
        if !n.is_onnx() {
            continue;
        }
        let wanted = match n.op_type {
            "HardSigmoid" => opts.hard_sigmoid,
            "HardSwish" => opts.hard_swish,
            "Split" => match opts.split {
                SplitRewrite::Never => false,
                SplitRewrite::BelowOpset13 => opset < 13,
                SplitRewrite::Always => true,
            },
            "Flatten" => opts.flatten,
            _ => false,
        };
        if !wanted {
            continue;
        }
        let base = if n.name.is_empty() {
            format!("bop_rewrite/{}", n.op_type)
        } else {
            n.name.to_string()
        };
        let mut e = Emit {
            b: &mut b,
            base,
            nodes: Vec::new(),
        };
        let r = match n.op_type {
            "HardSigmoid" | "HardSwish" => {
                let swish = n.op_type == "HardSwish";
                match (n.input(0), n.outputs.first()) {
                    (Some(x), Some(y)) if opset >= 7 => match g.elem_type(x) {
                        Some(dt) => {
                            let (alpha, beta) = if swish {
                                (1.0 / 6.0, 0.5)
                            } else {
                                (
                                    n.attr("alpha").and_then(|a| a.f).unwrap_or(0.2),
                                    n.attr("beta").and_then(|a| a.f).unwrap_or(0.5),
                                )
                            };
                            emit_hard_sigmoid(&mut e, opset, dt, x, (alpha, beta), y, swish)
                        }
                        None => Err(format!("element type of '{x}' unknown")),
                    },
                    _ if opset < 7 => Err(format!("opset {opset} < 7")),
                    _ => Err("missing input or output".to_string()),
                }
            }
            "Split" => emit_split(&mut e, &g, n, opset),
            "Flatten" if opset >= 5 => emit_flatten(&mut e, &g, n),
            "Flatten" => Err(format!("opset {opset} < 5")),
            _ => unreachable!("filtered above"),
        };
        match r {
            Ok(()) => {
                *counts.entry(n.op_type.to_string()).or_default() += 1;
                replaced.insert(*fi, e.nodes);
                if n.op_type == "Split"
                    && opset >= 13
                    && let Some(s) = n.input(1)
                {
                    maybe_dead.push(s);
                }
            }
            Err(why) => {
                // Names minted for a failed attempt stay reserved; harmless.
                let label = if n.name.is_empty() {
                    "<unnamed>"
                } else {
                    n.name
                };
                skipped.push(format!("{} '{label}': {why}", n.op_type));
            }
        }
    }
    if replaced.is_empty() {
        return Ok(Outcome::Unchanged { skipped });
    }
    let new_inits = std::mem::take(&mut b.inits);

    // Split sizes nobody reads any more: drop their initializer / Constant node (ONNX Runtime
    // warns about unused initializers). Not attempted when subgraphs could reference them.
    let mut dropped: HashSet<usize> = HashSet::new();
    if !g.has_subgraphs {
        let used: HashSet<&str> = g
            .nodes
            .iter()
            .filter(|(fi, _)| !replaced.contains_key(fi))
            .flat_map(|(_, n)| n.inputs.iter().copied())
            .chain(g.outputs.iter().copied())
            .chain(g.inputs.iter().copied())
            .collect();
        for name in maybe_dead {
            if used.contains(name) {
                continue;
            }
            if let Some((fi, _)) = g.inits.get(name) {
                dropped.insert(*fi);
            } else if let Some((fi, _)) = g.nodes.iter().find(|(_, n)| {
                n.op_type == "Constant" && n.outputs.len() == 1 && n.outputs.first() == Some(&name)
            }) {
                dropped.insert(*fi);
            }
        }
    }

    let marker = format!("v{REWRITER_VERSION}: {}", summary(&counts));
    let bytes = assemble(
        &mfields,
        gi,
        &g.fields,
        &replaced,
        &dropped,
        &new_inits,
        Some(&marker),
    );
    Ok(Outcome::Rewritten(Rewrite {
        bytes,
        counts,
        skipped,
    }))
}

// ---- cached copies -----------------------------------------------------------------------------

/// Result of [`rewrite_cached`].
#[derive(Debug, Clone)]
pub enum Cached {
    /// Use the original model (`skipped`: candidates that could not be rewritten).
    Original { skipped: Vec<String> },
    /// The model has external data; use the original.
    ExternalData,
    /// Load `path` instead. `created` is false when an earlier copy was reused (then `counts`
    /// are recomputed all the same, so logs stay informative).
    Rewritten {
        path: PathBuf,
        counts: BTreeMap<String, usize>,
        skipped: Vec<String>,
        created: bool,
    },
}

/// Cache file name for a rewrite of `src` with contents hash `sha_hex`.
pub fn cache_file_name(src: &Path, sha_hex: &str) -> String {
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    let short = &sha_hex[..sha_hex.len().min(16)];
    format!("{stem}-{short}-v{REWRITER_VERSION}.onnx")
}

/// Largest model file [`rewrite_cached`] reads (512 MiB). The rewrite holds the file, its
/// rewritten copy and the parsed graph in memory at once (about 2x the file size plus a small
/// per-node overhead), so a bigger model loads unrewritten instead; models that large normally
/// keep their weights in external data, which is never rewritten anyway (BE-06).
pub const MAX_REWRITE_BYTES: u64 = 512 << 20;

/// The contents of `path`, or `None` when it is larger than `max` bytes. The size is checked on
/// the open handle and the read is capped, so a file that grows meanwhile is not read whole.
fn read_capped(path: &Path, max: u64) -> std::io::Result<Option<Vec<u8>>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > max {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= max).then_some(bytes))
}

/// Whether the file at `path` holds exactly `expected`, compared in chunks (the existing copy
/// is never read into memory whole; a size mismatch is decided from the metadata).
fn file_equals(path: &Path, expected: &[u8]) -> std::io::Result<bool> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut reader = std::io::BufReader::new(file);
    let mut buf = vec![0u8; 1 << 16];
    let mut rest = expected;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            return Ok(rest.is_empty());
        }
        let (Some(got), Some(want)) = (buf.get(..n), rest.get(..n)) else {
            return Ok(false); // the file grew past the expected length
        };
        if got != want {
            return Ok(false);
        }
        rest = rest.get(n..).unwrap_or_default();
    }
}

/// Rewrite `src` into `dir/<stem>-<sha256 16 hex>-v<version>.onnx` (written to a temporary file
/// and renamed into place; reused when it exists). `src` itself is never modified. A model
/// larger than [`MAX_REWRITE_BYTES`] is not read and reported as [`Cached::Original`].
pub fn rewrite_cached(src: &Path, dir: &Path, opts: &RewriteOptions) -> Result<Cached> {
    rewrite_cached_capped(src, dir, opts, MAX_REWRITE_BYTES)
}

/// Rewrite the model file `src` in memory; nothing is written anywhere. A model larger than
/// [`MAX_REWRITE_BYTES`] is not read and reported as [`Outcome::Unchanged`].
pub fn rewrite_file(src: &Path, opts: &RewriteOptions) -> Result<Outcome> {
    rewrite_file_capped(src, opts, MAX_REWRITE_BYTES).map(|(outcome, _)| outcome)
}

/// [`rewrite_file`] with the size limit given, plus the SHA-256 (hex) of `src`'s bytes when it
/// was rewritten (empty otherwise).
fn rewrite_file_capped(
    src: &Path,
    opts: &RewriteOptions,
    max_bytes: u64,
) -> Result<(Outcome, String)> {
    let Some(bytes) =
        read_capped(src, max_bytes).with_context(|| format!("reading {}", src.display()))?
    else {
        let size = std::fs::metadata(src).map(|m| m.len()).unwrap_or(0);
        tracing::info!(
            "model {}: {size} bytes is over the CoreML rewrite limit of {max_bytes} bytes \
             (MAX_REWRITE_BYTES); loading it without the graph rewrite",
            src.display()
        );
        let skipped = Vec::new();
        return Ok((Outcome::Unchanged { skipped }, String::new()));
    };
    let outcome = rewrite(&bytes, opts).with_context(|| format!("parsing {}", src.display()))?;
    let sha = match outcome {
        Outcome::Rewritten(_) => sha256_hex(&bytes),
        _ => String::new(),
    };
    Ok((outcome, sha))
}

fn rewrite_cached_capped(
    src: &Path,
    dir: &Path,
    opts: &RewriteOptions,
    max_bytes: u64,
) -> Result<Cached> {
    let (outcome, sha) = rewrite_file_capped(src, opts, max_bytes)?;
    let r = match outcome {
        Outcome::Unchanged { skipped } => return Ok(Cached::Original { skipped }),
        Outcome::ExternalData => return Ok(Cached::ExternalData),
        Outcome::Rewritten(r) => r,
    };
    let path = dir.join(cache_file_name(src, &sha));
    // A cache hit is trusted only when its bytes are exactly the rewrite just computed (the
    // rewrite is deterministic): a file somebody else put at this predictable path, or a
    // truncated / stale one, is replaced (BE-04).
    match file_equals(&path, &r.bytes) {
        Ok(true) => {
            return Ok(Cached::Rewritten {
                path,
                counts: r.counts,
                skipped: r.skipped,
                created: false,
            });
        }
        Ok(false) => tracing::warn!(
            "cached CoreML rewrite {} does not match the rewrite of {}; replacing it",
            path.display(),
            src.display()
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::debug!(
            "cached rewrite {} unreadable ({e}); rewriting",
            path.display()
        ),
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp = dir.join(format!(
        ".{}.tmp-{}-{}",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let write = || -> Result<()> {
        std::fs::write(&tmp, &r.bytes).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &path)
            .with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(Cached::Rewritten {
        path,
        counts: r.counts,
        skipped: r.skipped,
        created: true,
    })
}

// ---- tests -------------------------------------------------------------------------------------

#[cfg(test)]
mod tests;
