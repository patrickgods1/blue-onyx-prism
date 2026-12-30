//! Reading the benchmark's stores for a load-modify-save: entry by entry ([`parse_lenient`]), an
//! unreadable file told from a damaged one ([`Unreadable`]), and nothing the save could lose
//! without a copy ([`load_or_move_aside`]). The results, the history, the stored predictions and
//! the labels snapshot use it.

use anyhow::{Context, Result};
use std::path::Path;

/// Tag of the benchmark stores' asides ([`crate::json_aside`]): `<name>.bad-<time>`.
pub(crate) const ASIDE_TAG: &str = "bad";

/// A benchmark store that exists and could not be read (as opposed to one read and found
/// damaged): kept in a load's error chain so [`load_or_move_aside`] refuses the save and never
/// sets the file aside (QA-032).
#[derive(Debug)]
pub(crate) struct Unreadable(pub std::io::Error);

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Unreadable {}

/// The error of store `path` that could not be read (`e`, after the retries).
pub(crate) fn unreadable(path: &Path, e: std::io::Error) -> anyhow::Error {
    anyhow::Error::new(Unreadable(e)).context(format!("reading {}", path.display()))
}

/// Whether `e` says a store could not be read ([`Unreadable`]), not that it is damaged.
pub(crate) fn is_unreadable(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Unreadable>())
}

/// The text of `path`; None when it does not exist. A failed read is tried again
/// ([`crate::json_aside::read_retrying`]) and then an [`Unreadable`] error; text that is not
/// UTF-8 was read and is damaged (a plain error).
pub(crate) fn read_if_exists(path: &Path) -> Result<Option<String>> {
    let Some(bytes) = crate::json_aside::read_retrying(path).map_err(|e| unreadable(path, e))?
    else {
        return Ok(None);
    };
    String::from_utf8(bytes)
        .map(Some)
        .with_context(|| format!("parsing {}: not UTF-8 text", path.display()))
}

/// Parse the JSON object `text` (the file `path`) as `T` with its array field `list` taken
/// out and deserialized entry by entry as `E`. Entries that fail are dropped with a warning
/// naming the file and the entry (its `model` and `device` when present, else its position).
pub(crate) fn parse_lenient<T, E>(
    text: &str,
    list: &str,
    path: &Path,
) -> Result<(T, Vec<E>, Vec<String>)>
where
    T: serde::de::DeserializeOwned,
    E: serde::de::DeserializeOwned,
{
    let ctx = || format!("parsing {}", path.display());
    let mut v: serde_json::Value = serde_json::from_str(text).with_context(ctx)?;
    let obj = v
        .as_object_mut()
        .with_context(|| format!("parsing {}: not a JSON object", path.display()))?;
    let entries = match obj.remove(list) {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => anyhow::bail!("parsing {}: `{list}` is not a list", path.display()),
    };
    let head: T = serde_json::from_value(v).with_context(ctx)?;
    let mut items = Vec::with_capacity(entries.len());
    let mut warnings = Vec::new();
    for (i, e) in entries.into_iter().enumerate() {
        let name = entry_name(i + 1, &e);
        match serde_json::from_value::<E>(e) {
            Ok(x) => items.push(x),
            Err(err) => warnings.push(format!(
                "{}: dropped `{list}` entry {name}, which does not load: {err}",
                path.display()
            )),
        }
    }
    Ok((head, items, warnings))
}

/// How a warning names entry `n` (1-based) of a results list that does not load: `#3 ('model'
/// on device)`, `#3 ('model')` or `#3`, from the entry's `model` / `device` strings.
pub(in crate::benchmark) fn entry_name(n: usize, e: &serde_json::Value) -> String {
    let field = |k: &str| e.get(k).and_then(|x| x.as_str());
    match (field("model"), field("device")) {
        (Some(m), Some(d)) => format!("#{n} ('{m}' on {d})"),
        (Some(m), None) => format!("#{n} ('{m}')"),
        _ => format!("#{n}"),
    }
}

/// What a lenient load of a store read: the value (None: no file), its warnings, and how many
/// entries it dropped (each also has a warning; other warnings may be there too).
pub(crate) struct Load<T> {
    pub value: Option<T>,
    pub warnings: Vec<String>,
    pub dropped: usize,
}

/// `load(path)` for a load-modify-save (the caller holds the store's lock), keeping what the
/// save could lose ([`crate::json_aside`]'s policy, QA-032 / QA-033 / QA-126):
///
/// - a file that cannot be read ([`Unreadable`], after the retries) is an error: nothing is set
///   aside or saved over it;
/// - a file that was read and does not load is moved aside to `<name>.bad-<time>` (copied when
///   the rename fails, once per content) with a warning, and the caller starts without it;
///   when it cannot be set aside at all, an error;
/// - a file that loaded but dropped entries (a later version's, a hand edit) is copied whole
///   to such an aside before the caller's save drops them for good (once per content); when
///   that copy fails, an error.
///
/// Warnings are logged and returned. An error means the caller must not save.
pub(crate) fn load_or_move_aside<T>(
    path: &Path,
    load: impl Fn(&Path) -> Result<Load<T>>,
) -> Result<(Option<T>, Vec<String>)> {
    load_or_move_aside_with(path, load, &|from, to| std::fs::rename(from, to))
}

/// [`load_or_move_aside`] with the rename step given (tests make it fail, as Windows does for a
/// file another process holds).
pub(crate) fn load_or_move_aside_with<T>(
    path: &Path,
    load: impl Fn(&Path) -> Result<Load<T>>,
    rename: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<(Option<T>, Vec<String>)> {
    match load(path) {
        Ok(Load {
            value,
            mut warnings,
            dropped,
        }) => {
            if dropped > 0 {
                let (aside, new) =
                    crate::json_aside::copy_aside(path, ASIDE_TAG).with_context(|| {
                        format!(
                            "not overwriting {}: {dropped} entr{} that do not load could not be \
                         copied aside first; check the disk and the permissions of its folder",
                            path.display(),
                            if dropped == 1 { "y" } else { "ies" }
                        )
                    })?;
                warnings.push(if new {
                    format!(
                        "{}: kept a copy of the whole file, with the {dropped} dropped entr{}, \
                         in {} before saving; restore from it by hand with a version that \
                         reads them",
                        path.display(),
                        if dropped == 1 { "y" } else { "ies" },
                        aside.display()
                    )
                } else {
                    format!(
                        "{}: the dropped entries are already kept in {}",
                        path.display(),
                        aside.display()
                    )
                });
            }
            for w in &warnings {
                tracing::warn!("{w}");
            }
            Ok((value, warnings))
        }
        Err(e) if is_unreadable(&e) => Err(e).with_context(|| {
            format!(
                "not overwriting {}: it cannot be read (another program may hold it, or this \
                 account may not be allowed to read it); check its permissions and try again",
                path.display()
            )
        }),
        Err(e) => {
            let (dest, how) = crate::json_aside::move_or_copy_aside_with(path, ASIDE_TAG, rename)
                .with_context(|| {
                format!(
                    "{} does not load ({e:#}) and could not be set aside; not overwriting it",
                    path.display()
                )
            })?;
            let w = match how {
                crate::json_aside::Aside::Moved => format!(
                    "{} does not load ({e:#}); moved it aside to {} and started a new file",
                    path.display(),
                    dest.display()
                ),
                _ => format!(
                    "{} does not load ({e:#}); it could not be moved (another program may hold \
                     it), so it was {} {} and the new file replaces it",
                    path.display(),
                    how.verb(),
                    dest.display()
                ),
            };
            tracing::warn!("{w}");
            Ok((None, vec![w]))
        }
    }
}
