//! Counts the bytes of the Storage card's "your data" rows ([`Disk`]).
//!
//! An export's images are hard links to the dataset's, and a training run's to the export's: one
//! file with a name in several rows. The rule:
//!
//! - The total ([`Disk::total`]) counts each byte once over all rows.
//! - A folder things live in (dataset, models, tools) shows all it holds ([`Used::held`]), whatever
//!   other names its files have.
//! - A folder made from the dataset (an export, a run, a work folder) shows what deleting it frees
//!   ([`Used::freed`]), and names what it shares ([`Used::in_dataset`], [`Used::elsewhere`]).
//!
//! What the card lists as safe to clear is no data: it is left out wherever it lies
//! ([`Disk::without`]). A row inside another row's folder is in that row too; the total counts it
//! with the outer one.

use crate::training::retry::{LinkId, files_in, link_id};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A file's place: volume and file number.
type FileKey = (u64, u64);

/// `p` as the file system names it, so one folder written in two ways compares equal; made absolute
/// when that cannot be asked (it is not there).
pub(super) fn real(p: &Path) -> PathBuf {
    p.canonicalize()
        .or_else(|_| std::path::absolute(p))
        .unwrap_or_else(|_| p.to_path_buf())
}

/// Whose files [`Disk::read`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// The dataset folder or the folder under review.
    Dataset,
    Data,
    /// Rebuilt or downloaded again when needed: the rows of [`super::rebuilt_item`] only.
    Rebuilt,
}

/// What [`Disk::read`] found in a row's folders, each file once.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Used {
    /// Every file.
    pub held: u64,
    /// The files with no name outside these folders: what deleting them all frees.
    pub freed: u64,
    /// Of the rest, the files that are also the dataset's.
    pub in_dataset: u64,
    /// Of the rest, the others: also in another row, or in a folder that is none.
    pub elsewhere: u64,
    /// Both by folder, a file with names in two counted in the first: they add up to the row's.
    pub dirs: Vec<DirBytes>,
}

/// One folder's part of [`Used::held`] and [`Used::freed`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DirBytes {
    pub held: u64,
    pub freed: u64,
}

/// A file with several names, met in a row.
struct Linked {
    len: u64,
    /// How many names it has, and how many of them are in the row.
    names: u64,
    here: u64,
    /// The folder of [`Used::dirs`] it was met in first.
    dir: usize,
}

/// Bytes over several folders, each file once.
#[derive(Debug, Default)]
struct Tally {
    /// The files with several names, and their bytes.
    linked: HashSet<FileKey>,
    linked_bytes: u64,
    /// Each folder read, with the bytes of its files that have one name. Those can only be met twice
    /// when one folder lies inside another, so they need no place in `linked`.
    dirs: Vec<(PathBuf, u64)>,
}

impl Tally {
    fn add_linked(&mut self, key: FileKey, len: u64) {
        if self.linked.insert(key) {
            self.linked_bytes = self.linked_bytes.saturating_add(len);
        }
    }

    fn total(&self) -> u64 {
        let inside_another = |i: usize, dir: &Path| {
            self.dirs
                .iter()
                .enumerate()
                .any(|(j, (o, _))| j != i && dir.starts_with(o) && (dir != o || j < i))
        };
        self.dirs
            .iter()
            .enumerate()
            .filter(|(i, (dir, _))| !inside_another(*i, dir))
            .map(|(_, (_, bytes))| bytes)
            .sum::<u64>()
            .saturating_add(self.linked_bytes)
    }
}

/// Reads the rows' folders, one row at a time, and keeps the totals over all of them.
#[derive(Debug, Default)]
pub(super) struct Disk {
    skip: HashSet<PathBuf>,
    all: Tally,
    rebuilt: Tally,
    /// The dataset rows' files with several names.
    dataset: HashSet<FileKey>,
}

impl Disk {
    /// Leaves out `safe`, files and folders, wherever they lie.
    pub(super) fn without<'a>(safe: impl IntoIterator<Item = &'a Path>) -> Self {
        Self {
            skip: safe.into_iter().map(real).collect(),
            ..Self::default()
        }
    }

    /// The files of one row, in `dirs` (folders, or single files). The dataset's rows are read first:
    /// [`Used::in_dataset`] knows only what was read before.
    pub(super) fn read(&mut self, dirs: &[PathBuf], kind: Kind) -> Used {
        let mut used = Used::default();
        let mut linked: HashMap<FileKey, Linked> = HashMap::new();
        for (at, dir) in dirs.iter().enumerate() {
            let dir = real(dir);
            // Bytes of the files with one name.
            let mut single = 0u64;
            let mut each = |id: Option<LinkId>, len: u64| match id.filter(|id| id.links > 1) {
                Some(id) => {
                    linked
                        .entry((id.volume, id.index))
                        .or_insert(Linked {
                            len,
                            names: id.links,
                            here: 0,
                            dir: at,
                        })
                        .here += 1;
                }
                None => single = single.saturating_add(len),
            };
            let skip = |p: &Path| self.skip.contains(p);
            match std::fs::metadata(&dir) {
                _ if skip(&dir) => {}
                Ok(md) if md.is_file() => each(link_id(&dir, &md), md.len()),
                _ => files_in(&dir, &skip, &mut each),
            }
            used.dirs.push(DirBytes {
                held: single,
                freed: single,
            });
            if kind == Kind::Rebuilt {
                self.rebuilt.dirs.push((dir.clone(), single));
            }
            self.all.dirs.push((dir, single));
        }
        for (key, file) in linked {
            let len = file.len;
            let frees = file.here >= file.names;
            if let Some(d) = used.dirs.get_mut(file.dir) {
                d.held = d.held.saturating_add(len);
                if frees {
                    d.freed = d.freed.saturating_add(len);
                }
            }
            if !frees {
                let shared = if self.dataset.contains(&key) {
                    &mut used.in_dataset
                } else {
                    &mut used.elsewhere
                };
                *shared = shared.saturating_add(len);
            }
            if kind == Kind::Dataset {
                self.dataset.insert(key);
            }
            self.all.add_linked(key, len);
            if kind == Kind::Rebuilt {
                self.rebuilt.add_linked(key, len);
            }
        }
        used.held = used.dirs.iter().map(|d| d.held).sum();
        used.freed = used.dirs.iter().map(|d| d.freed).sum();
        used
    }

    /// Every byte read, once.
    pub(super) fn total(&self) -> u64 {
        self.all.total()
    }

    /// Of [`Self::total`], the bytes of the [`Kind::Rebuilt`] rows.
    pub(super) fn rebuilt(&self) -> u64 {
        self.rebuilt.total()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
