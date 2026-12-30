//! A video that is in the dataset already is not imported again (owner's decision N154): under another
//! day or camera its frames could be trained on and tested on.
//!
//! A video is known by its print ([`print_of`]: size and SHA-256 of its first and last MiB) and, when it is
//! from one of [`ID_SITES`], by the site's own id ([`site_key`]: two downloads of one video need not be the
//! same bytes, so there the id alone is enough). Each import records the videos it finished and the
//! frames of each that are in the dataset ([`ImportedVideo`], in `imports.jsonl`). A recorded video counts
//! only while one of those frames is still there ([`layout::frame_gone`]), so nobody is locked out: delete
//! them, by hand or by age, and the video can be imported again.
//!
//! [`Known`] holds the videos of the earlier imports and of the import at hand; [`split`] parts the videos
//! of an import, for the job and the preview; [`note`] says what was skipped and how to import it again.

use super::source;
use super::write::{IMPORTS_FILE, ImportLine, ImportedVideo};
use crate::clock::Zone;
use crate::collect::layout;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

/// How much of each end of a video its print reads.
const END: u64 = 1 << 20;
/// How much is read between two looks at `stop`.
const CHUNK: usize = 1 << 16;
/// Most videos a sentence names.
const NAMED: usize = 3;

/// The print of the video `path`: `<size>-<SHA-256 of its first and last MiB>`, of all of it when it is
/// smaller. None for an empty file, one that cannot be read (the extraction says what is wrong with it)
/// and once `stop` says so.
pub fn print_of(path: &Path, stop: &dyn Fn() -> bool) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    if size == 0 {
        return None;
    }
    let mut hash = Sha256::new();
    hash_next(&mut hash, &mut file, size.min(END), stop)?;
    if size > END {
        let tail = END.max(size - END);
        file.seek(SeekFrom::Start(tail)).ok()?;
        hash_next(&mut hash, &mut file, size - tail, stop)?;
    }
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Some(format!("{size}-{hex}"))
}

/// Add the next `n` bytes of `file` to `hash`.
fn hash_next(hash: &mut Sha256, file: &mut File, n: u64, stop: &dyn Fn() -> bool) -> Option<()> {
    let mut left = usize::try_from(n).ok()?;
    let mut buf = vec![0u8; left.min(CHUNK)];
    while left > 0 {
        if stop() {
            return None;
        }
        let part = buf.get_mut(..left.min(CHUNK))?;
        file.read_exact(part).ok()?;
        hash.update(&*part);
        left -= part.len();
    }
    Some(())
}

/// yt-dlp's extractors (lower case) that belong to no site, beside `generic...` and `wordpress:...`: they
/// read a player on any page. Exact names, because most others that end with `embed` are sites (`RumbleEmbed`,
/// `tvp:embed`). `NO_SITE` in `scripts/import_footage.py` is the same list.
const NO_SITE: [&str; 6] = [
    "html5",
    "camtasiaembed",
    "detikembed",
    "elementorembed",
    "plyrembed",
    "sibnetembed",
];

/// yt-dlp's extractors (lower case) whose id alone says which video it is: the site gives each video one id
/// and never gives it to another video, as read in yt-dlp's source. Only these, because skipping another
/// video is worse than missing a copy, and a copy with the same bytes is known by its print anyway. Many
/// others do not qualify: `telegram:embed` gives the number of a message within its channel, `Txxx` stands
/// for several sites, and the id from `facebook` or `twitter` can be that of a post, which may have several
/// videos.
const ID_SITES: [&str; 8] = [
    "youtube",
    "vimeo",
    "dailymotion",
    "rumbleembed",
    "instagram",
    "tiktok",
    "twitch:vod",
    "reddit",
];

/// Whether yt-dlp's `extractor` belongs to a site, so that the provenance keeps the id and the page it
/// reports. The others ([`NO_SITE`]) mostly make the id from the URL or a file name, so it can hold a token
/// of the query. `no_site` in `scripts/import_footage.py` is the same rule. Whether the id is enough to know
/// the video again is another question ([`site_key`]).
pub fn is_site(extractor: &str) -> bool {
    let e = extractor.trim().to_ascii_lowercase();
    !(e.is_empty()
        || e.starts_with("generic")
        || e.starts_with("wordpress:")
        || NO_SITE.contains(&e.as_str()))
}

/// The id by which a video of one of [`ID_SITES`] is known again (`youtube:<id>`), from the provenance's
/// site metadata `site`. None for every other site, and for an id with any character but those of an id
/// (a `?`, `=` or `&` is a piece of a query).
pub fn site_key(site: &serde_json::Value) -> Option<String> {
    let text = |k: &str| {
        site.get(k)
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
    };
    let extractor = text("extractor")
        .map(str::to_ascii_lowercase)
        .filter(|e| ID_SITES.contains(&e.as_str()))?;
    let id = text("id").filter(|id| {
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.:/".contains(c))
    })?;
    Some(format!("{extractor}:{id}"))
}

/// A video of the import at hand.
#[derive(Debug, Clone, Copy)]
pub struct Look<'a> {
    pub path: &'a Path,
    /// What the sentences call it: its file name or its URL.
    pub name: &'a str,
    pub camera: &'a str,
    pub print: Option<&'a str>,
    pub site: Option<&'a str>,
}

/// A video that is skipped, and the copy that is in already.
#[derive(Debug, Clone)]
pub struct Same {
    /// The file that is skipped.
    pub path: PathBuf,
    pub name: String,
    /// `clip2.mp4 is the same video as clip.mp4, imported on 2026-12-20 as camera yard`.
    pub text: String,
    /// The files to delete before it can be imported again; None when the copy is in this import.
    pub frames: Option<String>,
    /// The length of the copy of an earlier import, in seconds.
    pub seconds: Option<f64>,
    /// The place of the copy among the videos of this import that are read.
    pub of: Option<usize>,
}

impl Same {
    /// The line of the log: that it is skipped and how to import it again.
    pub fn line(&self) -> String {
        match self.again() {
            Some(again) => format!("{}: skipped. {again}", self.text),
            None => format!("{}: skipped", self.text),
        }
    }

    /// How to import it again; None when the copy is in this import. No full stop at the end.
    fn again(&self) -> Option<String> {
        let frames = self.frames.as_ref()?;
        Some(format!(
            "To import {} again, first delete the frames it left, the .jpg and the .json of each: {frames}",
            self.name
        ))
    }
}

/// Where a video with some print or id is.
#[derive(Debug, Clone, Copy)]
enum At {
    /// Index into [`Known::earlier`].
    Earlier(usize),
    /// Index into [`Known::here`].
    Here(usize),
}

/// The videos that are in: of the earlier imports into a dataset folder, and those of the import at
/// hand so far.
#[derive(Debug, Default)]
pub struct Known {
    dir: PathBuf,
    /// The day of the import and the video, oldest first.
    earlier: Vec<(String, ImportedVideo)>,
    /// Name and camera.
    here: Vec<(String, String)>,
    by_sign: HashMap<String, Vec<At>>,
    /// Lines of the list of imports that did not read, or 1 for the whole file.
    unread: u64,
}

impl Known {
    /// The videos the imports into `dir` recorded; their days in `zone`.
    pub fn read(dir: &Path, zone: Zone) -> Known {
        let read = layout::read_lines::<ImportLine>(&dir.join(IMPORTS_FILE));
        let mut known = Known {
            dir: dir.to_path_buf(),
            unread: read.left_out(),
            ..Known::default()
        };
        for line in read.lines {
            let day = chrono::DateTime::parse_from_rfc3339(&line.created)
                .map_or_else(|_| line.created.clone(), |t| zone.display_date(t));
            for v in line.videos {
                let at = At::Earlier(known.earlier.len());
                for sign in v.print.iter().chain(&v.site) {
                    known.by_sign.entry(sign.clone()).or_default().push(at);
                }
                known.earlier.push((day.clone(), v));
            }
        }
        known
    }

    /// Why a video of an earlier import may not be recognised.
    pub fn problem(&self) -> Option<String> {
        (self.unread > 0).then(|| {
            format!(
                "{} could not be read in full, so a video that was imported before may come in again. Its \
                 frames could then be used for both training and testing, and a test would look better \
                 than it is",
                self.dir.join(IMPORTS_FILE).display()
            )
        })
    }

    /// The sizes of the earlier videos: a video of another size is none of them.
    pub fn sizes(&self) -> HashSet<u64> {
        self.earlier
            .iter()
            .filter_map(|(_, v)| v.print.as_deref()?.split_once('-')?.0.parse().ok())
            .collect()
    }

    /// The copy of `v` that is in already. None: `v` is the next video of this import.
    pub fn find(&mut self, v: &Look<'_>) -> Option<Same> {
        let signs = || v.print.into_iter().chain(v.site);
        let copy = signs()
            .filter_map(|s| self.by_sign.get(s))
            .flat_map(|at| at.iter().rev())
            .find(|at| self.left_frames(**at))
            .copied();
        let Some(at) = copy else {
            let at = At::Here(self.here.len());
            self.here.push((v.name.to_string(), v.camera.to_string()));
            for s in signs() {
                self.by_sign.entry(s.to_string()).or_default().push(at);
            }
            return None;
        };
        let same = Same {
            path: v.path.to_path_buf(),
            name: v.name.to_string(),
            text: String::new(),
            frames: None,
            seconds: None,
            of: None,
        };
        match at {
            At::Earlier(i) => {
                let (day, copy) = self.earlier.get(i)?;
                let what = if copy.name == v.name {
                    format!("{} was imported on {day}", v.name)
                } else {
                    format!(
                        "{} is the same video as {}, imported on {day}",
                        v.name, copy.name
                    )
                };
                let camera = if copy.camera == v.camera {
                    String::new()
                } else {
                    format!(" as camera {}", copy.camera)
                };
                Some(Same {
                    text: format!("{what}{camera}"),
                    frames: Some(frames_text(&self.dir, &copy.frames)),
                    seconds: copy.seconds,
                    ..same
                })
            }
            At::Here(i) => {
                let (name, camera) = self.here.get(i)?;
                let other = if name == v.name { "another " } else { "" };
                let camera = if camera == v.camera {
                    String::new()
                } else {
                    format!(" (camera {camera})")
                };
                Some(Same {
                    text: format!(
                        "{} is the same video as {other}{name}{camera} in this import",
                        v.name
                    ),
                    of: Some(i),
                    ..same
                })
            }
        }
    }

    /// Whether the video at `at` is in the dataset (or will be): one of its frames is still there.
    fn left_frames(&self, at: At) -> bool {
        match at {
            At::Here(_) => true,
            At::Earlier(i) => self.earlier.get(i).is_some_and(|(_, v)| {
                v.frames.iter().any(|rel| {
                    layout::parse_rel(rel).is_some() && !layout::frame_gone(&self.dir, rel)
                })
            }),
        }
    }
}

/// Which files those of `frames` of one video are that are still there, for a person who wants to delete
/// them: `the files with _imp-ab12-00010 to _imp-ab12-00021 in their names, in day/yard/2024-03-15 under
/// <dir>`. An import numbers its frames video by video, so no frame of another video is between the two.
/// (Frames of an import that was stopped and of the one that wrote the rest have two ids.) Every folder is
/// named: a file that is left keeps the video from coming in.
fn frames_text(dir: &Path, frames: &[String]) -> String {
    let rels: Vec<layout::Rel> = frames
        .iter()
        .filter(|r| !layout::frame_gone(dir, r))
        .filter_map(|r| layout::parse_rel(r))
        .collect();
    let mut numbers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for r in &rels {
        if let Some((_, name)) = r.stem.split_once("_imp-") {
            let id = name.rsplit_once('-').map_or(name, |(id, _)| id);
            numbers.entry(id).or_default().insert(name);
        }
    }
    let ranges: Vec<String> = numbers
        .values()
        .filter_map(|n| {
            let (a, b) = (n.first()?, n.last()?);
            Some(if a == b {
                format!("_imp-{a}")
            } else {
                format!("_imp-{a} to _imp-{b}")
            })
        })
        .collect();
    let named = if ranges.is_empty() {
        String::new()
    } else {
        format!(" with {} in their names", ranges.join(" or "))
    };
    let folders: BTreeSet<String> = rels
        .iter()
        .map(|r| format!("{}/{}/{}", r.scene, r.camera, r.date))
        .collect();
    let folders: Vec<&str> = folders.iter().map(String::as_str).collect();
    format!(
        "the files{named}, in {} under {}",
        folders.join(", "),
        dir.display()
    )
}

/// Part the `videos` of an import: the places of those it reads, in their order, and of those it skips, each
/// with the copy that is in ([`Known::find`]). Of copies in the import the first one whose name gives the
/// recording time ([`source::names_time`]) is read, else the first: the others would give their frames the
/// time of the file.
pub fn split(known: &mut Known, videos: &[Look<'_>]) -> (Vec<usize>, Vec<(usize, Same)>) {
    let (timed, rest): (Vec<usize>, Vec<usize>) =
        (0..videos.len()).partition(|i| videos.get(*i).is_some_and(|v| source::names_time(v.name)));
    let (mut kept, mut skipped) = (Vec::new(), Vec::new());
    for i in timed.into_iter().chain(rest) {
        let Some(v) = videos.get(i) else { continue };
        match known.find(v) {
            Some(same) => skipped.push((i, same)),
            None => kept.push(i),
        }
    }
    // `of` counts the videos as they were looked at; in the answer they are in the import's order.
    let looked = kept.clone();
    kept.sort_unstable();
    for (_, same) in &mut skipped {
        same.of = same
            .of
            .and_then(|k| looked.get(k))
            .and_then(|i| kept.binary_search(i).ok());
    }
    skipped.sort_by_key(|(i, _)| *i);
    (kept, skipped)
}

/// The first [`NAMED`] of `all` joined by `sep`, and how many more there are.
fn some_of<'a>(all: impl Iterator<Item = &'a str>, sep: &str) -> String {
    let all: Vec<&str> = all.collect();
    let named: Vec<&str> = all.iter().take(NAMED).copied().collect();
    let mut s = named.join(sep);
    if all.len() > NAMED {
        s.push_str(&format!(" and {} more", all.len() - NAMED));
    }
    s
}

/// What the summary, the warnings and the preview say of the `skipped` videos: which they are, why, and
/// how to import one again. None without any. No full stop at the end.
pub fn note(skipped: &[Same]) -> Option<String> {
    let first = skipped.first()?;
    let mut s = if skipped.len() == 1 {
        format!(
            "{}: skipped, so its frames are not used for both training and testing",
            first.text
        )
    } else {
        format!(
            "{} videos skipped, so their frames are not used for both training and testing: {}",
            skipped.len(),
            some_of(skipped.iter().map(|x| x.text.as_str()), "; ")
        )
    };
    if let Some(again) = skipped.iter().find_map(Same::again) {
        s.push_str(". ");
        s.push_str(&again);
    }
    Some(s)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
