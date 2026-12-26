//! Frame selection of an import (pure): the FFmpeg `select` expression that keeps scene changes
//! at a bounded rate ([`select_expr`]), near-duplicate removal by dHash ([`dedup`]), the
//! per-scene quotas ([`quotas`]), k-center greedy selection over embeddings ([`k_center`],
//! cosine distance) or dHashes ([`k_center_hamming`]), and the candidate budget of an import
//! shared fairly by cameras, videos and images before anything is extracted ([`budget`]).

use std::collections::BTreeMap;

/// The FFmpeg `select` filter expression of an extraction: the first frame; then a frame whose
/// scene-change score is above `scene` and at least `1 / max_fps` seconds after the last kept
/// one; and in any case one frame every `every_s` seconds (so a still scene is sampled too).
/// `every_s <= 0` turns the periodic frame off; `max_fps <= 0` removes the rate limit.
///
/// `prev_selected_t` is NAN before the first selection, and every comparison with NAN is false,
/// hence the explicit first-frame term.
pub fn select_expr(scene: f32, max_fps: f32, every_s: f32) -> String {
    let scene = fmt_num(f64::from(scene.clamp(0.0, 1.0)));
    let change = if max_fps > 0.0 {
        format!(
            "gt(scene,{scene})*gte(t-prev_selected_t,{})",
            fmt_num(1.0 / f64::from(max_fps))
        )
    } else {
        format!("gt(scene,{scene})")
    };
    let periodic = if every_s > 0.0 {
        format!("+gte(t-prev_selected_t,{})", fmt_num(f64::from(every_s)))
    } else {
        String::new()
    };
    format!("if(isnan(prev_selected_t),1,{change}{periodic})")
}

/// A number for an FFmpeg expression: at most 4 decimals, no trailing zeros, never exponent form.
fn fmt_num(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s.to_string()
    }
}

/// Indices of `frames` (dHash, group, time in seconds) kept when dropping near duplicates: in
/// order, a frame is dropped when its dHash is within `max_hamming` bits of a frame kept before
/// it of the same group (camera) at most `window_s` seconds apart; `window_s <= 0` compares with
/// every kept frame of the group. The window is what the collector does too (10 minutes there):
/// a fixed camera's frames are all near duplicates by dHash (a person crossing the view flips a
/// few of the 64 bits at most), so without it a long clip would keep a single frame.
pub fn dedup(frames: &[(u64, &str, f64)], max_hamming: u32, window_s: f64) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    let mut by_group: BTreeMap<&str, Vec<(u64, f64)>> = BTreeMap::new();
    for (i, (h, group, t)) in frames.iter().enumerate() {
        let seen = by_group.entry(group).or_default();
        if seen.iter().any(|(k, kt)| {
            (window_s <= 0.0 || (t - kt).abs() <= window_s)
                && crate::collect::dhash::hamming(*k, *h) <= max_hamming
        }) {
            continue;
        }
        seen.push((*h, *t));
        kept.push(i);
    }
    kept
}

/// How many of `total` frames each group gets when `available` frames are in each: an equal
/// share per group, capped by what the group has, the rest handed out again to the groups that
/// still have frames (water filling), larger remainders first. Never more than `available`.
pub fn quotas(available: &BTreeMap<String, usize>, total: usize) -> BTreeMap<String, usize> {
    let mut out: BTreeMap<String, usize> = available.keys().map(|k| (k.clone(), 0)).collect();
    let mut left = total.min(available.values().sum());
    while left > 0 {
        let open: Vec<&String> = available
            .iter()
            .filter(|(k, n)| out.get(*k).copied().unwrap_or(0) < **n)
            .map(|(k, _)| k)
            .collect();
        if open.is_empty() {
            break;
        }
        let share = (left / open.len()).max(1);
        // Fill the groups with the most frames left first, so the 1-frame round-robin of the
        // last remainder goes to the groups that can take it.
        let mut order = open.clone();
        order.sort_by_key(|k| {
            let room = available.get(*k).copied().unwrap_or(0) - out.get(*k).copied().unwrap_or(0);
            (std::cmp::Reverse(room), (*k).clone())
        });
        for k in order {
            if left == 0 {
                break;
            }
            let have = out.get(k).copied().unwrap_or(0);
            let room = available.get(k).copied().unwrap_or(0) - have;
            let take = share.min(room).min(left);
            out.insert(k.clone(), have + take);
            left -= take;
        }
    }
    out
}

/// Equal shares of `total` over slots of the given capacities (water filling): each open slot
/// gets `left / open` (at least 1) up to its capacity, the rest handed out again until nothing
/// is left or every slot is full; the 1-frame remainders go to the lowest slots first.
fn fill(caps: &[usize], total: usize) -> Vec<usize> {
    let mut out = vec![0usize; caps.len()];
    let mut left = total.min(caps.iter().sum());
    while left > 0 {
        let open: Vec<usize> = (0..caps.len())
            .filter(|i| out.get(*i) < caps.get(*i))
            .collect();
        if open.is_empty() {
            break;
        }
        let share = (left / open.len()).max(1);
        for i in open {
            if left == 0 {
                break;
            }
            let (Some(o), Some(c)) = (out.get_mut(i), caps.get(i)) else {
                continue;
            };
            let take = share.min(c - *o).min(left);
            *o += take;
            left -= take;
        }
    }
    out
}

/// `k` of `n` indices spread evenly (the middle of each of `k` equal strides), ascending; all of
/// them when `k >= n`.
pub fn stride(n: usize, k: usize) -> Vec<usize> {
    if k >= n {
        return (0..n).collect();
    }
    (0..k).map(|i| ((2 * i + 1) * n) / (2 * k)).collect()
}

/// The candidate budget of an import ([`budget`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Budget {
    /// Frames each video may give (its `--max-frames`), in the order of the videos; 0 = the
    /// video is skipped (more videos than the budget has frames).
    pub per_video: Vec<usize>,
    /// Images kept ([`stride`]-sampled when fewer than the images found).
    pub images: usize,
    /// Images found.
    pub image_total: usize,
}

impl Budget {
    /// Videos skipped.
    pub fn skipped_videos(&self) -> usize {
        self.per_video.iter().filter(|q| **q == 0).count()
    }

    /// The largest per-video quota (0 without videos).
    pub fn max_per_video(&self) -> usize {
        self.per_video.iter().copied().max().unwrap_or(0)
    }

    /// The smallest quota of a video that is read (0 without videos).
    pub fn min_per_video(&self) -> usize {
        self.per_video
            .iter()
            .copied()
            .filter(|q| *q > 0)
            .min()
            .unwrap_or(0)
    }

    /// Warnings for the report and the preview; `total` is the import's candidate budget.
    pub fn warnings(&self, total: usize) -> Vec<String> {
        let mut w = Vec::new();
        let skipped = self.skipped_videos();
        if skipped > 0 {
            w.push(format!(
                "{skipped} of {} videos skipped: the import reads at most {total} candidate \
                 frames, one at least per video (an even spread of the videos per camera is \
                 read); import fewer videos at a time",
                self.per_video.len()
            ));
        }
        if self.images < self.image_total {
            w.push(format!(
                "{} of {} images used (an even spread): the import reads at most {total} \
                 candidate frames, shared fairly by the cameras' videos and the images",
                self.images, self.image_total
            ));
        }
        w
    }
}

/// Share the candidate budget `total` of an import fairly: the cameras of the videos
/// (`video_cameras`, one entry per video) and the images (as one more group) get equal shares
/// (water filling: a group that cannot use its share, at most `per_video_max` per video or the
/// images it has, leaves the rest to the others); each camera's share is split equally by its
/// videos, at most `per_video_max` and at least 1 each. A camera with fewer frames than videos
/// reads one frame of an even spread ([`stride`]) of them. Pure.
pub fn budget(
    video_cameras: &[&str],
    n_images: usize,
    total: usize,
    per_video_max: usize,
) -> Budget {
    let per_video_max = per_video_max.max(1);
    let mut cams: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, c) in video_cameras.iter().enumerate() {
        cams.entry(c).or_default().push(i);
    }
    // The groups: the cameras in name order, then the images.
    let mut caps: Vec<usize> = cams
        .values()
        .map(|v| v.len().saturating_mul(per_video_max))
        .collect();
    caps.push(n_images);
    let shares = fill(&caps, total);
    let mut per_video = vec![0usize; video_cameras.len()];
    for (vids, share) in cams.values().zip(&shares) {
        if *share < vids.len() {
            for k in stride(vids.len(), *share) {
                if let Some(q) = vids.get(k).and_then(|v| per_video.get_mut(*v)) {
                    *q = 1;
                }
            }
        } else {
            let q = fill(&vec![per_video_max; vids.len()], *share);
            for (v, n) in vids.iter().zip(q) {
                if let Some(slot) = per_video.get_mut(*v) {
                    *slot = n;
                }
            }
        }
    }
    Budget {
        per_video,
        images: shares.last().copied().unwrap_or(0),
        image_total: n_images,
    }
}

/// Cosine distance of two L2-normalized vectors (`1 - a.b`, clamped to 0..2).
fn cos_dist(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    (1.0 - dot).clamp(0.0, 2.0)
}

/// Generic k-center greedy (Gonzalez): start from `first`, then repeatedly take the point
/// farthest from everything taken (ties: the lowest index). Exact: every distance from an untaken
/// point to the newest pick is computed. O(n*k): taken points are marked in `taken` (a lookup
/// in the picks list made it O(n*k^2), minutes for 20,000 candidates and 5,000 frames) and left
/// out of both loops (their distance is never read again).
fn k_center_by(n: usize, k: usize, first: usize, dist: impl Fn(usize, usize) -> f64) -> Vec<usize> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let first = first.min(n - 1);
    let mut chosen = vec![first];
    let mut taken = vec![false; n];
    if let Some(t) = taken.get_mut(first) {
        *t = true;
    }
    let mut near: Vec<f64> = (0..n).map(|i| dist(i, first)).collect();
    while chosen.len() < k.min(n) {
        let mut best: Option<(usize, f64)> = None;
        for ((i, d), t) in near.iter().enumerate().zip(&taken) {
            if *t {
                continue;
            }
            if best.is_none_or(|(_, b)| *d > b) {
                best = Some((i, *d));
            }
        }
        let Some((pick, _)) = best else { break };
        chosen.push(pick);
        if let Some(t) = taken.get_mut(pick) {
            *t = true;
        }
        for ((i, d), t) in near.iter_mut().enumerate().zip(&taken) {
            if *t {
                continue;
            }
            let x = dist(i, pick);
            if x < *d {
                *d = x;
            }
        }
    }
    chosen
}

/// The point closest to the mean of `vectors` (the k-center start: a typical frame rather than
/// an outlier).
fn medoid_start(vectors: &[&[f32]]) -> usize {
    let Some(dim) = vectors.first().map(|v| v.len()) else {
        return 0;
    };
    let mut mean = vec![0f64; dim];
    for v in vectors {
        for (m, x) in mean.iter_mut().zip(v.iter()) {
            *m += f64::from(*x);
        }
    }
    let n = vectors.len() as f64;
    for m in &mut mean {
        *m /= n;
    }
    let mut best = (0usize, f64::INFINITY);
    for (i, v) in vectors.iter().enumerate() {
        let d: f64 = v
            .iter()
            .zip(&mean)
            .map(|(x, m)| (f64::from(*x) - m).powi(2))
            .sum();
        if d < best.1 {
            best = (i, d);
        }
    }
    best.0
}

/// `k` of `vectors` (L2-normalized embeddings) by k-center greedy on the cosine distance,
/// starting at the frame closest to the mean. Returns indices into `vectors`, in pick order.
pub fn k_center(vectors: &[&[f32]], k: usize) -> Vec<usize> {
    let first = medoid_start(vectors);
    k_center_by(vectors.len(), k, first, |i, j| {
        match (vectors.get(i), vectors.get(j)) {
            (Some(a), Some(b)) => cos_dist(a, b),
            _ => 0.0,
        }
    })
}

/// `k` of `hashes` by k-center greedy on the dHash Hamming distance (bits / 64), starting at
/// the first frame: the selection without embeddings.
pub fn k_center_hamming(hashes: &[u64], k: usize) -> Vec<usize> {
    k_center_by(hashes.len(), k, 0, |i, j| {
        match (hashes.get(i), hashes.get(j)) {
            (Some(a), Some(b)) => f64::from(crate::collect::dhash::hamming(*a, *b)) / 64.0,
            _ => 0.0,
        }
    })
}

/// Pick `total` of the candidates, balanced by `group` (the scene): each group's quota
/// ([`quotas`]; or one group with everything when `balance` is off) filled by k-center within the
/// group, using the embeddings when every candidate has one, else the dHash. `embeddings` is
/// one flat slice of rows and the row length (row `i` at `i * dim ..`, as the import reads them,
/// with no `Vec` per row). Returns candidate indices sorted ascending.
pub fn pick(
    groups: &[&str],
    hashes: &[u64],
    embeddings: Option<(&[f32], usize)>,
    total: usize,
    balance: bool,
) -> Vec<usize> {
    let mut members: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, g) in groups.iter().enumerate() {
        let key = if balance {
            (*g).to_string()
        } else {
            String::new()
        };
        members.entry(key).or_default().push(i);
    }
    let avail: BTreeMap<String, usize> =
        members.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let q = quotas(&avail, total);
    let mut out = Vec::new();
    for (g, idx) in &members {
        let k = q.get(g).copied().unwrap_or(0);
        let picked: Vec<usize> = match embeddings {
            Some((e, dim)) if dim > 0 && Some(e.len()) == hashes.len().checked_mul(dim) => {
                let vs: Vec<&[f32]> = idx
                    .iter()
                    .filter_map(|i| e.get(i.checked_mul(dim)?..(i + 1).checked_mul(dim)?))
                    .collect();
                k_center(&vs, k)
            }
            _ => {
                let hs: Vec<u64> = idx.iter().filter_map(|i| hashes.get(*i).copied()).collect();
                k_center_hamming(&hs, k)
            }
        };
        out.extend(picked.into_iter().filter_map(|p| idx.get(p).copied()));
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
