//! Which frames a run labels ([`FrameFilter`]): the Review queue's filters as `key=value` pairs,
//! with the import, `again` and the limit. The overlap check and the steps after an import or a run
//! take the same filter.

use super::{DEFAULT_LIMIT, MAX_LIMIT};
use crate::collect::labels::queue::Filters;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Which frames a run labels: the Review queue's filters (`bucket`, `scene`, `camera`,
/// `label` (any of several classes, separated by `|`: `label=person|car`), `status`, `source`,
/// `date_from` / `date_to` (`YYYY-MM-DD`) with the optional `time_from` / `time_to` (`HH:MM`,
/// 24-hour): the frames' own times kept, read in the zone recorded when the filter was made
/// ([`Self::zone`]; [`crate::collect::labels::queue::TimeRange`]), `auto`; `auto=overlaps` and
/// `auto=both` need [`Filters::wanted`], which [`AutolabelJob`](super::AutolabelJob) sets from the
/// config as the Review tab does), `import=<id>|any` (imported frames), `again=1` (also frames
/// these labelers already looked at, see [`crate::collect::labels::AutoRun`]) and `limit` (most
/// frames, in queue order). Written `key=value` pairs separated by commas
/// (`scene=ir,status=unreviewed,limit=20`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameFilter {
    pub query: BTreeMap<String, String>,
    pub limit: usize,
    /// The zone the dates and times were picked in, recorded when the filter is made with any
    /// (the configured zone then: [`Self::parse`] takes the process's, a route pins the
    /// service's with [`Self::pin_zone`]), so a queued run keeps the frames the page showed
    /// when the zone changes before it starts. None (no date or time, or a record from before
    /// this field) = the configured zone when the run reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<crate::clock::Zone>,
}

/// The keys of a time range ([`crate::collect::labels::queue::TimeRange`]).
const RANGE_KEYS: [&str; 4] = ["date_from", "time_from", "date_to", "time_to"];

impl FrameFilter {
    /// Parse `text` (empty = defaults: every frame, unreviewed). `default_status` is used when
    /// `status` is not given.
    pub fn parse(text: &str, default_status: &str) -> Result<Self> {
        Self::parse_with_default(text, default_status, DEFAULT_LIMIT)
    }

    /// [`Self::parse`] with `default_limit` when `limit` is not given (the overlap check's larger
    /// one). Decided by the parsed keys, never by the text (QA-106: `limit = 7`, `LIMIT=7`).
    pub fn parse_with_default(
        text: &str,
        default_status: &str,
        default_limit: usize,
    ) -> Result<Self> {
        let mut query = BTreeMap::new();
        let mut limit = default_limit;
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (k, v) = part
                .split_once('=')
                .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
                .ok_or_else(|| anyhow::anyhow!("'{part}' is not key=value"))?;
            match k.as_str() {
                "limit" => {
                    limit = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("limit: '{v}' is not a number"))?;
                }
                "again" => {
                    if !matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                        bail!(
                            "again: '{v}' is not 1, true or yes (leave it out to skip frames \
                               these labelers already looked at)"
                        );
                    }
                    query.insert(k, "1".into());
                }
                "bucket" | "scene" | "camera" | "label" | "status" | "source" | "auto"
                | "import" | "date_from" | "date_to" | "time_from" | "time_to" => {
                    query.insert(k, v);
                }
                other => bail!(
                    "unknown frame filter '{other}' (bucket, scene, camera, label, status, \
                     source, auto, import, date_from, time_from, date_to, time_to, again, limit)"
                ),
            }
        }
        query.entry("source".into()).or_insert_with(|| "all".into());
        query
            .entry("status".into())
            .or_insert_with(|| default_status.into());
        if !(1..=MAX_LIMIT).contains(&limit) {
            bail!("limit must be between 1 and {MAX_LIMIT}");
        }
        let mut f = Self {
            query,
            limit,
            zone: None,
        };
        f.pin_zone(crate::clock::zone());
        f.filters()?;
        Ok(f)
    }

    /// Record `zone` as the one the dates and times are read in ([`Self::zone`]), when the
    /// filter has any (else it stays None).
    pub fn pin_zone(&mut self, zone: crate::clock::Zone) {
        let ranged = RANGE_KEYS
            .iter()
            .any(|k| self.query.get(*k).is_some_and(|v| !v.trim().is_empty()));
        self.zone = ranged.then_some(zone);
    }

    /// The Review queue filters, the times read in [`Self::zone`] (else the configured zone now,
    /// [`crate::clock::zone`]).
    pub fn filters(&self) -> Result<Filters> {
        self.filters_in(self.zone.unwrap_or_else(crate::clock::zone))
    }

    /// [`Self::filters`] with the times read in `zone`.
    pub fn filters_in(&self, zone: crate::clock::Zone) -> Result<Filters> {
        let mut q = self.query.clone();
        q.remove("import");
        q.remove("again");
        // `|` separates the classes here (a comma separates the filters); the queue takes a
        // comma list.
        if let Some(l) = q.get_mut("label") {
            *l = l.replace('|', ",");
        }
        Filters::from_query_in(&q, zone).map_err(anyhow::Error::msg)
    }

    /// `again=1`: label frames these labelers already looked at too.
    pub fn again(&self) -> bool {
        self.query.contains_key("again")
    }

    /// `import=` value: `any` or an import id.
    pub fn import(&self) -> Option<&str> {
        self.query.get("import").map(String::as_str)
    }

    /// Whether a frame with `source` (`import:<id>` or none) passes the `import` filter.
    pub fn accepts_source(&self, source: Option<&str>) -> bool {
        match self.import() {
            None => true,
            Some("any") => source.is_some_and(|s| s.starts_with("import:")),
            Some(id) => source.and_then(|s| s.strip_prefix("import:")) == Some(id),
        }
    }

    /// `scene=ir, status=unreviewed, limit 20`.
    pub fn describe(&self) -> String {
        let mut s: Vec<String> = self.query.iter().map(|(k, v)| format!("{k}={v}")).collect();
        s.push(format!("limit {}", self.limit));
        s.join(", ")
    }
}

impl Default for FrameFilter {
    fn default() -> Self {
        Self {
            query: [
                ("source".to_string(), "all".to_string()),
                ("status".to_string(), "unreviewed".to_string()),
            ]
            .into(),
            limit: DEFAULT_LIMIT,
            zone: None,
        }
    }
}
