//! The time part of the queue's filters: [`TimeRange`], the instants between a From and a To picked
//! as wall times of a zone (folds and gaps of daylight saving included), and [`DaySpan`], the first
//! and last frame day the page's date inputs show.

use super::super::super::layout;
use super::super::recommend;
use serde::Serialize;

/// `date_from` / `date_to` (`YYYY-MM-DD`) with the optional `time_from` / `time_to` (`HH:MM`,
/// 24-hour): the frames a queue keeps by their own time, the sidecar's `timestamp`
/// ([`recommend::event_ms`]), read in a zone (the configured one, [`crate::clock::zone`], for
/// [`super::Filters::from_query`]). Not the day folder: a folder is named by the collector's zone when the
/// frame was written, which need not be today's (folders written under UTC hold a Pacific
/// evening in the next day's folder), and folders are never renamed.
///
/// The bounds are instants, resolved once by [`Self::parse`] ([`crate::clock::Zone::parse_wall`]:
/// at a fold the earlier instant, in a gap the wall time moved forward by the gap): from =
/// `date_from` at `time_from` (else 00:00), included; to = `date_to` at `time_to` plus one minute
/// (the whole To minute is in), else the next day's 00:00, excluded. Either end absent =
/// unbounded. A frame whose timestamp does not parse is out whenever an end is set. The zone
/// also reads [`DaySpan`] (`dates`), with or without an end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeRange {
    /// Unix milliseconds, included.
    from_ms: Option<i64>,
    /// Unix milliseconds, excluded.
    to_ms: Option<i64>,
    zone: crate::clock::Zone,
}

impl Default for TimeRange {
    /// Unbounded, days read in UTC (a [`super::Filters`] built by hand; [`super::Filters::from_query`] takes the
    /// configured zone).
    fn default() -> Self {
        Self::any_in(crate::clock::Zone::Utc)
    }
}

/// 23:59, where a To day given without a time ends (for comparing walls).
const LAST_MINUTE: chrono::NaiveTime = match chrono::NaiveTime::from_hms_opt(23, 59, 0) {
    Some(t) => t,
    None => chrono::NaiveTime::MIN,
};

/// The widest offsets from UTC a zone has (UTC+14, UTC-12), in milliseconds: a day folder named
/// by its day in any zone holds frames from `14 h` before that UTC day to `12 h` after it.
const EAST_MOST_MS: i64 = 14 * 3_600_000;
const WEST_MOST_MS: i64 = 12 * 3_600_000;
const DAY_MS: i64 = 86_400_000;

/// Which pass of a wall time that happens twice (a fold) a bound takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    First,
    Last,
}

/// The instant (unix milliseconds) of wall time `naive` in `zone`, and whether it exists: at a
/// fold its first or last pass (`pass`); in a gap (it never happens) the first instant after the
/// gap, with `false`. None only out of chrono's range.
///
/// The candidates are `naive` read with the offsets in effect a day before, at and a day after
/// [`crate::clock::Zone::parse_wall`]'s instant (no zone changes its offset twice within a day);
/// one that reads back as `naive` is a pass. With none, the gap's end is found by bisection
/// between a day before (its wall is before `naive`) and that instant (after the gap, so after
/// `naive`): the first millisecond whose wall time is past `naive`.
fn wall_instant(
    zone: crate::clock::Zone,
    naive: chrono::NaiveDateTime,
    pass: Pass,
) -> Option<(i64, bool)> {
    use chrono::{DateTime, TimeDelta, Utc};
    let near = zone.parse_wall(naive)?;
    let day = TimeDelta::days(1);
    let passes = [
        near.checked_sub_signed(day),
        Some(near),
        near.checked_add_signed(day),
    ]
    .into_iter()
    .flatten()
    .filter_map(|t| {
        let offset = i64::from(zone.offset_at(t).local_minus_utc());
        let at = naive
            .checked_sub_signed(TimeDelta::seconds(offset))?
            .and_utc();
        (zone.wall(at) == naive).then_some(at.timestamp_millis())
    });
    let found = match pass {
        Pass::First => passes.min(),
        Pass::Last => passes.max(),
    };
    if let Some(ms) = found {
        return Some((ms, true));
    }
    let wall_of = |ms: i64| DateTime::<Utc>::from_timestamp_millis(ms).map(|t| zone.wall(t));
    let (mut lo, mut hi) = (near.timestamp_millis() - DAY_MS, near.timestamp_millis());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if wall_of(mid)? > naive {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some((hi, false))
}

/// `v` trimmed, None when absent or empty.
fn given(v: Option<&str>) -> Option<&str> {
    v.map(str::trim).filter(|v| !v.is_empty())
}

/// `HH:MM`, 24-hour, two digits each.
fn wall_time(t: &str) -> Option<chrono::NaiveTime> {
    let b = t.as_bytes();
    let two = |i: usize| -> Option<u32> {
        let (h, l) = (*b.get(i)?, *b.get(i + 1)?);
        (h.is_ascii_digit() && l.is_ascii_digit())
            .then(|| u32::from(h - b'0') * 10 + u32::from(l - b'0'))
    };
    if b.len() != 5 || b.get(2) != Some(&b':') {
        return None;
    }
    chrono::NaiveTime::from_hms_opt(two(0)?, two(3)?, 0)
}

impl TimeRange {
    /// No end, days read in `zone`.
    pub fn any_in(zone: crate::clock::Zone) -> Self {
        Self {
            from_ms: None,
            to_ms: None,
            zone,
        }
    }

    /// The range of `date_from` / `time_from` / `date_to` / `time_to` in `zone` (each trimmed;
    /// empty = not given). Errors name the field: not a `YYYY-MM-DD` date (or no such day), not an
    /// `HH:MM` time, a time without its date (`time_from: needs date_from`), or a From after the
    /// To (From and To the same minute keep that minute).
    ///
    /// Daylight saving: at a fold (a wall time that happens twice) From takes the first pass and
    /// To ends after the last; in a gap (a wall time that never happens) either end is the first
    /// instant after the gap, so a From of 02:30 on a spring-forward night in Los Angeles starts
    /// at 03:00 PDT and a To of 02:30 ends there. [`crate::clock::Zone::parse_wall`] stays as it
    /// is for its other callers.
    pub fn parse(
        date_from: Option<&str>,
        time_from: Option<&str>,
        date_to: Option<&str>,
        time_to: Option<&str>,
        zone: crate::clock::Zone,
    ) -> Result<Self, String> {
        let day = |field: &str, v: Option<&str>| -> Result<Option<chrono::NaiveDate>, String> {
            match given(v) {
                None => Ok(None),
                Some(d) => layout::date_ok(d)
                    .then(|| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                    .flatten()
                    .map(Some)
                    .ok_or_else(|| {
                        format!("{field}: '{}' is not a date (YYYY-MM-DD)", d.escape_debug())
                    }),
            }
        };
        let time = |field: &str, v: Option<&str>| -> Result<Option<chrono::NaiveTime>, String> {
            match given(v) {
                None => Ok(None),
                Some(t) => wall_time(t).map(Some).ok_or_else(|| {
                    format!(
                        "{field}: '{}' is not a time (HH:MM, 24-hour)",
                        t.escape_debug()
                    )
                }),
            }
        };
        let (df, tf) = (day("date_from", date_from)?, time("time_from", time_from)?);
        let (dt, tt) = (day("date_to", date_to)?, time("time_to", time_to)?);
        if df.is_none() && tf.is_some() {
            return Err("time_from: needs date_from (a time is of a day; pick a From day)".into());
        }
        if dt.is_none() && tt.is_some() {
            return Err("time_to: needs date_to (a time is of a day; pick a To day)".into());
        }
        let instant = |field: &str, wall: chrono::NaiveDateTime, pass: Pass| {
            wall_instant(zone, wall, pass).ok_or_else(|| format!("{field}: {wall} is out of range"))
        };
        // From: the first pass of its minute at a fold, the end of a gap it falls in.
        let from_ms = df
            .map(|d| {
                let wall = d.and_time(tf.unwrap_or_default());
                instant("date_from", wall, Pass::First).map(|(ms, _)| ms)
            })
            .transpose()?;
        let to_ms = match (dt, tt) {
            // To a minute: past its last pass at a fold; a minute a gap skips has no end of its
            // own, the range ends where the gap does.
            (Some(d), Some(t)) => {
                let (ms, exists) = instant("date_to", d.and_time(t), Pass::Last)?;
                Some(if exists { ms + 60_000 } else { ms })
            }
            // To a day: where the next day starts.
            (Some(d), None) => {
                let next = d
                    .succ_opt()
                    .ok_or_else(|| format!("date_to: {d} is out of range"))?;
                let (ms, _) = instant(
                    "date_to",
                    next.and_time(chrono::NaiveTime::MIN),
                    Pass::First,
                )?;
                Some(ms)
            }
            (None, _) => None,
        };
        // Refused by the walls the person picked (a To day alone ends at its 23:59), so a fold
        // that would let the instants pass cannot hide a From after the To; the instants follow
        // the walls, so they never cross otherwise.
        let from_wall = df.map(|d| d.and_time(tf.unwrap_or_default()));
        let to_wall = dt.map(|d| d.and_time(tt.unwrap_or(LAST_MINUTE)));
        let walls_cross = from_wall.zip(to_wall).is_some_and(|(f, t)| f > t);
        let instants_cross = from_ms.zip(to_ms).is_some_and(|(f, t)| f > t);
        if walls_cross || instants_cross {
            let at = |d: Option<chrono::NaiveDate>, t: Option<chrono::NaiveTime>| {
                let d = d
                    .map(|d| d.format("%Y-%m-%d").to_string())
                    .unwrap_or_default();
                match t {
                    Some(t) => format!("{d} {}", t.format("%H:%M")),
                    None => d,
                }
            };
            return Err(format!(
                "date_from: {} is after date_to {}; pick a From on or before the To",
                at(df, tf),
                at(dt, tt)
            ));
        }
        Ok(Self {
            from_ms,
            to_ms,
            zone,
        })
    }

    /// Whether a frame of time `ms` (unix milliseconds, None = its timestamp does not parse) is in
    /// the range: every frame without an end, else `from <= ms < to`.
    pub fn keeps_ms(&self, ms: Option<i64>) -> bool {
        if self.is_any() {
            return true;
        }
        ms.is_some_and(|ms| {
            self.from_ms.is_none_or(|f| ms >= f) && self.to_ms.is_none_or(|t| ms < t)
        })
    }

    /// Whether the day folder named `date` (`YYYY-MM-DD`) may hold a frame in the range: true
    /// without an end, for a name that is not a date, and when the instants a folder of that day
    /// covers in any zone (UTC-12 to UTC+14: from 14 h before that UTC day to 12 h after it)
    /// meet the range. A cheap skip ahead of the exact check of each frame's time
    /// ([`Self::keeps`]), which still decides: it never drops a frame a collector filed by its
    /// day in its own zone. [`super::build`] uses it; the Next walk ([`super::build_every_folder`]) does not.
    pub fn may_hold_folder(&self, date: &str) -> bool {
        if self.is_any() {
            return true;
        }
        let Some(day) = layout::date_ok(date)
            .then(|| chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok())
            .flatten()
        else {
            return true;
        };
        let start = day
            .and_time(chrono::NaiveTime::MIN)
            .and_utc()
            .timestamp_millis();
        let (lo, hi) = (start - EAST_MOST_MS, start + DAY_MS + WEST_MOST_MS);
        self.from_ms.is_none_or(|f| f < hi) && self.to_ms.is_none_or(|t| lo < t)
    }

    /// [`Self::keeps_ms`] of a sidecar `timestamp` (parsed only when an end is set).
    pub fn keeps(&self, timestamp: &str) -> bool {
        self.is_any() || self.keeps_ms(recommend::event_ms(timestamp))
    }

    /// No end set: every frame.
    pub fn is_any(&self) -> bool {
        self.from_ms.is_none() && self.to_ms.is_none()
    }

    /// The first instant in, unix milliseconds.
    pub fn from_ms(&self) -> Option<i64> {
        self.from_ms
    }

    /// The first instant past the range, unix milliseconds.
    pub fn to_ms(&self) -> Option<i64> {
        self.to_ms
    }

    /// The zone the bounds were read in, and [`DaySpan`] reads days in.
    pub fn zone(&self) -> crate::clock::Zone {
        self.zone
    }
}

/// The earliest and latest frame day of a queue, for the page's date inputs: `{"first":
/// "YYYY-MM-DD", "last": "YYYY-MM-DD"}`, the days in the filter's zone ([`TimeRange::zone`]) of
/// the earliest and latest sidecar time ([`recommend::event_ms`]) among the readable frames the
/// source, bucket, scene and camera filters keep, before the class, time, status and auto filters
/// (where the class list is gathered). A frame whose time does not parse plays no part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DaySpan {
    pub first: String,
    pub last: String,
}

/// The earliest and latest time seen (unix milliseconds), on the way to a [`DaySpan`].
pub(in crate::collect::labels) type MsSpan = Option<(i64, i64)>;

impl DaySpan {
    /// `span` widened to `ms` (None: nothing).
    pub(in crate::collect::labels) fn widen(span: &mut MsSpan, ms: Option<i64>) {
        let Some(ms) = ms else { return };
        *span = Some(match *span {
            None => (ms, ms),
            Some((lo, hi)) => (lo.min(ms), hi.max(ms)),
        });
    }

    /// `a` and `b` together.
    pub(in crate::collect::labels) fn merge(a: MsSpan, b: MsSpan) -> MsSpan {
        match (a, b) {
            (Some((a0, a1)), Some((b0, b1))) => Some((a0.min(b0), a1.max(b1))),
            (a, None) => a,
            (None, b) => b,
        }
    }

    /// The days of `span` in `zone`.
    pub(in crate::collect::labels) fn of(span: MsSpan, zone: crate::clock::Zone) -> Option<Self> {
        let (lo, hi) = span?;
        let day = |ms: i64| {
            chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms).map(|t| zone.display_date(t))
        };
        Some(Self {
            first: day(lo)?,
            last: day(hi)?,
        })
    }
}
