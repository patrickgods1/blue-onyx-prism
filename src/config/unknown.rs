//! Names in the config file that are no setting ([`unknown_keys`]): a typo, or a setting of a later
//! version. Such a file is used, but the name does nothing and the next write of the file leaves it
//! out, so the log ([`log_unknown_keys`]) and every page ([`UnknownKeys::line`]) say it.
//!
//! Only names, never a value: a password can stand under a misspelled name. A name is text from
//! somewhere else: it is cut, escaped and put in quotes before anything shows it.

use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

use super::{BenchmarkConfig, BurstConfig, Config, ModelConfig, PreviousDefault};
use crate::collect::config::{Buckets, CollectConfig, bucket_keys};
use crate::collect::labels::SizeFloor;
use crate::model::filters::OverlapRule;
use crate::static_memory::StaticSuppression;
use crate::sync::LockExt as _;
use crate::training::TrainingConfig;
use crate::training::dataset::Balance;
use crate::verify::VerifyConfig;

/// Names said at most; the others are counted.
const SHOWN: usize = 10;
/// Characters said of one name at most.
const NAME_MAX: usize = 64;

/// A struct of the config file.
struct Section {
    /// Its settings.
    keys: fn() -> &'static [&'static str],
    /// Those of them that hold a section, or a list of them. What is in neither list and holds an
    /// object has names of the user's own (`label_thresholds`), which are not looked at.
    inner: &'static [(&'static str, &'static Section)],
}

static CONFIG: Section = Section {
    keys: || serde_fields(Config::deserialize),
    inner: &[
        ("models", &MODEL),
        ("benchmark", &BENCHMARK),
        ("collect", &COLLECT),
        ("training", &TRAINING),
        ("verify", &VERIFY),
        ("static_suppression", &STATIC_SUPPRESSION),
        ("suppress_overlaps", &OVERLAP_RULE),
        ("previous_default", &PREVIOUS_DEFAULT),
    ],
};
static MODEL: Section = Section {
    keys: || serde_fields(ModelConfig::deserialize),
    inner: &[
        ("verify", &VERIFY),
        ("static_suppression", &STATIC_SUPPRESSION),
        ("suppress_overlaps", &OVERLAP_RULE),
    ],
};
static PREVIOUS_DEFAULT: Section = Section {
    keys: || serde_fields(PreviousDefault::deserialize),
    inner: &[("settings", &MODEL)],
};
static VERIFY: Section = Section {
    keys: || serde_fields(VerifyConfig::deserialize),
    inner: &[],
};
static STATIC_SUPPRESSION: Section = Section {
    keys: || serde_fields(StaticSuppression::deserialize),
    inner: &[],
};
static OVERLAP_RULE: Section = Section {
    keys: || serde_fields(OverlapRule::deserialize),
    inner: &[],
};
static BENCHMARK: Section = Section {
    keys: || serde_fields(BenchmarkConfig::deserialize),
    inner: &[
        ("datasets", &DATASET),
        ("weights", &WEIGHTS),
        ("goal", &GOAL),
        ("burst", &BURST),
    ],
};
/// [`super::DatasetRef::Dir`]: an untagged enum, for which serde has no list.
static DATASET: Section = Section {
    keys: || &["dir", "gt", "name"],
    inner: &[],
};
static WEIGHTS: Section = Section {
    keys: || serde_fields(crate::benchmark::grade::Weights::deserialize),
    inner: &[],
};
static GOAL: Section = Section {
    keys: || serde_fields(crate::benchmark::eval::Goal::deserialize),
    inner: &[],
};
static BURST: Section = Section {
    keys: || serde_fields(BurstConfig::deserialize),
    inner: &[],
};
static COLLECT: Section = Section {
    keys: || serde_fields(CollectConfig::deserialize),
    inner: &[("buckets", &BUCKETS), ("size_floor", &SIZE_FLOOR)],
};
static BUCKETS: Section = Section {
    keys: || serde_fields(Buckets::deserialize),
    inner: &[
        ("positive", &BUCKET),
        ("empty", &BUCKET),
        ("suppressed", &BUCKET),
        ("verify_rejected", &BUCKET),
        ("verify_kept", &BUCKET),
        ("near_threshold", &BUCKET),
        ("disagreement", &BUCKET),
    ],
};
static BUCKET: Section = Section {
    keys: bucket_keys,
    inner: &[],
};
static SIZE_FLOOR: Section = Section {
    keys: || serde_fields(SizeFloor::deserialize),
    inner: &[],
};
static TRAINING: Section = Section {
    keys: || serde_fields(TrainingConfig::deserialize),
    inner: &[("balance", &BALANCE)],
};
static BALANCE: Section = Section {
    keys: || serde_fields(Balance::deserialize),
    inner: &[],
};

/// Names of a config that are no settings, ready to show; at least one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnknownKeys {
    /// The first [`SHOWN`]: where it is, cut, escaped and in quotes, and the setting most like it.
    names: Vec<(String, Option<&'static str>)>,
    /// How many more there are.
    more: usize,
}

/// The names in `text` (a config file) that are no settings of this version. None: every name is
/// one, or `text` is not JSON, which is for the parse of the config to say. A name that starts with
/// `_`, `/`, `#` or `$` is a note (`_comment`, `//`, `$schema`).
pub fn unknown_keys(text: &str) -> Option<UnknownKeys> {
    unknown_in(text, &CONFIG, "")
}

/// [`unknown_keys`] of a `models` list alone, as the models JSON editor posts it.
pub fn unknown_model_keys(models: &str) -> Option<UnknownKeys> {
    unknown_in(models, &MODEL, "models")
}

fn unknown_in(text: &str, section: &Section, at: &str) -> Option<UnknownKeys> {
    let mut found = UnknownKeys::default();
    walk(&serde_json::from_str(text).ok()?, section, at, &mut found);
    (!found.names.is_empty()).then_some(found)
}

/// Look through `v`, the `section` (or a list of them) at `at`. A place in a list is its number, from
/// 0 as in the other messages about the file: an entry's name would be a value.
fn walk(v: &Value, section: &Section, at: &str, found: &mut UnknownKeys) {
    match v {
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                walk(item, section, &format!("{at}[{i}]"), found);
            }
        }
        Value::Object(settings) => {
            let keys = (section.keys)();
            let dot = if at.is_empty() { "" } else { "." };
            for (key, value) in settings {
                if keys.contains(&key.as_str()) {
                    let inner = section.inner.iter().find(|(k, _)| *k == key.as_str());
                    if let Some((_, inner)) = inner {
                        walk(value, inner, &format!("{at}{dot}{key}"), found);
                    }
                } else if !key.starts_with(['_', '/', '#', '$']) {
                    found.add(&format!("{at}{dot}"), key, keys);
                }
            }
        }
        _ => {}
    }
}

impl UnknownKeys {
    /// `key`, found after `at` (names of settings and places in lists only), where `known` are the
    /// settings.
    fn add(&mut self, at: &str, key: &str, known: &'static [&'static str]) {
        if self.names.len() == SHOWN {
            self.more += 1;
            return;
        }
        let mut name: String = key.escape_debug().take(NAME_MAX).collect();
        if key.escape_debug().nth(NAME_MAX).is_some() {
            name.push_str("...");
        }
        self.names
            .push((format!("\"{at}{name}\""), nearest(key, known)));
    }

    fn one(&self) -> bool {
        self.names.len() + self.more == 1
    }

    /// `"a", "b" and 3 more`; `meant`: with the setting each may have been meant for.
    fn list(&self, meant: bool) -> String {
        let mut all: Vec<String> = Vec::new();
        for (name, near) in &self.names {
            all.push(match near {
                Some(near) if meant => format!("{name} (did you mean \"{near}\"?)"),
                _ => name.clone(),
            });
        }
        if self.more > 0 {
            all.push(format!("{} more", self.more));
        }
        match all.split_last() {
            Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
            _ => all.concat(),
        }
    }

    /// The pages' banner in one line.
    pub fn line(&self) -> String {
        let names = self.list(false);
        if self.one() {
            format!(
                "The config file has a setting that this version does not know: {names}. It is \
                 ignored."
            )
        } else {
            format!(
                "The config file has {} settings that this version does not know: {names}. They \
                 are ignored.",
                self.names.len() + self.more
            )
        }
    }

    /// What the banner shows behind "More", a paragraph each, for the file at `path`.
    pub fn details(&self, path: &Path) -> Vec<String> {
        let (what, them) = if self.one() {
            ("The name is misspelled, or the setting belongs", "it")
        } else {
            ("The names are misspelled, or the settings belong", "them")
        };
        vec![
            format!("{what} to a later version: {}.", self.list(true)),
            format!("File: {}", path.display()),
            format!(
                "Correct the file and save it: it is read again within {} s.",
                crate::config_store::DISK_POLL.as_secs()
            ),
            format!(
                "The next save that changes a setting, on a page or by a command, removes {them} \
                 from the file."
            ),
        ]
    }

    /// The end of the answer to a save that had these names in what was posted.
    pub fn left_out(&self) -> String {
        let is = if self.one() {
            "is not a setting this version knows and was"
        } else {
            "are not settings this version knows and were"
        };
        format!("{} {is} left out.", self.list(true))
    }

    /// Said when the file is read. A command that saves right after that has removed the names by the
    /// time anyone reads the line, so it holds for that case too.
    fn log_line(&self, path: &Path) -> String {
        let (is, them, gone) = if self.one() {
            ("is not a setting this version knows and is", "it", "it is")
        } else {
            (
                "are not settings this version knows and are",
                "them",
                "they are",
            )
        };
        format!(
            "config {}: {} {is} ignored: a typo (docs/reference/config.md lists every setting), or a \
             setting of a later version. Correct the file. Every save that changes a setting, by a \
             command too, removes {them} from it: if {gone} gone already, add the right name with \
             its value",
            path.display(),
            self.list(true)
        )
    }
}

/// Log the names `found` in the config file at `path`, through [`crate::logbuf::early`] (also before
/// logging is set up). Called wherever the file is read to be used, as
/// [`log_format_moves`](super::log_format_moves) is: said once, and again only after a read found
/// other names or none.
pub fn log_unknown_keys(path: &Path, found: Option<&UnknownKeys>) {
    static SAID: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let line = found.map(|f| f.log_line(path));
    let mut said = SAID.lock_recover();
    if let Some(line) = line.as_ref().filter(|_| line != *said) {
        crate::logbuf::early(tracing::Level::WARN, line.clone());
    }
    *said = line;
}

/// The name of `known` that `key` was most likely meant to be: at most two letters away, and no more
/// than half of a short one. Case does not count.
fn nearest(key: &str, known: &'static [&'static str]) -> Option<&'static str> {
    let letters = key.chars().take(NAME_MAX);
    let key: Vec<char> = letters.map(|c| c.to_ascii_lowercase()).collect();
    known
        .iter()
        .map(|k| (distance(&key, k), *k))
        .filter(|(d, _)| *d <= 2 && 2 * d <= key.len())
        .min_by_key(|(d, _)| *d)
        .map(|(_, k)| k)
}

/// Letters to change, add or take away to make `b` of `a` (Levenshtein).
fn distance(a: &[char], b: &str) -> usize {
    let mut row: Vec<usize> = (0..=a.len()).collect();
    for (i, cb) in b.chars().enumerate() {
        let mut left = i + 1;
        let mut next = vec![left];
        for (ca, (diagonal, up)) in a.iter().zip(row.iter().zip(row.iter().skip(1))) {
            left = (diagonal + usize::from(*ca != cb))
                .min(up + 1)
                .min(left + 1);
            next.push(left);
        }
        row = next;
    }
    row.last().copied().unwrap_or_default()
}

/// The key names a derived `Deserialize` of the struct `T` reads (serde's own field list, renames and
/// aliases applied), including the ones the serializer leaves out while they are unset or default
/// (`skip_serializing_if`, `skip_serializing`). Empty when `deserialize` does not ask for a struct
/// (`flatten`, an enum).
pub(crate) fn serde_fields<T, F>(deserialize: F) -> &'static [&'static str]
where
    F: FnOnce(field_list::FieldsOf) -> Result<T, field_list::Fields>,
{
    match deserialize(field_list::FieldsOf) {
        Err(field_list::Fields(fields)) => fields,
        Ok(_) => &[],
    }
}

/// The deserializer behind [`serde_fields`]: it answers a struct request with its field list
/// (as the error) and anything else with an empty one.
pub(crate) mod field_list {
    /// The fields a `deserialize_struct` asked for (empty for any other request).
    #[derive(Debug)]
    pub struct Fields(pub &'static [&'static str]);

    impl std::fmt::Display for Fields {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "fields {:?}", self.0)
        }
    }

    impl std::error::Error for Fields {}

    impl serde::de::Error for Fields {
        fn custom<T: std::fmt::Display>(_msg: T) -> Self {
            Fields(&[])
        }
    }

    #[derive(Debug)]
    pub struct FieldsOf;

    impl<'de> serde::Deserializer<'de> for FieldsOf {
        type Error = Fields;

        fn deserialize_any<V: serde::de::Visitor<'de>>(self, _v: V) -> Result<V::Value, Fields> {
            Err(Fields(&[]))
        }

        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            fields: &'static [&'static str],
            _v: V,
        ) -> Result<V::Value, Fields> {
            Err(Fields(fields))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
            option unit unit_struct newtype_struct seq tuple tuple_struct map enum identifier
            ignored_any
        }
    }
}

#[cfg(test)]
mod tests;
