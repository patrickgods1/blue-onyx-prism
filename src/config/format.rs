//! The layout version of the config file (`format`): what a load moves in a file of an older
//! format, and the refusal of a later one.

use serde::Deserialize;
use std::path::Path;

use super::Config;

/// Layout version of the config file ([`Config::format`]), written on every save. Bumped only
/// when an older build would misread a file of this build (a key that changes meaning, a value
/// it cannot parse) or a stored value has to move once; a new key keeps it, older builds ignore
/// unknown keys (and name them, [`super::unknown_keys`]). 0.2.0 wrote no `format`: a file without one
/// is format 1 ([`FORMAT_ABSENT`]).
///
/// - 2 (S2b): the default of `max_image_pixels` moved from 50 MP to 24 MP. A file of format 1
///   holding exactly the old default gets the new one at load ([`format_moves`] names it for the
///   start's log, and the start writes the file once in this format); any other value stays.
pub const CONFIG_FORMAT: u32 = 2;

/// The format of a config file that names none: what 0.2.0 and every build up to format 1 wrote.
pub const FORMAT_ABSENT: u32 = 1;

/// The first format whose `max_image_pixels` of `50000000` is the user's own choice.
const PIXELS_MOVED_IN: u32 = 2;

pub(super) fn format_absent() -> u32 {
    FORMAT_ABSENT
}

/// The values a load of `text` (a config file) moves on purpose because the file is of an older
/// format, one sentence each for the start's log; empty for a file of this format, one that
/// keeps every value, or text that is not a config. Pure: [`Config`]'s deserializer makes the
/// same moves ([`Config::upgrade_format`]).
pub fn format_moves(text: &str) -> Vec<String> {
    #[derive(Deserialize)]
    struct Head {
        format: Option<serde_json::Value>,
        max_image_pixels: Option<serde_json::Value>,
    }
    let Ok(head) = serde_json::from_str::<Head>(text) else {
        return Vec::new();
    };
    let format = match head.format {
        None => u64::from(FORMAT_ABSENT),
        Some(v) => match v.as_u64() {
            Some(f) => f,
            None => return Vec::new(),
        },
    };
    let old = crate::image::OLD_MAX_IMAGE_PIXELS_DEFAULT;
    let mut out = Vec::new();
    if format < u64::from(PIXELS_MOVED_IN)
        && head.max_image_pixels.and_then(|v| v.as_u64()) == Some(old)
    {
        out.push(format!(
            "max_image_pixels moved from {old} (the old default) to {}, the new default (the \
             largest frame any client can make the server decode); if a camera sends larger \
             frames (an 8K camera is 33177600 pixels), set max_image_pixels again in the config \
             file",
            crate::image::MAX_IMAGE_PIXELS_DEFAULT
        ));
    }
    out
}

/// Log every value of [`format_moves`] for the config file at `path` (text `text`), through
/// [`crate::logbuf::early`] (also before logging is set up). The one place a move is logged:
/// every load that may be saved back goes through it ([`Config::load`], the config store's
/// disk check), so no file's value moves without a line in the log.
pub fn log_format_moves(path: &Path, text: &str) {
    for m in format_moves(text) {
        crate::logbuf::early(
            tracing::Level::WARN,
            format!("config {}: {m}", path.display()),
        );
    }
}

/// The `format` of the config text, when it is a JSON object with a whole-number `format`.
fn file_format(text: &str) -> Option<u64> {
    #[derive(Deserialize)]
    struct Head {
        format: Option<serde_json::Value>,
    }
    serde_json::from_str::<Head>(text).ok()?.format?.as_u64()
}

/// The format of the config text when a later version wrote it (above [`CONFIG_FORMAT`]); None
/// for this format, an older one, or text that is not a config.
pub fn later_format(text: &str) -> Option<u64> {
    file_format(text).filter(|&f| f > u64::from(CONFIG_FORMAT))
}

/// Why a config of format `found` (a later one than [`CONFIG_FORMAT`]) is refused, and what to do.
pub fn newer_format_error(found: u64) -> anyhow::Error {
    anyhow::anyhow!(
        "format: the file was written by a later version of Blue Onyx Prism (config format \
         {found}; this version reads format {CONFIG_FORMAT} and older), so its settings may mean \
         something this version does not know; it is left as it is. Install that later version \
         again, or start this one with --config <another file> (a backup of the file from before \
         the upgrade works)"
    )
}

impl Config {
    /// The moves of a parsed file of an older format (see [`CONFIG_FORMAT`] and
    /// [`format_moves`], which names them), then the current format. A later format is left as
    /// it is, for [`Config::validate`] to refuse.
    pub(super) fn upgrade_format(&mut self) {
        if self.format >= CONFIG_FORMAT {
            return;
        }
        if self.format < PIXELS_MOVED_IN
            && self.max_image_pixels == crate::image::OLD_MAX_IMAGE_PIXELS_DEFAULT
        {
            self.max_image_pixels = crate::image::MAX_IMAGE_PIXELS_DEFAULT;
        }
        self.format = CONFIG_FORMAT;
    }
}
