//! Byte caps on UTF-8 text (std only): [`cap_bytes`] cuts a string to at most N bytes on a
//! character boundary, [`cap_name`] to [`MAX_NAME_BYTES`] for a client-chosen name (an upload's
//! `image_name`, a static-memory camera key). Callers that cut by characters (an ellipsis for
//! display) keep their own helpers: their limit counts something else. [`capitalized`] starts a
//! sentence or a label with an upper-case letter. [`bytes`] is the one way a byte count is
//! written for people (SI units, the twin of `PrismFmt.bytes` in `assets/dom.js`).

/// Longest client-chosen name kept, in bytes: an upload's `image_name` (cut at the request edge)
/// and a [`crate::static_memory::camera_key`]. Both land in every dataset sidecar and in memory
/// per camera; 255 bytes is what most file systems take as one file name.
pub const MAX_NAME_BYTES: usize = 255;

/// `s` cut to at most [`MAX_NAME_BYTES`] bytes, on a character boundary.
pub fn cap_name(s: &str) -> &str {
    cap_bytes(s, MAX_NAME_BYTES)
}

/// `s` cut to at most `max` bytes, on a character boundary.
pub fn cap_bytes(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s.get(..end).unwrap_or_default()
}

/// A byte count as the pages, the CLI and the logs write it: SI units, the twin of
/// `PrismFmt.bytes` in `assets/dom.js` (parity-tested in `tests/it/js_dom.rs`). "1.8 GB" from
/// 1 GB, "408 MB" from 10 MB, "5.2 MB" from 1 MB, "83 kB" from 1 kB, else "52 B". It divides in
/// floating point and rounds as the page's `toFixed(1)` / `Math.round` do (nearest; an exact tie
/// goes up), so 9,950,000 bytes read "9.9 MB" on both.
pub fn bytes(n: u64) -> String {
    let (div, decimals, unit) = bytes_unit(n);
    steps_text(shown_steps(n, div, decimals), decimals, unit)
}

/// `n` bytes as a count of the steps [`bytes`] writes in a unit (`div`, `decimals` as
/// [`bytes_unit`] gives them): tenths with a decimal, else whole units, rounded as [`bytes`]
/// rounds (9,950,000 B is 99 tenths of a MB). Sizes that must add up as read (Collect's disk
/// line) sum these and write the sum with [`steps_text`].
pub fn shown_steps(n: u64, div: u64, decimals: u8) -> u64 {
    #[allow(clippy::cast_precision_loss)]
    let x = n as f64 / div.max(1) as f64;
    if decimals == 1 {
        // The digits `toFixed(1)` writes, without the point: its rounding by construction.
        to_fixed1(x).replace('.', "").parse().unwrap_or(0)
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "x is non-negative and at most u64::MAX"
        )]
        let units = x.round() as u64;
        units
    }
}

/// `steps` of [`shown_steps`] written in `unit`: "9.9 MB" (tenths), "408 MB".
pub fn steps_text(steps: u64, decimals: u8, unit: &str) -> String {
    if decimals == 1 {
        format!("{}.{} {unit}", steps / 10, steps % 10)
    } else {
        format!("{steps} {unit}")
    }
}

/// JavaScript's `x.toFixed(1)` for a finite, non-negative `x` below 1e21: the nearest tenth of
/// `x`'s exact value, the larger one on an exact tie. Rust's formatting picks the even one on a
/// tie, which only an `x` of k + 0.25 or k + 0.75 can be (a tenth's tie must be a quarter).
fn to_fixed1(x: f64) -> String {
    let quarters = x * 4.0;
    if quarters.fract() == 0.0 && quarters % 2.0 == 1.0 {
        // x * 10 is k.5 exactly here: up.
        let t = (x * 10.0).ceil();
        format!("{:.1}", t / 10.0)
    } else {
        format!("{x:.1}")
    }
}

/// The divisor, decimals and unit [`bytes`] writes `n` in (`1e9`, 1, "GB"; `1e6`, 0, "MB" from
/// 10 MB; `1e6`, 1, "MB"; `1e3`, 0, "kB"; 1, 0, "B").
pub fn bytes_unit(n: u64) -> (u64, u8, &'static str) {
    if n >= 1_000_000_000 {
        (1_000_000_000, 1, "GB")
    } else if n >= 10_000_000 {
        (1_000_000, 0, "MB")
    } else if n >= 1_000_000 {
        (1_000_000, 1, "MB")
    } else if n >= 1_000 {
        (1_000, 0, "kB")
    } else {
        (1, 0, "B")
    }
}

/// `s` with its first letter in upper case ("auto-label run" -> "Auto-label run"); the rest as
/// it is.
pub fn capitalized(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}

/// `n` with its noun: "1 box", "3 boxes".
pub fn count_of(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_rounds_as_the_page_does() {
        assert_eq!(bytes(52), "52 B");
        assert_eq!(bytes(83_499), "83 kB");
        assert_eq!(bytes(5_240_000), "5.2 MB");
        assert_eq!(bytes(407_500_000), "408 MB");
        // 9.95 is just below the tie as a float, as on the page.
        assert_eq!(bytes(9_950_000), "9.9 MB");
        // An exact tie goes up (`toFixed`), where Rust's formatting would pick the even one.
        assert_eq!(bytes(1_250_000_000), "1.3 GB");
        assert_eq!(bytes(1_750_000_000), "1.8 GB");
        assert_eq!(bytes(1_850_000_000), "1.9 GB");
        assert_eq!(bytes(999_960_000), "1000 MB");
        assert_eq!(bytes(0), "0 B");
        // The steps behind it, in another unit too.
        assert_eq!(shown_steps(9_950_000, 1_000_000, 1), 99);
        assert_eq!(shown_steps(1_250_000_000, 1_000_000_000, 1), 13);
        assert_eq!(shown_steps(12_000_000, 1_000_000_000, 1), 0);
        assert_eq!(shown_steps(240_500_000, 1_000_000, 0), 241);
        assert_eq!(steps_text(99, 1, "MB"), "9.9 MB");
        assert_eq!(steps_text(5, 1, "GB"), "0.5 GB");
        assert_eq!(steps_text(408, 0, "MB"), "408 MB");
    }

    #[test]
    fn capitalized_changes_only_the_first_letter() {
        assert_eq!(capitalized(""), "");
        assert_eq!(capitalized("labelling"), "Labelling");
        assert_eq!(capitalized("auto-label run"), "Auto-label run");
        assert_eq!(capitalized("Export again"), "Export again");
        assert_eq!(capitalized("éte NOW"), "Éte NOW");
        // A letter whose upper case is two letters.
        assert_eq!(capitalized("ßx"), "SSx");
    }

    /// M2: a client-chosen name cannot grow what is kept per camera and written per frame.
    #[test]
    fn names_are_capped_on_a_char_boundary() {
        assert_eq!(cap_name("short.jpg"), "short.jpg");
        let ascii = "a".repeat(1000);
        assert_eq!(cap_name(&ascii).len(), MAX_NAME_BYTES);
        // 'é' is two bytes: 255 falls inside the 128th, so the cut is at 254.
        let wide = "é".repeat(200);
        let cut = cap_name(&wide);
        assert_eq!(cut.len(), 254);
        assert!(cut.chars().all(|c| c == 'é'));
        assert_eq!(cap_bytes("日本", 4), "日");
        assert_eq!(cap_bytes("日本", 2), "");
    }

    #[test]
    fn cap_bytes_keeps_short_text_and_cuts_at_the_limit() {
        assert_eq!(cap_bytes("", 0), "");
        assert_eq!(cap_bytes("abc", 0), "");
        assert_eq!(cap_bytes("abc", 3), "abc");
        assert_eq!(cap_bytes("abcd", 3), "abc");
        // A four-byte character is kept whole or not at all.
        assert_eq!(cap_bytes("a😀", 4), "a");
        assert_eq!(cap_bytes("a😀", 5), "a😀");
    }
}
