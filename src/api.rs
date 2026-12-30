//! Wire structs for the CodeProject.AI / DeepStack compatible API that Blue Iris speaks.
//! Shapes copied from blue-onyx (MIT). Field names are part of the contract: keep them.

use anyhow::{Context, anyhow};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt::Debug;

/// A detection request as received over HTTP (multipart `image` + optional `min_confidence`).
#[derive(Default, Clone)]
pub struct VisionDetectionRequest {
    /// 0.0 disables the override and the model's configured threshold applies.
    pub min_confidence: f32,
    pub image_data: Bytes,
    pub image_name: String,
    /// Never hand this image to the dataset collector: a Test page upload is no camera's frame.
    pub no_collect: bool,
    /// The address the upload came from (the server sets it; None in-process). Only part of the
    /// static-box memory's key and the collector's rate-limit key, and a sidecar field: never the
    /// dataset folder, `camera_key` or anything in the answer.
    pub peer: Option<std::net::IpAddr>,
}

/// Prints the image size, not its bytes.
impl Debug for VisionDetectionRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionDetectionRequest")
            .field("min_confidence", &self.min_confidence)
            .field("image_bytes", &self.image_data.len())
            .field("image_name", &self.image_name)
            .field("no_collect", &self.no_collect)
            .field("peer", &self.peer)
            .finish()
    }
}

#[allow(non_snake_case)]
#[derive(Serialize, Deserialize, Default, Debug, Clone)]
#[serde(rename_all = "camelCase", default)]
pub struct VisionDetectionResponse {
    pub success: bool,
    pub message: String,
    pub error: Option<String>,
    pub predictions: Vec<Prediction>,
    pub count: i32,
    /// "detect" for the default model, "custom" for a named model.
    pub command: String,
    pub moduleId: String,
    /// e.g. "OpenVINO GPU (Intel(R) UHD Graphics 630)"
    pub executionProvider: String,
    pub canUseGPU: bool,
    pub inferenceMs: i32,
    pub processMs: i32,
    pub analysisRoundTripMs: i32,
    /// Why the request was not served by inference, when a worker dropped it (in-process only:
    /// never serialized, so the Blue Iris answer is unchanged). Callers inside the service, such
    /// as the verify lane, read this instead of matching `message`.
    #[serde(skip)]
    pub dropped: Option<crate::metrics::DropReason>,
    /// Set when `message` holds an internal reason (a runtime's error, why a model did not
    /// load): what an open route says instead ([`Self::for_open_route`]). In-process only like
    /// `dropped`; an answer without it, such as one about an image that cannot be read, is the
    /// same everywhere.
    #[serde(skip)]
    pub public: Option<String>,
}

impl VisionDetectionResponse {
    pub fn error(msg: impl Into<String>) -> Self {
        let msg = msg.into();
        Self {
            success: false,
            message: msg.clone(),
            error: Some(msg),
            moduleId: crate::MODULE_ID.to_string(),
            ..Default::default()
        }
    }

    /// The answer as a route without sign-in gives it: an internal reason in `message` and
    /// `error` is replaced by its `public` text; the log has the reason.
    #[must_use]
    pub fn for_open_route(mut self) -> Self {
        if let Some(text) = self.public.take() {
            self.message.clone_from(&text);
            self.error = Some(text);
        }
        self
    }
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Default)]
pub struct Prediction {
    pub x_max: usize,
    pub x_min: usize,
    pub y_max: usize,
    pub y_min: usize,
    pub confidence: f32,
    pub label: String,
}

impl Debug for Prediction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prediction")
            .field("label", &self.label)
            .field("confidence", &self.confidence)
            .field("box", &(self.x_min, self.y_min, self.x_max, self.y_max))
            .finish()
    }
}

#[allow(non_snake_case)]
#[derive(Serialize, Default, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VisionCustomListResponse {
    pub success: bool,
    pub models: Vec<String>,
    pub moduleId: String,
    pub moduleName: String,
    pub command: String,
    pub statusData: Option<String>,
    pub inferenceDevice: String,
    pub analysisRoundTripMs: i32,
    pub processedBy: String,
    pub timestampUTC: String,
}

#[allow(non_snake_case)]
#[derive(Serialize, Default, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct StatusUpdateResponse {
    pub success: bool,
    pub message: String,
    pub version: Option<VersionInfo>,
    pub current: VersionInfo,
    pub latest: VersionInfo,
    pub updateAvailable: bool,
}

#[allow(non_snake_case)]
#[derive(Serialize, Default, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct VersionInfo {
    pub major: u8,
    pub minor: u8,
    pub patch: u8,
    pub preRelease: Option<String>,
    pub securityUpdate: bool,
    pub build: u32,
    pub file: String,
    pub releaseNotes: String,
}

impl VersionInfo {
    /// `[v]major.minor.patch[-pre][+build]` (segments past the third are ignored). A semver
    /// pre-release (`-rc.1`: ASCII letters, digits, dots and hyphens) is kept in `preRelease`;
    /// build metadata (`+build5`) is dropped, as semver gives it no order (QA-068: a tag with
    /// either failed the whole update check). Equality and order look at the three numbers
    /// only, so `0.3.0-rc.1` is the same version as `0.3.0` here (GitHub's latest release is
    /// never a pre-release).
    pub fn parse(version_str: &str, release_notes: Option<String>) -> anyhow::Result<Self> {
        let full = version_str.trim().trim_start_matches('v');
        let (v, build) = full
            .split_once('+')
            .map_or((full, None), |(v, b)| (v, Some(b)));
        let (v, pre) = v.split_once('-').map_or((v, None), |(v, p)| (v, Some(p)));
        let well_formed = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        };
        if let Some(p) = pre.filter(|p| !well_formed(p)) {
            anyhow::bail!("Failed to parse the pre-release '{p}' of '{version_str}'");
        }
        if let Some(b) = build.filter(|b| !well_formed(b)) {
            anyhow::bail!("Failed to parse the build metadata '{b}' of '{version_str}'");
        }
        let parts: Vec<_> = v.split('.').collect();
        let seg = |i: usize, name: &str| -> anyhow::Result<u8> {
            parts
                .get(i)
                .ok_or_else(|| anyhow!("Missing {name} version segment"))?
                .parse()
                .with_context(|| format!("Failed to parse {name} version from '{version_str}'"))
        };
        Ok(Self {
            major: seg(0, "major")?,
            minor: seg(1, "minor")?,
            patch: seg(2, "patch")?,
            preRelease: pre.map(str::to_string),
            releaseNotes: release_notes.unwrap_or_default(),
            ..Default::default()
        })
    }
}

impl PartialEq for VersionInfo {
    fn eq(&self, other: &Self) -> bool {
        self.major == other.major && self.minor == other.minor && self.patch == other.patch
    }
}
impl Eq for VersionInfo {}
impl PartialOrd for VersionInfo {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for VersionInfo {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch))
    }
}

#[cfg(test)]
mod tests {
    use super::VersionInfo;

    #[test]
    fn version_parse_and_order() {
        let a = VersionInfo::parse("1.2.3", None).unwrap();
        let b = VersionInfo::parse("v1.2.4", None).unwrap();
        let c = VersionInfo::parse("2.0.0", None).unwrap();
        assert!(a < b && b < c);
        assert_eq!(
            a,
            VersionInfo::parse("1.2.3", Some("notes".into())).unwrap()
        );
        assert!(VersionInfo::parse("1.2", None).is_err());
    }

    /// QA-068: a pre-release or build suffix is kept or dropped, never a parse failure; a
    /// malformed one still is.
    #[test]
    fn version_with_a_pre_release_or_build_suffix_parses() {
        let rc = VersionInfo::parse("v0.3.0-rc.1", None).unwrap();
        assert_eq!(
            (rc.major, rc.minor, rc.patch, rc.preRelease.as_deref()),
            (0, 3, 0, Some("rc.1"))
        );
        let b = VersionInfo::parse("0.3.0+build5", None).unwrap();
        assert_eq!((b.patch, b.preRelease), (0, None));
        let both = VersionInfo::parse("1.2.3-beta-2+exp.sha.5114f85", None).unwrap();
        assert_eq!(
            (both.patch, both.preRelease.as_deref()),
            (3, Some("beta-2"))
        );
        assert!(VersionInfo::parse("0.2.0", None).unwrap() < rc);
        for bad in [
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc 1",
            "1.2.3-<b>",
            "1.-2.3",
            "1.2.x-rc",
        ] {
            assert!(VersionInfo::parse(bad, None).is_err(), "{bad}");
        }
    }

    /// The in-process `dropped` kind and `public` text never reach the wire: a dropped answer serializes to the
    /// same bytes as one without it, with exactly the CodeProject.AI keys, and reads back as
    /// not dropped.
    #[test]
    fn dropped_kind_is_not_serialized() {
        use super::{Prediction, VisionDetectionResponse};
        use crate::metrics::DropReason;
        let plain = VisionDetectionResponse {
            predictions: vec![Prediction {
                x_min: 1,
                y_min: 2,
                x_max: 3,
                y_max: 4,
                confidence: 0.5,
                label: "person".into(),
            }],
            count: 1,
            ..VisionDetectionResponse::error("Request dropped: waited 9 ms in queue (timeout 5 ms)")
        };
        let dropped = VisionDetectionResponse {
            dropped: Some(DropReason::Timeout),
            public: Some("for open routes".into()),
            ..plain.clone()
        };
        let a = serde_json::to_string(&plain).unwrap();
        let b = serde_json::to_string(&dropped).unwrap();
        assert_eq!(a, b);
        let v: serde_json::Value = serde_json::from_str(&b).unwrap();
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        let mut want = vec![
            "success",
            "message",
            "error",
            "predictions",
            "count",
            "command",
            "moduleId",
            "executionProvider",
            "canUseGPU",
            "inferenceMs",
            "processMs",
            "analysisRoundTripMs",
        ];
        let mut got = keys.clone();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "{b}");
        let back: VisionDetectionResponse = serde_json::from_str(&b).unwrap();
        assert_eq!(back.dropped, None);
        assert_eq!(back.public, None);
        assert_eq!(back.message, dropped.message);
        let open = dropped.for_open_route();
        assert_eq!(open.message, "for open routes");
        assert_eq!(open.error, Some(open.message.clone()));
        assert_eq!(plain.clone().for_open_route().message, plain.message);
    }
}
