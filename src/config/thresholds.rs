//! Confidence thresholds: rounding and how they are written ([`thr`]), the profiles per device, and
//! which threshold a model uses on a device ([`ModelConfig::threshold_on`]).

use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;

use super::ModelConfig;

/// A confidence threshold rounded to 2 decimals (the precision the UI, the benchmark's
/// "rounded down to 0.01" picks and the config file use), as the nearest `f32`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "narrowing the f64 form of an f32 back to f32 is the point (nearest f32)"
)]
pub fn round_threshold(t: f32) -> f32 {
    round_threshold_f64(t) as f32
}

/// [`round_threshold`] as the `f64` to put in JSON: `0.35`, not `0.3499999940395355` (what an
/// `f32` widened to `f64` prints).
pub fn round_threshold_f64(t: f32) -> f64 {
    if !t.is_finite() {
        return t as f64;
    }
    (t as f64 * 100.0).round() / 100.0
}

/// An `f32` as the `f64` with the same shortest decimal form (`0.45f32` -> `0.45`), so values
/// that pass through `serde_json::Value` (which stores `f64`) print as typed.
pub fn clean_f32(x: f32) -> f64 {
    if !x.is_finite() {
        return x as f64;
    }
    format!("{x}").parse::<f64>().unwrap_or(x as f64)
}

/// Serializers for threshold fields (see [`round_threshold_f64`] and [`clean_f32`]).
pub mod thr {
    use serde::Serializer;
    pub fn ser<S: Serializer>(t: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::round_threshold_f64(*t))
    }
    pub fn ser_opt<S: Serializer>(t: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        match t {
            Some(t) => s.serialize_some(&super::round_threshold_f64(*t)),
            None => s.serialize_none(),
        }
    }
    pub fn ser_clean<S: Serializer>(t: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::clean_f32(*t))
    }
    pub fn ser_opt_clean<S: Serializer>(t: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        match t {
            Some(t) => s.serialize_some(&super::clean_f32(*t)),
            None => s.serialize_none(),
        }
    }
    pub fn ser_opt_pair_clean<S: Serializer>(
        t: &Option<[f32; 2]>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match t {
            Some([a, b]) => s.serialize_some(&[super::clean_f32(*a), super::clean_f32(*b)]),
            None => s.serialize_none(),
        }
    }
    fn clean_map(m: &super::BTreeMap<String, f32>) -> super::BTreeMap<&str, f64> {
        m.iter()
            .map(|(k, v)| (k.as_str(), super::clean_f32(*v)))
            .collect()
    }
    pub fn ser_map_clean<S: Serializer>(
        m: &super::BTreeMap<String, f32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&clean_map(m), s)
    }
    /// A map of thresholds with each value rounded like [`ser`] (`device_thresholds`).
    pub fn ser_map<S: Serializer>(
        m: &super::BTreeMap<String, f32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let rounded: super::BTreeMap<&str, f64> = m
            .iter()
            .map(|(k, v)| (k.as_str(), super::round_threshold_f64(*v)))
            .collect();
        serde::Serialize::serialize(&rounded, s)
    }
    pub fn ser_opt_map_clean<S: Serializer>(
        m: &Option<super::BTreeMap<String, f32>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match m {
            Some(m) => s.serialize_some(&clean_map(m)),
            None => s.serialize_none(),
        }
    }
}

/// The canonical key of a confidence profile ([`ModelConfig::device_thresholds`]) for the
/// device spec `raw`: parsed with [`crate::backend::spec::parse`] and printed in canonical form
/// (`GPU` -> `openvino:gpu`, `ORT:CoreML` -> `ort:coreml`). `auto` is an error: a profile is
/// for one device.
pub fn device_threshold_key(raw: &str) -> Result<String> {
    use crate::backend::spec::DeviceSpec;
    match crate::backend::spec::parse(raw)? {
        DeviceSpec::Auto => anyhow::bail!(
            "'{}': a confidence profile is for one device, not auto; name the device it was \
             measured on, e.g. openvino:cpu or ort:coreml",
            raw.trim()
        ),
        DeviceSpec::Device(d) => Ok(d.to_string()),
    }
}

/// The concrete device of a spec string with the index filled in (`openvino:gpu` and
/// `openvino:gpu.0` compare equal); None for `auto` and specs that do not parse.
pub(super) fn profile_device(spec: &str) -> Option<crate::backend::spec::Device> {
    crate::backend::spec::parse(spec)
        .ok()?
        .device()
        .map(|d| d.with_default_index(0))
}

/// The profile entry of `map` ([`ModelConfig::device_thresholds`]) for `device` (a spec such as
/// the loaded `DeviceInfo.spec`), with its key: the exact key first, then a key naming the same
/// device, where no index means index 0 (`openvino:gpu` == `openvino:gpu.0`, `ort:cuda` ==
/// `ort:cuda:0`) and any spelling `spec::parse` accepts (`GPU`). None when no entry matches or
/// `device` is `auto` / not a spec.
pub fn lookup_device_threshold_entry<'a>(
    map: &'a BTreeMap<String, f32>,
    device: &str,
) -> Option<(&'a str, f32)> {
    if let Some((k, t)) = map.get_key_value(device) {
        return Some((k.as_str(), *t));
    }
    map.iter()
        .find(|(k, _)| same_device(k, device))
        .map(|(k, t)| (k.as_str(), *t))
}

/// Whether two device spec strings name the same concrete device: any spelling
/// [`crate::backend::spec::parse`] accepts (`GPU` == `openvino:gpu`), no index = index 0
/// (`openvino:gpu` == `openvino:gpu.0`, `ort:cuda` == `ort:cuda:0`). False when either is
/// `auto` or does not parse.
pub fn same_device(a: &str, b: &str) -> bool {
    match (profile_device(a), profile_device(b)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// The threshold of `map`'s profile for `device` ([`lookup_device_threshold_entry`]).
pub fn lookup_device_threshold(map: &BTreeMap<String, f32>, device: &str) -> Option<f32> {
    lookup_device_threshold_entry(map, device).map(|(_, t)| t)
}

/// Where an effective confidence threshold comes from ([`ModelConfig::threshold_on`]).
/// Serializes as its [`ThresholdSource::label`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThresholdSource {
    /// The model's profile for this device (the profile's key, canonical spec).
    Device(String),
    /// The model's own `confidence_threshold`.
    Model,
    /// The global `confidence_threshold`.
    Global,
    /// The model's `night_threshold` (a night / IR frame).
    Night,
}

impl ThresholdSource {
    /// "profile for ort:coreml", "model" or "global".
    pub fn label(&self) -> String {
        match self {
            ThresholdSource::Device(d) => format!("profile for {d}"),
            ThresholdSource::Model => "model".into(),
            ThresholdSource::Global => "global".into(),
            ThresholdSource::Night => "night threshold".into(),
        }
    }
}

impl std::fmt::Display for ThresholdSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label())
    }
}

impl Serialize for ThresholdSource {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.label())
    }
}

impl ModelConfig {
    /// The confidence threshold this model uses on `device` (the spec that loaded, e.g.
    /// `DeviceInfo.spec`; None = not known yet), and where it comes from: the device's profile
    /// ([`lookup_device_threshold_entry`]), else the model's `confidence_threshold`, else
    /// `global`.
    pub fn threshold_on(&self, device: Option<&str>, global: f32) -> (f32, ThresholdSource) {
        if let Some((k, t)) =
            device.and_then(|d| lookup_device_threshold_entry(&self.device_thresholds, d))
        {
            return (t, ThresholdSource::Device(k.to_string()));
        }
        match self.confidence_threshold {
            Some(t) => (t, ThresholdSource::Model),
            None => (global, ThresholdSource::Global),
        }
    }
}

/// `device_thresholds` with values rounded ([`round_threshold`]) and keys canonical
/// ([`device_threshold_key`]). Keys that do not parse (or are `auto`) are kept as they are, and
/// when two keys canonicalize to the same one every key is kept as written, so validation can
/// name them.
pub(super) fn normalized_profiles(map: &BTreeMap<String, f32>) -> BTreeMap<String, f32> {
    let canon: Vec<(String, f32)> = map
        .iter()
        .map(|(k, v)| {
            (
                device_threshold_key(k).unwrap_or_else(|_| k.clone()),
                round_threshold(*v),
            )
        })
        .collect();
    let distinct: std::collections::BTreeSet<&str> =
        canon.iter().map(|(k, _)| k.as_str()).collect();
    if distinct.len() == canon.len() {
        canon.into_iter().collect()
    } else {
        map.iter()
            .map(|(k, v)| (k.clone(), round_threshold(*v)))
            .collect()
    }
}
