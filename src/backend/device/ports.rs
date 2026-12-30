//! A model's inputs and outputs before it is compiled: reading the model file ([`read_model`]),
//! its ports ([`introspect`]), which input takes the image and which an extra value
//! ([`find_image_input`], [`extra_input_index`]), the size check ([`image_input_size`]) and static
//! shapes for dynamic inputs ([`make_static`]).

use super::DEFAULT_TARGET_SIZES_SHAPE;
use crate::model::{PortElem, PortSpec};
use anyhow::{Context, Result};
use openvino::{ElementType, Model, Node, PartialShape};

fn port_elem(e: ElementType) -> PortElem {
    match e {
        ElementType::F32 => PortElem::F32,
        ElementType::F16 => PortElem::F16,
        ElementType::I64 => PortElem::I64,
        ElementType::I32 => PortElem::I32,
        ElementType::U8 => PortElem::U8,
        _ => PortElem::Other,
    }
}

/// Dimensions of a partial shape with -1 for dynamic dims; empty for a dynamic rank.
fn partial_dims(ps: &PartialShape) -> Vec<i64> {
    let rank = ps.get_rank();
    if rank.get_min() != rank.get_max() || rank.get_max() < 0 {
        return Vec::new();
    }
    ps.get_dimensions()
        .iter()
        .map(|d| if d.is_dynamic() { -1 } else { d.get_min() })
        .collect()
}

/// A model port (`ov_output_const_port_t`) that is freed when dropped.
///
/// `openvino::Node` (0.11) has no `Drop`: the port it wraps is never freed. A port holds a
/// reference to its node, and an output (`Result`) node holds its producers, so every leaked
/// port kept the whole graph of the read `Model` alive, weights included: about 39 MB per
/// reload of a 29 MB ONNX model, for as long as the process ran.
struct Port(Node);

impl Port {
    fn raw(&self) -> *mut openvino_sys::ov_output_const_port_t {
        // `openvino::Node` (0.11) is a struct whose only field is this pointer; its accessor
        // (`as_ptr`) is `pub(crate)`. Cargo.toml pins `openvino` exactly (`=0.11.0`), so the
        // layout cannot change under a `cargo update`; the asserts catch a deliberate bump (BE-11).
        const _: () = assert!(
            std::mem::size_of::<Node>()
                == std::mem::size_of::<*mut openvino_sys::ov_output_const_port_t>()
                && std::mem::align_of::<Node>()
                    == std::mem::align_of::<*mut openvino_sys::ov_output_const_port_t>()
        );
        // SAFETY: same size and alignment (asserted above) and the single field is the pointer; reading it
        // does not transfer ownership (`Port` frees it once, on drop).
        unsafe { std::mem::transmute_copy(&self.0) }
    }

    /// The port's tensor name (`Node::get_name` leaks the C string; this frees it).
    fn name(&self) -> Option<String> {
        let mut c_name: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `self.raw()` is a live port; on success OpenVINO writes a NUL-terminated
        // string allocated for the caller, freed with `ov_free` after copying it.
        unsafe {
            let status = openvino_sys::ov_port_get_any_name(self.raw(), &mut c_name);
            if c_name.is_null() {
                return None;
            }
            let name = (status == openvino_sys::ov_status_e::OK).then(|| {
                std::ffi::CStr::from_ptr(c_name)
                    .to_string_lossy()
                    .into_owned()
            });
            openvino_sys::ov_free(c_name);
            name
        }
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        let ptr = self.raw();
        if !ptr.is_null() {
            // SAFETY: the port was returned by `ov_model_const_*_by_index` and is freed only
            // here (`Node` itself never frees it).
            unsafe { openvino_sys::ov_output_const_port_free(ptr) }
        }
    }
}

fn port_spec(port: &Port, idx: usize, kind: &str) -> Result<PortSpec> {
    // Ports without tensor names get a synthesized one (IO is index-based).
    let name = port.name().unwrap_or_else(|| format!("{kind}{idx}"));
    let ps = port
        .0
        .get_partial_shape()
        .with_context(|| format!("reading shape of {kind} port {idx} ({name})"))?;
    let elem = port
        .0
        .get_element_type()
        .with_context(|| format!("reading element type of {kind} port {idx} ({name})"))?;
    Ok(PortSpec {
        name,
        shape: partial_dims(&ps),
        elem: port_elem(elem),
    })
}

pub(super) fn introspect(model: &Model) -> Result<(Vec<PortSpec>, Vec<PortSpec>)> {
    let n_in = model.get_inputs_len().context("counting model inputs")?;
    let n_out = model.get_outputs_len().context("counting model outputs")?;
    let mut inputs = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let port = Port(
            model
                .get_input_by_index(i)
                .with_context(|| format!("getting input port {i}"))?,
        );
        inputs.push(port_spec(&port, i, "input")?);
    }
    let mut outputs = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let port = Port(
            model
                .get_output_by_index(i)
                .with_context(|| format!("getting output port {i}"))?,
        );
        outputs.push(port_spec(&port, i, "output")?);
    }
    Ok((inputs, outputs))
}

/// Index of the image input: named `images`/`input`, else the first 4-D input.
pub(crate) fn find_image_input(inputs: &[PortSpec]) -> Option<usize> {
    inputs
        .iter()
        .position(|p| p.name == "images")
        .or_else(|| inputs.iter().position(|p| p.name == "input"))
        .or_else(|| inputs.iter().position(|p| p.shape.len() == 4))
}

/// The `(w, h)` of the image input `port` (`[N, C, H, W]`, every dim static and positive),
/// checked against [`crate::model::preprocess::check_input_size`]. Both backends call it at
/// load, so every [`ModelInfo::input_size`] is one the preprocessor accepts and a model whose
/// file asks for a huge input fails to load with this error before a warm-up frame, a pooled
/// tensor or an inference buffer is allocated for it (QA-026, PL-04).
///
/// [`ModelInfo::input_size`]: super::super::ModelInfo::input_size
pub(crate) fn image_input_size(path: &std::path::Path, port: &PortSpec) -> Result<(u32, u32)> {
    let [_, _, h, w] = port.shape.as_slice() else {
        anyhow::bail!(
            "model {}: image input '{}' has shape {:?}, not 4-D NCHW; export the model with \
             an [N, 3, H, W] image input",
            path.display(),
            port.name,
            port.shape
        );
    };
    if port.shape.iter().any(|&d| d <= 0) {
        anyhow::bail!(
            "model {}: image input '{}' has non-static shape {:?} (a dynamic or zero \
             dimension that could not be pinned); export the model with a static input size \
             such as [1, 3, 640, 640]",
            path.display(),
            port.name,
            port.shape
        );
    }
    let (Ok(w), Ok(h)) = (u32::try_from(*w), u32::try_from(*h)) else {
        anyhow::bail!(
            "model {}: image input '{}' size {w}x{h} is out of range; export the model at a \
             smaller input size such as 640x640",
            path.display(),
            port.name
        );
    };
    crate::model::preprocess::check_input_size(w, h).map_err(|e| {
        anyhow::anyhow!(
            "model {}: image input '{}': {e}; the model cannot be served: export it at a \
             smaller input size such as 640x640",
            path.display(),
            port.name
        )
    })?;
    Ok((w, h))
}

pub(super) fn read_model(core: &mut openvino::Core, path: &std::path::Path) -> Result<Model> {
    let p = path
        .to_str()
        .with_context(|| format!("model path {} is not valid UTF-8", path.display()))?;
    match core.read_model_from_file(p, "") {
        Ok(m) => Ok(m),
        Err(e) => {
            let is_xml = path
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("xml"));
            let bin = path.with_extension("bin");
            if is_xml && bin.is_file() {
                tracing::warn!(
                    "reading {} with implicit weights failed ({e}); retrying with {}",
                    path.display(),
                    bin.display()
                );
                let b = bin.to_str().with_context(|| {
                    format!("weights path {} is not valid UTF-8", bin.display())
                })?;
                core.read_model_from_file(p, b)
                    .with_context(|| format!("reading model {} (weights {b})", path.display()))
            } else {
                Err(anyhow::Error::new(e).context(format!("reading model {}", path.display())))
            }
        }
    }
}

/// Index of the extra (non-image) input `name`. IR converted from ONNX can keep the ONNX name
/// only as a tensor alias (e.g. RT-DETR's `orig_target_sizes` shows up as
/// `/postprocessor/Expand_output_0`), so fall back to the sole other input when it is 2-D.
pub(crate) fn extra_input_index(
    inputs: &[PortSpec],
    image_idx: usize,
    name: &str,
) -> Option<usize> {
    if let Some(i) = inputs.iter().position(|p| p.name == name) {
        return Some(i);
    }
    let mut others = inputs.iter().enumerate().filter(|&(i, _)| i != image_idx);
    match (others.next(), others.next()) {
        (Some((i, p)), None) if p.shape.is_empty() || p.shape.len() == 2 => Some(i),
        _ => None,
    }
}

/// Reshape dynamic image / `orig_target_sizes` inputs to static shapes. Returns true if reshaped.
pub(super) fn make_static(
    model: &mut Model,
    inputs: &[PortSpec],
    image_idx: usize,
    image_default: &[i64; 4],
    path: &std::path::Path,
) -> Result<bool> {
    let mut targets: Vec<(usize, Vec<i64>)> = Vec::new();
    let img = inputs
        .get(image_idx)
        .with_context(|| format!("model {}: image input index out of range", path.display()))?;
    if img.shape.len() != 4 && !img.shape.is_empty() {
        anyhow::bail!(
            "model {}: image input '{}' has rank {} (expected 4-D NCHW, shape {:?})",
            path.display(),
            img.name,
            img.shape.len(),
            img.shape
        );
    }
    if img.shape.is_empty() || img.shape.iter().any(|&d| d < 0) {
        let dims: Vec<i64> = image_default
            .iter()
            .enumerate()
            .map(|(i, &default)| match img.shape.get(i) {
                Some(&d) if d >= 0 => d,
                _ => default,
            })
            .collect();
        targets.push((image_idx, dims));
    }
    if let Some(i) = extra_input_index(inputs, image_idx, "orig_target_sizes")
        && let Some(p) = inputs.get(i)
        && (p.shape.is_empty() || p.shape.iter().any(|&d| d < 0))
    {
        targets.push((i, DEFAULT_TARGET_SIZES_SHAPE.to_vec()));
    }
    if targets.is_empty() {
        return Ok(false);
    }
    let shapes: Vec<(usize, PartialShape)> = targets
        .iter()
        .map(|(i, d)| {
            PartialShape::new_static(d.len() as i64, d)
                .map(|ps| (*i, ps))
                .with_context(|| format!("creating static shape {d:?}"))
        })
        .collect::<Result<_>>()?;
    let refs: Vec<(usize, &PartialShape)> = shapes.iter().map(|(i, s)| (*i, s)).collect();
    let named = || {
        targets
            .iter()
            .map(|(i, d)| (inputs.get(*i).map_or("?", |p| p.name.as_str()), d))
            .collect::<Vec<_>>()
    };
    model.reshape_by_port_indexes(&refs).with_context(|| {
        format!(
            "model {}: reshaping dynamic inputs to {:?}",
            path.display(),
            named()
        )
    })?;
    tracing::info!(
        "model {}: reshaped dynamic inputs {:?}",
        path.display(),
        named()
    );
    Ok(true)
}
