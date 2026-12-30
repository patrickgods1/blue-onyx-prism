//! Running a compiled model: its slots, each an infer request with its input tensor, output
//! buffers and completion callback ([`OvSlot`], made by [`create_backend`]), starting an inference
//! ([`submit`]), reading its outputs ([`collect`], [`recycle`]) and cancelling ([`abort`]).

use super::super::{Completion, ModelInfo, OvBackend, OvCompiled};
use super::extra_input_index;
use super::properties::last_error;
use crate::model::{ExtraInput, NamedOutput, PortElem, PortSpec};
use anyhow::{Context, Result};
use crossbeam_channel::Sender;
use openvino::{ElementType, Shape, Tensor};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Context of one slot's completion callback: boxed in the slot, so its address is stable for
/// the lifetime of the slot's `InferRequest`.
pub(crate) struct CallbackCtx {
    slot: usize,
    /// Sequence number of the inference in flight (set by `submit` before `infer_async`).
    seq: AtomicU64,
    tx: Sender<Completion>,
}

/// `ov_callback_t` of a slot. Holds a raw pointer to the slot's own [`CallbackCtx`] only.
pub(crate) struct CallbackBox {
    _cb: Box<openvino_sys::ov_callback_t>,
}

// SAFETY: the only pointer inside is `args`, which points at the slot's boxed `CallbackCtx`
// (an `AtomicU64` and a crossbeam `Sender`, both `Send + Sync`); it moves with the slot.
unsafe impl Send for CallbackBox {}

/// Called by OpenVINO on its own thread when an asynchronous inference finished (also after a
/// failure or cancel). Never panics: it only reads the context and sends on an unbounded
/// channel.
unsafe extern "C" fn on_infer_done(args: *mut std::ffi::c_void) {
    if args.is_null() {
        return;
    }
    // SAFETY: `args` is the `CallbackCtx` boxed in the same slot as the request; the slot drops
    // its request (which waits for running inferences) before the context.
    let ctx = unsafe { &*(args as *const CallbackCtx) };
    let _ = ctx.tx.send(Completion {
        slot: ctx.slot,
        seq: ctx.seq.load(Ordering::Acquire),
        at: Instant::now(),
    });
}

/// The `ov_infer_request_t` behind an `openvino::InferRequest`.
fn raw_request(r: &openvino::InferRequest) -> *mut openvino_sys::ov_infer_request_t {
    // `openvino::InferRequest` (0.11) is a struct whose only field is this pointer and has no
    // public getter for it. Cargo.toml pins `openvino` exactly (`=0.11.0`), so the layout cannot
    // change under a `cargo update`; the asserts catch a deliberate bump (BE-11).
    const _: () = assert!(
        std::mem::size_of::<openvino::InferRequest>()
            == std::mem::size_of::<*mut openvino_sys::ov_infer_request_t>()
            && std::mem::align_of::<openvino::InferRequest>()
                == std::mem::align_of::<*mut openvino_sys::ov_infer_request_t>()
    );
    // SAFETY: same size and alignment (asserted above) and the single field is the pointer; reading it does
    // not transfer ownership (`r` still frees it).
    unsafe { std::mem::transmute_copy(r) }
}

/// Block until the request's current inference finished (`ov_infer_request_wait`). The crate
/// only exposes `wait_for`, whose C wrapper reports success when the timeout expires, so it
/// cannot tell "done" from "still running".
fn wait_done(request: &mut openvino::InferRequest) -> Result<()> {
    // SAFETY: the pointer is a live request owned by `request` (borrowed mutably for the call).
    let status = unsafe { openvino_sys::ov_infer_request_wait(raw_request(request)) };
    if status == openvino_sys::ov_status_e::OK {
        Ok(())
    } else {
        let msg = last_error();
        anyhow::bail!("{status:?}: {msg}")
    }
}

/// Register `ctx` as the completion callback of `request`.
fn set_callback(request: &mut openvino::InferRequest, ctx: &CallbackCtx) -> Result<CallbackBox> {
    let cb = Box::new(openvino_sys::ov_callback_t {
        callback_func: Some(on_infer_done),
        args: ctx as *const CallbackCtx as *mut std::ffi::c_void,
    });
    // SAFETY: the C API keeps the `ov_callback_t` pointer (boxed and kept in the slot next to
    // the request, dropped after it) and calls `on_infer_done(args)` on completion.
    let status = unsafe {
        openvino_sys::ov_infer_request_set_callback(raw_request(request), &*cb as *const _)
    };
    if status != openvino_sys::ov_status_e::OK {
        anyhow::bail!(
            "setting the completion callback: {status:?}: {}",
            last_error()
        );
    }
    Ok(CallbackBox { _cb: cb })
}

/// One `InferRequest` of a compiled model with its input tensor and output buffers.
/// Field order matters: the request is dropped before its callback.
pub(crate) struct OvSlot {
    request: openvino::InferRequest,
    input: Tensor,
    /// Extra inputs of the inference in flight, alive until it completes.
    extras: Vec<Tensor>,
    /// Output buffers, lent out by `collect` and returned by `recycle`.
    outputs: Vec<NamedOutput>,
    busy: bool,
    _callback: CallbackBox,
    ctx: Box<CallbackCtx>,
}

pub(crate) fn create_backend(compiled: OvCompiled) -> Result<OvBackend> {
    let OvCompiled {
        mut compiled,
        info: model,
        tuning,
        streams,
        optimal_requests,
    } = compiled;
    let idx = model.image_index()?;
    let spec = model.inputs.get(idx).with_context(|| {
        format!(
            "model {}: image input index out of range",
            model.path.display()
        )
    })?;
    if spec.elem != PortElem::F32 {
        anyhow::bail!(
            "model {}: image input '{}' has element type {:?}; only f32 is supported",
            model.path.display(),
            spec.name,
            spec.elem
        );
    }
    let shape = Shape::new(&spec.shape).with_context(|| {
        format!(
            "model {}: creating shape {:?} for input '{}'",
            model.path.display(),
            spec.shape,
            spec.name
        )
    })?;
    let n = tuning.effective_inflight(streams, optimal_requests);
    let (done_tx, done_rx) = crossbeam_channel::unbounded();
    let mut slots = Vec::with_capacity(n);
    for slot in 0..n {
        let input = Tensor::new(ElementType::F32, &shape).with_context(|| {
            format!(
                "model {}: allocating f32 input tensor {:?} for '{}'",
                model.path.display(),
                spec.shape,
                spec.name
            )
        })?;
        let mut request = compiled.create_infer_request().with_context(|| {
            format!(
                "model {}: creating infer request {slot} on {}",
                model.path.display(),
                model.device.actual
            )
        })?;
        let ctx = Box::new(CallbackCtx {
            slot,
            seq: AtomicU64::new(0),
            tx: done_tx.clone(),
        });
        let callback = set_callback(&mut request, &ctx).with_context(|| {
            format!(
                "model {}: infer request {slot} on {}",
                model.path.display(),
                model.device.actual
            )
        })?;
        slots.push(OvSlot {
            request,
            input,
            extras: Vec::new(),
            outputs: Vec::new(),
            busy: false,
            _callback: callback,
            ctx,
        });
    }
    tracing::debug!(
        "model {} on {}: {n} infer request(s) (PERFORMANCE_HINT={}, NUM_STREAMS={streams:?}, \
         OPTIMAL_NUMBER_OF_INFER_REQUESTS={optimal_requests:?})",
        model.path.display(),
        model.device.actual,
        tuning.hint.as_str()
    );
    Ok(OvBackend {
        info: model,
        slots,
        done_rx,
        tuning,
        streams,
        _compiled: compiled,
    })
}

fn extra_tensor(model: &ModelInfo, port: &PortSpec, extra: &ExtraInput) -> Result<Tensor> {
    let ctx = || {
        format!(
            "model {}: extra input '{}' shape {:?}",
            model.path.display(),
            extra.name,
            extra.shape
        )
    };
    if let Err(m) = extra.checked_len() {
        let n = m
            .elements
            .map_or_else(|| "too many".to_string(), |n| n.to_string());
        anyhow::bail!("{}: {} values for {n} elements", ctx(), m.values);
    }
    let dims = extra
        .shape
        .iter()
        .map(|&d| i64::try_from(d))
        .collect::<Result<Vec<i64>, _>>()
        .with_context(ctx)?;
    let shape = Shape::new(&dims).with_context(ctx)?;
    // Convert to the port's element type when it differs from the supplied data.
    let target = match port.elem {
        PortElem::I64 => ElementType::I64,
        PortElem::I32 => ElementType::I32,
        PortElem::F32 => ElementType::F32,
        other => anyhow::bail!("{}: unsupported port element type {other:?}", ctx()),
    };
    let mut t = Tensor::new(target, &shape).with_context(ctx)?;
    // `checked_len` proved the data fills the tensor, so the copies cannot panic.
    match target {
        ElementType::I64 => t
            .get_data_mut::<i64>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_i64()),
        ElementType::I32 => t
            .get_data_mut::<i32>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_i32()),
        _ => t
            .get_data_mut::<f32>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_f32()),
    }
    Ok(t)
}

/// IEEE 754 half -> single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = (u32::from(h) >> 10) & 0x1f;
    let mant = u32::from(h) & 0x3ff;
    match exp {
        0 => {
            // Zero or subnormal: mant * 2^-24.
            let v = mant as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// The number of values of a tensor of `shape`: the product of its dimensions, an error when it
/// does not fit in `usize` (a runtime reporting a garbage shape must not wrap to a small count
/// that then passes the length check).
fn shape_len(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("output shape {shape:?} has more values than fit in memory"))
}

/// Copy output `tensor` into `out`, reusing its buffer (no allocation once it has grown to the
/// output's size). f16 outputs are widened to f32.
fn read_output_into(
    model: &ModelInfo,
    tensor: &Tensor,
    spec: &PortSpec,
    out: &mut NamedOutput,
) -> Result<()> {
    let ctx = || {
        format!(
            "model {} on {}: output '{}'",
            model.path.display(),
            model.device.actual,
            spec.name
        )
    };
    out.shape.clear();
    out.shape.extend(
        tensor
            .get_shape()
            .with_context(ctx)?
            .get_dimensions()
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0)),
    );
    let elem = tensor.get_element_type().with_context(ctx)?;
    let n = shape_len(&out.shape).with_context(ctx)?;
    match elem {
        ElementType::F32 => out
            .data
            .f32_mut()
            .extend_from_slice(tensor.get_data::<f32>().with_context(ctx)?),
        ElementType::F16 => {
            let src = tensor.get_data::<u16>().with_context(ctx)?;
            out.data
                .f32_mut()
                .extend(src.iter().map(|&h| f16_to_f32(h)));
        }
        ElementType::I64 => out
            .data
            .i64_mut()
            .extend_from_slice(tensor.get_data::<i64>().with_context(ctx)?),
        ElementType::I32 => out
            .data
            .i32_mut()
            .extend_from_slice(tensor.get_data::<i32>().with_context(ctx)?),
        other => anyhow::bail!("{}: unsupported element type {other}", ctx()),
    }
    let len = out.data.len();
    if len != n {
        anyhow::bail!("{}: {len} values but shape {:?}", ctx(), out.shape);
    }
    if out.name != spec.name {
        out.name.clone_from(&spec.name);
    }
    Ok(())
}

/// Read every output of a finished `request` into `outs` (one entry per model output, buffers
/// reused).
pub(crate) fn read_outputs(
    model: &ModelInfo,
    request: &openvino::InferRequest,
    outs: &mut Vec<NamedOutput>,
) -> Result<()> {
    NamedOutput::resize_slots(outs, model.outputs.len());
    for (i, (spec, out)) in model.outputs.iter().zip(outs.iter_mut()).enumerate() {
        let t = request.get_output_tensor_by_index(i).with_context(|| {
            format!(
                "model {} on {}: getting output '{}' (#{i})",
                model.path.display(),
                model.device.actual,
                spec.name
            )
        })?;
        read_output_into(model, &t, spec, out)?;
    }
    Ok(())
}

/// Start an inference on `slot` (`infer_async`); its completion arrives on the backend's
/// completion channel with the returned sequence number. On error the slot stays idle and the
/// caller has nothing to collect (see the comment inside on stray completions).
pub(crate) fn submit(
    model: &ModelInfo,
    slots: &mut [OvSlot],
    slot: usize,
    chw: &[f32],
    extra: &[ExtraInput],
) -> Result<u64> {
    let where_ = || format!("model {} on {}", model.path.display(), model.device.actual);
    let n = slots.len();
    let s = slots
        .get_mut(slot)
        .with_context(|| format!("{}: no infer request {slot} (have {n})", where_()))?;
    if s.busy {
        anyhow::bail!("{}: infer request {slot} is busy", where_());
    }
    let idx = model.image_index()?;
    {
        let dst = s
            .input
            .get_data_mut::<f32>()
            .with_context(|| format!("{}: mapping input '{}'", where_(), model.image_input))?;
        if dst.len() != chw.len() {
            anyhow::bail!(
                "{}: input '{}' expects {} f32 values ({:?}), got {}",
                where_(),
                model.image_input,
                dst.len(),
                model.inputs.get(idx).map(|p| &p.shape),
                chw.len()
            );
        }
        dst.copy_from_slice(chw);
    }
    s.request
        .set_input_tensor_by_index(idx, &s.input)
        .with_context(|| format!("{}: setting input '{}'", where_(), model.image_input))?;

    // Extra tensors stay alive in the slot until the inference completes.
    s.extras.clear();
    for e in extra {
        let i = extra_input_index(&model.inputs, idx, &e.name).with_context(|| {
            format!(
                "{}: extra input '{}' not among model inputs {:?}",
                where_(),
                e.name,
                model.inputs.iter().map(|p| &p.name).collect::<Vec<_>>()
            )
        })?;
        let port = model
            .inputs
            .get(i)
            .with_context(|| format!("{}: input index {i} out of range", where_()))?;
        let t = extra_tensor(model, port, e)?;
        s.request
            .set_input_tensor_by_index(i, &t)
            .with_context(|| format!("{}: setting input '{}'", where_(), e.name))?;
        s.extras.push(t);
    }
    // The sequence number is set before `infer_async` because the callback may run before
    // `infer_async` returns. A start that fails (BE-14) is owned by the backend: the slot stays
    // idle, `wait_done` makes sure nothing still runs on the request, the extras are released
    // and the failed start's `seq` is never returned. A completion the plugin may still send
    // for it carries that unreturned `seq` (or, if it fires late, the next submit's `seq`, for
    // which `collect` still waits on the request itself), so callers that match completions
    // by (slot, seq) of a successful `submit` (as the worker does) can never act on it.
    let seq = s.ctx.seq.fetch_add(1, Ordering::AcqRel) + 1;
    if let Err(e) = s.request.infer_async() {
        let _ = wait_done(&mut s.request);
        s.extras.clear();
        return Err(e).with_context(|| {
            format!(
                "{}: starting inference failed; the GPU/device may have been reset or lost; \
                 retry, and reload the model or restart the service if it persists",
                where_()
            )
        });
    }
    s.busy = true;
    Ok(seq)
}

/// Wait for `slot`'s inference (immediate once its completion arrived) and read its outputs
/// into the slot's buffers, which are lent to the caller (give them back with [`recycle`]).
pub(crate) fn collect(
    model: &ModelInfo,
    slots: &mut [OvSlot],
    slot: usize,
) -> Result<Vec<NamedOutput>> {
    let where_ = || format!("model {} on {}", model.path.display(), model.device.actual);
    let s = slots
        .get_mut(slot)
        .with_context(|| format!("{}: no infer request {slot}", where_()))?;
    if !s.busy {
        anyhow::bail!(
            "{}: infer request {slot} has no inference in flight",
            where_()
        );
    }
    s.busy = false;
    let waited = wait_done(&mut s.request);
    s.extras.clear();
    waited.with_context(|| format!("{}: inference failed", where_()))?;
    let mut outs = std::mem::take(&mut s.outputs);
    read_outputs(model, &s.request, &mut outs)?;
    Ok(outs)
}

/// Give output buffers lent by [`collect`] back to `slot`.
pub(crate) fn recycle(slots: &mut [OvSlot], slot: usize, outs: Vec<NamedOutput>) {
    if let Some(s) = slots.get_mut(slot) {
        s.outputs = outs;
    }
}

/// True while `slot` has an inference in flight.
pub(crate) fn is_busy(slots: &[OvSlot], slot: usize) -> bool {
    slots.get(slot).is_some_and(|s| s.busy)
}

/// Cancel every inference in flight and wait for it, so no request runs past this call.
pub(crate) fn abort(slots: &mut [OvSlot]) {
    for s in slots.iter_mut().filter(|s| s.busy) {
        if let Err(e) = s.request.cancel() {
            tracing::debug!("cancelling an inference: {e}");
        }
        // A cancelled request reports an error from `wait`; it is finished either way.
        let _ = wait_done(&mut s.request);
        s.busy = false;
        s.extras.clear();
    }
}

#[cfg(test)]
mod tests;
