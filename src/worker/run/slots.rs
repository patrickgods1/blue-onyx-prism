//! The inference slots of a loaded model: requests at the head of the pipeline go into free slots
//! in arrival order, and finished ones are answered in that order. An inference without a
//! completion is marked done and overdue ([`WorkerCtx::unstick`]), so that `finish` collects it
//! under the stuck watchdog. Also the model's health: a dead session ([`session_dead`]) marks it
//! at once ([`WorkerCtx::mark_if_dead`]), a streak of errors or of degenerate outputs
//! ([`outputs_degenerate`]) marks it broken ([`WorkerCtx::note_health`]).

use super::super::pipeline::{Done, InFlight, Job, Pipeline, Stage};
use super::super::watch::StuckWatch;
use super::intake::may_route;
use super::{Engine, MAX_CONSECUTIVE_DEGENERATE, MAX_CONSECUTIVE_ERRORS, WorkerCtx};
use crate::prep::Prepared;
use anyhow::Result;
use crossbeam_channel::TryRecvError;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tracing::warn;

impl WorkerCtx {
    /// Move requests from the head of `pending` into free slots (or into `order` when they
    /// were answered already). True when something moved.
    pub(super) fn fill_slots(&self, eng: &mut Engine, p: &mut Pipeline) -> bool {
        let mut moved = false;
        while let Some(job) = p.pending.front_mut() {
            if let Stage::Prep(rx) = &job.stage {
                let r = match rx.try_recv() {
                    Ok(r) => Ok(r),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => Err(crossbeam_channel::RecvError),
                };
                job.stage = self.prep_stage(r, &job.meta);
                moved = true;
            }
            if matches!(job.stage, Stage::Ready(_)) && may_route(&job.meta) {
                // Night model switch: a forwarded request leaves this pipeline without a
                // slot or a place in the reply order.
                let Some(job) = p.pending.pop_front() else {
                    break;
                };
                match self.route(job) {
                    None => {
                        moved = true;
                        continue;
                    }
                    Some(job) => p.pending.push_front(job),
                }
            }
            let Some(job) = p.pending.front() else {
                break;
            };
            let slot = match &job.stage {
                Stage::Answer(_) => None,
                Stage::Ready(_) => match p.free_slot() {
                    Some(s) => Some(s),
                    None => break,
                },
                Stage::Prep(_) => unreachable!("resolved above"),
            };
            let Some(Job { meta, stage }) = p.pending.pop_front() else {
                break;
            };
            moved = true;
            let prepared = match (stage, slot) {
                (Stage::Answer(resp), _) => {
                    p.order.push_back(Done::Answer(Box::new((meta, resp))));
                    continue;
                }
                (Stage::Ready(prepared), Some(_)) => prepared,
                _ => unreachable!("a ready request has a slot"),
            };
            let slot = slot.unwrap_or_default();
            // The request timeout also covers the wait for decode + preprocess.
            if let Some(resp) = self.timed_out(&meta) {
                p.order.push_back(Done::Answer(Box::new((meta, resp))));
                continue;
            }
            let extra = eng.family.extra_inputs(&prepared.ctx);
            let submitted = Instant::now();
            let Prepared {
                chw,
                ctx,
                img,
                stats,
                decode,
                preprocess,
                not_kept: _,
            } = prepared;
            // The tensor goes to the backend, which returns it to the pool (see
            // `Backend::submit_pooled`).
            match self.submit(eng, slot, chw, &extra) {
                Ok(seq) => {
                    #[allow(
                        clippy::indexing_slicing,
                        reason = "slot was returned by p.free_slot() earlier in this loop iteration, \
                                  which only yields indices < slots.len(); nothing resizes \
                                  slots in between"
                    )]
                    let cell = &mut p.slots[slot];
                    *cell = Some(InFlight {
                        meta,
                        ctx,
                        img,
                        stats,
                        decode,
                        preprocess,
                        seq,
                        submitted,
                        done: None,
                        overdue: false,
                    });
                    p.order.push_back(Done::Slot(slot));
                }
                Err(e) => {
                    // A reset GPU fails here, before any inference runs, so nothing would
                    // reach `finish` and the model would answer errors while it stays Ready.
                    self.mark_if_dead(eng, submitted, &e);
                    self.note_health(eng, Some(&e), false);
                    let resp = self.failure(&meta, &eng.provider, &e);
                    p.order.push_back(Done::Answer(Box::new((meta, resp))));
                    if self.stuck.load(Ordering::Acquire) {
                        // The run loop parks the engine next and answers what is left.
                        break;
                    }
                }
            }
        }
        moved
    }

    /// Start one inference ([`crate::backend::Backend::submit_pooled`]).
    fn submit(
        &self,
        eng: &mut Engine,
        slot: usize,
        chw: crate::prep::PooledBuf,
        extra: &[crate::model::ExtraInput],
    ) -> Result<u64> {
        #[cfg(test)]
        if let Some(fault) = &self.cfg.faults.submit {
            fault()?;
        }
        eng.backend.submit_pooled(slot, chw, extra)
    }

    /// Reply to the requests at the front of `order` that are answered or whose inference
    /// finished. True when something was replied.
    pub(super) fn reply_front(&self, eng: &mut Engine, p: &mut Pipeline) -> bool {
        let mut replied = false;
        loop {
            match p.order.front() {
                Some(Done::Answer(..)) => {
                    if let Some(Done::Answer(answer)) = p.order.pop_front() {
                        let (meta, resp) = *answer;
                        self.reply(meta, resp);
                    }
                }
                Some(&Done::Slot(i))
                    if p.slots
                        .get(i)
                        .and_then(Option::as_ref)
                        .is_some_and(|f| f.done.is_some()) =>
                {
                    p.order.pop_front();
                    if let Some(f) = p.slots.get_mut(i).and_then(Option::take) {
                        self.finish(eng, i, f);
                    }
                }
                _ => break,
            }
            replied = true;
        }
        replied
    }

    /// A tick: if the oldest inference has run for longer than the request timeout without a
    /// completion, collect it anyway, so a lost notification cannot stall the model.
    ///
    /// The collect is a deliberate blocking wait on this thread: the runtimes offer no
    /// non-blocking "is it done" check, and a lost completion returns at once. A hung inference
    /// (driver hang, GPU reset) does not: [`collect_watched`] marks the model `Failed` with
    /// [`stuck_message`] once the wait outlasts a second request timeout, so the server answers
    /// at once instead of queuing behind it, and the supervisor reloads the model, on another
    /// device while this one hangs.
    ///
    /// [`collect_watched`]: super::super::watch::collect_watched
    pub(super) fn unstick(&self, p: &mut Pipeline) {
        if let Some(&Done::Slot(i)) = p.order.front()
            && let Some(f) = p.slots.get_mut(i).and_then(Option::as_mut)
            && f.done.is_none()
            && f.submitted.elapsed() > f.meta.timeout()
        {
            warn!(
                model = %self.cfg.name,
                request_id = %f.meta.request_id,
                slot = i,
                "no completion after the request timeout; waiting for the inference (the model \
                 is marked failed if it takes another request timeout)"
            );
            f.done = Some(Instant::now());
            f.overdue = true;
        }
    }

    /// What the stuck watchdog of this worker needs (see [`super::super::watch::collect_watched`]).
    pub(super) fn stuck_watch(&self, eng: &Engine) -> StuckWatch {
        StuckWatch {
            name: self.cfg.name.clone(),
            device: eng.device.clone(),
            state: self.state.clone(),
            stuck: self.stuck.clone(),
            hangs: self.reapers().hangs(),
        }
    }

    /// A dead session marks the model at once, whether `submit` or `collect` reported it: no
    /// later inference can work.
    pub(super) fn mark_if_dead(&self, eng: &Engine, started: Instant, e: &anyhow::Error) {
        if session_dead(e) {
            self.stuck_watch(eng).mark(started.elapsed(), Some(e));
        }
    }

    /// Track the outcome of one inference: a streak of [`MAX_CONSECUTIVE_ERRORS`] errors or
    /// [`MAX_CONSECUTIVE_DEGENERATE`] degenerate outputs marks the model broken (same path as a
    /// stuck inference: parked, then reloaded by the supervisor). A good result resets both.
    pub(super) fn note_health(
        &self,
        eng: &Engine,
        error: Option<&anyhow::Error>,
        degenerate: bool,
    ) {
        if self.stuck.load(Ordering::Acquire) {
            return;
        }
        match error {
            Some(e) => {
                self.consecutive_degenerate.set(0);
                let n = self.consecutive_errors.get().saturating_add(1);
                self.consecutive_errors.set(n);
                if n >= MAX_CONSECUTIVE_ERRORS {
                    self.stuck_watch(eng).mark_broken(&format!(
                        "the last {n} inferences failed (last error: {e:#})"
                    ));
                }
            }
            None if degenerate => {
                self.consecutive_errors.set(0);
                let n = self.consecutive_degenerate.get().saturating_add(1);
                self.consecutive_degenerate.set(n);
                if n >= MAX_CONSECUTIVE_DEGENERATE {
                    self.stuck_watch(eng).mark_broken(&format!(
                        "the last {n} inferences returned only zeros (or NaN) in every output"
                    ));
                }
            }
            None => {
                self.consecutive_errors.set(0);
                self.consecutive_degenerate.set(0);
            }
        }
    }
}

/// True when `outs` cannot come from a working inference: no output holds a single finite,
/// non-zero value (every value is zero, NaN or infinite). A reset GPU hands back unwritten
/// buffers (zeros) or garbage; a real frame always yields some finite non-zero coordinate or
/// score. Empty outputs (a `[1,0,6]` end-to-end result) are fine, and so is an occasional
/// overflowed (f16) logit among normal values.
pub(crate) fn outputs_degenerate(outs: &[crate::model::NamedOutput]) -> bool {
    use crate::model::OutputBuf;
    let mut any_values = false;
    for o in outs {
        let normal = match &o.data {
            OutputBuf::F32(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|x| x.is_finite() && *x != 0.0)
            }
            OutputBuf::I64(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|&x| x != 0)
            }
            OutputBuf::I32(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|&x| x != 0)
            }
        };
        if normal {
            return false;
        }
    }
    any_values
}

/// True when a backend error means the runtime session is gone for good (no later inference
/// can succeed), so the model takes the same `Failed` path as a stuck inference.
pub(in crate::worker) fn session_dead(e: &anyhow::Error) -> bool {
    crate::backend::is_session_dead(e)
}

#[cfg(test)]
mod tests;
