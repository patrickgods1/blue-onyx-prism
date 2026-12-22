// Review tab, the filters (/train/review; loaded before review.js): the filter form as the
// /v1/review/next query (filterParams; the Order select as `order` / `balance`), the page's URL
// and the one-line summary that follow it, a link's filters, the Date presets and the time
// fields, and what a change reloads (a frame with unsaved edits stays). `init` takes from review.js
// `$`, `el`, `filtersForm`, `leaveOk` (asks before unsaved edits are left), `loadNext`, `current`
// (the labels answer on screen), `say`, `sayToo` (after an error about the frame, not instead of it)
// and `whenFree` (a delayed reload waits for a save); it wires the form and returns what the queue,
// the pickers, the Bulk tools and the start use.
(function () {
  'use strict';

  function init(c) {
    var $ = c.$, el = c.el, filtersForm = c.filtersForm, leaveOk = c.leaveOk, loadNext = c.loadNext;
    var current = c.current, say = c.say;
    var R = globalThis.ReviewRules;

    function filterParams() {
      var p = new URLSearchParams();
      var auto = filtersForm.elements.auto ? filtersForm.elements.auto.value : '';
      // `refine_kind` only with `auto=refine` (R.sendsFilter).
      Array.prototype.forEach.call(filtersForm.elements, function (el) {
        if (el.name === 'order') {
          var o = orderParam(el.value);
          if (o) p.set(o[0], o[1]);
          return;
        }
        // A disabled time (its day is empty) keeps what was typed but is never sent.
        if (el.name && !el.disabled && R.sendsFilter(el.name, el.value, auto)) p.set(el.name, el.value);
      });
      return p;
    }

    // The Order select as a query parameter: '' (Recommended, the server's default) sends none,
    // 'uncertain' `order=uncertain`, 'balance:<dims>' `balance=<dims>`.
    function orderParam(v) {
      if (!v) return null;
      if (v.indexOf('balance:') === 0) return ['balance', v.slice(8)];
      return ['order', v];
    }

    // The Order select's value for a link's `order` and `balance` (unknown values: Recommended).
    function orderOf(q) {
      var b = q.get('balance');
      if (b) return 'balance:' + b;
      var o = q.get('order');
      return o === 'uncertain' || o === 'newest' || o === 'oldest' ? o : '';
    }

    // The dimensions the queue's order balances by: a `balance:` choice's, every one under
    // Recommended (no Auto filter: that filter's own order then), else none.
    function balanceBy() {
      var f = filtersForm.elements, v = (f.order && f.order.value) || '';
      if (v.indexOf('balance:') === 0) return v.slice(8);
      return v === '' && !(f.auto && f.auto.value) ? 'class,scene,camera' : '';
    }

    // The filters in the page's URL (defaults left out), in the summary line and in the link to the
    // Auto-label tab.
    var DEFAULT_FILTERS = { status: 'unreviewed', source: 'queue' };
    function filtersShown() {
      var p = filterParams(), q = new URLSearchParams();
      p.forEach(function (v, k) { if (DEFAULT_FILTERS[k] !== v) q.set(k, v); });
      var text = q.toString();
      try { history.replaceState(null, '', location.pathname + (text ? '?' + text : '') + location.hash); } catch (e) { /* not kept */ }
      var link = $('rv-autolabel-link');
      if (link) link.href = '/train/autolabel?' + p.toString();
      var summary = $('rv-filter-summary');
      if (!summary) return;
      var f = filtersForm.elements;
      var name = function (k) { var e = f[k]; return e && e.options ? e.options[e.selectedIndex].text : ''; };
      var parts = [name('status'), name('source')];
      if (f.scene.value) parts.push(f.scene.value);
      if (f.camera.value) parts.push('camera ' + f.camera.value);
      if (f.label.value) parts.push(f.label.value.split(',').join(', '));
      if (f.bucket.value) parts.push('bucket ' + f.bucket.value);
      if (f.date_from && (f.date_from.value || f.date_to.value)) {
        var a = (f.date_from.value + ' ' + liveTime('time_from')).trim();
        var b = (f.date_to.value + ' ' + liveTime('time_to')).trim();
        parts.push(a && b ? (a === b ? a : a + ' – ' + b) : a ? 'from ' + a : 'to ' + b);
      }
      if (f.auto.value) parts.push(name('auto'));
      if (f.refine_kind && R.sendsFilter('refine_kind', f.refine_kind.value, f.auto.value)) parts.push(name('refine_kind'));
      // The order, unless an Auto filter's own order replaces Recommended.
      if (f.order && (f.order.value || !f.auto.value)) parts.push(name('order').toLowerCase());
      summary.textContent = parts.join(', ');
    }
    // The kind of dataset check suggestion: offered with that Auto filter only.
    function showRefineKind() {
      var f = filtersForm.elements, wrap = $('rv-refine-kind');
      if (wrap) wrap.hidden = !(f.auto && f.auto.value === 'refine');
    }
    // A link's filters: unknown values are left at the default. `auto=overlaps` alone opens what the
    // Auto filter's choice opens.
    function filtersFromUrl() {
      var q = new URLSearchParams(location.search), f = filtersForm.elements;
      if (f.order) {
        f.order.value = orderOf(q);
        if (f.order.value !== orderOf(q)) f.order.value = '';
      }
      ['bucket', 'scene', 'camera', 'label', 'auto', 'refine_kind', 'status', 'source', 'date_from', 'date_to', 'time_from', 'time_to'].forEach(function (k) {
        var v = q.get(k), e = f[k];
        if (!v || !e) return;
        if (k === 'camera' && !Array.prototype.some.call(e.options, function (o) { return o.value === v; })) {
          var o = el('option', null, v);
          o.value = v;
          e.appendChild(o);
        }
        var was = e.value;
        e.value = v;
        if (e.options && e.value !== v) e.value = was;
      });
      if (q.get('auto') === 'overlaps' && !q.has('status') && !q.has('source')) showOverlaps();
      if (q.get('auto') === 'refine' && !q.has('status') && !q.has('source')) showRefine();
      showRefineKind();
      syncDatePreset();
    }
    // The Date select follows the two day inputs: the preset they match, else Custom.
    function today() { return PrismTime.date(new Date()); }
    function syncDatePreset() {
      var f = filtersForm.elements, sel = $('rv-date-preset');
      if (!sel || !f.date_from || !f.date_to) return;
      // A time needs its day: without one the time is disabled, never sent alone. It keeps its
      // value, so a date read empty mid-edit (a segment backspaced) does not lose the typed time.
      [['time_from', 'date_from'], ['time_to', 'date_to']].forEach(function (k) {
        var t = f[k[0]];
        if (t) t.disabled = !f[k[1]].value;
      });
      sel.value = R.datePreset(f.date_from.value, f.date_to.value, today(),
        liveTime('time_from'), liveTime('time_to'));
    }
    // The time of input `name` when it counts (its day is set, so it is enabled), else ''.
    function liveTime(name) {
      var t = filtersForm.elements[name];
      return t && !t.disabled ? t.value : '';
    }
    // The days the folder holds, as the pickers' hint (`dates` of an answer; null = no frames). Not
    // min/max: a preset reaches past them (Last 7 days with 2 days of frames) and the browser would
    // mark the inputs invalid and block Enter.
    function limitDates(d) {
      var f = filtersForm.elements;
      if (!f.date_from || !f.date_to) return;
      var hint = d && d.first && d.last ? 'Frames from ' + d.first + ' to ' + d.last : 'No frames yet';
      f.date_from.title = f.date_to.title = hint;
      if (f.time_from) f.time_from.title = f.time_to.title = 'Frame times are in the configured time zone';
    }
    // A filter change with unsaved edits asks first; kept, the frame stays and the counts follow.
    function filterReload() {
      var cur = current();
      filtersShown();
      if (leaveOk()) { loadNext(); return; }
      loadNext(null, null, true, cur && cur.frame);
      c.sayToo('Kept this frame with its unsaved changes; the new filters apply from the next frame.');
    }
    var filterTimer = null;
    function filterChanged(ms) {
      if (filterTimer) clearTimeout(filterTimer);
      filterTimer = setTimeout(filterNow, ms || 200);
    }
    function filterNow() {
      filterTimer = null;
      filtersShown();
      c.whenFree(filterReload, 'The new filters apply from the next frame.');
    }
    // A save starts: a reload still waiting for the typing waits for the save instead, so it knows
    // how the save went, however fast that was.
    function filterSettled() {
      if (!filterTimer) return;
      clearTimeout(filterTimer);
      filterNow();
    }
    // Overlaps sit on reviewed frames too, and a reviewed frame need not be in the review queue: the
    // Auto filter's "overlapping boxes" opens every status and every collected frame (both stay
    // choosable afterwards).
    function showOverlaps() {
      var f = filtersForm.elements;
      f.auto.value = 'overlaps';
      f.status.value = 'any';
      f.source.value = 'all';
    }
    // The dataset check judges reviewed frames: "dataset check suggestions" opens every status and
    // every collected frame, as overlapping boxes does.
    function showRefine() {
      var f = filtersForm.elements;
      f.auto.value = 'refine';
      f.status.value = 'any';
      f.source.value = 'all';
    }
    filtersForm.addEventListener('change', function (ev) {
      // The class picker reports through its own onChange (one reload per change).
      if (ev.target && ev.target.closest && ev.target.closest('.cp')) return;
      if (ev.target && ev.target.name === 'auto' && ev.target.value === 'overlaps') {
        showOverlaps();
        say('Overlapping boxes: Status set to any and Frames to all collected, so reviewed frames show too.');
      }
      if (ev.target && ev.target.name === 'auto' && ev.target.value === 'refine') {
        showRefine();
        say('Dataset check suggestions: Status set to any and Frames to all collected, so reviewed frames show too.');
      }
      showRefineKind();
      if (ev.target && ev.target.id === 'rv-date-preset') {
        var r = R.dateRange(ev.target.value, today()), g = filtersForm.elements;
        g.date_from.value = r.from;
        g.date_to.value = r.to;
        if (g.time_from) g.time_from.value = '';
        if (g.time_to) g.time_to.value = '';
        syncDatePreset();
      } else if (ev.target && ['date_from', 'date_to', 'time_from', 'time_to'].indexOf(ev.target.name) >= 0) {
        // A typed date fires change per segment (year digits included): wait for the typing, and
        // send no From past To (a half-typed year) to be refused.
        syncDatePreset();
        var g2 = filtersForm.elements;
        if (R.rangeOrder(g2.date_from.value, liveTime('time_from'), g2.date_to.value, liveTime('time_to')) > 0) {
          if (filterTimer) { clearTimeout(filterTimer); filterTimer = null; }
          say('From is after To: pick a From moment on or before the To moment.');
          return;
        }
        filterChanged(700);
        return;
      }
      filterReload();
    });
    filtersForm.addEventListener('submit', function (ev) { ev.preventDefault(); filterReload(); });

    return {
      filterParams: filterParams, balanceBy: balanceBy, filtersShown: filtersShown, filtersFromUrl: filtersFromUrl,
      limitDates: limitDates, filterReload: filterReload, filterChanged: filterChanged, filterSettled: filterSettled,
      showOverlaps: showOverlaps
    };
  }

  globalThis.ReviewFilters = { init: init };
})();
