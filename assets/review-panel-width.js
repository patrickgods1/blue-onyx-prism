// Review tab, the side panel's width on two columns (/train/review; loaded before review.js): the
// handle on the panel's left edge (drag, arrow keys, Home / End, double-click), the width kept per
// viewer (ReviewTouch.sideWidth holds it in range). `init` takes from review.js `$`, `grid` (the
// page's grid, which holds `--rv-side-w`), `prefText` / `setPrefText`, `setAttr` and `oneColumn`
// (no drag on one column); it wires the handle and returns nothing.
(function () {
  'use strict';

  function init(c) {
    var $ = c.$, grid = c.grid, prefText = c.prefText, setPrefText = c.setPrefText, setAttr = c.setAttr;
    var oneColumn = c.oneColumn;

    // ---- the side panel's width (two columns) ----
    // Set by dragging the handle on the panel's left edge (or its arrow keys), kept per viewer in
    // `side-w` (CSS px; an older page's "Wider panel" starts at 480). style.css holds it in
    // [SIDE_MIN, 60% of the grid] (`--rv-side-w`), so a smaller window never squeezes the editor and
    // no resize listener is needed; review.js's ResizeObserver draws the frame and the overview again.
    // With none kept (`sideW` null) the panel takes review.js sizeStage's width (`--rv-side-auto`:
    // what leaves the frame the work area's height); a double-click goes back to that.
    // The drag's listeners are the handle's own (pointer capture): nothing is added per drag.
    var SIDE_W = 400, SIDE_MIN = 280, SIDE_MAX_SHARE = 0.6, SIDE_STEP = 16, SIDE_STEP_BIG = 64, SIDE_WAS_WIDE = 480;
    var sideHandle = $('rv-side-resize');
    var sidePanel = sideHandle ? sideHandle.parentNode : null;
    var sideDrag = null;   // {id (pointer), x, w (at the start), max, want, raf}
    var sideW = (function () {
      var kept = prefText('side-w');
      if (kept != null && isFinite(parseFloat(kept))) return globalThis.ReviewTouch.sideWidth(parseFloat(kept), SIDE_MIN, Infinity, SIDE_W);
      if (prefText('wide') === '1') {
        setPrefText('side-w', String(SIDE_WAS_WIDE));
        // The old switch goes only once the width is kept (a full storage keeps both as they were).
        if (prefText('side-w') === String(SIDE_WAS_WIDE)) {
          try { window.localStorage.removeItem('bop.review.wide'); } catch (e) { /* asked again next time */ }
        }
        return SIDE_WAS_WIDE;
      }
      return null;
    }());
    // The widest the panel gets (style.css's 60% of the grid).
    function sideMax() { return grid ? Math.floor(grid.clientWidth * SIDE_MAX_SHARE) : SIDE_W; }
    function setSideW(w, max) {
      sideW = globalThis.ReviewTouch.sideWidth(w, SIDE_MIN, max, SIDE_W);
      var v = sideW + 'px';
      if (grid && grid.style.getPropertyValue('--rv-side-w') !== v) grid.style.setProperty('--rv-side-w', v);
    }
    // The handle's value for assistive tech: the width as shown (the one kept, held to the widest
    // it can be now) and that widest.
    function sideAria() {
      if (!sideHandle) return;
      var max = Math.max(SIDE_MIN, sideMax());
      setAttr(sideHandle, 'aria-valuenow', String(Math.min(sideW != null ? sideW : shownSideW(), max)));
      setAttr(sideHandle, 'aria-valuemax', String(max));
    }
    // Nothing kept (`sideW` null: the automatic width) stays so.
    function saveSideW() {
      sideAria();
      if (sideW != null) setPrefText('side-w', String(sideW));
    }
    // The width as shown (the stylesheet may hold it narrower than the one kept).
    function shownSideW() { return sidePanel ? Math.round(sidePanel.getBoundingClientRect().width) : (sideW || SIDE_W); }
    function sideFrame() {
      if (!sideDrag) return;
      sideDrag.raf = 0;
      setSideW(sideDrag.want, sideDrag.max);
    }
    // pointerup, pointercancel and a lost capture all end the drag here (once).
    function endSideDrag(ev) {
      var d = sideDrag;
      if (!d || (ev && ev.pointerId !== d.id)) return;
      sideDrag = null;
      if (d.raf) window.cancelAnimationFrame(d.raf);
      if (d.want != null) setSideW(d.want, d.max);
      if (grid) grid.classList.remove('rv-resizing');
      try { if (sideHandle.hasPointerCapture(d.id)) sideHandle.releasePointerCapture(d.id); } catch (e) { /* gone already */ }
      // A click without a move (a double-click's two) keeps what was kept, the automatic width too.
      if (d.want != null) saveSideW();
    }
    if (sideHandle && grid) {
      if (sideW != null) setSideW(sideW, Infinity);
      sideAria();
      sideHandle.addEventListener('pointerdown', function (ev) {
        if (ev.button !== 0 || sideDrag || oneColumn.matches) return;
        ev.preventDefault();
        sideDrag = { id: ev.pointerId, x: ev.clientX, w: shownSideW(), max: sideMax(), want: null, raf: 0 };
        try { sideHandle.setPointerCapture(ev.pointerId); } catch (e) { /* the drag still works over the handle */ }
        grid.classList.add('rv-resizing');
      });
      sideHandle.addEventListener('pointermove', function (ev) {
        var d = sideDrag;
        if (!d || ev.pointerId !== d.id) return;
        // The handle is on the panel's left edge: moving it left widens the panel.
        d.want = d.w + (d.x - ev.clientX);
        if (!d.raf) d.raf = window.requestAnimationFrame(sideFrame);
      });
      sideHandle.addEventListener('pointerup', endSideDrag);
      sideHandle.addEventListener('pointercancel', endSideDrag);
      sideHandle.addEventListener('lostpointercapture', endSideDrag);
      // Keys: left / right move the edge by SIDE_STEP px (Shift: SIDE_STEP_BIG), Home the narrowest,
      // End the widest; up / down do nothing. Theirs alone: an arrow here never nudges a box.
      sideHandle.addEventListener('keydown', function (ev) {
        if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
        var step = ev.shiftKey ? SIDE_STEP_BIG : SIDE_STEP, max = sideMax(), w;
        if (ev.key === 'ArrowLeft') w = shownSideW() + step;
        else if (ev.key === 'ArrowRight') w = shownSideW() - step;
        else if (ev.key === 'Home') w = SIDE_MIN;
        else if (ev.key === 'End') w = max;
        else if (ev.key === 'ArrowUp' || ev.key === 'ArrowDown') { ev.preventDefault(); ev.stopPropagation(); return; }
        else return;
        ev.preventDefault();
        ev.stopPropagation();
        setSideW(w, max);
        saveSideW();
      });
      // Double-click: the default, the width that leaves the frame the work area's height (nothing
      // kept).
      sideHandle.addEventListener('dblclick', function () {
        sideW = null;
        grid.style.removeProperty('--rv-side-w');
        try { window.localStorage.removeItem('bop.review.side-w'); } catch (e) { /* storage off: nothing was kept */ }
        sideAria();
      });
    }
  }

  globalThis.ReviewPanelWidth = { init: init };
})();
