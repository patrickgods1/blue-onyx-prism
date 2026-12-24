// Review tab, the lock of a save (/train/review; loaded before review.js): from Save & next until
// the next frame is on screen nothing on the page edits, moves on or saves again, so an edit is
// never lost with the frame it was made on, never lands on the next one, and an error always
// belongs to the frame on screen.
// What is stopped is one rule, ReviewRules.lockRule; it is applied by one listener per event type,
// in the capture phase (the Review root's; the document's for keys), so every control is covered
// without knowing of it. A key held or a button pressed under the lock stays stopped after it, until
// it is pressed again. Work that is no event (a filter's delayed reload, a job's end, a counts
// refresh) goes through `whenFree` and runs after the lock, told whether the save landed.
// The lock starts at once; it shows (`show`) only after SHOW_MS: an ordinary save shows nothing. It
// ends when review.js says so, or after MAX_MS: then the requests on its `signal` are aborted and
// review.js says what is known (`late`). Answers after that are no longer its own (`live`). The
// sign-in dialog holds the save's request: MAX_MS counts from when it closes.
// tests/it/js_review_lock.rs runs this file in Node on a fake page.
(function () {
  'use strict';

  var SHOW_MS = 1000;
  // Save and next frame together. The server can take longer (it waits up to 30 s for another
  // program's lock on the labels, labels::lock::LOCK_WAIT) and does not stop when the request is
  // aborted: a save given up on may still land.
  var MAX_MS = 20000;

  // `c`: `root` (the Review root), `doc` (the document), `holds(ev)` (whether the key only sets a
  // held state: lockRule's `hold`) and `show(text)` (the lock's line and look; '' takes them away).
  // Returns:
  //   start(text, late)  the lock from now: {signal, live, landed: set by the caller once the save
  //                      went through}; `late()` runs when MAX_MS is over, just before the lock ends
  //   say(me, text)      what it waits for now
  //   end(me)            over (nothing when `me` no longer holds it)
  //   whenFree(fn)       fn(true) now, or fn(landed) after the lock; a promise of its result
  function init(c) {
    var rule = globalThis.ReviewRules.lockRule, stops = globalThis.ReviewRules.LOCK_STOPS;
    var root = c.root, doc = c.doc;
    var held = null;      // the lock: {text, shown, signal, live, landed, over, showTimer, maxTimer}
    var waiting = [];     // whenFree's, in order
    var keys = {};        // the keys pressed since the lock last changed: only these may repeat
    var down = false;     // a pointer is down
    var stale = false;    // ... and it was when the lock changed, or went down under it

    // The lock starts or ends: what is held down now belongs to the other side of it.
    function turn() {
      keys = {};
      stale = stale || down;
    }

    function start(text, late) {
      var ctl = new AbortController();
      var me = held = { text: text, shown: false, signal: ctl.signal, live: true, landed: false };
      turn();
      me.showTimer = setTimeout(function () { me.shown = true; c.show(me.text); }, SHOW_MS);
      me.over = function () {
        // Its `close` starts the time again.
        if (doc.querySelector('dialog[open]')) return;
        me.live = false;
        ctl.abort();
        try { late(); } finally { release(me); }
      };
      me.maxTimer = setTimeout(me.over, MAX_MS);
      return me;
    }

    function say(me, text) {
      me.text = text;
      if (me.live && me.shown) c.show(text);
    }

    function end(me) {
      if (!me.live) return;
      me.live = false;
      release(me);
    }

    function release(me) {
      clearTimeout(me.showTimer);
      clearTimeout(me.maxTimer);
      held = null;
      turn();
      if (me.shown) c.show('');
      waiting.splice(0).forEach(function (go) { go(me.landed); });
    }

    // In a promise: what one job throws is its caller's, and the ones after it still run.
    function whenFree(fn, landed) {
      return new Promise(function (resolve) {
        if (held) waiting.push(function (ok) { resolve(whenFree(fn, ok)); });
        else resolve(fn(landed !== false));
      });
    }

    function placeOf(ev) {
      var t = ev.target && ev.target.closest ? ev.target : null;
      if (ev.type === 'keydown' && doc.querySelector('dialog[open]')) return 'dialog';
      if (t && t.closest('a[href]')) return 'link';
      if (t && t.closest('input[type="range"]')) return 'slider';
      if (t && t !== doc.body && t !== doc.documentElement && !root.contains(t)) return 'shell';
      return t && t.closest('select, input') ? 'field' : 'page';
    }

    function guard(ev) {
      var old = false;
      var code = ev.code || ev.key;
      if (ev.type === 'keydown') old = ev.repeat && !keys[code];
      else if (ev.type === 'pointerdown') {
        down = true;
        stale = !!held;
      } else if (/^(mousedown|click|dblclick)$/.test(ev.type)) {
        // `detail` 0: a click made by the keyboard or a script, no pointer behind it.
        old = stale && ev.detail > 0;
      }
      var what = rule(!!held, old, {
        type: ev.type, place: placeOf(ev), key: ev.key, ctrl: !!(ev.ctrlKey || ev.metaKey), alt: !!ev.altKey,
        hold: ev.type === 'keydown' && c.holds(ev)
      });
      // By the presses, not the keyups: macOS sends none for a key let go while Cmd is down.
      if (ev.type === 'keydown' && !ev.repeat && what !== 'block') keys[code] = true;
      if (what === 'block' || what === 'page') ev.preventDefault();
      if (what === 'block' || what === 'browser') ev.stopImmediatePropagation();
    }

    stops.forEach(function (t) { (t === 'keydown' ? doc : root).addEventListener(t, guard, true); });
    ['pointerup', 'pointercancel'].forEach(function (t) {
      doc.addEventListener(t, function () { down = false; }, true);
    });

    // A dialog closed (`close` does not bubble, but it is captured): the time limit from here.
    doc.addEventListener('close', function () {
      if (!held) return;
      clearTimeout(held.maxTimer);
      held.maxTimer = setTimeout(held.over, MAX_MS);
    }, true);

    // Space clicks the button with the focus when it is let go: not one held since before.
    doc.addEventListener('keyup', function (ev) {
      if (ev.key === ' ' && !keys[ev.code || ev.key]) ev.preventDefault();
    }, true);

    return { start: start, say: say, end: end, whenFree: function (fn) { return whenFree(fn); }, on: function () { return !!held; } };
  }

  globalThis.ReviewLock = { init: init, SHOW_MS: SHOW_MS, MAX_MS: MAX_MS };
})();
