// Review tab, the lock of a save (/train/review; loaded before review.js): from Save & next until
// the next frame is on screen nothing on the page edits, moves on or saves again, so an edit is
// never lost with the frame it was made on, never lands on the next one, and an error always
// belongs to the frame on screen.
// What is stopped is one rule, ReviewRules.lockRule; it is applied by one listener per event type,
// in the capture phase (the Review root's; the document's for keys), so every control is covered
// without knowing of it. A key held or a button pressed under the lock stays stopped after it, until
// it is pressed again. Work that is no event (a filter's delayed reload, a job's end, a counts
// refresh) goes through `whenFree` and runs after the lock.
// The lock starts at once; it shows (`show`) only after SHOW_MS, so a fast save does not flicker. It
// ends when review.js says so, or after MAX_MS: then the requests on its `signal` are aborted and
// review.js says what is known (`late`). Answers after that are no longer its own (`live`).
// tests/it/js_review_lock.rs runs this file in Node on a fake page.
(function () {
  'use strict';

  var SHOW_MS = 250;
  // Save and next frame together. The server can take longer (it waits up to 30 s for another
  // program's lock on the labels, labels::LOCK_WAIT) and does not stop when the request is aborted:
  // a save given up on may still land.
  var MAX_MS = 20000;
  var EVENTS = ['pointerdown', 'mousedown', 'click', 'dblclick', 'input', 'change', 'submit'];

  // `c`: `root` (the Review root), `doc` (the document) and `show(text)` (the lock's line and look;
  // '' takes them away). Returns:
  //   start(text, late)  the lock from now: {signal, live}; `late()` runs when MAX_MS is over,
  //                      just before the lock ends
  //   say(me, text)      what it waits for now
  //   end(me)            over (nothing when `me` no longer holds it)
  //   whenFree(fn)       fn() now, or after the lock; a promise of its result
  function init(c) {
    var rule = globalThis.ReviewRules.lockRule;
    var root = c.root, doc = c.doc;
    var held = null;      // the lock: {text, shown, signal, live, showTimer, maxTimer}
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
      var me = held = { text: text, shown: false, signal: ctl.signal, live: true };
      turn();
      me.showTimer = setTimeout(function () { me.shown = true; c.show(me.text); }, SHOW_MS);
      var over = function () {
        // The session ended during the save: the sign-in dialog holds the request, and sends it again.
        if (doc.querySelector('dialog[open]')) { me.maxTimer = setTimeout(over, MAX_MS); return; }
        me.live = false;
        ctl.abort();
        try { late(); } finally { release(me); }
      };
      me.maxTimer = setTimeout(over, MAX_MS);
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
      waiting.splice(0).forEach(function (go) { go(); });
    }

    function whenFree(fn) {
      if (!held) return Promise.resolve(fn());
      return new Promise(function (resolve) {
        waiting.push(function () { resolve(whenFree(fn)); });
      });
    }

    function placeOf(ev) {
      var t = ev.target && ev.target.closest ? ev.target : null;
      if (ev.type === 'keydown' && doc.querySelector('dialog[open]')) return 'dialog';
      if (t && t.closest('a[href]')) return 'link';
      return t && t !== doc.body && t !== doc.documentElement && !root.contains(t) ? 'shell' : 'page';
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
        type: ev.type, place: placeOf(ev), key: ev.key, ctrl: !!(ev.ctrlKey || ev.metaKey), alt: !!ev.altKey
      });
      // By the presses, not the keyups: macOS sends none for a key let go while Cmd is down.
      if (ev.type === 'keydown' && !ev.repeat && what !== 'block') keys[code] = true;
      if (what === 'pass') return;
      ev.stopImmediatePropagation();
      if (what === 'block') ev.preventDefault();
    }

    doc.addEventListener('keydown', guard, true);
    EVENTS.forEach(function (t) { root.addEventListener(t, guard, true); });
    ['pointerup', 'pointercancel'].forEach(function (t) {
      doc.addEventListener(t, function () { down = false; }, true);
    });

    // Space clicks the button with the focus when it is let go: not one held since before.
    doc.addEventListener('keyup', function (ev) {
      if (ev.key === ' ' && !keys[ev.code || ev.key]) ev.preventDefault();
    }, true);

    return { start: start, say: say, end: end, whenFree: whenFree, on: function () { return !!held; } };
  }

  globalThis.ReviewLock = { init: init, SHOW_MS: SHOW_MS, MAX_MS: MAX_MS };
})();
