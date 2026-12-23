// Shared DOM, fetch and format helpers of every page (QA-141): globalThis.PrismDom (el, clear,
// report, say, copy, copyButtons), globalThis.PrismFetch (send, json, postJson) and globalThis.PrismFmt (bytes, gib,
// duration, num, plural, cap). Loaded by base.html after live.js, before any page script. Nothing
// here touches `document` or `fetch` at load, so node can load it; both are read when a helper is
// called (`fetch` is then live.js's signed-in wrapper, called synchronously, so a request made
// inside a poll run still carries the poll mark).
//
// PrismFetch.send(url, opts) is the one request of the pages: `opts` are fetch's (method, body:
// a string, FormData, URLSearchParams or Blob, headers, signal, cache), with `Accept:
// application/json` added to the caller's headers unless they name one (any HeadersInit: a
// plain object, a Headers or a list of pairs). It resolves {status, ok,
// statusText, body} whatever the HTTP status: `body` is the parsed JSON, or null when the answer
// is not JSON (a proxy's HTML 502 still has its status). It rejects only when no answer came (a
// network failure; an abort, `name` "AbortError", also while the body is read).
//
// PrismFetch.json rejects (never resolves with an error answer) when the request fails, the
// answer is not ok, is not JSON or says `success: false`. The Error's message is the answer's
// `message` or `HTTP <status>`; it also carries `status` (the HTTP status), `body` (the parsed
// JSON, or null) and `conflict` (a 409, or `conflict` in the body). The Benchmark pages' wrappers
// that resolve with an error answer (bench-core's PB.post / PB.getJSON), live.js's `data-ajax`
// forms and the Config page's saves are built on send too.
//
// PrismDom.say(slot, tone, text): a status line. `tone` is '' (plain), 'muted', 'ok' or 'error'
// (and 'alert': the boxed `.error` of the Refine tab's lines); the slot keeps its own classes
// (`form-msg`, `action-msg`, `bn-msg small`, ...) and only its tone class is replaced. A Benchmark
// line (`bn-msg`) shows 'ok' and 'error' boxed (`notice`, `bn-error`), every other line as
// coloured text (`ok-text`, `error-text`).
//
// PrismDom.copy(text, said, shown, done): `text` to the clipboard, the one way the pages copy.
// `said(line)` gets what became of it, for a line with role="status": `done` (default "Copied"), or,
// where the browser allows no copying (an old one, a page over plain HTTP), that the element `shown`
// is selected for the keyboard. PrismDom.copyButtons() turns on every `button[data-copy="<id>"]`: it
// copies the text of `#<id>` and says so in the `role="status"` element after it (the macro
// `ui::command`). The buttons are `hidden` in the markup, so without JavaScript there are none.
//
// PrismFmt: bytes(n) ("1.2 GB", "45 MB", "3.4 MB", "12 kB", "512 B": SI units), gib(mib) (a
// size in MiB as GiB, "7.9 GB": the GPU memory figures), duration(s) ("42 s", "12 min", "2.5 h";
// "-" for none or a negative), num(x, dp) (at most `dp` decimals, default 2, trailing zeros
// trimmed; "?" for none), plural(n, one, many) ("1 frame", "3 frames"; `many` defaults to `one`
// + "s"), cap(t) (first letter upper case).
'use strict';
(function () {
  // A new element; `cls` and `text` are skipped when null or undefined (`""` is text).
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // Remove every child of `node`.
  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  // Fill `box` with one line per entry of `lines` and, under them, a list of the first `max`
  // (default 50) `warnings` with "... n more" for the rest.
  function report(box, lines, warnings, max) {
    var cap = max == null ? 50 : max;
    box.textContent = '';
    lines.forEach(function (l) { box.appendChild(el('div', null, l)); });
    if (warnings && warnings.length) {
      var ul = el('ul', 'warn-list');
      warnings.slice(0, cap).forEach(function (w) { ul.appendChild(el('li', null, w)); });
      if (warnings.length > cap) ul.appendChild(el('li', null, '... ' + (warnings.length - cap) + ' more'));
      box.appendChild(ul);
    }
  }

  // The tone classes of a status line: a Benchmark line's, every other line's.
  var TONES = { muted: 'muted', ok: 'ok-text', error: 'error-text', alert: 'error' };
  var BENCH_TONES = { muted: 'muted', ok: 'notice', error: 'bn-error' };
  var TONE_CLASSES = ['muted', 'ok-text', 'error-text', 'error', 'notice', 'bn-error'];
  function say(slot, tone, text) {
    var kept = String(slot.className || '').split(/\s+/).filter(function (c) {
      return c && TONE_CLASSES.indexOf(c) < 0;
    });
    var add = tone ? (kept.indexOf('bn-msg') >= 0 ? BENCH_TONES : TONES)[tone] : '';
    if (add) kept.push(add);
    slot.className = kept.join(' ');
    slot.textContent = text == null ? '' : text;
  }

  function aborted(e) { return !!(e && e.name === 'AbortError'); }

  // The request's headers with `Accept: application/json` unless they name an Accept. A Headers
  // instance or a list of pairs becomes a Headers (live.js's poll mark copies one); a plain object
  // stays a plain object with the caller's spelling of each name.
  function withAccept(given) {
    var k, h;
    if (typeof Headers === 'function' && (given instanceof Headers || Array.isArray(given))) {
      h = new Headers(given);
      if (!h.has('Accept')) h.set('Accept', 'application/json');
      return h;
    }
    h = {};
    for (k in given) if (Object.prototype.hasOwnProperty.call(given, k)) h[k] = given[k];
    for (k in h) if (k.toLowerCase() === 'accept') return h;
    h.Accept = 'application/json';
    return h;
  }

  function send(url, opts) {
    opts = opts || {};
    var init = {}, k;
    for (k in opts) if (Object.prototype.hasOwnProperty.call(opts, k)) init[k] = opts[k];
    init.headers = withAccept(opts.headers || {});
    return fetch(url, init).then(function (r) {
      return r.json().then(null, function (e) {
        if (aborted(e)) throw e;
        return null;
      }).then(function (body) {
        return { status: r.status, ok: !!r.ok, statusText: r.statusText || '', body: body === undefined ? null : body };
      });
    });
  }

  function json(url, init) {
    return send(url, init).then(function (a) {
      var j = a.body;
      if (!a.ok || !j || j.success === false) {
        var err = new Error((j && j.message) || ('HTTP ' + a.status));
        err.status = a.status;
        err.body = j;
        err.conflict = a.status === 409 || !!(j && j.conflict);
        throw err;
      }
      return j;
    });
  }

  function postJson(url, body) {
    return json(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify(body)
    });
  }

  // ---- formats ----------------------------------------------------------------------------------
  function has(v) { return v !== null && v !== undefined && !(typeof v === 'number' && isNaN(v)); }
  function bytes(b) {
    if (b >= 1e9) return (b / 1e9).toFixed(1) + ' GB';
    if (b >= 1e7) return Math.round(b / 1e6) + ' MB';
    if (b >= 1e6) return (b / 1e6).toFixed(1) + ' MB';
    if (b >= 1e3) return Math.round(b / 1e3) + ' kB';
    return b + ' B';
  }
  function gib(mib) { return (mib / 1024).toFixed(1) + ' GB'; }
  function duration(s) {
    if (!has(s) || s < 0) return '-';
    s = Math.round(s);
    if (s < 90) return s + ' s';
    var m = Math.round(s / 60);
    if (m < 90) return m + ' min';
    return (m / 60).toFixed(1) + ' h';
  }
  function num(x, dp) {
    var v = x == null ? NaN : Number(x);
    return isFinite(v) ? String(Number(v.toFixed(dp == null ? 2 : dp))) : '?';
  }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : (many == null ? one + 's' : many)); }
  function cap(t) { t = String(t || ''); return t.charAt(0).toUpperCase() + t.slice(1); }

  // The old copy command, through a field that takes the focus and gives it back.
  function copyOld(text) {
    var by = document.activeElement, field = document.createElement('textarea'), ok = false;
    field.value = text;
    field.readOnly = true;
    field.setAttribute('inputmode', 'none');
    document.body.appendChild(field);
    field.select();
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    field.remove();
    if (by && by.focus) by.focus();
    return ok;
  }

  function copy(text, said, shown, done) {
    var byHand = function () {
      if (copyOld(text)) { said(done || 'Copied'); return; }
      if (!shown) { said('Could not copy: this browser does not allow it'); return; }
      var range = document.createRange(), sel = globalThis.getSelection();
      range.selectNodeContents(shown);
      sel.removeAllRanges();
      sel.addRange(range);
      said('Selected: press Ctrl+C (on a Mac Cmd+C) to copy it');
    };
    var clip = globalThis.navigator && globalThis.navigator.clipboard;
    if (clip) clip.writeText(text).then(function () { said(done || 'Copied'); }, byHand);
    else byHand();
  }

  function copyButtons() {
    Array.prototype.forEach.call(document.querySelectorAll('button[data-copy]'), function (b) {
      var slot = b.nextElementSibling;
      b.addEventListener('click', function () {
        var shown = document.getElementById(b.dataset.copy);
        // Emptied first: a screen reader reads the same words again only when they are new.
        slot.textContent = '';
        copy(shown.textContent.trim(), function (t) { slot.textContent = t; }, shown);
      });
      b.hidden = false;
    });
  }

  globalThis.PrismDom = { el: el, clear: clear, report: report, say: say, copy: copy, copyButtons: copyButtons };
  globalThis.PrismFetch = { send: send, json: json, postJson: postJson };
  globalThis.PrismFmt = { bytes: bytes, gib: gib, duration: duration, num: num, plural: plural, cap: cap };
})();
