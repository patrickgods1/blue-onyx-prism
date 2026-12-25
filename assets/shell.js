// Blue Onyx Prism: the page shell of every signed-in page (base.html; served from /static/, ES5, no
// build step, no inline scripts under the CSP): the rail's badges, the phone drawer, row menus.
// - Badges: Review (frames to review: the Review list's, `frames_queued`), Refine (dataset check suggestions to answer) and Jobs (any
//   job the Jobs tab lists: running, else paused, else queued), from GET /v1/train/summary. One
//   poll: off the Train area this script's own PrismPoll, every 60 s (backing off to 5 min on
//   errors; nothing while the page is hidden; the poll header leaves the idle clock alone), asking
//   `?rail=1` (the server walks the review folder for it at most every 5 min); on a Train tab
//   (`#train-strip`) train-area.js's summary poll, which calls PrismShell.show. A count still being
//   made shows no badge, and this poll asks again sooner (RECOUNT).
// - The drawer (NARROW, the query style.css shows the Menu button under; a test keeps the two
//   equal): the button moves the rail into a modal <dialog> (showModal: a focus trap, Esc, the
//   rest of the page inert, style.css stops the page scrolling) and back when it closes; Close, a
//   tap on the backdrop, a window that is no longer NARROW or leaving the page (so Back from the
//   page cache does not show it open) closes it.
// - Row menus: `details.row-menu` (a row's "…" with its destructive actions, each opening the
//   form's own confirm) closes on a click outside it, on Esc (the focus back on its summary) and
//   when another opens.
// - The config file's notice (`#file-notice`, under the top bar): while the config file on disk
//   cannot be used, its line and, behind More, the reason, the file and what to do; after a save
//   replaced such a file, where it is kept (`kind` "replaced"); names in the file that are no setting
//   ("unknown"). Only `kind` "error" has the colour of an error. The words are the server's
//   (`fileNotice` of GET /v1/config, through PrismLive.onConfig). A live region, so the page is
//   touched only when the words change (the same answer again is not announced again), and then in
//   place: More stays open and keeps the focus.
// - Listeners: S.onSummary(fn) gets every summary the page shows (Home's dataset counts), the last
//   one at once when there is one.
// Pure part (globalThis.PrismShell, node-tested in tests/it/js_shell.rs): badges(summary) -> the
// text and spoken label of each badge, or null for none; short(n) the count a badge shows.
(function (root) {
  "use strict";

  // "940", "9.5k", "16k": a badge stays narrow; its spoken label has the exact count.
  function short(n) {
    if (n < 1000) return String(n);
    if (n < 10000) return (Math.floor(n / 100) / 10).toFixed(1).replace(/\.0$/, "") + "k";
    return Math.floor(n / 1000) + "k";
  }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }

  function badges(s) {
    var out = {review: null, refine: null, jobs: null};
    if (!s) return out;
    // Frames to review: the Review list's (frames_queued).
    if (s.counted && s.frames_queued > 0) {
      out.review = {text: short(s.frames_queued), label: plural(s.frames_queued, "frame", "frames") + " to review"};
    }
    var open = s.open_relabel_add ? s.open_relabel_add[0] + s.open_relabel_add[1] : 0;
    if (open > 0) out.refine = {text: short(open), label: plural(open, "suggestion", "suggestions") + " to answer"};
    var j = s.jobs || {};
    var parts = [["running", j.running], ["paused", j.paused], ["queued", j.queued]].filter(function (p) { return p[1] > 0; });
    if (parts.length) {
      out.jobs = {
        text: parts[0][0],
        label: parts.map(function (p, i) { return (i ? p[1] : plural(p[1], "job", "jobs")) + " " + p[0]; }).join(", ")
      };
    }
    return out;
  }

  var S = root.PrismShell = {badges: badges, short: short};
  if (typeof document === "undefined") return; // a node test: the pure part only

  // ---- badges ------------------------------------------------------------------------------------
  // Every summary this page gets (the rail's poll or train-area.js's) also goes to the listeners
  // of S.onSummary (Home's dataset counts): one poll per page, never a second one.
  var listeners = [], last = null;
  S.onSummary = function (fn) { listeners.push(fn); if (last) fn(last); };
  S.show = function (summary) {
    last = summary;
    listeners.forEach(function (fn) { fn(summary); });
    var b = badges(summary);
    Object.keys(b).forEach(function (key) {
      var slot = document.querySelector('[data-badge="' + key + '"]');
      if (!slot) return;
      PrismDom.clear(slot);
      slot.hidden = !b[key];
      if (!b[key]) return;
      slot.appendChild(PrismDom.el("span", null, b[key].text)).setAttribute("aria-hidden", "true");
      slot.appendChild(PrismDom.el("span", "sr-only", ", " + b[key].label));
    });
  };
  // Asks 5 s apart while the review folder's first count runs (`counted: false`), at most this
  // many in a row, then the 60 s period.
  var RECOUNT = 6, recount = RECOUNT;
  var poll = PrismPoll.create({
    period: 60000, max: 300000,
    run: function () {
      return PrismFetch.send("/v1/train/summary?rail=1", {cache: "no-store"}).then(function (a) {
        if (!a.ok || !a.body || !a.body.summary) throw new Error("HTTP " + a.status);
        S.show(a.body.summary);
        if (a.body.summary.counted) recount = RECOUNT;
        else if (recount > 0) { recount--; setTimeout(poll.kick, 5000); }
      });
    }
  });

  // ---- the config file's notice --------------------------------------------------------------------
  var noticeWords = "", noticeParts = null;
  function showFileNotice(j) {
    var box = document.getElementById("file-notice"), n = (j && j.fileNotice) || null;
    var words = n ? [n.line].concat(n.more).join("\n") : "";
    if (!box || words === noticeWords) return;
    noticeWords = words;
    box.hidden = !n;
    // The service runs with the file on disk, or a save replaced it: no error, another colour.
    box.className = "file-notice" + (n && n.kind !== "error" ? " replaced" : "");
    if (!n) { PrismDom.clear(box); noticeParts = null; return; }
    if (!noticeParts) {
      var d = PrismDom.el("details", "more-line"), s = PrismDom.el("summary"), word = PrismDom.el("span", "more-word", "More");
      noticeParts = {line: PrismDom.el("span"), more: PrismDom.el("div")};
      word.setAttribute("aria-hidden", "true");
      [noticeParts.line, word].forEach(function (e) { s.appendChild(e); });
      [s, noticeParts.more].forEach(function (e) { d.appendChild(e); });
      box.appendChild(d);
    }
    noticeParts.line.textContent = n.line + " ";
    PrismDom.clear(noticeParts.more);
    n.more.forEach(function (t) { noticeParts.more.appendChild(PrismDom.el("p", null, t)); });
  }
  PrismLive.onConfig(showFileNotice);

  // ---- the drawer ----------------------------------------------------------------------------------
  var NARROW = "(max-width: 900px), (max-height: 500px) and (orientation: landscape)";
  function drawer() {
    var dlg = document.getElementById("rail-drawer"), menu = document.getElementById("rail-menu");
    var rail = document.getElementById("rail"), slot = document.getElementById("rail-slot");
    if (!dlg || !menu || !rail || !slot || typeof dlg.showModal !== "function") return;
    menu.addEventListener("click", function () {
      dlg.appendChild(rail);
      dlg.showModal();
      menu.setAttribute("aria-expanded", "true");
    });
    dlg.addEventListener("close", function () {
      slot.appendChild(rail);
      menu.setAttribute("aria-expanded", "false");
    });
    // The backdrop is the dialog itself (its content fills only the drawer's part).
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
    window.addEventListener("pagehide", function () { if (dlg.open) dlg.close(); });
    var narrow = window.matchMedia ? window.matchMedia(NARROW) : null;
    var onChange = function () { if (!narrow.matches && dlg.open) dlg.close(); };
    if (narrow && narrow.addEventListener) narrow.addEventListener("change", onChange);
    else if (narrow && narrow.addListener) narrow.addListener(onChange);
  }

  // ---- row menus -----------------------------------------------------------------------------------
  function closeMenus(except) {
    document.querySelectorAll("details.row-menu[open]").forEach(function (d) { if (d !== except) d.open = false; });
  }
  document.addEventListener("click", function (e) {
    closeMenus(e.target.closest ? e.target.closest("details.row-menu") : null);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    var open = document.querySelector("details.row-menu[open]");
    if (!open) return;
    open.open = false;
    open.querySelector("summary").focus();
  });

  document.addEventListener("DOMContentLoaded", function () {
    drawer();
    if (!document.getElementById("train-strip")) poll.start();
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
