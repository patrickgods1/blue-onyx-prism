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
// - The settings file's notice (`#file-notice`, under the top bar): while the config file on disk
//   cannot be used, its line and, behind More, the reason, the file and what to do. The words are the
//   server's (`fileNotice` of GET /v1/config, through PrismLive.onConfig). An alert, so the page is
//   touched only when the words change: the same answer again is not announced again.
// - Listeners: S.onSummary(fn) gets every summary the page shows (Home's dataset counts), the last
//   one at once when there is one.
// Pure part (globalThis.PrismShell, node-tested in tests/it/js_shell.rs): badges(summary) -> the
// text and spoken label of each badge, or null for none; short(n) the count a badge shows;
// fileNotice(config) -> {line, more, key} or null for none; saveQuestion(config) -> what the Config
// page asks before a save that would replace a settings file the service cannot use, or null.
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

  // From a /v1/config answer; `key` is the same as long as the words are.
  function fileNotice(j) {
    var n = j && j.fileNotice;
    if (!n || !n.line) return null;
    var more = n.more || [];
    return {line: n.line, more: more, key: [n.line].concat(more).join("\n")};
  }
  // Only a file that a save replaces: with any other the save is refused and says why.
  function saveQuestion(j) {
    if (!fileNotice(j) || !j.fileNotice.saveReplaces) return null;
    return "The service cannot use the settings file as it is now. If this changes a setting, the file is replaced with the settings in use, without the edits made in the file. A copy of the file is kept beside it. Go on?";
  }

  var S = root.PrismShell = {badges: badges, short: short, fileNotice: fileNotice, saveQuestion: saveQuestion};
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

  // ---- the settings file's notice ------------------------------------------------------------------
  var noticeKey = null;
  function showFileNotice(j) {
    var box = document.getElementById("file-notice"), n = fileNotice(j), key = n && n.key;
    if (!box || key === noticeKey) return;
    noticeKey = key;
    box.hidden = !n;
    PrismDom.clear(box);
    if (!n) return;
    var d = PrismDom.el("details", "more-line"), s = PrismDom.el("summary", null, n.line + " ");
    var word = PrismDom.el("span", "more-word", "More");
    word.setAttribute("aria-hidden", "true");
    s.appendChild(word);
    d.appendChild(s);
    n.more.forEach(function (t) { d.appendChild(PrismDom.el("p", null, t)); });
    box.appendChild(d);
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
