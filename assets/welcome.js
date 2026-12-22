// Blue Onyx Prism: Home page (served from /static/; no inline scripts under the CSP).
// - Dataset counts: "to review" and "reviewed" come from the page's one summary poll (shell.js,
//   PrismShell.onSummary; GET /v1/train/summary), with the Train area's definitions: to review is
//   the Review list (`frames_queued`), reviewed `frames_reviewed` (src/server/train/mod.rs
//   Summary; train-area.js stripItems shows the same fields). Collected is the server's.
//   Pure part (globalThis.PrismHome, node-tested in tests/it/js_home.rs): counts(summary).
// - While a model loads or waits for a download, follow its state (and reload once it changes).
//   Rows are matched by `data-model`, never by position: the table may be sorted (sort.js).
(function (root) {
  "use strict";
  // The two review counts of a summary: {toReview, reviewed} (text), or {problem} when the folder
  // under review cannot be read; "…" while the first count runs (never a 0 that reads as done).
  function counts(s) {
    if (!s) return {toReview: "\u2026", reviewed: "\u2026"};
    if (s.folder_problem) return {problem: s.folder_problem};
    if (!s.counted) return {toReview: "\u2026", reviewed: "\u2026"};
    return {toReview: String(s.frames_queued), reviewed: String(s.frames_reviewed)};
  }
  root.PrismHome = {counts: counts};
  if (typeof document === "undefined") return; // a node test: the pure part only

  if (root.PrismShell && root.PrismShell.onSummary) root.PrismShell.onSummary(function (s) {
    var box = document.getElementById("home-dataset");
    if (!box) return;
    var c = counts(s), part = box.querySelector('[data-home="counts"]'), problem = box.querySelector('[data-home="problem"]');
    if (!part) return; // the dataset folder is not available: the page says so below
    part.hidden = !!c.problem; problem.hidden = !c.problem;
    if (c.problem) { problem.textContent = " \u00b7 " + c.problem; return; }
    box.querySelector('[data-home="to-review"]').textContent = c.toReview;
    box.querySelector('[data-home="reviewed"]').textContent = c.reviewed;
  });

  (function () {
    var rows = document.querySelectorAll("table.models tbody tr");
    var busy = Array.prototype.some.call(rows, function (r) { return r.className === "st-loading" || r.className === "st-wait"; });
    if (!busy) return;
    var poller = PrismPoll.create({period: 2000, run: function () {
      return PrismFetch.send("/v1/stats", {cache: "no-store"}).then(function (a) {
        if (!a.ok) throw new Error("HTTP " + a.status);
        return a.body;
      }).then(function (j) {
        var changed = false, byName = {};
        Array.prototype.forEach.call(rows, function (r) { byName[r.dataset.model] = r; });
        j.models.forEach(function (m) {
          var row = byName[m.name];
          if (!row) return;
          if (row.className !== "st-" + m.stateClass) changed = true;
          var d = row.querySelector(".detail");
          if (d && m.stateDetail) d.textContent = m.stateDetail;
        });
        // Reload where the user was (PrismLive keeps the scroll position across it).
        // A reload this poll makes, not the user: no activity (live.js).
        if (changed) { poller.stop(); PrismLive.reloadKeep(null, true); }
      });
    }});
    poller.start();
  })();
  // Pending restart badges follow the live config (another tab, Benchmark apply, the CLI).
  PrismLive.onConfig(function (j) {
    var byKey = {}; j.models.forEach(function (m) { byKey[m.key] = m; });
    document.querySelectorAll("table.models .pending-badge[data-key]").forEach(function (b) {
      // `data-key` is the server's `normalize_name` of the model, as `m.key` is.
      var m = byKey[b.dataset.key];
      var reasons = m ? m.reasons : ["removed from the config; still loaded"];
      b.hidden = !reasons.length; b.dataset.tip = reasons.join("; ");
    });
  });
  PrismFetch.send("/v1/status/updateavailable").then(a => { if (!a.ok) throw new Error("HTTP " + a.status); return a.body; }).then(u => {
    if (u.success && u.updateAvailable && u.latest) {
      const el = document.getElementById("update-hint");
      el.textContent = "Update available: " + u.latest.major + "." + u.latest.minor + "." + u.latest.patch;
      el.hidden = false;
    }
  }).catch(() => {});
})(typeof globalThis !== "undefined" ? globalThis : window);
