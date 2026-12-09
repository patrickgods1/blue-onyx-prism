// Blue Onyx Prism: Logs page (served from /static/; no inline scripts under the CSP).
(function () {
  var view = document.getElementById("logview"), status = document.getElementById("log-status");
  var showLevel = document.getElementById("show-level"), search = document.getElementById("search");
  var follow = document.getElementById("follow"), followNote = document.getElementById("follow-note"), pauseBtn = document.getElementById("pause");
  var RANK = {ERROR: 1, WARN: 2, INFO: 3, DEBUG: 4, TRACE: 5};
  var entries = [], cursor = 0, paused = false, MAX = parseInt(view.dataset.capacity, 10) || 2000;
  var empty = document.getElementById("log-empty"), answered = false, truncated = false;
  // What the Show filter keeps, for "No <these> in the last N events".
  var KEPT = {trace: "events", debug: "debug, info, warnings or errors", info: "info, warnings or errors", warn: "warnings or errors", error: "errors"};
  function line(e) {
    return e.ts + " " + e.level.padStart(5) + " " + e.target + ": " + e.message;
  }
  function visible(e) {
    if (RANK[e.level] > RANK[showLevel.value.toUpperCase()]) return false;
    var q = search.value.trim().toLowerCase();
    return !q || line(e).toLowerCase().indexOf(q) >= 0;
  }
  // The count ("N of M events" while the filter hides some) and, when it hides all, why the view
  // is empty, worded from the filter.
  function counted() {
    var shown = entries.filter(visible).length, q = search.value.trim();
    var none = entries.length > 0 && shown === 0;
    empty.hidden = !none;
    if (none) empty.textContent = "No " + (KEPT[showLevel.value] || "events") + (q ? " matching \u201c" + q + "\u201d" : "") + " in the last " + PrismFmt.plural(entries.length, "event") + ".";
    return (shown < entries.length ? shown + " of " : "") + PrismFmt.plural(entries.length, "event") + (truncated ? " (older events were dropped)" : "");
  }
  function row(e) {
    var d = document.createElement("div");
    d.className = "logline lv-" + e.level.toLowerCase();
    d.dataset.seq = e.seq;
    var ts = document.createElement("span"); ts.className = "ts"; ts.textContent = e.ts.replace("T", " ").replace("Z", "");
    var lv = document.createElement("span"); lv.className = "lv"; lv.textContent = e.level;
    var tg = document.createElement("span"); tg.className = "tg"; tg.textContent = e.target;
    var msg = document.createElement("span"); msg.className = "msg"; msg.textContent = e.message;
    d.append(ts, " ", lv, " ", tg, " ", msg);
    return d;
  }
  function atBottom() { return view.scrollHeight - view.scrollTop - view.clientHeight < 40; }
  // Our own scrolls to the end set `ownScroll` so the scroll handler below does not read them as
  // the user leaving the bottom; it is cleared after the frame that carries the scroll event.
  var ownScroll = false, noteTimer = null;
  function toBottom() {
    ownScroll = true;
    view.scrollTop = view.scrollHeight;
    requestAnimationFrame(function () { ownScroll = false; });
  }
  function note(text) {
    followNote.textContent = text;
    clearTimeout(noteTimer);
    noteTimer = setTimeout(function () { followNote.textContent = ""; }, 4000);
  }
  function rerender() {
    var frag = document.createDocumentFragment();
    entries.filter(visible).forEach(function (e) { frag.appendChild(row(e)); });
    view.replaceChildren(frag);
    if (answered) status.textContent = counted();
    if (follow.checked) toBottom();
  }
  function append(list) {
    var stick = follow.checked || atBottom();
    list.forEach(function (e) { if (visible(e)) view.appendChild(row(e)); });
    var extra = view.children.length - MAX;
    for (var i = 0; i < extra; i++) view.removeChild(view.firstChild);
    if (stick && follow.checked) toBottom();
  }
  function poll() {
    return PrismFetch.send("/v1/logs?after=" + cursor, {cache: "no-store"}).then(function (a) {
      if (!a.ok) throw new Error("HTTP " + a.status);
      return a.body;
    }).then(function (j) {
      if (j.last < cursor) { entries = []; cursor = 0; rerender(); return; } // process restarted
      if (j.entries.length) {
        entries = entries.concat(j.entries);
        if (entries.length > MAX) entries = entries.slice(entries.length - MAX);
        append(j.entries);
      }
      cursor = j.last;
      answered = !!j.success; truncated = !!j.truncated;
      status.textContent = j.success ? counted() : j.message + (j.truncated ? " (older events were dropped)" : "");
    }).catch(function (e) {
      status.textContent = "server not answering" + (e && /^HTTP /.test(e.message) ? " (" + e.message + ")" : "");
      throw e; // the poller backs off
    });
  }
  var poller = PrismPoll.create({run: poll, period: 2000});
  showLevel.addEventListener("change", rerender);
  search.addEventListener("input", rerender);
  follow.addEventListener("change", function () { if (follow.checked) toBottom(); });
  // Scrolling up to read stops Follow (the next poll would snap back); returning to the end resumes it.
  view.addEventListener("scroll", function () {
    if (ownScroll) return;
    if (!atBottom() && follow.checked) {
      follow.checked = false;
      note("Follow is off while you read; scroll to the end to resume.");
    } else if (atBottom() && !follow.checked) {
      follow.checked = true;
      note("Following new events.");
    }
  });
  pauseBtn.addEventListener("click", function () {
    paused = !paused;
    pauseBtn.textContent = paused ? "Resume" : "Pause";
    if (paused) poller.stop(); else poller.start();
  });
  function text() { return entries.filter(visible).map(line).join("\n") + "\n"; }
  document.getElementById("copy").addEventListener("click", function () {
    var t = text();
    (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(function () {
      status.textContent = "copied " + entries.filter(visible).length + " lines";
    }, function () {
      var ta = document.createElement("textarea"); ta.value = t; ta.readOnly = true; ta.setAttribute("inputmode", "none"); document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); status.textContent = "copied"; } catch (e) { status.textContent = "copy failed"; }
      ta.remove();
    });
  });
  document.getElementById("download").addEventListener("click", function () {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text()], {type: "text/plain"}));
    a.download = "blue_onyx_prism_" + PrismTime.stamp(Date.now()) + ".txt";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  });
  document.getElementById("level-form").addEventListener("submit", function (e) {
    e.preventDefault();
    var msg = document.getElementById("level-msg");
    var body = new URLSearchParams({level: document.getElementById("server-level").value});
    PrismFetch.send("/v1/logs/level", {method: "POST", body: body})
      .then(function (a) { if (!a.body) throw new Error("HTTP " + a.status); return a.body; })
      .then(function (j) { PrismDom.say(msg, j.success ? "muted" : "error", j.message); })
      .catch(function (ex) { msg.textContent = "failed: " + ex; });
  });
  poller.start();
})();
