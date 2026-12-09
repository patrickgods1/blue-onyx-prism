// The Jobs tab of the Train area: the live list at the top is train-area.js's own (every job still
// working, GET /v1/train/jobs); the history under it (the queue's jobs, busy ones first with their
// controls) is TrainArea.follow: live progress, the runs' charts and settings lines, the Log boxes,
// and the confirmations of Remove. A job action answers with this page under the history's filter
// (its forms post it): the address bar gets the filter back (train-area.js set it to the tab's
// address), so a reload, or the one a finished job makes, shows the same list.
(function () {
  "use strict";
  var card = document.getElementById("history");
  var query = card && card.dataset.query;
  if (query && location.pathname === "/train/jobs" && !location.search) {
    try { window.history.replaceState(null, "", location.pathname + query + location.hash); } catch (e) { /* stays */ }
  }
  TrainArea.follow();
})();
