// Blue Onyx Prism: the colour theme, Auto / Light / Dark (served from /static/; ES5, no build step,
// no inline scripts under the CSP). base.html loads it blocking in <head>, after the theme-color
// and color-scheme metas and before the stylesheet, so a page paints in its theme from the first
// frame: it sets `<html data-theme="light|dark">` (style.css keys its one dark token block on it),
// the color-scheme meta (native controls and the blank page before the stylesheet) and both
// theme-color metas (the browser's bar).
// - The choice is localStorage `prism.theme`: "light", "dark", anything else Auto. A sign-out keeps
//   it (POST /logout sends `Clear-Site-Data: "cache"` only). Without storage it lasts the page.
// - Auto follows the system's prefers-color-scheme, also when it changes while the page is open.
// - The theme-color metas each carry one theme's colour (their `media` says which); the page's
//   theme sets both to its own, so the bar matches the page whatever the system says.
// - The switch: the `input[name="theme"]` radios (the rail's), shown, checked and wired once the
//   page is up; another tab's choice applies here too (the storage event).
// Pure part (globalThis.PrismTheme, node-tested in tests/it/js_theme.rs): choice(stored) is the
// choice a stored value means; resolve(choice, systemDark) the theme it shows, "light" or "dark".
(function (root) {
  "use strict";
  var KEY = "prism.theme";
  function choice(v) { return v === "light" || v === "dark" ? v : "auto"; }
  function resolve(c, systemDark) {
    c = choice(c);
    return c === "auto" ? (systemDark ? "dark" : "light") : c;
  }
  var T = root.PrismTheme = {choice: choice, resolve: resolve};
  if (typeof document === "undefined") return; // a node test: the pure part only

  var mq = root.matchMedia ? root.matchMedia("(prefers-color-scheme: dark)") : null;
  function stored() {
    try { return choice(root.localStorage.getItem(KEY)); } catch (e) { return "auto"; }
  }
  var picked = stored();
  var scheme = document.querySelector('meta[name="color-scheme"]');
  var metas = Array.prototype.slice.call(document.querySelectorAll('meta[name="theme-color"]'));
  var colours = {};
  metas.forEach(function (m) { colours[/dark/.test(m.media) ? "dark" : "light"] = m.content; });
  function apply() {
    var t = resolve(picked, !!(mq && mq.matches));
    document.documentElement.setAttribute("data-theme", t);
    if (scheme) scheme.content = t;
    metas.forEach(function (m) { if (colours[t]) m.content = colours[t]; });
    radios().forEach(function (r) { r.checked = r.value === picked; });
  }
  function radios() { return Array.prototype.slice.call(document.querySelectorAll('input[name="theme"]')); }
  apply();
  if (mq && mq.addEventListener) mq.addEventListener("change", apply);
  else if (mq && mq.addListener) mq.addListener(apply);
  root.addEventListener("storage", function (e) {
    if (e.key === KEY || e.key === null) { picked = stored(); apply(); }
  });
  T.set = function (c) {
    picked = choice(c);
    try { root.localStorage.setItem(KEY, picked); } catch (e) { /* no storage: this page only */ }
    apply();
  };
  document.addEventListener("DOMContentLoaded", function () {
    radios().forEach(function (r) {
      r.addEventListener("change", function () { if (r.checked) T.set(r.value); });
      var box = r.closest("[data-theme-switch]");
      if (box) box.hidden = false;
    });
    apply();
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
