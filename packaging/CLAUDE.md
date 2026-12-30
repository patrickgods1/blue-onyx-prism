# packaging: native installers and their smoke tests

Rules: `docs/ARCHITECTURE.md` "Packaging and services". Read it first.

- The MSI and the install scripts run as administrator: their path, link and ACL checks fail closed and must stay so.
  Most are checked only on Windows CI (`packaging.yml`, and `ci.yml`'s Windows build-test for the script tests):
  watch both on every change here.
- `docs/guides/install.md` "Linux service (systemd)" and "macOS service (launchd)": CI runs the first `sh`
  block of each as it is there (`release/archive-smoke-test.sh`).
- Uninstall keeps data unless asked. Upgrading from 0.2.0 or earlier: `README.md#upgrading-from-020-or-earlier`
  (linked from installed scripts, a permanent anchor); archive upgrades: `docs/guides/install.md`.
