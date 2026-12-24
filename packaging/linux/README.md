# Linux packages (.deb / .rpm)

Installs the service like `scripts/install_systemd.sh`: binaries `blue-onyx-prism` and
`blue-onyx-prism-benchmark` (plus LICENSE, THIRD_PARTY_LICENSES.md, README.md and `scripts/`, which
also holds the by-hand training scripts; the README is the copy `build.sh` writes to
`packaging/linux/build/README.md`, its links pinned to the version's tag by
`scripts/docs/pin_readme.py`) in
`/opt/blue-onyx-prism/` (root-owned), data and config in `/var/lib/blue-onyx-prism/`, system user
`blueonyx` (groups `render`, `video`), unit `/usr/lib/systemd/system/blue-onyx-prism.service`
enabled and started. OpenVINO / ONNX Runtime are not bundled: the service downloads them on first
start into `download_dir` (the seeded config sets `download_dir` and `cache_dir` only).

After install, open `https://<this machine>:32169/` (the web UI, self-signed certificate) and create
the first account with the one-time code
`sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json setup-code`
prints (with `tls-fingerprint` instead to compare the certificate). Blue Iris uses port 32168,
plain HTTP, with no account.

Build (after `cargo build --release --locked --bins --target T`):

    packaging/linux/build.sh x86_64-unknown-linux-gnu dist/

Smoke test (Ubuntu with sudo + systemd): `packaging/linux/smoke-test.sh dist/*.deb dist/*.rpm`.
`packaging/linux/test-scriptlets.sh` runs the maintainer scripts' decisions against a temp folder with
stubbed system commands: no root, no package, any OS with bash. Links, hard links and owners are real there;
it needs a user with a second group (or root) to make a file "of another account".

Files:

- `build.sh` generates the unit from `deploy/blue-onyx-prism.service` (into the git-ignored
  `build/`, same substitution as `install_systemd.sh`), installs the pinned `cargo-deb` /
  `cargo-generate-rpm` if missing and runs them. Metadata is in `Cargo.toml`
  (`[package.metadata.deb]`, `[package.metadata.generate-rpm]`).
- `blue-onyx-prism.sysusers` -> `/usr/lib/sysusers.d/`; the scriptlet runs `systemd-sysusers`, with
  `useradd` as fallback.
- `pkg-scriptlet.sh` -> `/opt/blue-onyx-prism/scripts/pkg_scriptlet.sh`: the one implementation of
  post-install / post-upgrade / pre-remove, built on `scripts/systemd_common.sh` (also used by
  `install_systemd.sh`), which sources `scripts/install_common.sh` (the config migration and the
  printed addresses, shared with the macOS flows; both are installed beside it). `debian/{preinst,postinst,prerm,postrm}` and `rpm/*.sh` are thin wrappers.
- No `systemd-units` in cargo-deb: the scriptlet does enable/start itself, so nothing is handled
  twice (`#DEBHELPER#` stays in the scripts but expands to nothing).

Behavior: config is never overwritten; install enables and starts, upgrade only starts again what
was up, so a unit the admin stopped or disabled stays so; removal stops and disables (not on upgrade).

`apt remove` and `dnf remove` delete `/opt/blue-onyx-prism`, with what the program created there, and
keep `/var/lib/blue-onyx-prism` (config, models, dataset, reviewed labels, training runs) and the
user for a reinstall, and both say so. `apt purge` deletes those too, like
`uninstall_systemd.sh --purge`. RPM has no purge, so the erase prints the commands:
`sudo rm -rf /var/lib/blue-onyx-prism && sudo userdel blueonyx`. An RPM of 0.2.0 or older deleted the
data on an erase, and an installed package erases by its own scripts: upgrade first.

A reinstall over kept data works like a first install, and `apt` needs help for it: `apt remove` leaves
the package in dpkg's config-files state, so the postinst gets the old version as on an upgrade,
though the unit was disabled. `debian/preinst` sees `install <old-version>` and leaves
`/opt/blue-onyx-prism/.reinstall` for the postinst. A kept data root of another `blueonyx` is handed over
([What the install does in the data root](#what-the-install-does-in-the-data-root)).

Binaries: `check-glibc.sh` fails a build whose binaries need a newer `GLIBC_` symbol than
`glibc-floor` (2.34: RHEL 9, the oldest system the installer table in `docs/guides/install.md` names; the build runner,
Ubuntu 22.04, has 2.35). Raise the floor only together with that table.

`../upgrade-test.sh` (packaging.yml) installs a published `.deb` (the latest release, then 0.2.0), seeds a
config edit, a reviewed label file (root-owned), a frame and a training `runs.json`, upgrades to the new
package and checks the service, one detection and that all of it is unchanged. Then the published `.rpm` in a
Fedora container (`rpm-upgrade-test.sh`), where no systemd runs: the files, the data and what the scriptlets
ask of `systemctl`, a stand-in there, but not the running service.

`../release/archive-smoke-test.sh` installs the service from the release archive with the commands of
`docs/guides/install.md` "Linux service (systemd)", updates it, uninstalls it and purges it. The tests share
`../unix-test-lib.sh`.

`smoke-test.sh` checks all of this, the RPM in a Fedora container, including a reinstall with another
uid and with links to root's files planted in the data, and searches the filesystem for leftovers (names and files
owned by the deleted user).
Scriptlets skip `systemctl` when systemd is not running (containers, chroots).

## What the install does in the data root

`/var/lib/blue-onyx-prism` belongs to `blueonyx`, which can put any link in it, so the order is fixed
(`scripts/systemd_common.sh` and `scripts/install_common.sh`, the same for `install_systemd.sh`):

1. `bop_stop_service` stops the unit and the pre-rename one, then ends every other process of `blueonyx`
   (`SIGTERM`, after 10 s `SIGKILL`), found in `/proc`. Only processes of the installer's own PID namespace and
   root folder: a container, or the host seen from a chroot, may use the same numeric uid for another account.
   Removing the package does the same, so a purge finds nothing running.
2. `bop_own_tree` looks for anything in the data root (the folder itself or a file deep inside) whose owner or
   group is not the current `blueonyx`: the user was deleted by hand and made again, the folder came from a
   backup, a file was copied in with `sudo cp`. If there is one, everything that differs is given to
   `blueonyx`. No link is followed. A file with several names (hard links) is changed only when all of them are
   in the data root, as the frames are that training links into `training/exports`; one with a name
   outside keeps its owner, and the warning gives their number and up to five names. When something still runs as
   the system account (an id below 1000) that the files belong to, it is not ended: the files keep their owner, and
   the warning names its pid. This runs before
   `install -d` corrects the top folder, which would hide the mismatch from `StateDirectory=` as well.
3. Everything else in there (`models`, `cache`, the config and its mode, the archive's models) is made and
   changed as `blueonyx`, through `setsid` (off the administrator's terminal) and `runuser`. `models` or `cache` may be a link to another disk.
4. An upgrade starts the unit again only when it was active, starting, or waiting to be restarted after a crash;
   a script that fails half-way does the same.

A folder or file that cannot be used is a warning. It never fails the package.

Where something is missing, as in a package build, a container or a chroot:

| Missing | What happens |
|---|---|
| systemd | No unit is stopped or started. The processes of `blueonyx` are still ended. |
| `/proc` | Nothing is ended. Files of another owner keep it, with a warning; without such files nothing is printed. |
| The installer's root folder, for a process of that uid (it has another) | That process is not ended, the others are. Files of another owner keep it, with a warning. |
| `runuser` or `setsid` (both packages require `util-linux`) | The data root is made, nothing in it: the warning says so and the service makes what it needs at its first start. `install_systemd.sh` refuses before it changes anything. |
