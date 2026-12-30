# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's private vulnerability reporting: open the
repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue
for a vulnerability.

Include the version (`blue-onyx-prism --version`), the OS, how the service is run (service, Docker, by
hand), whether `allowed_networks` or your own TLS certificate is set, and the steps to reproduce. Expect a first answer within about a
week; this is a one-person hobby project, with no formal response time.

## Supported versions

Only the latest release gets security fixes.

## Scope notes

The security model (docs/guides/network-and-accounts.md, *Signing in*, *HTTPS* and *Local network only*):

- **Local network only.** Every route, on both ports, answers loopback, private and link-local
  addresses only, plus the networks listed in `allowed_networks`; others are closed at accept or
  refused with 403. Forwarding headers can only refuse.
- **Plain HTTP (port 32168) is for Blue Iris**: the detection API, `/v1/status`,
  `/v1/status/updateavailable`, a minimal `/v1/config` and static files, unauthenticated by design
  (Blue Iris cannot sign in or speak TLS). Its images and detections are unencrypted, as with
  CodeProject.AI. Its answers name no internal error: the reason of a failure is in the log and on the
  signed-in pages. It accepts no credential and redirects browsers to HTTPS. Connections are limited in
  total and per address, with 64 kept for the server's own machine. A `GET /` that does not
  come from a browser page (Blue Iris's check that the AI server is online) gets a short JSON answer:
  the program's name and version, and the web UI's HTTPS address.
- **HTTPS (port 32169) is everything else**, behind a sign-in from every address: username and
  password accounts (all administrators; Argon2id, 15 to 128 characters, a blocklist), server-side
  sessions in `__Host-` cookies (`Secure`, `HttpOnly`, `SameSite=Strict`; 1 h idle, 12 h
  absolute), or the API token as `Authorization: Bearer` for scripts (a second, metrics-only
  token opens `GET /prometheus` and nothing else). Five wrong attempts a minute per address (an
  IPv6 /64 whose failures come from 4 or more addresses: 10 together), a doubling per-account
  wait after 10 that reaches 15 minutes at 20 in a row and never disables the account (on
  purpose, unlike NIST SP 800-63B-4's disabling at 100: a guesser cannot lock the owner out;
  device cookies let the owner skip the wait for 10 failures of their own), a bounded hashing
  pool of which one address holds all permits but one at most. CSRF: `Origin`/`Referer` must be
  the same `https://` origin and `same-site` requests are refused; DNS rebinding: admin routes,
  and any POST a browser sends to the detection API, are
  answered only under IP addresses, `localhost` and `allowed_hosts` names. The first account needs
  a one-time setup code that only the server's account can read.
- **The certificate is self-signed** unless you configure your own: compare its fingerprint
  (`blue-onyx-prism tls-fingerprint`) the first time. There is no HSTS, so the browser's warning can
  be clicked through.
- **Secrets** (password hashes, sessions, devices, the setup code, the API token, the metrics
  token, the TLS key) live in `<data root>/auth/`, readable by the service's account and
  administrators only; nothing logs or returns them.
- **Training checkpoints:** loading one can run code from it with the service's rights. Retry export
  therefore loads only files whose SHA-256 matches what this installation recorded when the run
  failed, in a list in the data folder, never in the training folder.
- **Commands run as administrator or root** never load a runtime library or start a tool (uv,
  Python) from a folder anyone but administrators and this account can change, the service's
  account included: such a run refuses (docs/guides/network-and-accounts.md, *Commands run as administrator or root*). That
  covers the console server run elevated too, and a container run as user 0; the Windows service
  executable is not checked, and a service running as its own account is not elevated. Such a
  run also swaps in no staged update or set-aside install, reads no compiled-model cache and
  (Windows) searches only system folders and the runtime and CUDA folders it checked for
  libraries named without a folder. Commands that load nothing (accounts, tokens, certificates,
  `service`, downloads) skip that check. What a command run without administrator rights loads is
  that account's own business: run it as the service's account. Limits: macOS ACL entries (`chmod +a`) are not read, only owner and mode
  bits; under `sudo`, folders above a runtime owned by the user who ran it are trusted, which
  matters when that user has only a narrow `sudo` rule.
- **Commands that write, run as root (Linux and macOS),** refuse when the config file, the data root, a
  folder they write to or anything above them belongs to an account other than root or the user who ran
  `sudo`: run them as the service's account. Only the owner counts, not the mode bits. Not asked in a
  container (`BOP_IN_CONTAINER=1`). `diagnostics` is asked too, because its zip holds the config file and the logs.
  As a second line, secrets and downloads are written without following links. The
  install scripts and packages do their work inside the data root as the service's account, after ending
  everything that runs as it.
- **Video import** downloads a URL with yt-dlp alone, without plugins or other programs, and refuses
  internal addresses for every connection. Behind a proxy only the proxy's own address is seen here: limit
  which sites it may reach there. A secret in the path of a URL is not recognised as one and is logged.
- **Known limits:** a web page under a foreign name can still read the open GET routes (`/v1/status`,
  `/v1/status/updateavailable`, `/v1/vision/custom/list`, the minimal `/v1/config`) through DNS rebinding;
  in a container the server cannot tell its own machine's clients from others that come through the bridge,
  so the connections kept for this machine do not help there, and where Docker hides client addresses
  all clients share one address's limit; HTTPS keeps none; several devices together can use up the plain
  HTTP connections that are not kept, which shuts out a Blue Iris on another machine, not one on the server; on Windows, elevated
  downloads (`fetch`, `download-models`, `setup-*`) still write pinned and hash-checked files by path into folders that
  the service's account can change; after a crash or a stop during training, the checkpoint is recorded at the next
  start with that training folder, so a file changed before then is trusted: let only people you
  trust write in the training folder; Docker Desktop, rootless Docker and the userland proxy hide client addresses
  (bind the published ports to loopback or a LAN address); a reverse proxy's clients share its
  address for the limits; cookies are per host, not per port, so another HTTPS service on the same
  host name could read the session cookie; a Windows firewall scope of `localSubnet` is narrower
  than the app's rule; link-local (`fe80::`) addresses and IPv4 aliases count one by one, so the
  per-address limit does not bound a guesser on the same link who changes addresses (the
  per-account wait does: 96 guesses a day while the count stays at 20 or more, about 20 more
  after each sign-in of the owner); the Windows installers (`scripts\install_service.ps1` for the
  release archive, `scripts\data_folder.ps1` for the MSI) check for junctions, symbolic links and
  hard links by path right before each permission write, not through the handle they write with,
  so an account that can still write in a folder could swap an entry for a link in the moment
  between the check and the write (the archive script stops every process of the service before
  it writes anything, and refuses an earlier install's folder rather than moving data out of it).
  A permission change does not reach a handle opened before it: a process that opened a file in
  the install dir or the data root for writing before the walk keeps writing through that handle
  after the DACL no longer allows it (which is why the script stops the service's processes
  first).
