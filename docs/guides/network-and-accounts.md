# HTTPS, network access and accounts

Who can reach Blue Onyx Prism and how: the two listeners (plain HTTP for Blue Iris, HTTPS for people), the
certificate, the local-network rule, who may call the detection API, accounts and signing in, and the
command line's rules when run as administrator or root. This is the service's security boundary; read it
before you open the service to another machine, a phone, a VPN or a reverse proxy.

## Quick path

1. Open `https://<server address>:32169/` and check the certificate's fingerprint against
   `blue-onyx-prism tls-fingerprint` on the server ([Trusting the certificate](#trusting-the-certificate)).
2. Create the first account: `blue-onyx-prism setup-code` on the server, then `/setup` in the browser
   ([The first start](#the-first-start)).
3. Blue Iris on another machine: set `detection_clients` in the config file
   ([Detection clients](#detection-clients)).
4. A client on another network that is yours alone (a VPN, a subnet behind a router): add its line to
   `allowed_networks`; never a default gateway's line unless the router itself should be served
   ([Local network only](#local-network-only)).
5. Scripts and Prometheus: `blue-onyx-prism admin-token` or `admin-token --metrics`
   ([The API token, for scripts](#the-api-token-for-scripts)).
6. More people: the Config page's **Accounts** tab ([Accounts](#accounts)).

## HTTPS

The service listens twice: plain HTTP on `port` (32168, Blue Iris and the detection API, which cannot
speak TLS) and HTTPS on `https_port` (32169, the web UI). The plain port serves Blue Iris's routes only
(and answers its online check, `GET /`, with a short JSON line naming the HTTPS address) and sends
browsers to HTTPS ([Signing in](#signing-in)).

HTTP never waits for HTTPS: if the HTTPS port is taken or its certificate does not load, the log says why
(and what holds the port), HTTP keeps serving, and HTTPS is tried again every 30 s. The start-up log names
the address and the certificate's fingerprint:
`HTTPS on https://localhost:32169/ (certificate SHA-256 AB:CD:...)`.

### Trusting the certificate

- **Check the fingerprint once.** The browser warns about a certificate no authority signed. Before
  accepting it, compare the SHA-256 fingerprint it shows (certificate details) with the one the server
  prints: `blue-onyx-prism tls-fingerprint` ([the whole line for your
  system](troubleshooting.md#config-file-log-and-commands-on-each-system)), which also lists the
  `https://<address>:32169/` URLs. A match means you reached
  this server and nothing in between.
- **The certificate** is self-signed, made on the first start and kept in `<data root>/auth/tls/`
  (`cert.pem`, `key.pem`; the `auth` folder is readable by the service's account and administrators
  only: mode 0700/0600 on Unix, a protected ACL without Users on Windows). ECDSA P-256, valid two years,
  for `localhost`, `127.0.0.1`, `::1`, the computer's name and `<name>.local`, and the addresses the
  machine had then.
  - It stays the same across restarts and address changes, so the browser asks once.
  - It is renewed by itself 30 days before it ends (the log says so from 60 days).
  - A damaged pair is replaced with a warning.
- **A new certificate.** `blue-onyx-prism tls-regenerate` makes a new certificate (after a rename, say,
  so the new name is in it); a running service switches to it within seconds, and browsers ask once more.
- **Your own certificate:** set `tls_cert_path` and `tls_key_path` in the config file (PEM; for example
  from your own CA, or a public one for a name that points at this machine) and
  [restart the service](install.md#controlling-the-service) or the program (**Restart server** does not
  apply them).
  - The files are used as given and never written; `tls-regenerate` refuses to run.
  - A changed file is picked up without a restart.
  - If the pair does not load, HTTPS stays down with the reason in the log (HTTP keeps working) and the
    files are read again every 30 s.
  - The Config page shows the path but cannot change it.

### Connections, uploads and browser headers

- TLS 1.2 and 1.3, HTTP/1.1, no client certificates. No HSTS: with a self-signed certificate it would
  make the warning impossible to click through.
- **Connection limits.** A connection past a limit is closed at once.
  - HTTPS keeps at most 256 connections open, and 32 per address (an IPv6 client counts by its /64).
  - HTTP keeps at least 256 and grows with the detection in-flight cap, up to 2048. 64 of them are kept
    for this machine itself (loopback and its own addresses), so other hosts cannot shut out a Blue Iris
    on the server.
  - On HTTP a client that `detection_clients` allows may hold 16 connections more than the in-flight cap (at
    least 32), so a busy Blue Iris gets the detection API's own 503 rather than a closed connection. Any
    other address may hold 32. No address holds more than half of what is not kept for this machine.
  - The HTTP total also stays within the process's open-file limit (`ulimit -n`): the limit minus 512, but
    never under 256. The installed services set 4096, which fits the whole 2048. A container or a copy you
    start by hand has the limit of its shell or runtime; 1024 gives 512 connections.
- **Time limits.** A TLS handshake has 10 s. A client that takes no data for 30 s while an answer is being
  sent is disconnected, and a web UI request body that sends nothing for 30 s is ended (the detection API
  keeps its 10 s upload deadline).
- **Detection limits.**
  - Uploads being received hold at most 1 GiB in all (every byte the parser buffers counts, part headers
    included; past it the answer is 503 `upload_budget`).
  - Decoded frames kept after preprocessing (for `save_image_path`, `night_model` or `verify`) hold at
    most 1 GiB in all too; a frame past it is still answered, only without its saved image, night model or
    verifier check (a warning in the log says so). Under heavy 4K load this shared 1 GiB can run out, so
    night routing, verify and image saving may skip some frames (each is still answered; the log warns,
    throttled).
  - When two or more clients send detections at once, each gets a fair share of the in-flight and
    upload-read slots (503 `fair_share` past it): the last free slot is kept for a client that was
    refused in the last 10 s, and a client busy only with what it already holds reserves nothing. One
    client alone, a Blue Iris sending every camera, can use them all.
  - A client is one address, except that every loopback address counts as one client and an IPv6
    address counts by its /64 (so every SLAAC address of one host is one client, and so is every host of
    that /64).
- **Browser headers.** Every answer carries `Cross-Origin-Resource-Policy: same-origin` (no other site
  embeds one), `X-Frame-Options: DENY`, `nosniff` and `Referrer-Policy: same-origin`; pages add a
  Content-Security-Policy (scripts and styles from `/static/` only, no `<base>`, no plugins) and
  `Cross-Origin-Opener-Policy: same-origin`. Signed-in answers are `Cache-Control: no-store` unless they
  set their own policy (frames keep a short private cache), and **Sign out** also asks the browser to
  clear its cache of this site (`Clear-Site-Data: "cache"`).

## Signing in

Every page and admin action is on the HTTPS port and needs a signed-in session or the API token. The web
UI has username-and-password accounts, all of them administrators ([Accounts](#accounts)).

### What answers where

Every client first passes the local-network rule; then plain HTTP serves only Blue Iris's open routes and
HTTPS serves every page and admin action to a signed-in session or the API token, and the open routes as
plain HTTP does:

```mermaid
flowchart LR
  accTitle: The two listeners
  accDescr: A client first passes the local-network rule. Plain HTTP on port 32168 serves the open routes with no login, the detection API only to detection_clients, answers a non-browser GET of / (Blue Iris's online check) with JSON, redirects a browser's GET elsewhere to HTTPS (503 while HTTPS is down) and refuses everything else with 403. HTTPS on port 32169 serves every page and admin action to a signed-in session or the API token, and the open routes too.
  C["Client"] --> N{"Local network rule"}
  N -- "outside" --> X["Closed at accept, or 403"]
  N --> P["Plain HTTP, port 32168"]
  N --> S["HTTPS, port 32169"]
  P --> O["Open routes: status, minimal config, static files, icons"]
  P --> D{"detection_clients"}
  D --> V["Detection API, /v1/vision/*"]
  P -- "non-browser GET /" --> B["200 JSON naming the HTTPS address (Blue Iris's online check)"]
  P -- "browser GET of anything else" --> R["308 to the HTTPS port (503 while HTTPS is down)"]
  P -- "any other request" --> F["403 JSON"]
  S --> O
  S --> D
  S --> L{"Session cookie or API token"}
  L --> A["Pages, admin actions, /v1/stats, /prometheus, /v1/devices"]
```

Blue Iris may run on another machine, so the service listens on every interface by default
(`bind_address` `0.0.0.0`, plus `[::1]` for `localhost`), and answers the local network only
([Local network only](#local-network-only)).

- **Plain HTTP, port 32168, is for Blue Iris.** The detection API (`/v1/vision/*`, for
  `detection_clients` only: [Detection clients](#detection-clients)), `/v1/status`,
  `/v1/status/updateavailable`, the minimal `/v1/config`, the static files and the icons
  (`/favicon.ico`, `/apple-touch-icon.png`) answer there with no login, for every client of the local
  network (Blue Iris can neither sign in nor speak HTTPS).
  - Anything else: a browser's GET is redirected (308) to the same page on the HTTPS port under the
    address it used (**503** while the HTTPS listener is down); other requests get **403** with JSON
    naming the HTTPS address.
  - No credential is accepted there: a request with `Authorization` gets **403** on every path, the
    detection API included, before anything is compared (a token sent over plain HTTP is readable on the
    network; Blue Iris sends none).
- **The open routes refuse other sites' browsers.** A browser's POST to the detection API (either port)
  is refused with **403** when the browser marks it `Sec-Fetch-Site: cross-site` or its `Origin` is not
  this server's own host and port (`Origin: null` included), so a web page on another site cannot make a
  visitor's browser feed images to the models, the dataset or the saved images. Blue Iris, `curl` and
  scripts send neither header and are not affected, nor are this server's own pages.
- **HTTPS, port 32169, is everything else**: every page and admin action, and `/`, `/v1/stats`,
  `/prometheus` and `/v1/devices`, with a signed-in session or the API token, from every address alike
  (this machine is no exception). The open routes answer there too.
- To keep everything on this machine (Blue Iris on the same PC), set `"bind_address": "127.0.0.1"` (or
  `--bind-address 127.0.0.1`); it applies when the process restarts.

### The first start

While no account exists the service makes a one-time setup code and logs
`no web UI accounts yet: open https://localhost:32169/setup ...` with the command that prints the code (the
code itself is never logged).

1. Print the code with `blue-onyx-prism setup-code` on the server. The easiest way: open
   `https://<server address>:32169/`, which shows the whole command for this install with a Copy button and says how
   to run it. The same lines by system: [Config file, log and commands on each
   system](troubleshooting.md#config-file-log-and-commands-on-each-system). The command prints the code, the HTTPS addresses and the
   certificate's fingerprint.
2. Open `https://<server address>:32169/` in a browser (`http://...:32168/` sends you there), open the
   certificate's details, compare the SHA-256 fingerprint the browser shows with the one printed on the
   server, and accept it once. Only the server's output counts: no page (the setup page included) shows a
   fingerprint, since a page put in between would show its own.
3. The browser lands on `/setup`: type the code, a username and a password twice. That creates the first
   account and signs you in; `/setup` closes for good once an account exists. (Or create it on the server
   with `blue-onyx-prism user add NAME`.) More accounts, your password and *Sign out everywhere*: the
   Config page's **Accounts** card ([Accounts](#accounts)).

### Sessions

A sign-in sets `__Host-bop_session` (`Secure`, `HttpOnly`, `SameSite=Strict`, a new random id every
time) and `__Host-bop_device`. The session ends:

- after an hour without use (a page polling on its own, or a reload it makes, does not count, so a tab
  left open signs out);
- after 12 hours in any case;
- on **Sign out** (it ends on the server, not only in the browser);
- when the password is reset or the account removed.

Sessions survive a restart of the service.

### Wrong passwords

Every refusal reads "Wrong username or password." Names without an account get the same answers. A
forgotten password: `blue-onyx-prism user reset-password NAME` on the server.

- **Per address.** Five wrong attempts a minute from one address answer **429** with `Retry-After`, the
  right password included.
  - An IPv6 host can use any address of its /64, so once wrong attempts come from 4 or more addresses of
    one /64, that /64 may make 10 a minute together (16 at most, whatever the order); one address alone is
    limited by itself only, and link-local addresses (`fe80::`) always count one by one.
  - The per-address limit does not stop a guesser on the same link who changes addresses (link-local
    `fe80::` addresses, or IPv4 aliases, count one by one): for that the account's wait is the bound.
- **Per account.** An account waits 1 s after 10 wrong passwords in a row, doubling up to 15 minutes from
  20 in a row on (96 guesses a day while the count stays there; the owner's sign-in resets it, which gives
  a guesser about 20 quicker guesses again), and is never disabled; `blue-onyx-prism user unlock NAME`
  clears the wait.
- **In flight.** Attempts still being checked count as failures already, so guesses sent at once from
  many addresses are judged as if one at a time.
- **A browser that signed in before.** A browser that signed in to that account before (its device
  cookie) skips the account's wait until that browser itself has sent 10 wrong passwords (counted on the
  server, attempts in flight included); then it waits like everyone. It never skips the per-address limit.
- **Hashing slots.** One address checks at most all password-hashing slots but one at a time; one more of
  it (a double-click, a second tab) waits for its turn up to 2 seconds, then answers **503**, try again.
  So one address cannot keep everyone else from signing in (a machine with one hashing slot, 3 physical
  cores or fewer, has none to spare).

### The API token, for scripts

256 random bits in `<data root>/auth/admin-token` (the private `auth`
folder), made at the first start.

- `blue-onyx-prism admin-token [--rotate] [--config <file>]` prints it (stdout holds nothing else);
  `--rotate`, or *Rotate token* on the Config page's Accounts tab in a browser on the server itself,
  replaces it at once. With `bind_address` set to one network address only the command does.
- Send it as `Authorization: Bearer <token>` to the HTTPS port; it opens every page and API a signed-in
  account does.
- Wrong tokens are limited per address, five a minute (counted apart from passwords, so a misconfigured
  scraper does not block a person's sign-in, and never by /64: one wrong scraper does not block a correct
  one beside it).
- The certificate is self-signed: give the client `<data root>/auth/tls/cert.pem` (copied from the
  server; `tls-fingerprint` names it) rather than turning verification off.

### The metrics token, for Prometheus

`blue-onyx-prism admin-token --metrics [--rotate] [--config <file>]` prints a second token (made by its
first run, never at start) kept in `<data root>/auth/metrics-token`, with the same rules. It opens
`GET /prometheus` and nothing else: sent anywhere else it is refused as a wrong token (and counted as
one). A scraper's config then holds no credential that can change the server. The API token works on
`/prometheus` too.

```sh
TOKEN=$(blue-onyx-prism admin-token --metrics)
curl --cacert cert.pem -H "Authorization: Bearer $TOKEN" https://localhost:32169/prometheus
```

```yaml
scrape_configs:
  - job_name: blue-onyx-prism
    scheme: https
    metrics_path: /prometheus
    authorization:
      credentials_file: /etc/prometheus/blue-onyx-prism.token   # admin-token --metrics
    tls_config:
      ca_file: /etc/prometheus/blue-onyx-prism.pem   # cert.pem of the server
      # insecure_skip_verify: true accepts any certificate, so whoever answers on that address
      # gets the token: only on a network you trust, never instead of ca_file by habit.
    static_configs:
      - targets: ["192.168.1.10:32169"]
```

The certificate names `localhost`, `127.0.0.1`, `::1`, the computer's name and the addresses it had when
it was made; a target under another address needs `tls_config.server_name` set to one of them (or a
`tls-regenerate`).

### Other sites, host names and proxies

- **Cross-site requests (CSRF).** A web page on another site cannot drive the admin actions through your
  browser: the session cookie is `SameSite=Strict`, and a request that changes something (POST, PUT,
  PATCH, DELETE) is also refused with 403 when:
  - the browser marks it `Sec-Fetch-Site: cross-site` or `same-site` (a plain-HTTP page of the same host
    is same-site, and anyone on the LAN can inject into plain HTTP), or
  - its `Origin` (else `Referer`) is not `https://` and the request's own host:port (`Origin: null` counts
    as foreign).

  Requests with none of these headers are allowed, so `curl` and scripts keep working; browsers always
  send `Origin` on cross-origin POSTs. `/login`, `/logout` and `/setup` are checked the same way.
- **DNS rebinding.** A web page can point a DNS name of its own at this server; then `Origin` matches
  `Host` and the check above does not help. Every admin and sign-in route therefore answers only under an
  IP address, `localhost`, or a name you list in `allowed_hosts`; any other `Host` gets **403** naming the
  host, and the plain port does not redirect to it. If you open the service by name
  (`https://nas.local:32169/`, or a name a reverse proxy passes on), add that name to `allowed_hosts`.
  Names match exactly: a subdomain needs its own entry.
- **Web pages that use the detection API.** Blue Iris and other programs may call the detection API under
  any name. A POST that a browser sends (it carries `Origin` or `Sec-Fetch-Site`) is answered only under an
  IP address, `localhost` or a name in `allowed_hosts`, and only from a page of that same address; anything
  else gets **403**. So a page of your own, served by a proxy under a host name in front of this server,
  needs that name in `allowed_hosts`. The open GET routes (`/v1/status`, `/v1/status/updateavailable`,
  `/v1/vision/custom/list` and the short `/v1/config`) answer under any name.
- **Reverse proxies.** A proxy is one more client: its users sign in like everyone else.
  - A proxy on this machine makes every request arrive from `127.0.0.1`, so they share its address for the
    wrong-password limit.
  - Forwarding headers (`X-Forwarded-For`, `Forwarded`, `X-Real-IP` and the CDN ones) only ever refuse
    ([Local network only](#local-network-only)), and a request carrying one is no request of this machine
    for the native file dialog and the token's rotation.
  - Point the proxy at the HTTPS port (trusting `cert.pem`), and let it pass the browser's `Host` (nginx:
    `proxy_set_header Host $http_host;`) with that name in `allowed_hosts`.
- **An upgrade from `allow_remote_admin`.** The key is ignored and dropped at the next save, with a
  warning at start. Its old `bop_admin` cookie carried the token over plain HTTP, so the first start of
  this version with `"allow_remote_admin": true` replaces the token once (a marker in `auth/` records it)
  and logs that scripts must read the new one. Browsers are asked to delete that cookie; it is never
  accepted.

## Accounts

The web UI has username-and-password accounts, all of them administrators ([Signing in](#signing-in) says
how browsers use them). They are managed in the browser on the Config page (**Accounts** tab) or on the
server with the commands below.

To add an account in the browser: Config page, **Accounts** tab, **Add an account**: its name and password
twice, then *your* current password. On the server: `blue-onyx-prism user add NAME`
([Account commands](#account-commands)).

### The Accounts card

**The Accounts card** lists every account (name, created, password changed, wrong passwords in a row;
never a hash) and marks yours, then offers:

- **Change my password** (current, new twice). Every other browser signed in to your account is signed
  out; this one stays signed in under a new session id, and its device cookie stays.
- **Add an account** (its name and password twice, then *your* current password).
- **Unlock or remove an account** (*your* current password). Unlock forgets an account's wrong passwords,
  so it no longer waits. Remove ends that account's sessions and device cookies at once; the last account
  cannot be removed, and removing your own signs you out.
- **Sign out everywhere** (*your* current password): every session of your account ends, this one
  included.

Each of these asks for your current password and checks it the way the sign-in page does (the per-address
limit, your account's wrong-password count and delay, the same words for every wrong password). A wrong
one is counted against *your* account and answered with 403 and a message on the card; nothing changes.
Signed in with the API token, the card lists the accounts only: the token has no password to confirm
with, so account changes need an account or the commands. Every change is logged with who made it and
from which address.

### Account commands

The commands below are the ends of longer lines: which program, which config file and with what rights is the
same for all of them and depends on your system. [Config file, log and commands on each
system](troubleshooting.md#config-file-log-and-commands-on-each-system) has the whole line for each; the setup page and
the **Accounts** tab show it for this install, with a Copy button. Put the account's name in place of `NAME`.
Every option is in [the command reference](../reference/cli.md#blue-onyx-prism-user).

- **The first account:** `blue-onyx-prism setup-code` prints a one-time setup code
  (`XXXX-XXXX-XXXX-XXXX-XXXX`, 100 random bits; case, spaces and dashes do not matter), the HTTPS
  addresses and the certificate's fingerprint. The code creates the first account once and is then
  deleted; once an account exists the command refuses. On the server, `blue-onyx-prism user add NAME`
  creates an account without a code, the first one included.
- `user add NAME`, `user remove NAME` (never the last account; its sessions and device cookies end,
  and a new account of the same name inherits none of them), `user list` (name, created, password
  changed, failed attempts in a row; never the hashes), `user reset-password NAME`, `user unlock NAME`
  (clears the wait after wrong passwords).
- Names are 1 to 32 characters of `a-z`, `0-9`, `.`, `_`, `-` (upper case is lowered).

### Passwords and how they are stored

- **Passwords** (NIST SP 800-63B): 15 to 128 characters, counted after Unicode normalization (NFC), no
  rules about digits or symbols; a passphrase of four or more words works well.
  - Refused: a common password (a list from SecLists), one that contains the account's name, or
    `blueonyx` / `prism`.
  - On a terminal the commands ask twice without echo; with stdin not a terminal they read one line from
    it (`printf '%s\n' "$PW" | blue-onyx-prism user add bob`). Never from the command line or the
    environment.
- **Storage.** Stored in `<data root>/auth/users.json` as Argon2id hashes (m = 19 MiB, t = 2, p = 1), in
  the private `auth` folder.
- **The wait.** After 10 wrong passwords in a row an account waits 1 s before the next try, doubling with
  each further one up to 15 minutes from 20 in a row on: 96 tries a day while the count stays there (the
  owner's sign-in resets it, which gives a guesser about 20 quicker tries again). It is never disabled: a
  guesser can make it wait, never shut it, and a browser that signed in to it before skips the wait
  ([Signing in](#signing-in)); `user unlock` or `user reset-password` clear the wait.
  - Earlier versions disabled an account at 100 in a row: such an account now just waits, and the right
    password after the wait signs in. The count stops at 99, so going back to such a version never finds
    an account disabled.
- **Recovery:** a forgotten password is reset on the server with
  `blue-onyx-prism user reset-password NAME` (it also clears the account's wait and ends its sessions).
  If `users.json` cannot be read or is damaged, nobody can sign in and setup does not reopen: restore the
  file from a backup, or delete it to start over with a new setup code. To restore it, put the path of your
  backup in place of `PATH/TO/BACKUP`; the service reads the file at once, without a restart. If the log then says
  that the service may not read it:
  [Give the file back to the service](troubleshooting.md#the-service-may-not-read-its-own-files).
  - Windows, in PowerShell started as administrator:
    `Copy-Item "PATH\TO\BACKUP\users.json" C:\ProgramData\BlueOnyxPrism\auth\users.json` (copy, do not move: a
    moved file keeps its old rights).
  - Linux:
    `sudo install -o blueonyx -g blueonyx -m 600 "PATH/TO/BACKUP/users.json" /var/lib/blue-onyx-prism/auth/users.json`
  - macOS:
    `sudo install -o _blueonyx -g _blueonyx -m 600 "PATH/TO/BACKUP/users.json" /usr/local/var/blue-onyx-prism/auth/users.json`
  - Docker, in `sh` or Bash:
    `docker exec -i blue-onyx-prism sh -c 'cat > /app/data/auth/users.json' < "PATH/TO/BACKUP/users.json"`

## Local network only

The service answers its local network and nothing else, on every route (the detection API included). When
a client you want is refused, the refusal names the line to add to `allowed_networks` in the config file.
Add it only for a network that is yours alone, and never a default gateway's line unless the router itself
should be served (a gateway entry also lets in what the router forwards from the internet; see below).

**What counts as local:**

- loopback;
- link-local (`169.254.0.0/16`, `fe80::/10`);
- this machine's own addresses;
- the **private** subnets of its network adapters that are up (each adapter's address and prefix, such as
  `192.168.1.0/24` for `192.168.1.10/24`, when it lies wholly inside `10.0.0.0/8`, `172.16.0.0/12`,
  `192.168.0.0/16` or `fc00::/7`). Adapters of Hyper-V, WSL, Docker and VPNs are adapters too, so their
  private subnets count as local.

An IPv4 address mapped into IPv6 counts as IPv4. Everything else is refused, including a private subnet
behind another router (`192.168.20.0/24` when this machine is on `192.168.1.0/24`), public addresses and
NAT64 (`64:ff9b::/96`). So the rule never answers more than the private ranges plus `allowed_networks`
(this machine's own addresses aside).

**A public subnet needs `allowed_networks`.** An adapter on a public or carrier-grade NAT subnet is shared
with strangers: a bridge-mode modem that hands this machine a public address, a VPS on a provider's `/24`
or IPv6 `/64`, a VPN overlay in a public range or in `100.64.0.0/10` (Tailscale). Only this machine's own
address on it is answered. The log names each such subnet once, when it appears, with the line that adds
it (`"allowed_networks": ["100.64.0.0/10"]`); add it only when the network is yours alone, such as your
own VPN.

**Default gateways are refused**, every one (IPv4 and IPv6, an `fe80::` one included), even inside an
adapter's subnet: a router that forwards a port from the internet often makes those clients arrive from
its own LAN address. Only an exact single-address entry in `allowed_networks` (`"192.168.1.1/32"`) lets a
gateway in; a wider network does not.

### Allowing another network

- To serve another network of your own, such as a VPN or a subnet behind a router, list it in
  `allowed_networks` in the config file (`"allowed_networks": ["100.64.0.0/10"]` for Tailscale; up to 32
  CIDRs, a bare address is one address, `/0` is refused).
- It applies at once, also to open connections' next requests.
- The Config page shows it but cannot change it: whoever could widen it from a page could open the server
  to the internet.
- **Upgrading from an earlier version:** the blanket private ranges (`10/8`, `172.16/12`, `192.168/16`,
  `fc00::/7`) are gone. A client on another private subnet behind a router (a second VLAN, a camera
  network) is now refused until its network is in `allowed_networks`; the refusal in the log names the
  line. So is a client on a public or CGNAT subnet this machine is on (a bridge-mode modem, a VPS, a VPN in
  a public range or `100.64.0.0/10`).

### How refusals work

- The adapters are read at start, again every 30 s and soon after a client is refused (at most every
  5 s), so a service that started before DHCP gave it an address, an adapter added later and new IPv6
  temporary addresses need no restart; the refused client's next try sees the new table.
- A connection from outside is closed as soon as it is accepted, before anything is read.
- A request that still gets in (e.g. through a reverse proxy) gets **403** with a short JSON answer naming
  its address and the exact line to add (`"allowed_networks": ["192.168.20.5/32"]`).
- Refusals are logged at most once a minute, with the same line and a count of the ones left out.
- `X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP`, `True-Client-IP`, `X-Client-IP`,
  `X-Cluster-Client-IP` and `Fastly-Client-IP` only ever refuse: when one names an address outside the
  rule (every entry of every such header counts), or holds `unknown`, an obfuscated `_name` or anything
  that is no address, the request gets 403. A private address in them never lets a request in, since any
  client can send one.

### Docker, virtual machines and proxies

- **Docker:** Docker Desktop, rootless Docker and the userland proxy replace the client's address with a
  private bridge address, so there the rule cannot tell your LAN from the internet. In the image
  (`BOP_IN_CONTAINER=1`, set in the image) the rule is therefore the private ranges (`10.0.0.0/8`,
  `172.16.0.0/12`, `192.168.0.0/16`, link-local, `fc00::/7`) with no gateway refusal, and every client
  shares one address for the wrong-password limit (passwords and the account lockout still apply). The
  published port is the real gate there: bind it to `127.0.0.1` or to a LAN address of the host
  (`-p 192.168.1.10:32168:32168`), never `0.0.0.0`, when a router forwards ports to that machine.
- **Virtual machines behind NAT:** a guest of VirtualBox or VMware in NAT mode, of WSL2, or of Hyper-V's
  Default Switch that calls the service on the host arrives from the host side of the virtual network,
  often that network's gateway address, which is refused like every gateway. List that exact address
  (`"allowed_networks": ["172.29.160.1/32"]`, the address the refusal names). WSL2's and the Default
  Switch's subnet changes at reboot, so the entry may need updating then; a bridged guest has its own LAN
  address and needs nothing.
- A reverse proxy that adds no forwarding header looks like its own address, so its clients pass as the
  proxy's network. Make it add one
  ([Other sites, host names and proxies](#other-sites-host-names-and-proxies)).

## Detection clients

The detection API (`/v1/vision/detection`, `/v1/vision/custom/{model}`, `/v1/vision/custom/list`) takes no
login, since Blue Iris cannot sign in, so it has its own allowlist, `detection_clients` in the config
file, checked after the network rule and before anything else (no session or account file is read, so a
damaged `users.json` never stops detection). Set it to one of:

```json
"detection_clients": "this machine"
"detection_clients": "lan"
"detection_clients": ["this machine", "192.168.1.20"]
```

- `"this machine"` (the default): loopback and this machine's own addresses, so Blue Iris on the same PC
  works whether it calls `127.0.0.1` or the LAN address.
- `"lan"`: every client the network rule lets in (the default in the Docker image, where every client
  comes from the bridge network).
- A list of addresses and CIDRs (up to 32), with `"this machine"` when Blue Iris also runs here. An address
  must pass the network rule too: list it in `allowed_networks` when it is outside it.

It applies at once; the Config page shows it read-only.

What happens to a caller:

- The TCP peer and every address a forwarding header names must be allowed, so a reverse proxy on this
  machine does not pass its LAN clients off as "this machine".
- A refused caller gets **403** with the CodeProject.AI error shape (`success: false`, `message`, `error`,
  `command`) naming the entry to add. Its upload is read and dropped first (up to the upload size limit,
  while a few such reads are free), so Blue Iris reads the 403 instead of a broken connection.
- Since a refused Blue Iris misses alerts, the refusal is also an ERROR in the log (each new address's
  first refusal, then at most once a minute; on Windows it reaches the Event Log) and a warning on the
  signed-in Home page that names each refused address with the exact line to set (it goes away once they
  are allowed).

The Test page uses `POST /v1/test/detect` on HTTPS instead (signed in or the API token), so it works from
any browser whatever this list says.

## Using it from a phone

The web UI works on a phone or tablet on the same local network, with no app to install.

1. Open `https://<server address>:32169/` (the `https_port`; `blue-onyx-prism tls-fingerprint` on the
   server lists the addresses). The browser warns about the self-signed certificate, as on a computer
   ([HTTPS](#https)): before going on, compare the SHA-256 fingerprint the phone shows with the one
   `blue-onyx-prism tls-fingerprint` prints on the server (with `--config <file>` for the service's
   config). iOS Safari: **Show Details**, then view the certificate; Android Chrome: the warning icon in
   the address bar, then the certificate. Installing the certificate on the phone so it stops warning is
   untested, and a later change may cover it.
2. Sign in ([Signing in](#signing-in)). The usual session rules apply: an hour without use, 12 hours at
   most.
3. **Add to Home Screen** (iOS Safari: Share, then *Add to Home Screen*; Android Chrome: the menu, then
   *Add to Home screen* or *Install app*). It opens as an app named Prism with the service's icon and no
   address bar. It keeps its own cookies, so it signs in on its own, apart from the browser; if it shows
   the certificate warning, check the fingerprint the same way. The footer's JSON links are hidden there,
   since a raw JSON page would leave no way back.

If a session ends while you work, a sign-in dialog opens over the page and keeps it, edits included; once
you have signed in, the page goes on where it was.

**Review with a finger.**

- Tap a box to select it; drag its handles to resize it, or inside it to move it.
- Pinch to zoom, and drag with two fingers to pan.
- Turn on **Draw** to add a box: drag it out, or tap two opposite corners. **Redraw** sets the selected
  box's corners with the next two taps.
- **View** holds zoom in and out, *Show the overview* (the whole frame over the frame while zoomed; off at
  first, so the frame takes the width), *Hide boxes*, *Labels*, *Spotlight*, *Enhance*, the *Brightness*
  and *Contrast* sliders, *Label size* (the boxes' tags), and *Reset image*.
- Under 900 px wide the frame comes first, the box list under it, and the bar at the screen's foot holds
  the selected box's six answers (Yes, No, *Real, parked*, *It's a…*, Unsure, *Too small*) under one line
  naming the box; once every box is decided it holds *Save & next* instead.

## Library folders: config file or command line only

`download_dir`, `onnxruntime_dir` and `openvino_dir` decide which shared libraries the service loads, and a
loaded library runs with the service's rights, so anyone who reached the admin pages could otherwise run
their own code as the service.

- The Config page shows the three read-only, and `POST /config` refuses a changed value.
- To change one, edit the config file (`--onnxruntime-dir` and `--openvino-dir` work too; `download_dir`
  has no flag), then [restart the service](install.md#controlling-the-service) or the program:
  **Restart server** cannot replace a library that is already loaded, which stays in use until then.
- A folder named by `onnxruntime_dir` that is missing or lacks the library, or one named by `openvino_dir` that
  is no OpenVINO install folder, counts as not set: the service uses the runtime it downloads, and warns on Home
  and in the log.
- `onnxruntime_dir` must be a folder: a file there is refused and the search goes on, while
  `ORT_DYLIB_PATH`, which only whoever controls the service can set, may name a file.

## Commands run as administrator or root

The service's account can write the folders the service downloads runtimes and tools into
(`<data root>/openvino`, `<data root>/onnxruntime` with `cuda-libs`, `<data root>/tools`), so a command
that loads those libraries or runs those programs with administrator rights would run code that account
could have changed. Each command line command is therefore one of two kinds:

- **Loads nothing** (`admin-token`, `user`, `setup-code`, `tls-fingerprint`, `tls-regenerate`,
  `hf-login`, `hf-logout`, `service ...`, `repair-index`, `list-models`, `add-model`, `download-models`,
  `setup-openvino`, `setup-onnxruntime`, `fetch` without a model export, `list-resources`, `diagnostics`,
  `benchmark --list-datasets`, `train capability|estimate|prepare|classes|list|remove-env`): runs
  elevated or not, on Linux and macOS within the limit of
  [Commands that write, run as root](#commands-that-write-run-as-root).
  - It loads no runtime and starts no tool; of the system libraries it loads only the GPU drivers' (the
    NVIDIA driver and NVML, DXGI), and it looks for a CUDA toolkit by its files only (so does a command
    that only runs tools, such as `fetch --resource model:<name>`).
  - Such a command that ever reached a runtime load or a tool start stops with an "internal error ...
    must never" message: that is a bug, please report it.
- **Loads the runtimes or runs the tools**: the console server (`blue-onyx-prism` with no command),
  `list-devices`, `benchmark` and `blue-onyx-prism-benchmark`, `fetch --resource model:<name>`, and the
  `train` jobs (`run`, `retry-export`, `import`, `autolabel`, `overlaps`, `refine`). Run elevated
  (Windows: an elevated prompt or SYSTEM; Linux and macOS: root, `sudo`), it first checks the folders it
  would load from or run in ([What an elevated run checks](#what-an-elevated-run-checks)).

### What an elevated run checks

Each folder must be changeable by administrators and this account only (Windows: Administrators, SYSTEM,
TrustedInstaller and your own account; Linux and macOS: owned by root or you and writable by neither group
nor others).

- **How deep.** The runtime folders and `tools` are checked whole: the folder, everything in it and every
  folder above it; so is a failed run's `work` folder before `train retry-export` (the exporter unpickles
  the checkpoint kept there). A system CUDA folder is checked with the files directly in it, and the
  training folder (`train` jobs; it holds data) itself, both with the folders above.
- **Above the checked folder:**
  - sticky folders such as `/tmp` may be writable by all;
  - under `sudo`, folders owned by the user who ran `sudo` count as yours;
  - on Windows a drive root (`C:\`) may give others the right to delete it (Windows never deletes or
    renames one; some PCs give Authenticated Users Modify on `C:\`);
  - a folder above that is a link (a junction or symbolic link) must also be one only those accounts can
    change.
- **A folder that does not exist yet** is judged by the folder it would be made in, which no one else may
  write (a sticky `/tmp` too).
- Otherwise it refuses before it starts, naming the folder and who else can change it; each load checks
  the folder it actually loads from (the OpenVINO library the runtime finder picks included).
- The console server checks its runtime folders before it starts; a job of its that would run the tools
  from a folder others can change is refused when it starts.

Such a run also:

- leaves a downloaded update waiting beside a runtime, and an install a crash set aside, for the next
  start of the service or of a command run without those rights;
- reads no compiled-model cache (OpenVINO's model cache, TensorRT engines: it compiles each model again);
- on Windows searches only the system's own folders (System32, the Windows folder, `Wbem`, Windows
  PowerShell), the runtime folders it checked and each CUDA, cuDNN or TensorRT folder once it passed for
  programs and libraries named without a folder, and gives a tool it starts the system folders alone;
- still finds a system CUDA, cuDNN or TensorRT install through the `PATH` it started with (never in
  System32 or the Windows folder); each such folder is checked with the files in it, and one that others
  can change is skipped with a warning (the search goes on). A folder `CUDA_PATH` names that others can
  change is refused instead.

### When an elevated command is refused

Use one of these instead:

- the web UI, where the service does the work as its own account: the Config page's device dropdown (what
  can run here and why), the Benchmark pages, the Train area, *Resources*;
- the command without administrator rights: on Linux and macOS as the service user
  (`sudo -u blueonyx ...`, macOS `sudo -u _blueonyx ...`); on Windows from a prompt that is not elevated,
  with a config of its own (LocalService cannot be signed in to);
- a runtime in a folder only administrators and you can change, named with `openvino_dir` /
  `onnxruntime_dir` in the config (`--openvino-dir` for `list-devices`), or a config whose `download_dir`
  is such a folder. The Linux archive install (`install_systemd.sh`) points `openvino_dir` and
  `onnxruntime_dir` at the bundled runtimes under the root-owned install folder; the deb and rpm packages
  do not (the service downloads its runtimes into the data root). While such a folder lacks its library, the
  command loads the downloaded runtime instead, so that one's folder is checked.
- `cuda-libs` cannot be named: it is always `<data root>/onnxruntime/cuda-libs`. An elevated command that
  would load ONNX Runtime with it there is refused; install CUDA 12 and cuDNN 9 system-wide and remove
  `cuda-libs`, or use one of the ways above.

### Commands that write, run as root

On Linux and macOS, a command that writes to the service's data is refused when it runs as root (`sudo`)
and another account owns the way there. The service's account can edit its own config and put links in its
own folders, so it could send what root writes somewhere else.

- **Which commands:** every one that changes something, the ones that only create a file in passing
  included (plain `admin-token`, `tls-fingerprint`). Not asked: the service itself, `service ...`, and what
  only reads (`list-models`, `list-resources`, `list-devices`, `benchmark --list-datasets`,
  `repair-index --dry-run`, `train capability|estimate|classes|list`, `train prepare --dry-run`).
  `diagnostics` is asked too: it packs the config file and the logs into a zip, and a link in their place could
  name a file that only root may read.
- **What is asked:** who owns the config file, the data root and each folder the command writes to
  (`--dir`, `--dest` and the like, else the one the config names), each with every folder above it and
  every link on the way. Root and the user who ran `sudo` pass. Only the owner counts here, not the mode.
- **What to do:** the message names the account. Run the command as that account:
  `sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json setup-code`
  (macOS: `sudo -u _blueonyx`).
- **When the program's own folder is named:** an archive unpacked as root can keep the owner it was packed
  with. Give the folder to root: `sudo chown -R root: <folder>`.
- **In a container** (`BOP_IN_CONTAINER=1`, set in the image) nothing is asked, so `docker exec ...
  setup-code` works as any user.

On Windows an elevated command holds the folders of secrets (`auth`, `tools\hf`) while it sets their
permissions and writes in them, so that they cannot be swapped for a link; one that is already a link is
refused.

### Services and containers

The Windows service and a service running as its own account (systemd, launchd, Docker's default user) are
never refused: they are not elevated, or (the Windows service executable) are not checked.

A container run as user 0 (`--user 0`, `user: "0"`) is root and is checked:

- the image's OpenVINO (`/opt/intel/openvino`, which the image build gives to root) and `/app/onnxruntime`
  (made by the image build as root) pass while root owns them and neither group nor others may write them;
- `/app/data` and what the service put there belong to the image user, so
  `/app/data/onnxruntime/cuda-libs`, if there, and any job's tools in `/app/data/tools` are refused.

Run the container as its image user, the default.

### What the check cannot see

- On macOS, ACL entries (`chmod +a`) can let other accounts write a folder whose mode bits say otherwise,
  and only the mode bits and owner are read.
- Under `sudo`, folders above the runtime that belong to the user who ran it are trusted as yours, so a
  person allowed only a narrow `sudo` rule who owns a folder above a runtime could change what root loads
  from it; give such accounts no folder above the runtimes, or run the command as root itself.

## Reference

- Config keys, each with its default and when a change applies, in the
  [configuration reference](../reference/config.md#the-config-file): `port`, `https_port`, `bind_address`,
  `allowed_networks`, `allowed_hosts`, `detection_clients`, `tls_cert_path`, `tls_key_path`,
  `allow_remote_admin` (retired), `download_dir`, `onnxruntime_dir`, `openvino_dir`.
- Commands (`setup-code`, `user`, `admin-token`, `tls-fingerprint`, `tls-regenerate`): the
  [command reference](../reference/cli.md#every-command).
- Routes and which listener answers each: the [HTTP API reference](../reference/http-api.md#routes).
- What `/prometheus` reports: the [metrics reference](../reference/metrics.md).

## Related

- [Installing](install.md): the service, its data root and the first start.
- [The web UI](web-ui.md): the pages you reach once signed in.
- [Monitoring](monitoring.md): Prometheus and the logs.
- [Troubleshooting](troubleshooting.md): a refused client, a certificate warning, a locked account.
- [`SECURITY.md`](../../SECURITY.md): the security model and how to report a problem.
