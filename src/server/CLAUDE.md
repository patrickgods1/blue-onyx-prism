# src/server: the HTTP server

Rules: `docs/ARCHITECTURE.md` "HTTP server" and "Network, TLS and sign-in" (also "Web UI" for pages). Read them first.

- Security boundary: Only the local network is answered (`server/network.rs`); everything but the open routes is HTTPS
  and signed in (`admin_only` -> `auth::authenticate`). Never loosen `guard::admit`, `plain_gate` or the CSRF check.
- A route that is not a page is under `/v1/`; a new route needs a row in `docs/reference/http-api.md`. Use the shared
  helpers (`answer.rs`, `form.rs`, `wants_html` / `wants_json`), never a local copy.
- Keep the Blue Iris response shape byte-compatible with CodeProject.AI (`api.rs` structs).
