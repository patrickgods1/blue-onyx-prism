# src/accounts: web UI accounts, sessions, lockout

Rules: `docs/ARCHITECTURE.md` "Network, TLS and sign-in". Read it first.

- `auth/users.json` fails closed (only a missing file is setup mode); every `auth/` read-modify-write holds
  `auth/.lock` and never while hashing. Sessions and device cookies store only SHA-256 of their ids.
- Lockout only waits, never disables (a deliberate departure from SP 800-63B-4).
