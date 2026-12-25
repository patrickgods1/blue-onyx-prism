//! Web UI sessions: the store behind the `__Host-bop_session` cookie ([`super::cookies`]). Pure
//! apart from its file; every method takes `now` in unix seconds, so tests drive the clock.
//!
//! - **Ids** ([`SessionId`]): 32 random bytes as 64 lowercase hex characters in the cookie; only
//!   their SHA-256 is kept, in memory and in the file, and looked up in a map (why that is
//!   constant-time enough: [`super::opaque`]). A presented value of any other shape is refused
//!   without a lookup.
//! - **Expiry:** a session is valid while `now - last_active <= IDLE_SECS` and
//!   `now - created <= ABSOLUTE_SECS`: at exactly [`IDLE_SECS`] idle it still passes, one second
//!   later it is gone (the same for [`ABSOLUTE_SECS`]). [`Activity::User`] moves `last_active`
//!   to now, [`Activity::Poll`] (a page polling on its own) does not, so an open tab nobody
//!   looks at signs out after an hour, and nothing extends a session past 12 hours.
//! - **Accounts:** [`Sessions::check`] takes the accounts as the caller read them
//!   ([`super::Cached`]). A session ends when its account is gone, or when the
//!   account's `generation` is no longer the one the session was made with: a password change,
//!   a reset or "sign out everywhere" by the CLI ends the live sessions without ever touching
//!   this file, and so does `user remove` (a new account of the same name starts at a random
//!   generation, [`super::User::new`]). A session that fails a check is removed.
//! - **Limits:** at most [`MAX_PER_USER`] sessions per account; a new one evicts the oldest.
//! - **The file** `auth/sessions.json` (format [`FORMAT`]): `{"format": 1, "sessions": [{"hash",
//!   "user", "generation", "created", "last_active"}]}`, hashes only, so the file signs nobody
//!   in. Missing = no sessions. Damaged (or of a newer format) = no sessions, a warning that
//!   quotes nothing, and the file left as it is until the next write replaces it: sessions are
//!   not precious, everyone just signs in again. Creating, ending and rotating a session write
//!   it before the call returns (a sign-in must survive a restart right after it); a moved
//!   `last_active` waits for a flush at most every [`FLUSH_EVERY_SECS`] ([`Sessions::flush`], the
//!   process's flusher, see [`super::process`]). A session can therefore outlive its idle limit
//!   across a restart by that much at most. Expired entries are dropped at every flush.
//!   A failed write is logged (throttled); memory stays authoritative and checks go on.

use super::Users;
use super::opaque::{self, Digest, Persist, Secret, Versions};
use crate::sync::LockExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

/// The file's name in `auth/`.
pub const FILE_NAME: &str = "sessions.json";
/// The format this version writes and reads.
pub const FORMAT: u32 = 1;
/// A session unused this long (by [`Activity::User`] requests) ends.
pub const IDLE_SECS: u64 = 3600;
/// A session ends this long after it was made, however active.
pub const ABSOLUTE_SECS: u64 = 12 * 3600;
/// Sessions an account may have at once; a new one evicts the oldest.
pub const MAX_PER_USER: usize = 20;
/// A moved `last_active` is written at most this often.
pub const FLUSH_EVERY_SECS: u64 = 120;

/// A session's id as the cookie holds it. No `Display` or `Serialize`; `Debug` hides it.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionId(Secret);

impl std::fmt::Debug for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionId(..)")
    }
}

impl SessionId {
    /// A cookie's value as an id, when it has the shape of one (64 lowercase hex characters).
    /// Whether it is a live session is [`Sessions::check`]'s question.
    pub fn from_presented(presented: &[u8]) -> Option<Self> {
        Secret::parse(presented).map(Self)
    }

    /// The value, for the `Set-Cookie` writer ([`super::cookies`]) only.
    pub fn reveal(&self) -> &str {
        self.0.reveal()
    }

    fn digest(&self) -> Digest {
        self.0.digest()
    }
}

/// What is kept of a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// The account's name.
    pub user: String,
    /// The account's `generation` when the session was made.
    pub generation: u64,
    /// Unix seconds.
    pub created: u64,
    /// Unix seconds of the last [`Activity::User`] request.
    pub last_active: u64,
}

impl Record {
    /// Why the clock ended it at `now`, if it did (see the module docs for the boundaries).
    fn timed_out(&self, now: u64) -> Option<&'static str> {
        if now.saturating_sub(self.created) > ABSOLUTE_SECS {
            Some("12 hours since sign-in")
        } else if now.saturating_sub(self.last_active) > IDLE_SECS {
            Some("idle for an hour")
        } else {
            None
        }
    }

    /// Why it is no longer valid at `now` for `users`, if it is not.
    fn ended(&self, users: &Users, now: u64) -> Option<&'static str> {
        if let Some(why) = self.timed_out(now) {
            return Some(why);
        }
        let Some(u) = users.get(&self.user) else {
            return Some("account removed");
        };
        (u.generation != self.generation).then_some("password changed or signed out everywhere")
    }
}

/// What kind of request presents the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activity {
    /// Someone did something: `last_active` moves to now.
    User,
    /// A page polling on its own (`X-Prism-Poll: 1`): `last_active` stays.
    Poll,
}

/// A valid session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Valid {
    /// The account's name.
    pub user: String,
    /// Unix seconds.
    pub created: u64,
    /// Seconds left before [`ABSOLUTE_SECS`] ends it (the cookie's `Max-Age`; 0 in its last
    /// second, so a caller writing a cookie uses at least 1).
    pub expires_in: u64,
}

/// The sessions of the process (see the module docs). Share it in an `Arc`.
pub struct Sessions {
    persist: Persist,
    state: Mutex<State>,
}

type State = opaque::Kept<Record>;

impl std::fmt::Debug for Sessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sessions")
            .field("path", &self.persist.path())
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

#[derive(Serialize, Deserialize)]
struct FileRepr {
    format: u32,
    sessions: Vec<Entry>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    hash: String,
    user: String,
    generation: u64,
    created: u64,
    last_active: u64,
}

#[derive(Deserialize)]
struct Head {
    format: u32,
}

/// The sessions in `bytes`, or why there are none (without quoting it).
fn parse(bytes: &[u8]) -> Result<HashMap<Digest, Record>, String> {
    let head: Head = serde_json::from_slice(bytes).map_err(|e| opaque::json_problem(&e))?;
    if head.format != FORMAT {
        return Err(format!(
            "format {} (this version reads {FORMAT}{})",
            head.format,
            if head.format > FORMAT {
                "; written by a newer version"
            } else {
                ""
            }
        ));
    }
    let file: FileRepr = serde_json::from_slice(bytes).map_err(|e| opaque::json_problem(&e))?;
    let mut map = HashMap::with_capacity(file.sessions.len());
    for (i, e) in file.sessions.into_iter().enumerate() {
        let Some(hash) = opaque::parse_digest_hex(&e.hash) else {
            return Err(format!("session {} has an invalid hash", i + 1));
        };
        if super::normalize_name(&e.user).ok().as_deref() != Some(e.user.as_str()) {
            return Err(format!("session {} has an invalid account name", i + 1));
        }
        map.insert(
            hash,
            Record {
                user: e.user,
                generation: e.generation,
                created: e.created,
                last_active: e.last_active,
            },
        );
    }
    Ok(map)
}

impl Sessions {
    /// The sessions saved under `data_root` (see the module docs for a missing or damaged
    /// file), those expired at `now` left out. Reads only.
    pub fn load(data_root: &Path, now: u64) -> Self {
        let persist = Persist::new(data_root, FILE_NAME, now);
        let path = persist.path();
        let mut map = opaque::load_or_warn(
            &path,
            "starting with no web UI sessions (everyone signs in again)",
            parse,
            |line| tracing::warn!("{line}"),
        );
        map.retain(|_, r| r.timed_out(now).is_none());
        Self {
            persist,
            state: Mutex::new(State {
                map,
                v: Versions::default(),
            }),
        }
    }

    /// The file's path.
    pub fn path(&self) -> std::path::PathBuf {
        self.persist.path()
    }

    /// Start a session for `user` at `generation` (the account's current one): its id for the
    /// cookie. The account's oldest sessions beyond [`MAX_PER_USER`] end. Written before it
    /// returns.
    pub fn create(&self, user: &str, generation: u64, now: u64) -> SessionId {
        let id = SessionId(Secret::generate());
        let key = id.digest();
        {
            let mut s = self.state.lock_recover();
            s.map.insert(
                key,
                Record {
                    user: user.to_string(),
                    generation,
                    created: now,
                    last_active: now,
                },
            );
            let mut mine: Vec<(u64, u64, Digest)> = s
                .map
                .iter()
                .filter(|(k, r)| r.user == user && **k != key)
                .map(|(k, r)| (r.created, r.last_active, *k))
                .collect();
            let over = (mine.len() + 1).saturating_sub(MAX_PER_USER);
            if over > 0 {
                mine.sort_unstable();
                for (_, _, k) in mine.into_iter().take(over) {
                    s.map.remove(&k);
                }
            }
            s.v.force();
        }
        self.flush(now, false);
        id
    }

    /// The session `presented` (a cookie's value) at `now`, judged against `users` (see the
    /// module docs); `None` when it is not one. One that is no longer valid is removed.
    pub fn check(
        &self,
        presented: &[u8],
        users: &Users,
        now: u64,
        activity: Activity,
    ) -> Option<Valid> {
        // Hashed before the lock.
        let key = opaque::digest_of(presented)?;
        let mut s = self.state.lock_recover();
        let record = s.map.get(&key)?;
        if let Some(why) = record.ended(users, now) {
            tracing::debug!(user = %record.user, why, "web UI session ended");
            s.map.remove(&key);
            s.v.lazy();
            return None;
        }
        let valid = Valid {
            user: record.user.clone(),
            created: record.created,
            expires_in: (record.created.saturating_add(ABSOLUTE_SECS)).saturating_sub(now),
        };
        let moves = activity == Activity::User && record.last_active < now;
        if moves {
            if let Some(r) = s.map.get_mut(&key) {
                r.last_active = now;
            }
            s.v.lazy();
        }
        Some(valid)
    }

    /// What is kept of the session `id` (expired or not), for tests and listings.
    pub fn record(&self, id: &SessionId) -> Option<Record> {
        self.state.lock_recover().map.get(&id.digest()).cloned()
    }

    /// End the session `id` (signing out): whether there was one. Written before it returns.
    pub fn end(&self, id: &SessionId, now: u64) -> bool {
        let key = id.digest();
        let ended = {
            let mut s = self.state.lock_recover();
            let ended = s.map.remove(&key).is_some();
            if ended {
                s.v.force();
            }
            ended
        };
        if ended {
            self.flush(now, false);
        }
        ended
    }

    /// End every session of `user` (removed, or signed out everywhere): how many. Written
    /// before it returns.
    pub fn end_user(&self, user: &str, now: u64) -> usize {
        self.end_where(now, |r, _| r.user == user)
    }

    /// End every session of `user` but `keep`, which moves to `generation` (the account's new
    /// one), so it survives the bump of a password change made through it: whether `keep` is
    /// still a session of `user`. Pair it with [`Self::rotate`] to give that browser a new id.
    /// Written before it returns.
    pub fn end_all_except(&self, user: &str, keep: &SessionId, generation: u64, now: u64) -> bool {
        let keep = keep.digest();
        self.end_where(now, |r, k| r.user == user && *k != keep);
        let (kept, moved) = {
            let mut s = self.state.lock_recover();
            let (kept, moved) = match s.map.get_mut(&keep) {
                Some(r) if r.user == user => {
                    let moved = r.generation != generation;
                    r.generation = generation;
                    (true, moved)
                }
                _ => (false, false),
            };
            if moved {
                s.v.force();
            }
            (kept, moved)
        };
        if moved {
            self.flush(now, false);
        }
        kept
    }

    /// Remove the sessions `f` picks; written at once when there were any.
    fn end_where(&self, now: u64, f: impl Fn(&Record, &Digest) -> bool) -> usize {
        let n = {
            let mut s = self.state.lock_recover();
            let before = s.map.len();
            s.map.retain(|k, r| !f(r, k));
            let n = before - s.map.len();
            if n > 0 {
                s.v.force();
            }
            n
        };
        if n > 0 {
            self.flush(now, false);
        }
        n
    }

    /// Give the session `old` a new id (a change of privilege): the same account, generation and
    /// `created`, `last_active` now; `old` no longer works. `None` when `old` is no session or
    /// has timed out. Written before it returns.
    pub fn rotate(&self, old: &SessionId, now: u64) -> Option<SessionId> {
        let id = SessionId(Secret::generate());
        let alive = {
            let mut s = self.state.lock_recover();
            let mut record = s.map.remove(&old.digest())?;
            s.v.force();
            let alive = record.timed_out(now).is_none();
            if alive {
                record.last_active = record.last_active.max(now);
                s.map.insert(id.digest(), record);
            }
            alive
        };
        self.flush(now, false);
        alive.then_some(id)
    }

    /// Remove the sessions timed out at `now`: how many. Tests only: the flusher prunes with
    /// [`Self::prune_users`], which drops timed-out sessions too.
    #[cfg(test)]
    pub fn prune(&self, now: u64) -> usize {
        let mut s = self.state.lock_recover();
        let before = s.map.len();
        s.map.retain(|_, r| r.timed_out(now).is_none());
        let n = before - s.map.len();
        if n > 0 {
            s.v.lazy();
        }
        n
    }

    /// Remove the sessions `users` no longer allows (gone, another generation) or the
    /// clock ended at `now`: how many. For the flusher, so a removed account's sessions leave
    /// the file without waiting for a request.
    pub fn prune_users(&self, users: &Users, now: u64) -> usize {
        let mut s = self.state.lock_recover();
        let before = s.map.len();
        s.map.retain(|_, r| r.ended(users, now).is_none());
        let n = before - s.map.len();
        if n > 0 {
            s.v.lazy();
        }
        n
    }

    /// Sessions held.
    pub fn len(&self) -> usize {
        self.state.lock_recover().map.len()
    }

    /// Whether none are held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Write the file when something changed and either `force`, a change that must be written
    /// (creating, ending, rotating), or [`FLUSH_EVERY_SECS`] since the last write; expired
    /// sessions are dropped first. Whether it wrote. A failure is logged (throttled).
    pub fn flush(&self, now: u64, force: bool) -> bool {
        opaque::write_due(
            &self.persist,
            &self.state,
            now,
            force,
            FLUSH_EVERY_SECS,
            |r| r.timed_out(now).is_none(),
            |hash, r| Entry {
                hash,
                user: r.user.clone(),
                generation: r.generation,
                created: r.created,
                last_active: r.last_active,
            },
            |sessions| FileRepr {
                format: FORMAT,
                sessions,
            },
            "the web UI sessions",
        )
    }

    /// Tests only: a session with the known id `id` (64 lowercase hex characters) for `user` at
    /// `generation`, made and last active at `at` (in memory; the next flush writes it). The
    /// server tests' signed-in requests carry such an id (`server::test_util`).
    #[cfg(test)]
    pub(crate) fn insert_known(&self, id: &str, user: &str, generation: u64, at: u64) {
        let id = SessionId::from_presented(id.as_bytes()).expect("a 64-hex test session id");
        let mut s = self.state.lock_recover();
        s.map.insert(
            id.digest(),
            Record {
                user: user.to_string(),
                generation,
                created: at,
                last_active: at,
            },
        );
        s.v.lazy();
    }
}

#[cfg(test)]
mod tests;
