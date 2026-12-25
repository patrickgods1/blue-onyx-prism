//! The one-time setup code that creates the first account: `<data root>/auth/setup-code`.
//!
//! While there is no `users.json`, whoever can read this file (the service's account and
//! administrators, through `blue-onyx-prism setup-code` on the server) can create the first
//! account with it; afterwards it is gone. The code is 20 characters of the RFC 4648 base32
//! alphabet (`A-Z`, `2-7`, no padding): 100 bits from the OS ([`crate::secret`]). It is printed
//! in groups of four (`ABCD-EFGH-...`), and a typed code is compared ignoring case, spaces and
//! dashes, in time that depends on neither value (both are hashed with SHA-256 and the digests
//! compared with no early exit, like [`crate::admin_token::AdminToken::matches`]).
//!
//! It is made only while no `users.json` exists ([`ensure_code`]), never when that file cannot
//! be read (fail closed: a damaged accounts file must not reopen setup). [`create_first`]
//! re-checks both under `auth/.lock`, so of concurrent attempts exactly one creates an account.
//! A code that is there already is found without that lock ([`existing_code`]): anyone on the
//! network can ask for the setup page, and a held lock is waited for up to 30 s.
//! [`SetupCode`] has no `Display` or `Serialize` and its `Debug` hides the value.

use super::{Refused, Store, User, normalize_name, password};
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::Path;

/// The code file's name in `auth/`.
pub const FILE_NAME: &str = "setup-code";
/// Characters of a code.
pub const CODE_LEN: usize = 20;
/// The RFC 4648 base32 alphabet.
const ALPHABET: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/// A well-formed setup code (see the module docs).
#[derive(Clone, PartialEq, Eq)]
pub struct SetupCode(String);

impl std::fmt::Debug for SetupCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SetupCode(..)")
    }
}

impl SetupCode {
    /// The code as stored (20 characters), for `setup-code` to print. Nothing else should.
    pub fn reveal(&self) -> &str {
        &self.0
    }

    /// The code in groups of four with dashes, easier to read out and type.
    pub fn grouped(&self) -> String {
        self.0
            .as_bytes()
            .chunks(4)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect::<Vec<_>>()
            .join("-")
    }

    /// Whether `presented` is this code, ignoring case, whitespace and dashes; constant time in
    /// both values.
    pub fn matches(&self, presented: &str) -> bool {
        let typed: String = presented
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        crate::secret::digest_eq(self.0.as_bytes(), typed.as_bytes())
    }
}

/// `bytes` in RFC 4648 base32 without padding, cut to `len` characters.
fn base32(bytes: &[u8], len: usize) -> String {
    let mut out = String::with_capacity(len);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for &b in bytes {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 && out.len() < len {
            bits -= 5;
            let i = usize::try_from((acc >> bits) & 31).unwrap_or(0);
            out.push(char::from(*ALPHABET.get(i).unwrap_or(&b'A')));
        }
        acc &= (1 << bits) - 1;
    }
    out
}

/// A new random code (100 bits: 13 bytes, of which the first 100 bits are used).
pub fn generate() -> SetupCode {
    SetupCode(base32(&crate::secret::random_bytes(13), CODE_LEN))
}

/// Whether `text` is a stored code: exactly [`CODE_LEN`] characters of the alphabet.
fn well_formed(text: &str) -> bool {
    text.len() == CODE_LEN && text.bytes().all(|b| ALPHABET.contains(&b))
}

/// The code in `auth`: `None` when there is no file. A file that is not a code is an error
/// (never quoted).
fn read_in(auth: &Path) -> Result<Option<SetupCode>> {
    let path = auth.join(FILE_NAME);
    let file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => bail!(
            "could not read the setup code in {} ({e}){}",
            path.display(),
            crate::cli::shown::if_refused(&e)
        ),
    };
    let mut bytes = Vec::new();
    file.take(256)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading the setup code in {}", path.display()))?;
    let text = String::from_utf8_lossy(bytes.trim_ascii()).into_owned();
    if !well_formed(&text) {
        bail!(
            "{} does not hold a setup code (it was probably edited); delete it and run \
             `blue-onyx-prism setup-code` for a new one",
            path.display()
        );
    }
    Ok(Some(SetupCode(text)))
}

/// Delete the code file in `auth` (the caller holds the lock); true when there was one.
pub(crate) fn remove_code_file(auth: &Path) -> Result<bool> {
    let path = auth.join(FILE_NAME);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| {
            format!(
                "deleting the setup code {}; delete it by hand (accounts exist, so it is of no \
                 use any more)",
                path.display()
            )
        }),
    }
}

/// What [`ensure_code`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ensured {
    /// Made now.
    Created(SetupCode),
    /// The code made earlier, still valid.
    Existing(SetupCode),
    /// Accounts exist: there is no code (a leftover file was deleted).
    AccountsExist,
}

/// The setup code of `data_root`, made when there is none and no accounts exist. A
/// `users.json` that cannot be read is an error and no code is made. Takes `auth/.lock` only when
/// [`existing_code`] finds none.
pub fn ensure_code(data_root: &Path) -> Result<Ensured> {
    let store = Store::open(data_root);
    if let Some(code) = existing_code(&store)? {
        return Ok(Ensured::Existing(code));
    }
    store.locked(|auth, current| {
        if current.is_some() {
            remove_code_file(auth)?;
            return Ok((None, Ensured::AccountsExist));
        }
        if let Some(code) = read_in(auth)? {
            return Ok((None, Ensured::Existing(code)));
        }
        let code = generate();
        crate::private_dir::write_file(auth, FILE_NAME, &format!("{}\n", code.reveal()))?;
        Ok((None, Ensured::Created(code)))
    })
}

/// The code of `store` while no accounts exist, read without `auth/.lock`; the folder is checked as
/// under it, and a code that is damaged or does not read is the same error. `None` for anything
/// else (no code, accounts that exist or do not read): decided under the lock. The code is read
/// before the accounts: the first account is written before its code is deleted, so a code followed
/// by no `users.json` means that there was no account at that moment. The other way round, an
/// account made between the two would be missed.
fn existing_code(store: &Store) -> Result<Option<SetupCode>> {
    let auth = crate::private_dir::ensure(store.data_root())?;
    let code = read_in(&auth);
    match store.load() {
        Ok(None) => code,
        _ => Ok(None),
    }
}

/// The setup code of `data_root`, `None` when there is none.
pub fn read_code(data_root: &Path) -> Result<Option<SetupCode>> {
    read_in(&crate::private_dir::path(data_root))
}

/// Delete the setup code of `data_root` (under the lock); true when there was one.
pub fn clear_code(data_root: &Path) -> Result<bool> {
    Store::open(data_root).locked(|auth, _| Ok((None, remove_code_file(auth)?)))
}

/// Why [`create_first`] made no account.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    /// Accounts exist already: sign in instead.
    #[error("an account exists already, so setup is closed: sign in instead")]
    AccountsExist,
    /// There is no setup code (none was made, or it was used).
    #[error("there is no setup code: run `blue-onyx-prism setup-code` on the server to get one")]
    NoCode,
    /// The code does not match.
    #[error(
        "that is not the setup code: run `blue-onyx-prism setup-code` on the server and type \
         what it prints"
    )]
    WrongCode,
    /// The name or password was refused.
    #[error(transparent)]
    Refused(#[from] Refused),
    /// Something else went wrong (the message says what).
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// Create the first account with the setup code: the code is checked, the password checked and
/// hashed (with `permit`, outside the lock), then under `auth/.lock` it is checked again that no
/// accounts exist and that the code matches, the account is written and the code deleted. Of
/// concurrent calls exactly one succeeds.
pub fn create_first(
    data_root: &Path,
    code: &str,
    name: &str,
    new_password: &str,
    permit: &password::Permit<'_>,
    now: u64,
) -> Result<User, SetupError> {
    let store = Store::open(data_root);
    // Cheap checks first, so a wrong code costs no hashing.
    let gate = |current: &Option<super::Users>, stored: Option<SetupCode>| {
        if current.is_some() {
            return Err(SetupError::AccountsExist);
        }
        match stored {
            None => Err(SetupError::NoCode),
            Some(c) if !c.matches(code) => Err(SetupError::WrongCode),
            Some(_) => Ok(()),
        }
    };
    gate(&store.load()?, read_code(data_root)?)?;
    let name = normalize_name(name)?;
    password::check(new_password, &name).map_err(Refused::from)?;
    let hash = password::hash(new_password, permit)?;
    store.locked(|auth, current| {
        if let Err(e) = gate(&current, read_in(auth)?) {
            return Ok((None, Err(e)));
        }
        let user = User::new(name, hash, now);
        let users = super::Users {
            format: super::FORMAT,
            users: vec![user.clone()],
        };
        // The account first: a failure after it leaves a code nobody can use, never setup
        // open with an account in place.
        super::write_users(auth, &users)?;
        remove_code_file(auth)?;
        Ok((None, Ok(user)))
    })?
}

#[cfg(test)]
mod tests;
