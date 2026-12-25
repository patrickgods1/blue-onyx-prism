//! Tests of the account commands ([`super`]): what they read from stdin, and the setup code.

use super::*;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn config() -> (Scratch, Config) {
    let d = std::env::temp_dir().join(format!("bo_usercmd_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    let config = Config {
        download_dir: Some(d.clone()),
        ..Default::default()
    };
    (Scratch(d), config)
}

fn run(config: &Config, cmd: UserCommand, stdin: &str) -> Result<String> {
    let mut out = Vec::new();
    let mut pw = Lines(std::io::Cursor::new(stdin.as_bytes().to_vec()));
    user(config, &cmd, &mut pw, &mut out)?;
    Ok(String::from_utf8(out).unwrap())
}

const PW: &str = "correct horse battery staple violet";

#[test]
fn stdin_lines_lose_only_their_line_ending() {
    let mut r = std::io::Cursor::new(b"  two spaces  \r\nnext\nlast".to_vec());
    assert_eq!(read_line_password(&mut r).unwrap(), "  two spaces  ");
    assert_eq!(read_line_password(&mut r).unwrap(), "next");
    assert_eq!(read_line_password(&mut r).unwrap(), "last");
    assert!(read_line_password(&mut r).is_err(), "end of input");
}

#[test]
fn user_commands_through_stdin() {
    let (_d, config) = config();
    let said = run(&config, UserCommand::List, "").unwrap();
    assert!(said.contains("No accounts yet"), "{said}");
    let said = run(
        &config,
        UserCommand::Add {
            name: "Alice".into(),
        },
        &format!("{PW}\n"),
    )
    .unwrap();
    assert!(said.contains("Added the account alice"), "{said}");
    assert!(!said.contains(PW));
    let store = Store::open(&config.data_root());
    let users = store.load().unwrap().unwrap();
    let alice = users.get("alice").unwrap();
    let p = password::acquire(Duration::from_secs(60)).unwrap();
    assert!(password::verify(&alice.hash, PW, &p).unwrap());
    drop(p);

    // A taken name is refused before any password is read; a bad password is refused.
    let e = run(
        &config,
        UserCommand::Add {
            name: "alice".into(),
        },
        "",
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("exists already"), "{e:#}");
    let e = run(&config, UserCommand::Add { name: "bob".into() }, "short\n").unwrap_err();
    let msg = format!("{e:#}");
    assert!(
        msg.contains("at least 15") && !msg.contains("short"),
        "{msg}"
    );
    assert_eq!(msg.matches("at least 15").count(), 1, "said once: {msg}");
    let e = run(&config, UserCommand::Add { name: "bob".into() }, "").unwrap_err();
    assert!(format!("{e:#}").contains("no password on stdin"), "{e:#}");
    run(
        &config,
        UserCommand::Add { name: "bob".into() },
        "another fine passphrase here\r\n",
    )
    .unwrap();

    let list = run(&config, UserCommand::List, "").unwrap();
    assert!(list.contains("alice") && list.contains("bob"), "{list}");
    assert!(!list.contains("$argon2"), "never hashes: {list}");

    run(&config, UserCommand::Unlock { name: "bob".into() }, "").unwrap();
    let before = store
        .load()
        .unwrap()
        .unwrap()
        .get("bob")
        .unwrap()
        .generation;
    let said = run(
        &config,
        UserCommand::ResetPassword { name: "BOB".into() },
        "a brand new passphrase for him\n",
    )
    .unwrap();
    assert!(said.contains("sessions end"), "{said}");
    let bob = store.load().unwrap().unwrap().get("bob").unwrap().clone();
    assert_eq!(bob.generation, before + 1);
    let e = run(
        &config,
        UserCommand::ResetPassword {
            name: "carol".into(),
        },
        "",
    )
    .unwrap_err();
    assert!(
        format!("{e:#}").contains("no account has that name"),
        "{e:#}"
    );

    run(&config, UserCommand::Remove { name: "bob".into() }, "").unwrap();
    let e = run(
        &config,
        UserCommand::Remove {
            name: "alice".into(),
        },
        "",
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("last account"), "{e:#}");
}

#[test]
fn setup_code_prints_a_code_until_an_account_exists() {
    let (_d, config) = config();
    let text = setup_code(&config).unwrap();
    let code = setup::read_code(&config.data_root()).unwrap().unwrap();
    assert!(text.contains(&code.grouped()), "{text}");
    assert!(text.contains("SHA-256 fingerprint"), "{text}");
    assert!(text.contains(&format!("https://localhost:{}/", config.https_port)));
    // Asked again: the same code. The address is one the service answers on.
    let on_one_address = Config {
        bind_address: "192.168.1.20".parse().unwrap(),
        ..config.clone()
    };
    let text = setup_code(&on_one_address).unwrap();
    assert!(text.contains(&code.grouped()), "{text}");
    assert!(text.contains("https://192.168.1.20:"), "{text}");
    assert!(!text.contains("https://localhost"), "{text}");
    run(
        &config,
        UserCommand::Add {
            name: "alice".into(),
        },
        &format!("{PW}\n"),
    )
    .unwrap();
    let e = format!("{:#}", setup_code(&config).unwrap_err());
    assert!(e.contains("accounts exist already"), "{e}");
}
