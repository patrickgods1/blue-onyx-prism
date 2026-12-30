//! Tests of what a run does beside the server ([`super`]): the address the log names for the first
//! account.

use super::*;

#[test]
fn the_first_account_is_made_at_an_address_that_answers() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let dir = crate::test_dirs::TempDir::new("sign-in");
    let start = |bind: &str| {
        let config = Config {
            download_dir: Some(dir.to_path_buf()),
            bind_address: bind.parse().unwrap(),
            https_port: 8443,
            ..Config::default()
        };
        prepare_sign_in(&config, &dir.join("config.json"));
    };
    // As in `config_store`'s test of the log: met here first, and with two subscribers.
    start("0.0.0.0");
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let elsewhere = " (or this server's address from another computer of the local network)";
    for (bind, url, elsewhere) in [
        ("0.0.0.0", "https://localhost:8443/setup", elsewhere),
        ("127.0.0.1", "https://localhost:8443/setup", ""),
        ("192.168.1.20", "https://192.168.1.20:8443/setup", elsewhere),
        ("fd00::5", "https://[fd00::5]:8443/setup", elsewhere),
    ] {
        let logged = crate::logbuf::LogBuffer::new(100);
        let _here =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(logged.clone()));
        start(bind);
        let entries = logged.since(0, None, 100).entries;
        let said = entries
            .iter()
            .find(|e| e.message.contains("no web UI accounts yet"))
            .unwrap_or_else(|| panic!("{bind}: {entries:?}"));
        assert!(
            said.message
                .contains(&format!("open {url}{elsewhere}. It asks")),
            "{bind}: {}",
            said.message
        );
    }
}
