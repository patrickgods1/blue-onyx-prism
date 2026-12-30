//! Tests of what comes before and after a command ([`super`]): the config's time zone, and where its
//! error goes.

use super::*;
use crate::logbuf::LogBuffer;
use crate::test_dirs::TempDir;
use clap::Parser;
use tracing_subscriber::layer::SubscriberExt;

/// The benchmark's own program shows its times in the config's zone too, from the start.
#[test]
fn the_benchmark_program_runs_in_the_zone_of_its_config() {
    if !crate::test_dirs::in_own_process(
        "cli::entry::tests::the_benchmark_program_runs_in_the_zone_of_its_config",
    ) {
        return;
    }
    let dir = TempDir::new("entry-zone");
    let file = dir.join("c.json");
    let zone: crate::clock::Zone = "+08:00".parse().unwrap();
    assert_ne!(crate::clock::zone(), zone);
    Config {
        timezone: zone,
        ..Default::default()
    }
    .save(&file)
    .unwrap();
    let cli = Cli::parse_from([
        "x",
        "benchmark",
        "--list-datasets",
        "--config",
        file.to_str().unwrap(),
    ]);
    let mut seen = None;
    let code = start(Some("blue-onyx-prism-benchmark"), cli, |_| {
        seen = Some(crate::clock::zone());
        Ok(ExitCode::SUCCESS)
    });
    assert_eq!(seen, Some(zone));
    assert_eq!(code, ExitCode::SUCCESS);
}

/// N74: a command's error is on the terminal once; only the server's goes into the log as well.
#[test]
fn only_the_server_logs_its_error() {
    if !crate::test_dirs::in_own_process("cli::entry::tests::only_the_server_logs_its_error") {
        return;
    }
    let dir = TempDir::new("entry-error");
    let file = dir.join("c.json");
    Config::default().save(&file).unwrap();
    let logged = |command: &[&str]| {
        let mut argv = vec!["x", "--config", file.to_str().unwrap()];
        argv.extend_from_slice(command);
        let cli = Cli::parse_from(argv);
        let log = LogBuffer::new(50);
        let code = tracing::subscriber::with_default(
            tracing_subscriber::registry().with(log.clone()),
            || start(None, cli, |_| anyhow::bail!("it did not work")),
        );
        assert_eq!(code, ExitCode::FAILURE, "{command:?}");
        let page = log.since(0, None, usize::MAX);
        let errors = page.entries.iter();
        errors
            .filter(|e| e.level == "ERROR" && e.message.contains("it did not work"))
            .count()
    };
    assert_eq!(logged(&["list-resources"]), 0);
    assert_eq!(logged(&[]), 1);
}
