//! Tests of the logging setup ([`super`]): the flush at the end, the level that follows the config, and
//! a log folder that cannot be used.

use super::*;
use crate::cli::tests::temp_cfg;
use crate::config::Config;

/// RA-024: a line queued on the non-blocking file writer reaches the file once
/// `flush_logs` returns, with no `LogReloadHandle` dropped (the forced-exit paths run no
/// destructors), and a second call is a no-op.
#[test]
fn flush_logs_writes_the_queued_tail() {
    #[derive(Clone, Default)]
    struct Sink(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            // Slow, so the line is still queued when `flush_logs` starts.
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let sink = Sink::default();
    let (mut writer, guard) = tracing_appender::non_blocking(sink.clone());
    keep_log_guard(guard);
    for i in 0..5 {
        std::io::Write::write_all(&mut writer, format!("line {i}\n").as_bytes()).unwrap();
    }
    flush_logs();
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    assert!(text.ends_with("line 4\n"), "{text:?}");
    assert!(LOG_GUARD.lock().unwrap().is_none());
    flush_logs();
}

/// The config is read once the level's lock is held: a caller that had to wait for it sets what
/// the store holds by then, not what it held before.
#[test]
fn the_log_follows_the_newest_config() {
    use crate::config_store::ConfigStore;
    use crate::sync::LockExt;
    let _zone = crate::clock::TEST_LOCK.lock_recover();
    let zone_before = crate::clock::zone();
    let path = temp_cfg();
    let store = ConfigStore::new(Config::default(), path.clone());
    let log = LogReloadHandle::detached(LogLevel::Info);
    std::thread::scope(|s| {
        let other = log.level.lock_recover();
        let waits = s.spawn(|| log.follow(&store).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(200));
        let edit = |c: &mut Config| {
            c.log_level = LogLevel::Debug;
            c.timezone = "Asia/Tokyo".parse()?;
            Ok(())
        };
        store.update("test", edit).unwrap();
        drop(other);
        waits.join().unwrap();
    });
    let zone = crate::clock::set(zone_before);
    assert_eq!(log.level(), LogLevel::Debug);
    assert_eq!(zone, store.read().timezone);
    let _ = std::fs::remove_file(&path);
}

/// CO-11: an unusable log directory is an error of the appender only; the caller falls
/// back to stdout.
#[cfg(unix)]
#[test]
fn unusable_log_dir_is_reported_not_panicking() {
    let dir = temp_cfg().with_file_name("a-file");
    std::fs::write(&dir, "x").unwrap();
    let err = format!(
        "{:#}",
        file_appender(&dir.join("logs"), LogFormat::Text)
            .err()
            .unwrap()
    );
    assert!(err.contains("could not create the log directory"), "{err}");
    let ok = temp_cfg().with_file_name("logs");
    assert!(file_appender(&ok, LogFormat::Text).is_ok());
    assert!(ok.is_dir());
    let _ = std::fs::remove_dir_all(ok.parent().unwrap());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}
