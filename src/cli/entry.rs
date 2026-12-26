//! What the two command line programs (`blue-onyx-prism`, `blue-onyx-prism-benchmark`) do before and
//! after a command, once for both: [`start`]. Not for the Windows service, which has no command line and
//! goes on after an error.

use super::{
    Cli, Command, RootRun, check_root_run, command_class, command_writes, config_arg, flush_logs,
    guard_preflight, preflight_config, shown,
};
use crate::backend::load_guard::{self, Class, Use};
use crate::config::Config;
use anyhow::Result;
use std::path::Path;
use std::process::ExitCode;

/// Run `body`, the command of `cli`, and map its end to the exit code. `own_name` is the program's name in
/// messages when it is not `blue-onyx-prism <command>`. Before the body, in this order: the check of a run
/// as root (nothing is read or made before it), the time zone, the load guard and the folders of an
/// elevated run. After it, on stderr: its error, what the load guard refused, and the messages of a command
/// that set up no log.
pub fn start(
    own_name: Option<&str>,
    cli: Cli,
    body: impl FnOnce(Cli) -> Result<ExitCode>,
) -> ExitCode {
    let server = cli.command.is_none();
    let config = config_arg(&cli);
    let ready = prepare(own_name, &cli, config.as_deref());
    let began = ready.is_ok();
    let mut printed = String::new();
    let mut code = match ready.and_then(|()| body(cli)) {
        Ok(code) => code,
        Err(e) => {
            printed = format!("{e:#}");
            // The server's log can be a file or be collected, and has to hold the error. A command's is on
            // the terminal, where the line below says it.
            if server {
                tracing::error!("{printed}");
            }
            eprintln!("error: {printed}");
            // A refusal names the account to use instead: "as you ran this one" is wrong there.
            if began && !server && !printed.contains("refused: `") {
                shown::explain(&printed, config.as_deref());
            }
            ExitCode::FAILURE
        }
    };
    // S1d: a load or tool start the guard refused fails the run, also when the command went on
    // without it (`list-devices` shows "not available").
    for r in load_guard::refusals() {
        if !printed.contains(&r) {
            eprintln!("error: {r}");
        }
        code = ExitCode::FAILURE;
    }
    // Commands that never set up logging still show what config handling had to say (CO-11).
    for (level, msg) in crate::logbuf::take_early() {
        eprintln!("{level}: {msg}");
    }
    // The file log's last lines (RA-024): nothing else drops its writer guard.
    flush_logs();
    code
}

/// What comes before the command; `config` is the config file that was named.
fn prepare(own_name: Option<&str>, cli: &Cli, config: Option<&Path>) -> Result<()> {
    let (name, class) = command_class(cli.command.as_ref());
    let name = own_name.map_or(name, str::to_string);
    // Before anything is read or made there: root stays out of folders another account owns.
    check_root_run(
        &name,
        &command_writes(cli.command.as_ref()),
        config,
        RootRun::current(),
    )?;
    // Every command (training, benchmark, accounts, diagnostics, the server) shows times and
    // names files in the config's `timezone`, from its first log line on. A file that does not
    // parse leaves `local`; the command itself reports it when it reads the config.
    let file = config.map_or_else(Config::default_config_path, Path::to_path_buf);
    if let Some(c) = Config::parse_file(&file) {
        crate::clock::set(c.timezone);
    }
    // S1d: what this command may load or start, before anything does; an elevated run checks
    // the folders first.
    if load_guard::install(&name, class).is_elevated() {
        preflight(cli, class)?;
    }
    Ok(())
}

/// [`guard_preflight`] for this run, over [`preflight_config`] (the config the command reads, with
/// the server's `--openvino-dir` / `--onnxruntime-dir`). Nothing for a command that loads and starts
/// nothing. The console server checks its runtime folders before it starts (its tools only when a
/// job starts one: the choke point refuses that job).
fn preflight(cli: &Cli, class: Class) -> Result<()> {
    if !(class.allows(Use::Runtime) || class.allows(Use::Tools)) {
        return Ok(());
    }
    let config = preflight_config(cli)?;
    let class = if cli.command.is_none() {
        Class::LoadsRuntime
    } else {
        class
    };
    let training = matches!(cli.command, Some(Command::Train(_)));
    guard_preflight(&config, class, training).map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests;
