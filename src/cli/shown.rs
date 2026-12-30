//! The commands the pages, the log and the errors show to a person: the whole line for this install
//! ([`shown`], [`shown_for`]) and how to run it there, worded once per system ([`ShownCommand::note`]).
//! For an error of a command run without the service's rights, which knows no config file and no
//! subcommand, [`if_refused`] says what to run it with. Under the short names in a command's own output,
//! [`explain`] (under an error [`explain_error`]) says once what they stand for.
//!
//! The people who read these install a service for their cameras and are no programmers: a note names
//! the window to open and what is asked there. Every note here has to hold for what the command line
//! does ([`super::root_run`], `backend::load_guard`) and for what the installers set up
//! (`packaging/`, `scripts/install_*`).

use std::path::Path;

/// The program's name, without `.exe`.
const CLI_NAME: &str = "blue-onyx-prism";

/// The container's name in `deploy/docker-compose.yml`; a container does not know its own.
const CONTAINER_NAME: &str = "blue-onyx-prism";

/// Where a shown command has to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandPlace<'a> {
    /// `windows`, `linux`, `macos`.
    pub os: &'a str,
    /// Folder of the running exe: the CLI sits beside the service exe, which has no CLI, and it
    /// is not on PATH.
    pub exe_dir: &'a str,
    pub config: &'a str,
    /// Account of the running service (Unix), for `sudo -u`.
    pub account: Option<&'a str>,
    /// In a container ([`crate::system_info::in_container`]): the command goes through the host's
    /// `docker exec`, which runs it as the container's user, the service's own.
    pub container: bool,
}

/// A command to copy and how to run it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShownCommand {
    pub command: String,
    pub note: String,
}

/// Quoted for PowerShell, the default Windows terminal: `'` keeps `$` and backticks literal. It takes
/// the typographic quotes U+2018 to U+201B for `'` too.
fn powershell_quote(s: &str) -> String {
    let mut quoted = String::from("'");
    for c in s.chars() {
        quoted.push(c);
        if matches!(c, '\'' | '\u{2018}'..='\u{201b}') {
            quoted.push(c);
        }
    }
    quoted.push('\'');
    quoted
}

/// Quoted for a POSIX shell.
fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Quoted for a POSIX shell where `s` needs it. The shell of a machine that runs Docker can be
/// PowerShell too, where a plain word is the only form both read alike.
fn quote_if_needed(s: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._:-".contains(c);
    if s.chars().all(plain) {
        s.to_string()
    } else {
        sh_quote(s)
    }
}

/// A Windows install as a service, which only administrators may read and change: the program under
/// Program Files, the data under ProgramData, or anywhere else (`install_service.ps1 -DataRoot`)
/// under the name both installers give the service's config file.
fn windows_system_install(place: &CommandPlace<'_>) -> bool {
    let (exe_dir, config) = (
        place.exe_dir.to_ascii_lowercase(),
        place.config.to_ascii_lowercase(),
    );
    exe_dir.contains("\\program files")
        || config.contains("\\programdata\\")
        || config.ends_with(crate::config::SERVICE_CONFIG_FILE)
}

/// Whether the program is the installed service: a person then needs its rights. Unix: its account is
/// the one the installers make or root, or the config lies in their data folder. Else a person
/// started it by hand; [`rights_hint`] catches a wrong guess.
fn installed(place: &CommandPlace<'_>) -> bool {
    if place.os == "windows" {
        return windows_system_install(place);
    }
    let data = if place.os == "macos" {
        "/usr/local/var/blue-onyx-prism/"
    } else {
        "/var/lib/blue-onyx-prism/"
    };
    let account = account_of(place);
    account == "root" || account == installed_account(place.os) || place.config.starts_with(data)
}

/// The account of the service at `place` (Unix); one nobody names is the installers'.
fn account_of<'a>(place: &CommandPlace<'a>) -> &'a str {
    place
        .account
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| installed_account(place.os))
}

/// Whether `subcommand` asks for something on the terminal.
fn asks(subcommand: &str) -> bool {
    matches!(
        subcommand.split_whitespace().next(),
        Some("hf-login" | "user")
    )
}

/// The command line that runs `subcommand` for the service at `place`, as the service's account.
/// `--config` goes before the subcommand: it is not a global option.
fn command_line(place: &CommandPlace<'_>, subcommand: &str) -> String {
    if place.os == "windows" {
        let exe = format!(
            "{}\\{CLI_NAME}.exe",
            place.exe_dir.trim_end_matches(['\\', '/'])
        );
        return format!(
            "& {} --config {} {subcommand}",
            powershell_quote(&exe),
            powershell_quote(place.config)
        );
    }
    let exe = format!("{}/{CLI_NAME}", place.exe_dir.trim_end_matches('/'));
    if place.container {
        // Without a terminal unless something is typed: with one the output has carriage returns.
        let terminal = if asks(subcommand) { "-it " } else { "" };
        return format!(
            "docker exec {terminal}{CONTAINER_NAME} {} --config {} {subcommand}",
            quote_if_needed(&exe),
            quote_if_needed(place.config)
        );
    }
    let rights = if installed(place) {
        format!("{} ", sudo_as(account_of(place)))
    } else {
        String::new()
    };
    format!(
        "{rights}{} --config {} {subcommand}",
        sh_quote(&exe),
        sh_quote(place.config)
    )
}

/// `sudo` for a command that has to run as `account`.
fn sudo_as(account: &str) -> String {
    if account == "root" {
        "sudo".to_string()
    } else {
        format!("sudo -u {}", quote_if_needed(account))
    }
}

/// The account the installers make for the service.
fn installed_account(os: &str) -> &'static str {
    if os == "macos" {
        "_blueonyx"
    } else {
        "blueonyx"
    }
}

/// How an administrator's PowerShell opens: Windows 11 and 10.
const OPEN_AS_ADMIN: &str = "PowerShell as administrator (right-click Start, then Terminal (Admin) or \
     Windows PowerShell (Admin))";

/// How to run a command shown for `place`.
fn how_to_run(place: &CommandPlace<'_>) -> String {
    if place.container {
        return format!(
            "Open a terminal on the machine that runs Docker, paste the command and press Enter. If \
             your container has another name than {CONTAINER_NAME}, put that name in. If Docker \
             answers \"permission denied\", put sudo in front."
        );
    }
    if place.os == "windows" {
        let window = if installed(place) {
            OPEN_AS_ADMIN
        } else {
            "PowerShell"
        };
        return format!("On the server, open {window}, paste the command and press Enter.");
    }
    if !installed(place) {
        return "Open a terminal on the server as the user who started the program, paste the command \
                and press Enter."
            .to_string();
    }
    "Open a terminal on the server, paste the command and press Enter. If sudo asks for a password, \
     it wants your own, the one you sign in to that computer with; nothing shows while you type it."
        .to_string()
}

/// `subcommand` for the service at `place`, and how to run it.
pub fn shown(place: &CommandPlace<'_>, subcommand: &str) -> ShownCommand {
    ShownCommand {
        command: command_line(place, subcommand),
        note: how_to_run(place),
    }
}

/// [`shown`] for this process, serving the config at `config`.
pub fn shown_for(config: &Path, subcommand: &str) -> ShownCommand {
    with_place(config, |place| shown(place, subcommand))
}

/// The command that downloads what the config at `config` needs, for `auto_download: false`. The
/// running service hears only of its own downloads, so its note ends with the restart.
pub fn fetch_for(config: &Path) -> ShownCommand {
    with_place(config, fetch_at)
}

fn fetch_at(place: &CommandPlace<'_>) -> ShownCommand {
    let mut c = shown(place, crate::resources::resolve::FETCH);
    c.note.push_str(&if place.container {
        format!(" Then restart the container: `docker restart {CONTAINER_NAME}`.")
    } else if installed(place) {
        " Then restart the service.".to_string()
    } else {
        " Then stop the program and start it again.".to_string()
    });
    c
}

/// `f` on where this process's CLI runs for the config at `config`.
pub fn with_place<T>(config: &Path, f: impl FnOnce(&CommandPlace<'_>) -> T) -> T {
    let config = std::path::absolute(config).unwrap_or_else(|_| config.to_path_buf());
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let account = account_here()
        .or_else(|| env("USER"))
        .or_else(|| env("LOGNAME"));
    f(&CommandPlace {
        os: std::env::consts::OS,
        exe_dir: &crate::exe_dir().to_string_lossy(),
        config: &config.to_string_lossy(),
        account: account.as_deref(),
        container: crate::system_info::in_container(),
    })
}

/// The name of the account this process runs as (Unix), which `USER` need not be.
#[cfg(unix)]
fn account_here() -> Option<String> {
    use crate::backend::load_guard;
    load_guard::account_name_of(load_guard::euid())
}

#[cfg(not(unix))]
fn account_here() -> Option<String> {
    None
}

/// Where a command that names others in its output or error runs ([`explain`]).
#[derive(Debug, Clone, Copy)]
struct ThisRun<'a> {
    os: &'a str,
    exe_dir: &'a str,
    container: bool,
    /// The program as it was typed (`argv[0]`), if known.
    typed: Option<&'a str>,
    /// The config file named on the command line; None: the one beside the program.
    config: Option<&'a str>,
}

/// On stderr under `text`, printed by a command to the person who ran it, when it names commands in
/// passing (`` `blue-onyx-prism setup-code` ``): what the name stands for here, since no installer puts
/// the program on the PATH, and how to run them. `config` is the config file that was named on the command
/// line.
pub fn explain(text: &str, config: Option<&Path>) {
    with_this_run(config, &|run| {
        if let Some(line) = explained(text, run) {
            eprintln!("{line}\n{}", how(run));
        }
    });
}

/// [`explain`] for the text of an error: only what the name stands for. How to run it is the error's to
/// say, which may ask for administrator rights or another account.
pub fn explain_error(text: &str, config: Option<&Path>) {
    with_this_run(config, &|run| {
        if let Some(line) = explained(text, run) {
            eprintln!("{line}");
        }
    });
}

/// Call `say` with where this process runs.
fn with_this_run(config: Option<&Path>, say: &dyn Fn(&ThisRun<'_>)) {
    let typed = std::env::args_os().next();
    let config = config.map(|c| std::path::absolute(c).unwrap_or_else(|_| c.to_path_buf()));
    let exe_dir = crate::exe_dir();
    let exe_dir = exe_dir.to_string_lossy();
    say(&ThisRun {
        os: std::env::consts::OS,
        exe_dir: &exe_dir,
        container: crate::system_info::in_container(),
        typed: typed.as_deref().and_then(|t| t.to_str()),
        config: config.as_deref().and_then(Path::to_str),
    });
}

/// The line on what the short name stands for; None when `text` names no command, or the short name works
/// as it is.
fn explained(text: &str, run: &ThisRun<'_>) -> Option<String> {
    if !text.contains(&format!("`{CLI_NAME} ")) {
        return None;
    }
    let start = stands_for(run)?;
    // The line starts with PowerShell's `&`.
    let shell = if run.os == "windows" && !run.container {
        " (in PowerShell)"
    } else {
        ""
    };
    Some(format!(
        "In the commands above, {CLI_NAME} stands for{shell}: {start}"
    ))
}

/// How to run the commands that normal output names.
fn how(run: &ThisRun<'_>) -> &'static str {
    if run.container {
        "Run them on the machine that runs Docker."
    } else {
        "Run them as you ran this one: in the same window, as the same account."
    }
}

/// The start of a command line for `run`, before the subcommand; None when it is the bare name.
fn stands_for(run: &ThisRun<'_>) -> Option<String> {
    if run.container {
        let exe = format!("{}/{CLI_NAME}", run.exe_dir.trim_end_matches('/'));
        let config = run
            .config
            .map_or_else(String::new, |c| format!(" --config {}", quote_if_needed(c)));
        // `-it`: some of the commands ask for something.
        return Some(format!(
            "docker exec -it {CONTAINER_NAME} {}{config}",
            quote_if_needed(&exe)
        ));
    }
    let windows = run.os == "windows";
    let quote = |s: &str| {
        if windows {
            powershell_quote(s)
        } else {
            quote_if_needed(s)
        }
    };
    let separators: &[char] = if windows { &['/', '\\'] } else { &['/'] };
    let program = match run.typed.filter(|t| !t.is_empty()) {
        Some(typed) => {
            let (dir, name) = typed.split_at(typed.rfind(separators).map_or(0, |i| i + 1));
            // The benchmark's own program has no other command: the main one is beside it.
            format!(
                "{dir}{}",
                name.replacen("blue-onyx-prism-benchmark", CLI_NAME, 1)
            )
        }
        None => format!("{}/{CLI_NAME}", run.exe_dir),
    };
    if run.config.is_none() && !program.contains(separators) {
        return None;
    }
    let call = if windows { "& " } else { "" };
    let config = run
        .config
        .map_or_else(String::new, |c| format!(" --config {}", quote(c)));
    Some(format!("{call}{}{config}", quote(&program)))
}

/// The end of the sentence of an error about a file of the service: `; ` and [`rights_hint`] when the
/// system refused it, nothing for any other error.
pub fn if_refused(e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::PermissionDenied {
        format!("; {}", rights_hint())
    } else {
        String::new()
    }
}

/// What to do when the system refuses a file of the service. The service can meet the error itself,
/// so it says "if you ran a command", and the guide has the repair.
pub fn rights_hint() -> String {
    hint_for(std::env::consts::OS, crate::system_info::in_container())
}

/// The words of [`rights_hint`]: fixed per system, since who owns the file does not say which
/// account the service has.
fn hint_for(os: &str, container: bool) -> String {
    let again = if container {
        "use `docker exec` without `--user`".to_string()
    } else if os == "windows" {
        format!("run it again in {OPEN_AS_ADMIN}")
    } else {
        format!(
            "run it again with `{}` in front (or the account you chose for the service)",
            sudo_as(installed_account(os))
        )
    };
    format!(
        "if you ran a command, {again}. If the service's own log says this, or the command still \
         fails, see \"The service may not read its own files\" \
         (https://github.com/patrickgods1/blue-onyx-prism/blob/main/docs/guides/troubleshooting.md#the-service-may-not-read-its-own-files)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINUX: CommandPlace<'_> = CommandPlace {
        os: "linux",
        exe_dir: "/opt/blue-onyx-prism",
        config: "/var/lib/blue-onyx-prism/blue_onyx_prism_config.json",
        account: Some("blueonyx"),
        container: false,
    };
    const DOCKER: CommandPlace<'_> = CommandPlace {
        os: "linux",
        exe_dir: "/app",
        config: "/app/config/blue_onyx_prism_config.json",
        account: None,
        container: true,
    };

    /// Every place a command is shown for: the line, and the words its note must and must not hold.
    #[test]
    fn a_command_and_how_to_run_it_per_system() {
        const ADMIN: &str = "as administrator";
        struct Case<'a> {
            place: CommandPlace<'a>,
            subcommand: &'a str,
            line: &'a str,
            says: &'a [&'a str],
            never: &'a [&'a str],
        }
        let windows = |exe_dir, config| CommandPlace {
            os: "windows",
            exe_dir,
            config,
            account: Some("BLUE$"),
            container: false,
        };
        let cases = [
            // The MSI.
            Case {
                place: windows(
                    r"C:\Program Files\Blue Onyx Prism\",
                    r"C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json",
                ),
                subcommand: "setup-code",
                line: r"& 'C:\Program Files\Blue Onyx Prism\blue-onyx-prism.exe' --config 'C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json' setup-code",
                says: &["PowerShell", ADMIN, "right-click Start", "press Enter"],
                never: &["sudo", "docker"],
            },
            // install_service.ps1 with -DataRoot, the program outside Program Files.
            Case {
                place: windows(
                    r"D:\Prism",
                    r"D:\PrismData\blue_onyx_prism_config_service.json",
                ),
                subcommand: "setup-code",
                line: r"& 'D:\Prism\blue-onyx-prism.exe' --config 'D:\PrismData\blue_onyx_prism_config_service.json' setup-code",
                says: &["PowerShell", ADMIN],
                never: &["sudo"],
            },
            // Unpacked and started by hand; a path with a space and a quote.
            Case {
                place: windows(
                    r"C:\Users\Pat\Pat's cams",
                    r"C:\Users\Pat\Pat's cams\blue_onyx_prism_config.json",
                ),
                subcommand: "hf-login",
                line: r"& 'C:\Users\Pat\Pat''s cams\blue-onyx-prism.exe' --config 'C:\Users\Pat\Pat''s cams\blue_onyx_prism_config.json' hf-login",
                says: &["PowerShell", "press Enter"],
                never: &[ADMIN, "sudo"],
            },
            // The deb and rpm packages.
            Case {
                place: LINUX,
                subcommand: "user reset-password NAME",
                line: "sudo -u blueonyx '/opt/blue-onyx-prism/blue-onyx-prism' --config '/var/lib/blue-onyx-prism/blue_onyx_prism_config.json' user reset-password NAME",
                says: &["terminal on the server", "sudo", "password"],
                never: &["PowerShell", "docker", "service's account"],
            },
            // A service of an administrator's own, its data where the packages keep theirs.
            Case {
                place: CommandPlace {
                    account: Some("DOM\\cams"),
                    ..LINUX
                },
                subcommand: "setup-code",
                line: "sudo -u 'DOM\\cams' '/opt/blue-onyx-prism/blue-onyx-prism' --config '/var/lib/blue-onyx-prism/blue_onyx_prism_config.json' setup-code",
                says: &["terminal on the server", "sudo"],
                never: &["PowerShell"],
            },
            // Unpacked and started by hand: the plain command, for that user.
            Case {
                place: CommandPlace {
                    exe_dir: "/home/pat/prism",
                    config: "/home/pat/prism/blue_onyx_prism_config.json",
                    account: Some("pat"),
                    ..LINUX
                },
                subcommand: "setup-code",
                line: "'/home/pat/prism/blue-onyx-prism' --config '/home/pat/prism/blue_onyx_prism_config.json' setup-code",
                says: &[
                    "terminal on the server",
                    "as the user who started the program",
                ],
                never: &["sudo", "PowerShell"],
            },
            // A service that runs as root: no `-u`.
            Case {
                place: CommandPlace {
                    account: Some("root"),
                    ..LINUX
                },
                subcommand: "setup-code",
                line: "sudo '/opt/blue-onyx-prism/blue-onyx-prism' --config '/var/lib/blue-onyx-prism/blue_onyx_prism_config.json' setup-code",
                says: &["terminal on the server", "sudo"],
                never: &["PowerShell"],
            },
            // macOS, no account in the environment: the one the installer makes; quotes in a path.
            Case {
                place: CommandPlace {
                    os: "macos",
                    exe_dir: "/usr/local/blue-onyx-prism/",
                    config: "/Library/Application Support/it's.json",
                    account: Some(" "),
                    container: false,
                },
                subcommand: "setup-code",
                line: r"sudo -u _blueonyx '/usr/local/blue-onyx-prism/blue-onyx-prism' --config '/Library/Application Support/it'\''s.json' setup-code",
                says: &["terminal on the server", "sudo"],
                never: &["PowerShell"],
            },
            // A container: no terminal for a command that asks nothing, or its output has CRs.
            Case {
                place: DOCKER,
                subcommand: "setup-code",
                line: "docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json setup-code",
                says: &[
                    "runs Docker",
                    "another name",
                    "\"permission denied\", put sudo in front",
                ],
                never: &["PowerShell", "service's account"],
            },
            Case {
                place: DOCKER,
                subcommand: "admin-token",
                line: "docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json admin-token",
                says: &["runs Docker"],
                never: &[],
            },
            Case {
                place: DOCKER,
                subcommand: "user reset-password NAME",
                line: "docker exec -it blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json user reset-password NAME",
                says: &["runs Docker"],
                never: &[],
            },
            // Only what needs it is quoted, for PowerShell and sh alike.
            Case {
                place: CommandPlace {
                    config: "/app/my config/c.json",
                    ..DOCKER
                },
                subcommand: "hf-login",
                line: "docker exec -it blue-onyx-prism /app/blue-onyx-prism --config '/app/my config/c.json' hf-login",
                says: &["runs Docker"],
                never: &[],
            },
        ];
        let mut wrong = Vec::new();
        for c in &cases {
            let got = shown(&c.place, c.subcommand);
            if got.command != c.line {
                wrong.push(format!("line: {}\n want: {}", got.command, c.line));
            }
            for w in c.says.iter().filter(|w| !got.note.contains(**w)) {
                wrong.push(format!("note without '{w}': {}", got.note));
            }
            for w in c.never.iter().filter(|w| got.note.contains(**w)) {
                wrong.push(format!("note with '{w}': {}", got.note));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The name in the command is the one Docker Compose gives the container.
    #[test]
    fn the_container_name_is_compose_s() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/deploy/docker-compose.yml");
        let text = std::fs::read_to_string(file).unwrap();
        assert!(
            text.contains(&format!("container_name: {CONTAINER_NAME}\n")),
            "{CONTAINER_NAME}"
        );
    }

    /// PowerShell ends a string at a typographic quote too.
    #[test]
    fn every_quote_of_powershell_is_doubled() {
        for q in ['\'', '\u{2018}', '\u{2019}', '\u{201a}', '\u{201b}'] {
            assert_eq!(powershell_quote(&format!("a{q}b")), format!("'a{q}{q}b'"));
        }
    }

    /// N73: the short names in a command's own output are explained once, with the program as it was
    /// typed and the config file that was named; where the short name works, nothing is said.
    #[test]
    fn the_short_names_of_a_commands_output_are_explained() {
        let text = "no accounts yet; run `blue-onyx-prism setup-code`";
        let sh = ThisRun {
            os: "linux",
            exe_dir: "/opt/blue-onyx-prism",
            container: false,
            typed: Some("/opt/blue-onyx-prism/blue-onyx-prism"),
            config: Some("/var/lib/my cams/c.json"),
        };
        let docker = ThisRun {
            exe_dir: "/app",
            container: true,
            typed: Some("/app/blue-onyx-prism"),
            config: Some("/app/config/c.json"),
            ..sh
        };
        let windows = ThisRun {
            os: "windows",
            exe_dir: r"C:\Prism",
            typed: Some(r"C:\Program Files\Prism\blue-onyx-prism-benchmark.exe"),
            config: Some(r"C:\Data\c.json"),
            ..sh
        };
        for (run, want) in [
            (
                sh,
                Some("/opt/blue-onyx-prism/blue-onyx-prism --config '/var/lib/my cams/c.json'"),
            ),
            (
                ThisRun {
                    typed: Some("./blue-onyx-prism-benchmark"),
                    config: None,
                    ..sh
                },
                Some("./blue-onyx-prism"),
            ),
            (
                ThisRun {
                    typed: Some("blue-onyx-prism"),
                    config: None,
                    ..sh
                },
                None,
            ),
            (
                ThisRun {
                    typed: Some("blue-onyx-prism"),
                    config: Some("/c.json"),
                    ..sh
                },
                Some("blue-onyx-prism --config /c.json"),
            ),
            (
                docker,
                Some(
                    "docker exec -it blue-onyx-prism /app/blue-onyx-prism --config /app/config/c.json",
                ),
            ),
            (
                windows,
                Some(r"& 'C:\Program Files\Prism\blue-onyx-prism.exe' --config 'C:\Data\c.json'"),
            ),
        ] {
            let shell = if run.os == "windows" {
                " (in PowerShell)"
            } else {
                ""
            };
            let want = want
                .map(|w| format!("In the commands above, blue-onyx-prism stands for{shell}: {w}"));
            assert_eq!(explained(text, &run), want, "{run:?}");
        }
        // An error that asks for other rights: its line does not say to run it as before.
        let error = crate::service_ctl::admin_rights_error(crate::service_ctl::Action::Start);
        let line = explained(&format!("{error:#}"), &windows).unwrap();
        assert!(
            line.contains("(in PowerShell): & 'C:\\Program Files"),
            "{line}"
        );
        assert!(!line.contains("as you ran this one"), "{line}");
        assert!(how(&sh).contains("as you ran this one") && how(&docker).contains("Docker"));
        assert_eq!(explained("nothing to run", &sh), None);
        // A text with the whole line needs nothing more.
        let whole = "run `sudo -u blueonyx '/opt/blue-onyx-prism/blue-onyx-prism' setup-code`";
        assert_eq!(explained(whole, &sh), None);
    }

    /// The fetch command is not done until the service is started again.
    #[test]
    fn the_fetch_command_ends_with_the_restart() {
        let hand = CommandPlace {
            exe_dir: "/home/pat/prism",
            config: "/home/pat/prism/c.json",
            account: Some("pat"),
            ..LINUX
        };
        for (place, end) in [
            (LINUX, "Then restart the service."),
            (DOCKER, "`docker restart blue-onyx-prism`."),
            (hand, "Then stop the program and start it again."),
        ] {
            let c = fetch_at(&place);
            assert!(c.command.ends_with(" fetch --for-config"), "{}", c.command);
            assert!(c.note.ends_with(end), "{}", c.note);
        }
    }

    /// The hint is fixed per system and always names the guide's repair, whose heading is there.
    #[test]
    fn the_hint_says_how_for_this_system() {
        for (os, container, says, never) in [
            ("windows", false, "PowerShell as administrator", "sudo"),
            ("linux", false, "`sudo -u blueonyx` in front", "docker"),
            ("macos", false, "`sudo -u _blueonyx` in front", "docker"),
            ("linux", true, "`docker exec` without `--user`", "sudo"),
        ] {
            let hint = hint_for(os, container);
            assert!(hint.contains(says) && !hint.contains(never), "{hint}");
            assert!(
                hint.contains("troubleshooting.md#the-service-may-not-read-its-own-files"),
                "{hint}"
            );
        }
        let guide = include_str!("../../docs/guides/troubleshooting.md");
        assert!(guide.contains("\n## The service may not read its own files\n"));
        let other = std::io::Error::other("the disk is broken");
        assert_eq!(if_refused(&other), "");
    }
}
