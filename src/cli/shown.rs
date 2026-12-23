//! The commands the pages, the log and the errors show to a person: the whole line for this install
//! ([`shown`], [`shown_for`]) and how to run it there, worded once per system ([`ShownCommand::note`]).
//! For an error of a command run without the service's rights, which knows no config file and no
//! subcommand, [`if_refused`] says what to run it with.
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

/// The end of the sentence of an error about `path`, which belongs to the service: `; ` and
/// [`rights_hint`] when the system refused it, nothing for any other error.
pub fn if_refused(path: &Path, e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::PermissionDenied {
        format!("; {}", rights_hint(path))
    } else {
        String::new()
    }
}

/// How to run a command that was refused `path`, which belongs to the service, or how to give a file
/// that somebody put there back to it. The service can meet the same error itself, so it says "if
/// you ran a command".
pub fn rights_hint(path: &Path) -> String {
    let os = std::env::consts::OS;
    hint_for(
        os,
        crate::system_info::in_container(),
        &path.to_string_lossy(),
        &whose(path),
    )
}

/// Who a refused path belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Whose {
    /// Nothing says so (Windows).
    Unknown,
    /// The account this runs as.
    Own(String),
    /// Another account's: the path, or the nearest folder above it that can be looked at.
    Other(String),
    /// The path is `owner`'s in a folder of `service`: put there by somebody (a restored backup), so
    /// the service cannot read it, whoever runs the command.
    Foreign { owner: String, service: String },
}

#[cfg(unix)]
fn whose(path: &Path) -> Whose {
    use crate::backend::load_guard;
    use std::os::unix::fs::MetadataExt;
    let uid = |p: &Path| std::fs::metadata(p).ok().map(|m| m.uid());
    let name = |uid| load_guard::account_name_of(uid).unwrap_or_else(|| format!("#{uid}"));
    let Some((at, owner)) = path.ancestors().find_map(|p| Some((p, uid(p)?))) else {
        return Whose::Unknown;
    };
    let folder = path.parent().filter(|_| at == path).and_then(uid);
    match folder {
        _ if owner == load_guard::euid() => Whose::Own(name(owner)),
        // A folder of root's says nothing about the service.
        Some(service) if service != owner && service != 0 => Whose::Foreign {
            owner: name(owner),
            service: name(service),
        },
        _ => Whose::Other(name(owner)),
    }
}

#[cfg(not(unix))]
fn whose(_path: &Path) -> Whose {
    Whose::Unknown
}

/// The words of [`rights_hint`].
fn hint_for(os: &str, container: bool, path: &str, whose: &Whose) -> String {
    if container {
        return "if you ran a command, use `docker exec` without `--user`; otherwise the folder has to \
                belong to the user that the container runs as"
            .to_string();
    }
    if os == "windows" {
        return format!(
            "if you ran a command, run it again in {OPEN_AS_ADMIN}. If the service's own log says \
             this, run `icacls {} /reset` there: it gives the file the rights of its folder",
            powershell_quote(path)
        );
    }
    let account = match whose {
        Whose::Own(account) => {
            return format!(
                "it belongs to {account}, the account this runs as: give it back the right to read it"
            );
        }
        Whose::Foreign { owner, service } => {
            // chown takes a bare number for an account without a name.
            let to = quote_if_needed(service.trim_start_matches('#'));
            return format!(
                "it belongs to {owner}, but the service runs as {service}. Give it to the service: \
                 `sudo chown {to}: {}`",
                sh_quote(path)
            );
        }
        Whose::Other(account) => account.as_str(),
        Whose::Unknown => installed_account(os),
    };
    format!(
        "if you ran a command, run it again with `{}` in front",
        sudo_as(account)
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

    /// The hint names the account that owns the folder; for its own folder it asks for no other one,
    /// and a file that somebody put into the service's folder is given to the service.
    #[test]
    fn the_hint_says_how_for_this_system() {
        const FILE: &str = "/data/auth/it's.json";
        let other = |a: &str| Whose::Other(a.into());
        let foreign = |o: &str, s: &str| Whose::Foreign {
            owner: o.into(),
            service: s.into(),
        };
        for (os, container, whose, says, never) in [
            (
                "windows",
                false,
                Whose::Unknown,
                "PowerShell as administrator",
                "sudo",
            ),
            (
                "windows",
                false,
                Whose::Unknown,
                "`icacls '/data/auth/it''s.json' /reset`",
                "sudo",
            ),
            (
                "linux",
                false,
                other("blueonyx"),
                "`sudo -u blueonyx` in front",
                "docker",
            ),
            ("linux", false, other("root"), "`sudo` in front", "-u"),
            (
                "linux",
                false,
                other("#1001"),
                "`sudo -u '#1001'` in front",
                "docker",
            ),
            (
                "linux",
                false,
                other(r"DOM\pat"),
                r"`sudo -u 'DOM\pat'` in front",
                "docker",
            ),
            (
                "macos",
                false,
                Whose::Unknown,
                "`sudo -u _blueonyx` in front",
                "docker",
            ),
            (
                "macos",
                false,
                Whose::Own("pat".into()),
                "belongs to pat",
                "sudo",
            ),
            (
                "linux",
                false,
                foreign("root", "blueonyx"),
                r"belongs to root, but the service runs as blueonyx. Give it to the service: `sudo chown blueonyx: '/data/auth/it'\''s.json'`",
                "run it again",
            ),
            (
                "macos",
                false,
                foreign("pat", "_blueonyx"),
                "`sudo chown _blueonyx: '",
                "run it again",
            ),
            (
                "linux",
                false,
                foreign("root", "#1001"),
                "`sudo chown 1001: '",
                "run it again",
            ),
            ("linux", true, foreign("root", "x"), "docker exec", "sudo"),
        ] {
            let hint = hint_for(os, container, FILE, &whose);
            assert!(hint.contains(says) && !hint.contains(never), "{hint}");
        }
        // The folder above a file that is not there tells whose it is.
        #[cfg(unix)]
        {
            let dir = crate::test_dirs::TempDir::new("shown-owner");
            assert!(matches!(
                whose(&dir.join("no-such-folder").join("f")),
                Whose::Own(_)
            ));
            // Tests rarely run as root, to which everything is its own.
            if crate::backend::load_guard::euid() != 0 {
                let usr = whose(Path::new("/usr/no-such-file"));
                assert_eq!(usr, Whose::Other("root".into()));
            }
        }
        let other = std::io::Error::other("the disk is broken");
        assert_eq!(if_refused(Path::new("x"), &other), "");
    }
}
