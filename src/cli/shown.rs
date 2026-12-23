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

/// Quoted for PowerShell, the default Windows terminal: `'` keeps `$` and backticks literal.
fn powershell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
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
    let account = place
        .account
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| installed_account(place.os));
    format!(
        "{} {} --config {} {subcommand}",
        sudo_as(account, &sh_quote(account)),
        sh_quote(&exe),
        sh_quote(place.config)
    )
}

/// `sudo` for a command that has to run as `account`, written `name` in it.
fn sudo_as(account: &str, name: &str) -> String {
    if account == "root" {
        "sudo".to_string()
    } else {
        format!("sudo -u {name}")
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
             your container has another name than {CONTAINER_NAME}, put that name in."
        );
    }
    if place.os == "windows" {
        let window = if windows_system_install(place) {
            OPEN_AS_ADMIN
        } else {
            "PowerShell"
        };
        return format!("On the server, open {window}, paste the command and press Enter.");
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

/// `f` on where this process's CLI runs for the config at `config`.
pub fn with_place<T>(config: &Path, f: impl FnOnce(&CommandPlace<'_>) -> T) -> T {
    let config = std::path::absolute(config).unwrap_or_else(|_| config.to_path_buf());
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let account = env("USER").or_else(|| env("LOGNAME"));
    f(&CommandPlace {
        os: std::env::consts::OS,
        exe_dir: &crate::exe_dir().to_string_lossy(),
        config: &config.to_string_lossy(),
        account: account.as_deref(),
        container: crate::system_info::in_container(),
    })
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

/// How to run a command that was refused `path`, which belongs to the service. The service can meet
/// the same error itself, so it says "if you ran a command".
pub fn rights_hint(path: &Path) -> String {
    let owner = owner_of(path);
    hint_for(
        std::env::consts::OS,
        crate::system_info::in_container(),
        owner.as_ref().map(|(name, own)| (name.as_str(), *own)),
    )
}

/// The account that `path` belongs to, or the nearest folder above it that this account may look at,
/// and whether that is this account. `None` where nothing says so (Windows).
#[cfg(unix)]
fn owner_of(path: &Path) -> Option<(String, bool)> {
    use crate::backend::load_guard;
    use std::os::unix::fs::MetadataExt;
    let meta = path.ancestors().find_map(|p| std::fs::metadata(p).ok())?;
    let name =
        load_guard::account_name_of(meta.uid()).unwrap_or_else(|| format!("#{}", meta.uid()));
    Some((name, meta.uid() == load_guard::euid()))
}

#[cfg(not(unix))]
fn owner_of(_path: &Path) -> Option<(String, bool)> {
    None
}

/// The words of [`rights_hint`]: `owner` is the account the path belongs to and whether the program
/// runs as it.
fn hint_for(os: &str, container: bool, owner: Option<(&str, bool)>) -> String {
    match owner {
        _ if container => {
            "if you ran a command, use `docker exec` without `--user`; otherwise the \
             folder has to belong to the user that the container runs as"
                .to_string()
        }
        _ if os == "windows" => {
            format!("if you ran a command, run it again in {OPEN_AS_ADMIN}")
        }
        Some((account, true)) => {
            format!(
                "it belongs to {account}, the account this runs as: give it back the right to read it"
            )
        }
        other => {
            let account = other.map_or_else(|| installed_account(os), |(account, _)| account);
            format!(
                "if you ran a command, run it again with `{}` in front",
                sudo_as(account, account)
            )
        }
    }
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
                line: "sudo -u 'blueonyx' '/opt/blue-onyx-prism/blue-onyx-prism' --config '/var/lib/blue-onyx-prism/blue_onyx_prism_config.json' user reset-password NAME",
                says: &["terminal on the server", "sudo", "password"],
                never: &["PowerShell", "docker", "service's account"],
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
                line: r"sudo -u '_blueonyx' '/usr/local/blue-onyx-prism/blue-onyx-prism' --config '/Library/Application Support/it'\''s.json' setup-code",
                says: &["terminal on the server", "sudo"],
                never: &["PowerShell"],
            },
            // A container: no terminal for a command that asks nothing, or its output has CRs.
            Case {
                place: DOCKER,
                subcommand: "setup-code",
                line: "docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json setup-code",
                says: &["runs Docker", "another name"],
                never: &["PowerShell", "sudo", "service's account"],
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

    /// The hint names the account that owns the folder; for its own folder it asks for no other one.
    #[test]
    fn the_hint_says_how_for_this_system() {
        for (os, container, owner, says, never) in [
            (
                "windows",
                false,
                None,
                "PowerShell as administrator",
                "sudo",
            ),
            (
                "linux",
                false,
                Some(("blueonyx", false)),
                "`sudo -u blueonyx` in front",
                "docker",
            ),
            (
                "linux",
                false,
                Some(("root", false)),
                "`sudo` in front",
                "-u",
            ),
            (
                "macos",
                false,
                None,
                "`sudo -u _blueonyx` in front",
                "docker",
            ),
            (
                "macos",
                false,
                Some(("pat", true)),
                "belongs to pat",
                "sudo",
            ),
            ("linux", true, Some(("root", false)), "docker exec", "sudo"),
        ] {
            let hint = hint_for(os, container, owner);
            assert!(hint.contains(says) && !hint.contains(never), "{hint}");
        }
        // The folder above a file that is not there tells whose it is.
        #[cfg(unix)]
        {
            let owner = |p: &Path| owner_of(p).unwrap();
            assert_eq!(owner(Path::new("/usr/no-such-file")).0, "root");
            let dir = crate::test_dirs::TempDir::new("shown-owner");
            assert!(owner(&dir.join("no-such-folder").join("f")).1);
        }
        let other = std::io::Error::other("the disk is broken");
        assert_eq!(if_refused(Path::new("x"), &other), "");
    }
}
