//! Classifies a failed child process of the export (the env self-check, the export script, uv)
//! or of a training-environment script (training, auto-label, import: [`FailureContext::task`])
//! from its last output lines ([`ChildFailed::lines`]) into a message with the likely cause and
//! the next action. Pure; an unclassified failure keeps the plain "failed; last output" text.

use super::vc_runtime::{FileVersion, VC_REDIST_URL, torch_min};
use super::*;

/// What the classifier knows besides the output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FailureContext<'a> {
    /// The export runs on Windows.
    pub windows: bool,
    /// System32's `msvcp140.dll` version (None: missing or not probed).
    pub system_msvcp140: Option<FileVersion>,
    /// `<data root>/tools`.
    pub tools: &'a Path,
    /// The child is our Python script (self-check or export), whose own lines start with
    /// `[export_model]`.
    pub python_script: bool,
    /// What ran, for the memory and disk messages: "export", "training", "auto-label",
    /// "import" or "training environment setup" ("the training ran out of memory ... then train
    /// again"; another task: "then try again").
    pub task: &'static str,
}

impl FailureContext<'_> {
    /// The verb of "then <verb> again".
    fn verb(&self) -> &'static str {
        again(self.task)
    }
}

/// The verb of "then <verb> again" for `task` ([`FailureContext::task`]): "export", "train",
/// "auto-label", "import", else "try" (the training environment setup).
pub(crate) fn again(task: &str) -> &'static str {
    match task {
        "training" => "train",
        "auto-label" => "auto-label",
        "import" => "import",
        "export" => "export",
        _ => "try",
    }
}

/// Which Python environment `task` runs in: "export" for the export, else "training" (training,
/// auto-label, import and the training environment setup use `tools/train-env`).
pub(crate) fn env_of(task: &str) -> &'static str {
    if task == "export" {
        "export"
    } else {
        "training"
    }
}

/// The next action for an incomplete environment of `task`: the button that deletes it (the
/// export's toolchain on the Config page, the training environment on the Train area's Train
/// tab), then the task again (QA-084: a training setup was told to export again).
pub(crate) fn remove_env(task: &str) -> String {
    if task == "export" {
        remove_toolchain(task)
    } else {
        format!(
            "click \"Remove training environment\" on the Train area's Train tab and {} again",
            again(task)
        )
    }
}

/// The next action for a broken shared toolchain part (uv, the base Python, the private Visual
/// C++ runtime: what "Remove export toolchain" deletes), then `task` again.
pub(crate) fn remove_toolchain(task: &str) -> String {
    format!(
        "click \"Remove export toolchain\" on the Config page and {} again",
        again(task)
    )
}

/// Prefix of the export script's own log lines.
const OWN_PREFIX: &str = "[export_model]";

/// The first line containing any of `needles` (ASCII case-insensitive).
fn find<'a>(lines: &'a [String], needles: &[&str]) -> Option<&'a str> {
    lines.iter().map(String::as_str).find(|l| {
        let low = l.to_ascii_lowercase();
        needles
            .iter()
            .any(|n| low.contains(&n.to_ascii_lowercase()))
    })
}

/// `x.dll` of `Error loading "C:\...\x.dll" or one of its dependencies.`
fn error_loading(line: &str) -> Option<&str> {
    let rest = &line[line.find("Error loading \"")? + "Error loading \"".len()..];
    let path = &rest[..rest.find('"')?];
    path.rsplit(['\\', '/']).next().filter(|s| !s.is_empty())
}

/// `X` of `... while importing X: ...`.
fn while_importing(line: &str) -> Option<&str> {
    let rest = &line[line.find("while importing ")? + "while importing ".len()..];
    let end = rest.find([':', ' ']).unwrap_or(rest.len());
    Some(&rest[..end]).filter(|s| !s.is_empty())
}

/// `x` of `No module named 'x'` / `cannot import name 'y' from 'x'`.
fn missing_module(line: &str) -> Option<&str> {
    let quoted = |s: &'_ str| -> Option<(usize, usize)> {
        let a = s.find('\'')? + 1;
        Some((a, a + s[a..].find('\'')?))
    };
    if let Some(i) = line.find("No module named ") {
        let rest = &line[i..];
        let (a, b) = quoted(rest)?;
        return Some(&rest[a..b]);
    }
    if let Some(i) = line.find(" from '") {
        let rest = &line[i..];
        let (a, b) = quoted(rest)?;
        return Some(&rest[a..b]);
    }
    None
}

/// Cut a quoted output line for a message.
fn quote(line: &str) -> String {
    let l = line.trim();
    let cut: String = l.chars().take(200).collect();
    if cut.len() < l.len() {
        format!("\"{cut}...\"")
    } else {
        format!("\"{cut}\"")
    }
}

/// The likely cause and next action of a failed child from its output, None when nothing
/// matches (see the module docs).
pub(crate) fn classify(lines: &[String], ctx: &FailureContext<'_>) -> Option<String> {
    if let Some(l) = find(
        lines,
        &[
            "No space left on device",
            "[WinError 112]",
            "[Errno 28]",
            "not enough space on the disk",
        ],
    ) {
        return Some(format!(
            "the disk holding {} is full ({}); free a few GB there (or set download_dir to a \
             larger disk), then {} again",
            ctx.tools.display(),
            quote(l),
            ctx.verb()
        ));
    }
    if let Some(l) = find(
        lines,
        &[
            "MemoryError",
            "[WinError 1455]",
            "paging file is too small",
            "out of memory",
            "Cannot allocate memory",
            "not enough memory",
        ],
    ) {
        let pagefile = if ctx.windows {
            " and a paging file large enough to map its libraries (WinError 1455 means the \
             paging file is too small: let Windows manage its size under System Properties > \
             Advanced > Performance > Virtual memory)"
        } else {
            ""
        };
        return Some(format!(
            "the {} ran out of memory ({}): PyTorch needs a few GB of free RAM{pagefile}; \
             close other programs and {} again",
            ctx.task,
            quote(l),
            ctx.verb()
        ));
    }
    if ctx.windows {
        let av_in_import = find(lines, &["Windows fatal exception: access violation"]).is_some()
            && find(lines, &["importlib._bootstrap", "_load_dll_libraries"]).is_some();
        let runtime = find(
            lines,
            &[
                "[WinError 1114]",
                "DLL initialization routine failed",
                "[WinError 127]",
            ],
        )
        .or(av_in_import
            .then(|| find(lines, &["Windows fatal exception: access violation"]))
            .flatten());
        if let Some(l) = runtime {
            let lib = lines
                .iter()
                .find_map(|l| error_loading(l))
                .map(|d| format!(" ({d})"))
                .unwrap_or_default();
            let found = ctx.system_msvcp140.map_or_else(
                || "found no msvcp140.dll in System32".to_string(),
                |v| format!("found msvcp140.dll {v} in System32"),
            );
            return Some(format!(
                "Python could not load PyTorch's native libraries{lib} ({}): the Microsoft Visual \
                 C++ runtime on this machine is too old or broken for PyTorch ({found}, needs {} \
                 or newer). Blue Onyx Prism installs a private copy for the {}; if this still \
                 fails, install the current runtime system-wide as administrator from \
                 {VC_REDIST_URL} and {} again",
                quote(l),
                torch_min(),
                ctx.task,
                ctx.verb()
            ));
        }
    }
    if let Some(l) = find(lines, &["[WinError 126]", "DLL load failed"]) {
        let what = while_importing(l)
            .map(|m| format!("the Python module {m}"))
            .or_else(|| error_loading(l).map(|d| d.to_string()))
            .unwrap_or_else(|| "a Python module".to_string());
        return Some(format!(
            "a library needed by {what} could not be loaded ({}): the {} environment is \
             incomplete or a system library is missing; {}. If it still fails, install the \
             current Microsoft Visual C++ runtime as administrator from {VC_REDIST_URL}",
            quote(l),
            env_of(ctx.task),
            remove_env(ctx.task)
        ));
    }
    if let Some(l) = find(lines, &["ModuleNotFoundError", "ImportError"]) {
        let module = missing_module(l)
            .map(|m| format!(" (module {m})"))
            .unwrap_or_default();
        return Some(format!(
            "the {} environment is incomplete{module} ({}); {} (the pinned packages are \
             installed again)",
            env_of(ctx.task),
            quote(l),
            remove_env(ctx.task)
        ));
    }
    if ctx.python_script {
        if let Some(l) = find(lines, &["Fatal Python error", "Windows fatal exception"]) {
            return Some(format!(
                "Python crashed in native code ({}); the log above has its faulthandler stack. \
                 {} again; if it keeps crashing, {}",
                quote(l),
                crate::text::capitalized(ctx.verb()),
                remove_env(ctx.task)
            ));
        }
        let own_only = lines.iter().all(|l| l.trim_start().starts_with(OWN_PREFIX));
        if own_only {
            let after = lines
                .last()
                .map(|l| format!(" after {}", quote(l)))
                .unwrap_or_default();
            return Some(format!(
                "Python exited without an error message{after} (likely a native crash in a \
                 library); the log above has a faulthandler stack if any. {} again; if it keeps \
                 failing, {}",
                crate::text::capitalized(ctx.verb()),
                remove_env(ctx.task)
            ));
        }
    }
    None
}

/// `e` with the classified cause in front when it is a [`ChildFailed`] that [`classify`]
/// recognizes; otherwise unchanged.
pub(crate) fn explain(e: anyhow::Error, ctx: &FailureContext<'_>) -> anyhow::Error {
    let Some(child) = e.downcast_ref::<ChildFailed>() else {
        return e;
    };
    match classify(&child.lines, ctx) {
        Some(msg) => anyhow!("{msg} [{child}]"),
        None => e,
    }
}

#[cfg(test)]
mod tests;
