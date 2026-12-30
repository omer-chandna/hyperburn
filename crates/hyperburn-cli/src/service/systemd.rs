//! Linux `systemd --user` backend (`~/.config/systemd/user/hyperburn.service`).

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use super::ServiceSpec;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

pub const UNIT_NAME: &str = "hyperburn.service";

/// Path of the user systemd unit file under `config_dir` (`$XDG_CONFIG_HOME`, else `~/.config`).
pub fn unit_path(config_dir: &Path) -> PathBuf {
    config_dir.join("systemd").join("user").join(UNIT_NAME)
}

/// Escapes one `ExecStart=` double-quoted argument per `systemd.service(5)` / `systemd.syntax(7)`:
/// `$` must be doubled (`$$`) because `ExecStart=` expands env vars even inside double quotes.
pub fn escape_systemd_exec_arg(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    for ch in arg.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            '%' => out.push_str("%%"),
            '$' => out.push_str("$$"),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Escapes one `Environment=` double-quoted assignment (`Environment=` does not expand `$`).
pub fn escape_systemd_env_arg(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    for ch in arg.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            '%' => out.push_str("%%"),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Validates and escapes a path for unquoted systemd directives (`WorkingDirectory=`,
/// `StandardOutput=append:`), rejecting newlines/CRs and trailing backslashes that act as unit
/// line continuations.
fn systemd_directive_path(label: &str, path: &Path) -> Result<String> {
    let s = path.to_string_lossy();
    if s.contains(['\n', '\r']) {
        bail!("{label} path cannot contain newline characters in systemd units");
    }
    if s.ends_with('\\') {
        bail!("{label} path cannot end with a backslash in systemd units");
    }
    Ok(s.replace('%', "%%"))
}

/// Renders the `systemd --user` unit file for `hyperburn serve`.
pub fn render_unit(spec: &ServiceSpec) -> Result<String> {
    let mut exec_parts = Vec::with_capacity(1 + spec.serve_args().len());
    exec_parts.push(escape_systemd_exec_arg(&spec.exe.to_string_lossy()));
    for a in spec.serve_args() {
        exec_parts.push(escape_systemd_exec_arg(&a));
    }

    let mut out = String::new();
    out.push_str("[Unit]\n");
    out.push_str("Description=Hyperburn local inference server\n");
    out.push_str("After=network.target\n\n");
    out.push_str("[Service]\n");
    out.push_str("Type=simple\n");
    if let Some(dir) = spec.working_dir() {
        out.push_str(&format!(
            "WorkingDirectory={}\n",
            systemd_directive_path("WorkingDirectory", dir)?
        ));
    }
    if let Some(home) = &spec.hyperburn_home {
        let kv = format!("HYPERBURN_HOME={}", home.to_string_lossy());
        out.push_str(&format!("Environment={}\n", escape_systemd_env_arg(&kv)));
    }
    out.push_str(&format!("ExecStart={}\n", exec_parts.join(" ")));
    out.push_str("Restart=on-failure\n");
    out.push_str("RestartSec=5\n");
    let log = systemd_directive_path("log", &spec.log_path)?;
    out.push_str(&format!("StandardOutput=append:{log}\n"));
    out.push_str(&format!("StandardError=append:{log}\n\n"));
    out.push_str("[Install]\n");
    out.push_str("WantedBy=default.target\n");
    Ok(out)
}

#[cfg(target_os = "linux")]
mod runtime {
    use super::*;
    use crate::service::{remove_if_exists, replace_file};
    use anyhow::{Context, Result, anyhow, bail};
    use std::fs;
    use std::process::Command;

    pub fn resolved_unit_path() -> Result<PathBuf> {
        let config = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| dirs::home_dir().map(|h| h.join(".config")))
            .ok_or_else(|| anyhow!("cannot determine systemd user config directory"))?;
        Ok(unit_path(&config))
    }

    fn systemctl(args: &[&str]) -> Result<std::process::Output> {
        let mut full = vec!["--user"];
        full.extend_from_slice(args);
        Command::new("systemctl")
            .args(&full)
            .output()
            .with_context(|| format!("running `systemctl {}`", full.join(" ")))
    }

    fn run_checked(args: &[&str]) -> Result<()> {
        let out = systemctl(args)?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("systemctl --user {} failed: {err}", args.join(" "));
        }
        Ok(())
    }

    pub fn query_installed() -> bool {
        resolved_unit_path().map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn install(spec: &ServiceSpec, start_now: bool, was_installed: bool) -> Result<()> {
        let dest = resolved_unit_path()?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let unit_text = render_unit(spec)?;
        let tmp = dest.with_extension("service.tmp");
        fs::write(&tmp, unit_text).with_context(|| format!("writing {}", tmp.display()))?;
        replace_file(&tmp, &dest)?;
        let res = (|| -> Result<()> {
            run_checked(&["daemon-reload"])?;
            run_checked(&["enable", UNIT_NAME])?;
            if start_now {
                run_checked(&["restart", UNIT_NAME])?;
            }
            Ok(())
        })();
        if res.is_err() && !was_installed {
            let _ = systemctl(&["disable", UNIT_NAME]);
            let _ = remove_if_exists(&dest);
            let _ = systemctl(&["daemon-reload"]);
        }
        res
    }

    pub fn start() -> Result<()> {
        run_checked(&["start", UNIT_NAME])
    }

    pub fn stop() -> Result<()> {
        let _ = systemctl(&["stop", UNIT_NAME]);
        Ok(())
    }

    pub fn uninstall() -> Result<()> {
        let _ = systemctl(&["disable", "--now", UNIT_NAME]);
        let path = resolved_unit_path()?;
        remove_if_exists(&path)?;
        let _ = systemctl(&["daemon-reload"]);
        Ok(())
    }
}

#[cfg(target_os = "linux")]
pub use runtime::{install, query_installed, resolved_unit_path, start, stop, uninstall};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_renders_loopback_exec_logging_and_escapes_percent_and_dollar() {
        let spec = ServiceSpec {
            exe: PathBuf::from("/opt/my$bin/hyperburn"),
            port: 8090,
            ctx: Some(32768),
            kv: None,
            idle_timeout: Some("10m".into()),
            ram_budget: None,
            log_path: PathBuf::from("/home/u/.hyperburn/logs/serve%1.log"),
            hyperburn_home: Some(PathBuf::from("/data/hb%$dir")),
        };
        let unit = render_unit(&spec).unwrap();
        assert!(unit.contains(
            r#"ExecStart="/opt/my$$bin/hyperburn" "serve" "--host" "127.0.0.1" "--port" "8090" "--ctx" "32768" "--idle-timeout" "10m""#
        ));
        assert!(unit.contains(r#"Environment="HYPERBURN_HOME=/data/hb%%$dir""#));
        assert!(unit.contains("StandardOutput=append:/home/u/.hyperburn/logs/serve%%1.log"));
        assert!(unit.contains("StandardError=append:/home/u/.hyperburn/logs/serve%%1.log"));
        assert!(unit.contains("Restart=on-failure"));
        assert!(unit.contains("WantedBy=default.target"));

        let bad = ServiceSpec {
            log_path: PathBuf::from("/tmp/bad\nExecStart=/evil"),
            ..spec
        };
        assert!(render_unit(&bad).is_err());
    }

    #[test]
    fn unit_path_uses_xdg_config_dir() {
        assert_eq!(
            unit_path(Path::new("/home/u/.config")),
            PathBuf::from("/home/u/.config/systemd/user/hyperburn.service")
        );
    }
}
