//! Windows Task Scheduler backend (`HyperburnServe`).
//!
//! Uses a least-privilege per-user `<LogonTrigger>` task (`InteractiveToken`, no admin rights
//! needed) launching `conhost.exe --headless` -> `hyperburn service _run --meta <meta.json>` so
//! there is no visible console window, CUDA WDDM access stays inside the interactive session, and
//! stdout/stderr append cleanly to `serve.log` with rotation.

#![cfg_attr(not(target_os = "windows"), allow(dead_code))]

use super::{ServiceSpec, xml_escape};
use std::path::Path;

pub const TASK_NAME: &str = "HyperburnServe";

/// Quotes one argument for Win32 `CommandLineToArgvW` parsing.
pub fn quote_win_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.bytes().any(|b| matches!(b, b' ' | b'\t' | b'"')) {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            c => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(c);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Builds the `<Arguments>` line passed to `conhost.exe`.
pub fn task_arguments(exe: &Path, meta_path: &Path) -> String {
    let args = [
        "--headless".to_string(),
        quote_win_arg(&exe.to_string_lossy()),
        "service".to_string(),
        "_run".to_string(),
        "--meta".to_string(),
        quote_win_arg(&meta_path.to_string_lossy()),
    ];
    args.join(" ")
}

/// Renders a Windows Task Scheduler 1.2 XML definition for `HyperburnServe`.
pub fn render_task_xml(spec: &ServiceSpec, meta_path: &Path, user: &str, conhost: &Path) -> String {
    let user_xml = xml_escape(user);
    let command_xml = xml_escape(&conhost.to_string_lossy());
    let args_xml = xml_escape(&task_arguments(&spec.exe, meta_path));
    let workdir_line = spec
        .working_dir()
        .map(|d| {
            format!(
                "\n      <WorkingDirectory>{}</WorkingDirectory>",
                xml_escape(&d.to_string_lossy())
            )
        })
        .unwrap_or_default();

    format!(
        r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Hyperburn local inference server (loopback 127.0.0.1:{port})</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>{user_xml}</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user_xml}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{command_xml}</Command>
      <Arguments>{args_xml}</Arguments>{workdir_line}
    </Exec>
  </Actions>
</Task>
"#,
        port = spec.port
    )
}

/// Extracts the pure-ASCII Windows SID (`S-1-...`) from `whoami /user /fo csv /nh` output
/// (e.g. `"HOST\José","S-1-5-21-..."`), avoiding OEM codepage corruption on non-ASCII usernames.
pub fn parse_whoami_sid(raw: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(raw);
    let line = text.lines().find(|l| !l.trim().is_empty())?.trim();
    let sid = line.rsplit(',').next()?.trim().trim_matches('"').trim();
    if sid.starts_with("S-1-")
        && sid
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'-' || b == b'S')
    {
        Some(sid.to_string())
    } else {
        None
    }
}

/// Encodes XML as UTF-16LE with BOM, matching `schtasks /Create /XML`'s native format.
pub fn encode_utf16le_bom(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 + text.len() * 2);
    bytes.extend_from_slice(&[0xFF, 0xFE]);
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

#[cfg(target_os = "windows")]
mod runtime {
    use super::*;
    use crate::service::{meta_path, pid_path, read_pid, remove_if_exists};
    use anyhow::{Context, Result, anyhow, bail};
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;

    fn conhost_path() -> PathBuf {
        let root = std::env::var_os("SystemRoot")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        root.join("System32").join("conhost.exe")
    }

    fn current_user() -> Result<String> {
        // Prefer the pure-ASCII SID so non-ASCII usernames work regardless of Windows OEM codepage.
        if let Ok(out) = Command::new("whoami")
            .args(["/user", "/fo", "csv", "/nh"])
            .output()
            && out.status.success()
            && let Some(sid) = parse_whoami_sid(&out.stdout)
        {
            return Ok(sid);
        }
        // Fallback: std::env::var uses GetEnvironmentVariableW (UTF-16 safe).
        let user = std::env::var("USERNAME")
            .map_err(|_| anyhow!("cannot determine current Windows user name"))?;
        match std::env::var("USERDOMAIN") {
            Ok(dom) if !dom.is_empty() => Ok(format!("{dom}\\{user}")),
            _ => Ok(user),
        }
    }

    fn task_xml_path(service_dir: &Path) -> PathBuf {
        service_dir.join("task.xml")
    }

    fn run_schtasks(args: &[&str]) -> Result<std::process::Output> {
        Command::new("schtasks")
            .args(args)
            .output()
            .with_context(|| format!("running `schtasks {}`", args.join(" ")))
    }

    pub fn query_installed() -> bool {
        Command::new("schtasks")
            .args(["/Query", "/TN", TASK_NAME])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    pub fn install(
        spec: &ServiceSpec,
        service_dir: &Path,
        start_now: bool,
        was_installed: bool,
    ) -> Result<()> {
        let user = current_user()?;
        let conhost = conhost_path();
        if !conhost.is_file() {
            bail!("expected {} to exist on Windows", conhost.display());
        }
        let xml = render_task_xml(spec, &meta_path(service_dir), &user, &conhost);
        let xml_path = task_xml_path(service_dir);
        fs::write(&xml_path, encode_utf16le_bom(&xml))
            .with_context(|| format!("writing {}", xml_path.display()))?;

        let xml_str = xml_path.to_string_lossy().to_string();
        let out = run_schtasks(&["/Create", "/TN", TASK_NAME, "/XML", &xml_str, "/F"])?;
        if !out.status.success() {
            if !was_installed {
                let _ = remove_if_exists(&xml_path);
            }
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
            bail!("schtasks /Create failed: {} {}", err, msg);
        }
        if start_now && let Err(e) = start() {
            if !was_installed {
                let _ = run_schtasks(&["/Delete", "/TN", TASK_NAME, "/F"]);
                let _ = remove_if_exists(&xml_path);
            }
            return Err(e);
        }
        Ok(())
    }

    pub fn start() -> Result<()> {
        let out = run_schtasks(&["/Run", "/TN", TASK_NAME])?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("schtasks /Run failed: {err}");
        }
        Ok(())
    }

    /// Checks whether `pid` is still a live process matching `image_name` before terminating it, so
    /// a stale PID file can never kill an unrelated process.
    fn is_hyperburn_pid_alive(pid: u32, image_name: &str) -> bool {
        let pid_filter = format!("PID eq {pid}");
        let img_filter = format!("IMAGENAME eq {image_name}");
        let Ok(out) = Command::new("tasklist")
            .args(["/FI", &pid_filter, "/FI", &img_filter, "/NH", "/FO", "CSV"])
            .output()
        else {
            return false;
        };
        if !out.status.success() {
            return false;
        }
        let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        let needle = format!("\"{}\"", image_name.to_ascii_lowercase());
        text.contains(&needle)
    }

    pub fn stop(service_dir: &Path, image_name: &str) -> Result<()> {
        if query_installed() {
            // Ignore non-zero when the task is already idle/not running.
            let _ = run_schtasks(&["/End", "/TN", TASK_NAME]);
        }
        let pf = pid_path(service_dir);
        if let Some(pid) = read_pid(&pf) {
            std::thread::sleep(std::time::Duration::from_millis(200));
            if is_hyperburn_pid_alive(pid, image_name) {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .output();
            }
            let _ = remove_if_exists(&pf);
        }
        Ok(())
    }

    pub fn uninstall(service_dir: &Path, image_name: &str) -> Result<()> {
        stop(service_dir, image_name)?;
        if query_installed() {
            let out = run_schtasks(&["/Delete", "/TN", TASK_NAME, "/F"])?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                bail!("schtasks /Delete failed: {err}");
            }
        }
        remove_if_exists(&task_xml_path(service_dir))?;
        Ok(())
    }
}

#[cfg(target_os = "windows")]
pub use runtime::{install, query_installed, start, stop, uninstall};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn win_arg_quoting_handles_spaces_quotes_and_trailing_backslashes() {
        assert_eq!(quote_win_arg("plain"), "plain");
        assert_eq!(quote_win_arg(""), r#""""#);
        assert_eq!(
            quote_win_arg(r"C:\Program Files\Hyperburn\hyperburn.exe"),
            r#""C:\Program Files\Hyperburn\hyperburn.exe""#
        );
        assert_eq!(quote_win_arg(r#"a"b"#), r#""a\"b""#);
        assert_eq!(
            quote_win_arg(r"C:\dir with space\"),
            r#""C:\dir with space\\""#
        );
    }

    #[test]
    fn task_xml_is_least_privilege_loopback_and_escapes_xml() {
        let spec = ServiceSpec {
            exe: PathBuf::from(r"C:\Program Files\Hyperburn & Co\hyperburn.exe"),
            port: 8090,
            ctx: Some(65536),
            kv: None,
            idle_timeout: Some("15m".into()),
            ram_budget: None,
            log_path: PathBuf::from(r"C:\Users\u\AppData\Local\hyperburn\logs\serve.log"),
            hyperburn_home: None,
        };
        let meta = PathBuf::from(r"C:\Users\u\AppData\Local\hyperburn\service\meta.json");
        let xml = render_task_xml(
            &spec,
            &meta,
            r"PC\A&B",
            Path::new(r"C:\Windows\System32\conhost.exe"),
        );

        assert!(xml.starts_with(r#"<?xml version="1.0" encoding="UTF-16"?>"#));
        assert!(xml.contains("<UserId>PC\\A&amp;B</UserId>"));
        assert!(xml.contains("<LogonType>InteractiveToken</LogonType>"));
        assert!(xml.contains("<RunLevel>LeastPrivilege</RunLevel>"));
        assert!(xml.contains("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"));
        assert!(xml.contains("<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"));
        assert!(xml.contains("<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>"));
        assert!(xml.contains("<Command>C:\\Windows\\System32\\conhost.exe</Command>"));
        assert!(xml.contains("--headless &quot;C:\\Program Files\\Hyperburn &amp; Co\\hyperburn.exe&quot; service _run --meta"));
        #[cfg(windows)]
        assert!(xml.contains(
            "<WorkingDirectory>C:\\Program Files\\Hyperburn &amp; Co</WorkingDirectory>"
        ));

        let encoded = encode_utf16le_bom(&xml);
        assert_eq!(&encoded[..2], &[0xFF, 0xFE]);
    }

    #[test]
    fn parse_whoami_sid_handles_non_utf8_oem_usernames() {
        // Non-UTF-8 OEM byte 0x82 ('é' in CP850) in the username column must not break SID parsing.
        let raw = b"\"PC\\Jos\x82\",\"S-1-5-21-123456-7890-1001\"\r\n";
        assert_eq!(
            parse_whoami_sid(raw).as_deref(),
            Some("S-1-5-21-123456-7890-1001")
        );
        assert_eq!(parse_whoami_sid(b"\"PC\\User\",\"not-a-sid\"\r\n"), None);
    }
}
