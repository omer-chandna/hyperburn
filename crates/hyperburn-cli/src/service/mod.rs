//! User-level background login service for `hyperburn serve` (spec §9).
//!
//! Always binds strictly to `127.0.0.1` (loopback-only) and requires no administrator privileges:
//! - Windows: Task Scheduler logon task (`HyperburnServe`) launching `conhost.exe --headless` ->
//!   `hyperburn service _run --meta <meta.json>` (captures stdout/stderr with log rotation and hides the console).
//! - Linux: `systemd --user` unit (`~/.config/systemd/user/hyperburn.service`).
//! - macOS: `launchd` user agent (`~/Library/LaunchAgents/dev.hyperburn.serve.plist`).

pub mod launchd;
pub mod systemd;
pub mod windows;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Rotate `serve.log` to `serve.log.1` when a supervised launch finds it at or above 10 MiB.
pub const MAX_LOG_BYTES: u64 = 10 * 1024 * 1024;

/// Everything needed to install, describe, and run the Hyperburn login service.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ServiceSpec {
    /// Absolute path to the `hyperburn` binary.
    pub exe: PathBuf,
    /// Loopback port (`127.0.0.1:<port>`).
    pub port: u16,
    /// Context length (`--ctx`), when pinned at install time; `None` reads `config.toml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u64>,
    /// KV precision (`--kv`), when pinned at install time; `None` reads `config.toml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
    /// Idle unload timeout (`--idle-timeout`), when pinned at install time; `None` reads `config.toml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout: Option<String>,
    /// Expert RAM budget in GB (`--ram-budget`), when pinned at install time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget: Option<String>,
    /// Where stdout and stderr of `hyperburn serve` are appended.
    pub log_path: PathBuf,
    /// Captured `HYPERBURN_HOME` (or legacy `TORSION_HOME`) when set at install time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperburn_home: Option<PathBuf>,
}

impl ServiceSpec {
    /// Arguments passed to `hyperburn` for the server process. Always pins `--host 127.0.0.1`.
    pub fn serve_args(&self) -> Vec<String> {
        let mut args = vec![
            "serve".to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            self.port.to_string(),
        ];
        if let Some(ctx) = self.ctx {
            args.push("--ctx".to_string());
            args.push(ctx.to_string());
        }
        if let Some(kv) = &self.kv {
            args.push("--kv".to_string());
            args.push(kv.clone());
        }
        if let Some(idle) = &self.idle_timeout {
            args.push("--idle-timeout".to_string());
            args.push(idle.clone());
        }
        if let Some(ram) = &self.ram_budget {
            args.push("--ram-budget".to_string());
            args.push(ram.clone());
        }
        args
    }

    /// Directory the service runs from: beside the executable so companion shared libraries
    /// (`hyperburn_cuda.dll`, `libhyperburn_cuda.so`, cuBLAS) stay discoverable.
    pub fn working_dir(&self) -> Option<&Path> {
        self.exe.parent().filter(|p| !p.as_os_str().is_empty())
    }
}

/// Human-readable description of the active OS service backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendInfo {
    pub kind: &'static str,
    pub target: String,
}

/// Where `meta.json` lives inside `service_dir`.
pub fn meta_path(service_dir: &Path) -> PathBuf {
    service_dir.join("meta.json")
}

/// Where the supervised child PID is stored inside `service_dir`.
pub fn pid_path(service_dir: &Path) -> PathBuf {
    service_dir.join("serve.pid")
}

/// Atomically writes `meta.json` under `service_dir`.
pub fn save_meta(service_dir: &Path, spec: &ServiceSpec) -> Result<()> {
    fs::create_dir_all(service_dir)
        .with_context(|| format!("creating {}", service_dir.display()))?;
    let dest = meta_path(service_dir);
    let tmp = service_dir.join("meta.json.tmp");
    let body = serde_json::to_string_pretty(spec)?;
    fs::write(&tmp, format!("{body}\n")).with_context(|| format!("writing {}", tmp.display()))?;
    replace_file(&tmp, &dest)
}

/// Reads `meta.json` from `service_dir`, returning `Ok(None)` if absent.
pub fn load_meta(service_dir: &Path) -> Result<Option<ServiceSpec>> {
    load_meta_file(&meta_path(service_dir))
}

/// Reads a `ServiceSpec` from an explicit file path, returning `Ok(None)` if absent.
pub fn load_meta_file(path: &Path) -> Result<Option<ServiceSpec>> {
    match fs::read_to_string(path) {
        Ok(text) => {
            let spec: ServiceSpec = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", path.display()))?;
            Ok(Some(spec))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Removes `meta.json` if present.
pub fn remove_meta(service_dir: &Path) -> Result<()> {
    remove_if_exists(&meta_path(service_dir))
}

/// Writes a PID file atomically.
pub fn write_pid(path: &Path, pid: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = path.with_extension("pid.tmp");
    fs::write(&tmp, format!("{pid}\n")).with_context(|| format!("writing {}", tmp.display()))?;
    replace_file(&tmp, path)
}

/// Reads a PID file if present and valid.
pub fn read_pid(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Removes a file if it exists.
pub fn remove_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
    }
}

/// Atomically moves `src` onto `dest` (uses `MOVEFILE_REPLACE_EXISTING` on Windows).
pub(crate) fn replace_file(src: &Path, dest: &Path) -> Result<()> {
    fs::rename(src, dest).with_context(|| format!("moving {} to {}", src.display(), dest.display()))
}

/// Escapes XML special characters for Task Scheduler XML and macOS launchd plists.
#[cfg_attr(not(any(target_os = "windows", target_os = "macos")), allow(dead_code))]
pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Rotates `log_path` to `<log_path>.1` when its size is at least `max_bytes`.
pub fn rotate_log_if_needed(log_path: &Path, max_bytes: u64) -> Result<()> {
    let meta = match fs::metadata(log_path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("stat {}", log_path.display())),
    };
    if meta.len() < max_bytes {
        return Ok(());
    }
    let mut rotated = log_path.as_os_str().to_os_string();
    rotated.push(".1");
    let rotated = PathBuf::from(rotated);
    replace_file(log_path, &rotated)
}

/// Returns the last `n` lines of `path` (`Ok(Vec::new())` if the file does not exist or `n == 0`).
pub fn tail_lines(path: &Path, n: usize) -> Result<Vec<String>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("opening {}", path.display())),
    };
    let reader = BufReader::new(file);
    let mut ring: VecDeque<String> = VecDeque::with_capacity(n.min(1024));
    for line in reader.lines() {
        let line = line.with_context(|| format!("reading {}", path.display()))?;
        if ring.len() == n {
            ring.pop_front();
        }
        ring.push_back(line);
    }
    Ok(ring.into_iter().collect())
}

/// Whether anything is accepting TCP connections on `127.0.0.1:<port>`.
pub fn port_up(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

/// Polls `127.0.0.1:<port>` until `port_up(port) == want_up` or `timeout` elapses.
pub fn wait_for_port(port: u16, want_up: bool, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if port_up(port) == want_up {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(120));
    }
}

/// Runs `hyperburn serve` as a supervised child process with stdout/stderr appended to
/// `spec.log_path`, log rotation, and PID tracking. Used by the hidden `service _run` wrapper on
/// Windows Task Scheduler.
pub fn run_supervised(spec: &ServiceSpec, service_dir: &Path) -> Result<i32> {
    let args = spec.serve_args();
    run_supervised_cmd(
        &spec.exe,
        &args,
        spec.working_dir(),
        &spec.log_path,
        &pid_path(service_dir),
        spec.hyperburn_home.as_deref(),
        MAX_LOG_BYTES,
    )
}

/// Testable core of [`run_supervised`].
pub fn run_supervised_cmd(
    exe: &Path,
    args: &[String],
    working_dir: Option<&Path>,
    log_path: &Path,
    pid_file: &Path,
    hyperburn_home: Option<&Path>,
    max_log_bytes: u64,
) -> Result<i32> {
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    rotate_log_if_needed(log_path, max_log_bytes)?;
    let mut log_out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .with_context(|| format!("opening {}", log_path.display()))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(
        log_out,
        "[service ts={ts}] starting {} {}",
        exe.display(),
        args.join(" ")
    );
    let _ = log_out.flush();
    let log_err = log_out
        .try_clone()
        .with_context(|| format!("cloning log handle {}", log_path.display()))?;

    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_out))
        .stderr(Stdio::from(log_err));
    if let Some(dir) = working_dir {
        cmd.current_dir(dir);
    }
    if let Some(home) = hyperburn_home {
        cmd.env("HYPERBURN_HOME", home);
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", exe.display()))?;
    let child_pid = child.id();
    let _ = write_pid(pid_file, child_pid);
    let status = child.wait().context("waiting for hyperburn serve")?;
    if read_pid(pid_file) == Some(child_pid) {
        let _ = remove_if_exists(pid_file);
    }
    Ok(status.code().unwrap_or(1))
}

/// Active OS service backend description.
pub fn backend_info() -> Result<BackendInfo> {
    #[cfg(target_os = "windows")]
    {
        Ok(BackendInfo {
            kind: "Windows Task Scheduler",
            target: windows::TASK_NAME.to_string(),
        })
    }
    #[cfg(target_os = "linux")]
    {
        Ok(BackendInfo {
            kind: "systemd --user",
            target: systemd::resolved_unit_path()?.display().to_string(),
        })
    }
    #[cfg(target_os = "macos")]
    {
        Ok(BackendInfo {
            kind: "launchd",
            target: launchd::resolved_plist_path()?.display().to_string(),
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        anyhow::bail!("background service management is not supported on this operating system")
    }
}

/// Whether the OS service manager currently has the Hyperburn service registered.
pub fn is_installed() -> bool {
    #[cfg(target_os = "windows")]
    {
        windows::query_installed()
    }
    #[cfg(target_os = "linux")]
    {
        systemd::query_installed()
    }
    #[cfg(target_os = "macos")]
    {
        launchd::query_installed()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        false
    }
}

/// Registers (or updates) the user-level login service and optionally starts it.
/// On a fresh install (`!was_installed`), rolls back `meta.json` if OS registration fails.
pub fn install(
    spec: &ServiceSpec,
    service_dir: &Path,
    start_now: bool,
    was_installed: bool,
) -> Result<()> {
    if let Some(parent) = spec.log_path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    if start_now {
        let _ = rotate_log_if_needed(&spec.log_path, MAX_LOG_BYTES);
    }
    save_meta(service_dir, spec)?;
    let res = install_backend(spec, service_dir, start_now, was_installed);
    if res.is_err() && !was_installed {
        let _ = remove_meta(service_dir);
    }
    res
}

fn install_backend(
    spec: &ServiceSpec,
    service_dir: &Path,
    start_now: bool,
    was_installed: bool,
) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        windows::install(spec, service_dir, start_now, was_installed)
    }
    #[cfg(target_os = "linux")]
    {
        let _ = service_dir;
        systemd::install(spec, start_now, was_installed)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = service_dir;
        launchd::install(spec, start_now, was_installed)
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = (spec, service_dir, start_now, was_installed);
        anyhow::bail!("background service management is not supported on this operating system")
    }
}

/// Starts an already-installed service.
pub fn start(spec: &ServiceSpec) -> Result<()> {
    if let Some(parent) = spec.log_path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let _ = rotate_log_if_needed(&spec.log_path, MAX_LOG_BYTES);
    #[cfg(target_os = "windows")]
    {
        windows::start()
    }
    #[cfg(target_os = "linux")]
    {
        systemd::start()
    }
    #[cfg(target_os = "macos")]
    {
        launchd::start()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        anyhow::bail!("background service management is not supported on this operating system")
    }
}

/// Stops a running service.
pub fn stop(service_dir: &Path, spec: Option<&ServiceSpec>) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        let image = spec
            .and_then(|s| s.exe.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("hyperburn.exe");
        windows::stop(service_dir, image)
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (service_dir, spec);
        systemd::stop()
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (service_dir, spec);
        launchd::stop()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = (service_dir, spec);
        anyhow::bail!("background service management is not supported on this operating system")
    }
}

/// Restarts an already-installed service: stops first, verifies the port is actually free
/// (preventing false positives if an external listener holds the port), then starts.
pub fn restart(spec: &ServiceSpec, service_dir: &Path) -> Result<()> {
    stop(service_dir, Some(spec))?;
    if !wait_for_port(spec.port, false, Duration::from_secs(4)) {
        anyhow::bail!(
            "port {} is still in use on 127.0.0.1 after stopping the service; \
             another process may be holding it",
            spec.port
        );
    }
    start(spec)
}

/// Stops and unregisters the service, removing its metadata.
pub fn uninstall(service_dir: &Path, spec: Option<&ServiceSpec>) -> Result<()> {
    uninstall_backend(service_dir, spec)?;
    remove_meta(service_dir)?;
    remove_if_exists(&pid_path(service_dir))?;
    Ok(())
}

fn uninstall_backend(service_dir: &Path, spec: Option<&ServiceSpec>) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        let image = spec
            .and_then(|s| s.exe.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("hyperburn.exe");
        windows::uninstall(service_dir, image)
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (service_dir, spec);
        systemd::uninstall()
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (service_dir, spec);
        launchd::uninstall()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = (service_dir, spec);
        anyhow::bail!("background service management is not supported on this operating system")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> ServiceSpec {
        ServiceSpec {
            exe: PathBuf::from("/opt/hyperburn/hyperburn"),
            port: 8090,
            ctx: Some(65536),
            kv: Some("kv8".into()),
            idle_timeout: Some("15m".into()),
            ram_budget: Some("18.5".into()),
            log_path: PathBuf::from("/home/u/.hyperburn/logs/serve.log"),
            hyperburn_home: None,
        }
    }

    #[test]
    fn serve_args_always_bind_loopback_and_include_optional_flags() {
        let spec = sample_spec();
        assert_eq!(
            spec.serve_args(),
            vec![
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8090",
                "--ctx",
                "65536",
                "--kv",
                "kv8",
                "--idle-timeout",
                "15m",
                "--ram-budget",
                "18.5",
            ]
        );

        let minimal = ServiceSpec {
            ctx: None,
            kv: None,
            idle_timeout: None,
            ram_budget: None,
            ..spec
        };
        assert_eq!(
            minimal.serve_args(),
            vec!["serve", "--host", "127.0.0.1", "--port", "8090"]
        );
    }

    #[test]
    fn meta_round_trips_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        assert_eq!(load_meta(dir.path()).unwrap(), None);
        save_meta(dir.path(), &spec).unwrap();
        assert_eq!(load_meta(dir.path()).unwrap(), Some(spec));
        remove_meta(dir.path()).unwrap();
        assert_eq!(load_meta(dir.path()).unwrap(), None);
    }

    #[test]
    fn log_rotation_and_tail_lines() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("serve.log");
        assert!(tail_lines(&log, 10).unwrap().is_empty());

        fs::write(&log, "l1\nl2\nl3\nl4\nl5\n").unwrap();
        assert_eq!(tail_lines(&log, 2).unwrap(), vec!["l4", "l5"]);
        assert_eq!(tail_lines(&log, 0).unwrap(), Vec::<String>::new());

        // Below threshold: does not rotate.
        rotate_log_if_needed(&log, 100).unwrap();
        assert!(log.is_file());
        assert!(!dir.path().join("serve.log.1").exists());

        // At/above threshold: rotates to serve.log.1.
        rotate_log_if_needed(&log, 5).unwrap();
        assert!(!log.exists());
        assert_eq!(
            fs::read_to_string(dir.path().join("serve.log.1")).unwrap(),
            "l1\nl2\nl3\nl4\nl5\n"
        );
    }

    #[test]
    fn xml_escape_handles_all_five_entities() {
        assert_eq!(
            xml_escape(r#"a & b < c > d "e" 'f'"#),
            "a &amp; b &lt; c &gt; d &quot;e&quot; &apos;f&apos;"
        );
    }

    #[test]
    fn run_supervised_captures_output_cleans_pid_and_propagates_exit_code() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("logs").join("serve.log");
        let pid = dir.path().join("service").join("serve.pid");

        let (exe, ok_args, fail_args): (PathBuf, Vec<String>, Vec<String>) = if cfg!(windows) {
            (
                PathBuf::from("cmd.exe"),
                vec!["/C".into(), "echo hello-from-child".into()],
                vec!["/C".into(), "exit 7".into()],
            )
        } else {
            (
                PathBuf::from("/bin/sh"),
                vec!["-c".into(), "echo hello-from-child".into()],
                vec!["-c".into(), "exit 7".into()],
            )
        };

        let code =
            run_supervised_cmd(&exe, &ok_args, None, &log, &pid, None, MAX_LOG_BYTES).unwrap();
        assert_eq!(code, 0);
        assert!(!pid.exists(), "pid file should be cleaned up on exit");
        let text = fs::read_to_string(&log).unwrap();
        assert!(text.contains("[service ts="), "{text}");
        assert!(text.contains("hello-from-child"), "{text}");

        let fail_code =
            run_supervised_cmd(&exe, &fail_args, None, &log, &pid, None, MAX_LOG_BYTES).unwrap();
        assert_eq!(fail_code, 7);
        assert!(!pid.exists());
    }
}
