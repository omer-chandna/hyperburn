//! `hyperburn service`: install and manage `hyperburn serve` as a user-level loopback login service.

use crate::service::{self, ServiceSpec};
use crate::{commands, paths};
use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use hyperburn_server::KvMode;
use std::path::PathBuf;
use std::time::Duration;

/// Install and manage `hyperburn serve` as a background login service (loopback 127.0.0.1 only).
#[derive(Parser)]
pub struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Register `hyperburn serve` to start at login (127.0.0.1 only, no admin required) and start it.
    Install {
        /// Port to listen on [default: config `serve.port`, else 8090].
        #[arg(long, value_parser = parse_port)]
        port: Option<u16>,
        /// Context length in tokens, e.g. `32K`, `80K` [default: read from config `serve.ctx`].
        #[arg(long, value_parser = parse_ctx)]
        ctx: Option<u64>,
        /// KV cache precision: auto, fp16, kv8, or k8v4 [default: read from config `serve.kv`].
        #[arg(long, value_parser = clap::value_parser!(KvMode))]
        kv: Option<KvMode>,
        /// Unload the loaded model after this long without requests, e.g. `15m`, `1h`
        /// [default: read from config `serve.idle_timeout`, else 1h].
        #[arg(long, value_name = "DURATION", value_parser = parse_idle_timeout)]
        idle_timeout: Option<String>,
        /// RAM for the experts' RAM tier, in GB [default: auto].
        #[arg(long, value_name = "GB", value_parser = parse_ram_budget_raw)]
        ram_budget: Option<String>,
        /// Register the login service without starting it now.
        #[arg(long)]
        no_start: bool,
    },
    /// Start the installed background service.
    Start,
    /// Stop the running background service.
    Stop,
    /// Restart the installed background service (e.g. after `hyperburn connect` or config changes).
    Restart,
    /// Show whether the background service is installed and listening.
    Status,
    /// Print recent lines from the background service log.
    Logs {
        /// Number of trailing lines to print.
        #[arg(long, default_value_t = 50)]
        tail: usize,
        /// Print only the log file path.
        #[arg(long)]
        path: bool,
    },
    /// Stop and unregister the background login service.
    Uninstall,
    /// Internal supervisor wrapper used by Windows Task Scheduler.
    #[command(name = "_run", hide = true)]
    Run {
        /// Path to the service metadata JSON written by `hyperburn service install`.
        #[arg(long)]
        meta: PathBuf,
    },
}

fn parse_port(s: &str) -> Result<u16, String> {
    let p: u16 = s
        .parse()
        .map_err(|_| format!("invalid port '{s}' (use 1-65535)"))?;
    if p == 0 {
        return Err("invalid port '0' (use 1-65535)".to_string());
    }
    Ok(p)
}

fn parse_ctx(s: &str) -> Result<u64, String> {
    match crate::config::parse_ctx(s) {
        Ok(0) => Err("invalid context length '0'".to_string()),
        Ok(n) => Ok(n),
        Err(e) => Err(e.to_string()),
    }
}

fn parse_idle_timeout(s: &str) -> Result<String, String> {
    crate::config::parse_duration(s)
        .map(|_| s.trim().to_ascii_lowercase())
        .map_err(|e| e.to_string())
}

fn parse_ram_budget_raw(s: &str) -> Result<String, String> {
    let trimmed = s.trim();
    if trimmed.starts_with('-') {
        return Err(format!("invalid size '{s}' (expected GB, e.g. 18.5)"));
    }
    commands::parse_ram_budget(trimmed).map(|_| trimmed.to_string())
}

fn abs_path(p: PathBuf) -> Result<PathBuf> {
    std::path::absolute(&p).with_context(|| format!("resolving {}", p.display()))
}

fn kv_name(kv: KvMode) -> &'static str {
    match kv {
        KvMode::Auto => "auto",
        KvMode::Fp16 => "fp16",
        KvMode::Kv8 => "kv8",
        KvMode::K8v4 => "k8v4",
    }
}

/// Whether the OS service belongs to this home (isolates custom `HYPERBURN_HOME` runs from a task
/// installed under the user's default home).
fn installed_for_home(meta: Option<&ServiceSpec>) -> bool {
    if paths::explicit_home_env().is_some() && meta.is_none() {
        return false;
    }
    service::is_installed()
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::Install {
            port,
            ctx,
            kv,
            idle_timeout,
            ram_budget,
            no_start,
        } => install(port, ctx, kv, idle_timeout, ram_budget, no_start),
        Action::Start => start(),
        Action::Stop => stop(),
        Action::Restart => restart(),
        Action::Status => status(),
        Action::Logs { tail, path } => logs(tail, path),
        Action::Uninstall => uninstall(),
        Action::Run { meta } => run_supervisor(&meta),
    }
}

fn install(
    port: Option<u16>,
    ctx: Option<u64>,
    kv: Option<KvMode>,
    idle_timeout: Option<String>,
    ram_budget: Option<String>,
    no_start: bool,
) -> Result<()> {
    let cfg = commands::load_config()?;
    let port = port.unwrap_or(cfg.serve_port());
    let service_dir = abs_path(paths::service_dir())?;
    let prev_meta = service::load_meta(&service_dir)?;
    let was_installed = installed_for_home(prev_meta.as_ref());
    let old_port = prev_meta.as_ref().map(|m| m.port).unwrap_or(port);

    // Pre-check port collision before stopping an existing service on a different port.
    if !no_start && (!was_installed || port != old_port) && service::port_up(port) {
        bail!(
            "port {port} is already in use on 127.0.0.1; stop the running `hyperburn serve` \
             first, or pass --no-start or --port <PORT>"
        );
    }

    if was_installed {
        service::stop(&service_dir, prev_meta.as_ref())?;
        let _ = service::wait_for_port(old_port, false, Duration::from_secs(3));
    }

    if !no_start && service::port_up(port) {
        bail!(
            "port {port} is already in use on 127.0.0.1; stop the running `hyperburn serve` \
             first, or pass --no-start or --port <PORT>"
        );
    }

    let exe = abs_path(std::env::current_exe().context("locating the hyperburn executable")?)?;
    let log_path = abs_path(paths::service_log_path())?;
    let hyperburn_home = paths::explicit_home_env().map(abs_path).transpose()?;
    let spec = ServiceSpec {
        exe,
        port,
        ctx,
        kv: kv.map(|k| kv_name(k).to_string()),
        idle_timeout,
        ram_budget,
        log_path,
        hyperburn_home,
    };

    let backend = service::backend_info()?;
    service::install(&spec, &service_dir, !no_start, was_installed)?;
    println!(
        "  ✓ installed Hyperburn service ({}: {})",
        backend.kind, backend.target
    );
    if no_start {
        println!("  start with: hyperburn service start");
    } else if wait_started(&spec) {
        println!("  ✓ listening on http://127.0.0.1:{port}/v1 (loopback only)");
    } else {
        print_recent_log_hint(&spec.log_path);
        bail!(
            "service was installed, but 127.0.0.1:{port} did not come up within 6s; \
             check `hyperburn service logs`"
        );
    }
    println!("  logs: {}", spec.log_path.display());
    Ok(())
}

/// Waits up to 6 s for `spec.port` to listen. On Windows, retries `service::start` once after
/// 1.5 s in case Task Scheduler's `IgnoreNew` dropped an immediate `/Run` right after `/End`.
fn wait_started(spec: &ServiceSpec) -> bool {
    if cfg!(target_os = "windows") {
        if service::wait_for_port(spec.port, true, Duration::from_millis(1500)) {
            return true;
        }
        let _ = service::start(spec);
        return service::wait_for_port(spec.port, true, Duration::from_millis(4500));
    }
    service::wait_for_port(spec.port, true, Duration::from_secs(6))
}

fn require_installed() -> Result<(PathBuf, ServiceSpec)> {
    let service_dir = paths::service_dir();
    let meta = service::load_meta(&service_dir)?;
    if !installed_for_home(meta.as_ref()) {
        bail!("Hyperburn service is not installed; run `hyperburn service install` first");
    }
    let spec = meta.ok_or_else(|| {
        anyhow::anyhow!(
            "Hyperburn service metadata is missing; rerun `hyperburn service install` to repair it"
        )
    })?;
    Ok((service_dir, spec))
}

fn start() -> Result<()> {
    let (_, spec) = require_installed()?;
    if service::port_up(spec.port) {
        println!(
            "already listening on http://127.0.0.1:{}/v1 (run `hyperburn service restart` to reload)",
            spec.port
        );
        return Ok(());
    }
    service::start(&spec)?;
    if wait_started(&spec) {
        println!("  ✓ started (http://127.0.0.1:{}/v1)", spec.port);
        Ok(())
    } else {
        print_recent_log_hint(&spec.log_path);
        bail!(
            "127.0.0.1:{} did not come up within 6s; check `hyperburn service logs`",
            spec.port
        )
    }
}

fn stop() -> Result<()> {
    let (service_dir, spec) = require_installed()?;
    service::stop(&service_dir, Some(&spec))?;
    if service::wait_for_port(spec.port, false, Duration::from_secs(3)) {
        println!("  ✓ stopped Hyperburn service");
    } else {
        println!(
            "  ✓ stopped Hyperburn service (note: another process is still listening on 127.0.0.1:{})",
            spec.port
        );
    }
    Ok(())
}

fn restart() -> Result<()> {
    let (service_dir, spec) = require_installed()?;
    service::restart(&spec, &service_dir)?;
    if wait_started(&spec) {
        println!("  ✓ restarted (http://127.0.0.1:{}/v1)", spec.port);
        Ok(())
    } else {
        print_recent_log_hint(&spec.log_path);
        bail!(
            "127.0.0.1:{} did not come up after restart; check `hyperburn service logs`",
            spec.port
        )
    }
}

fn status() -> Result<()> {
    let cfg = commands::load_config()?;
    let service_dir = paths::service_dir();
    let meta = service::load_meta(&service_dir)?;
    let installed = installed_for_home(meta.as_ref());
    let port = meta.as_ref().map(|m| m.port).unwrap_or(cfg.serve_port());
    let up = service::port_up(port);

    if installed {
        let backend = service::backend_info()?;
        println!("service:  installed ({}: {})", backend.kind, backend.target);
        if up {
            println!("state:    running (http://127.0.0.1:{port}/v1)");
        } else {
            println!("state:    stopped (127.0.0.1:{port} not listening)");
        }
        if let Some(spec) = meta {
            println!("binary:   {}", spec.exe.display());
            println!("args:     {}", spec.serve_args().join(" "));
            println!("logs:     {}", spec.log_path.display());
        }
    } else {
        println!("service:  not installed");
        if up {
            println!("state:    running outside service (http://127.0.0.1:{port}/v1)");
        } else {
            println!("state:    stopped (127.0.0.1:{port} not listening)");
        }
    }
    Ok(())
}

fn logs(tail: usize, path_only: bool) -> Result<()> {
    let service_dir = paths::service_dir();
    let log_path = service::load_meta(&service_dir)?
        .map(|m| m.log_path)
        .unwrap_or_else(paths::service_log_path);
    if path_only {
        println!("{}", log_path.display());
        return Ok(());
    }
    if !log_path.exists() {
        eprintln!("no service log yet ({})", log_path.display());
        return Ok(());
    }
    for line in service::tail_lines(&log_path, tail)? {
        println!("{line}");
    }
    Ok(())
}

fn uninstall() -> Result<()> {
    let service_dir = paths::service_dir();
    let meta = service::load_meta(&service_dir)?;
    if !installed_for_home(meta.as_ref()) && meta.is_none() {
        println!("Hyperburn service is not installed");
        return Ok(());
    }
    service::uninstall(&service_dir, meta.as_ref())?;
    println!("  ✓ uninstalled Hyperburn service");
    Ok(())
}

fn run_supervisor(meta_file: &std::path::Path) -> Result<()> {
    let spec = service::load_meta_file(meta_file)?
        .ok_or_else(|| anyhow::anyhow!("service metadata not found at {}", meta_file.display()))?;
    let service_dir = meta_file
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(paths::service_dir);
    let code = service::run_supervised(&spec, &service_dir)?;
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn print_recent_log_hint(log_path: &std::path::Path) {
    if let Ok(lines) = service::tail_lines(log_path, 10)
        && !lines.is_empty()
    {
        eprintln!("recent log lines ({}):", log_path.display());
        for line in lines {
            eprintln!("  {line}");
        }
    }
}
