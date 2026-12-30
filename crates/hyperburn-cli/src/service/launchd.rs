//! macOS `launchd` user agent backend (`~/Library/LaunchAgents/dev.hyperburn.serve.plist`).

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use super::{ServiceSpec, xml_escape};
use std::path::{Path, PathBuf};

pub const LABEL: &str = "dev.hyperburn.serve";

/// Path of the user LaunchAgent plist under `home`.
pub fn plist_path(home: &Path) -> PathBuf {
    home.join("Library")
        .join("LaunchAgents")
        .join(format!("{LABEL}.plist"))
}

/// Renders the Apple Property List XML for `hyperburn serve`.
pub fn render_plist(spec: &ServiceSpec) -> String {
    let mut prog_args = String::new();
    prog_args.push_str(&format!(
        "        <string>{}</string>\n",
        xml_escape(&spec.exe.to_string_lossy())
    ));
    for arg in spec.serve_args() {
        prog_args.push_str(&format!("        <string>{}</string>\n", xml_escape(&arg)));
    }

    let workdir = spec
        .working_dir()
        .map(|d| {
            format!(
                "    <key>WorkingDirectory</key>\n    <string>{}</string>\n",
                xml_escape(&d.to_string_lossy())
            )
        })
        .unwrap_or_default();

    let env_block = spec
        .hyperburn_home
        .as_ref()
        .map(|home| {
            format!(
                "    <key>EnvironmentVariables</key>\n    <dict>\n        <key>HYPERBURN_HOME</key>\n        <string>{}</string>\n    </dict>\n",
                xml_escape(&home.to_string_lossy())
            )
        })
        .unwrap_or_default();

    let log = xml_escape(&spec.log_path.to_string_lossy());
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{prog_args}    </array>
{workdir}{env_block}    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>ThrottleInterval</key>
    <integer>5</integer>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#
    )
}

#[cfg(target_os = "macos")]
mod runtime {
    use super::*;
    use crate::service::{remove_if_exists, replace_file};
    use anyhow::{Context, Result, anyhow, bail};
    use std::fs;
    use std::process::Command;

    pub fn resolved_plist_path() -> Result<PathBuf> {
        let home = dirs::home_dir().ok_or_else(|| anyhow!("cannot determine home directory"))?;
        Ok(plist_path(&home))
    }

    fn gui_domain() -> Result<String> {
        let out = Command::new("id")
            .arg("-u")
            .output()
            .context("running `id -u`")?;
        if !out.status.success() {
            bail!("`id -u` failed");
        }
        let uid = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok(format!("gui/{uid}"))
    }

    fn service_target() -> Result<String> {
        Ok(format!("{}/{LABEL}", gui_domain()?))
    }

    fn launchctl(args: &[&str]) -> Result<std::process::Output> {
        Command::new("launchctl")
            .args(args)
            .output()
            .with_context(|| format!("running `launchctl {}`", args.join(" ")))
    }

    fn is_loaded() -> bool {
        let Ok(target) = service_target() else {
            return false;
        };
        launchctl(&["print", &target])
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn wait_unloaded(timeout: std::time::Duration) {
        let deadline = std::time::Instant::now() + timeout;
        while is_loaded() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    pub fn query_installed() -> bool {
        resolved_plist_path().map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn install(spec: &ServiceSpec, start_now: bool, was_installed: bool) -> Result<()> {
        let dest = resolved_plist_path()?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let tmp = dest.with_extension("plist.tmp");
        fs::write(&tmp, render_plist(spec))
            .with_context(|| format!("writing {}", tmp.display()))?;
        replace_file(&tmp, &dest)?;

        let target = service_target()?;
        let _ = launchctl(&["bootout", &target]);
        wait_unloaded(std::time::Duration::from_secs(3));
        if start_now {
            let domain = gui_domain()?;
            let plist_str = dest.to_string_lossy().to_string();
            let out = launchctl(&["bootstrap", &domain, &plist_str])?;
            if !out.status.success() {
                if !was_installed {
                    let _ = remove_if_exists(&dest);
                }
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                bail!("launchctl bootstrap failed: {err}");
            }
        }
        Ok(())
    }

    pub fn start() -> Result<()> {
        let target = service_target()?;
        if is_loaded() {
            let out = launchctl(&["kickstart", &target])?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                bail!("launchctl kickstart failed: {err}");
            }
            return Ok(());
        }
        let domain = gui_domain()?;
        let plist = resolved_plist_path()?;
        let plist_str = plist.to_string_lossy().to_string();
        let out = launchctl(&["bootstrap", &domain, &plist_str])?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("launchctl bootstrap failed: {err}");
        }
        Ok(())
    }

    pub fn stop() -> Result<()> {
        let target = service_target()?;
        let _ = launchctl(&["bootout", &target]);
        wait_unloaded(std::time::Duration::from_secs(3));
        Ok(())
    }

    pub fn uninstall() -> Result<()> {
        let _ = stop();
        let path = resolved_plist_path()?;
        remove_if_exists(&path)?;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
pub use runtime::{install, query_installed, resolved_plist_path, start, stop, uninstall};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_renders_loopback_keepalive_and_escapes_xml() {
        let spec = ServiceSpec {
            exe: PathBuf::from("/Users/u/bin & tools/hyperburn"),
            port: 8090,
            ctx: Some(65536),
            kv: Some("kv8".into()),
            idle_timeout: Some("20m".into()),
            ram_budget: None,
            log_path: PathBuf::from("/Users/u/.hyperburn/logs/serve.log"),
            hyperburn_home: Some(PathBuf::from("/Users/u/hb&home")),
        };
        let plist = render_plist(&spec);
        assert!(plist.contains("<string>dev.hyperburn.serve</string>"));
        assert!(plist.contains("<string>/Users/u/bin &amp; tools/hyperburn</string>"));
        assert!(plist.contains("<string>--host</string>\n        <string>127.0.0.1</string>"));
        assert!(plist.contains("<key>SuccessfulExit</key>\n        <false/>"));
        assert!(
            plist.contains(
                "<key>HYPERBURN_HOME</key>\n        <string>/Users/u/hb&amp;home</string>"
            )
        );
        assert!(plist.contains(
            "<key>StandardOutPath</key>\n    <string>/Users/u/.hyperburn/logs/serve.log</string>"
        ));
    }

    #[test]
    fn plist_path_lives_under_launch_agents() {
        assert_eq!(
            plist_path(Path::new("/Users/u")),
            PathBuf::from("/Users/u/Library/LaunchAgents/dev.hyperburn.serve.plist")
        );
    }
}
