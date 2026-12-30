//! The T3 Code target (Mode A: direct frontier Claude/Codex + isolated Hyperburn OpenCode worker).
//!
//! Writes an isolated OpenCode config locked to `enabled_providers: ["hyperburn"]` under
//! `profile_dir`, registers `providerInstances.hyperburn` (`driver: "opencode"`) in T3 Code's
//! `<T3CODE_HOME>/userdata/settings.json` (default `~/.t3/userdata/settings.json` on all OSes),
//! and installs a marked `delegate_task` delegation block in the instructions files T3 Code loads
//! natively for Claude Code and Codex threads.

use super::{Edit, Scope, coder};
use serde_json::json;
use std::path::{Path, PathBuf};

pub const ID: &str = "t3code";

/// Resolves T3 Code's base directory: `$T3CODE_HOME` (when set and absolute), else `<home>/.t3`.
/// T3 Code uses the same `~/.t3/userdata/settings.json` layout on Windows, Linux, and macOS.
pub fn t3_home(home: &Path) -> PathBuf {
    std::env::var_os("T3CODE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".t3"))
}

/// Path to T3 Code's `settings.json` under `t3_dir`.
pub fn settings_path(t3_dir: &Path) -> PathBuf {
    t3_dir.join("userdata").join("settings.json")
}

/// Path to the isolated OpenCode config written for T3 Code's `hyperburn` provider instance.
pub fn opencode_config_path(profile_dir: &Path) -> PathBuf {
    profile_dir
        .join("config")
        .join("opencode")
        .join("opencode.json")
}

/// Renders the `delegate_task` guidance block for `hyperburn/<model>`.
pub fn delegation_body(model: &str) -> String {
    let full = format!("hyperburn/{model}");
    coder::DELEGATION_T3CODE.replace("{{MODEL}}", &full)
}

/// Builds the edits for `hyperburn connect t3code` (user-level; T3 Code stores `providerInstances`
/// exclusively in `<t3_dir>/userdata/settings.json`):
/// 1. Isolated OpenCode config under `profile_dir/config/opencode/opencode.json` locked to
///    `enabled_providers: ["hyperburn"]` with `timeout: false` and `X-Hyperburn-Agent: t3code`.
/// 2. `providerInstances.hyperburn` (`driver: "opencode"`) in `<t3_dir>/userdata/settings.json`.
/// 3. Marked delegation block in `~/.claude/CLAUDE.md` (and `~/.codex/AGENTS.md` when Codex dir exists).
pub fn edits(
    scope: &Scope,
    t3_dir: &Path,
    codex_dir: &Path,
    profile_dir: &Path,
    model: &str,
    port: u16,
    ctx: u64,
) -> Vec<Edit> {
    let config_home = profile_dir.join("config");
    let data_home = profile_dir.join("data");
    let cache_home = profile_dir.join("cache");
    let state_home = profile_dir.join("state");
    let oc_config = opencode_config_path(profile_dir);

    let oc_json = json!({
        "enabled_providers": ["hyperburn"],
        "model": format!("hyperburn/{model}"),
        "provider": {
            "hyperburn": {
                "name": "Hyperburn",
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": format!("http://127.0.0.1:{port}/v1"),
                    "timeout": false,
                    "headers": { "X-Hyperburn-Agent": "t3code" },
                },
                "models": {
                    model: {
                        "name": format!("{model} (Hyperburn)"),
                        "limit": { "context": ctx, "output": (ctx / 4).min(8192) },
                    }
                },
            }
        },
    });
    let oc_text = format!(
        "{}\n",
        serde_json::to_string_pretty(&oc_json).expect("serializing opencode config")
    );

    let instance = json!({
        "driver": "opencode",
        "displayName": "Hyperburn",
        "enabled": true,
        "environment": [
            { "name": "XDG_CONFIG_HOME", "value": config_home.to_string_lossy() },
            { "name": "XDG_DATA_HOME", "value": data_home.to_string_lossy() },
            { "name": "XDG_CACHE_HOME", "value": cache_home.to_string_lossy() },
            { "name": "XDG_STATE_HOME", "value": state_home.to_string_lossy() },
            { "name": "OPENCODE_CONFIG", "value": oc_config.to_string_lossy() },
            { "name": "OPENCODE_DISABLE_MODELS_FETCH", "value": "1" },
        ],
        "config": {
            "enabled": true,
            "binaryPath": "opencode",
        },
    });

    let mut out = vec![
        Edit::File {
            path: oc_config,
            contents: oc_text,
        },
        Edit::JsonMember {
            path: settings_path(t3_dir),
            keys: vec!["providerInstances".into(), "hyperburn".into()],
            value: instance,
        },
    ];

    let body = delegation_body(model);
    if let Scope::User { claude, .. } = scope {
        out.push(Edit::Block {
            path: claude.join("CLAUDE.md"),
            body: body.clone(),
        });
        if codex_dir.is_dir() || codex_dir.join("AGENTS.md").is_file() {
            out.push(Edit::Block {
                path: codex_dir.join("AGENTS.md"),
                body,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn user_scope_writes_isolated_opencode_t3_instance_and_claude_md() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let t3 = home.join(".t3");
        let codex = home.join(".codex");
        let profile = tmp.path().join("profiles").join("t3code");

        let e = edits(
            &Scope::user(home.clone()),
            &t3,
            &codex,
            &profile,
            "qwen4-35b-a3b:Q4_K_M",
            8090,
            32768,
        );
        assert_eq!(e.len(), 3);

        let Edit::File { path, contents } = &e[0] else {
            panic!("expected isolated opencode.json Edit::File");
        };
        assert_eq!(path, &profile.join("config/opencode/opencode.json"));
        let oc: serde_json::Value = serde_json::from_str(contents).unwrap();
        assert_eq!(oc["enabled_providers"], json!(["hyperburn"]));
        assert_eq!(oc["model"], "hyperburn/qwen4-35b-a3b:Q4_K_M");
        assert_eq!(
            oc["provider"]["hyperburn"]["options"]["baseURL"],
            "http://127.0.0.1:8090/v1"
        );
        assert_eq!(oc["provider"]["hyperburn"]["options"]["timeout"], false);
        assert_eq!(
            oc["provider"]["hyperburn"]["options"]["headers"],
            json!({"X-Hyperburn-Agent": "t3code"})
        );
        assert_eq!(
            oc["provider"]["hyperburn"]["models"]["qwen4-35b-a3b:Q4_K_M"]["limit"],
            json!({"context": 32768, "output": 8192})
        );

        let Edit::JsonMember { path, keys, value } = &e[1] else {
            panic!("expected settings.json Edit::JsonMember");
        };
        assert_eq!(path, &t3.join("userdata/settings.json"));
        assert_eq!(keys, &["providerInstances", "hyperburn"]);
        assert_eq!(value["driver"], "opencode");
        assert_eq!(value["displayName"], "Hyperburn");
        assert_eq!(value["enabled"], true);
        assert_eq!(value["config"]["binaryPath"], "opencode");
        let env = value["environment"].as_array().unwrap();
        assert!(env.iter().any(|x| x["name"] == "XDG_CONFIG_HOME"));
        assert!(env.iter().any(|x| x["name"] == "OPENCODE_CONFIG"));
        assert!(
            env.iter()
                .any(|x| x["name"] == "OPENCODE_DISABLE_MODELS_FETCH" && x["value"] == "1")
        );

        let Edit::Block { path, body } = &e[2] else {
            panic!("expected CLAUDE.md Edit::Block");
        };
        assert_eq!(path, &home.join(".claude/CLAUDE.md"));
        assert!(body.contains("providerInstanceId: \"hyperburn\""), "{body}");
        assert!(body.contains("hyperburn/qwen4-35b-a3b:Q4_K_M"), "{body}");
        assert!(body.contains("isolation: \"shared\""), "{body}");
    }

    #[test]
    fn user_scope_also_updates_codex_agents_md_when_codex_dir_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let codex = home.join(".codex");
        fs::create_dir_all(&codex).unwrap();

        let e = edits(
            &Scope::user(home.clone()),
            &home.join(".t3"),
            &codex,
            &tmp.path().join("p"),
            "m",
            8090,
            32768,
        );
        assert_eq!(e.len(), 4);
        assert_eq!(e[2].path(), &home.join(".claude/CLAUDE.md"));
        assert_eq!(e[3].path(), &codex.join("AGENTS.md"));
    }
}
