//! The Orca (`stablyai/orca`) target: prepares isolated Hyperburn-owned OpenCode and optional
//! Claude Code profiles under Hyperburn's data directory without touching Orca's live host SQLite
//! database (`profile-state.db`) or the user's global `~/.claude/settings.json`.

use super::{Edit, Scope, claude_code};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const ID: &str = "orca";

/// Isolated OpenCode config directory prepared for Orca's `customAcpAgents` / `OPENCODE_CONFIG_DIR`.
pub fn opencode_dir(profile_dir: &Path) -> PathBuf {
    profile_dir.join("opencode")
}

/// Isolated Claude Code config directory prepared when `--claude-profile` is passed.
pub fn claude_dir(profile_dir: &Path) -> PathBuf {
    profile_dir.join("claude")
}

/// Builds the edits for `hyperburn connect orca`:
/// 1. Isolated OpenCode config at `<profile_dir>/opencode/opencode.json` locked to
///    `enabled_providers: ["hyperburn"]` with `timeout: false` and `X-Hyperburn-Agent: orca`.
/// 2. When `claude_profile` is true, an isolated Claude Code profile at `<profile_dir>/claude/`
///    (`settings.json`, `agents/hyperburn-coder.md`, `CLAUDE.md`), leaving `~/.claude` untouched.
pub fn edits(
    profile_dir: &Path,
    model: &str,
    port: u16,
    ctx: u64,
    claude_profile: bool,
) -> Vec<Edit> {
    let oc_dir = opencode_dir(profile_dir);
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
                    "headers": { "X-Hyperburn-Agent": "orca" },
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

    let mut out = vec![Edit::File {
        path: oc_dir.join("opencode.json"),
        contents: oc_text,
    }];

    if claude_profile {
        let isolated = Scope::User {
            home: profile_dir.to_path_buf(),
            config: profile_dir.join("config"),
            claude: claude_dir(profile_dir),
        };
        out.extend(claude_code::edits(&isolated, model, port, ctx));
    }

    out
}

/// Ready-to-paste `customAcpAgents` entry for Orca Structured Chat (`opencode acp`).
/// Overrides XDG dirs alongside `OPENCODE_CONFIG_DIR` / `OPENCODE_CONFIG` so global
/// `~/.config/opencode/opencode.json` cannot merge or disable the `hyperburn` provider.
pub fn custom_acp_agent_snippet(profile_dir: &Path) -> Value {
    let oc_dir = opencode_dir(profile_dir);
    json!({
        "id": "hyperburn",
        "name": "Hyperburn",
        "command": "opencode",
        "args": ["acp"],
        "env": {
            "XDG_CONFIG_HOME": profile_dir.join("xdg_config").to_string_lossy(),
            "XDG_DATA_HOME": profile_dir.join("xdg_data").to_string_lossy(),
            "XDG_CACHE_HOME": profile_dir.join("xdg_cache").to_string_lossy(),
            "XDG_STATE_HOME": profile_dir.join("xdg_state").to_string_lossy(),
            "OPENCODE_CONFIG_DIR": oc_dir.to_string_lossy(),
            "OPENCODE_CONFIG": oc_dir.join("opencode.json").to_string_lossy(),
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
        },
    })
}

/// Ready-to-paste `customCliAgents` entry for Orca Terminal TUI (`claude` with isolated profile).
pub fn custom_cli_claude_snippet(profile_dir: &Path) -> Value {
    json!({
        "id": "claude-hyperburn",
        "name": "Claude Code (Hyperburn)",
        "command": "claude",
        "args": [],
        "hookPreset": "claude-hooks",
        "env": {
            "CLAUDE_CONFIG_DIR": claude_dir(profile_dir).to_string_lossy(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_writes_only_isolated_opencode_profile() {
        let p = Path::new("/data/profiles/orca");
        let e = edits(p, "qwen4-35b-a3b:Q4_K_M", 8090, 32768, false);
        assert_eq!(e.len(), 1);
        let Edit::File { path, contents } = &e[0] else {
            panic!("expected opencode.json Edit::File");
        };
        assert_eq!(path, &p.join("opencode/opencode.json"));
        let oc: Value = serde_json::from_str(contents).unwrap();
        assert_eq!(oc["enabled_providers"], json!(["hyperburn"]));
        assert_eq!(oc["model"], "hyperburn/qwen4-35b-a3b:Q4_K_M");
        assert_eq!(oc["provider"]["hyperburn"]["options"]["timeout"], false);
        assert_eq!(
            oc["provider"]["hyperburn"]["options"]["headers"],
            json!({"X-Hyperburn-Agent": "orca"})
        );
    }

    #[test]
    fn claude_profile_adds_isolated_claude_code_files_outside_global_home() {
        let p = Path::new("/data/profiles/orca");
        let e = edits(p, "m", 8090, 32768, true);
        assert_eq!(e.len(), 5);
        assert_eq!(e[0].path(), &p.join("opencode/opencode.json"));
        assert_eq!(e[1].path(), &p.join("claude/settings.json"));
        assert_eq!(e[2].path(), &p.join("claude/settings.json"));
        assert_eq!(e[3].path(), &p.join("claude/agents/hyperburn-coder.md"));
        assert_eq!(e[4].path(), &p.join("claude/CLAUDE.md"));
    }

    #[test]
    fn snippets_match_orca_custom_agent_schemas() {
        let p = Path::new("/data/profiles/orca");
        let acp = custom_acp_agent_snippet(p);
        assert_eq!(acp["id"], "hyperburn");
        assert_eq!(acp["command"], "opencode");
        assert_eq!(acp["args"], json!(["acp"]));
        assert_eq!(
            acp["env"]["OPENCODE_CONFIG_DIR"],
            p.join("opencode").to_string_lossy().as_ref()
        );
        assert_eq!(
            acp["env"]["OPENCODE_CONFIG"],
            p.join("opencode")
                .join("opencode.json")
                .to_string_lossy()
                .as_ref()
        );
        assert_eq!(
            acp["env"]["XDG_CONFIG_HOME"],
            p.join("xdg_config").to_string_lossy().as_ref()
        );

        let cli = custom_cli_claude_snippet(p);
        assert_eq!(cli["id"], "claude-hyperburn");
        assert_eq!(cli["hookPreset"], "claude-hooks");
        assert_eq!(
            cli["env"]["CLAUDE_CONFIG_DIR"],
            p.join("claude").to_string_lossy().as_ref()
        );
    }
}
