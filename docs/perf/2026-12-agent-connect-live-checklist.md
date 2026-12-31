# Agent connect: live checklist (author's machine)

For the live gates of `docs/specs/2026-12-16-agent-connect-design.md` (C1: OpenCode; C2: Claude Code; C3: Usage;
C4: Codex; C5: `hyperburn service`, T3 Code, and Orca). Fill in the blanks and commit this file with the results.
Machine: RTX 4060 8 GB, Ryzen 5 7600X, 32 GB DDR5, 980 PRO.

## Common setup

- Hyperburn build (commit): ______
- Coder model (`hyperburn models` name): ______ (e.g. `qwen4-35b-a3b:Q4_K_M`)
- Server: `hyperburn config set serve.ctx 32768` (or `81920`; `kv8` is already the `qwen4exp` default) and
  `hyperburn config set serve.idle_timeout 15m`, then either `hyperburn serve` or `hyperburn service install`;
  `hyperburn connect` reads the same defaults. The context must stay well above the coder's fixed prefix: ~4K tokens in
  OpenCode v1, ~6.3K in OpenCode v2 (`t3code`/`orca`), and ~7K in Claude Code / Codex.

### The task

Use the same task in every run, in a scratch copy of a real repository (reset with `git checkout . && git clean -fd`
between runs):

> Add a `--json` flag to `hyperburn connect --status` that prints the connections as a JSON array of objects with
> keys `agent`, `scope`, `model`, `port`, `ctx`, `server`. Add a CLI test for it.

(Or any multi-file change of similar size; write the chosen task here: ______)

### What to record per run

| | Delegated to hyperburn-coder? (how many times) | Coder tasks ran one at a time? | Frontier read the diff before "done"? | Sent back? (rounds) | Tests pass at the end? | Frontier output tokens | Frontier input tokens | Wall time | Notes |
|---|---|---|---|---|---|---|---|---|---|
| OpenCode, coder connected | | | | | | | | | |
| OpenCode, baseline (`--undo`) | — | — | — | — | | | | | |
| Claude Code, coder connected | | | | | | | | | |
| Claude Code, baseline (`--undo`) | — | — | — | — | | | | | |
| Codex, coder connected | | | | | | | | | |
| Codex, baseline (`--undo`) | — | — | — | — | | | | | |
| T3 Code (Mode A), `hyperburn` connected | | | | | | | | | |
| Orca, `hyperburn` connected | | | | | | | | | |

Pass (spec section 2): frontier output tokens with the coder connected ≤ half of the baseline's, the frontier model
delegated and reviewed, and the tests pass.

## C1: OpenCode

1. `hyperburn serve` running; `hyperburn connect opencode` (note what it printed): ______
2. Start OpenCode with the primary agent on your frontier model; run the task. Token counts: OpenCode's session
   usage display.
3. `hyperburn connect opencode --undo`; check `~/.config/opencode` is back as before (`git diff` if you keep it in
   git, else by eye): ______
4. Baseline run of the same task.

## C2: Claude Code (after the C2 plan lands)

1. `hyperburn connect claude-code` on your subscription login; note any feature warning: ______
2. Restart `hyperburn serve` (it decides at start whether to forward; if `hyperburn serve` was already running before
   step 1, first confirm Claude Code surfaces Hyperburn's "restart `hyperburn serve`" 404 clearly, then restart it; its
   first line should end with `forwarding other models to https://api.anthropic.com`): ______
3. Claude Code works as usual for a plain question (no coder): ______
   In the same session, `/context` must still show the main model's full context window, not `--ctx`: if
   `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (set by connect) also limits the main conversation, record it here and remove
   that setting from connect: ______
4. Ask the coder to list its tools (or check `/agents`): `Agent` must not be among them (`disallowedTools`): ______
5. The task. Token counts: `/cost` or `/status`, and `hyperburn usage` once C3 lands.
6. Over a long coder task, does the coder compact before hitting `--ctx` (with `CLAUDE_CODE_MAX_CONTEXT_TOKENS` set
   by connect)? ______
7. `hyperburn connect claude-code --undo`, restart `hyperburn serve`, then the baseline run.

## C3: Usage accounting

1. After a Claude Code session with the coder connected, run `hyperburn usage --since 1h --models` and compare each
   frontier model's `FRONTIER OUT`, `FRONTIER IN` (`input + cache_write`) and `FRONTIER CACHED` (`cache_read`)
   against Claude Code's `/cost` (gate: within 1% per model and count): ______
2. Confirm the coder's work shows under `LOCAL OUT` / `LOCAL IN` / `LOCAL CACHED` for `claude-code`: ______
3. Run `hyperburn connect opencode` (to write `X-Hyperburn-Agent: opencode`), run a quick OpenCode coder turn, and
   confirm `hyperburn usage --since 1h` attributes it to `opencode` (not `other`) with `-` in the frontier columns:
   ______

## C4: OpenAI Codex CLI

1. **C4.0 protocol spike:** capture a real `hyperburn-coder` request payload (ChatGPT subscription login + `--api-key`
   mode), replace synthetic `crates/hyperburn-server/tests/fixtures/codex_coder.json`, confirm tool schemas (`function`
   vs `custom` `apply_patch`), `GET /codex/models` shape, compaction error wording, and any features disabled by
   `supports_websockets = false`; record findings in `docs/specs/2026-12-16-agent-connect-design.md` §10: ______
2. Run `hyperburn connect codex` with existing ChatGPT subscription login and restart `hyperburn serve`; confirm parent
   frontier turns forward transparently (`Authorization` + `ChatGPT-Account-ID` intact, zero buffering): ______
3. Run the multi-file task in Codex: confirm Codex spawns native `hyperburn-coder`, `hyperburn-coder` edits files and
   runs tests using Codex's tools/sandbox, and parent reviews the diff: ______
4. Confirm `/subagents` shows the running `hyperburn-coder` thread and mid-turn steering works natively: ______
5. Compare frontier output tokens against a baseline run with `hyperburn connect codex --undo`: confirm ≥ 50%
   frontier output reduction in `hyperburn usage --since 1h --models` and agreement with Codex's usage display: ______
6. Confirm `hyperburn connect codex --undo` restores `~/.codex/config.toml` and `~/.codex/AGENTS.md` byte-identically
   and removes `~/.codex/agents/hyperburn-coder.toml`: ______
7. Confirm connecting both `claude-code` and `codex` to one `hyperburn serve` works simultaneously without interference:
   ______

## C5: `hyperburn service`, T3 Code, and Orca

1. **`hyperburn service`:** run `hyperburn service install --ctx 32K --idle-timeout 15m`, verify `hyperburn service
   status` and `hyperburn connect --status` show `up`, confirm GPU VRAM unloads after 15m idle and reloads on the next
   request, and verify survival across a Windows sign-out / reboot: ______
2. **T3 Code (Mode A — direct frontier + isolated OpenCode worker):**
   - Run `hyperburn connect t3code`; confirm `~/.t3/userdata/settings.json` registers `providerInstances.hyperburn`
     without touching `~/.claude/settings.json` (standalone `claude remote-control` still starts cleanly): ______
   - In T3 Code (desktop + phone via `T3 Connect`), run the multi-file task on a frontier Claude Code / Codex thread;
     confirm `orchestrator_capabilities` lists `providerInstanceId: "hyperburn"` with only the local Hyperburn model,
     `delegate_task` (`isolation: "shared"`, `mode: "async"`) executes on the RTX 4060, parent reviews `git diff`,
     and `hyperburn usage --since 1h --models` records local tokens under `t3code`: ______
   - Confirm `hyperburn connect t3code --undo` restores `~/.t3/userdata/settings.json` and `~/.claude/CLAUDE.md`
     byte-identically: ______
3. **Orca (isolated OpenCode + optional `--claude-profile`):**
   - Run `hyperburn connect orca` (and optionally `--claude-profile`), add the printed `customAcpAgents` (and/or
     `customCliAgents`) entry in Orca Settings, and verify remote desktop/mobile steering + `orca orchestration
     worker-start --worktree new-child --agent hyperburn` runs on the RTX 4060 and logs under `orca` in
     `hyperburn usage`: ______
   - Confirm standalone terminal `claude` outside Orca still has no `ANTHROPIC_BASE_URL` and `hyperburn connect orca
     --undo` cleans up `profiles/orca/` cleanly: ______

## Anything that broke

______
